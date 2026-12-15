#!/usr/bin/env python3
"""Measure paired RIS area changes directly from stored, unquantized images."""
from pathlib import Path
import csv
import json
import math
import numpy as np

ROOT = Path('/path/to/outputs/Covariance_ImageNetGenerated')
OUT = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/measure_w1_w2_area_changes.py').parent / 'results/w1_w2_area_changes_ratio010'
NAMES = ['no_black_white', 'one_color', 'coexistence']


def counts(path):
    a = np.load(path, mmap_mode='r')
    assert a.ndim == 4 and a.shape[1:] == (3, 64, 64)
    result = np.empty((3, len(a)), dtype=np.int32)
    for start in range(0, len(a), 128):
        x = np.asarray(a[start:start + 128], dtype=np.float32)
        assert np.isfinite(x).all(), path
        result[:, start:start + len(x)] = np.stack([
            (np.abs(x) > .95).all(axis=1).sum(axis=(1, 2)),
            (x < -.95).all(axis=1).sum(axis=(1, 2)),
            (x > .95).all(axis=1).sum(axis=(1, 2)),
        ])
    assert np.all(result[1] + result[2] <= result[0])
    return result


def types(c):
    major, minor = np.maximum(c[1], c[2]), np.minimum(c[1], c[2])
    return np.where(major == 0, 0, np.where(10 * minor < major, 1, 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = OUT / 'raw'
    raw.mkdir(exist_ok=True)
    sources, rows, transitions = [], [], []
    for c in sorted(ROOT.glob('class_*'), key=lambda p: int(p.name[6:])):
        p1 = c / 'cfg_samples/cfg/w1/final.npy'
        p2 = c / 'cfg_samples/cfg/w2/final.npy'
        if not p1.exists():
            continue
        cid = int(c.name[6:])
        seed_verification = 'source metadata'
        if p2.exists():
            group = 'cfg_samples_50'
            config_path = c / 'cfg_samples/config.json'
            if config_path.exists():
                cfg = json.loads(config_path.read_text())
                assert cfg['seeds'] == {'start': 0, 'end': 9999, 'n': 10000}
                for w, p in [(1, p1), (2, p2)]:
                    meta = json.loads(p.with_name('meta.json').read_text())
                    assert meta['class_idx'] == cid and meta['weight'] == w and meta['mode'] == 'cfg'
            else:
                previous = json.loads((OUT.parent / 'top20_ode_variance/manifest.json').read_text())
                source = next(s for s in previous['sources'] if s['class_idx'] == cid)
                assert source['fallback'] and source['seed_start'] == 0 and source['n'] == 10000
                seed_verification = 'assumed row-to-seed mapping from existing top20_ode_variance manifest; original metadata missing'
            n = 10000
        else:
            group = 'additional_10_projected_baselines'
            p1 = c / 'projected_cfg_experiment/w2/no_guidance/final.npy'
            p2 = c / 'projected_cfg_experiment/w2/CFG/final.npy'
            if not (p1.exists() and p2.exists()):
                raise FileNotFoundError(f'Missing baseline pair for {cid}')
            m1, m2 = [json.loads(p.with_name('meta.json').read_text()) for p in [p1, p2]]
            assert m1['condition'] == 'no_guidance' and m2['condition'] == 'CFG'
            assert m1['no_guidance_formula'] == 'D_no = D_cond = D_uncond + 1*(D_cond-D_uncond)'
            assert m1['seeds'] == m2['seeds'] == {'start': 0, 'end': 1023}
            assert m1['sampler'] == m2['sampler'] and m1['models'] == m2['models']
            assert m1['class_idx'] == m2['class_idx'] == cid and m2['cfg_weight'] == 2
            n = 1024
        raw_path = raw / f'class_{cid:03d}.npz'
        if raw_path.exists() and raw_path.stat().st_mtime_ns > max(p1.stat().st_mtime_ns, p2.stat().st_mtime_ns):
            with np.load(raw_path) as saved:
                a, b = saved['counts_w1'], saved['counts_w2']
        else:
            a, b = counts(p1), counts(p2)
        assert a.shape == b.shape == (3, n)
        # Check all direct counts against the earlier independent computation.
        cache = OUT.parent / 'cfg_weight_signed_ris_balance/raw' / f'class_{cid:03d}.npz'
        if group == 'cfg_samples_50' and cache.exists():
            with np.load(cache) as d:
                for wi, v in [(0, a), (1, b)]:
                    idx = np.flatnonzero(d['weights'] == wi + 1).item()
                    for k, key in enumerate(['absolute_count', 'black_count', 'white_count']):
                        np.testing.assert_array_equal(v[k], d[key][idx])
        ta, tb = types(a), types(b)
        delta = b[0] - a[0]
        threshold = math.ceil(.05 * 4096)
        np.savez_compressed(raw / f'class_{cid:03d}.npz', class_idx=cid,
                            seed=np.arange(n), counts_w1=a, counts_w2=b,
                            type_w1=ta, type_w2=tb, delta_pixels=delta,
                            one_color_delta_pixels=b[0]*(tb == 1)-a[0]*(ta == 1),
                            coexistence_delta_pixels=b[0]*(tb == 2)-a[0]*(ta == 2))
        sources.append(dict(class_idx=cid, source_group=group, n_pairs=n,
                            seed_verification=seed_verification,
                            w1=str(p1), w2=str(p2),
                            w1_size=p1.stat().st_size, w2_size=p2.stat().st_size,
                            w1_mtime_ns=p1.stat().st_mtime_ns, w2_mtime_ns=p2.stat().st_mtime_ns))
        for convention in ['endpoint_type', 'type_gated_area', 'same_type_only']:
            for ti in [1, 2]:
                if convention == 'endpoint_type':
                    decrease = (delta <= -threshold) & (ta == ti)
                    increase = (delta >= threshold) & (tb == ti)
                elif convention == 'type_gated_area':
                    typed_delta = b[0]*(tb == ti) - a[0]*(ta == ti)
                    decrease, increase = typed_delta <= -threshold, typed_delta >= threshold
                else:
                    both = (ta == ti) & (tb == ti)
                    decrease = both & (delta <= -threshold)
                    increase = both & (delta >= threshold)
                rows.append(dict(class_idx=cid, source_group=group, n_pairs=n,
                                 convention=convention, type=NAMES[ti],
                                 decrease_ge_5pp=int(decrease.sum()), increase_ge_5pp=int(increase.sum())))
        for ti in range(3):
            for tj in range(3):
                mask = (ta == ti) & (tb == tj)
                transitions.append(dict(class_idx=cid, source_group=group, type_w1=NAMES[ti],
                                        type_w2=NAMES[tj], n_pairs=int(mask.sum()),
                                        decrease_ge_5pp=int((mask & (delta <= -threshold)).sum()),
                                        increase_ge_5pp=int((mask & (delta >= threshold)).sum())))
        print(f'class {cid}: {group}, {n} pairs complete', flush=True)
    assert len(sources) == 60 and sum(s['n_pairs'] for s in sources) == 510240
    summary = []
    for group in ['all_60', 'cfg_samples_50', 'additional_10_projected_baselines']:
        sr = [s for s in sources if group == 'all_60' or s['source_group'] == group]
        for conv in ['endpoint_type', 'type_gated_area', 'same_type_only']:
            for name in NAMES[1:]:
                chosen = [r for r in rows if r['convention'] == conv and r['type'] == name
                          and (group == 'all_60' or r['source_group'] == group)]
                summary.append(dict(source_group=group, n_classes=len(sr), n_pairs=sum(s['n_pairs'] for s in sr),
                                    convention=conv, type=name,
                                    decrease_ge_5pp=sum(r['decrease_ge_5pp'] for r in chosen),
                                    increase_ge_5pp=sum(r['increase_ge_5pp'] for r in chosen)))
    for filename, table in [('per_class.csv', rows), ('transitions.csv', transitions), ('summary.csv', summary)]:
        with (OUT / filename).open('w') as f:
            w = csv.DictWriter(f, fieldnames=table[0].keys()); w.writeheader(); w.writerows(table)
    manifest = dict(pixel_threshold=.95, comparison='strict > after conversion to float32',
                    saturation='all RGB channels have abs(x)>0.95; mixed-sign pixels included',
                    black='all RGB channels < -0.95', white='all RGB channels > 0.95',
                    one_color='major>0 and 10*minor<major', coexistence='major>0 and 10*minor>=major',
                    area_denominator=4096, minimum_change_pixels=205, sources=sources,
                    sample_file_note='counts rows: absolute, black, white; types: 0=no_black_white, 1=one_color, 2=coexistence; delta=w2-w1')
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
