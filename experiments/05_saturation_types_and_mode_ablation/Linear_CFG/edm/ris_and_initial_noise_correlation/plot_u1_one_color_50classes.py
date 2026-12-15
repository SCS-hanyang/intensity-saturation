#!/usr/bin/env python3
"""Recreate the centered u1 grid using one-color-dominant RIS in 50 classes."""
import json
import numpy as np
import pandas as pd
import torch

from analyze_cfg_weight_signed_ris_balance import WEIGHTS, valid_cache, one_color_dominant_mask
from plot_cfg_weight_projection_ris import (
    SCRIPT_DIR, SIGNED_EDGES, ClassStatistics, arrow_magnitude_scales,
    plot_class_grid, save_per_class_table,
)
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_mean, load_modes

R = SCRIPT_DIR / 'results'
STEM = 'main_projection_ris_cfg_weights_w1_reference_2_2p5_3_3p5_50_classes_centered_arrows_scaled_u1_cosine_one_color'


def main():
    torch.set_num_threads(4)
    source = R / 'u1_direction_one_color_50classes'
    manifest = json.loads((source / 'manifest.json').read_text())
    classes = manifest['classes']
    assert len(classes) == len(set(classes)) == 50
    np.testing.assert_array_equal(
        one_color_dominant_mask(np.array([0, 0, 4, 5, 100]), np.array([0, 100, 100, 100, 4]), .05),
        [False, True, True, False, True],
    )
    mu_uc = load_mean(DATA_ROOT / 'uncond/mean.pt')
    u_uc, eig_uc = load_modes(DATA_ROOT / 'uncond/covariance.pt')
    stats, arrow_rows, summary = [], [], []
    annotations = {}
    nb = len(SIGNED_EDGES) - 1
    for c in classes:
        path = R / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
        assert valid_cache(path, c, WEIGHTS, .95)
        with np.load(path) as d:
            absolute, white, black = [d[k].astype(np.int64) for k in ('absolute_count', 'white_count', 'black_count')]
        with np.load(source / f'projection_{c:03d}.npz') as d:
            z = d['z_normalized'].copy()
            seeds = d['seeds'].copy()
            stored_shift = float(d['mean_shift'])
        np.testing.assert_array_equal(seeds, np.arange(manifest['seed_start'], manifest['seed_end'] + 1))
        assert absolute.shape == (5, len(z)) and np.isfinite(z).all()
        assert np.all(white + black <= absolute) and np.all((absolute >= 0) & (absolute <= 4096))
        dominant = one_color_dominant_mask(white, black, .05)
        coverage = np.where(dominant, absolute, 0) / 4096.
        bins = np.digitize(z, SIGNED_EDGES[1:-1])
        count = np.bincount(bins, minlength=nb)[None, :]
        z_sum = np.bincount(bins, weights=z, minlength=nb)[None, :]
        sums = np.stack([np.bincount(bins, weights=y, minlength=nb) for y in coverage])[:, None, :]
        assert count.sum() == len(z)
        np.testing.assert_allclose(sums.sum((1, 2)), coverage.sum(1))
        stats.append(ClassStatistics(c, len(z), count, z_sum, sums, coverage.sum(1)))
        root = DATA_ROOT / f'class_{c}'
        basis, eig = load_modes(root / 'covariance.pt')
        mu = load_mean(root / 'mean.pt')
        shifts = (mu - mu_uc) @ basis.astype(float)
        np.testing.assert_allclose(shifts[0], stored_shift, atol=1e-7)
        original = R / 'raw' / f'class_{c:03d}.npz'
        if original.exists():
            with np.load(original) as d:
                np.testing.assert_array_equal(seeds, d['seed_values'])
                np.testing.assert_allclose(z, d['z_top'][:, 0] - d['mu_projection_top'][0] / float(d['sigma_t']), atol=3e-5)
        cosine = float(basis[:, 0].astype(float) @ u_uc[:, 0].astype(float) / (np.linalg.norm(basis[:, 0].astype(float)) * np.linalg.norm(u_uc[:, 0].astype(float))))
        assert np.isfinite(cosine) and abs(cosine) <= 1
        annotations[c, 1] = rf'$\cos(u_{{c,1}},u_{{uc,1}})={cosine:+.4f}$'
        for rank in range(1, 6):
            arrow_rows.append(dict(class_idx=c, rank=rank, mean_shift=shifts[rank-1], lambda_difference=eig[rank-1]-eig_uc[rank-1], cosine_similarity=cosine if rank == 1 else np.nan))
        for wi, w in enumerate(WEIGHTS):
            images = np.load(root / f'cfg_samples/cfg/w{w:g}/final.npy', mmap_mode='r')
            assert images.shape == (len(z), 3, 64, 64)
            ids = np.linspace(0, len(z)-1, 19, dtype=int)
            block = np.asarray(images[ids], dtype=np.float32)
            for expected, mask in [(absolute[wi, ids], np.all(abs(block) > .95, axis=1)), (white[wi, ids], np.all(block > .95, axis=1)), (black[wi, ids], np.all(block < -.95, axis=1))]:
                np.testing.assert_array_equal(expected, mask.sum((1, 2)))
            summary.append(dict(class_idx=c, weight=w, n_samples=len(z), n_one_color=int(dominant[wi].sum()), mean_coverage=coverage[wi].mean()))
        print(f'[verified] class {c:03d}', flush=True)
    table = pd.DataFrame(arrow_rows)
    for col in ('mean_shift', 'lambda_difference'):
        table[col + '_length_scale'] = arrow_magnitude_scales(table[col].to_numpy())
    arrows = {(r.class_idx, r.rank): (r.mean_shift, r.lambda_difference) for r in table.itertuples()}
    scales = {(r.class_idx, r.rank): (r.mean_shift_length_scale, r.lambda_difference_length_scale) for r in table.itertuples()}
    table.to_csv(R / 'tables/u1_one_color_50classes_arrows.csv', index=False)
    pd.DataFrame(summary).to_csv(R / 'tables/u1_one_color_50classes_summary.csv', index=False)
    save_per_class_table(R / 'tables/u1_one_color_50classes_bins.csv', stats, WEIGHTS, (1,), .95)
    plot_class_grid(
        R / 'figures' / STEM, stats, WEIGHTS, (1,), .95,
        center_projections=True, direction_arrows=arrows, scale_arrow_magnitudes=True,
        direction_arrow_scales=scales, panel_annotations=annotations,
        title_override='Per-class mean one-color RIS coverage across CFG weights\n'
        'Class-centered initial-noise projection; 50 classes\n'
        r'$\alpha=0.95$; $\min(B,W)<0.05\max(B,W)$; $\max(B,W)>0$',
        arrow_caption=r'Center: $u_{c,1}^{\top}(\mu_c-\mu_{uc})$; sides: $\lambda_{c,1}-\lambda_{uc,1}$'
        '\nNon-one-color images contribute zero; all seeds in denominator.\nCosine similarity uses stored eigenvector signs.',
        magnitude_note_override='\nLengths: 0.5-1.5x; scales over 50 classes x 5 ranks.',
    )
    manifest.update(dict(
        figure=STEM, definition='D = max(B,W)>0 and min(B,W)<0.05*max(B,W); Y=D*A/4096',
        area_definition='A: all RGB absolute values >0.95; W: all RGB >0.95; B: all RGB <-0.95',
        denominator='All seeds in each projection bin; non-one-color samples contribute zero; D evaluated separately at each weight.',
        bin_edges=['-inf', *SIGNED_EDGES[1:-1].tolist(), 'inf'],
        arrow_scaling='Separate global min/max absolute magnitudes over 50 classes x 5 ranks, mapped to 0.5..1.5.',
        validation='All 250 array shapes and 19 images per array checked against A/W/B caches; original projections checked; bin sums and strict ratio boundary checked.',
    ))
    (R / 'tables/u1_one_color_50classes_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
