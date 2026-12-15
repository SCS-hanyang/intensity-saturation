#!/usr/bin/env python3
"""Audit weight-dependent RIS composition using existing per-image caches only."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ks_2samp, wasserstein_distance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_eigenmode_weight_composition.py').parent / 'results'
WEIGHTS = (1., 2., 2.5, 3., 3.5)
THRESHOLDS = (.05, .1, .2)
CATS = ('both_black_white', 'one_color_dominant', 'no_pure_black_white')
SETS = ('all_50', 'retained_40')
PAIRS = ((0, 4), (0, 1), (1, 2), (2, 3), (3, 4))
METRICS = ('top1', 'top2', 'top5', 'u1', 'neff', 'unsigned_top2',
           'top25', 'negative', 'residual', 'top2_reconstruction_l1')
BOOT_METRICS = METRICS[:6]
PRIMARY = ('top2', 'u1', 'neff')


def distribution(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n=0, mean=np.nan, sd=np.nan, p10=np.nan, p25=np.nan,
                    median=np.nan, p75=np.nan, p90=np.nan)
    q = np.quantile(v, [.1, .25, .5, .75, .9])
    return dict(n=len(v), mean=float(v.mean()), sd=float(v.std()),
                **dict(zip(('p10', 'p25', 'median', 'p75', 'p90'), q)))


def interval(v):
    v = np.asarray(v)
    finite = v[np.isfinite(v)]
    lo, hi = np.quantile(finite, [.025, .975]) if len(finite) else (np.nan, np.nan)
    return dict(ci_low=lo, ci_high=hi, bootstrap_valid=len(finite))


def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b > 0)


def load(root):
    manifest = json.loads((root/'ris_nonris_concentration_class_filter/manifest.json').read_text())
    classes = sorted(manifest['retained_class_ids'] + manifest['excluded_class_ids'])
    retained = np.isin(classes, manifest['retained_class_ids'])
    blocks = []
    index = np.full((50, 5, 10000), -1, dtype=np.int32)
    counts = np.empty((50, 5, 10000), dtype=np.uint16)
    categories = np.empty_like(counts, dtype=np.int8)
    sources = []
    offset = 0
    for ci, c in enumerate(classes):
        path = root/'sample_ris_concentration_50classes'/f'class_{c:03d}.npz'
        with np.load(path) as z:
            d = {k: z[k] for k in ('sample_index', 'weight_index', 'ris_count', 'category',
                                   'signed', 'unsigned', 'denominator', 'top2_reconstruction_l1')}
            signature = json.loads(str(z['signature']))
        for src in signature:
            p = Path(src['path'])
            st = p.stat()
            assert st.st_size == src['size'] and st.st_mtime_ns == src['mtime_ns'], p
        config_path = Path(signature[2]['path']).parents[2]/'config.json'
        provenance = str(config_path)
        if config_path.exists():
            cfg = json.loads(config_path.read_text())
        else:
            assert c in (534, 535, 555)
            log_path = root.parent.parent/'output/cfg_final_next3_55644.out'
            log = log_path.read_text()
            cfg = json.loads(log.splitlines()[0].removeprefix('Reference config: '))
            for src in signature[2:]:
                assert '[done] '+src['path'] in log
            provenance = str(log_path)
        assert cfg['n_samples'] == 10000 and cfg['seed_offset'] == 0
        assert cfg['seeds'] == {'start': 0, 'end': 9999, 'n': 10000}
        assert cfg['sampler'] == 'edm_heun_2nd_order_deterministic (no churn)'
        if config_path.exists():
            for w in WEIGHTS:
                meta = json.loads((config_path.parent/f'cfg/w{w:g}/meta.json').read_text())
                assert meta['weight'] == w and meta['mode'] == 'cfg' and meta['n_samples'] == 10000
        with np.load(root/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz') as z:
            counts[ci] = z['absolute_count']
            white, black = z['white_count'], z['black_count']
            large, small = np.maximum(white, black), np.minimum(white, black)
            categories[ci] = np.where(large == 0, 2, np.where(small >= .05*large, 0, 1))
            np.testing.assert_array_equal(z['weights'], WEIGHTS)
        wi, seed = d['weight_index'], d['sample_index']
        assert len(np.unique(wi.astype(int)*10000+seed)) == len(seed)
        np.testing.assert_array_equal(counts[ci, wi, seed], d['ris_count'])
        np.testing.assert_array_equal(categories[ci, wi, seed], d['category'])
        assert (d['denominator'] > 0).all()
        index[ci, wi, seed] = offset + np.arange(len(seed))
        np.testing.assert_array_equal(index[ci] >= 0, counts[ci] > .05*4096)
        shares = 100*d['signed']/d['denominator'][:, None]
        order = np.argsort(-shares, axis=1, kind='stable')
        ranked = np.take_along_axis(shares, order, axis=1)
        p = divide(d['unsigned'], d['unsigned'].sum(axis=1)[:, None])
        assert np.isfinite(p).all()
        metrics = np.column_stack((ranked[:, 0], ranked[:, :2].sum(axis=1),
                                  ranked[:, :5].sum(axis=1), shares[:, 0],
                                  1/(p*p).sum(axis=1), 100*np.sort(p, axis=1)[:, -2:].sum(axis=1),
                                  shares.sum(axis=1), -np.minimum(shares, 0).sum(axis=1),
                                  100-shares.sum(axis=1), 100*d['top2_reconstruction_l1']))
        tie1 = ranked[:, 0] == ranked[:, 1]
        tie2 = ranked[:, 1] == ranked[:, 2]
        blocks.append(dict(ci=np.full(len(seed), ci, np.int16), wi=wi, seed=seed,
                           count=d['ris_count'], cat=d['category'], shares=shares,
                           metrics=metrics, order=order[:, :2].astype(np.int8), tie1=tie1, tie2=tie2))
        sources.append(dict(cache=str(path), signature=signature, config_provenance=provenance))
        offset += len(seed)
        if (ci+1) % 10 == 0:
            print(f'Loaded {ci+1}/50 classes', flush=True)
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    data.update(index=index, counts=counts, categories=categories,
                retained=retained, classes=np.array(classes), sources=sources)
    return data


def mask(d, si, wi, ti, cat):
    k = (d['wi'] == wi) & (d['count'] > THRESHOLDS[ti]*4096)
    if cat < 3:
        k &= d['cat'] == cat
    if si:
        k &= d['retained'][d['ci']]
    return k


def summarize(d, root, out):
    rows, fixed, identities, per_class = [], [], [], []
    oldrank = pd.read_csv(root/'tables/top10_eigenmode_region_attribution_ranked.csv')
    oldfixed = pd.read_csv(root/'tables/fixed_u1_u25_region_magnitude_summary.csv')
    oldidentity = pd.read_csv(root/'tables/top10_eigenmode_region_attribution_rank_identity.csv')
    checked = 0
    for si, name in enumerate(SETS):
        for wi, w in enumerate(WEIGHTS):
            for ti, t in enumerate(THRESHOLDS):
                total = mask(d, si, wi, ti, 3).sum()
                for cat, category in enumerate((*CATS, 'all_colors')):
                    k = mask(d, si, wi, ti, cat)
                    info = dict(class_set=name, weight=w, threshold=t, category=category,
                                sample_share=k.sum()/total, n_samples=int(k.sum()))
                    for mi, metric in enumerate(METRICS):
                        rows.append(dict(**info, metric=metric, **distribution(d['metrics'][k, mi])))
                    shares = d['shares'][k]
                    rank = np.sort(shares, axis=1)[:, ::-1]
                    # Tie-aware memberships match the existing rank-identity convention.
                    top1 = shares == rank[:, :1]
                    top1 = divide(top1.astype(float), top1.sum(axis=1)[:, None])
                    above = shares > rank[:, 1:2]
                    tied = shares == rank[:, 1:2]
                    top2 = above + tied*divide(2-above.sum(axis=1), tied.sum(axis=1))[:, None]
                    for mode in range(25):
                        fixed.append(dict(**info, mode=mode+1, **distribution(shares[:, mode])))
                        identities.append(dict(**info, mode=mode+1,
                                               top1_percent=100*top1[:, mode].mean() if len(shares) else np.nan,
                                               top2_inclusion_percent=100*top2[:, mode].mean() if len(shares) else np.nan))
                    for ci in np.unique(d['ci'][k]):
                        ck = k & (d['ci'] == ci)
                        for metric in PRIMARY:
                            per_class.append(dict(**info, class_idx=int(d['classes'][ci]), metric=metric,
                                                  **distribution(d['metrics'][ck, METRICS.index(metric)])))
                    if category != CATS[2]:
                        common = ((oldrank.class_set == name) & (oldrank.weight == w) &
                                  (oldrank.ris_min_coverage == t) & (oldrank.region == 'ris') &
                                  (oldrank.category == category))
                        prior = oldrank[common].sort_values('rank')
                        assert prior.n_defined.iloc[0] == k.sum()
                        np.testing.assert_allclose(rank.mean(axis=0), prior.mean_percent, atol=1e-9)
                        q = oldfixed[(oldfixed.class_set == name) & (oldfixed.weight == w) &
                                     (oldfixed.ris_min_coverage == t) & (oldfixed.region == 'ris') &
                                     (oldfixed.category == category)].iloc[0]
                        np.testing.assert_allclose(shares.mean(axis=0), q[[f'u{i}_mean_percent' for i in range(1,26)]].to_numpy(float), atol=1e-9)
                        q = oldidentity[(oldidentity.class_set == name) & (oldidentity.weight == w) &
                                        (oldidentity.ris_min_coverage == t) & (oldidentity.region == 'ris') &
                                        (oldidentity.category == category)]
                        np.testing.assert_allclose(100*top1.mean(axis=0), q[q['rank'] == 1].sort_values('mode').sample_percent, atol=1e-9)
                        np.testing.assert_allclose(100*top2.mean(axis=0), q[q['rank'] <= 2].groupby('mode').sample_percent.sum(), atol=1e-9)
                        checked += 1
    for filename, records in [('distributions', rows), ('fixed_mode_distributions', fixed),
                               ('mode_identity', identities), ('per_class_distributions', per_class)]:
        pd.DataFrame(records).to_csv(out/f'{filename}.csv', index=False)
    print(f'Validated {checked} cohorts against fixed, ranked, and identity CSVs.', flush=True)
    return pd.DataFrame(rows), pd.DataFrame(per_class)


class Bootstrap:
    """Crossed class/seed resampling, preserving all weight pairs in a replicate."""
    def __init__(self, d, repetitions, seed):
        rng = np.random.default_rng(seed)
        self.reps = repetitions
        self.seed_counts = rng.multinomial(10000, np.full(10000, 1/10000), size=repetitions).T.astype(float)
        self.class_counts = []
        for keep in (np.ones(50, bool), d['retained']):
            weights = np.zeros((50, repetitions))
            weights[keep] = rng.multinomial(keep.sum(), np.full(keep.sum(), 1/keep.sum()), size=repetitions).T
            self.class_counts.append(weights)

    def sums(self, row, seeds, values, n_groups):
        mat = sparse.csr_matrix((values, (row, seeds)), shape=(50*n_groups, 10000))
        sampled = (mat @ self.seed_counts).reshape(50, n_groups, self.reps)
        return np.stack([np.einsum('cgb,cb->gb', sampled, weights) for weights in self.class_counts])


def snapshot_bootstrap(d, boot, out):
    draws = np.empty((2, 3, 5, 4, len(BOOT_METRICS), boot.reps))
    counts = np.empty((2, 3, 5, 4, boot.reps))
    for ti, t in enumerate(THRESHOLDS):
        k = d['count'] > t*4096
        row = d['ci'][k].astype(int)*15 + d['wi'][k].astype(int)*3 + d['cat'][k]
        n = boot.sums(row, d['seed'][k], np.ones(k.sum()), 15).reshape(2, 5, 3, boot.reps)
        counts[:, ti, :, :3] = n
        counts[:, ti, :, 3] = n.sum(axis=2)
        for mi, metric in enumerate(BOOT_METRICS):
            s = boot.sums(row, d['seed'][k], d['metrics'][k, mi], 15).reshape(2, 5, 3, boot.reps)
            draws[:, ti, :, :3, mi] = divide(s, n)
            draws[:, ti, :, 3, mi] = divide(s.sum(axis=2), n.sum(axis=2))
        print(f'Bootstrap cross-sectional profiles, threshold {t:.0%}', flush=True)
    np.savez_compressed(out/'bootstrap_snapshot.npz', draws=draws, counts=counts,
                        metrics=BOOT_METRICS, weights=WEIGHTS, thresholds=THRESHOLDS, class_sets=SETS)
    return draws, counts


def contrasts_and_decomposition(d, summary, perclass, draws, bcounts, out):
    contrasts, decomposition, components, class_changes = [], [], [], []
    lookup = summary.set_index(['class_set', 'weight', 'threshold', 'category', 'metric'])
    for si, name in enumerate(SETS):
        for ti, t in enumerate(THRESHOLDS):
            for wa, wb in PAIRS:
                common = dict(class_set=name, threshold=t, weight_from=WEIGHTS[wa], weight_to=WEIGHTS[wb])
                for cat, category in enumerate((*CATS, 'all_colors')):
                    a, b = mask(d, si, wa, ti, cat), mask(d, si, wb, ti, cat)
                    for mi, metric in enumerate(BOOT_METRICS):
                        x, y = d['metrics'][a, mi], d['metrics'][b, mi]
                        ra = lookup.loc[(name, WEIGHTS[wa], t, category, metric)]
                        rb = lookup.loc[(name, WEIGHTS[wb], t, category, metric)]
                        pooled_sd = np.sqrt((x.var()+y.var())/2) if len(x) and len(y) else np.nan
                        contrasts.append(dict(**common, category=category, metric=metric,
                                              mean_from=ra['mean'], mean_to=rb['mean'], delta=rb['mean']-ra['mean'],
                                              median_from=ra['median'], median_to=rb['median'],
                                              ks_distance=ks_2samp(x, y, method='asymp').statistic if len(x) and len(y) else np.nan,
                                              wasserstein=wasserstein_distance(x, y) if len(x) and len(y) else np.nan,
                                              standardized_delta=(y.mean()-x.mean())/pooled_sd if np.isfinite(pooled_sd) and pooled_sd else np.nan,
                                              **interval(draws[si, ti, wb, cat, mi]-draws[si, ti, wa, cat, mi])))
                        if metric in PRIMARY:
                            q = perclass[(perclass.class_set == name) & (perclass.threshold == t) &
                                         (perclass.category == category) & (perclass.metric == metric)]
                            aclass = q[q.weight == WEIGHTS[wa]].set_index('class_idx')
                            bclass = q[q.weight == WEIGHTS[wb]].set_index('class_idx')
                            for c in aclass.index.intersection(bclass.index):
                                class_changes.append(dict(**common, category=category, metric=metric, class_idx=c,
                                                          n_from=aclass.loc[c, 'n'], n_to=bclass.loc[c, 'n'],
                                                          delta=bclass.loc[c, 'mean']-aclass.loc[c, 'mean']))
                for mi, metric in enumerate(BOOT_METRICS):
                    a = lookup.loc[(name, WEIGHTS[wa], t)].xs(metric, level='metric').loc[list(CATS)]
                    b = lookup.loc[(name, WEIGHTS[wb], t)].xs(metric, level='metric').loc[list(CATS)]
                    p0, p1 = a.sample_share.to_numpy(), b.sample_share.to_numpy()
                    m0, m1 = a['mean'].to_numpy(), b['mean'].to_numpy()
                    # The rare third category can be absent. Its contribution change is
                    # identifiable, but splitting an unobserved category mean is not.
                    mix_c = (p1[:2]-p0[:2])*(m0[:2]+m1[:2])/2
                    within_c = (p0[:2]+p1[:2])*(m1[:2]-m0[:2])/2
                    contrib0, contrib1 = p0*np.nan_to_num(m0), p1*np.nan_to_num(m1)
                    rare = contrib1[2]-contrib0[2]
                    delta = float(contrib1.sum()-contrib0.sum())
                    np.testing.assert_allclose(mix_c.sum()+within_c.sum()+rare, delta, atol=1e-10)
                    bp0 = divide(bcounts[si, ti, wa, :3], bcounts[si, ti, wa, 3])
                    bp1 = divide(bcounts[si, ti, wb, :3], bcounts[si, ti, wb, 3])
                    bm0, bm1 = draws[si, ti, wa, :3, mi], draws[si, ti, wb, :3, mi]
                    bmix = ((bp1[:2]-bp0[:2])*(bm0[:2]+bm1[:2])/2).sum(axis=0)
                    bwithin = ((bp0[:2]+bp1[:2])*(bm1[:2]-bm0[:2])/2).sum(axis=0)
                    brare = bp1[2]*np.nan_to_num(bm1[2])-bp0[2]*np.nan_to_num(bm0[2])
                    for term, value, bs in [('total', delta, draws[si, ti, wb, 3, mi]-draws[si, ti, wa, 3, mi]),
                                            ('mix', mix_c.sum(), bmix), ('within', within_c.sum(), bwithin), ('rare_category', rare, brare)]:
                        decomposition.append(dict(**common, metric=metric, term=term, value=value,
                                                  fraction_of_total=value/delta if abs(delta)>1e-12 else np.nan,
                                                  **interval(bs)))
                    for ci, cat in enumerate(CATS):
                        components.append(dict(**common, metric=metric, category=cat, share_from=p0[ci], share_to=p1[ci],
                                               mean_from=m0[ci], mean_to=m1[ci],
                                               mix_component=mix_c[ci] if ci < 2 else np.nan,
                                               within_component=within_c[ci] if ci < 2 else np.nan,
                                               total_contribution_change=contrib1[ci]-contrib0[ci]))
    for filename, rows in [('cross_sectional_changes', contrasts), ('mixture_decomposition', decomposition),
                           ('mixture_components', components), ('per_class_changes', class_changes)]:
        pd.DataFrame(rows).to_csv(out/f'{filename}.csv', index=False)


def paired(d, boot, out):
    records, transitions, selection, identity, class_rows, fixed_rows = [], [], [], [], [], []
    ci_grid, seed_grid = np.indices((50, 10000))
    for wa, wb in PAIRS:
        for ti, t in enumerate(THRESHOLDS):
            eligible_a = d['counts'][:, wa] > t*4096
            eligible_b = d['counts'][:, wb] > t*4096
            ca = np.where(eligible_a, d['categories'][:, wa], 3)
            cb = np.where(eligible_b, d['categories'][:, wb], 3)
            ia, ib = d['index'][:, wa], d['index'][:, wb]
            for si, name in enumerate(SETS):
                in_set = np.broadcast_to((d['retained'] if si else np.ones(50, bool))[:, None], ca.shape)
                for c0, label0 in enumerate((*CATS, 'below_threshold')):
                    for c1, label1 in enumerate((*CATS, 'below_threshold')):
                        n = int(((ca == c0) & (cb == c1) & in_set).sum())
                        transitions.append(dict(class_set=name, threshold=t, weight_from=WEIGHTS[wa], weight_to=WEIGHTS[wb],
                                                category_from=label0, category_to=label1, n=n,
                                                source_fraction=n/max(1, ((ca == c0)&in_set).sum()),
                                                target_fraction=n/max(1, ((cb == c1)&in_set).sum())))
            cohorts = {'all_high': eligible_a & eligible_b,
                       'stable_both': (ca == 0) & (cb == 0),
                       'stable_one_color': (ca == 1) & (cb == 1),
                       'one_to_both': (ca == 1) & (cb == 0),
                       'both_to_one': (ca == 0) & (cb == 1)}
            if wa == 0 and wb == 4:
                cohorts['both_all_five_weights'] = ((d['categories'] == 0) & (d['counts'] > t*4096)).all(axis=1)
            for cohort, keep in cohorts.items():
                aa, bb = ia[keep], ib[keep]
                assert (aa >= 0).all() and (bb >= 0).all()
                cidx, seeds = ci_grid[keep], seed_grid[keep]
                delta = d['metrics'][bb]-d['metrics'][aa]
                bn = boot.sums(cidx, seeds, np.ones(len(aa)), 1)[:, 0]
                bmean = {}
                for metric in PRIMARY:
                    mi = METRICS.index(metric)
                    bmean[metric] = divide(boot.sums(cidx, seeds, delta[:, mi], 1)[:, 0], bn)
                valid1 = ~(d['tie1'][aa] | d['tie1'][bb])
                valid2 = ~(d['tie2'][aa] | d['tie2'][bb])
                changed1 = d['order'][aa, 0] != d['order'][bb, 0]
                changed2 = (np.sort(d['order'][aa], axis=1) != np.sort(d['order'][bb], axis=1)).any(axis=1)
                for si, name in enumerate(SETS):
                    selected = d['retained'][cidx] if si else np.ones(len(aa), bool)
                    meta = dict(class_set=name, threshold=t, weight_from=WEIGHTS[wa], weight_to=WEIGHTS[wb], cohort=cohort)
                    for mi, metric in enumerate(METRICS):
                        v = delta[selected, mi]
                        row = dict(**meta, metric=metric, **distribution(v),
                                   mean_from=float(d['metrics'][aa[selected], mi].mean()) if selected.any() else np.nan,
                                   mean_to=float(d['metrics'][bb[selected], mi].mean()) if selected.any() else np.nan,
                                   fraction_increase=float((v > 0).mean()) if len(v) else np.nan,
                                   fraction_decrease=float((v < 0).mean()) if len(v) else np.nan,
                                   fraction_abs_gt5=float((np.abs(v) > 5).mean()) if len(v) else np.nan)
                        if metric in PRIMARY:
                            row.update(interval(bmean[metric][si]))
                            class_deltas = []
                            for c in np.unique(cidx[selected]):
                                q = selected & (cidx == c)
                                mean_delta = delta[q, mi].mean()
                                class_rows.append(dict(**meta, metric=metric, class_idx=int(d['classes'][c]), n=int(q.sum()), delta=mean_delta))
                                class_deltas.append(mean_delta)
                            row['n_classes'] = len(class_deltas)
                            row['fraction_classes_increase'] = np.mean(np.array(class_deltas) > 0) if class_deltas else np.nan
                            row['class_macro_delta'] = np.mean(class_deltas) if class_deltas else np.nan
                        records.append(row)
                    for mode in range(25):
                        fixed_rows.append(dict(**meta, mode=mode+1, **distribution(d['shares'][bb[selected], mode]-d['shares'][aa[selected], mode])))
                    for label, valid, changed in [('top1', valid1, changed1), ('top2_set', valid2, changed2)]:
                        v = selected & valid
                        identity.append(dict(**meta, identity=label, n=int(selected.sum()), n_unambiguous=int(v.sum()),
                                             n_tie_excluded=int((selected & ~valid).sum()),
                                             fraction_changed=float(changed[v].mean()) if v.any() else np.nan))
            # Exact accounting for changing membership of each category, using survivors as reference.
            for si, name in enumerate(SETS):
                in_set = np.broadcast_to((d['retained'] if si else np.ones(50, bool))[:, None], ca.shape)
                for cat, category in enumerate(CATS[:2]):
                    survivors = (ca == cat) & (cb == cat) & in_set
                    entrants = (ca != cat) & (cb == cat) & in_set
                    leavers = (ca == cat) & (cb != cat) & in_set
                    for metric in PRIMARY:
                        mi = METRICS.index(metric)
                        m0 = d['metrics'][ia[survivors], mi].mean()
                        m1 = d['metrics'][ib[survivors], mi].mean()
                        fe = entrants.sum()/(entrants.sum()+survivors.sum())
                        fl = leavers.sum()/(leavers.sum()+survivors.sum())
                        e = d['metrics'][ib[entrants], mi].mean() if entrants.any() else m1
                        l = d['metrics'][ia[leavers], mi].mean() if leavers.any() else m0
                        total = d['metrics'][ib[(cb == cat)&in_set], mi].mean()-d['metrics'][ia[(ca == cat)&in_set], mi].mean()
                        np.testing.assert_allclose(total, m1-m0+fe*(e-m1)-fl*(l-m0), atol=1e-10)
                        selection.append(dict(class_set=name, threshold=t, weight_from=WEIGHTS[wa], weight_to=WEIGHTS[wb],
                                              category=category, metric=metric, total_delta=total, survivor_delta=m1-m0,
                                              entrant_effect=fe*(e-m1), leaver_effect=-fl*(l-m0),
                                              survivor_n=int(survivors.sum()), entrant_n=int(entrants.sum()), leaver_n=int(leavers.sum()),
                                              entrant_fraction=fe, leaver_fraction=fl,
                                              survivor_mean_from=m0, survivor_mean_to=m1, entrant_mean_to=e, leaver_mean_from=l))
            print(f'Paired w={WEIGHTS[wa]:g}->{WEIGHTS[wb]:g}, threshold {t:.0%}', flush=True)
    for filename, rows in [('paired_changes', records), ('transitions', transitions), ('selection_decomposition', selection),
                           ('paired_identity_changes', identity), ('paired_per_class_changes', class_rows), ('paired_fixed_mode_changes', fixed_rows)]:
        pd.DataFrame(rows).to_csv(out/f'{filename}.csv', index=False)


def plots(summary, out):
    colors = {'all_colors': '#333333', CATS[0]: '#0072b2', CATS[1]: '#d55e00'}
    labels = {'all_colors': 'All RIS', CATS[0]: 'Both', CATS[1]: 'One-color'}
    for name in SETS:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for ti, t in enumerate(THRESHOLDS):
            for ri, metric in enumerate(('top2', 'neff')):
                ax = axes[ri, ti]
                for cat in (CATS[1], CATS[0], 'all_colors'):
                    q = summary[(summary.class_set == name) & (summary.threshold == t) &
                                (summary.category == cat) & (summary.metric == metric)].sort_values('weight')
                    ax.plot(q.weight, q['mean'], 'o-', color=colors[cat], label=labels[cat])
                    if cat != 'all_colors':
                        ax.fill_between(q.weight, q.p25, q.p75, color=colors[cat], alpha=.12)
                        ax.plot(q.weight, q['median'], ':', color=colors[cat], lw=1)
                ax.set_title(f'RIS area >{t:.0%}')
                ax.set_ylabel('Top-2 signed share (%)' if metric == 'top2' else 'Unsigned effective modes (1-25)')
                ax.set_xticks(WEIGHTS)
                ax.spines[['top', 'right']].set_visible(False)
                ax.grid(alpha=.15)
                if ri: ax.set_xlabel('CFG weight')
        axes[0, 0].legend(frameon=False)
        fig.suptitle(f'RIS eigenmode composition: {name}\nSolid: sample mean; dotted: median; bands: sample interquartile range')
        fig.tight_layout()
        for ext in ('png', 'pdf'):
            fig.savefig(out/f'composition_distributions_{name}.{ext}', dpi=170)
        plt.close(fig)
    paired = pd.read_csv(out/'paired_changes.csv')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for si, name in enumerate(SETS):
        for ti, t in enumerate(THRESHOLDS):
            ax = axes[si, ti]
            q = paired[(paired.class_set == name) & (paired.threshold == t) & (paired.cohort == 'stable_both') &
                       (paired.weight_from == 1) & (paired.weight_to == 3.5)]
            for j, metric in enumerate(('top2', 'u1', 'neff')):
                r = q[q.metric == metric].iloc[0]
                ax.plot([j, j], [r.p10, r.p90], color='#bbbbbb', lw=7)
                ax.plot([j, j], [r.p25, r.p75], color='#0072b2', lw=7)
                ax.scatter(j, r['median'], marker='_', color='white', s=100, zorder=3)
                ax.scatter(j, r['mean'], marker='o', color='#d55e00', s=28, zorder=4)
            ax.axhline(0, color='black', lw=.8)
            ax.set_xticks(range(3), ['Top-2 (pp)', 'u1 (pp)', 'Neff (modes)'])
            ax.set_title(f'{name}: RIS >{t:.0%}, N={int(q.iloc[0].n):,}')
            ax.set_ylabel('Paired change: w=3.5 minus w=1')
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Same class/seed, Both at both weights\nGray: 10-90%; blue: IQR; white: median; orange: mean. Sample ranges, not confidence intervals.')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out/f'paired_both_distribution.{ext}', dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, default=ROOT/'eigenmode_weight_composition_audit')
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=20260913)
    p.add_argument('--resume', action='store_true', help='Reuse this run\'s completed summary and bootstrap snapshot stages.')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    d = load(args.results_root)
    boot = Bootstrap(d, args.bootstrap, args.seed)
    if args.resume:
        prior = json.loads((args.output/'manifest.json').read_text())
        assert prior['bootstrap_seed'] == args.seed and prior['bootstrap_repetitions'] == args.bootstrap
        assert prior['sources'] == d['sources'], 'Inputs differ from the completed run; run without --resume.'
        summary = pd.read_csv(args.output/'distributions.csv')
        perclass = pd.read_csv(args.output/'per_class_distributions.csv')
        with np.load(args.output/'bootstrap_snapshot.npz') as z:
            draws, counts = z['draws'], z['counts']
            assert draws.shape == (2, 3, 5, 4, len(BOOT_METRICS), args.bootstrap)
        print('Resumed completed summaries and snapshot bootstrap.', flush=True)
    else:
        summary, perclass = summarize(d, args.results_root, args.output)
        draws, counts = snapshot_bootstrap(d, boot, args.output)
    contrasts_and_decomposition(d, summary, perclass, draws, counts, args.output)
    paired(d, boot, args.output)
    plots(summary, args.output)
    manifest = dict(weights=WEIGHTS, thresholds=THRESHOLDS, categories=CATS, metrics=METRICS,
                    bootstrap_metrics=BOOT_METRICS, bootstrap_repetitions=args.bootstrap, bootstrap_seed=args.seed,
                    bootstrap='Independent multinomial resampling of classes and common seeds; product multiplicities; paired weights share draws; percentile 95% CIs.',
                    class_sets={name: d['classes'][d['retained'] if si else np.ones(50, bool)].tolist() for si, name in enumerate(SETS)},
                    high_ris_records=len(d['wi']), sources=d['sources'],
                    exact_top1_ties=int(d['tie1'].sum()), exact_top2_boundary_ties=int(d['tie2'].sum()),
                    runtime_seconds=time.monotonic()-start,
                    validation='Source sizes/mtimes, seeds/configs, high-RIS cache partition, 90 fixed/ranked/identity cohort reproductions, exact mixture and membership decompositions passed.',
                    units='All signed shares and unsigned_top2 in percent; neff in modes; changes in percentage points or modes.',
                    cautions=['Signed shares are not probabilities, variance explained, or causal effects.',
                              'Unsigned neff normalizes only the measured 25 component L1 magnitudes.',
                              'Paired RIS masks change with weight; no fixed-pixel intervention.',
                              '95% CIs are pointwise and descriptive, not multiplicity-adjusted.',
                              'Classes are an available panel, not a random ImageNet sample; retained set is fixed, not reselected in bootstrap.',
                              'Paired identity comparisons exclude exact rank-boundary ties; snapshot identities split ties fractionally.'])
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Done in {time.monotonic()-start:.1f}s: {args.output}', flush=True)


if __name__ == '__main__':
    main()
