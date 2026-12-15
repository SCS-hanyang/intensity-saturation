#!/usr/bin/env python3
"""Package stored measurements and reproduce the all-RIS 50-class centered grid."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from plot_cfg_weight_projection_ris import (
    ClassStatistics, SIGNED_EDGES, arrow_magnitude_scales,
    plot_class_grid, save_per_class_table,
)
ROOT = Path('/path/to/workspace/Linear_CFG/edm/initial_noise_and_saturation_with_Linera_CFG/code/run_analysis.py').parents[1]
SOURCE = ROOT.parent / 'ris_and_initial_noise_correlation' / 'results'
WEIGHTS = (1., 2., 2.5, 3., 3.5)
RANKS = (1, 2, 3, 4, 5)
STEM = 'main_projection_ris_cfg_weights_w1_reference_2_2p5_3_3p5_50_classes_centered_arrows_scaled'


def prepare():
    data = ROOT / 'data'
    data.mkdir(parents=True, exist_ok=True)
    sources = []
    def track(path):
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        return path
    reference = json.loads(track(SOURCE / 'u1_direction_one_color_50classes/manifest.json').read_text())
    classes = reference['classes']
    assert len(classes) == len(set(classes)) == 50
    arrows = pd.read_csv(track(SOURCE / 'tables/u1_one_color_50classes_arrows.csv'))
    old_arrows = pd.read_csv(track(SOURCE / 'tables/cfg_weight_projection_ris_direction_arrows_scaled.csv'))
    old_classes = sorted(old_arrows.class_idx.unique().tolist())
    assert sorted(set(classes) - set(old_classes)) == [534, 535, 555]
    arrow_check = arrows.merge(old_arrows, on=['class_idx', 'rank'], suffixes=('_new', '_old'))
    assert len(arrow_check) == 235
    for key in ['mean_shift', 'lambda_difference']:
        np.testing.assert_allclose(arrow_check[key+'_new'], arrow_check[key+'_old'], atol=1e-8)
    arrows[['class_idx', 'rank', 'mean_shift', 'lambda_difference']].to_csv(data/'arrows.csv', index=False)
    audit = []
    for c in classes:
        with np.load(track(SOURCE / f'cfg_weight_signed_ris_balance/raw/class_{c:03d}.npz')) as d:
            np.testing.assert_array_equal(d['weights'], WEIGHTS)
            assert int(d['class_idx']) == c and float(d['pixel_threshold']) == .95
            absolute, white, black = [d[k].copy() for k in ['absolute_count','white_count','black_count']]
        with np.load(track(SOURCE / f'top20_ode_variance/class_{c:03d}_projections.npz')) as d:
            seeds = d['seeds'].copy()
            z = d['initial_centered'][:, :5].astype(float) / reference['sigma_T']
        np.testing.assert_array_equal(seeds, np.arange(10000))
        error = None
        if c in old_classes:
            with np.load(track(SOURCE / f'raw/class_{c:03d}.npz')) as d:
                np.testing.assert_array_equal(d['seed_values'], seeds)
                np.testing.assert_array_equal(d['top_ranks'], RANKS)
                original_z = d['z_top'].astype(float) - d['mu_projection_top'].astype(float)[None,:]/float(d['sigma_t'])
            error = float(np.max(abs(z-original_z)))
            np.testing.assert_allclose(z, original_z, atol=3e-5)
            # Preserve original bin membership and curve values exactly.
            z = original_z
            with np.load(track(SOURCE / f'cfg_ris/cfg_ris_mask_prediction/raw/class_{c:03d}.npz')) as d:
                wi = [np.flatnonzero(np.isclose(d['weights'],w)).item() for w in WEIGHTS]
                ti = np.flatnonzero(np.isclose(d['ris_thresholds'],.95)).item()
                np.testing.assert_array_equal(absolute, d['actual_count'][wi,ti])
                np.testing.assert_array_equal(seeds, d['seeds'])
        with np.load(track(SOURCE / f'u1_direction_one_color_50classes/projection_{c:03d}.npz')) as d:
            np.testing.assert_array_equal(seeds,d['seeds'])
            np.testing.assert_allclose(z[:,0],d['z_normalized'],atol=3e-5)
        assert z.shape == (10000,5) and np.isfinite(z).all()
        assert absolute.shape == (5,10000) and np.all(absolute <= 4096)
        assert np.all(white.astype(int)+black <= absolute)
        np.savez_compressed(data/f'class_{c:03d}.npz', class_idx=c, seeds=seeds,
            weights=WEIGHTS, ranks=RANKS, alpha=.95, sigma_T=reference['sigma_T'],
            z_centered=z, absolute_count=absolute, white_count=white, black_count=black)
        audit.append(dict(class_idx=c,original_projection_max_error=error,original_counts_exact=c in old_classes))
    manifest = dict(classes=classes,added_classes=[534,535,555],weights=WEIGHTS,n_per_class=10000,
        sigma_T=reference['sigma_T'],alpha=.95,original_classes=old_classes,
        definition='Mean of count(all RGB abs(x)>0.95)/4096 over ALL samples in each centered projection bin; no composition filter.',
        raw_image_validation='Original /path/to/outputs/Covariance_ImageNetGenerated unavailable in this environment. Reused stored per-image measurements; no new raw-image evaluation performed.',
        arrow_scaling='Separate min/max absolute magnitudes across all 250 panels, mapped to 0.5..1.5.',
        projection_validation=audit,sources=sources)
    (data/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def main():
    if not (ROOT/'data/manifest.json').exists():
        prepare()
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    out=ROOT/'results'
    for part in ['figures','tables']:
        (out/part).mkdir(parents=True,exist_ok=True)
    stats=[]; overall=[]
    for c in manifest['classes']:
        with np.load(ROOT/f'data/class_{c:03d}.npz') as d:
            z=d['z_centered']; coverage=d['absolute_count'].astype(float)/4096
            np.testing.assert_array_equal(d['weights'],WEIGHTS)
        bins=[np.digitize(z[:,i],SIGNED_EDGES[1:-1]) for i in range(5)]
        count=np.stack([np.bincount(b,minlength=14) for b in bins])
        zsum=np.stack([np.bincount(b,weights=z[:,i],minlength=14) for i,b in enumerate(bins)])
        sums=np.stack([[np.bincount(b,weights=y,minlength=14) for b in bins] for y in coverage])
        np.testing.assert_array_equal(count.sum(1),np.full(5,10000))
        np.testing.assert_allclose(sums.sum(2),np.repeat(coverage.sum(1)[:,None],5,axis=1))
        stats.append(ClassStatistics(c,len(z),count,zsum,sums,coverage.sum(1)))
        for wi,w in enumerate(WEIGHTS):
            overall.append(dict(class_idx=c,weight=w,n_samples=len(z),mean_coverage=float(coverage[wi].mean())))
    table=pd.read_csv(ROOT/'data/arrows.csv')
    assert len(table)==250 and not table.duplicated(['class_idx','rank']).any()
    for key in ['mean_shift','lambda_difference']:
        table[key+'_length_scale']=arrow_magnitude_scales(table[key].to_numpy())
    table.to_csv(out/'tables/direction_arrows.csv',index=False)
    arrows={(int(r.class_idx),int(r.rank)):(r.mean_shift,r.lambda_difference) for r in table.itertuples()}
    save_per_class_table(out/'tables/projection_ris_bins_per_class.csv',stats,WEIGHTS,RANKS,.95)
    df=pd.DataFrame(overall)
    df.to_csv(out/'tables/coverage_per_class.csv',index=False)
    df.groupby('weight').agg(n_classes=('class_idx','nunique'),n_samples=('n_samples','sum'),mean_coverage=('mean_coverage','mean')).to_csv(out/'tables/coverage_overall.csv')
    plot_class_grid(out/'figures'/STEM,stats,WEIGHTS,RANKS,.95,
        center_projections=True,direction_arrows=arrows,scale_arrow_magnitudes=True,
        magnitude_note_override='\nLengths: 0.5-1.5x; separate global scales over all 250 panels; labels: signed values')
    (out/'validation.json').write_text(json.dumps(dict(classes=50,panels=250,samples_per_weight=500000,
        original_47_counts_exact=True,original_47_projection_and_bin_values_preserved=True,
        all_bins_partition_samples=True,all_bin_sums_equal_total_coverage=True,
        raw_images_remeasured=False),indent=2)+'\n')
    print(df.groupby('weight').mean(numeric_only=True)['mean_coverage'].to_string(),flush=True)

if __name__=='__main__':
    main()
