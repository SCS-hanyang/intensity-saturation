#!/usr/bin/env python3
"""Two-row CFG projection plot with per-weight composition and all-sample means."""
import json
import math
import numpy as np
import torch
from plot_cfg_weight_projection_ris import (
    SCRIPT_DIR, SIGNED_EDGES, ClassStatistics, summarize, save_tables,
    weight_styles, plt, PercentFormatter,
)
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_modes, load_mean

ROOT = SCRIPT_DIR / 'results'
WEIGHTS = (1., 2., 2.5, 3., 3.5)
RANKS = (1, 2, 3, 4, 5)
STEM = 'main_projection_ris_cfg_weights_one_color_vs_coexistence_50classes'


def load_projections(c, sources):
    path = ROOT / 'raw' / f'class_{c:03d}.npz'
    if path.exists():
        with np.load(path) as d:
            np.testing.assert_array_equal(d['top_ranks'], RANKS)
            return d['z_top'].astype(float), d['seed_values'].copy()
    # Undo the centering of the existing top-20 cache: z = (q + u^T mu)/sigma.
    basis, _ = load_modes(DATA_ROOT / f'class_{c}/covariance.pt')
    mu = load_mean(DATA_ROOT / f'class_{c}/mean.pt')
    shift = (torch.as_tensor(mu).float() @ torch.from_numpy(basis)).double().numpy()
    sigma = sources[c]['sigma_max']
    with np.load(ROOT / 'top20_ode_variance' / f'class_{c:03d}_projections.npz') as d:
        z = (d['initial_centered'][:, :5] + shift) / sigma
        seeds = d['seeds'].copy()
    with np.load(ROOT / 'u1_direction_one_color_50classes' / f'projection_{c:03d}.npz') as d:
        np.testing.assert_array_equal(seeds, d['seeds'])
        np.testing.assert_allclose(z[:, 0] - shift[0] / sigma, d['z_normalized'], atol=3e-5)
    return z, seeds


def main():
    torch.set_num_threads(4)
    manifest = json.loads((ROOT / 'cfg_weight_signed_ris_balance_50classes_manifest.json').read_text())
    classes = manifest['common_class_ids']
    assert len(classes) == len(set(classes)) == 50
    sources = {s['class_idx']: s for s in json.loads((ROOT / 'top20_ode_variance/manifest.json').read_text())['sources']}
    statistics = [[], []]
    nb = len(SIGNED_EDGES) - 1
    for c in classes:
        z, seeds = load_projections(c, sources)
        np.testing.assert_array_equal(seeds, np.arange(10000))
        assert z.shape == (10000, 5) and np.isfinite(z).all()
        with np.load(ROOT / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz') as d:
            np.testing.assert_array_equal(d['weights'], WEIGHTS)
            assert int(d['class_idx']) == c and float(d['pixel_threshold']) == .95
            absolute, white, black = [d[k].astype(np.int64) for k in ('absolute_count', 'white_count', 'black_count')]
        assert absolute.shape == (5, len(seeds))
        assert np.all(white + black <= absolute) and np.all(absolute <= 4096)
        # Audit image availability and cached counts at fixed sample positions.
        ids = np.array([0, 4999, 9999])
        for wi, w in enumerate(WEIGHTS):
            images = np.load(DATA_ROOT / f'class_{c}/cfg_samples/cfg/w{w:g}/final.npy', mmap_mode='r')
            assert images.shape == (10000, 3, 64, 64)
            x = np.asarray(images[ids], dtype=np.float32)
            for expected, mask in [(absolute[wi, ids], (abs(x) > .95).all(1)),
                                   (white[wi, ids], (x > .95).all(1)),
                                   (black[wi, ids], (x < -.95).all(1))]:
                np.testing.assert_array_equal(expected, mask.sum((1, 2)))
        major, minor = np.maximum(white, black), np.minimum(white, black)
        masks = [(major > 0) & (20 * minor < major), (major > 0) & (20 * minor >= major)]
        assert np.all(masks[0].astype(int) + masks[1] + (major == 0) == 1)
        coverage = absolute / 4096.
        np.testing.assert_allclose(coverage*masks[0] + coverage*masks[1] + coverage*(major == 0), coverage)
        bins = [np.digitize(z[:, ri], SIGNED_EDGES[1:-1]) for ri in range(5)]
        count = np.stack([np.bincount(b, minlength=nb) for b in bins])
        zsum = np.stack([np.bincount(b, weights=z[:, ri], minlength=nb) for ri, b in enumerate(bins)])
        for row, mask in enumerate(masks):
            component = coverage * mask
            sums = np.stack([np.stack([np.bincount(b, weights=y, minlength=nb) for b in bins]) for y in component])
            np.testing.assert_allclose(sums.sum(2), np.repeat(component.sum(1)[:, None], 5, axis=1))
            statistics[row].append(ClassStatistics(c, len(seeds), count, zsum, sums, component.sum(1)))
        print(f'[validated] class {c:03d}', flush=True)
    summaries = [summarize(s, bootstrap=2000, seed=20260904) for s in statistics]
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.8), sharex=True, sharey=True)
    styles = weight_styles(WEIGHTS)
    handles = []
    maximum = max(float(np.nanmax(s['mean_coverage_ci_high'])) for s in summaries)
    ymax = min(1., max(.05, math.ceil(maximum * 1.04 * 20) / 20))
    for row, (name, summary) in enumerate(zip(['one color', 'coexistence'], summaries)):
        for ri, rank in enumerate(RANKS):
            ax = axes[row, ri]
            x = summary['mean_z'][ri]
            for wi, style in enumerate(styles):
                ax.fill_between(x, summary['mean_coverage_ci_low'][wi, ri], summary['mean_coverage_ci_high'][wi, ri], color=style['color'], alpha=.07)
                line, = ax.plot(x, summary['mean_coverage'][wi, ri], **style, lw=1.9, marker='o', markersize=3, markeredgewidth=0)
                if row == ri == 0:
                    handles.append(line)
            for threshold in [-2, 2]:
                ax.axvline(threshold, color='.58', ls=':', lw=1)
            ax.set(xlim=(-3.5, 3.5), ylim=(0, ymax), title=rf'$u_{{{rank}}}$', xlabel=rf'$z_{{{rank}}}=u_{{{rank}}}^\top x_T/\sigma_T$')
            ax.tick_params(labelbottom=True)
            ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
            ax.grid(axis='y', alpha=.16)
            if ri == 0:
                ax.set_ylabel(f'{name}\nmean RIS coverage')
        slug = name.replace(' ', '_')
        save_tables(ROOT/'tables'/f'{STEM}_{slug}_bins.csv', ROOT/'tables'/f'{STEM}_{slug}_overall.csv', statistics[row], WEIGHTS, RANKS, .95, summary)
    fig.suptitle('Mean RIS coverage vs. initial-noise projection across CFG weights\n50 classes, 10,000 matched seeds/class; absolute RGB threshold $\\alpha=0.95$; shading: 95% class-bootstrap CI', y=.99, fontsize=14)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .91), ncol=5, frameon=False)
    fig.text(.5, .025, 'Mean of coverage × type indicator over ALL samples in each bin. Type at each weight: one color < 5%; coexistence ≥ 5% (minor/major).', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, .85), h_pad=2)
    for ext in ['png', 'pdf']:
        fig.savefig(ROOT/'figures'/f'{STEM}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    (ROOT/'tables'/f'{STEM}.json').write_text(json.dumps(dict(
        class_ids=classes, weights=WEIGHTS, samples_per_weight=500000, alpha=.95,
        denominator='all samples in each projection bin', composition='classified separately at each CFG weight; minor/major <0.05 for one color, >=0.05 for coexistence; max(B,W)=0 excluded from both numerators',
        projection='u_i^T x_T / sigma_T, uncentered', bootstrap=2000, bootstrap_seed=20260904,
        validation='50 classes and all 250 image shapes verified; three images per class/weight match absolute/black/white count caches; seed arrays checked; category partition and bin sums checked; added-class u1 matches independent cache',
    ), indent=2)+'\n')
    print(ROOT/'figures'/f'{STEM}.png')


if __name__ == '__main__':
    main()
