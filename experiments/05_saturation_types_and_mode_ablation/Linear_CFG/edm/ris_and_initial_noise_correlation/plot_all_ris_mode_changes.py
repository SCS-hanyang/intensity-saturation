#!/usr/bin/env python3
"""Plot all-RIS changes >=10 pp in the original raw/centered scatter style."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from analyze_cfg_weight_signed_ris_balance import valid_cache, WEIGHTS
from analyze_sample_ris_mode_changes import correlation
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_mean, load_modes

R = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_all_ris_mode_changes.py').parent / 'results'
OUT = R / 'sample_ris_mode_changes/sample_ris_mode_changes_thresholds_all_ris'


def main():
    torch.set_num_threads(4)
    classes = json.loads((R / 'sample_ris_mode_changes/manifest.json').read_text())['available_classes']
    blocks = []
    for c in classes:
        cache = R / 'cfg_weight_signed_ris_balance/raw' / f'class_{c:03d}.npz'
        assert valid_cache(cache, c, WEIGHTS, .95)
        with np.load(cache) as d:
            a = d['absolute_count'][:2].astype(np.int64)
        path = R / 'empirical_cfg_arrows/projections' / f'class_{c:03d}.npz'
        if not path.exists():
            path = R / 'empirical_ris_accuracy_50classes/projections' / f'class_{c:03d}.npz'
        with np.load(path) as d:
            seeds, p1, p2 = d['seeds'], d['w1'], d['w2']
            if p1.ndim == 2:
                p1, p2 = p1[:, 0], p2[:, 0]
        np.testing.assert_array_equal(seeds, np.arange(10000))
        assert a.shape == (2, len(seeds)) and p1.shape == p2.shape == seeds.shape
        delta = 100 * (a[1] - a[0]) / 4096
        selected = abs(delta) >= 10
        basis, _ = load_modes(DATA_ROOT / f'class_{c}/covariance.pt')
        mu = float(load_mean(DATA_ROOT / f'class_{c}/mean.pt') @ basis[:, 0].astype(float))
        blocks.append(pd.DataFrame(dict(
            class_idx=c, seed=seeds[selected], delta_ris_pp=delta[selected],
            delta_magnitude=(abs(p2) - abs(p1))[selected],
            centered_delta_magnitude=(abs(p2 - mu) - abs(p1 - mu))[selected])))
    df = pd.concat(blocks, ignore_index=True)
    assert not df.duplicated(['class_idx', 'seed']).any()
    assert np.isfinite(df.to_numpy()).all()
    prior = pd.read_csv(OUT / 'summary.csv').query("threshold_pp == 10 and group == 'all'").iloc[0]
    assert len(df) == prior.n
    assert (df.delta_ris_pp * df.delta_magnitude > 0).sum() == prior.correct
    old = pd.read_csv(R / 'sample_ris_mode_changes/selected_samples.csv').set_index(['class_idx', 'seed'])
    check = df.set_index(['class_idx', 'seed']).loc[old.index]
    for col in ('delta_ris_pp', 'delta_magnitude', 'centered_delta_magnitude'):
        np.testing.assert_allclose(check[col], old[col], rtol=1e-12, atol=1e-12)
    summaries = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, prefix, title in zip(axes, ('', 'centered_'), ('Raw top-mode magnitude', 'Class-centered top-mode magnitude')):
        x, y = df.delta_ris_pp, df[prefix + 'delta_magnitude']
        correct = x * y > 0
        df[prefix + 'correct'] = correct
        r, rho = correlation(x.to_numpy(), y.to_numpy())
        accuracy = 100 * correct.mean()
        summaries.append(dict(mode='raw' if not prefix else 'class_centered', n=len(df),
                              correct=int(correct.sum()), accuracy_pct=accuracy, pearson_r=r, spearman_rho=rho))
        for flag, color, label in [(False, '#d55e00', 'Incorrect'), (True, '#0072b2', 'Correct')]:
            mask = correct == flag
            ax.scatter(x[mask], y[mask], s=5, alpha=.22, color=color,
                       label=f'{label} (n={mask.sum():,})', rasterized=True, edgecolors='none')
        ax.axhline(0, color='gray', lw=.8)
        ax.axvline(0, color='gray', lw=.8)
        ax.set_xlabel('RIS area change w2 - w1 (percentage points)')
        ax.set_ylabel('Top-mode magnitude change w2 - w1')
        ax.set_title(f'{title}\nPearson r={r:.3f}; Spearman rho={rho:.3f}; accuracy={accuracy:.1f}%')
        ax.legend(markerscale=3, loc='best')
        ax.grid(alpha=.12)
    fig.suptitle(f'{len(classes)} available classes; all RIS (no color filter); |RIS change| >= 10 pp\n'
                 f'{len(df):,} paired samples; no downsampling or axis trimming')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'scatter_ris_vs_top_mode.{ext}', dpi=200)
    plt.close(fig)
    df.to_csv(OUT / 'scatter_selected_samples.csv.gz', index=False, compression='gzip')
    pd.DataFrame(summaries).to_csv(OUT / 'scatter_summary.csv', index=False)
    print(pd.DataFrame(summaries).to_string(index=False))
    print(OUT / 'scatter_ris_vs_top_mode.png')


if __name__ == '__main__':
    main()
