#!/usr/bin/env python3
"""Separate rank reversals from univariate curvature in saved EDM coefficients.

Runs within each class/mode (never pools different scales before fitting).
Five seed-shuffled folds are shared by all models and classes. Report pooled
out-of-fold R2, not training R2. Isotonic regression is increasing with clipped
extrapolation. Class bands are descriptive 10th--90th percentiles, not CIs.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/path/to/workspace/Linear_CFG/edm/eigenvectors_linearity/analyze_monotonicity.py').parent
MODELS = ('proportional', 'linear', 'quadratic', 'cubic', 'isotonic')


def tie_pairs(x):
    _, counts = np.unique(x, return_counts=True, axis=0)
    return np.sum(counts * (counts - 1) // 2)


def ordering(x, y):
    tau = kendalltau(x, y).statistic
    total = len(x) * (len(x) - 1) // 2
    tx, ty = tie_pairs(x), tie_pairs(y)
    joint = tie_pairs(np.column_stack((x, y))) if tx and ty else 0
    comparable = total - tx - ty + joint
    # tau_b = (concordant-discordant)/sqrt((total-tx)*(total-ty)).
    discordant = (comparable - tau * np.sqrt(float(total-tx)*(total-ty))) / 2
    return dict(spearman=float(spearmanr(x, y).statistic), kendall=float(tau),
                inversion=float(discordant / comparable))


def fit_predict(x, y, xt):
    mean, std = x.mean(), x.std()
    v = np.polynomial.polynomial.polyvander((x-mean)/std, 3)
    vt = np.polynomial.polynomial.polyvander((xt-mean)/std, 3)
    pred = {'proportional': xt * (x@y)/(x@x)}
    for degree, name in enumerate(MODELS[1:4], start=1):
        coef = np.linalg.lstsq(v[:, :degree+1], y, rcond=None)[0]
        pred[name] = vt[:, :degree+1] @ coef
    pred['isotonic'] = IsotonicRegression(increasing=True, out_of_bounds='clip').fit(x, y).predict(xt)
    return pred


def evaluate(x, y, folds):
    pred = {name: np.empty_like(y) for name in MODELS}
    for train, test in folds:
        fitted = fit_predict(x[train], y[train], x[test])
        for name in MODELS:
            pred[name][test] = fitted[name]
    total = np.sum((y-y.mean())**2)
    result = ordering(x, y)
    for name in MODELS:
        result[f'cv_r2_{name}'] = 1 - np.sum((y-pred[name])**2)/total
    for name in MODELS[2:]:
        result[f'delta_{name}'] = result[f'cv_r2_{name}']-result['cv_r2_linear']
    result['cubic_residual_recovery'] = result['delta_cubic']/(1-result['cv_r2_linear'])
    result['train_r2_linear'] = np.corrcoef(x, y)[0, 1]**2
    # Derivative diagnostic is limited to the central observed 98% of x.
    center, scale = x.mean(), x.std()
    xs = (x-center)/scale
    coef = np.polynomial.polynomial.polyfit(xs, y, 3)
    grid = np.linspace(*np.quantile(xs, [.01, .99]), 1000)
    deriv = coef[1] + 2*coef[2]*grid + 3*coef[3]*grid**2
    result['cubic_increasing_central98'] = float(np.all(deriv >= 0))
    return result


def band(ax, table, metric, label):
    grouped = table.groupby('rank')[metric]
    mid = grouped.mean()
    line, = ax.plot(mid.index, mid.values, label=label)
    ax.fill_between(mid.index, grouped.quantile(.1).values, grouped.quantile(.9).values,
                    color=line.get_color(), alpha=.12)


def figures(frame, out, files):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for kind, label in [('signed', 'signed z -> a'), ('magnitude', '|z| -> |a|')]:
        sub = frame[frame.kind == kind]
        band(axes[0, 0], sub, 'spearman', label)
        band(axes[0, 1], sub, 'inversion', label)
    axes[0, 0].set(title='Rank correlation', ylabel='Spearman rho')
    axes[0, 1].set(title='Pairs with reversed ordering (ties excluded)', ylabel='Fraction of pairs')
    for ax, kind in zip(axes[1], ['signed', 'magnitude']):
        sub = frame[frame.kind == kind]
        for model in MODELS[1:]:
            band(ax, sub, f'cv_r2_{model}', model)
        ax.set(title=f'{kind}: 5-fold out-of-fold prediction', ylabel='R2')
    for ax in axes.flat:
        ax.set_xlabel('Eigenmode rank')
        ax.legend(fontsize=9)
        ax.grid(alpha=.2)
    fig.suptitle('Monotonicity vs curvature | class means and 10-90% class bands')
    fig.tight_layout()
    fig.savefig(out/'summary.png', dpi=180)
    plt.close(fig)
    # Use the class closest to the across-class mean Spearman profile.
    mag = frame[frame.kind == 'magnitude']
    pivot = mag.pivot(index='class_idx', columns='rank', values='spearman')
    selected = int(((pivot-pivot.mean())**2).mean(axis=1).idxmin())
    data = np.load(files[selected])
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for col, rank in enumerate([1, 10, 25, 50]):
        x, y = data['alignment'][:, rank-1].astype(float), data['coeff_gen'][:, rank-1].astype(float)
        y /= np.sqrt(np.mean(y*y))
        for row, kind in enumerate(['signed', 'magnitude']):
            xx, yy = (x, y) if row == 0 else (abs(x), abs(y))
            ax = axes[row, col]
            ax.hexbin(xx, yy, gridsize=65, mincnt=1, bins='log', cmap='Blues', rasterized=True)
            grid = np.linspace(*np.quantile(xx, [.002, .998]), 300)
            fit = fit_predict(xx, yy, grid)
            for model, color in [('linear', '#e69f00'), ('cubic', '#d55e00'), ('isotonic', '#009e73')]:
                ax.plot(grid, fit[model], label=model, color=color, lw=1.8)
            inds = np.array_split(np.argsort(xx), 20)
            bx = np.array([xx[i].mean() for i in inds])
            lo, hi = np.array([np.quantile(yy[i], [.1, .9]) for i in inds]).T
            ax.plot(bx, lo, '--', color='gray', lw=1, label='bin 10/90%')
            ax.plot(bx, hi, '--', color='gray', lw=1)
            ax.set(title=f'Rank {rank}', xlabel='z' if row == 0 else '|z|',
                   ylabel='a / RMS(a)' if row == 0 else '|a| / RMS(a)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f'Class {selected}: representative rank-correlation profile | curves fitted on full data for display')
    fig.tight_layout()
    fig.savefig(out/'representative_scatter.png', dpi=180)
    plt.close(fig)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    args = parser.parse_args()
    out = args.results/'monotonicity'
    out.mkdir(parents=True, exist_ok=True)
    files = {int(p.name.split('_')[1]): p for p in sorted((args.results/'per_class').glob('class_*_coeffs.npz'))}
    rows, bins, controls = [], [], []
    sample_counts = {}
    max_error = 0.
    for count, (class_idx, path) in enumerate(files.items(), 1):
        data = np.load(path)
        z, a, ap = (data[k].astype(float) for k in ['alignment', 'coeff_gen', 'coeff_pred'])
        assert z.shape == a.shape == ap.shape and np.isfinite(z).all() and np.isfinite(a).all()
        sample_counts[class_idx] = len(z)
        folds = list(KFold(5, shuffle=True, random_state=20260913).split(z))
        original = np.load(path.with_name(path.name.replace('_coeffs', '_metrics')))
        for k in range(z.shape[1]):
            for kind in ['signed', 'magnitude']:
                x, y = (z[:, k], a[:, k]) if kind == 'signed' else (abs(z[:, k]), abs(a[:, k]))
                metrics = evaluate(x, y, folds)
                if kind == 'signed':
                    max_error = max(max_error, abs(metrics['train_r2_linear']-original['r2_q'][k]))
                rows.append(dict(class_idx=class_idx, rank=k+1, kind=kind, n=len(x), **metrics))
                yn = y / np.sqrt(np.mean(a[:, k]**2))
                for b, inds in enumerate(np.array_split(np.argsort(x), 20)):
                    bins.append(dict(class_idx=class_idx, rank=k+1, kind=kind, bin=b,
                                     x_mean=x[inds].mean(), y_mean=yn[inds].mean(),
                                     y_p10=np.quantile(yn[inds], .1), y_p90=np.quantile(yn[inds], .9)))
            x, y = abs(z[:, k]), abs(a[:, k])
            low, high = y[x <= .5], np.sort(y[x >= 1.5])
            far_inversion = np.searchsorted(high, low, side='left').sum() / (len(low)*len(high))
            control = ordering(abs(ap[:, k]), y)
            controls.append(dict(class_idx=class_idx, rank=k+1, far_inversion=far_inversion,
                                 n_small=len(low), n_large=len(high),
                                 small_input_mean_abs_a_over_rms=low.mean()/np.sqrt(np.mean(y*y)),
                                 large_input_mean_abs_a_over_rms=high.mean()/np.sqrt(np.mean(y*y)),
                                 shifted_prediction_spearman=control['spearman'],
                                 shifted_prediction_inversion=control['inversion']))
        print(f'[{count}/{len(files)}] class {class_idx} complete', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'per_class_rank.csv', index=False)
    aggregated = frame.groupby(['kind', 'rank']).agg({col: ['mean', lambda s: s.quantile(.1), lambda s: s.quantile(.9)]
                                                    for col in frame.select_dtypes('number') if col not in ['class_idx', 'rank', 'n']})
    aggregated.columns = [f'{a}_{b}'.replace('<lambda_0>', 'p10').replace('<lambda_1>', 'p90') for a, b in aggregated.columns]
    aggregated.to_csv(out/'aggregate_rank.csv')
    pd.DataFrame(bins).to_csv(out/'conditional_bins.csv', index=False)
    pd.DataFrame(controls).to_csv(out/'magnitude_controls.csv', index=False)
    selected = figures(frame, out, files)
    assert max_error < 1e-6, max_error
    metadata = dict(n_classes=len(files), sample_counts=sample_counts, folds=5, fold_seed=20260913,
                    representative_class=selected, max_original_r2_difference=max_error,
                    inversion_definition='P(y1 > y2 | x1 < x2), excludes x/y ties',
                    far_inversion_definition='P(|a_small| > |a_large| | |z_small| <= 0.5, |z_large| >= 1.5)',
                    class_bands='Descriptive p10/p90 across classes; not confidence intervals',
                    shared_seed_note='Same initial seeds across classes; no independent-class inference is made')
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(frame[frame['rank'].isin([1, 5, 10, 20, 50])].groupby(['kind', 'rank'])[
        ['spearman', 'inversion', 'cv_r2_linear', 'cv_r2_quadratic', 'cv_r2_cubic', 'cv_r2_isotonic']].mean().to_string(), flush=True)


if __name__ == '__main__':
    main()
