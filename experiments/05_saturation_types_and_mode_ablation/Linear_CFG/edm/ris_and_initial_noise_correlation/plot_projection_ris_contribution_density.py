#!/usr/bin/env python3
"""Full-support empirical RIS contribution densities for both composition figures."""
import json
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_cfg_weight_projection_ris_composition import ROOT, WEIGHTS, load_projections
from plot_cfg_weight_projection_ris import plt, weight_styles
from visualize import load_raw_arrays

TYPES = ('one color', 'coexistence')


def components(coverage, black, white):
    major, minor = np.maximum(black, white), np.minimum(black, white)
    one = (major > 0) & (20 * minor < major)
    both = (major > 0) & (20 * minor >= major)
    assert np.all(one.astype(int) + both + (major == 0) == 1)
    return np.stack([coverage * one, coverage * both], axis=1)


def aggregate(z, component, width, bootstrap=0):
    # z: class x sample x rank; component: class x type x weight x sample.
    bound = (np.floor(np.max(np.abs(z)) / width) + 1) * width
    edges = np.arange(-bound, bound + width / 2, width)
    widths = np.diff(edges)
    nc, ns, nr = z.shape
    nt, nw = component.shape[1:3]
    counts = np.zeros((nc, nr, len(widths)), dtype=np.int64)
    sums = np.zeros((nc, nt, nw, nr, len(widths)))
    for ci in range(nc):
        for ri in range(nr):
            counts[ci, ri] = np.histogram(z[ci, :, ri], edges)[0]
            for ti in range(nt):
                for wi in range(nw):
                    sums[ci, ti, wi, ri] = np.histogram(z[ci, :, ri], edges, weights=component[ci, ti, wi])[0]
    assert np.all(counts.sum(-1) == ns)
    n = nc * ns
    density = counts.sum(0) / (n * widths)
    contribution = sums.sum(0) / (n * widths)
    area = (contribution * widths).sum(-1)
    overall = component.sum((0, 3)) / n
    np.testing.assert_allclose(area, np.repeat(overall[:, :, None], nr, axis=2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose((density * widths).sum(-1), 1, atol=1e-14)
    lo = hi = None
    if bootstrap:
        mult = np.random.default_rng(20260904).multinomial(nc, np.full(nc, 1/nc), size=bootstrap)
        # Recompute the entire contribution density in each class resample.
        draws = np.einsum('bc,ctwrk->btwrk', mult, sums, optimize=True) / (n * widths)
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return edges, density, contribution, area, overall, lo, hi, counts.sum(0)


def save_data(stem, classes, weights, data, width, bootstrap):
    edges, density, values, area, overall, lo, hi, counts = data
    rows, checks = [], []
    for ti, name in enumerate(TYPES):
        for wi, w in enumerate(weights):
            for ri in range(5):
                checks.append(dict(type=name, weight=w, rank=ri+1, integral=area[ti, wi, ri], overall_mean=overall[ti, wi], error=area[ti, wi, ri]-overall[ti, wi]))
                for bi in range(len(edges)-1):
                    record = dict(type=name, weight=w, rank=ri+1, bin_left=edges[bi], bin_right=edges[bi+1], n_samples=int(counts[ri, bi]), empirical_density=density[ri, bi], contribution_density=values[ti, wi, ri, bi])
                    if lo is not None:
                        record.update(ci_low=lo[ti, wi, ri, bi], ci_high=hi[ti, wi, ri, bi])
                    rows.append(record)
    pd.DataFrame(rows).to_csv(ROOT/'tables'/f'{stem}_bins.csv', index=False)
    pd.DataFrame(checks).to_csv(ROOT/'tables'/f'{stem}_area_validation.csv', index=False)
    error = float(np.max(np.abs(area-overall[:, :, None])))
    (ROOT/'tables'/f'{stem}.json').write_text(json.dumps(dict(class_ids=classes, weights=weights, bin_width=width, x_range=[edges[0], edges[-1]], n_samples_per_weight=int(counts[0].sum()), definition='sum(area * type indicator in bin) / (all sample count * bin width)', composition='minor/major < 0.05: one color; >= 0.05: coexistence; major=0 excluded from both numerators', empty_bins='zero contribution density', all_samples_included=True, maximum_area_error=error, bootstrap=bootstrap, bootstrap_seed=20260904 if bootstrap else None), indent=2)+'\n')
    print(f'[validated] {stem}: range={edges[0]:g}..{edges[-1]:g}, maximum area error={error:.3g}', flush=True)


def axes_style(ax, rank, edges):
    ax.set(xlim=(edges[0], edges[-1]), title=rf'$u_{{{rank}}}$', xlabel=rf'$z_{{{rank}}}=u_{{{rank}}}^\top x_T/\sigma_T$')
    for threshold in [-2, 2]:
        ax.axvline(threshold, color='.6', ls=':', lw=.8)
    ax.grid(axis='y', alpha=.13)
    ax.tick_params(labelbottom=True)


def finish(fig, stem):
    for ext in ['png', 'pdf']:
        fig.savefig(ROOT/'figures'/f'{stem}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    print(ROOT/'figures'/f'{stem}.png', flush=True)


def overlay():
    classes, _, z, coverage, _ = load_raw_arrays(ROOT, alpha=.95, tau=.20)
    black, white = [], []
    for c in classes:
        with np.load(ROOT/'raw'/f'class_{c:03d}.npz') as d:
            ai = int(np.argmin(abs(d['alphas']-.95)))
            black.append(d['black_count'][ai].astype(np.int64))
            white.append(d['white_count'][ai].astype(np.int64))
    comp = components(coverage.astype(float), np.stack(black), np.stack(white))[:, :, None, :]
    data = aggregate(z, comp, .125)
    stem = 'projection_ris_one_color_vs_coexistence_contribution_density'
    save_data(stem, classes, [1.], data, .125, 0)
    edges, density, values, area, *_ = data
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.5), sharex=True, sharey=True)
    for ti, (name, color) in enumerate(zip(TYPES, ['#d62728', '#1f77b4'])):
        ymax = float(values[ti].max()) * 1.12
        for ri in range(5):
            ax = axes[ti, ri]
            ax.stairs(density[ri], edges, fill=True, color='#707070', alpha=.25)
            right = ax.twinx()
            right.stairs(values[ti, 0, ri], edges, baseline=None, color=color, lw=1.6)
            right.set_ylim(0, ymax)
            right.tick_params(axis='y', colors=color)
            right.text(.5, .95, f'Area = {area[ti, 0, ri]:.5f}', transform=right.transAxes, ha='center', va='top', fontsize=9, color=color)
            axes_style(ax, ri+1, edges)
            ax.set_ylim(0, .43)
            if ri == 0:
                ax.set_ylabel(f'{name}\nall-sample density')
            if ri == 4:
                right.set_ylabel(r'$m_i(z)\,\hat p_{Z_i}(z)$', color=color)
    fig.suptitle(f'RIS contribution density by black/white composition\n{len(classes)} classes; empirical bin density; all observed tails included', y=.99, fontsize=14)
    fig.legend(handles=[Patch(facecolor='#707070', alpha=.25, label='all samples (left axis)'), Line2D([], [], color='#d62728', label='one color (right axis)'), Line2D([], [], color='#1f77b4', label='coexistence (right axis)')], loc='upper center', bbox_to_anchor=(.5, .915), ncol=3, frameon=False)
    fig.text(.5, .02, 'Step height = sum(saturation area × type indicator in bin) / (N × bin width). Integral = overall mean contribution.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .86), w_pad=2, h_pad=2)
    finish(fig, stem)


def cfg():
    manifest = json.loads((ROOT/'cfg_weight_signed_ris_balance_50classes_manifest.json').read_text())
    classes = manifest['common_class_ids']
    assert len(classes) == 50
    sources = {s['class_idx']: s for s in json.loads((ROOT/'top20_ode_variance/manifest.json').read_text())['sources']}
    zs, comps = [], []
    for c in classes:
        z, seeds = load_projections(c, sources)
        np.testing.assert_array_equal(seeds, np.arange(10000))
        with np.load(ROOT/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz') as d:
            np.testing.assert_array_equal(d['weights'], WEIGHTS)
            assert float(d['pixel_threshold']) == .95
            a, b, w = [d[k].astype(np.int64) for k in ('absolute_count', 'black_count', 'white_count')]
        zs.append(z)
        comps.append(components(a/4096., b, w).transpose(1, 0, 2))
    data = aggregate(np.stack(zs), np.stack(comps), .5, bootstrap=2000)
    stem = 'main_projection_ris_cfg_weights_one_color_vs_coexistence_50classes_contribution_density'
    save_data(stem, classes, WEIGHTS, data, .5, 2000)
    edges, _, values, _, _, lo, hi, _ = data
    fig, axes = plt.subplots(2, 5, figsize=(17, 7.8), sharex=True, sharey=True)
    ymax = float(hi.max()) * 1.06
    styles = weight_styles(WEIGHTS)
    for ti, name in enumerate(TYPES):
        for ri in range(5):
            ax = axes[ti, ri]
            for wi, style in enumerate(styles):
                ax.stairs(hi[ti, wi, ri], edges, baseline=lo[ti, wi, ri], fill=True, color=style['color'], alpha=.08)
                ax.stairs(values[ti, wi, ri], edges, baseline=None, color=style['color'], linestyle=style['linestyle'], lw=1.8)
            axes_style(ax, ri+1, edges)
            ax.set_ylim(0, ymax)
            if ri == 0:
                ax.set_ylabel(name+'\n'+r'$m_i(z)\,\hat p_{Z_i}(z)$')
    fig.suptitle('RIS contribution density across CFG weights\n50 classes, 10,000 matched seeds/class; all observed tails; shading: 95% class-bootstrap CI', y=.99, fontsize=14)
    fig.legend(handles=[Line2D([], [], **style) for style in styles], loc='upper center', bbox_to_anchor=(.5, .915), ncol=5, frameon=False)
    fig.text(.5, .02, 'Step height = sum(saturation area × type indicator in bin) / (N × bin width). Same type and weight: equal integrals across all modes.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .86), h_pad=2)
    finish(fig, stem)


if __name__ == '__main__':
    torch.set_num_threads(4)
    overlay()
    cfg()
