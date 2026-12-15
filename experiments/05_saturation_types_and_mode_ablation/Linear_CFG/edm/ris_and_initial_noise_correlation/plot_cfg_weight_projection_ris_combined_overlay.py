#!/usr/bin/env python3
"""Shared-scale composition curves across CFG weights over all-sample density."""
import json
import argparse
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_cfg_weight_projection_ris import plt, PercentFormatter, weight_styles
from plot_cfg_weight_projection_ris_composition import ROOT, WEIGHTS, STEM, load_projections

OUTPUT = STEM + '_combined_overlay'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binned', action='store_true', help='Recompute and plot conditional means in width-0.125 bins.')
    args = parser.parse_args()
    output = OUTPUT + ('_binned' if args.binned else '')
    torch.set_num_threads(4)
    classes = json.loads((ROOT/'cfg_weight_signed_ris_balance_50classes_manifest.json').read_text())['common_class_ids']
    assert len(classes) == 50
    sources = {s['class_idx']: s for s in json.loads((ROOT/'top20_ode_variance/manifest.json').read_text())['sources']}
    zs = []
    for c in classes:
        z, seeds = load_projections(c, sources)
        np.testing.assert_array_equal(seeds, np.arange(10000))
        zs.append(z)
    z = np.concatenate(zs)
    binned_components = []
    if args.binned:
        for c in classes:
            with np.load(ROOT/'cfg_weight_signed_ris_balance/raw'/f'class_{c:03d}.npz') as d:
                np.testing.assert_array_equal(d['weights'], WEIGHTS)
                absolute, black, white = [d[k].astype(np.int64) for k in ('absolute_count', 'black_count', 'white_count')]
            major, minor = np.maximum(black, white), np.minimum(black, white)
            masks = [(major > 0) & (20 * minor < major), (major > 0) & (20 * minor >= major)]
            binned_components.append(np.stack([absolute * mask / 4096. for mask in masks]))
        binned_components = np.concatenate(binned_components, axis=2)
        assert binned_components.shape == (2, len(WEIGHTS), len(z))
    bin_records = []
    edges = np.arange(-6, 6.125, .125)
    assert z.min() >= edges[0] and z.max() < edges[-1]
    fig, axes = plt.subplots(2, 5, figsize=(19, 8), sharex=True, sharey=True)
    styles = weight_styles(WEIGHTS)
    tables = [pd.read_csv(ROOT/'tables'/f'{STEM}_{name}_bins.csv') for name in ['one_color', 'coexistence']]
    for ti, name in enumerate(['one color', 'coexistence']):
        for ri in range(5):
            ax = axes[ti, ri]
            counts = np.histogram(z[:, ri], edges)[0]
            assert counts.sum() == len(z)
            density = counts / (len(z) * np.diff(edges))
            ax.stairs(density, edges, fill=True, color='#707070', alpha=.23)
            x = np.linspace(-3.5, 3.5, 401)
            ax.plot(x, np.exp(-x*x/2)/np.sqrt(2*np.pi), ls='--', color='.4', lw=1, alpha=.75)
            right = ax.twinx()
            for wi, (weight, style) in enumerate(zip(WEIGHTS, styles)):
                rows = tables[ti].query('weight == @weight and rank == @ri + 1').sort_values('bin_index')
                assert len(rows) == 14 and rows.n_samples.sum() == len(z)
                assert rows.n_classes.eq(50).all()
                if args.binned:
                    sums = np.histogram(z[:, ri], edges, weights=binned_components[ti, wi])[0]
                    means = np.divide(sums, counts, out=np.full(len(counts), np.nan), where=counts > 0)
                    np.testing.assert_allclose(sums.sum(), binned_components[ti, wi].sum(), atol=1e-10)
                    right.stairs(means, edges, baseline=None, **style, lw=1.7)
                    for bi in range(len(counts)):
                        bin_records.append(dict(type=name, weight=weight, rank=ri+1, bin_left=edges[bi], bin_right=edges[bi+1], n_samples=int(counts[bi]), mean_coverage=means[bi]))
                else:
                    right.plot(rows.mean_z, rows.mean_coverage, **style, lw=2, marker='o', markersize=3, markeredgewidth=0)
            right.set_ylim(0, .55)
            right.set_yticks(np.arange(0, .51, .1))
            right.yaxis.set_major_formatter(PercentFormatter(1., decimals=0))
            ax.set(xlim=(-3.5, 3.5), ylim=(0, .43), xticks=np.arange(-3, 4), title=rf'$u_{{{ri+1}}}$', xlabel=rf'$z_{{{ri+1}}}=u_{{{ri+1}}}^\top x_T/\sigma_T$')
            ax.tick_params(labelbottom=True, labelleft=True)
            for threshold in [-2, 2]:
                ax.axvline(threshold, color='.6', ls=':', lw=.8)
            if ri == 0:
                ax.set_ylabel(name+'\nall-sample density')
            if ri == 4:
                right.set_ylabel(r'$m_i^{(t)}(z;w)$: mean RIS coverage')
    fig.suptitle('Initial-noise distribution and mean RIS coverage across CFG weights\n50 classes, 10,000 matched seeds/class; one color and coexistence', fontsize=16, y=.99)
    handles = [Patch(facecolor='#707070', alpha=.23, label='all samples'), Line2D([], [], color='.4', ls='--', label=r'$\mathcal{N}(0,1)$')]
    handles += [Line2D([], [], **style, lw=2) for style in styles]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .91), ncol=7, frameon=False)
    fig.text(.5, .025, r'Curves: $E[A_w\,\mathbf{1}\{T_w=t\}\mid Z_i\in\mathrm{bin}]$ (right axis). One color: minor/major < 5%; coexistence: ≥ 5%.', ha='center', fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, .86), w_pad=1.4, h_pad=2.5)
    for ext in ['png', 'pdf']:
        fig.savefig(ROOT/'figures'/f'{output}.{ext}', dpi=220, bbox_inches='tight')
    plt.close(fig)
    if args.binned:
        pd.DataFrame(bin_records).to_csv(ROOT/'tables'/f'{output}_bins.csv', index=False)
    (ROOT/'tables'/f'{output}.json').write_text(json.dumps(dict(class_ids=classes, weights=WEIGHTS, samples_per_weight=len(z), source_tables=[] if args.binned else [f'{STEM}_{name}_bins.csv' for name in ['one_color', 'coexistence']], coverage_source='cfg_weight_signed_ris_balance/raw' if args.binned else 'existing bin tables', coverage_bin_width=.125 if args.binned else .5, density_bin_width=.125, density_ylim=[0,.43], coverage_ylim=[0,.55], xlim=[-3.5,3.5], confidence_intervals=False, overall_mean_annotations=False, definition='conditional mean of saturation area times type indicator over all samples in each bin'), indent=2)+'\n')
    print(ROOT/'figures'/f'{output}.png')


if __name__ == '__main__':
    main()
