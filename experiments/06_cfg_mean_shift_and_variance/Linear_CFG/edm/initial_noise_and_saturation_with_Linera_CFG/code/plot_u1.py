#!/usr/bin/env python3
"""Plot only u1, retaining the original 250-panel arrow length normalization."""
import json
import numpy as np
import pandas as pd
from run_analysis import ROOT, STEM, WEIGHTS
from plot_cfg_weight_projection_ris import ClassStatistics, SIGNED_EDGES, plot_class_grid, save_per_class_table


def main():
    classes = json.loads((ROOT/'data/manifest.json').read_text())['classes']
    stats = []
    for c in classes:
        with np.load(ROOT/f'data/class_{c:03d}.npz') as d:
            z = d['z_centered'][:, 0]
            coverage = d['absolute_count'].astype(float)/4096
        b = np.digitize(z, SIGNED_EDGES[1:-1])
        count = np.bincount(b, minlength=14)[None,:]
        zsum = np.bincount(b, weights=z, minlength=14)[None,:]
        sums = np.stack([np.bincount(b, weights=y, minlength=14) for y in coverage])[:,None,:]
        stats.append(ClassStatistics(c,len(z),count,zsum,sums,coverage.sum(1)))
    table = pd.read_csv(ROOT/'results/tables/direction_arrows.csv')
    table = table[table['rank'] == 1]
    assert len(table) == 50
    arrows = {(int(r.class_idx),1):(r.mean_shift,r.lambda_difference) for r in table.itertuples()}
    scales = {(int(r.class_idx),1):(r.mean_shift_length_scale,r.lambda_difference_length_scale) for r in table.itertuples()}
    out = ROOT/'results'
    path = out/'tables/projection_ris_bins_per_class_u1.csv'
    save_per_class_table(path,stats,WEIGHTS,(1,),.95)
    original = pd.read_csv(out/'tables/projection_ris_bins_per_class.csv')
    original = original[original['rank']==1].reset_index(drop=True)
    pd.testing.assert_frame_equal(pd.read_csv(path),original)
    plot_class_grid(out/'figures'/(STEM+'_u1'),stats,WEIGHTS,(1,),.95,
        center_projections=True,direction_arrows=arrows,scale_arrow_magnitudes=True,
        direction_arrow_scales=scales,
        arrow_caption='Center: mean shift; sides: eigenvalue difference.\nPositive: right/up; negative: left/down.',
        magnitude_note_override='\nArrow lengths retain the original 250-panel scales.')

if __name__ == '__main__':
    main()
