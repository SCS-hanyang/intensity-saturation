#!/usr/bin/env python3
"""Label the 47-class u1 arrow grid with signed conditional/unconditional cosine."""
import numpy as np
import pandas as pd
import torch

from plot_cfg_weight_projection_ris import (
    SCRIPT_DIR, DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT,
    load_class_statistics, plot_class_grid,
)
from plot_cfg_weight_projection_ris_arrows import DATA_ROOT, load_modes


def main():
    torch.set_num_threads(4)
    weights = (1., 2., 2.5, 3., 3.5)
    # Retain all five ranks to preserve the original per-class y-axis limits.
    stats = load_class_statistics(
        DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT, weights, (1, 2, 3, 4, 5), .95, 47, True,
    )
    table = pd.read_csv(SCRIPT_DIR / 'results/tables/cfg_weight_projection_ris_direction_arrows_scaled.csv')
    arrows = {(r.class_idx, r.rank): (r.mean_shift, r.lambda_difference) for r in table.itertuples()}
    scales = {(r.class_idx, r.rank): (r.mean_shift_length_scale, r.lambda_difference_length_scale)
              for r in table.itertuples()}
    unconditional, _ = load_modes(DATA_ROOT / 'uncond/covariance.pt')
    u_uc = unconditional[:, 0].astype(np.float64)
    rows, annotations = [], {}
    for stat in stats:
        # These are the exact signed vectors that define the original plot axes.
        cache = sorted((DEFAULT_PROJECTION_ROOT / 'cache').glob(f'class_{stat.class_idx:03d}_top*.npz'))[0]
        with np.load(cache) as data:
            u_c = data['basis'][:, 0].astype(np.float64)
        cosine = float(np.dot(u_c, u_uc) / (np.linalg.norm(u_c) * np.linalg.norm(u_uc)))
        assert np.isfinite(cosine) and abs(cosine) <= 1 + 1e-12
        # Check against the equivalent inner product of explicitly unit vectors.
        np.testing.assert_allclose(cosine, (u_c / np.linalg.norm(u_c)) @ (u_uc / np.linalg.norm(u_uc)))
        annotations[stat.class_idx, 1] = rf'$\cos(u_{{c,1}},u_{{uc,1}})={cosine:+.4f}$'
        rows.append(dict(class_idx=stat.class_idx, cosine_similarity=cosine,
                         absolute_cosine_similarity=abs(cosine)))
    cosine_table = pd.DataFrame(rows)
    table_path = SCRIPT_DIR / 'results/tables/u1_cond_uncond_cosine_similarity_47_classes.csv'
    cosine_table.to_csv(table_path, index=False)
    plot_class_grid(
        SCRIPT_DIR / 'results/figures/main_projection_ris_cfg_weights_w1_reference_2_2p5_3_3p5_47_classes_centered_arrows_scaled_u1_cosine',
        stats, weights, (1,), .95, center_projections=True,
        direction_arrows=arrows, scale_arrow_magnitudes=True, direction_arrow_scales=scales,
        panel_annotations=annotations,
        arrow_caption=r'Center: $u_{c,1}^{\top}(\mu_c-\mu_{uc})$; sides: $\lambda_{c,1}-\lambda_{uc,1}$'
        '\nCosine similarity uses stored eigenvector signs.',
    )
    print(f'[table] {table_path}', flush=True)
    print(f'[cosine] {len(rows)} classes; range {cosine_table.cosine_similarity.min():.6f} .. {cosine_table.cosine_similarity.max():.6f}', flush=True)


if __name__ == '__main__':
    main()
