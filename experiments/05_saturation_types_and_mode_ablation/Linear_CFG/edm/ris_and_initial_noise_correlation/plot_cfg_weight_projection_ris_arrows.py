#!/usr/bin/env python3
"""Recreate the centered 47-class grid with data-derived direction arrows.

Mean arrows: sign(u_c,i.T @ (mu_c - mu_uc)), using the original signed basis.
Side arrows: sign(lambda_c,i - lambda_uc,i), independently ranked spectra.
With --scale-magnitudes, map absolute values to 0.5--1.5 times original lengths
independently for each quantity across all 235 panels, and label signed values.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from plot_cfg_weight_projection_ris import (
    DEFAULT_CFG_ROOT,
    DEFAULT_PROJECTION_ROOT,
    SCRIPT_DIR,
    arrow_magnitude_scales,
    load_class_statistics,
    plot_class_grid,
)


DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
OUTPUT_STEM = SCRIPT_DIR / "results/figures/main_projection_ris_cfg_weights_w1_reference_2_2p5_3_3p5_47_classes_centered_arrows"
TABLE_PATH = SCRIPT_DIR / "results/tables/cfg_weight_projection_ris_direction_arrows.csv"


def load_mean(path: Path) -> np.ndarray:
    value = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(value, dict):
        for key in ("mean", "mu", "mean_cond", "mean_good_cond"):
            if key in value:
                value = value[key]
                break
    return torch.as_tensor(value).reshape(-1).double().numpy()


def load_modes(path: Path) -> tuple[np.ndarray, np.ndarray]:
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    spectrum = torch.as_tensor(payload[1]).reshape(-1).double()
    indices = torch.argsort(spectrum, descending=True)[:5]
    basis = payload[0][:, indices].float().numpy().copy()
    values = spectrum[indices].numpy().copy()
    # Match the original analysis tolerance for the stored approximate SVD.
    np.testing.assert_allclose(basis.T @ basis, np.eye(5), atol=2e-2)
    return basis, values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-magnitudes", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    weights = (1.0, 2.0, 2.5, 3.0, 3.5)
    ranks = (1, 2, 3, 4, 5)
    statistics = load_class_statistics(
        DEFAULT_PROJECTION_ROOT, DEFAULT_CFG_ROOT, weights, ranks,
        alpha=0.95, expected_classes=47, center_projections=True,
    )
    mu_uc = load_mean(DATA_ROOT / "uncond/mean.pt")
    _, lambda_uc = load_modes(DATA_ROOT / "uncond/covariance.pt")
    arrows = {}
    rows = []
    for statistic in statistics:
        class_idx = statistic.class_idx
        class_root = DATA_ROOT / f"class_{class_idx}"
        mu_c = load_mean(class_root / "mean.pt")
        basis, lambda_c = load_modes(class_root / "covariance.pt")
        # Confirm that every eigenvector has exactly the original x-axis sign.
        cache_paths = sorted((DEFAULT_PROJECTION_ROOT / "cache").glob(f"class_{class_idx:03d}_top*.npz"))
        if not cache_paths:
            raise FileNotFoundError(f"missing original projection basis for class {class_idx}")
        with np.load(cache_paths[0]) as cached:
            np.testing.assert_array_equal(basis, cached["basis"][:, :5])
            np.testing.assert_allclose(lambda_c, cached["eigenvalues"][:5])
        with np.load(DEFAULT_PROJECTION_ROOT / "raw" / f"class_{class_idx:03d}.npz") as original:
            indices = [int(np.flatnonzero(original["top_ranks"] == rank)[0]) for rank in ranks]
            np.testing.assert_allclose(
                mu_c @ basis.astype(np.float64), original["mu_projection_top"][indices],
                rtol=2e-5, atol=2e-5,
            )
        shifts = (mu_c - mu_uc) @ basis.astype(np.float64)
        differences = lambda_c - lambda_uc
        if not np.isfinite(np.concatenate([shifts, differences])).all():
            raise ValueError(f"nonfinite arrow input for class {class_idx}")
        for i, rank in enumerate(ranks):
            arrows[class_idx, rank] = (float(shifts[i]), float(differences[i]))
            rows.append(dict(
                class_idx=class_idx, rank=rank,
                class_mean_projection=float(mu_c @ basis[:, i]),
                uncond_mean_projection=float(mu_uc @ basis[:, i]),
                mean_shift=float(shifts[i]),
                mean_arrow="right" if shifts[i] > 0 else "left" if shifts[i] < 0 else "none",
                lambda_c=float(lambda_c[i]), lambda_uc=float(lambda_uc[i]),
                lambda_difference=float(differences[i]),
                side_arrows="up" if differences[i] > 0 else "down" if differences[i] < 0 else "none",
            ))
        print(f"[directions] class {class_idx:03d} verified", flush=True)
    assert len(arrows) == 235
    TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    output_stem, table_path = OUTPUT_STEM, TABLE_PATH
    if args.scale_magnitudes:
        output_stem = OUTPUT_STEM.with_name(OUTPUT_STEM.name + "_scaled")
        table_path = TABLE_PATH.with_name(TABLE_PATH.stem + "_scaled.csv")
        for column in ("mean_shift", "lambda_difference"):
            table[column + "_length_scale"] = arrow_magnitude_scales(table[column].to_numpy())
            scales = table[column + "_length_scale"]
            assert np.isclose(scales.min(), 0.5) and np.isclose(scales.max(), 1.5)
            print(f"[scale] {column}: abs range={table[column].abs().min():.8g}..{table[column].abs().max():.8g}; length range={scales.min()}..{scales.max()}", flush=True)
    table.to_csv(table_path, index=False)
    print(table.groupby(["mean_arrow", "side_arrows"]).size(), flush=True)
    plot_class_grid(
        output_stem, statistics, weights, ranks, alpha=0.95,
        center_projections=True, direction_arrows=arrows,
        scale_arrow_magnitudes=args.scale_magnitudes,
    )
    print(f"[table] {table_path}", flush=True)


if __name__ == "__main__":
    main()
