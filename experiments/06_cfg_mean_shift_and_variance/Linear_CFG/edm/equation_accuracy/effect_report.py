#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Write a compact Markdown report for the effect-size and KL analysis.",
    )
    parser.add_argument("--input-root", type=Path, required=True)
    return parser.parse_args()


def percentage(value: float) -> str:
    return f"{100.0 * value:.4g}%"


def scientific(value: float) -> str:
    return f"{value:.3e}"


def main() -> None:
    args = parse_args()
    rank = pd.read_csv(args.input_root / "tables" / "rank_bin_summary.csv")
    effect = pd.read_csv(args.input_root / "tables" / "effect_bin_summary.csv")

    lines = [
        "# PC-wise effect size, noise floor, and Gaussian KL",
        "",
        "This report summarizes 47 ImageNet-64 classes, 10,000 paired seeds per distribution,",
        "12,288 conditional PCs, seven guided weights, and two checkpoints.",
        "Stored weight `w` maps to formula coefficient `gamma=w-1`.",
        "",
        "## Rank-stratified results",
        "",
        "| checkpoint | w | rank | predicted | empirical | mean shift | symmetric KL (bias corrected) | |z| | resolved | direction accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for checkpoint in ("sigma_low", "final"):
        for weight in (2.0, 5.0, 10.0):
            for rank_bin in ("1-10", "4097-12288"):
                row = rank[
                    (rank["checkpoint"] == checkpoint)
                    & (rank["stored_weight"] == weight)
                    & (rank["bin"] == rank_bin)
                ].iloc[0]
                lines.append(
                    "| {checkpoint} | {weight:g} | {rank_bin} | {predicted} | {empirical} | {mean_shift} | {kl} | {z:.2f} | {resolved:.3f} | {accuracy:.3f} |".format(
                        checkpoint=checkpoint,
                        weight=weight,
                        rank_bin=rank_bin,
                        predicted=percentage(row["median_abs_predicted_std_change_macro"]),
                        empirical=percentage(row["median_abs_empirical_std_change_macro"]),
                        mean_shift=percentage(row["median_abs_mean_shift_standardized_macro"]),
                        kl=scientific(row["median_kl_symmetric_bias_corrected_macro"]),
                        z=row["median_abs_variance_z_macro"],
                        resolved=row["resolved_fraction_macro"],
                        accuracy=row["direction_accuracy_macro"],
                    )
                )

    lines.extend([
        "",
        "## Sigma-low direction accuracy by predicted effect size",
        "",
        "| w | predicted effect | modes/class | empirical change | symmetric KL | resolved | direction accuracy |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for weight in (2.0, 5.0, 10.0):
        for effect_bin in ("<0.5%", ">=5%"):
            row = effect[
                (effect["checkpoint"] == "sigma_low")
                & (effect["stored_weight"] == weight)
                & (effect["bin"] == effect_bin)
            ].iloc[0]
            lines.append(
                "| {weight:g} | {effect_bin} | {modes:.1f} | {empirical} | {kl} | {resolved:.3f} | {accuracy:.3f} |".format(
                    weight=weight,
                    effect_bin=effect_bin,
                    modes=row["n_modes_macro"],
                    empirical=percentage(row["median_abs_empirical_std_change_macro"]),
                    kl=scientific(row["median_kl_symmetric_bias_corrected_macro"]),
                    resolved=row["resolved_fraction_macro"],
                    accuracy=row["direction_accuracy_macro"],
                )
            )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "At `sigma_low`, both empirical effect size and Gaussian KL decrease sharply with PC rank.",
        "Direction accuracy rises with predicted effect size, and the leading PCs carry the meaningful distributional changes.",
        "The paired jackknife resolves most tail changes and yields large absolute z-scores, so the remaining tail sign mismatches are systematic at this sample size.",
        "Their practical magnitude is very small: the rank 4097-12288 median symmetric KL stays near zero at `sigma_low`.",
        "At `final`, high-rank effects and KL grow strongly, and direction accuracy becomes low. This checkpoint lies after the nonlinear remainder of sampling and exhibits systematic endpoint deviation from the linear formula.",
        "",
        "Figures are stored in `figures/`; detailed top-10 and all-PC tables are stored in `tables/`.",
    ])
    output = args.input_root / "effect_summary.md"
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, output)
    print(output)


if __name__ == "__main__":
    main()
