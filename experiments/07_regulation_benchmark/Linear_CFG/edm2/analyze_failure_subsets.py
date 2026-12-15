#!/usr/bin/env python3
"""Paired analysis on subsets selected exclusively from baseline outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path('/path/to/workspace/Linear_CFG/edm2/analyze_failure_subsets.py').parent
ARTIFACT_ROOT = HERE / "target_artifact_results"
QUALITY_ROOT = HERE / "hps_clipiqa_results"
OUTPUT_ROOT = HERE / "failure_subset_results"
PAIRS = (
    ("cfg_only", "cfg_dt"),
    ("cfg_only", "cfg_cubic_z2"),
    ("cfg_only", "cfg_cubic_z3"),
    ("apg_only", "apg_dt"),
    ("apg_only", "apg_cubic_z2"),
    ("apg_only", "apg_cubic_z3"),
)
METRICS = {
    "target_prob": "higher",
    "target_top1": "higher",
    "target_top5": "higher",
    "prediction_entropy": "lower",
    "mono_fraction": "lower",
    "hpsv2_1": "higher",
    "clipiqa": "higher",
}


def load(method: str) -> pd.DataFrame:
    artifact = pd.read_csv(ARTIFACT_ROOT / f"{method}.csv")
    quality = pd.read_csv(
        QUALITY_ROOT / f"{method}.csv",
        usecols=["index", "noise_seed", "class_idx", "hpsv2_1", "clipiqa"],
    )
    keys = ["index", "noise_seed", "class_idx"]
    frame = artifact.merge(quality, on=keys, validate="one_to_one")
    if len(frame) != 50000:
        raise ValueError(f"{method}: expected 50,000 joined rows, got {len(frame)}")
    return frame.sort_values(keys).reset_index(drop=True)


def class_bootstrap_ci(classes: np.ndarray, delta: np.ndarray, rng) -> tuple[float, float]:
    grouped = (
        pd.DataFrame({"class_idx": classes, "delta": delta})
        .groupby("class_idx")["delta"].agg(["sum", "count"])
    )
    sums = grouped["sum"].to_numpy()
    counts = grouped["count"].to_numpy()
    draws = rng.integers(0, len(grouped), size=(5000, len(grouped)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return tuple(np.quantile(boot, [0.025, 0.975]))


def subset_masks(baseline: pd.DataFrame) -> dict[str, np.ndarray]:
    within_class_rank = baseline.groupby("class_idx")["target_prob"].rank(
        method="first", ascending=True
    )
    low = within_class_rank <= 5  # exactly 5/50 per class
    mono = baseline["mono_fraction"] >= 0.3
    misclassified = baseline["target_top1"] == 0
    return {
        "all": np.ones(len(baseline), dtype=bool),
        "low_conf_bottom10pct_per_class": low.to_numpy(),
        "monochrome_ge_0.3": mono.to_numpy(),
        "low_conf_and_monochrome": (low & mono).to_numpy(),
        "target_top1_failure": misclassified.to_numpy(),
        "top1_failure_and_monochrome": (misclassified & mono).to_numpy(),
    }


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    methods = sorted({name for pair in PAIRS for name in pair})
    frames = {method: load(method) for method in methods}
    rng = np.random.default_rng(20260812)
    subset_rows = []
    profile_rows = []
    comparison_rows = []
    quintile_rows = []

    for baseline_name in ("cfg_only", "apg_only"):
        baseline = frames[baseline_name]
        masks = subset_masks(baseline)
        membership = baseline[
            ["index", "noise_seed", "class_idx", "class_name", "image"]
        ].copy()
        membership.insert(0, "baseline", baseline_name)
        for subset_name, mask in masks.items():
            membership[subset_name] = mask.astype(np.uint8)
            selected = baseline.loc[mask]
            profile_rows.append({
                "baseline": baseline_name,
                "subset": subset_name,
                "n": len(selected),
                "n_classes": selected["class_idx"].nunique(),
                "target_prob": selected["target_prob"].mean(),
                "target_top1": selected["target_top1"].mean(),
                "target_top5": selected["target_top5"].mean(),
                "mono_fraction": selected["mono_fraction"].mean(),
                "hpsv2_1": selected["hpsv2_1"].mean(),
                "clipiqa": selected["clipiqa"].mean(),
            })
        subset_rows.append(membership)

        for pair_baseline, method_name in PAIRS:
            if pair_baseline != baseline_name:
                continue
            method = frames[method_name]
            keys = ["index", "noise_seed", "class_idx"]
            if not baseline[keys].equals(method[keys]):
                raise ValueError(f"paired keys differ: {baseline_name} vs {method_name}")
            mono_quintile = pd.qcut(
                baseline["mono_fraction"], 5, labels=False, duplicates="drop"
            )
            for quintile in sorted(mono_quintile.unique()):
                qmask = mono_quintile == quintile
                for metric, direction in METRICS.items():
                    delta = (
                        method.loc[qmask, metric].to_numpy(dtype=float)
                        - baseline.loc[qmask, metric].to_numpy(dtype=float)
                    )
                    quintile_rows.append({
                        "baseline": baseline_name,
                        "method": method_name,
                        "baseline_mono_quintile": int(quintile) + 1,
                        "n": int(qmask.sum()),
                        "baseline_mono_mean": baseline.loc[qmask, "mono_fraction"].mean(),
                        "metric": metric,
                        "direction": direction,
                        "mean_delta": delta.mean(),
                    })
            for subset_name, mask in masks.items():
                base_subset = baseline.loc[mask].reset_index(drop=True)
                method_subset = method.loc[mask].reset_index(drop=True)
                baseline_fail = base_subset["target_top1"] == 0
                baseline_correct = ~baseline_fail
                recovery = (
                    method_subset.loc[baseline_fail, "target_top1"].mean()
                    if baseline_fail.any() else np.nan
                )
                loss = (
                    1 - method_subset.loc[baseline_correct, "target_top1"].mean()
                    if baseline_correct.any() else np.nan
                )
                for metric, direction in METRICS.items():
                    base_values = base_subset[metric].to_numpy(dtype=float)
                    method_values = method_subset[metric].to_numpy(dtype=float)
                    delta = method_values - base_values
                    low, high = class_bootstrap_ci(
                        base_subset["class_idx"].to_numpy(), delta, rng
                    )
                    favorable = delta > 0 if direction == "higher" else delta < 0
                    comparison_rows.append({
                        "baseline": baseline_name,
                        "method": method_name,
                        "subset": subset_name,
                        "metric": metric,
                        "direction": direction,
                        "n": len(delta),
                        "n_classes": base_subset["class_idx"].nunique(),
                        "baseline_mean": base_values.mean(),
                        "method_mean": method_values.mean(),
                        "mean_delta": delta.mean(),
                        "favorable_rate": favorable.mean(),
                        "class_bootstrap_ci95_low": low,
                        "class_bootstrap_ci95_high": high,
                        "top1_recovery_rate": recovery,
                        "top1_loss_rate": loss,
                    })

    pd.concat(subset_rows, ignore_index=True).to_csv(
        OUTPUT_ROOT / "subset_membership.csv", index=False
    )
    pd.DataFrame(profile_rows).to_csv(
        OUTPUT_ROOT / "subset_profiles.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(comparison_rows).to_csv(
        OUTPUT_ROOT / "paired_subset_comparisons.csv",
        index=False,
        float_format="%.8f",
    )
    pd.DataFrame(quintile_rows).to_csv(
        OUTPUT_ROOT / "monochrome_quintiles.csv",
        index=False,
        float_format="%.8f",
    )


if __name__ == "__main__":
    main()
