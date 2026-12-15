#!/usr/bin/env python3
"""Build the consolidated 50k and bidirectional failure-subset result tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path('/path/to/workspace/Linear_CFG/edm2/method_performance/build_results.py').parent
ROOT = HERE.parent
GENERATED_ROOT = Path("/path/to/outputs/generated_50k")
QUALITY_ROOT = ROOT / "_old" / "hps_clipiqa_results"
ARTIFACT_ROOT = ROOT / "_old" / "target_artifact_results"
PIXEL_ROOT = ROOT / "_old" / "is_pixel_results"

METHODS = (
    "cfg_only",
    "cfg_dt",
    "cfg_cubic_z15",
    "cfg_cubic_z2",
    "cfg_cubic_z3",
    "apg_only",
    "apg_dt",
    "apg_cubic_z15",
    "apg_cubic_z2",
    "apg_cubic_z3",
)

# Both directions are intentional: a subset is always selected using source_method.
PAIRS = (
    ("cfg_only", "cfg_cubic_z15", "baseline_failure_to_cubic"),
    ("cfg_only", "cfg_cubic_z2", "baseline_failure_to_cubic"),
    ("cfg_only", "cfg_cubic_z3", "baseline_failure_to_cubic"),
    ("cfg_cubic_z15", "cfg_only", "cubic_failure_to_baseline"),
    ("cfg_cubic_z2", "cfg_only", "cubic_failure_to_baseline"),
    ("cfg_cubic_z3", "cfg_only", "cubic_failure_to_baseline"),
    ("apg_only", "apg_cubic_z15", "baseline_failure_to_cubic"),
    ("apg_only", "apg_cubic_z2", "baseline_failure_to_cubic"),
    ("apg_only", "apg_cubic_z3", "baseline_failure_to_cubic"),
    ("apg_cubic_z15", "apg_only", "cubic_failure_to_baseline"),
    ("apg_cubic_z2", "apg_only", "cubic_failure_to_baseline"),
    ("apg_cubic_z3", "apg_only", "cubic_failure_to_baseline"),
)

METRICS = {
    "hpsv2_1": "higher",
    "clipiqa": "higher",
    "target_prob": "higher",
    "target_top1": "higher",
    "mono_fraction": "lower",
    "saturation": "lower",
    "contrast": "lower",
}


def load_method(method: str) -> pd.DataFrame:
    keys = ["index", "noise_seed", "class_idx"]
    artifact = pd.read_csv(ARTIFACT_ROOT / f"{method}.csv")
    quality = pd.read_csv(
        QUALITY_ROOT / f"{method}.csv",
        usecols=keys + ["hpsv2_1", "clipiqa"],
    )
    pixel = pd.read_csv(
        PIXEL_ROOT / f"{method}.csv",
        usecols=keys + ["saturation", "contrast"],
    )
    frame = artifact.merge(quality, on=keys, validate="one_to_one")
    frame = frame.merge(pixel, on=keys, validate="one_to_one")
    if len(frame) != 50_000:
        raise ValueError(f"{method}: expected 50,000 rows, got {len(frame):,}")
    return frame.sort_values(keys).reset_index(drop=True)


def subset_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    within_class_rank = frame.groupby("class_idx")["target_prob"].rank(
        method="first", ascending=True
    )
    low_conf = within_class_rank <= 5  # 5 of 50 samples for every class.
    monochrome = frame["mono_fraction"] >= 0.3
    top1_failure = frame["target_top1"] == 0
    return {
        "low_conf_bottom10pct_per_class": low_conf.to_numpy(),
        "monochrome_ge_0.3": monochrome.to_numpy(),
        "low_conf_and_monochrome": (low_conf & monochrome).to_numpy(),
        "target_top1_failure": top1_failure.to_numpy(),
        "top1_failure_and_monochrome": (top1_failure & monochrome).to_numpy(),
    }


def class_bootstrap_ci(
    classes: np.ndarray, delta: np.ndarray, seed: int, n_boot: int = 5_000
) -> tuple[float, float]:
    grouped = (
        pd.DataFrame({"class_idx": classes, "delta": delta})
        .groupby("class_idx", sort=True)["delta"]
        .agg(["sum", "count"])
    )
    sums = grouped["sum"].to_numpy()
    counts = grouped["count"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    # Chunking avoids a large (n_boot x n_classes) temporary array.
    for start in range(0, n_boot, 250):
        stop = min(start + 250, n_boot)
        draws = rng.integers(0, len(grouped), size=(stop - start, len(grouped)))
        boot[start:stop] = sums[draws].sum(1) / counts[draws].sum(1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def overall_tables(frames: dict[str, pd.DataFrame]) -> None:
    rows = []
    target_rows = []
    for method in METHODS:
        with (GENERATED_ROOT / method / "results.json").open() as f:
            global_metrics = json.load(f)
        with (PIXEL_ROOT / f"{method}.json").open() as f:
            is_metrics = json.load(f)
        quality = frames[method]
        rows.append({
            "method": method,
            "n_images": int(global_metrics["n_images"]),
            "fid": global_metrics["fid"],
            "precision": global_metrics["precision"],
            "recall": global_metrics["recall"],
            "inception_score": is_metrics["inception_score"],
            "inception_score_split_std": is_metrics["inception_score_std"],
            "clipiqa": quality["clipiqa"].mean(),
            "hpsv2_1": quality["hpsv2_1"].mean(),
            "saturation": global_metrics["saturation"],
            "contrast": global_metrics["contrast"],
            "target_probability": quality["target_prob"].mean(),
            "target_top1_rate": quality["target_top1"].mean(),
        })
        target_rows.append({
            "method": method,
            "n_images": len(quality),
            "target_probability_mean": quality["target_prob"].mean(),
            "target_probability_std": quality["target_prob"].std(ddof=1),
            "target_rank_mean": quality["target_rank"].mean(),
            "target_top1_rate": quality["target_top1"].mean(),
            "target_top5_rate": quality["target_top5"].mean(),
            "prediction_entropy_mean": quality["prediction_entropy"].mean(),
        })
    overall = pd.DataFrame(rows)
    overall.to_csv(HERE / "overall_metrics.csv", index=False, float_format="%.8f")

    display = overall.copy()
    for column in ("precision", "recall", "clipiqa", "hpsv2_1", "saturation",
                   "contrast", "target_probability", "target_top1_rate"):
        display[column] = (100 * display[column]).round(2)
    display["fid"] = display["fid"].round(2)
    display["inception_score"] = display["inception_score"].round(2)
    display["inception_score_split_std"] = display["inception_score_split_std"].round(2)
    display.to_csv(HERE / "overall_metrics_display.csv", index=False)
    pd.DataFrame(target_rows).to_csv(
        HERE / "target_class_metrics.csv", index=False, float_format="%.8f"
    )


def failure_tables(frames: dict[str, pd.DataFrame]) -> None:
    profile_rows: list[dict] = []
    detail_rows: list[dict] = []
    overview_rows: list[dict] = []
    membership_rows: list[pd.DataFrame] = []

    source_methods = tuple(dict.fromkeys(source for source, _, _ in PAIRS))
    masks_by_method = {method: subset_masks(frames[method]) for method in source_methods}
    for method in source_methods:
        source = frames[method]
        membership = source[["index", "noise_seed", "class_idx", "class_name", "image"]].copy()
        membership.insert(0, "source_method", method)
        for subset, mask in masks_by_method[method].items():
            membership[subset] = mask.astype(np.uint8)
            selected = source.loc[mask]
            row = {
                "source_method": method,
                "subset": subset,
                "n": len(selected),
                "n_classes": selected["class_idx"].nunique(),
            }
            for metric in METRICS:
                row[f"{metric}_mean"] = selected[metric].mean()
            profile_rows.append(row)
        membership_rows.append(membership)

    seed = 20260813
    for source_name, comparison_name, direction_label in PAIRS:
        source = frames[source_name]
        comparison = frames[comparison_name]
        keys = ["index", "noise_seed", "class_idx"]
        if not source[keys].equals(comparison[keys]):
            raise ValueError(f"paired keys differ: {source_name} vs {comparison_name}")

        for subset, mask in masks_by_method[source_name].items():
            src = source.loc[mask].reset_index(drop=True)
            dst = comparison.loc[mask].reset_index(drop=True)
            overview = {
                "direction": direction_label,
                "source_method": source_name,
                "comparison_method": comparison_name,
                "subset": subset,
                "n": len(src),
                "n_classes": src["class_idx"].nunique(),
            }
            for metric, favorable_direction in METRICS.items():
                source_values = src[metric].to_numpy(dtype=float)
                comparison_values = dst[metric].to_numpy(dtype=float)
                delta = comparison_values - source_values
                favorable = delta > 0 if favorable_direction == "higher" else delta < 0
                unfavorable = delta < 0 if favorable_direction == "higher" else delta > 0
                ci_low, ci_high = class_bootstrap_ci(
                    src["class_idx"].to_numpy(), delta, seed
                )
                seed += 1
                detail_rows.append({
                    **{key: overview[key] for key in (
                        "direction", "source_method", "comparison_method", "subset", "n", "n_classes"
                    )},
                    "metric": metric,
                    "favorable_direction": favorable_direction,
                    "source_mean": source_values.mean(),
                    "comparison_mean": comparison_values.mean(),
                    "mean_delta_comparison_minus_source": delta.mean(),
                    "class_bootstrap_ci95_low": ci_low,
                    "class_bootstrap_ci95_high": ci_high,
                    "favorable_count": int(favorable.sum()),
                    "favorable_rate": favorable.mean(),
                    "unfavorable_count": int(unfavorable.sum()),
                    "unchanged_count": int((~favorable & ~unfavorable).sum()),
                })
                overview[f"{metric}_source_mean"] = source_values.mean()
                overview[f"{metric}_comparison_mean"] = comparison_values.mean()
                overview[f"{metric}_delta"] = delta.mean()
                overview[f"{metric}_favorable_count"] = int(favorable.sum())
                overview[f"{metric}_favorable_rate"] = favorable.mean()

            source_top1 = src["target_top1"].to_numpy(dtype=bool)
            comparison_top1 = dst["target_top1"].to_numpy(dtype=bool)
            overview["target_top1_recovered_count"] = int((~source_top1 & comparison_top1).sum())
            overview["target_top1_lost_count"] = int((source_top1 & ~comparison_top1).sum())
            overview["hps_and_clipiqa_both_improved_count"] = int(
                ((dst["hpsv2_1"] > src["hpsv2_1"]) & (dst["clipiqa"] > src["clipiqa"])).sum()
            )
            overview_rows.append(overview)

    pd.DataFrame(profile_rows).to_csv(
        HERE / "failure_subset_profiles.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(detail_rows).to_csv(
        HERE / "failure_subset_metric_details.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(overview_rows).to_csv(
        HERE / "failure_subset_overview.csv", index=False, float_format="%.8f"
    )
    overview_frame = pd.DataFrame(overview_rows)
    primary_columns = [
        "direction", "source_method", "comparison_method", "subset", "n", "n_classes",
        "hpsv2_1_source_mean", "hpsv2_1_comparison_mean", "hpsv2_1_delta",
        "hpsv2_1_favorable_count", "hpsv2_1_favorable_rate",
        "clipiqa_source_mean", "clipiqa_comparison_mean", "clipiqa_delta",
        "clipiqa_favorable_count", "clipiqa_favorable_rate",
        "hps_and_clipiqa_both_improved_count",
        "mono_fraction_source_mean", "mono_fraction_comparison_mean", "mono_fraction_delta",
        "saturation_source_mean", "saturation_comparison_mean", "saturation_delta",
        "contrast_source_mean", "contrast_comparison_mean", "contrast_delta",
        "target_prob_source_mean", "target_prob_comparison_mean", "target_prob_delta",
        "target_prob_favorable_count", "target_prob_favorable_rate",
        "target_top1_source_mean", "target_top1_comparison_mean", "target_top1_delta",
        "target_top1_recovered_count", "target_top1_lost_count",
    ]
    overview_frame.loc[
        overview_frame["subset"] == "low_conf_and_monochrome", primary_columns
    ].to_csv(HERE / "primary_failure_subset_summary.csv", index=False, float_format="%.8f")
    pd.concat(membership_rows, ignore_index=True).to_csv(
        HERE / "failure_subset_membership.csv.gz", index=False, compression="gzip"
    )


def main() -> None:
    HERE.mkdir(parents=True, exist_ok=True)
    frames = {method: load_method(method) for method in METHODS}
    overall_tables(frames)
    failure_tables(frames)
    print(f"Wrote consolidated results to {HERE}")


if __name__ == "__main__":
    main()
