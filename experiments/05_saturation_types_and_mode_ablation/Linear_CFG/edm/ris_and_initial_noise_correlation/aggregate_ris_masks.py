#!/usr/bin/env python3
"""Aggregate RIS-mask predictions into tables and non-heatmap class figures."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

try:
    from .ris_overlap_common import (
        DEFAULT_RESULTS_ROOT,
        METHOD_IDS,
        N_PIXELS,
        PREDICTOR_SPECS,
        RIS_THRESHOLDS,
        atomic_json,
        binary_accuracy_from_counts,
        expected_bernoulli_accuracy,
        safe_ratio,
    )
except ImportError:
    from ris_overlap_common import (
        DEFAULT_RESULTS_ROOT,
        METHOD_IDS,
        N_PIXELS,
        PREDICTOR_SPECS,
        RIS_THRESHOLDS,
        atomic_json,
        binary_accuracy_from_counts,
        expected_bernoulli_accuracy,
        safe_ratio,
    )


COHORT_SPECS: tuple[tuple[str, float | None, str], ...] = (
    ("all", None, "All samples"),
    ("coverage_ge10", 0.10, "Actual coverage >= 10%"),
    ("coverage_ge20", 0.20, "Actual coverage >= 20%"),
    ("coverage_ge50", 0.50, "Actual coverage >= 50%"),
)
METRICS = ("precision", "recall", "iou")
AGGREGATED_METRICS = (*METRICS, "accuracy")
FAMILY_ORDER = (
    "full",
    "gaussian_top1",
    "gaussian_top3",
    "gaussian_top5",
    "gaussian_top10",
    "regression_top1",
    "regression_top3",
    "regression_top5",
    "regression_top10",
)
FAMILY_TITLES = {
    "full": "Full-basis predictors",
    "gaussian_top1": "Analytic Gaussian reconstruction: mean + u1",
    "gaussian_top3": "Analytic Gaussian reconstruction: mean + u1..u3",
    "gaussian_top5": "Analytic Gaussian reconstruction: mean + u1..u5",
    "gaussian_top10": "Analytic Gaussian reconstruction: mean + u1..u10",
    "regression_top1": "Cross-fitted regression: mean + u1",
    "regression_top3": "Cross-fitted regression: mean + u1..u3",
    "regression_top5": "Cross-fitted regression: mean + u1..u5",
    "regression_top10": "Cross-fitted regression: mean + u1..u10",
}


def cohort_mask(actual: np.ndarray, coverage: float | None) -> np.ndarray:
    if coverage is None:
        return np.ones(actual.shape, dtype=bool)
    return actual >= math.ceil(coverage * N_PIXELS)


def mean_valid_ratio(
    numerator: np.ndarray, denominator: np.ndarray
) -> tuple[float, int]:
    """Mean of per-sample ratios, excluding undefined zero denominators."""
    valid = denominator > 0
    if not np.any(valid):
        return float("nan"), 0
    return float(np.mean(numerator[valid] / denominator[valid])), int(valid.sum())


def validate_raw(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as source:
        required = {
            "class_idx",
            "seeds",
            "ris_thresholds",
            "method_ids",
            "actual_count",
            "predicted_count",
            "intersection_count",
            "union_count",
        }
        missing = required.difference(source.files)
        if missing:
            raise ValueError(f"{path} lacks keys {sorted(missing)}")
        data = {key: source[key] for key in source.files}
    thresholds = data["ris_thresholds"].astype(np.float64)
    if not np.array_equal(thresholds, np.asarray(RIS_THRESHOLDS)):
        raise ValueError(f"{path} has unexpected RIS thresholds {thresholds.tolist()}")
    methods = tuple(str(value) for value in data["method_ids"].tolist())
    if methods != METHOD_IDS:
        raise ValueError(f"{path} has unexpected method order")
    actual = data["actual_count"].astype(np.int64)
    predicted = data["predicted_count"].astype(np.int64)
    intersection = data["intersection_count"].astype(np.int64)
    union = data["union_count"].astype(np.int64)
    expected_shape = (len(RIS_THRESHOLDS), len(METHOD_IDS), len(data["seeds"]))
    if predicted.shape != expected_shape or intersection.shape != expected_shape or union.shape != expected_shape:
        raise ValueError(f"{path} has invalid overlap-array shapes")
    if actual.shape != (len(RIS_THRESHOLDS), len(data["seeds"])):
        raise ValueError(f"{path} has invalid actual_count shape")
    if np.any(actual < 0) or np.any(actual > N_PIXELS) or np.any(predicted < 0) or np.any(predicted > N_PIXELS):
        raise ValueError(f"{path} has out-of-range pixel counts")
    if np.any(intersection > actual[:, None, :]) or np.any(intersection > predicted):
        raise ValueError(f"{path} violates intersection containment")
    if not np.array_equal(union, actual[:, None, :] + predicted - intersection):
        raise ValueError(f"{path} violates the union identity")
    return data


def class_rows(paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    class_ids: list[int] = []
    samples_by_class: dict[int, int] = {}
    for path in paths:
        data = validate_raw(path)
        class_idx = int(data["class_idx"])
        class_ids.append(class_idx)
        samples_by_class[class_idx] = len(data["seeds"])
        actual_all = data["actual_count"].astype(np.int64)
        predicted_all = data["predicted_count"].astype(np.int64)
        intersection_all = data["intersection_count"].astype(np.int64)
        union_all = data["union_count"].astype(np.int64)
        for alpha_index, alpha in enumerate(RIS_THRESHOLDS):
            actual = actual_all[alpha_index]
            for cohort_id, coverage, cohort_label in COHORT_SPECS:
                selected = cohort_mask(actual, coverage)
                for method_index, spec in enumerate(PREDICTOR_SPECS):
                    actual_pixels = int(actual[selected].sum())
                    predicted_values = predicted_all[alpha_index, method_index, selected]
                    intersection_values = intersection_all[alpha_index, method_index, selected]
                    union_values = union_all[alpha_index, method_index, selected]
                    actual_values = actual[selected]
                    predicted_pixels = int(predicted_values.sum())
                    intersection_pixels = int(intersection_values.sum())
                    union_pixels = int(union_values.sum())
                    total_pixels = int(selected.sum()) * N_PIXELS
                    correct_pixels = intersection_pixels + total_pixels - union_pixels
                    sample_precision, sample_precision_n = mean_valid_ratio(
                        intersection_values, predicted_values
                    )
                    sample_recall, sample_recall_n = mean_valid_ratio(
                        intersection_values, actual_values
                    )
                    sample_iou, sample_iou_n = mean_valid_ratio(
                        intersection_values, union_values
                    )
                    rows.append(
                        {
                            "class_idx": class_idx,
                            "ris_threshold": alpha,
                            "cohort": cohort_id,
                            "cohort_label": cohort_label,
                            "coverage_threshold": coverage,
                            "method_id": spec["method_id"],
                            "method_label": spec["label"],
                            "family": spec["family"],
                            "top_k": spec["top_k"],
                            "threshold_offset": spec["threshold_offset"],
                            "prediction_threshold": alpha + float(spec["threshold_offset"]),
                            "n_samples": int(selected.sum()),
                            "total_pixels": total_pixels,
                            "actual_pixels": actual_pixels,
                            "predicted_pixels": predicted_pixels,
                            "intersection_pixels": intersection_pixels,
                            "union_pixels": union_pixels,
                            "correct_pixels": correct_pixels,
                            "n_actual_positive": int(np.sum(actual_values > 0)),
                            "n_predicted_positive": int(np.sum(predicted_values > 0)),
                            "n_union_positive": int(np.sum(union_values > 0)),
                            "precision": safe_ratio(intersection_pixels, predicted_pixels),
                            "recall": safe_ratio(intersection_pixels, actual_pixels),
                            "iou": safe_ratio(intersection_pixels, union_pixels),
                            "accuracy": binary_accuracy_from_counts(
                                intersection_pixels, union_pixels, total_pixels
                            ),
                            "sample_macro_precision": sample_precision,
                            "sample_macro_precision_n": sample_precision_n,
                            "sample_macro_recall": sample_recall,
                            "sample_macro_recall_n": sample_recall_n,
                            "sample_macro_iou": sample_iou,
                            "sample_macro_iou_n": sample_iou_n,
                            # Every sample has the same 4,096-pixel denominator, so
                            # sample-macro and pooled accuracy are exactly identical.
                            "sample_macro_accuracy": safe_ratio(
                                correct_pixels, total_pixels
                            ),
                            "sample_macro_accuracy_n": int(selected.sum()),
                        }
                    )
    manifest = {
        "n_classes": len(class_ids),
        "classes": sorted(class_ids),
        "samples_by_class": samples_by_class,
        "n_raw_files": len(paths),
    }
    return rows, manifest


def overall_rows(per_class: pd.DataFrame) -> list[dict[str, Any]]:
    grouping = [
        "ris_threshold",
        "cohort",
        "cohort_label",
        "coverage_threshold",
        "method_id",
        "method_label",
        "family",
        "top_k",
        "threshold_offset",
        "prediction_threshold",
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in per_class.groupby(grouping, dropna=False, sort=False):
        row = dict(zip(grouping, keys, strict=True))
        actual = int(group["actual_pixels"].sum())
        predicted = int(group["predicted_pixels"].sum())
        intersection = int(group["intersection_pixels"].sum())
        union = int(group["union_pixels"].sum())
        total = int(group["total_pixels"].sum())
        correct = int(group["correct_pixels"].sum())
        row.update(
            {
                "n_classes": int(group["class_idx"].nunique()),
                "n_samples": int(group["n_samples"].sum()),
                "total_pixels": total,
                "actual_pixels": actual,
                "predicted_pixels": predicted,
                "intersection_pixels": intersection,
                "union_pixels": union,
                "correct_pixels": correct,
                "micro_precision": safe_ratio(intersection, predicted),
                "micro_recall": safe_ratio(intersection, actual),
                "micro_iou": safe_ratio(intersection, union),
                "micro_accuracy": binary_accuracy_from_counts(
                    intersection, union, total
                ),
            }
        )
        for metric in AGGREGATED_METRICS:
            valid_counts = group[f"sample_macro_{metric}_n"].to_numpy(dtype=np.int64)
            values = group[f"sample_macro_{metric}"].to_numpy(dtype=np.float64)
            valid = (valid_counts > 0) & np.isfinite(values)
            total_valid = int(valid_counts[valid].sum())
            row[f"sample_macro_{metric}"] = (
                float(np.sum(values[valid] * valid_counts[valid]) / total_valid)
                if total_valid > 0
                else float("nan")
            )
            row[f"sample_macro_{metric}_n"] = total_valid
        for metric in AGGREGATED_METRICS:
            values = group[metric].to_numpy(dtype=np.float64)
            finite = np.isfinite(values)
            row[f"class_macro_{metric}"] = float(np.mean(values[finite])) if finite.any() else float("nan")
            row[f"class_macro_{metric}_n"] = int(finite.sum())
        rows.append(row)
    return rows


def write_markdown_table(overall: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Initial-noise RIS mask prediction",
        "",
        "Both pixel-pooled scores and means of per-sample scores are shown. ",
        "Per-sample means exclude undefined zero-denominator samples; valid counts are in the CSV.",
        "Cohorts are selected from the actual trained-model image at the same RIS threshold.",
        "",
    ]
    for alpha in RIS_THRESHOLDS:
        lines.extend([f"## RIS threshold {alpha:.2f}", ""])
        selected = overall[np.isclose(overall["ris_threshold"], alpha)]
        lines.append(
            "| Cohort | Predictor | Pred. threshold | Pooled P | Pooled R | Pooled IoU | "
            "Sample-mean P | Sample-mean R | Sample-mean IoU | N |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for _, row in selected.iterrows():
            lines.append(
                f"| {row['cohort_label']} | {row['method_label']} | "
                f"{row['prediction_threshold']:.2f} | {row['micro_precision']:.4f} | "
                f"{row['micro_recall']:.4f} | {row['micro_iou']:.4f} | "
                f"{row['sample_macro_precision']:.4f} | "
                f"{row['sample_macro_recall']:.4f} | {row['sample_macro_iou']:.4f} | "
                f"{int(row['n_samples']):,} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def overall_figures(overall: pd.DataFrame, figures_root: Path) -> None:
    figures_root.mkdir(parents=True, exist_ok=True)
    colors = plt.get_cmap("tab20")(np.linspace(0.0, 0.95, len(METHOD_IDS)))
    aggregations = (
        ("micro", "Pixel-pooled", ""),
        ("sample_macro", "Mean of per-sample metrics", "sample_macro_"),
    )
    for aggregation, aggregation_label, filename_prefix in aggregations:
        for alpha in RIS_THRESHOLDS:
            subset = overall[np.isclose(overall["ris_threshold"], alpha)]
            figure, axes = plt.subplots(4, 3, figsize=(20.5, 28.0), sharex=True, sharey=True)
            y = np.arange(len(METHOD_IDS))
            for row_index, (cohort_id, _, cohort_label) in enumerate(COHORT_SPECS):
                cohort = subset[subset["cohort"] == cohort_id].set_index("method_id").loc[list(METHOD_IDS)]
                for column, metric in enumerate(METRICS):
                    axis = axes[row_index, column]
                    values = cohort[f"{aggregation}_{metric}"].to_numpy(dtype=np.float64)
                    bars = axis.barh(y, values, color=colors, height=0.72)
                    for bar, value in zip(bars, values, strict=True):
                        if np.isfinite(value):
                            axis.text(
                                min(value + 0.008, 1.055),
                                bar.get_y() + bar.get_height() / 2,
                                f"{value:.3f}",
                                va="center",
                                ha="left",
                                fontsize=7,
                            )
                    axis.set_xlim(0.0, 1.10)
                    axis.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
                    axis.set_axisbelow(True)
                    axis.set_title(f"{cohort_label}\n{metric.title()}", fontsize=11)
                    if column == 0:
                        axis.set_yticks(y, cohort["method_label"].tolist(), fontsize=8)
                    axis.invert_yaxis()
                    for spine in axis.spines.values():
                        spine.set_visible(False)
            figure.suptitle(
                f"RIS-mask overlap from initial noise | {aggregation_label} | "
                f"actual alpha={alpha:.2f}",
                fontsize=16,
                y=0.995,
            )
            figure.tight_layout(rect=(0, 0, 1, 0.985))
            stem = figures_root / (
                f"overall_metrics_{filename_prefix}alpha{int(round(alpha * 100)):03d}"
            )
            figure.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
            figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(figure)
            print(f"[figure] {stem.with_suffix('.png')}", flush=True)


def threshold_setting_label(row: pd.Series) -> str:
    offset = float(row["threshold_offset"])
    if math.isclose(offset, 0.0, abs_tol=1e-12):
        threshold = "alpha"
    else:
        threshold = f"alpha-{abs(offset):.1f}"
    return f"top-{int(row['top_k'])}, {threshold}"


def best_family_rows(
    condition: pd.DataFrame, value_column: str
) -> list[tuple[str, pd.Series, str | None]]:
    """Select fixed full predictors and the best truncated family configurations."""
    selections: list[tuple[str, pd.Series, str | None]] = []
    for label, method_id in (
        ("Full linear Heun", "full_heun"),
        ("Full analytic ODE", "full_probability_ode"),
    ):
        row = condition[condition["method_id"] == method_id].iloc[0]
        selections.append((label, row, None))
    for label, family_prefix in (
        ("Gaussian (best)", "gaussian_top"),
        ("Cross-fit regression (best)", "regression_top"),
    ):
        candidates = condition[
            condition["family"].astype(str).str.startswith(family_prefix)
        ]
        finite = candidates[np.isfinite(candidates[value_column])]
        if finite.empty:
            row = candidates.iloc[0]
            setting = None
        else:
            row = finite.loc[finite[value_column].idxmax()]
            setting = threshold_setting_label(row)
        selections.append((label, row, setting))
    return selections


def accuracy_comparison_rows(overall: pd.DataFrame) -> list[dict[str, Any]]:
    """Build the six-row binary-classification comparison for every condition."""
    rows: list[dict[str, Any]] = []
    for alpha in RIS_THRESHOLDS:
        alpha_data = overall[np.isclose(overall["ris_threshold"], alpha)]
        for cohort_id, _, cohort_label in COHORT_SPECS:
            condition = alpha_data[alpha_data["cohort"] == cohort_id]
            if condition.empty:
                raise ValueError(f"no rows for alpha={alpha:.2f}, cohort={cohort_id}")
            reference = condition.iloc[0]
            total_pixels = int(reference["total_pixels"])
            actual_pixels = int(reference["actual_pixels"])
            n_samples = int(reference["n_samples"])
            prevalence = safe_ratio(actual_pixels, total_pixels)

            selected = best_family_rows(condition, "micro_accuracy")
            by_label = {label: (row, setting) for label, row, setting in selected}
            predictor_specs = (
                ("Full analytic ODE", *by_label["Full analytic ODE"]),
                ("Full linear Heun", *by_label["Full linear Heun"]),
                ("Gaussian (best)", *by_label["Gaussian (best)"]),
                (
                    "Cross-fit regression (best)",
                    *by_label["Cross-fit regression (best)"],
                ),
            )
            condition_rows: list[dict[str, Any]] = []
            for display_label, predictor, setting in predictor_specs:
                micro_accuracy = float(predictor["micro_accuracy"])
                sample_accuracy = float(predictor["sample_macro_accuracy"])
                if not math.isclose(
                    micro_accuracy, sample_accuracy, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise ValueError(
                        "pooled and sample-macro pixel accuracy should be identical"
                    )
                condition_rows.append(
                    {
                        "ris_threshold": alpha,
                        "cohort": cohort_id,
                        "cohort_label": cohort_label,
                        "n_samples": n_samples,
                        "total_pixels": total_pixels,
                        "actual_pixels": actual_pixels,
                        "actual_ris_prevalence": prevalence,
                        "comparison_id": str(predictor["method_id"]),
                        "comparison_label": display_label,
                        "comparison_family": str(predictor["family"]),
                        "selected_method_id": str(predictor["method_id"]),
                        "selected_setting": setting,
                        "top_k": int(predictor["top_k"]),
                        "threshold_offset": float(predictor["threshold_offset"]),
                        "prediction_threshold": float(
                            predictor["prediction_threshold"]
                        ),
                        "accuracy": micro_accuracy,
                    }
                )

            majority_negative_probability = 1.0 if prevalence <= 0.5 else 0.0
            majority_setting = (
                "Always non-RIS"
                if majority_negative_probability == 1.0
                else "Always RIS"
            )
            baseline_specs = (
                (
                    "baseline_majority_class",
                    "Majority-class baseline",
                    majority_negative_probability,
                    majority_setting,
                ),
                (
                    "baseline_95pct_non_ris",
                    "95% non-RIS random (expected)",
                    0.95,
                    "P(non-RIS)=0.95",
                ),
            )
            for baseline_id, label, negative_probability, setting in baseline_specs:
                condition_rows.append(
                    {
                        "ris_threshold": alpha,
                        "cohort": cohort_id,
                        "cohort_label": cohort_label,
                        "n_samples": n_samples,
                        "total_pixels": total_pixels,
                        "actual_pixels": actual_pixels,
                        "actual_ris_prevalence": prevalence,
                        "comparison_id": baseline_id,
                        "comparison_label": label,
                        "comparison_family": "baseline",
                        "selected_method_id": baseline_id,
                        "selected_setting": setting,
                        "top_k": 0,
                        "threshold_offset": float("nan"),
                        "prediction_threshold": float("nan"),
                        "accuracy": expected_bernoulli_accuracy(
                            actual_pixels,
                            total_pixels,
                            negative_probability=negative_probability,
                        ),
                    }
                )
            always_non_ris = expected_bernoulli_accuracy(
                actual_pixels,
                total_pixels,
                negative_probability=1.0,
            )
            majority_baseline = condition_rows[-2]["accuracy"]
            best_baseline = max(row["accuracy"] for row in condition_rows[-2:])
            for comparison_order, row in enumerate(condition_rows):
                row["comparison_order"] = comparison_order
                row["accuracy_lift_vs_always_non_ris"] = (
                    row["accuracy"] - always_non_ris
                )
                row["accuracy_lift_vs_majority_baseline"] = (
                    row["accuracy"] - majority_baseline
                )
                row["accuracy_lift_vs_best_baseline"] = (
                    row["accuracy"] - best_baseline
                )
            rows.extend(condition_rows)
    return rows


def write_accuracy_markdown(accuracy: pd.DataFrame, path: Path) -> None:
    lines = [
        "# Binary RIS-pixel classification accuracy",
        "",
        "Accuracy counts both RIS and non-RIS pixels. The majority-class baseline is exact; ",
        "the 95% non-RIS baseline is its Bernoulli expected accuracy, not one random draw. ",
        "Gaussian and cross-fit settings maximize accuracy independently within each cell.",
        "",
    ]
    for alpha in RIS_THRESHOLDS:
        lines.extend([f"## RIS threshold {alpha:.2f}", ""])
        selected = accuracy[np.isclose(accuracy["ris_threshold"], alpha)]
        lines.append(
            "| Cohort | Method | Selected setting | Accuracy | Lift vs majority | N |"
        )
        lines.append("|---|---|---|---:|---:|---:|")
        for _, row in selected.iterrows():
            setting = row["selected_setting"]
            setting_text = "fixed" if pd.isna(setting) else str(setting)
            lines.append(
                f"| {row['cohort_label']} | {row['comparison_label']} | "
                f"{setting_text} | {row['accuracy']:.4f} | "
                f"{row['accuracy_lift_vs_majority_baseline']:+.4f} | "
                f"{int(row['n_samples']):,} |"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def accuracy_bar_figures(accuracy: pd.DataFrame, figures_root: Path) -> None:
    labels = (
        "Full analytic ODE",
        "Full linear Heun",
        "Gaussian (best)",
        "Cross-fit regression (best)",
        "Majority-class baseline",
        "95% non-RIS random (expected)",
    )
    colors = ("#2878b5", "#5ba3d0", "#7963a7", "#2a9d8f", "#6c757d", "#b8bdc2")
    y = np.arange(len(labels))
    for alpha in RIS_THRESHOLDS:
        figure, axes = plt.subplots(2, 2, figsize=(15.0, 9.5), sharex=True)
        alpha_data = accuracy[np.isclose(accuracy["ris_threshold"], alpha)]
        for axis, (cohort_id, _, cohort_label) in zip(
            axes.flat, COHORT_SPECS, strict=True
        ):
            condition = alpha_data[alpha_data["cohort"] == cohort_id].set_index(
                "comparison_label"
            ).loc[list(labels)]
            values = condition["accuracy"].to_numpy(dtype=np.float64)
            plot_labels: list[str] = []
            for label, (_, row) in zip(labels, condition.iterrows(), strict=True):
                setting = row["selected_setting"]
                if label in {
                    "Gaussian (best)",
                    "Cross-fit regression (best)",
                    "Majority-class baseline",
                }:
                    plot_labels.append(f"{label}\n[{setting}]")
                else:
                    plot_labels.append(label)
            bars = axis.barh(y, values, color=colors, height=0.68)
            for bar, value, family in zip(
                bars, values, condition["comparison_family"], strict=True
            ):
                axis.text(
                    max(value - 0.012, 0.01),
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.4f}",
                    va="center",
                    ha="right",
                    fontsize=9,
                    color="white" if family != "baseline" else "#202428",
                    weight="bold",
                )
            prevalence = float(condition["actual_ris_prevalence"].iloc[0])
            axis.set_yticks(y, plot_labels, fontsize=8.5)
            axis.invert_yaxis()
            axis.set_xlim(0.0, 1.0)
            axis.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
            axis.set_axisbelow(True)
            axis.set_title(
                f"{cohort_label}\nactual RIS prevalence={prevalence:.1%}",
                fontsize=11,
            )
            for spine in axis.spines.values():
                spine.set_visible(False)
        for axis in axes[-1]:
            axis.set_xlabel("Pixel classification accuracy")
        figure.suptitle(
            f"Binary RIS-pixel classification from initial noise | actual alpha={alpha:.2f}",
            fontsize=16,
            weight="bold",
            y=0.995,
        )
        figure.text(
            0.5,
            0.008,
            "Gaussian and cross-fit settings are selected by accuracy in each panel. "
            "The 95% non-RIS baseline shows expected accuracy.",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#4b4f54",
        )
        figure.tight_layout(rect=(0.02, 0.035, 0.99, 0.96), h_pad=2.0, w_pad=2.0)
        stem = figures_root / f"binary_accuracy_alpha{int(round(alpha * 100)):03d}"
        figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
        figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)
        print(f"[figure] {stem.with_suffix('.png')}", flush=True)


def accuracy_table_figure(accuracy: pd.DataFrame, figures_root: Path) -> None:
    row_labels = (
        "Full analytic ODE",
        "Full linear Heun",
        "Gaussian (best)",
        "Cross-fit regression (best)",
        "Majority-class baseline",
        "95% non-RIS random (expected)",
    )
    column_labels = ("All", "Actual RIS >= 10%", "Actual RIS >= 20%", "Actual RIS >= 50%")
    row_colors = ("#dceafa", "#edf3fb", "#eee6f6", "#dff3f5", "#e1e3e5", "#f0f1f2")
    figure, axes = plt.subplots(3, 1, figsize=(15.5, 14.2))
    for axis, alpha in zip(axes, RIS_THRESHOLDS, strict=True):
        alpha_data = accuracy[np.isclose(accuracy["ris_threshold"], alpha)]
        cell_text = [["" for _ in COHORT_SPECS] for _ in row_labels]
        cell_values = np.full(
            (len(row_labels), len(COHORT_SPECS)), np.nan, dtype=np.float64
        )
        for column, (cohort_id, _, _) in enumerate(COHORT_SPECS):
            condition = alpha_data[alpha_data["cohort"] == cohort_id].set_index(
                "comparison_label"
            ).loc[list(row_labels)]
            for row_index, (label, (_, row)) in enumerate(
                zip(row_labels, condition.iterrows(), strict=True)
            ):
                value = float(row["accuracy"])
                cell_values[row_index, column] = value
                if label in {
                    "Gaussian (best)",
                    "Cross-fit regression (best)",
                    "Majority-class baseline",
                }:
                    cell_text[row_index][column] = (
                        f"{value:.4f}\n({row['selected_setting']})"
                    )
                elif label == "95% non-RIS random (expected)":
                    cell_text[row_index][column] = f"{value:.4f}\n(expected)"
                else:
                    cell_text[row_index][column] = f"{value:.4f}"
        cell_colors = [
            [row_colors[row_index] for _ in COHORT_SPECS]
            for row_index in range(len(row_labels))
        ]
        table = axis.table(
            cellText=cell_text,
            rowLabels=row_labels,
            colLabels=column_labels,
            cellColours=cell_colors,
            cellLoc="center",
            rowLoc="center",
            loc="center",
            colWidths=[0.205] * len(COHORT_SPECS),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9.5)
        table.scale(1.0, 2.25)
        for cell in table.get_celld().values():
            cell.set_edgecolor("#b9bec4")
        for column in range(len(COHORT_SPECS)):
            header = table[(0, column)]
            header.set_facecolor("#343a40")
            header.get_text().set_color("white")
            header.get_text().set_weight("bold")
        for row_index, color in enumerate(row_colors, start=1):
            label_cell = table[(row_index, -1)]
            label_cell.set_facecolor(color)
            label_cell.get_text().set_weight("bold")
            label_cell.get_text().set_ha("left")
        for column in range(len(COHORT_SPECS)):
            winner = int(np.nanargmax(cell_values[:, column]))
            winner_cell = table[(winner + 1, column)]
            winner_cell.set_facecolor("#d9f2d9")
            winner_cell.set_edgecolor("#27823b")
            winner_cell.set_linewidth(2.0)
            winner_cell.get_text().set_weight("bold")
        axis.set_title(
            f"Actual RIS threshold alpha = {alpha:.2f}",
            fontsize=12,
            weight="bold",
            pad=9,
        )
        axis.axis("off")
    figure.suptitle(
        "Binary RIS-pixel classification accuracy\n"
        "Four prediction families vs. two input-independent baselines",
        fontsize=16,
        weight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.008,
        "Gaussian and cross-fit settings maximize accuracy independently in each cell. "
        "The majority baseline predicts RIS when RIS prevalence exceeds 50%; "
        "otherwise it predicts non-RIS. The random baseline is an expectation "
        "with P(non-RIS)=0.95. "
        "Green border marks the highest accuracy in each cohort.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4b4f54",
    )
    figure.tight_layout(rect=(0.02, 0.035, 0.99, 0.955), h_pad=1.8)
    stem = figures_root / "binary_accuracy_comparison_table"
    figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {stem.with_suffix('.png')}", flush=True)


def best_method_table_figures(overall: pd.DataFrame, figures_root: Path) -> None:
    """Render six metric tables; no CSV is created by this presentation step."""
    output_root = figures_root / "best_method_tables"
    output_root.mkdir(parents=True, exist_ok=True)
    row_colors = ("#dceafa", "#edf3fb", "#eee6f6", "#dff3f5")
    aggregations = (
        ("micro", "Micro: pixel-pooled over the cohort"),
        ("sample_macro", "Macro: mean of per-sample metrics"),
    )
    column_labels = ("All", "Actual RIS >= 10%", "Actual RIS >= 20%", "Actual RIS >= 50%")
    for aggregation, aggregation_title in aggregations:
        for metric in METRICS:
            value_column = f"{aggregation}_{metric}"
            figure, axes = plt.subplots(3, 1, figsize=(13.5, 12.2))
            for axis, alpha in zip(axes, RIS_THRESHOLDS, strict=True):
                alpha_data = overall[np.isclose(overall["ris_threshold"], alpha)]
                cell_text = [["" for _ in COHORT_SPECS] for _ in range(4)]
                cell_values = np.full((4, len(COHORT_SPECS)), np.nan, dtype=np.float64)
                row_labels: list[str] | None = None
                for column, (cohort_id, _, _) in enumerate(COHORT_SPECS):
                    condition = alpha_data[alpha_data["cohort"] == cohort_id]
                    selected = best_family_rows(condition, value_column)
                    if row_labels is None:
                        row_labels = [label for label, _, _ in selected]
                    for row_index, (_, row, setting) in enumerate(selected):
                        value = float(row[value_column])
                        cell_values[row_index, column] = value
                        if not np.isfinite(value):
                            cell_text[row_index][column] = "NA"
                        elif setting is None:
                            cell_text[row_index][column] = f"{value:.3f}"
                        else:
                            cell_text[row_index][column] = f"{value:.3f}\n({setting})"
                assert row_labels is not None
                cell_colors = [
                    [row_colors[row_index] for _ in COHORT_SPECS]
                    for row_index in range(4)
                ]
                table = axis.table(
                    cellText=cell_text,
                    rowLabels=row_labels,
                    colLabels=column_labels,
                    cellColours=cell_colors,
                    cellLoc="center",
                    rowLoc="center",
                    loc="center",
                    colWidths=[0.205] * len(COHORT_SPECS),
                )
                table.auto_set_font_size(False)
                table.set_fontsize(9.2)
                table.scale(1.0, 2.35)
                for cell in table.get_celld().values():
                    cell.set_edgecolor("#b9bec4")
                for column in range(len(COHORT_SPECS)):
                    header = table[(0, column)]
                    header.set_facecolor("#343a40")
                    header.get_text().set_color("white")
                    header.get_text().set_weight("bold")
                for row_index, color in enumerate(row_colors, start=1):
                    label_cell = table[(row_index, -1)]
                    label_cell.set_facecolor(color)
                    label_cell.get_text().set_weight("bold")
                    label_cell.get_text().set_ha("left")
                for column in range(len(COHORT_SPECS)):
                    finite_values = cell_values[:, column]
                    if np.any(np.isfinite(finite_values)):
                        winner = int(np.nanargmax(finite_values))
                        winner_cell = table[(winner + 1, column)]
                        winner_cell.set_facecolor("#d9f2d9")
                        winner_cell.set_edgecolor("#27823b")
                        winner_cell.set_linewidth(2.0)
                        winner_cell.get_text().set_weight("bold")
                axis.set_title(
                    f"Actual RIS threshold alpha = {alpha:.2f}",
                    fontsize=12,
                    weight="bold",
                    pad=9,
                )
                axis.axis("off")
            figure.suptitle(
                f"Best configuration within each prediction family — {metric.title()}\n"
                f"{aggregation_title}",
                fontsize=16,
                weight="bold",
                y=0.995,
            )
            figure.text(
                0.5,
                0.008,
                "Gaussian and regression settings are selected independently in every cell. "
                "alpha-0.1/0.2 denotes the prediction-threshold offset. "
                "Green border marks the highest value in each cohort column.",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#4b4f54",
            )
            figure.tight_layout(rect=(0.02, 0.03, 0.99, 0.96), h_pad=1.7)
            stem = output_root / f"best_methods_{aggregation}_{metric}"
            figure.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
            figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(figure)
            print(f"[figure] {stem.with_suffix('.png')}", flush=True)


def classwise_page(
    data: pd.DataFrame,
    alpha: float,
    cohort_label: str,
    family: str,
    aggregation: str,
) -> plt.Figure:
    class_ids = sorted(data["class_idx"].unique())
    family_data = data[data["family"] == family]
    family_methods = [
        method_id
        for method_id in METHOD_IDS
        if method_id in set(family_data["method_id"])
    ]
    labels = {
        method_id: str(
            family_data[family_data["method_id"] == method_id]["method_label"].iloc[0]
        )
        for method_id in family_methods
    }
    colors = plt.get_cmap("Dark2")(np.linspace(0.0, 0.8, len(family_methods)))
    offsets = np.linspace(-0.24, 0.24, len(family_methods)) if len(family_methods) > 1 else np.zeros(1)
    height = max(17.0, 0.34 * len(class_ids) + 2.5)
    figure, axes = plt.subplots(1, 3, figsize=(18.0, height), sharey=True)
    base_y = np.arange(len(class_ids), dtype=np.float64)
    for column, metric in enumerate(METRICS):
        axis = axes[column]
        for method_id, color, offset in zip(family_methods, colors, offsets, strict=True):
            method = family_data[family_data["method_id"] == method_id].set_index("class_idx").loc[class_ids]
            value_column = metric if aggregation == "pooled" else f"sample_macro_{metric}"
            values = method[value_column].to_numpy(dtype=np.float64)
            positions = base_y + offset
            axis.scatter(values, positions, s=20, color=color, label=labels[method_id], zorder=3)
            for value, position in zip(values, positions, strict=True):
                label = f"{value:.3f}" if np.isfinite(value) else "NA"
                x = value + 0.008 if np.isfinite(value) else 0.008
                axis.text(x, position, label, color=color, fontsize=5.6, va="center", ha="left")
        axis.set_xlim(-0.015, 1.115)
        axis.set_xticks(np.arange(0.0, 1.01, 0.1))
        axis.set_ylim(len(class_ids) - 0.45, -0.55)
        axis.set_yticks(base_y, [f"class {value:03d}" for value in class_ids], fontsize=6.5)
        axis.grid(axis="x", color="#dddddd", linewidth=0.65)
        axis.set_axisbelow(True)
        axis.set_title(metric.title(), fontsize=12)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.015),
        frameon=False,
        fontsize=9,
        ncol=min(3, len(family_methods)),
    )
    figure.suptitle(
        f"{FAMILY_TITLES[family]} | {aggregation.replace('_', ' ')} | "
        f"actual alpha={alpha:.2f} | {cohort_label}",
        fontsize=14,
        y=0.999,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    return figure


def classwise_pdfs(per_class: pd.DataFrame, figures_root: Path) -> None:
    output_root = figures_root / "classwise"
    output_root.mkdir(parents=True, exist_ok=True)
    for aggregation in ("pooled", "sample_macro"):
        for alpha in RIS_THRESHOLDS:
            for cohort_id, _, cohort_label in COHORT_SPECS:
                selected = per_class[
                    np.isclose(per_class["ris_threshold"], alpha)
                    & (per_class["cohort"] == cohort_id)
                ]
                aggregation_prefix = "" if aggregation == "pooled" else "sample_macro_"
                path = output_root / (
                    f"classwise_{aggregation_prefix}alpha"
                    f"{int(round(alpha * 100)):03d}_{cohort_id}.pdf"
                )
                with PdfPages(path) as pdf:
                    for family in FAMILY_ORDER:
                        figure = classwise_page(
                            selected, alpha, cohort_label, family, aggregation
                        )
                        pdf.savefig(figure, bbox_inches="tight")
                        plt.close(figure)
                print(f"[figure] {path} ({len(FAMILY_ORDER)} pages)", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--expected-classes", type=int, default=57)
    parser.add_argument("--expected-samples-per-class", type=int, default=10_000)
    parser.add_argument("--skip-classwise-figures", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.results_root.resolve()
    raw_paths = sorted((root / "raw").glob("class_*.npz"))
    if len(raw_paths) != args.expected_classes:
        raise ValueError(
            f"found {len(raw_paths)} raw class files, expected {args.expected_classes}"
        )
    rows, manifest = class_rows(raw_paths)
    if any(value != args.expected_samples_per_class for value in manifest["samples_by_class"].values()):
        raise ValueError(
            f"not every class has {args.expected_samples_per_class} samples"
        )
    tables_root = root / "tables"
    figures_root = root / "figures"
    tables_root.mkdir(parents=True, exist_ok=True)
    per_class = pd.DataFrame(rows).sort_values(
        ["ris_threshold", "cohort", "method_id", "class_idx"]
    )
    overall = pd.DataFrame(overall_rows(per_class)).sort_values(
        ["ris_threshold", "cohort", "method_id"]
    )
    accuracy = pd.DataFrame(accuracy_comparison_rows(overall)).sort_values(
        ["ris_threshold", "cohort", "comparison_order"]
    )
    per_class.to_csv(tables_root / "per_class_metrics.csv", index=False)
    overall.to_csv(tables_root / "overall_metrics.csv", index=False)
    accuracy.to_csv(tables_root / "binary_accuracy_comparison.csv", index=False)
    write_markdown_table(overall, root / "summary.md")
    write_accuracy_markdown(accuracy, root / "binary_accuracy.md")
    overall_figures(overall, figures_root)
    best_method_table_figures(overall, figures_root)
    accuracy_bar_figures(accuracy, figures_root)
    accuracy_table_figure(accuracy, figures_root)
    if not args.skip_classwise_figures:
        classwise_pdfs(per_class, figures_root)
    manifest.update(
        {
            "n_methods": len(METHOD_IDS),
            "n_ris_thresholds": len(RIS_THRESHOLDS),
            "n_cohorts": len(COHORT_SPECS),
            "per_class_table_rows": len(per_class),
            "overall_table_rows": len(overall),
            "binary_accuracy_table_rows": len(accuracy),
            "validated": True,
        }
    )
    atomic_json(root / "validation.json", manifest)
    print(f"[table] {tables_root / 'overall_metrics.csv'} ({len(overall)} rows)", flush=True)
    print(f"[table] {tables_root / 'per_class_metrics.csv'} ({len(per_class)} rows)", flush=True)
    print(
        f"[table] {tables_root / 'binary_accuracy_comparison.csv'} "
        f"({len(accuracy)} rows)",
        flush=True,
    )
    print(f"[done] {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
