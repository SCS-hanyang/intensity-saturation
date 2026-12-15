#!/usr/bin/env python3
"""Aggregate CFG RIS-mask predictions into exact tables and comparison figures."""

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
    from .cfg_ris_overlap_common import (
        DEFAULT_CFG_RESULTS_ROOT,
        METHOD_IDS,
        PREDICTOR_SPECS,
        WEIGHT_SCOPES,
        expected_count_shape,
        same_weight,
        weight_scope,
    )
    from .ris_overlap_common import (
        COVERAGE_THRESHOLDS,
        N_PIXELS,
        RIS_THRESHOLDS,
        atomic_json,
        safe_ratio,
    )
except ImportError:
    from cfg_ris_overlap_common import (
        DEFAULT_CFG_RESULTS_ROOT,
        METHOD_IDS,
        PREDICTOR_SPECS,
        WEIGHT_SCOPES,
        expected_count_shape,
        same_weight,
        weight_scope,
    )
    from ris_overlap_common import (
        COVERAGE_THRESHOLDS,
        N_PIXELS,
        RIS_THRESHOLDS,
        atomic_json,
        safe_ratio,
    )


COHORT_SPECS: tuple[tuple[str, float | None, str], ...] = (
    ("all", None, "All samples"),
    ("coverage_ge10", 0.10, "Actual RIS coverage >= 10%"),
    ("coverage_ge20", 0.20, "Actual RIS coverage >= 20%"),
    ("coverage_ge50", 0.50, "Actual RIS coverage >= 50%"),
)
METRICS = ("precision", "recall", "iou")
METRIC_TITLES = {"precision": "Precision", "recall": "Recall", "iou": "IoU"}


def cohort_mask(actual: np.ndarray, coverage: float | None) -> np.ndarray:
    if coverage is None:
        return np.ones(actual.shape, dtype=bool)
    return actual >= math.ceil(coverage * N_PIXELS)


def mean_valid_ratio(
    numerator: np.ndarray, denominator: np.ndarray
) -> tuple[float, int]:
    valid = denominator > 0
    if not np.any(valid):
        return float("nan"), 0
    return float(np.mean(numerator[valid] / denominator[valid])), int(valid.sum())


def validate_raw(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as source:
        required = {
            "class_idx",
            "weights",
            "formula_gamma",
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
    weights = data["weights"].astype(np.float64)
    if not np.allclose(data["formula_gamma"], weights - 1.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"{path} violates gamma=w-1")
    actual = data["actual_count"].astype(np.int64)
    predicted = data["predicted_count"].astype(np.int64)
    intersection = data["intersection_count"].astype(np.int64)
    union = data["union_count"].astype(np.int64)
    expected_shape = expected_count_shape(
        len(weights), len(RIS_THRESHOLDS), len(data["seeds"])
    )
    if predicted.shape != expected_shape or intersection.shape != expected_shape or union.shape != expected_shape:
        raise ValueError(f"{path} has invalid overlap-array shapes")
    if actual.shape != (len(weights), len(RIS_THRESHOLDS), len(data["seeds"])):
        raise ValueError(f"{path} has invalid actual_count shape")
    if np.any(actual < 0) or np.any(actual > N_PIXELS) or np.any(predicted < 0) or np.any(predicted > N_PIXELS):
        raise ValueError(f"{path} has out-of-range pixel counts")
    if np.any(intersection > actual[:, :, None, :]) or np.any(intersection > predicted):
        raise ValueError(f"{path} violates intersection containment")
    if not np.array_equal(union, actual[:, :, None, :] + predicted - intersection):
        raise ValueError(f"{path} violates the union identity")
    return data


def class_rows(paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    class_ids: list[int] = []
    samples_by_class: dict[int, int] = {}
    weights_by_class: dict[int, list[float]] = {}
    for path in paths:
        data = validate_raw(path)
        class_idx = int(data["class_idx"])
        class_ids.append(class_idx)
        samples_by_class[class_idx] = len(data["seeds"])
        weights = data["weights"].astype(np.float64)
        weights_by_class[class_idx] = weights.tolist()
        actual_all = data["actual_count"].astype(np.int64)
        predicted_all = data["predicted_count"].astype(np.int64)
        intersection_all = data["intersection_count"].astype(np.int64)
        union_all = data["union_count"].astype(np.int64)
        for weight_index, weight in enumerate(weights):
            scope = weight_scope(float(weight))
            for threshold_index, alpha in enumerate(RIS_THRESHOLDS):
                actual = actual_all[weight_index, threshold_index]
                for cohort_id, coverage, cohort_label in COHORT_SPECS:
                    selected = cohort_mask(actual, coverage)
                    for method_index, spec in enumerate(PREDICTOR_SPECS):
                        actual_values = actual[selected]
                        predicted_values = predicted_all[
                            weight_index, threshold_index, method_index, selected
                        ]
                        intersection_values = intersection_all[
                            weight_index, threshold_index, method_index, selected
                        ]
                        union_values = union_all[
                            weight_index, threshold_index, method_index, selected
                        ]
                        actual_pixels = int(actual_values.sum())
                        predicted_pixels = int(predicted_values.sum())
                        intersection_pixels = int(intersection_values.sum())
                        union_pixels = int(union_values.sum())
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
                                "weight_scope": scope["scope_id"],
                                "weight_scope_label": scope["label"],
                                "expected_scope_classes": scope["expected_classes"],
                                "stored_weight": float(weight),
                                "formula_gamma": float(weight - 1.0),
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
                                "actual_pixels": actual_pixels,
                                "predicted_pixels": predicted_pixels,
                                "intersection_pixels": intersection_pixels,
                                "union_pixels": union_pixels,
                                "precision": safe_ratio(intersection_pixels, predicted_pixels),
                                "recall": safe_ratio(intersection_pixels, actual_pixels),
                                "iou": safe_ratio(intersection_pixels, union_pixels),
                                "sample_macro_precision": sample_precision,
                                "sample_macro_precision_n": sample_precision_n,
                                "sample_macro_recall": sample_recall,
                                "sample_macro_recall_n": sample_recall_n,
                                "sample_macro_iou": sample_iou,
                                "sample_macro_iou_n": sample_iou_n,
                            }
                        )
    manifest = {
        "n_classes": len(class_ids),
        "classes": sorted(class_ids),
        "samples_by_class": samples_by_class,
        "weights_by_class": weights_by_class,
        "n_raw_files": len(paths),
    }
    return rows, manifest


def overall_rows(per_class: pd.DataFrame) -> list[dict[str, Any]]:
    grouping = [
        "weight_scope",
        "weight_scope_label",
        "expected_scope_classes",
        "stored_weight",
        "formula_gamma",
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
        row.update(
            {
                "n_classes": int(group["class_idx"].nunique()),
                "n_samples": int(group["n_samples"].sum()),
                "actual_pixels": actual,
                "predicted_pixels": predicted,
                "intersection_pixels": intersection,
                "union_pixels": union,
                "micro_precision": safe_ratio(intersection, predicted),
                "micro_recall": safe_ratio(intersection, actual),
                "micro_iou": safe_ratio(intersection, union),
            }
        )
        for metric in METRICS:
            counts = group[f"sample_macro_{metric}_n"].to_numpy(dtype=np.int64)
            values = group[f"sample_macro_{metric}"].to_numpy(dtype=np.float64)
            valid = (counts > 0) & np.isfinite(values)
            total = int(counts[valid].sum())
            row[f"sample_macro_{metric}"] = (
                float(np.sum(values[valid] * counts[valid]) / total)
                if total > 0
                else float("nan")
            )
            row[f"sample_macro_{metric}_n"] = total
        rows.append(row)
    return rows


def validate_scopes(overall: pd.DataFrame) -> None:
    for scope in WEIGHT_SCOPES:
        for weight in scope["weights"]:
            selected = overall[
                (overall["weight_scope"] == scope["scope_id"])
                & np.isclose(overall["stored_weight"], weight)
            ]
            if selected.empty:
                raise ValueError(f"missing aggregate rows for {scope['scope_id']} w={weight:g}")
            class_counts = selected["n_classes"].unique()
            if len(class_counts) != 1 or int(class_counts[0]) != int(scope["expected_classes"]):
                raise ValueError(
                    f"{scope['scope_id']} w={weight:g} has class counts {class_counts.tolist()}"
                )


def write_markdown(overall: pd.DataFrame, path: Path) -> None:
    lines = [
        "# CFG initial-noise RIS prediction",
        "",
        "Stored guidance uses `D_uc + w(D_c-D_uc)`. The paper coefficient is `gamma=w-1`.",
        "Micro pools all pixels in a cohort. Sample macro averages valid per-sample ratios.",
        "",
    ]
    for scope in WEIGHT_SCOPES:
        lines.extend([f"## {scope['label']}", ""])
        scope_data = overall[overall["weight_scope"] == scope["scope_id"]]
        for alpha in RIS_THRESHOLDS:
            lines.extend([f"### Actual RIS threshold {alpha:.2f}", ""])
            selected = scope_data[np.isclose(scope_data["ris_threshold"], alpha)]
            lines.append(
                "| Weight | Gamma | Cohort | Predictor | Micro P | Micro R | Micro IoU | "
                "Sample-macro P | Sample-macro R | Sample-macro IoU | N |"
            )
            lines.append("|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for _, row in selected.sort_values(
                ["stored_weight", "cohort", "method_id"]
            ).iterrows():
                values = [
                    row["micro_precision"],
                    row["micro_recall"],
                    row["micro_iou"],
                    row["sample_macro_precision"],
                    row["sample_macro_recall"],
                    row["sample_macro_iou"],
                ]
                formatted = [f"{value:.6f}" if np.isfinite(value) else "NA" for value in values]
                lines.append(
                    f"| {row['stored_weight']:g} | {row['formula_gamma']:g} | "
                    f"{row['cohort_label']} | {row['method_label']} | "
                    + " | ".join(formatted)
                    + f" | {int(row['n_samples'])} |"
                )
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def table_page(
    overall: pd.DataFrame,
    aggregation: str,
    metric: str,
    alpha: float,
    cohort_id: str,
    cohort_label: str,
) -> plt.Figure:
    value_column = f"{aggregation}_{metric}"
    figure, axes = plt.subplots(3, 1, figsize=(15.5, 15.5))
    for axis, scope in zip(axes, WEIGHT_SCOPES, strict=True):
        selected = overall[
            (overall["weight_scope"] == scope["scope_id"])
            & np.isclose(overall["ris_threshold"], alpha)
            & (overall["cohort"] == cohort_id)
        ]
        weights = list(scope["weights"])
        matrix = np.full((len(METHOD_IDS), len(weights)), np.nan, dtype=np.float64)
        for method_index, method_id in enumerate(METHOD_IDS):
            for weight_index, weight in enumerate(weights):
                row = selected[
                    (selected["method_id"] == method_id)
                    & np.isclose(selected["stored_weight"], weight)
                ]
                if len(row) != 1:
                    raise ValueError(
                        f"expected one row for {scope['scope_id']} w={weight:g} {method_id}"
                    )
                matrix[method_index, weight_index] = float(row.iloc[0][value_column])
        text = [
            [f"{value:.3f}" if np.isfinite(value) else "NA" for value in row]
            for row in matrix
        ]
        colors = [
            ["#e8f0f8" if row < 2 else "#f1e9f5" for _ in weights]
            for row in range(len(METHOD_IDS))
        ]
        table = axis.table(
            cellText=text,
            rowLabels=[str(spec["label"]) for spec in PREDICTOR_SPECS],
            colLabels=[f"w={weight:g}\ngamma={weight - 1:g}" for weight in weights],
            cellColours=colors,
            cellLoc="center",
            rowLoc="center",
            loc="center",
            colWidths=[0.19] * len(weights),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.6)
        table.scale(1.0, 1.55)
        for cell in table.get_celld().values():
            cell.set_edgecolor("#b9bec4")
        for column in range(len(weights)):
            header = table[(0, column)]
            header.set_facecolor("#343a40")
            header.get_text().set_color("white")
            header.get_text().set_weight("bold")
            values = matrix[:, column]
            if np.any(np.isfinite(values)):
                winner = int(np.nanargmax(values))
                winner_cell = table[(winner + 1, column)]
                winner_cell.set_facecolor("#d9f2d9")
                winner_cell.set_edgecolor("#27823b")
                winner_cell.set_linewidth(2.0)
                winner_cell.get_text().set_weight("bold")
        for row in range(1, len(METHOD_IDS) + 1):
            label_cell = table[(row, -1)]
            label_cell.set_facecolor("#e8f0f8" if row <= 2 else "#f1e9f5")
            label_cell.get_text().set_ha("left")
        axis.set_title(
            str(scope["label"]),
            fontsize=11,
            weight="bold",
            pad=6,
        )
        axis.axis("off")
    aggregation_label = (
        "Micro: pixel-pooled" if aggregation == "micro" else "Macro: mean of per-sample metrics"
    )
    figure.suptitle(
        f"CFG RIS prediction — {METRIC_TITLES[metric]} — {aggregation_label}\n"
        f"Actual threshold alpha={alpha:.2f} | {cohort_label}",
        fontsize=15,
        weight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.006,
        "Green border marks the best predictor at each stored weight. "
        "Top-k rows use the prediction-threshold offset printed in the method label.",
        ha="center",
        fontsize=8.5,
        color="#4b4f54",
    )
    figure.tight_layout(rect=(0.02, 0.025, 0.99, 0.965), h_pad=1.1)
    return figure


def table_figures(overall: pd.DataFrame, figures_root: Path) -> None:
    page_root = figures_root / "table_pages"
    page_root.mkdir(parents=True, exist_ok=True)
    for aggregation in ("micro", "sample_macro"):
        for metric in METRICS:
            pdf_path = figures_root / f"cfg_ris_tables_{aggregation}_{metric}.pdf"
            with PdfPages(pdf_path) as pdf:
                for alpha in RIS_THRESHOLDS:
                    for cohort_id, _, cohort_label in COHORT_SPECS:
                        figure = table_page(
                            overall,
                            aggregation,
                            metric,
                            alpha,
                            cohort_id,
                            cohort_label,
                        )
                        pdf.savefig(figure, bbox_inches="tight")
                        stem = page_root / (
                            f"{aggregation}_{metric}_alpha{int(round(alpha * 100)):03d}_{cohort_id}"
                        )
                        figure.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
                        plt.close(figure)
            print(f"[figure] {pdf_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_CFG_RESULTS_ROOT)
    parser.add_argument("--expected-classes", type=int, default=57)
    parser.add_argument("--expected-samples-per-class", type=int, default=10000)
    parser.add_argument("--skip-figures", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.results_root = args.results_root.resolve()
    raw_paths = sorted((args.results_root / "raw").glob("class_*.npz"))
    if len(raw_paths) != args.expected_classes:
        raise ValueError(f"expected {args.expected_classes} raw files and found {len(raw_paths)}")
    rows, manifest = class_rows(raw_paths)
    if len(manifest["classes"]) != len(set(manifest["classes"])):
        raise ValueError("duplicate class identifiers in raw files")
    sample_counts = set(manifest["samples_by_class"].values())
    if sample_counts != {args.expected_samples_per_class}:
        raise ValueError(f"unexpected per-class sample counts: {sorted(sample_counts)}")
    per_class = pd.DataFrame(rows)
    overall = pd.DataFrame(overall_rows(per_class))
    validate_scopes(overall)

    tables_root = args.results_root / "tables"
    figures_root = args.results_root / "figures"
    tables_root.mkdir(parents=True, exist_ok=True)
    figures_root.mkdir(parents=True, exist_ok=True)
    per_class_path = tables_root / "per_class_metrics.csv"
    overall_path = tables_root / "overall_metrics.csv"
    markdown_path = tables_root / "overall_metrics.md"
    per_class.to_csv(per_class_path, index=False)
    overall.to_csv(overall_path, index=False)
    write_markdown(overall, markdown_path)
    if not args.skip_figures:
        table_figures(overall, figures_root)

    manifest.update(
        {
            "schema_version": 1,
            "n_per_class_rows": len(per_class),
            "n_overall_rows": len(overall),
            "weight_scopes": WEIGHT_SCOPES,
            "guidance_mapping": "gamma=w-1",
            "tables": [per_class_path, overall_path, markdown_path],
            "figures_generated": not args.skip_figures,
        }
    )
    atomic_json(args.results_root / "manifest.json", manifest)
    print(f"[table] {overall_path} rows={len(overall)}", flush=True)
    print(f"[table] {per_class_path} rows={len(per_class)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
