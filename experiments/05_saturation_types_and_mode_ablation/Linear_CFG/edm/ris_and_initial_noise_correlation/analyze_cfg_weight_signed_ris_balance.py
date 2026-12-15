#!/usr/bin/env python3
"""Measure black/white RIS composition across stored CFG weights."""

from __future__ import annotations

import argparse
import csv
import gc
import math
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from ris_overlap_common import N_PIXELS, atomic_json, atomic_savez


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_cfg_weight_signed_ris_balance.py').parent
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_REFERENCE_ROOT = (
    DEFAULT_RESULTS_ROOT / "cfg_ris" / "cfg_ris_mask_prediction" / "raw"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_RESULTS_ROOT / "cfg_weight_signed_ris_balance"
WEIGHTS = (1.0, 2.0, 2.5, 3.0, 3.5)
RIS_COVERAGE_THRESHOLDS = (0.05, 0.10, 0.20)
PIXEL_THRESHOLD = 0.95
MINORITY_TO_MAJORITY_RATIO = 0.05


def weight_directory(weight: float) -> str:
    return f"w{weight:g}"


def discover_common_classes(
    data_root: Path, weights: Sequence[float]
) -> list[int]:
    classes: list[int] = []
    for class_root in sorted(data_root.glob("class_*")):
        suffix = class_root.name.removeprefix("class_")
        if not class_root.is_dir() or not suffix.isdigit():
            continue
        cfg_root = class_root / "cfg_samples" / "cfg"
        if all(
            (cfg_root / weight_directory(weight) / "final.npy").is_file()
            for weight in weights
        ):
            classes.append(int(suffix))
    return sorted(classes)


def validate_reference_counts(
    class_idx: int,
    weights: Sequence[float],
    absolute_count: np.ndarray,
    reference_root: Path,
    pixel_threshold: float,
) -> None:
    reference_path = reference_root / f"class_{class_idx:03d}.npz"
    if not reference_path.is_file():
        raise FileNotFoundError(reference_path)
    with np.load(reference_path) as reference:
        reference_weights = reference["weights"].astype(np.float64)
        reference_thresholds = reference["ris_thresholds"].astype(np.float64)
        threshold_indices = np.flatnonzero(
            np.isclose(reference_thresholds, pixel_threshold)
        )
        if len(threshold_indices) != 1:
            raise ValueError(
                f"could not locate RIS threshold {pixel_threshold:g} in {reference_path}"
            )
        selected_weight_indices: list[int] = []
        for weight in weights:
            matches = np.flatnonzero(np.isclose(reference_weights, weight))
            if len(matches) != 1:
                raise ValueError(
                    f"could not locate weight {weight:g} in {reference_path}"
                )
            selected_weight_indices.append(int(matches[0]))
        expected = reference["actual_count"][
            selected_weight_indices, int(threshold_indices[0]), :
        ].astype(np.uint16)
    if not np.array_equal(expected, absolute_count):
        mismatch = int(np.sum(expected != absolute_count))
        max_difference = int(
            np.max(
                np.abs(expected.astype(np.int32) - absolute_count.astype(np.int32))
            )
        )
        raise AssertionError(
            f"class {class_idx}: {mismatch} absolute RIS-count mismatches "
            f"(max difference {max_difference})"
        )


def compute_class(
    class_idx: int,
    data_root: Path,
    reference_root: Path,
    output_root: Path,
    weights: Sequence[float],
    pixel_threshold: float,
    batch_size: int,
) -> Path:
    arrays: list[np.memmap] = []
    for weight in weights:
        path = (
            data_root
            / f"class_{class_idx}"
            / "cfg_samples"
            / "cfg"
            / weight_directory(weight)
            / "final.npy"
        )
        array = np.load(path, mmap_mode="r")
        if array.ndim != 4 or tuple(array.shape[1:]) != (3, 64, 64):
            raise ValueError(f"unexpected image shape in {path}: {array.shape}")
        arrays.append(array)
    sample_counts = {len(array) for array in arrays}
    if len(sample_counts) != 1:
        raise ValueError(f"weight sample counts differ for class {class_idx}")
    n_samples = sample_counts.pop()
    shape = (len(weights), n_samples)
    absolute_count = np.empty(shape, dtype=np.uint16)
    white_count = np.empty(shape, dtype=np.uint16)
    black_count = np.empty(shape, dtype=np.uint16)
    started = time.perf_counter()

    for weight_index, images in enumerate(arrays):
        for start in range(0, n_samples, batch_size):
            stop = min(start + batch_size, n_samples)
            block = np.asarray(images[start:stop], dtype=np.float32)
            absolute_count[weight_index, start:stop] = np.all(
                np.abs(block) > pixel_threshold, axis=1
            ).sum(axis=(1, 2), dtype=np.int32)
            white_count[weight_index, start:stop] = np.all(
                block > pixel_threshold, axis=1
            ).sum(axis=(1, 2), dtype=np.int32)
            black_count[weight_index, start:stop] = np.all(
                block < -pixel_threshold, axis=1
            ).sum(axis=(1, 2), dtype=np.int32)
        print(
            f"[class {class_idx:03d}] weight={weights[weight_index]:g} "
            f"elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )

    if np.any(
        white_count.astype(np.int32) + black_count.astype(np.int32)
        > absolute_count.astype(np.int32)
    ):
        raise AssertionError("white plus black pixels cannot exceed absolute RIS pixels")
    validate_reference_counts(
        class_idx,
        weights,
        absolute_count,
        reference_root,
        pixel_threshold,
    )
    output_path = output_root / "raw" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        output_path,
        schema_version=np.asarray(1, dtype=np.int16),
        class_idx=np.asarray(class_idx, dtype=np.int32),
        weights=np.asarray(weights, dtype=np.float64),
        pixel_threshold=np.asarray(pixel_threshold, dtype=np.float64),
        absolute_count=absolute_count,
        white_count=white_count,
        black_count=black_count,
    )
    print(
        f"[class {class_idx:03d}] validated and saved {output_path.name}",
        flush=True,
    )
    del arrays, absolute_count, white_count, black_count
    gc.collect()
    return output_path


def valid_cache(
    path: Path,
    class_idx: int,
    weights: Sequence[float],
    pixel_threshold: float,
) -> bool:
    try:
        with np.load(path) as data:
            return bool(
                int(data["schema_version"]) == 1
                and int(data["class_idx"]) == class_idx
                and np.array_equal(data["weights"], np.asarray(weights))
                and np.isclose(float(data["pixel_threshold"]), pixel_threshold)
                and data["absolute_count"].shape == (len(weights), 10_000)
                and data["white_count"].shape == (len(weights), 10_000)
                and data["black_count"].shape == (len(weights), 10_000)
            )
    except (KeyError, OSError, ValueError):
        return False


def balanced_both_mask(
    white_count: np.ndarray,
    black_count: np.ndarray,
    minimum_ratio: float,
) -> np.ndarray:
    white = white_count.astype(np.float64)
    black = black_count.astype(np.float64)
    minority = np.minimum(white, black)
    majority = np.maximum(white, black)
    return (majority > 0) & (minority >= minimum_ratio * majority)


def one_color_dominant_mask(
    white_count: np.ndarray,
    black_count: np.ndarray,
    minimum_ratio: float,
) -> np.ndarray:
    white = white_count.astype(np.float64)
    black = black_count.astype(np.float64)
    minority = np.minimum(white, black)
    majority = np.maximum(white, black)
    return (majority > 0) & (minority < minimum_ratio * majority)


def aggregate(
    class_ids: Sequence[int],
    output_root: Path,
    weights: Sequence[float],
    coverage_thresholds: Sequence[float],
    pixel_threshold: float,
    minimum_ratio: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    totals = {
        (weight, threshold): [0, 0, 0]
        for weight in weights
        for threshold in coverage_thresholds
    }
    per_class_rows: list[dict[str, Any]] = []
    for class_idx in class_ids:
        with np.load(output_root / "raw" / f"class_{class_idx:03d}.npz") as data:
            stored_weights = data["weights"].astype(np.float64)
            absolute_count = data["absolute_count"].astype(np.uint16)
            white_count = data["white_count"].astype(np.uint16)
            black_count = data["black_count"].astype(np.uint16)
        if not np.array_equal(stored_weights, np.asarray(weights)):
            raise ValueError(f"weight mismatch in class {class_idx} raw output")
        both = balanced_both_mask(white_count, black_count, minimum_ratio)
        one_color_dominant = one_color_dominant_mask(
            white_count, black_count, minimum_ratio
        )
        if np.any(both & one_color_dominant):
            raise AssertionError("RIS composition categories cannot overlap")
        for weight_index, weight in enumerate(weights):
            for coverage_threshold in coverage_thresholds:
                minimum_pixels = math.ceil(coverage_threshold * N_PIXELS)
                cohort = absolute_count[weight_index] >= minimum_pixels
                denominator = int(cohort.sum())
                numerator = int((cohort & both[weight_index]).sum())
                one_color = int(
                    (cohort & one_color_dominant[weight_index]).sum()
                )
                no_pure_color = denominator - numerator - one_color
                totals[(weight, coverage_threshold)][0] += denominator
                totals[(weight, coverage_threshold)][1] += numerator
                totals[(weight, coverage_threshold)][2] += one_color
                per_class_rows.append(
                    {
                        "class_idx": class_idx,
                        "weight": weight,
                        "pixel_threshold": pixel_threshold,
                        "ris_min_coverage": coverage_threshold,
                        "ris_min_pixels": minimum_pixels,
                        "minority_to_majority_min_ratio": minimum_ratio,
                        "n_ris_samples": denominator,
                        "n_balanced_black_white": numerator,
                        "fraction_balanced_black_white": (
                            numerator / denominator if denominator else float("nan")
                        ),
                        "n_one_color_dominant": one_color,
                        "fraction_one_color_dominant": (
                            one_color / denominator if denominator else float("nan")
                        ),
                        "n_no_pure_black_or_white": no_pure_color,
                        "fraction_no_pure_black_or_white": (
                            no_pure_color / denominator
                            if denominator
                            else float("nan")
                        ),
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    for weight in weights:
        for coverage_threshold in coverage_thresholds:
            denominator, numerator, one_color = totals[
                (weight, coverage_threshold)
            ]
            no_pure_color = denominator - numerator - one_color
            summary_rows.append(
                {
                    "weight": weight,
                    "pixel_threshold": pixel_threshold,
                    "ris_min_coverage": coverage_threshold,
                    "ris_min_pixels": math.ceil(coverage_threshold * N_PIXELS),
                    "minority_to_majority_min_ratio": minimum_ratio,
                    "n_classes": len(class_ids),
                    "n_total_samples": len(class_ids) * 10_000,
                    "n_ris_samples": denominator,
                    "n_balanced_black_white": numerator,
                    "fraction_balanced_black_white": numerator / denominator,
                    "percent_balanced_black_white": 100.0 * numerator / denominator,
                    "n_one_color_dominant": one_color,
                    "fraction_one_color_dominant": one_color / denominator,
                    "percent_one_color_dominant": 100.0 * one_color / denominator,
                    "n_no_pure_black_or_white": no_pure_color,
                    "fraction_no_pure_black_or_white": no_pure_color / denominator,
                    "percent_no_pure_black_or_white": (
                        100.0 * no_pure_color / denominator
                    ),
                }
            )
    return summary_rows, per_class_rows


def save_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[table] {path}", flush=True)


def result_cell(row: dict[str, Any], count_key: str, percent_key: str) -> str:
    return (
        f"{row[count_key]:,} / {row['n_ris_samples']:,} "
        f"({row[percent_key]:.2f}%)"
    )


def save_markdown(
    rows: Sequence[dict[str, Any]],
    path: Path,
    weights: Sequence[float],
    coverage_thresholds: Sequence[float],
) -> None:
    minimum_ratio = float(rows[0]["minority_to_majority_min_ratio"])
    lookup = {
        (float(row["weight"]), float(row["ris_min_coverage"])): row for row in rows
    }
    lines = [
        "# Black/white RIS composition across CFG weights",
        "",
        f"The analysis uses the {rows[0]['n_classes']} classes containing all five requested weights and",
        "10,000 paired samples per class. A sample is classified as containing both",
        f"colors when `min(n_black, n_white) / max(n_black, n_white) >= {minimum_ratio:g}`; it is",
        "classified as one-color-dominant when `max(n_black, n_white) > 0` and the",
        f"same ratio is `< {minimum_ratio:g}`.",
        "RIS cohorts use the absolute-RGB mask where all three channel magnitudes",
        "strictly exceed 0.95. White pixels have all RGB > 0.95; black pixels have",
        "all RGB < -0.95.",
        "",
        "Each cell is `category samples / RIS cohort samples (rate)`. Samples with",
        "`n_black = n_white = 0` contain only mixed-sign saturated RGB pixels and",
        "are reported separately rather than assigned the undefined ratio `0 / 0`.",
        "",
        f"## Both black and white (ratio >= {minimum_ratio:.0%})",
        "",
        "| Weight | RIS >= 5% | RIS >= 10% | RIS >= 20% |",
        "|---:|---:|---:|---:|",
    ]
    for weight in weights:
        cells = [
            result_cell(
                lookup[(weight, threshold)],
                "n_balanced_black_white",
                "percent_balanced_black_white",
            )
            for threshold in coverage_thresholds
        ]
        lines.append(f"| w={weight:g} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            f"## One-color-dominant (ratio < {minimum_ratio:.0%})",
            "",
            "| Weight | RIS >= 5% | RIS >= 10% | RIS >= 20% |",
            "|---:|---:|---:|---:|",
        ]
    )
    for weight in weights:
        cells = [
            result_cell(
                lookup[(weight, threshold)],
                "n_one_color_dominant",
                "percent_one_color_dominant",
            )
            for threshold in coverage_thresholds
        ]
        lines.append(f"| w={weight:g} | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## No pure black or white pixels (ratio undefined)",
            "",
            "| Weight | RIS >= 5% | RIS >= 10% | RIS >= 20% |",
            "|---:|---:|---:|---:|",
        ]
    )
    for weight in weights:
        cells = [
            result_cell(
                lookup[(weight, threshold)],
                "n_no_pure_black_or_white",
                "percent_no_pure_black_or_white",
            )
            for threshold in coverage_thresholds
        ]
        lines.append(f"| w={weight:g} | " + " | ".join(cells) + " |")

    first_weight = float(weights[0])
    last_weight = float(weights[-1])
    lines.extend(
        [
            "",
            f"## Endpoint change: w={first_weight:g} to w={last_weight:g}",
            "",
            "| RIS cohort | Category | Count change | Rate change |",
            "|---:|:---|---:|---:|",
        ]
    )
    category_fields = (
        (
            "Both colors",
            "n_balanced_black_white",
            "percent_balanced_black_white",
        ),
        (
            "One-color-dominant",
            "n_one_color_dominant",
            "percent_one_color_dominant",
        ),
    )
    for threshold in coverage_thresholds:
        first = lookup[(first_weight, threshold)]
        last = lookup[(last_weight, threshold)]
        for category, count_key, percent_key in category_fields:
            count_delta = int(last[count_key]) - int(first[count_key])
            percent_delta = float(last[percent_key]) - float(first[percent_key])
            lines.append(
                f"| RIS >= {threshold:.0%} | {category} | "
                f"{first[count_key]:,} -> {last[count_key]:,} "
                f"({count_delta:+,}) | {first[percent_key]:.2f}% -> "
                f"{last[percent_key]:.2f}% ({percent_delta:+.2f} pp) |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[markdown] {path}", flush=True)


def plot_summary(
    rows: Sequence[dict[str, Any]],
    output_stem: Path,
    weights: Sequence[float],
    coverage_thresholds: Sequence[float],
    *,
    x_labels: Sequence[str] | None = None,
    x_label: str = "CFG weight",
    title: str = "Black/white RIS composition across CFG weights",
    cohort_description: str = "47 common classes, 10,000 samples per class",
    cohort_note: str | None = None,
    include_total: bool = False,
) -> None:
    lookup = {
        (float(row["weight"]), float(row["ris_min_coverage"])): row for row in rows
    }
    colors = ("#60a5fa", "#2563eb", "#1e3a8a")
    n_columns = 3 if include_total else 2
    figure, axes = plt.subplots(2, n_columns, figsize=(22 if include_total else 15.5, 9.2), sharex=True)
    x = np.arange(len(weights), dtype=np.float64)
    rate_label_offsets = ((-20, 10), (0, -14), (20, 10))
    count_label_offsets = ((-25, 9), (0, 9), (25, 9))
    for threshold_index, (threshold, color) in enumerate(
        zip(coverage_thresholds, colors, strict=True)
    ):
        subset = [lookup[(weight, threshold)] for weight in weights]
        series = (
            [row["percent_balanced_black_white"] for row in subset],
            [row["percent_one_color_dominant"] for row in subset],
            [row["n_balanced_black_white"] for row in subset],
            [row["n_one_color_dominant"] for row in subset],
        )
        if include_total:
            series = (
                *series[:2],
                [100 * row["n_ris_samples"] / row["n_total_samples"] for row in subset],
                *series[2:],
                [row["n_ris_samples"] for row in subset],
            )
        for panel_index, (axis, values) in enumerate(
            zip(axes.flat, series, strict=True)
        ):
            axis.plot(
                x,
                values,
                color=color,
                marker="o",
                markersize=5.2,
                linewidth=2.0,
                label=f"RIS >= {threshold:.0%}",
            )
            for position, value in zip(x, values, strict=True):
                label = f"{value:.1f}%" if panel_index < n_columns else f"{value:,}"
                offsets = (
                    rate_label_offsets
                    if panel_index < n_columns
                    else count_label_offsets
                )
                axis.annotate(
                    label,
                    (position, value),
                    xytext=offsets[threshold_index],
                    textcoords="offset points",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=color,
                    bbox={
                        "boxstyle": "round,pad=0.08",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.78,
                    },
                )

    ratio_percent = 100 * float(rows[0]["minority_to_majority_min_ratio"])
    axes[0, 0].set_title(rf"Both black and white: ratio $\geq {ratio_percent:g}\%$", fontsize=12)
    axes[0, 1].set_title(rf"One-color-dominant: ratio $< {ratio_percent:g}\%$", fontsize=12)
    axes[0, 0].set_ylabel("Share of RIS cohort (%)")
    axes[1, 0].set_ylabel("Number of RIS samples")
    axes[0, 0].set_ylim(0.0, 100.0)
    axes[0, 1].set_ylim(0.0, 100.0)
    if include_total:
        axes[0, 2].set_title("Total CFG-induced RIS", fontsize=12)
        axes[0, 2].set_ylabel("Share of all paired samples (%)")
        axes[0, 2].set_ylim(0.0, 100.0)
        axes[1, 2].set_ylabel("Number of CFG-induced RIS samples")
    maximum_count = max(
        max(
            int(row["n_balanced_black_white"]),
            int(row["n_one_color_dominant"]),
        )
        for row in rows
    )
    count_limit = math.ceil(maximum_count * 1.13 / 10_000) * 10_000
    if include_total:
        count_limit = math.ceil(max(row["n_ris_samples"] for row in rows) * 1.13 / 10_000) * 10_000
        axes[1, 2].set_ylim(0.0, count_limit)
        axes[1, 2].ticklabel_format(axis="y", style="plain")
        axes[1, 2].set_xlabel(x_label)
    axes[1, 0].set_ylim(0.0, count_limit)
    axes[1, 1].set_ylim(0.0, count_limit)
    axes[1, 0].ticklabel_format(axis="y", style="plain")
    axes[1, 1].ticklabel_format(axis="y", style="plain")
    for axis in axes.flat:
        axis.set_xlim(-0.4, len(weights) - 0.6)
        axis.set_xticks(x, x_labels if x_labels is not None else [f"w={weight:g}" for weight in weights])
        axis.grid(axis="y", alpha=0.22)
    axes[1, 0].set_xlabel(x_label)
    axes[1, 1].set_xlabel(x_label)
    figure.suptitle(
        title,
        fontsize=16,
        y=0.985,
    )
    figure.text(
        0.5,
        0.947,
        r"Ratio $=\min(n_{black},n_{white})/\max(n_{black},n_{white})$; "
        "one-color ratio requires max > 0; " + cohort_description,
        ha="center",
        fontsize=9.5,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if cohort_note:
        figure.text(0.5, 0.917, cohort_note, ha="center", fontsize=9.5)
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0.02, 0.06, 1.0, 0.895 if cohort_note else 0.925), h_pad=2.0, w_pad=1.8)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pixel-threshold", type=float, default=PIXEL_THRESHOLD)
    parser.add_argument(
        "--minority-to-majority-ratio",
        type=float,
        default=MINORITY_TO_MAJORITY_RATIO,
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0 < args.pixel_threshold <= 1:
        raise ValueError("pixel-threshold must lie in (0, 1]")
    if not 0 < args.minority_to_majority_ratio <= 1:
        raise ValueError("minority-to-majority-ratio must lie in (0, 1]")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    data_root = args.data_root.resolve()
    results_root = args.results_root.resolve()
    reference_root = args.reference_root.resolve()
    output_root = args.output_root.resolve()
    class_ids = discover_common_classes(data_root, WEIGHTS)
    if not class_ids:
        raise FileNotFoundError("no classes contain every requested CFG weight")
    print(
        f"[setup] classes={len(class_ids)} weights={WEIGHTS} "
        f"samples_per_weight={len(class_ids) * 10_000:,}",
        flush=True,
    )
    recomputed = 0
    for class_idx in class_ids:
        output_path = output_root / "raw" / f"class_{class_idx:03d}.npz"
        if (
            output_path.is_file()
            and not args.overwrite
            and valid_cache(output_path, class_idx, WEIGHTS, args.pixel_threshold)
        ):
            print(f"[cached] {output_path.name}", flush=True)
            continue
        compute_class(
            class_idx,
            data_root,
            reference_root,
            output_root,
            WEIGHTS,
            args.pixel_threshold,
            args.batch_size,
        )
        recomputed += 1

    summary_rows, per_class_rows = aggregate(
        class_ids,
        output_root,
        WEIGHTS,
        RIS_COVERAGE_THRESHOLDS,
        args.pixel_threshold,
        args.minority_to_majority_ratio,
    )
    summary_csv = results_root / "tables" / "cfg_weight_signed_ris_balance.csv"
    per_class_csv = (
        results_root / "tables" / "cfg_weight_signed_ris_balance_per_class.csv"
    )
    markdown_path = results_root / "tables" / "cfg_weight_signed_ris_balance.md"
    figure_stem = results_root / "figures" / "cfg_weight_signed_ris_balance"
    save_csv(summary_rows, summary_csv)
    save_csv(per_class_rows, per_class_csv)
    save_markdown(
        summary_rows, markdown_path, WEIGHTS, RIS_COVERAGE_THRESHOLDS
    )
    plot_summary(
        summary_rows, figure_stem, WEIGHTS, RIS_COVERAGE_THRESHOLDS
    )
    atomic_json(
        output_root / "manifest.json",
        {
            "schema_version": 2,
            "data_root": data_root,
            "weights": WEIGHTS,
            "n_common_classes": len(class_ids),
            "common_class_ids": class_ids,
            "samples_per_class_weight": 10_000,
            "samples_per_weight": len(class_ids) * 10_000,
            "pixel_threshold": args.pixel_threshold,
            "ris_coverage_thresholds": RIS_COVERAGE_THRESHOLDS,
            "minority_to_majority_min_ratio": args.minority_to_majority_ratio,
            "both_definition": "min(black_count, white_count) / max(black_count, white_count) >= minimum ratio",
            "one_color_dominant_definition": "max(black_count, white_count) > 0 and min(black_count, white_count) / max(black_count, white_count) < minimum ratio",
            "no_pure_black_or_white_definition": "black_count = white_count = 0; ratio is undefined and the sample is excluded from both composition categories",
            "ris_definition": "all three RGB channel magnitudes strictly exceed pixel threshold",
            "white_definition": "all three RGB channels strictly exceed positive pixel threshold",
            "black_definition": "all three RGB channels are strictly below negative pixel threshold",
            "validation": "all absolute RIS counts exactly matched cfg_ris_mask_prediction raw actual_count",
            "recomputed_classes": recomputed,
            "summary_csv": summary_csv.resolve(),
            "per_class_csv": per_class_csv.resolve(),
            "markdown": markdown_path.resolve(),
            "figure_png": figure_stem.with_suffix(".png").resolve(),
            "figure_pdf": figure_stem.with_suffix(".pdf").resolve(),
        },
    )
    print(
        f"[done] classes={len(class_ids)} recomputed={recomputed}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
