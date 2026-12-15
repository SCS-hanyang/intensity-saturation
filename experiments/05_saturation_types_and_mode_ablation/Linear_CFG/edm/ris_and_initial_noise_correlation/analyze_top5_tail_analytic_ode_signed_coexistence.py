#!/usr/bin/env python3
"""Count signed-saturation coexistence in analytic ODE predictions for top-5 tails."""

from __future__ import annotations

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from predict_ris_masks import load_statistics
from ris_overlap_common import (
    DIMENSION,
    N_PIXELS,
    atomic_json,
    atomic_savez,
    load_json,
    make_initial_noise,
    probability_ode_gain,
    resolve_device,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_top5_tail_analytic_ode_signed_coexistence.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_OUTPUT_ROOT = DEFAULT_RESULTS_ROOT / "analytic_ode_signed_coexistence"
Z_THRESHOLD = 2.0
PIXEL_THRESHOLD = 0.95
RIS_COVERAGE_THRESHOLDS = (0.05, 0.10, 0.20)
TOP_RANKS = (1, 2, 3, 4, 5)


def prediction_masks(
    predictions: torch.Tensor, threshold: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = predictions.reshape(-1, 3, 64, 64)
    positive = (images > threshold).all(dim=1)
    negative = (images < -threshold).all(dim=1)
    absolute = (images.abs() > threshold).all(dim=1)
    return positive, negative, absolute


def validate_existing_absolute_counts(
    class_idx: int,
    sample_indices: np.ndarray,
    seeds: np.ndarray,
    predicted_absolute_count: np.ndarray,
    results_root: Path,
    pixel_threshold: float,
) -> dict[str, int]:
    path = (
        results_root
        / "ris_mask_prediction"
        / "raw"
        / f"class_{class_idx:03d}.npz"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"existing full-probability-ODE result is required for validation: {path}"
        )
    with np.load(path) as data:
        threshold_indices = np.flatnonzero(
            np.isclose(data["ris_thresholds"].astype(np.float64), pixel_threshold)
        )
        method_indices = np.flatnonzero(
            data["method_ids"].astype(str) == "full_probability_ode"
        )
        if len(threshold_indices) != 1 or len(method_indices) != 1:
            raise ValueError(f"could not locate full_probability_ode at 0.95 in {path}")
        if not np.array_equal(data["seeds"][sample_indices], seeds):
            raise ValueError(f"seed alignment mismatch in {path}")
        expected = data["predicted_count"][
            int(threshold_indices[0]), int(method_indices[0]), sample_indices
        ].astype(np.uint16)
    difference = (
        predicted_absolute_count.astype(np.int32) - expected.astype(np.int32)
    )
    return {
        "n_validated": len(expected),
        "n_count_mismatches": int(np.count_nonzero(difference)),
        "sum_absolute_count_difference": int(np.abs(difference).sum()),
        "max_absolute_count_difference": int(np.abs(difference).max(initial=0)),
    }


@torch.inference_mode()
def compute_class(
    source_path: Path,
    data_root: Path,
    results_root: Path,
    output_root: Path,
    device: torch.device,
    batch_size: int,
    z_threshold: float,
    pixel_threshold: float,
) -> Path:
    with np.load(source_path) as source:
        class_idx = int(source["class_idx"])
        top_ranks = source["top_ranks"].astype(np.int64)
        if not np.array_equal(top_ranks, np.asarray(TOP_RANKS)):
            raise ValueError(f"unexpected top ranks in {source_path}: {top_ranks}")
        z_top = source["z_top"].astype(np.float32)
        all_seeds = source["seed_values"].astype(np.int64)
    sample_indices = np.flatnonzero(np.any(np.abs(z_top) > z_threshold, axis=1))
    seeds = all_seeds[sample_indices]
    class_root = data_root / f"class_{class_idx}"
    config = load_json(class_root / "cfg_samples" / "config.json")
    sigma_max = float(config.get("sigma_max", 80.0))
    mean, basis, eigenvalues, covariance_payload = load_statistics(
        data_root, class_idx, device
    )
    gain = probability_ode_gain(eigenvalues.cpu(), sigma_max).to(
        device=device, dtype=torch.float32
    )

    n_selected = len(sample_indices)
    positive_count = np.empty(n_selected, dtype=np.uint16)
    negative_count = np.empty(n_selected, dtype=np.uint16)
    absolute_count = np.empty(n_selected, dtype=np.uint16)
    started = time.perf_counter()
    for start in range(0, n_selected, batch_size):
        stop = min(start + batch_size, n_selected)
        noise = make_initial_noise(seeds[start:stop].tolist()).to(device)
        coefficients = noise.mul(sigma_max).sub(mean.unsqueeze(0)) @ basis
        prediction = (coefficients * gain.unsqueeze(0)) @ basis.T
        prediction.add_(mean.unsqueeze(0))
        if not torch.isfinite(prediction).all():
            raise FloatingPointError(
                f"non-finite analytic ODE prediction for class {class_idx}"
            )
        positive, negative, absolute = prediction_masks(
            prediction, pixel_threshold
        )
        positive_count[start:stop] = (
            positive.sum(dim=(1, 2)).to(torch.int32).cpu().numpy()
        )
        negative_count[start:stop] = (
            negative.sum(dim=(1, 2)).to(torch.int32).cpu().numpy()
        )
        absolute_count[start:stop] = (
            absolute.sum(dim=(1, 2)).to(torch.int32).cpu().numpy()
        )
        del noise, coefficients, prediction, positive, negative, absolute

    if np.any(positive_count.astype(np.int32) + negative_count > absolute_count):
        raise AssertionError("signed masks cannot exceed the absolute-RGB mask")
    validation = validate_existing_absolute_counts(
        class_idx,
        sample_indices,
        seeds,
        absolute_count,
        results_root,
        pixel_threshold,
    )
    output_path = output_root / "raw" / f"class_{class_idx:03d}.npz"
    atomic_savez(
        output_path,
        schema_version=np.asarray(1, dtype=np.int16),
        class_idx=np.asarray(class_idx, dtype=np.int32),
        sample_indices=sample_indices.astype(np.int32),
        seeds=seeds,
        z_threshold=np.asarray(z_threshold, dtype=np.float64),
        pixel_threshold=np.asarray(pixel_threshold, dtype=np.float64),
        predicted_positive_count=positive_count,
        predicted_negative_count=negative_count,
        predicted_absolute_count=absolute_count,
        validation_n_samples=np.asarray(validation["n_validated"], dtype=np.int32),
        validation_n_count_mismatches=np.asarray(
            validation["n_count_mismatches"], dtype=np.int32
        ),
        validation_sum_absolute_count_difference=np.asarray(
            validation["sum_absolute_count_difference"], dtype=np.int32
        ),
        validation_max_absolute_count_difference=np.asarray(
            validation["max_absolute_count_difference"], dtype=np.int32
        ),
    )
    print(
        f"[class {class_idx:03d}] union={n_selected:,} "
        f"both={np.sum((positive_count > 0) & (negative_count > 0)):,} "
        f"validation_mismatch={validation['n_count_mismatches']:,} "
        f"validation_max_delta={validation['max_absolute_count_difference']} "
        f"elapsed={time.perf_counter() - started:.1f}s",
        flush=True,
    )
    del (
        z_top,
        all_seeds,
        sample_indices,
        seeds,
        config,
        mean,
        basis,
        eigenvalues,
        covariance_payload,
        gain,
        positive_count,
        negative_count,
        absolute_count,
    )
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return output_path


def validate_cached_class(
    path: Path,
    source_path: Path,
    z_threshold: float,
    pixel_threshold: float,
) -> bool:
    try:
        with np.load(source_path) as source:
            z_top = source["z_top"][:, :5]
            expected_indices = np.flatnonzero(
                np.any(np.abs(z_top) > z_threshold, axis=1)
            ).astype(np.int32)
            expected_seeds = source["seed_values"][expected_indices]
        with np.load(path) as cached:
            return bool(
                int(cached["schema_version"]) == 1
                and np.isclose(float(cached["z_threshold"]), z_threshold)
                and np.isclose(float(cached["pixel_threshold"]), pixel_threshold)
                and np.array_equal(cached["sample_indices"], expected_indices)
                and np.array_equal(cached["seeds"], expected_seeds)
            )
    except (KeyError, OSError, ValueError):
        return False


def cohort_label(minimum_coverage: float | None) -> str:
    if minimum_coverage is None:
        return "all |z_i| > 2"
    return f"|z_i| > 2 and actual RIS >= {minimum_coverage:.0%}"


def aggregate(
    source_paths: Sequence[Path],
    output_root: Path,
    z_threshold: float,
    pixel_threshold: float,
    coverage_thresholds: Sequence[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    coverage_levels: tuple[float | None, ...] = (None, *coverage_thresholds)
    totals: dict[tuple[int, float | None], list[int]] = {
        (rank, minimum): [0, 0]
        for rank in TOP_RANKS
        for minimum in coverage_levels
    }
    per_class_rows: list[dict[str, Any]] = []

    for source_path in source_paths:
        with np.load(source_path) as source:
            class_idx = int(source["class_idx"])
            z_top = source["z_top"][:, :5].astype(np.float32)
            alphas = source["alphas"].astype(np.float64)
            alpha_indices = np.flatnonzero(np.isclose(alphas, pixel_threshold))
            if len(alpha_indices) != 1:
                raise ValueError(f"could not locate alpha={pixel_threshold} in {source_path}")
            actual_coverage = (
                source["absolute_count"][int(alpha_indices[0])].astype(np.float64)
                / N_PIXELS
            )
        prediction_path = output_root / "raw" / source_path.name
        with np.load(prediction_path) as prediction:
            sample_indices = prediction["sample_indices"].astype(np.int64)
            both_selected = (
                (prediction["predicted_positive_count"] > 0)
                & (prediction["predicted_negative_count"] > 0)
            )
        both = np.zeros(len(z_top), dtype=bool)
        both[sample_indices] = both_selected

        for rank_index, rank in enumerate(TOP_RANKS):
            tail = np.abs(z_top[:, rank_index]) > z_threshold
            for minimum in coverage_levels:
                cohort = tail if minimum is None else tail & (actual_coverage >= minimum)
                denominator = int(cohort.sum())
                numerator = int((cohort & both).sum())
                totals[(rank, minimum)][0] += denominator
                totals[(rank, minimum)][1] += numerator
                per_class_rows.append(
                    {
                        "class_idx": class_idx,
                        "rank": rank,
                        "direction": f"u{rank}",
                        "abs_z_threshold": z_threshold,
                        "actual_ris_min_coverage": minimum,
                        "cohort": cohort_label(minimum),
                        "n_samples": denominator,
                        "n_both_predicted_signs": numerator,
                        "fraction_both_predicted_signs": (
                            numerator / denominator if denominator else float("nan")
                        ),
                    }
                )

    summary_rows: list[dict[str, Any]] = []
    for rank in TOP_RANKS:
        for minimum in coverage_levels:
            denominator, numerator = totals[(rank, minimum)]
            summary_rows.append(
                {
                    "rank": rank,
                    "direction": f"u{rank}",
                    "abs_z_threshold": z_threshold,
                    "actual_ris_min_coverage": minimum,
                    "cohort": cohort_label(minimum),
                    "n_samples": denominator,
                    "n_both_predicted_signs": numerator,
                    "fraction_both_predicted_signs": numerator / denominator,
                    "percent_both_predicted_signs": 100.0 * numerator / denominator,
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


def format_cell(row: dict[str, Any]) -> str:
    return (
        f"{row['n_both_predicted_signs']:,} / {row['n_samples']:,} "
        f"({row['percent_both_predicted_signs']:.2f}%)"
    )


def save_markdown(rows: Sequence[dict[str, Any]], path: Path) -> None:
    lookup = {
        (int(row["rank"]), row["actual_ris_min_coverage"]): row for row in rows
    }
    lines = [
        "# Signed-saturation coexistence in full analytic ODE predictions",
        "",
        "An event means that one predicted image contains at least one pixel where all",
        "three RGB channels are greater than `0.95` and at least one other pixel where",
        "all three channels are less than `-0.95`. Ratios are sample-pooled over 57",
        "classes. RIS coverage filters use the original generated `w=1` image.",
        "",
        "## All samples with |z_i| > 2",
        "",
        "| Eigenmode | Both signs / tail samples | Rate |",
        "|---:|---:|---:|",
    ]
    for rank in TOP_RANKS:
        row = lookup[(rank, None)]
        lines.append(
            f"| $u_{rank}$ | {row['n_both_predicted_signs']:,} / "
            f"{row['n_samples']:,} | {row['percent_both_predicted_signs']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Tail samples conditioned on actual RIS coverage",
            "",
            "Each cell is `both-sign samples / cohort samples (rate)`.",
            "",
            "| Eigenmode | RIS >= 5% | RIS >= 10% | RIS >= 20% |",
            "|---:|---:|---:|---:|",
        ]
    )
    for rank in TOP_RANKS:
        cells = [
            format_cell(lookup[(rank, threshold)])
            for threshold in RIS_COVERAGE_THRESHOLDS
        ]
        lines.append(f"| $u_{rank}$ | " + " | ".join(cells) + " |")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[markdown] {path}", flush=True)


def plot_summary(rows: Sequence[dict[str, Any]], output_stem: Path) -> None:
    levels: tuple[float | None, ...] = (None, *RIS_COVERAGE_THRESHOLDS)
    labels = ("all tail", "actual RIS >= 5%", "actual RIS >= 10%", "actual RIS >= 20%")
    colors = ("#6b7280", "#60a5fa", "#2563eb", "#1e3a8a")
    lookup = {
        (int(row["rank"]), row["actual_ris_min_coverage"]): row for row in rows
    }
    figure, axis = plt.subplots(figsize=(12.5, 6.6))
    x = np.arange(len(TOP_RANKS), dtype=np.float64)
    width = 0.19
    for level_index, (level, label, color) in enumerate(
        zip(levels, labels, colors, strict=True)
    ):
        subset = [lookup[(rank, level)] for rank in TOP_RANKS]
        values = np.asarray(
            [row["percent_both_predicted_signs"] for row in subset]
        )
        positions = x + (level_index - 1.5) * width
        bars = axis.bar(positions, values, width=width, color=color, label=label)
        for bar, row in zip(bars, subset, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{row['n_both_predicted_signs']:,}\n/ {row['n_samples']:,}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
                linespacing=0.9,
            )
    maximum = max(float(row["percent_both_predicted_signs"]) for row in rows)
    axis.set_ylim(0.0, min(100.0, maximum + 18.0))
    axis.set_xticks(x, [rf"$u_{rank}$" for rank in TOP_RANKS])
    axis.set_ylabel("samples with both predicted saturation signs (%)")
    axis.set_title(
        "Coexisting positive and negative saturation in full analytic ODE predictions",
        fontsize=14,
        pad=16,
    )
    axis.text(
        0.5,
        1.015,
        r"Tail: $|z_i|>2$; event: any predicted all-RGB $>0.95$ pixel AND "
        r"any predicted all-RGB $<-0.95$ pixel",
        transform=axis.transAxes,
        ha="center",
        fontsize=9.5,
    )
    axis.grid(axis="y", alpha=0.22)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=False)
    figure.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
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
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--z-threshold", type=float, default=Z_THRESHOLD)
    parser.add_argument("--pixel-threshold", type=float, default=PIXEL_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.z_threshold <= 0 or not 0 < args.pixel_threshold <= 1:
        raise ValueError("z-threshold must be positive and pixel-threshold in (0, 1]")
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    results_root = args.results_root.resolve()
    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    source_paths = sorted((results_root / "raw").glob("class_*.npz"))
    if not source_paths:
        raise FileNotFoundError(f"no source class files under {results_root / 'raw'}")
    device = resolve_device(args.device)
    print(
        f"[setup] device={device} classes={len(source_paths)} "
        f"z_threshold={args.z_threshold:g} pixel_threshold={args.pixel_threshold:g}",
        flush=True,
    )
    recomputed = 0
    for source_path in source_paths:
        output_path = output_root / "raw" / source_path.name
        if (
            output_path.is_file()
            and not args.overwrite
            and validate_cached_class(
                output_path,
                source_path,
                args.z_threshold,
                args.pixel_threshold,
            )
        ):
            print(f"[cached] {output_path.name}", flush=True)
            continue
        compute_class(
            source_path,
            data_root,
            results_root,
            output_root,
            device,
            args.batch_size,
            args.z_threshold,
            args.pixel_threshold,
        )
        recomputed += 1

    summary_rows, per_class_rows = aggregate(
        source_paths,
        output_root,
        args.z_threshold,
        args.pixel_threshold,
        RIS_COVERAGE_THRESHOLDS,
    )
    summary_csv = results_root / "tables" / "top5_tail_analytic_ode_signed_coexistence.csv"
    per_class_csv = (
        results_root
        / "tables"
        / "top5_tail_analytic_ode_signed_coexistence_per_class.csv"
    )
    markdown_path = (
        results_root / "tables" / "top5_tail_analytic_ode_signed_coexistence.md"
    )
    figure_stem = (
        results_root / "figures" / "top5_tail_analytic_ode_signed_coexistence"
    )
    save_csv(summary_rows, summary_csv)
    save_csv(per_class_rows, per_class_csv)
    save_markdown(summary_rows, markdown_path)
    plot_summary(summary_rows, figure_stem)
    total_selected = 0
    validation_totals = {
        "n_samples": 0,
        "n_count_mismatches": 0,
        "sum_absolute_count_difference": 0,
        "max_absolute_count_difference": 0,
    }
    for path in source_paths:
        with np.load(output_root / "raw" / path.name) as data:
            total_selected += len(data["sample_indices"])
            validation_totals["n_samples"] += int(data["validation_n_samples"])
            validation_totals["n_count_mismatches"] += int(
                data["validation_n_count_mismatches"]
            )
            validation_totals["sum_absolute_count_difference"] += int(
                data["validation_sum_absolute_count_difference"]
            )
            validation_totals["max_absolute_count_difference"] = max(
                validation_totals["max_absolute_count_difference"],
                int(data["validation_max_absolute_count_difference"]),
            )
    atomic_json(
        output_root / "manifest.json",
        {
            "schema_version": 1,
            "n_classes": len(source_paths),
            "recomputed_classes": recomputed,
            "union_samples_across_classes": total_selected,
            "z_threshold": args.z_threshold,
            "pixel_threshold": args.pixel_threshold,
            "actual_ris_coverage_thresholds": RIS_COVERAGE_THRESHOLDS,
            "prediction": "full-basis class-conditional Gaussian analytic probability ODE",
            "event": "at least one all-RGB > threshold pixel and at least one all-RGB < -threshold pixel in the predicted image",
            "coverage_filter_source": "actual generated w=1 image absolute-RGB RIS mask",
            "validation": {
                "reference": "existing CUDA full_probability_ode absolute-mask counts",
                "note": "CPU and CUDA float32 GEMM can differ at the strict 0.95 boundary",
                **validation_totals,
            },
            "summary_csv": summary_csv.resolve(),
            "per_class_csv": per_class_csv.resolve(),
            "markdown": markdown_path.resolve(),
            "figure_png": figure_stem.with_suffix(".png").resolve(),
        },
    )
    print(
        f"[done] union_samples={total_selected:,} recomputed_classes={recomputed} "
        f"validation_mismatches={validation_totals['n_count_mismatches']:,} "
        f"validation_max_delta={validation_totals['max_absolute_count_difference']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
