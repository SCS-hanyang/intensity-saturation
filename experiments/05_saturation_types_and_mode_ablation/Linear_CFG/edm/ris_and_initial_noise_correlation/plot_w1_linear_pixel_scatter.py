#!/usr/bin/env python3
"""Aggregate and plot all-pixel w=1 linear-prediction scatter densities."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_w1_linear_pixel_scatter.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results" / "w1_linear_pixel_scatter"
DEFAULT_FIGURES_ROOT = SCRIPT_DIR / "results" / "figures"
METHODS = ("full_heun", "full_probability_ode")
METHOD_LABELS = {
    "full_heun": "Full linear Heun sampler",
    "full_probability_ode": "Full analytic probability ODE",
}


def scalar(data: np.lib.npyio.NpzFile, key: str) -> float:
    return float(np.asarray(data[key]).item())


def aggregate(results_root: Path, expected_classes: int) -> dict[str, Any]:
    paths = sorted((results_root / "classes").glob("class_*.npz"))
    if len(paths) != expected_classes:
        raise ValueError(
            f"found {len(paths)} class files under {results_root / 'classes'}, "
            f"expected {expected_classes}"
        )

    class_ids: list[int] = []
    edges: np.ndarray | None = None
    histograms: dict[str, np.ndarray] = {}
    totals: dict[str, dict[str, float]] = {
        method: {
            "count": 0,
            "outside_histogram": 0,
            "sum_x": 0.0,
            "sum_x2": 0.0,
            "sum_xy": 0.0,
            "sum_abs_error": 0.0,
            "min_x": float("inf"),
            "max_x": float("-inf"),
            "center_count": 0,
            "center_abs_error": 0.0,
            "boundary_count": 0,
            "boundary_abs_error": 0.0,
            "far_count": 0,
            "far_abs_error": 0.0,
        }
        for method in METHODS
    }
    actual = {
        "count": 0,
        "sum_y": 0.0,
        "sum_y2": 0.0,
        "min_y": float("inf"),
        "max_y": float("-inf"),
    }
    n_samples = 0
    pixels_per_sample: int | None = None

    sum_keys = (
        "count",
        "outside_histogram",
        "sum_x",
        "sum_x2",
        "sum_xy",
        "sum_abs_error",
        "center_count",
        "center_abs_error",
        "boundary_count",
        "boundary_abs_error",
        "far_count",
        "far_abs_error",
    )
    for path in paths:
        with np.load(path) as data:
            class_id = int(scalar(data, "class_idx"))
            class_ids.append(class_id)
            if not math.isclose(scalar(data, "weight"), 1.0, abs_tol=1e-12):
                raise ValueError(f"{path} is not a w=1 result")
            file_methods = tuple(str(item) for item in data["methods"].tolist())
            if file_methods != METHODS:
                raise ValueError(f"unexpected methods in {path}: {file_methods}")
            file_edges = data["histogram_edges"].astype(np.float64)
            if edges is None:
                edges = file_edges
                histograms = {
                    method: np.zeros(
                        (edges.size - 1, edges.size - 1), dtype=np.int64
                    )
                    for method in METHODS
                }
                pixels_per_sample = int(scalar(data, "pixels_per_sample"))
            elif not np.array_equal(file_edges, edges):
                raise ValueError(f"histogram edges differ in {path}")
            if int(scalar(data, "pixels_per_sample")) != pixels_per_sample:
                raise ValueError(f"pixel count differs in {path}")

            file_samples = int(scalar(data, "n_samples"))
            n_samples += file_samples
            actual["count"] += int(scalar(data, "actual_count"))
            actual["sum_y"] += scalar(data, "sum_y")
            actual["sum_y2"] += scalar(data, "sum_y2")
            actual["min_y"] = min(actual["min_y"], scalar(data, "min_y"))
            actual["max_y"] = max(actual["max_y"], scalar(data, "max_y"))

            for method in METHODS:
                histogram = data[f"histogram_{method}"].astype(np.int64)
                histograms[method] += histogram
                for key in sum_keys:
                    totals[method][key] += scalar(data, f"{key}_{method}")
                totals[method]["min_x"] = min(
                    totals[method]["min_x"], scalar(data, f"min_x_{method}")
                )
                totals[method]["max_x"] = max(
                    totals[method]["max_x"], scalar(data, f"max_x_{method}")
                )

    if len(set(class_ids)) != len(class_ids):
        raise ValueError("duplicate class IDs")
    if edges is None or pixels_per_sample is None:
        raise AssertionError("no histogram data loaded")
    expected_pairs = n_samples * pixels_per_sample
    if int(actual["count"]) != expected_pairs:
        raise ValueError(
            f"actual pair count {actual['count']} != expected {expected_pairs}"
        )

    summaries: dict[str, dict[str, float | int]] = {}
    for method in METHODS:
        values = totals[method]
        count = int(values["count"])
        if count != expected_pairs:
            raise ValueError(f"{method} pair count {count} != expected {expected_pairs}")
        represented = int(histograms[method].sum())
        outside = int(values["outside_histogram"])
        if represented + outside != count:
            raise ValueError(
                f"{method} histogram accounting error: {represented}+{outside}!={count}"
            )
        numerator = count * values["sum_xy"] - values["sum_x"] * actual["sum_y"]
        denominator = math.sqrt(
            (count * values["sum_x2"] - values["sum_x"] ** 2)
            * (count * actual["sum_y2"] - actual["sum_y"] ** 2)
        )
        summaries[method] = {
            "n_pixel_pairs": count,
            "pearson_r": numerator / denominator,
            "mae": values["sum_abs_error"] / count,
            "center_mae_abs_prediction_lt_0p25": (
                values["center_abs_error"] / values["center_count"]
            ),
            "boundary_mae_abs_prediction_0p9_to_1p1": (
                values["boundary_abs_error"] / values["boundary_count"]
            ),
            "far_mae_abs_prediction_gt_1p5": (
                values["far_abs_error"] / values["far_count"]
            ),
            "histogram_outside_fraction": outside / count,
            "min_prediction": values["min_x"],
            "max_prediction": values["max_x"],
            "min_actual": actual["min_y"],
            "max_actual": actual["max_y"],
        }

    return {
        "class_ids": np.asarray(sorted(class_ids), dtype=np.int32),
        "n_classes": len(class_ids),
        "n_samples": n_samples,
        "pixels_per_sample": pixels_per_sample,
        "n_pixel_pairs": expected_pairs,
        "edges": edges,
        "histograms": histograms,
        "summaries": summaries,
    }


def metric_text(summary: dict[str, float | int]) -> str:
    return "\n".join(
        (
            rf"Pearson $r={float(summary['pearson_r']):.3f}$",
            rf"overall MAE $={float(summary['mae']):.3f}$",
            rf"MAE, $|x|<0.25$: ${float(summary['center_mae_abs_prediction_lt_0p25']):.3f}$",
            rf"MAE, $0.9\leq|x|\leq1.1$: ${float(summary['boundary_mae_abs_prediction_0p9_to_1p1']):.3f}$",
            rf"MAE, $|x|>1.5$: ${float(summary['far_mae_abs_prediction_gt_1p5']):.3f}$",
        )
    )


def draw_panel(
    axis: plt.Axes,
    histogram: np.ndarray,
    edges: np.ndarray,
    method: str,
    summary: dict[str, float | int],
    norm: LogNorm,
    plot_limit: float,
    show_legend: bool = True,
) -> Any:
    masked = np.ma.masked_equal(histogram, 0)
    mesh = axis.pcolormesh(
        edges,
        edges,
        masked,
        cmap="Blues",
        norm=norm,
        shading="flat",
        rasterized=True,
        zorder=2,
    )
    axis.plot(
        [-plot_limit, plot_limit],
        [-plot_limit, plot_limit],
        color="#d62728",
        linestyle="--",
        linewidth=1.3,
        label=r"$y=x$",
        zorder=4,
    )
    axis.axhline(-1.0, color="0.60", linestyle=":", linewidth=0.8, zorder=3)
    axis.axhline(1.0, color="0.60", linestyle=":", linewidth=0.8, zorder=3)
    axis.axvline(-1.0, color="0.72", linestyle=":", linewidth=0.7, zorder=3)
    axis.axvline(1.0, color="0.72", linestyle=":", linewidth=0.7, zorder=3)
    axis.set_xlim(-plot_limit, plot_limit)
    axis.set_ylim(-plot_limit, plot_limit)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(METHOD_LABELS[method], fontsize=12, pad=8)
    axis.set_xlabel("Linear prediction (pixel value)")
    axis.text(
        0.035,
        0.965,
        metric_text(summary),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.92,
        },
        zorder=5,
    )
    if show_legend:
        axis.legend(loc="lower right", frameon=False, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    return mesh


def finish(figure: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_stem.with_suffix(".png"), dpi=260, bbox_inches="tight", facecolor="white"
    )
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def render(aggregated: dict[str, Any], figures_root: Path) -> None:
    histograms = aggregated["histograms"]
    summaries = aggregated["summaries"]
    edges = aggregated["edges"]
    max_count = max(int(histograms[method].max()) for method in METHODS)
    norm = LogNorm(vmin=1, vmax=max_count)
    raw_limit = max(
        abs(float(summary[key]))
        for summary in summaries.values()
        for key in ("min_prediction", "max_prediction", "min_actual", "max_actual")
    )
    histogram_limit = max(abs(float(edges[0])), abs(float(edges[-1])))
    plot_limit = min(histogram_limit, max(1.25, math.ceil(raw_limit * 10.0) / 10.0))

    figure = plt.figure(figsize=(12.8, 6.25))
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.0, 1.0, 0.045),
        left=0.065,
        right=0.95,
        bottom=0.10,
        top=0.77,
        wspace=0.17,
    )
    axes = np.asarray(
        [
            figure.add_subplot(grid[0, 0]),
            figure.add_subplot(grid[0, 1]),
        ]
    )
    axes[1].sharex(axes[0])
    axes[1].sharey(axes[0])
    colorbar_axis = figure.add_subplot(grid[0, 2])
    meshes = []
    for axis, method in zip(axes, METHODS, strict=True):
        meshes.append(
            draw_panel(
                axis,
                histograms[method],
                edges,
                method,
                summaries[method],
                norm,
                plot_limit,
                show_legend=(method == METHODS[0]),
            )
        )
    axes[0].set_ylabel("Actual generated pixel value")
    figure.suptitle(
        "No-guidance generation ($w=1$): linear prediction vs. actual pixels\n"
        f"{aggregated['n_classes']} classes × 10,000 samples; "
        f"all {aggregated['n_pixel_pairs']:,} RGB pixel pairs",
        fontsize=14,
        y=0.96,
    )
    colorbar = figure.colorbar(meshes[0], cax=colorbar_axis)
    colorbar.set_label("pixel-pair count per 2D bin (log scale)")
    finish(figure, figures_root / "w1_linear_predictions_vs_actual_pixels")

    for method in METHODS:
        figure, axis = plt.subplots(figsize=(6.5, 6.15))
        mesh = draw_panel(
            axis,
            histograms[method],
            edges,
            method,
            summaries[method],
            norm,
            plot_limit,
        )
        axis.set_ylabel("Actual generated pixel value")
        figure.suptitle(
            "No-guidance generation ($w=1$)\n"
            f"all {aggregated['n_pixel_pairs']:,} RGB pixel pairs from "
            f"{aggregated['n_samples']:,} images",
            fontsize=13,
            y=1.01,
        )
        colorbar = figure.colorbar(mesh, ax=axis, fraction=0.046, pad=0.04)
        colorbar.set_label("pixel-pair count per 2D bin (log scale)")
        figure.tight_layout()
        finish(figure, figures_root / f"w1_{method}_vs_actual_pixels")


def save_aggregate(aggregated: dict[str, Any], results_root: Path) -> None:
    results_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        results_root / "aggregate_histograms.npz",
        class_ids=aggregated["class_ids"],
        n_classes=np.asarray(aggregated["n_classes"], dtype=np.int32),
        n_samples=np.asarray(aggregated["n_samples"], dtype=np.int64),
        pixels_per_sample=np.asarray(aggregated["pixels_per_sample"], dtype=np.int64),
        n_pixel_pairs=np.asarray(aggregated["n_pixel_pairs"], dtype=np.int64),
        histogram_edges=aggregated["edges"],
        histogram_full_heun=aggregated["histograms"]["full_heun"],
        histogram_full_probability_ode=aggregated["histograms"]["full_probability_ode"],
    )
    payload = {
        "source": "all stored w=1 nonlinear EDM samples",
        "prediction_methods": METHOD_LABELS,
        "n_classes": aggregated["n_classes"],
        "n_samples": aggregated["n_samples"],
        "pixels_per_sample": aggregated["pixels_per_sample"],
        "n_pixel_pairs": aggregated["n_pixel_pairs"],
        "histogram_edges": [float(aggregated["edges"][0]), float(aggregated["edges"][-1])],
        "histogram_bins_per_axis": int(aggregated["edges"].size - 1),
        "summaries": aggregated["summaries"],
    }
    (results_root / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"[aggregate] {results_root / 'aggregate_histograms.npz'}", flush=True)
    print(f"[summary] {results_root / 'summary.json'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--figures-root", type=Path, default=DEFAULT_FIGURES_ROOT)
    parser.add_argument("--expected-classes", type=int, default=57)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    aggregated = aggregate(args.results_root.resolve(), args.expected_classes)
    save_aggregate(aggregated, args.results_root.resolve())
    render(aggregated, args.figures_root.resolve())
    for method in METHODS:
        print(f"[{method}] {json.dumps(aggregated['summaries'][method], sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
