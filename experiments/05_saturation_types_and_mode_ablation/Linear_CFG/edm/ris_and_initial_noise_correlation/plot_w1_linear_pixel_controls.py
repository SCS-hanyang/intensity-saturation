#!/usr/bin/env python3
"""Aggregate and plot raw/centered/shuffled w=1 all-pixel controls."""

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


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_w1_linear_pixel_controls.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results" / "w1_linear_pixel_controls"
DEFAULT_FIGURES_ROOT = SCRIPT_DIR / "results" / "figures"
METHODS = ("full_heun", "full_probability_ode")
CONDITIONS = ("raw_paired", "centered_paired", "centered_shuffled")
METHOD_LABELS = {
    "full_heun": "Full linear Heun sampler",
    "full_probability_ode": "Full analytic probability ODE",
}
CONDITION_LABELS = {
    "raw_paired": "Raw, same seed",
    "centered_paired": "Pixel-mean removed, same seed",
    "centered_shuffled": "Pixel-mean removed, shuffled seed",
}
SCALAR_SUM_KEYS = (
    "count",
    "outside_histogram",
    "sum_x",
    "sum_y",
    "sum_x2",
    "sum_y2",
    "sum_xy",
    "sum_abs_error",
)


def scalar(data: np.lib.npyio.NpzFile, key: str) -> float:
    return float(np.asarray(data[key]).item())


def empty_totals() -> dict[str, float]:
    return {
        **{key: 0.0 for key in SCALAR_SUM_KEYS},
        "min_x": float("inf"),
        "max_x": float("-inf"),
        "min_y": float("inf"),
        "max_y": float("-inf"),
    }


def summarize(values: dict[str, float]) -> dict[str, float | int]:
    count = int(values["count"])
    mean_x = values["sum_x"] / count
    mean_y = values["sum_y"] / count
    var_x = max(values["sum_x2"] / count - mean_x**2, 0.0)
    var_y = max(values["sum_y2"] / count - mean_y**2, 0.0)
    covariance = values["sum_xy"] / count - mean_x * mean_y
    denominator = math.sqrt(var_x * var_y)
    pearson = covariance / denominator if denominator > 0 else float("nan")
    slope = covariance / var_x if var_x > 0 else float("nan")
    return {
        "n_pixel_pairs": count,
        "pearson_r": pearson,
        "r_squared": pearson**2,
        "regression_slope": slope,
        "regression_intercept": mean_y - slope * mean_x,
        "mae": values["sum_abs_error"] / count,
        "mean_prediction": mean_x,
        "mean_actual": mean_y,
        "std_prediction": math.sqrt(var_x),
        "std_actual": math.sqrt(var_y),
        "histogram_outside_fraction": values["outside_histogram"] / count,
        "min_prediction": values["min_x"],
        "max_prediction": values["max_x"],
        "min_actual": values["min_y"],
        "max_actual": values["max_y"],
    }


def aggregate(results_root: Path, expected_classes: int) -> dict[str, Any]:
    paths = sorted((results_root / "classes").glob("class_*.npz"))
    if len(paths) != expected_classes:
        raise ValueError(
            f"found {len(paths)} class files under {results_root / 'classes'}, "
            f"expected {expected_classes}"
        )

    keys = tuple((method, condition) for method in METHODS for condition in CONDITIONS)
    totals = {key: empty_totals() for key in keys}
    histograms: dict[tuple[str, str], np.ndarray] = {}
    class_ids: list[int] = []
    edges: np.ndarray | None = None
    n_samples = 0
    pixels_per_sample: int | None = None
    seed_shift: int | None = None

    for path in paths:
        with np.load(path) as data:
            class_ids.append(int(scalar(data, "class_idx")))
            if not math.isclose(scalar(data, "weight"), 1.0, abs_tol=1e-12):
                raise ValueError(f"{path} is not a w=1 result")
            file_methods = tuple(str(item) for item in data["methods"].tolist())
            file_conditions = tuple(str(item) for item in data["conditions"].tolist())
            if file_methods != METHODS or file_conditions != CONDITIONS:
                raise ValueError(f"unexpected method/condition schema in {path}")
            file_edges = data["histogram_edges"].astype(np.float64)
            file_pixels = int(scalar(data, "pixels_per_sample"))
            file_shift = int(scalar(data, "seed_shift"))
            if edges is None:
                edges = file_edges
                pixels_per_sample = file_pixels
                seed_shift = file_shift
                histograms = {
                    key: np.zeros(
                        (edges.size - 1, edges.size - 1), dtype=np.int64
                    )
                    for key in keys
                }
            elif not np.array_equal(file_edges, edges):
                raise ValueError(f"histogram edges differ in {path}")
            if file_pixels != pixels_per_sample or file_shift != seed_shift:
                raise ValueError(f"pixel count or shuffle shift differs in {path}")
            n_samples += int(scalar(data, "n_samples"))

            for method, condition in keys:
                prefix = f"{method}_{condition}"
                histograms[(method, condition)] += data[
                    f"histogram_{prefix}"
                ].astype(np.int64)
                values = totals[(method, condition)]
                for name in SCALAR_SUM_KEYS:
                    values[name] += scalar(data, f"{name}_{prefix}")
                values["min_x"] = min(
                    values["min_x"], scalar(data, f"min_x_{prefix}")
                )
                values["max_x"] = max(
                    values["max_x"], scalar(data, f"max_x_{prefix}")
                )
                values["min_y"] = min(
                    values["min_y"], scalar(data, f"min_y_{prefix}")
                )
                values["max_y"] = max(
                    values["max_y"], scalar(data, f"max_y_{prefix}")
                )

    if len(set(class_ids)) != len(class_ids):
        raise ValueError("duplicate class IDs")
    if edges is None or pixels_per_sample is None or seed_shift is None:
        raise AssertionError("no histogram data loaded")
    expected_pairs = n_samples * pixels_per_sample
    summaries: dict[str, dict[str, dict[str, float | int]]] = {
        method: {} for method in METHODS
    }
    for method, condition in keys:
        values = totals[(method, condition)]
        count = int(values["count"])
        if count != expected_pairs:
            raise ValueError(
                f"{method}/{condition}: {count} pairs != expected {expected_pairs}"
            )
        represented = int(histograms[(method, condition)].sum())
        outside = int(values["outside_histogram"])
        if represented + outside != count:
            raise ValueError(
                f"{method}/{condition} histogram accounting error: "
                f"{represented}+{outside}!={count}"
            )
        summaries[method][condition] = summarize(values)

    return {
        "class_ids": np.asarray(sorted(class_ids), dtype=np.int32),
        "n_classes": len(class_ids),
        "n_samples": n_samples,
        "pixels_per_sample": pixels_per_sample,
        "n_pixel_pairs_per_panel": expected_pairs,
        "seed_shift": seed_shift,
        "edges": edges,
        "histograms": histograms,
        "summaries": summaries,
    }


def metric_text(summary: dict[str, float | int]) -> str:
    return "\n".join(
        (
            rf"Pearson $r={float(summary['pearson_r']):.3f}$",
            rf"slope $={float(summary['regression_slope']):.3f}$",
            rf"MAE $={float(summary['mae']):.3f}$",
        )
    )


def draw_panel(
    axis: plt.Axes,
    histogram: np.ndarray,
    edges: np.ndarray,
    summary: dict[str, float | int],
    norm: LogNorm,
    plot_limit: float,
) -> Any:
    mesh = axis.pcolormesh(
        edges,
        edges,
        np.ma.masked_equal(histogram, 0),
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
        linewidth=1.15,
        zorder=4,
    )
    axis.axhline(0, color="0.70", linewidth=0.55, zorder=1)
    axis.axvline(0, color="0.70", linewidth=0.55, zorder=1)
    axis.set_xlim(-plot_limit, plot_limit)
    axis.set_ylim(-plot_limit, plot_limit)
    axis.set_aspect("equal", adjustable="box")
    axis.text(
        0.035,
        0.965,
        metric_text(summary),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.1,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "white",
            "edgecolor": "0.78",
            "alpha": 0.91,
        },
        zorder=5,
    )
    axis.spines[["top", "right"]].set_visible(False)
    return mesh


def finish(figure: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_stem.with_suffix(".png"),
        dpi=260,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        output_stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white"
    )
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def render_combined(aggregated: dict[str, Any], figures_root: Path) -> None:
    histograms = aggregated["histograms"]
    summaries = aggregated["summaries"]
    edges = aggregated["edges"]
    maximum = max(int(histogram.max()) for histogram in histograms.values())
    norm = LogNorm(vmin=1, vmax=maximum)
    plot_limit = max(abs(float(edges[0])), abs(float(edges[-1])))

    figure = plt.figure(figsize=(15.7, 9.2))
    grid = figure.add_gridspec(
        2,
        4,
        width_ratios=(1.0, 1.0, 1.0, 0.045),
        left=0.075,
        right=0.95,
        bottom=0.085,
        top=0.82,
        hspace=0.16,
        wspace=0.14,
    )
    mesh = None
    for row, method in enumerate(METHODS):
        for column, condition in enumerate(CONDITIONS):
            axis = figure.add_subplot(grid[row, column])
            mesh = draw_panel(
                axis,
                histograms[(method, condition)],
                edges,
                summaries[method][condition],
                norm,
                plot_limit,
            )
            if row == 0:
                axis.set_title(CONDITION_LABELS[condition], fontsize=12, pad=8)
            if column == 0:
                axis.set_ylabel(
                    f"{METHOD_LABELS[method]}\nActual generated pixel value",
                    fontsize=10.5,
                )
            if row == len(METHODS) - 1:
                xlabel = (
                    "Linear prediction (pixel value)"
                    if condition == "raw_paired"
                    else "Centered linear prediction (pixel residual)"
                )
                axis.set_xlabel(xlabel, fontsize=10)
    if mesh is None:
        raise AssertionError("no panels drawn")
    colorbar_axis = figure.add_subplot(grid[:, 3])
    colorbar = figure.colorbar(mesh, cax=colorbar_axis)
    colorbar.set_label("Pixel-pair count per 2D bin (log scale)")
    figure.suptitle(
        "What remains after removing fixed class–channel–pixel structure?",
        fontsize=17,
        y=0.965,
    )
    figure.text(
        0.5,
        0.905,
        (
            "w=1 (no guidance), all 57 classes × 10,000 samples × "
            f"{aggregated['pixels_per_sample']:,} RGB pixels; dashed line: y=x"
        ),
        ha="center",
        fontsize=11,
    )
    figure.text(
        0.5,
        0.872,
        (
            "Centering subtracts the empirical 10,000-seed mean separately at "
            "every class/channel/spatial coordinate; shuffled control cyclically "
            f"shifts prediction seeds by {aggregated['seed_shift']} within class."
        ),
        ha="center",
        fontsize=9.6,
        color="0.30",
    )
    finish(figure, figures_root / "w1_linear_pixel_controls")


def render_method(
    aggregated: dict[str, Any], figures_root: Path, method: str
) -> None:
    histograms = aggregated["histograms"]
    summaries = aggregated["summaries"]
    edges = aggregated["edges"]
    maximum = max(
        int(histograms[(method, condition)].max()) for condition in CONDITIONS
    )
    norm = LogNorm(vmin=1, vmax=maximum)
    plot_limit = max(abs(float(edges[0])), abs(float(edges[-1])))
    figure = plt.figure(figsize=(15.1, 5.7))
    grid = figure.add_gridspec(
        1,
        4,
        width_ratios=(1.0, 1.0, 1.0, 0.045),
        left=0.065,
        right=0.95,
        bottom=0.13,
        top=0.76,
        wspace=0.15,
    )
    mesh = None
    for column, condition in enumerate(CONDITIONS):
        axis = figure.add_subplot(grid[0, column])
        mesh = draw_panel(
            axis,
            histograms[(method, condition)],
            edges,
            summaries[method][condition],
            norm,
            plot_limit,
        )
        axis.set_title(CONDITION_LABELS[condition], fontsize=11.5, pad=8)
        axis.set_xlabel(
            "Linear prediction (pixel value)"
            if condition == "raw_paired"
            else "Centered linear prediction (pixel residual)"
        )
        if column == 0:
            axis.set_ylabel("Actual generated pixel value")
    if mesh is None:
        raise AssertionError("no panels drawn")
    colorbar = figure.colorbar(mesh, cax=figure.add_subplot(grid[0, 3]))
    colorbar.set_label("Pixel-pair count per 2D bin (log scale)")
    figure.suptitle(METHOD_LABELS[method], fontsize=16, y=0.96)
    figure.text(
        0.5,
        0.875,
        (
            "w=1; raw pairing → remove class–channel–pixel mean → shuffle "
            "prediction seeds within class"
        ),
        ha="center",
        fontsize=10.5,
    )
    finish(figure, figures_root / f"w1_{method}_pixel_controls")


def save_outputs(aggregated: dict[str, Any], results_root: Path) -> None:
    results_root.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "weight": 1.0,
        "n_classes": aggregated["n_classes"],
        "n_samples": aggregated["n_samples"],
        "pixels_per_sample": aggregated["pixels_per_sample"],
        "n_pixel_pairs_per_panel": aggregated["n_pixel_pairs_per_panel"],
        "seed_shift": aggregated["seed_shift"],
        "centering": (
            "separate empirical mean over 10,000 seeds at each "
            "class-channel-spatial coordinate"
        ),
        "summaries": aggregated["summaries"],
    }
    with (results_root / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)
        handle.write("\n")

    arrays: dict[str, Any] = {
        "class_ids": aggregated["class_ids"],
        "n_samples": np.asarray(aggregated["n_samples"], dtype=np.int64),
        "pixels_per_sample": np.asarray(
            aggregated["pixels_per_sample"], dtype=np.int64
        ),
        "seed_shift": np.asarray(aggregated["seed_shift"], dtype=np.int64),
        "histogram_edges": aggregated["edges"],
    }
    for method in METHODS:
        for condition in CONDITIONS:
            arrays[f"histogram_{method}_{condition}"] = aggregated["histograms"][
                (method, condition)
            ]
    np.savez_compressed(results_root / "aggregate.npz", **arrays)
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
    save_outputs(aggregated, args.results_root.resolve())
    figures_root = args.figures_root.resolve()
    render_combined(aggregated, figures_root)
    for method in METHODS:
        render_method(aggregated, figures_root, method)
    for method in METHODS:
        paired = aggregated["summaries"][method]["centered_paired"]
        shuffled = aggregated["summaries"][method]["centered_shuffled"]
        print(
            f"[{method}] centered same-seed r={paired['pearson_r']:.6f}, "
            f"shuffled r={shuffled['pearson_r']:.6f}; "
            f"same-seed MAE={paired['mae']:.6f}, shuffled MAE={shuffled['mae']:.6f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
