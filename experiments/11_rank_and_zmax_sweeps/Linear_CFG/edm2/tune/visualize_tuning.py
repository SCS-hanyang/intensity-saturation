#!/usr/bin/env python3
"""Visualize CFG/APG hyperparameter sweeps over z_max and PCS range.

All plots use the same semantics: greener cells are better.  FID, contrast,
and saturation are minimized; precision and recall are maximized.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle


METRICS = ("fid", "precision", "recall", "contrast", "saturation")
LOWER_IS_BETTER = {"fid", "contrast", "saturation"}
DISPLAY_NAMES = {
    "fid": "FID ↓",
    "precision": "Precision ↑",
    "recall": "Recall ↑",
    "contrast": "Contrast ↓",
    "saturation": "Saturation ↓",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create heatmaps and rankings for CFG/APG tuning results."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path('/path/to/workspace/Linear_CFG/edm2/tune/visualize_tuning.py').parent,
        help="Directory containing {cfg,apg}_results_summary.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: INPUT_DIR/visualizations)",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Rows in top_configs.csv")
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution")
    parser.add_argument(
        "--decimals",
        type=int,
        default=2,
        help="Round raw metrics to this many decimal places before scoring (default: 2)",
    )
    return parser.parse_args()


def load_results(input_dir: Path) -> pd.DataFrame:
    frames = []
    for guidance in ("cfg", "apg"):
        path = input_dir / f"{guidance}_results_summary.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")
        frame = pd.read_csv(path)
        missing = {"guidance", "pcs", "z_max", *METRICS} - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["guidance"] = data["guidance"].str.lower()
    data["pcs"] = data["pcs"].astype(str)
    data["z_max"] = pd.to_numeric(data["z_max"])
    return data


def add_scores(data: pd.DataFrame) -> pd.DataFrame:
    """Add per-guidance desirability scores in [0, 1] and a mean score."""
    scored = data.copy()
    for guidance, index in scored.groupby("guidance").groups.items():
        subset = scored.loc[index]
        for metric in METRICS:
            values = subset[metric].astype(float)
            span = values.max() - values.min()
            desirability = pd.Series(1.0, index=index)
            if span > 0:
                desirability = (values - values.min()) / span
                if metric in LOWER_IS_BETTER:
                    desirability = 1.0 - desirability
            scored.loc[index, f"score_{metric}"] = desirability
    score_columns = [f"score_{metric}" for metric in METRICS]
    scored["overall_score"] = scored[score_columns].mean(axis=1)
    scored["rank"] = (
        scored.groupby("guidance")["overall_score"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    return scored


def round_metrics(data: pd.DataFrame, decimals: int) -> pd.DataFrame:
    """Round measurements before visualization and desirability scoring."""
    if decimals < 0:
        raise ValueError("--decimals must be zero or greater")
    rounded = data.copy()
    rounded[list(METRICS)] = rounded[list(METRICS)].round(decimals)
    return rounded


def format_value(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def ordered_axes(frame: pd.DataFrame) -> tuple[list[str], list[float]]:
    pcs_order = (
        frame[["pcs", "n_pcs"]]
        .drop_duplicates()
        .sort_values(["n_pcs", "pcs"])["pcs"]
        .tolist()
    )
    z_order = sorted(frame["z_max"].unique().tolist())
    return pcs_order, z_order


def pivot(frame: pd.DataFrame, column: str, pcs_order: list[str], z_order: list[float]):
    return frame.pivot(index="pcs", columns="z_max", values=column).reindex(
        index=pcs_order, columns=z_order
    )


def draw_heatmap(
    ax: plt.Axes,
    matrix: pd.DataFrame,
    title: str,
    formatter,
    show_colorbar: bool = True,
) -> None:
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="RdYlGn", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xticks(range(len(matrix.columns)), [f"{z:g}" for z in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xlabel("z_max")
    ax.set_ylabel("PCS range")
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if np.isnan(value):
                continue
            color = "white" if value < 0.24 or value > 0.78 else "black"
            ax.text(col, row, formatter(row, col), ha="center", va="center", fontsize=8, color=color)
    if np.isfinite(values).any():
        best = np.nanargmax(values)
        row, col = np.unravel_index(best, values.shape)
        ax.add_patch(Rectangle((col - 0.48, row - 0.48), 0.96, 0.96, fill=False,
                               edgecolor="#111111", linewidth=2.4))
    if show_colorbar:
        bar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        bar.set_label("Desirability (0 worst → 1 best)", fontsize=8)


def plot_guidance_dashboard(frame: pd.DataFrame, output: Path, dpi: int, decimals: int) -> None:
    guidance = frame["guidance"].iloc[0].upper()
    pcs_order, z_order = ordered_axes(frame)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)

    for ax, metric in zip(axes.flat, METRICS):
        score_matrix = pivot(frame, f"score_{metric}", pcs_order, z_order)
        raw_matrix = pivot(frame, metric, pcs_order, z_order)
        draw_heatmap(
            ax,
            score_matrix,
            DISPLAY_NAMES[metric],
            lambda row, col, raw=raw_matrix: format_value(raw.iat[row, col], decimals),
        )

    overall = pivot(frame, "overall_score", pcs_order, z_order)
    draw_heatmap(
        axes[1, 2],
        overall,
        "Overall score ↑ (equal-weight mean)",
        lambda row, col: f"{overall.iat[row, col]:.2f}",
    )
    best = frame.sort_values("overall_score", ascending=False).iloc[0]
    fig.suptitle(
        f"{guidance} hyperparameter tuning\n"
        f"Metrics rounded to {decimals} decimals before scoring | "
        f"Best: PCS {best['pcs']}, z={best['z_max']:g}, score={best['overall_score']:.2f}",
        fontsize=17,
        fontweight="bold",
    )
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_top_configs(scored: pd.DataFrame, output: Path, dpi: int, top_k: int) -> None:
    count = min(top_k, scored.groupby("guidance").size().min())
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, 0.5 * count + 2)), constrained_layout=True)
    colors = {"cfg": "#3b82f6", "apg": "#f97316"}
    for ax, guidance in zip(axes, ("cfg", "apg")):
        top = (
            scored[scored["guidance"] == guidance]
            .sort_values("overall_score", ascending=False)
            .head(count)
            .sort_values("overall_score")
        )
        labels = [f"PCS {pcs} | z={z:g}" for pcs, z in zip(top["pcs"], top["z_max"])]
        bars = ax.barh(labels, top["overall_score"], color=colors[guidance], alpha=0.88)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in top["overall_score"]], padding=3, fontsize=9)
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Overall desirability score")
        ax.set_title(f"{guidance.upper()} top {count}", fontweight="bold")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Best hyperparameter combinations", fontsize=16, fontweight="bold")
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_rankings(scored: pd.DataFrame, output_dir: Path, top_k: int, decimals: int) -> None:
    columns = [
        "guidance", "rank", "pcs", "n_pcs", "z_max", "overall_score", *METRICS,
        *[f"score_{metric}" for metric in METRICS],
    ]
    rankings = scored.sort_values(["guidance", "rank", "pcs", "z_max"])[columns].copy()
    rankings[list(METRICS)] = rankings[list(METRICS)].round(decimals)
    rankings["overall_score"] = rankings["overall_score"].round(decimals)
    rankings.to_csv(output_dir / "all_rankings.csv", index=False, float_format="%.6f")
    rankings.groupby("guidance", group_keys=False).head(top_k).to_csv(
        output_dir / "top_configs.csv", index=False, float_format="%.6f"
    )


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = (args.output_dir or input_dir / "visualizations").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Round before normalization: estimates from 5,000 samples do not warrant
    # interpreting finer differences as meaningful tuning signals.
    scored = add_scores(round_metrics(load_results(input_dir), args.decimals))
    for guidance in ("cfg", "apg"):
        plot_guidance_dashboard(
            scored[scored["guidance"] == guidance],
            output_dir / f"{guidance}_dashboard.png",
            args.dpi,
            args.decimals,
        )
    plot_top_configs(scored, output_dir / "top_configs.png", args.dpi, args.top_k)
    save_rankings(scored, output_dir, args.top_k, args.decimals)

    print(f"Saved visualizations to: {output_dir}")
    for guidance in ("cfg", "apg"):
        best = scored[scored["guidance"] == guidance].sort_values("overall_score", ascending=False).iloc[0]
        print(
            f"{guidance.upper()} best: PCS={best['pcs']}, z={best['z_max']:g}, "
            f"overall_score={best['overall_score']:.2f}"
        )


if __name__ == "__main__":
    main()
