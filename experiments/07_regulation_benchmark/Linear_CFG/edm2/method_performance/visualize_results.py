#!/usr/bin/env python3
"""Create publication-friendly plots from the consolidated EDM2 results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm


HERE = Path('/path/to/workspace/Linear_CFG/edm2/method_performance/visualize_results.py').parent
METHODS = [
    "cfg_only", "cfg_dt", "cfg_cubic_z15", "cfg_cubic_z2", "cfg_cubic_z3",
    "apg_only", "apg_dt", "apg_cubic_z15", "apg_cubic_z2", "apg_cubic_z3",
]
COLORS = {
    "only": "#64748b",
    "dt": "#a78bfa",
    "cubic_z15": "#f59e0b",
    "cubic_z2": "#0ea5e9",
    "cubic_z3": "#14b8a6",
    "forward": "#2563eb",
    "reverse": "#f97316",
}
OVERALL_METRICS = {
    "fid": ("FID ↓", 1.0),
    "precision": ("Precision (%) ↑", 100.0),
    "recall": ("Recall (%) ↑", 100.0),
    "inception_score": ("Inception Score ↑", 1.0),
    "clipiqa": ("CLIP-IQA (×100) ↑", 100.0),
    "hpsv2_1": ("HPS v2.1 (×100) ↑", 100.0),
    "saturation": ("Saturation (×100) ↓", 100.0),
    "contrast": ("Contrast (×100) ↓", 100.0),
}
LOWER_IS_BETTER = {"fid", "saturation", "contrast", "mono_fraction"}
SUBSET_ORDER = [
    "low_conf_bottom10pct_per_class",
    "monochrome_ge_0.3",
    "low_conf_and_monochrome",
    "target_top1_failure",
    "top1_failure_and_monochrome",
]
SUBSET_LABELS = [
    "Low confidence",
    "Monochrome",
    "Low conf. & mono",
    "Top-1 failure",
    "Top-1 fail. & mono",
]


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=HERE)
    parser.add_argument("--output-dir", type=Path, default=HERE / "visualizations")
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "x",
        "grid.alpha": 0.18,
        "figure.facecolor": "white",
    })


def method_color(method: str) -> str:
    if method.endswith("_only"):
        return COLORS["only"]
    if method.endswith("_dt"):
        return COLORS["dt"]
    if method.endswith("_z15"):
        return COLORS["cubic_z15"]
    if method.endswith("_z2"):
        return COLORS["cubic_z2"]
    return COLORS["cubic_z3"]


def pair_label(row: pd.Series) -> str:
    return f"{row['source_method']} → {row['comparison_method']}"


def save(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def horizontal_metric(ax: plt.Axes, data: pd.DataFrame, metric: str) -> None:
    title, scale = OVERALL_METRICS[metric]
    values = data[metric].to_numpy() * scale
    y = np.arange(len(data))
    bars = ax.barh(y, values, color=[method_color(m) for m in data["method"]], alpha=0.9)
    ax.set_yticks(y, data["method"])
    ax.invert_yaxis()
    ax.set_title(title)
    span = values.max() - values.min()
    pad = max(span * 0.5, abs(values.mean()) * 0.015)
    ax.set_xlim(values.min() - pad * 0.25, values.max() + pad)
    ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=8)
    ax.axhline(4.5, color="#cbd5e1", linewidth=1.2)


def plot_overall(data: pd.DataFrame, output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(15, 18), constrained_layout=True)
    for ax, metric in zip(axes.flat, OVERALL_METRICS):
        horizontal_metric(ax, data, metric)
    fig.suptitle("EDM2 generated-50k: overall method performance", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.002, "Labels are rounded to 2 decimals; arrows indicate the favorable direction.",
             ha="center", fontsize=10, color="#475569")
    save(fig, output / "01_overall_metrics_dashboard.png", dpi)

    metric_dir = output / "overall_by_metric"
    metric_dir.mkdir(exist_ok=True)
    for metric in OVERALL_METRICS:
        fig, ax = plt.subplots(figsize=(10, 5.6), constrained_layout=True)
        horizontal_metric(ax, data, metric)
        fig.suptitle("50,000 generated images per method", fontsize=12)
        save(fig, metric_dir / f"{metric}.png", dpi)


def plot_overall_heatmap(data: pd.DataFrame, output: Path, dpi: int) -> None:
    metrics = list(OVERALL_METRICS)
    raw = data.set_index("method").loc[METHODS, metrics]
    desirable = raw.astype(float).copy()
    for metric in metrics:
        values = raw[metric]
        span = values.max() - values.min()
        score = (values - values.min()) / span if span else values * 0 + 0.5
        if metric in LOWER_IS_BETTER:
            score = 1 - score
        desirable[metric] = score
    fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)
    image = ax.imshow(desirable, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(metrics)), [OVERALL_METRICS[m][0] for m in metrics], rotation=25, ha="right")
    ax.set_yticks(range(len(METHODS)), METHODS)
    for row, method in enumerate(METHODS):
        for col, metric in enumerate(metrics):
            scale = OVERALL_METRICS[metric][1]
            ax.text(col, row, f"{raw.loc[method, metric] * scale:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if desirable.loc[method, metric] < .18 else "black")
    bar = fig.colorbar(image, ax=ax, fraction=.025, pad=.02)
    bar.set_label("Within-table desirability (green = better)")
    ax.set_title("Overall metrics: raw values with direction-aware coloring", fontsize=16)
    ax.axhline(4.5, color="black", linewidth=1.5)
    save(fig, output / "02_overall_directional_heatmap.png", dpi)


def primary_data(input_dir: Path) -> pd.DataFrame:
    data = pd.read_csv(input_dir / "primary_failure_subset_summary.csv")
    data["pair"] = data.apply(pair_label, axis=1)
    data["pair_color"] = np.where(
        data["direction"] == "baseline_failure_to_cubic", COLORS["forward"], COLORS["reverse"]
    )
    return data


def metric_ci(details: pd.DataFrame, metric: str) -> pd.DataFrame:
    frame = details[(details["subset"] == "low_conf_and_monochrome") & (details["metric"] == metric)].copy()
    frame["pair"] = frame.apply(pair_label, axis=1)
    return frame


def plot_quality(primary: pd.DataFrame, details: pd.DataFrame, output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(14, 11), constrained_layout=True)
    specs = [("hpsv2_1", 1000, "Δ HPS v2.1 (×1000) ↑"),
             ("clipiqa", 100, "Δ CLIP-IQA (percentage points) ↑")]
    for ax, (metric, scale, title) in zip(axes, specs):
        ci = metric_ci(details, metric).set_index(["source_method", "comparison_method"])
        values = primary[f"{metric}_delta"].to_numpy() * scale
        lows, highs = [], []
        for _, row in primary.iterrows():
            matched = ci.loc[(row["source_method"], row["comparison_method"])]
            lows.append((row[f"{metric}_delta"] - matched["class_bootstrap_ci95_low"]) * scale)
            highs.append((matched["class_bootstrap_ci95_high"] - row[f"{metric}_delta"]) * scale)
        x = np.arange(len(primary))
        bars = ax.bar(x, values, color=primary["pair_color"], alpha=.88,
                      yerr=np.array([lows, highs]), capsize=3)
        ax.axhline(0, color="#334155", linewidth=1)
        ax.set_xticks(x, primary["pair"], rotation=28, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=5, fontsize=8)
    fig.suptitle("Primary failure subset: paired quality change with class-bootstrap 95% CI", fontsize=16)
    save(fig, output / "03_failure_quality_deltas.png", dpi)


def plot_improved_counts(primary: pd.DataFrame, output: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(15, 7), constrained_layout=True)
    x = np.arange(len(primary))
    width = .25
    series = [
        ("hpsv2_1_favorable_count", "HPS improved", "#38bdf8"),
        ("clipiqa_favorable_count", "CLIP-IQA improved", "#34d399"),
        ("hps_and_clipiqa_both_improved_count", "Both improved", "#a78bfa"),
    ]
    for offset, (column, label, color) in zip((-width, 0, width), series):
        values = primary[column].to_numpy()
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], rotation=90, padding=3, fontsize=7)
    ax.set_xticks(x, [f"{p}\n(n={n:,})" for p, n in zip(primary["pair"], primary["n"])], rotation=25, ha="right")
    ax.set_ylabel("Number of paired samples")
    ax.set_title("Primary failure subset: number of samples with improved perceptual scores")
    ax.legend(ncols=3)
    ax.grid(axis="y", alpha=.2)
    save(fig, output / "04_failure_quality_improved_counts.png", dpi)


def plot_artifacts(primary: pd.DataFrame, output: Path, dpi: int) -> None:
    specs = [("mono_fraction", "Δ Monochrome fraction (pp) ↓"),
             ("saturation", "Δ Saturation (pp) ↓"),
             ("contrast", "Δ Contrast (pp) ↓")]
    fig, axes = plt.subplots(3, 1, figsize=(14, 14), constrained_layout=True)
    x = np.arange(len(primary))
    for ax, (metric, title) in zip(axes, specs):
        values = primary[f"{metric}_delta"].to_numpy() * 100
        bars = ax.bar(x, values, color=primary["pair_color"], alpha=.88)
        ax.axhline(0, color="#334155", linewidth=1)
        ax.set_xticks(x, primary["pair"], rotation=28, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=4, fontsize=8)
    fig.suptitle("Primary failure subset: monochrome and pixel-statistic changes", fontsize=16)
    save(fig, output / "05_failure_artifact_deltas.png", dpi)


def plot_target(primary: pd.DataFrame, output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(14, 14), constrained_layout=True)
    x = np.arange(len(primary))
    for ax, metric, title in [
        (axes[0], "target_prob", "Δ Target probability (percentage points) ↑"),
        (axes[1], "target_top1", "Δ Target top-1 rate (percentage points) ↑"),
    ]:
        values = primary[f"{metric}_delta"].to_numpy() * 100
        bars = ax.bar(x, values, color=primary["pair_color"], alpha=.88)
        ax.axhline(0, color="#334155", linewidth=1)
        ax.set_xticks(x, primary["pair"], rotation=28, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.2)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=4, fontsize=8)
    width = .34
    recovered = axes[2].bar(x - width / 2, primary["target_top1_recovered_count"], width,
                            label="Recovered", color="#22c55e")
    lost = axes[2].bar(x + width / 2, primary["target_top1_lost_count"], width,
                       label="Lost", color="#ef4444")
    axes[2].bar_label(recovered, labels=[f"{v:,}" for v in primary["target_top1_recovered_count"]], fontsize=8)
    axes[2].bar_label(lost, labels=[f"{v:,}" for v in primary["target_top1_lost_count"]], fontsize=8)
    axes[2].set_xticks(x, primary["pair"], rotation=28, ha="right")
    axes[2].set_title("Target top-1 transitions")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=.2)
    fig.suptitle("Primary failure subset: ImageNet target-class metrics", fontsize=16)
    save(fig, output / "06_failure_target_metrics.png", dpi)


def plot_overall_targets(overall: pd.DataFrame, output: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    for ax, metric, title in [
        (axes[0], "target_probability", "Mean target probability (%) ↑"),
        (axes[1], "target_top1_rate", "Target top-1 rate (%) ↑"),
    ]:
        values = overall[metric].to_numpy() * 100
        y = np.arange(len(overall))
        bars = ax.barh(y, values, color=[method_color(m) for m in overall["method"]])
        ax.set_yticks(y, overall["method"])
        ax.invert_yaxis()
        ax.set_title(title)
        span = values.max() - values.min()
        ax.set_xlim(values.min() - span * .15, values.max() + span * .35)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=8)
        ax.axhline(4.5, color="#cbd5e1", linewidth=1.2)
    fig.suptitle("Overall target-class metrics (ResNet-50 V2; not Inception Score)", fontsize=16)
    save(fig, output / "07_overall_target_class_metrics.png", dpi)


def plot_all_subsets(details: pd.DataFrame, output: Path, dpi: int) -> None:
    out = output / "failure_all_subsets"
    out.mkdir(exist_ok=True)
    pair_order = (
        details[["direction", "source_method", "comparison_method"]]
        .drop_duplicates()
        .assign(pair=lambda x: x.apply(pair_label, axis=1))["pair"].tolist()
    )
    specs = {
        "hpsv2_1": (1000, "Δ HPS v2.1 (×1000; green = improvement)"),
        "clipiqa": (100, "Δ CLIP-IQA (pp; green = improvement)"),
        "mono_fraction": (100, "Δ Monochrome fraction (pp; green = improvement)"),
        "saturation": (100, "Δ Saturation (pp; green = improvement)"),
        "contrast": (100, "Δ Contrast (pp; green = improvement)"),
        "target_prob": (100, "Δ Target probability (pp; green = improvement)"),
        "target_top1": (100, "Δ Target top-1 rate (pp; green = improvement)"),
    }
    for metric, (scale, title) in specs.items():
        frame = details[details["metric"] == metric].copy()
        frame["pair"] = frame.apply(pair_label, axis=1)
        matrix = frame.pivot(index="pair", columns="subset", values="mean_delta_comparison_minus_source")
        matrix = matrix.reindex(index=pair_order, columns=SUBSET_ORDER) * scale
        shown = -matrix if metric in LOWER_IS_BETTER else matrix
        limit = max(abs(shown.min().min()), abs(shown.max().max()))
        fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
        image = ax.imshow(shown, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
        ax.set_xticks(range(len(SUBSET_ORDER)), SUBSET_LABELS, rotation=25, ha="right")
        ax.set_yticks(range(len(pair_order)), pair_order)
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                ax.text(c, r, f"{matrix.iat[r, c]:+.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=.028, pad=.02, label="Signed improvement (green is favorable)")
        ax.set_title(title)
        save(fig, out / f"{metric}.png", dpi)


def main() -> None:
    config = args()
    input_dir = config.input_dir.resolve()
    output = config.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    style()
    overall = pd.read_csv(input_dir / "overall_metrics.csv").set_index("method").loc[METHODS].reset_index()
    details = pd.read_csv(input_dir / "failure_subset_metric_details.csv")
    primary = primary_data(input_dir)
    plot_overall(overall, output, config.dpi)
    plot_overall_heatmap(overall, output, config.dpi)
    plot_quality(primary, details, output, config.dpi)
    plot_improved_counts(primary, output, config.dpi)
    plot_artifacts(primary, output, config.dpi)
    plot_target(primary, output, config.dpi)
    plot_overall_targets(overall, output, config.dpi)
    plot_all_subsets(details, output, config.dpi)
    print(f"Saved visualizations to {output}")


if __name__ == "__main__":
    main()
