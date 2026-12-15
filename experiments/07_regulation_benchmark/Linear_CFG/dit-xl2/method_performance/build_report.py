#!/usr/bin/env python3
"""Consolidate all eight metrics and create comparison figures and tables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path('/path/to/workspace/Linear_CFG/dit-xl2/method_performance/build_report.py').parent
IMAGE_ROOT = Path("/path/to/outputs/generated_50k_dit-xl2")
METHODS = [
    "cfg_only",
    "cfg_cubic_z2",
    "cfg_cubic_z3",
    "apg_only",
    "apg_cubic_z2",
    "apg_cubic_z3",
]
LABELS = {
    "cfg_only": "CFG",
    "cfg_cubic_z2": "CFG + cubic z2",
    "cfg_cubic_z3": "CFG + cubic z3",
    "apg_only": "APG",
    "apg_cubic_z2": "APG + cubic z2",
    "apg_cubic_z3": "APG + cubic z3",
}
COLORS = {
    "cfg_only": "#64748b",
    "cfg_cubic_z2": "#0ea5e9",
    "cfg_cubic_z3": "#14b8a6",
    "apg_only": "#94a3b8",
    "apg_cubic_z2": "#2563eb",
    "apg_cubic_z3": "#0f766e",
}
METRICS = [
    ("fid", "FID ↓", 1.0, "min", ".3f"),
    ("precision", "Precision ↑", 1.0, "max", ".5f"),
    ("recall", "Recall ↑", 1.0, "max", ".5f"),
    ("inception_score", "IS ↑", 1.0, "max", ".2f"),
    ("fd_dinov2", "FD-DINOv2 ↓", 1.0, "min", ".3f"),
    ("saturation", "Saturation ↓*", 1.0, "min", ".5f"),
    ("contrast", "Contrast ↓*", 1.0, "min", ".5f"),
    ("hpsv2_1", "HPSv2.1 ↑", 1.0, "max", ".5f"),
]


def load_data() -> pd.DataFrame:
    rows = []
    for method in METHODS:
        base = json.loads((IMAGE_ROOT / method / "results.json").read_text())
        new = json.loads((HERE / "intermediate" / f"{method}.json").read_text())
        if base["n_images"] != 50_000 or new["n_images"] != 50_000:
            raise RuntimeError(f"{method}: all metrics must use exactly 50,000 images")
        rows.append(
            {
                "method": method,
                "label": LABELS[method],
                "n_images": 50_000,
                "fid": base["fid"],
                "precision": base["precision"],
                "recall": base["recall"],
                "inception_score": base["inception_score"],
                "inception_score_std": base["inception_score_std"],
                "fd_dinov2": new["fd_dinov2"],
                "saturation": base["saturation"],
                "contrast": base["contrast"],
                "hpsv2_1": new["hpsv2_1"]["mean"],
                "hpsv2_1_std": new["hpsv2_1"]["std"],
                "hpsv2_1_sem": new["hpsv2_1"]["sem"],
            }
        )
    return pd.DataFrame(rows)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "figure.facecolor": "white",
        }
    )


def plot_dashboard(data: pd.DataFrame) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(15, 19))
    for ax, (metric, title, scale, direction, number_format) in zip(axes.flat, METRICS):
        values = data[metric].to_numpy() * scale
        y = np.arange(len(data))
        bars = ax.barh(y, values, color=[COLORS[m] for m in data["method"]], alpha=0.92)
        ax.set_yticks(y, data["label"])
        ax.invert_yaxis()
        ax.set_title(title)
        span = values.max() - values.min()
        pad = max(span * 0.55, max(abs(values.mean()) * 0.012, 1e-5))
        ax.set_xlim(values.min() - pad * 0.25, values.max() + pad)
        labels = [format(value, number_format) for value in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        ax.axhline(2.5, color="#cbd5e1", linewidth=1.4)
        best = values.argmin() if direction == "min" else values.argmax()
        bars[best].set_edgecolor("#111827")
        bars[best].set_linewidth(2.0)
    fig.suptitle("DiT-XL/2 generated-50k: method performance", fontsize=18, fontweight="bold")
    fig.tight_layout(rect=(0, 0.035, 1, 0.97), h_pad=2.0)
    fig.text(
        0.5,
        0.002,
        "50,000 images per method. Black outline = best of six. "
        "*Saturation and contrast are descriptive artifact proxies, not universal quality scores.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.savefig(HERE / "metrics_comparison.png", dpi=220, bbox_inches="tight")
    fig.savefig(HERE / "metrics_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(data: pd.DataFrame) -> None:
    raw = data.set_index("label")[[metric for metric, *_ in METRICS]].astype(float)
    desirable = raw.copy()
    for metric, _, _, direction, _ in METRICS:
        values = raw[metric]
        span = values.max() - values.min()
        score = (values - values.min()) / span if span else values * 0 + 0.5
        desirable[metric] = 1 - score if direction == "min" else score

    fig, ax = plt.subplots(figsize=(14, 6.5), constrained_layout=True)
    image = ax.imshow(desirable, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(METRICS)), [title for _, title, *_ in METRICS], rotation=25, ha="right")
    ax.set_yticks(range(len(raw)), raw.index)
    for row in range(len(raw)):
        for column, (metric, _, _, _, number_format) in enumerate(METRICS):
            value = raw.iloc[row][metric]
            color = "white" if desirable.iloc[row][metric] < 0.18 else "black"
            ax.text(column, row, format(value, number_format), ha="center", va="center", fontsize=8, color=color)
    ax.axhline(2.5, color="black", linewidth=1.5)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Within-table desirability (green = better)")
    ax.set_title("Direction-aware comparison with raw metric values", fontsize=15)
    fig.savefig(HERE / "metrics_directional_heatmap.png", dpi=220, bbox_inches="tight")
    fig.savefig(HERE / "metrics_directional_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def create_table(data: pd.DataFrame) -> None:
    display_columns = ["Method"] + [title for _, title, *_ in METRICS]
    cells: list[list[str]] = []
    best_indices = {}
    for metric, _, _, direction, _ in METRICS:
        best_indices[metric] = data[metric].idxmin() if direction == "min" else data[metric].idxmax()
    for index, row in data.iterrows():
        values = [row["label"]]
        for metric, _, _, _, number_format in METRICS:
            text = format(row[metric], number_format)
            if metric == "inception_score":
                text += f" ± {row['inception_score_std']:.2f}"
            values.append(text)
        cells.append(values)

    fig, ax = plt.subplots(figsize=(18, 4.4))
    ax.axis("off")
    table = ax.table(cellText=cells, colLabels=display_columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.65)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="white", weight="bold")
        elif row in (1, 4):
            cell.set_facecolor("#f1f5f9")
        else:
            cell.set_facecolor("#ffffff")
    for column, (metric, *_rest) in enumerate(METRICS, start=1):
        best_row = int(best_indices[metric]) + 1
        table[(best_row, column)].set_text_props(weight="bold")
        table[(best_row, column)].set_facecolor("#dcfce7")
    ax.set_title("DiT-XL/2 method performance (50,000 images per method)", fontsize=15, weight="bold", pad=18)
    fig.text(
        0.5,
        0.025,
        "Bold/green = best of six. IS is mean ± std over 10 splits. "
        "*Saturation and contrast are descriptive proxies.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.savefig(HERE / "metrics_table.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(HERE / "metrics_table.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    markdown = [
        "# DiT-XL/2 method performance",
        "",
        "각 method의 50,000장 전체를 사용했다. IS는 10개 split의 평균 ± 표준편차이다.",
        "HPSv2.1 prompt는 `a photo of a {ImageNet class_name}`이다.",
        "",
        "| " + " | ".join(display_columns) + " |",
        "|" + "|".join(["---"] + ["---:"] * len(METRICS)) + "|",
    ]
    for index, row in data.iterrows():
        values = [row["label"]]
        for metric, _, _, _, number_format in METRICS:
            text = format(row[metric], number_format)
            if metric == "inception_score":
                text += f" ± {row['inception_score_std']:.2f}"
            if index == best_indices[metric]:
                text = f"**{text}**"
            values.append(text)
        markdown.append("| " + " | ".join(values) + " |")
    markdown.extend(
        [
            "",
            "굵은 값은 6개 method 중 최적값이다. Saturation과 contrast의 화살표는 "
            "artifact proxy로서의 관례적 방향이며 보편적 perceptual quality 판정은 아니다.",
            "",
            "## Protocol",
            "",
            "- FID/IS: StyleGAN3 InceptionV3; official EDM2 ImageNet-512 reference.",
            "- Precision/recall: Kynkäänniemi et al. (2019), Inception features, k=3.",
            "- FD-DINOv2: DINOv2 ViT-L/14 CLS, official EDM2 ImageNet-512 reference.",
            "- Saturation: mean HSV saturation. Contrast: mean per-image RMS BT.601 grayscale contrast.",
            "- HPSv2.1: mean cosine score over class-conditioned prompts; mean/std/SEM/quantiles are in `intermediate/*.json`.",
        ]
    )
    (HERE / "README.md").write_text("\n".join(markdown) + "\n")

    latex_headers = ["Method"] + [
        title.replace("↑", r"$\uparrow$").replace("↓", r"$\downarrow$").replace("*", r"$^*$")
        for _, title, *_ in METRICS
    ]
    latex = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        " & ".join(latex_headers) + r" \\",
        r"\midrule",
    ]
    for index, row in data.iterrows():
        values = [row["label"]]
        for metric, _, _, _, number_format in METRICS:
            text = format(row[metric], number_format)
            if metric == "inception_score":
                text += rf" $\pm$ {row['inception_score_std']:.2f}"
            if index == best_indices[metric]:
                text = rf"\textbf{{{text}}}"
            values.append(text)
        latex.append(" & ".join(values) + r" \\")
        if index == 2:
            latex.append(r"\midrule")
    latex.extend([r"\bottomrule", r"\end{tabular}"])
    (HERE / "metrics_table.tex").write_text("\n".join(latex) + "\n")


def write_metadata(data: pd.DataFrame) -> None:
    protocols = {}
    for method in METHODS:
        protocols[method] = {
            "base_metrics": json.loads((IMAGE_ROOT / method / "results.json").read_text())["protocol"],
            "hps_fd_dino": json.loads((HERE / "intermediate" / f"{method}.json").read_text())["protocol"],
        }
    metadata = {
        "methods": METHODS,
        "n_images_per_method": 50_000,
        "total_generated_images_evaluated": 300_000,
        "metric_directions": {metric: direction for metric, _, _, direction, _ in METRICS},
        "protocols": protocols,
    }
    (HERE / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    style()
    data = load_data()
    data.to_csv(HERE / "metrics.csv", index=False, float_format="%.10g")
    plot_dashboard(data)
    plot_heatmap(data)
    create_table(data)
    write_metadata(data)
    print(data.to_string(index=False))
    print(f"Saved report to {HERE}")


if __name__ == "__main__":
    main()
