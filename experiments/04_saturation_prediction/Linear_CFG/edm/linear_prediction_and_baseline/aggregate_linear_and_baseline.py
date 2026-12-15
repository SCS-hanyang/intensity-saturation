#!/usr/bin/env python3
"""Aggregate per-class raw counts into tables, markdown, and the comparison figure.

Metrics are sample-macro: mean over samples of per-sample precision
(intersection / predicted) and recall (intersection / actual); samples with a zero
denominator are excluded separately for each metric.  Pixel-pooled values and IoU
are stored in the CSV for reference.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ALPHA, COHORT_SPECS, DEFAULT_RESULTS_ROOT, MAIN_COHORTS, METHOD_SPECS, N_PIXELS

LABELS = {spec["method_id"]: spec["label"] for spec in METHOD_SPECS}
COLORS = {
    "full_probability_ode": "#1f77b4",
    "baseline_gaussian_abs": "#d62728",
    "baseline_gaussian_white": "#ff9896",
}
METRICS = ("precision", "recall", "iou")
# Methods shown in the markdown table and figures (all methods stay in the CSVs).
REPORT_METHODS = ("full_probability_ode", "baseline_gaussian_abs")


def cohort_mask(actual: np.ndarray, coverage: float | None) -> np.ndarray:
    if coverage is None:
        return np.ones(actual.shape, dtype=bool)
    return actual >= math.ceil(coverage * N_PIXELS)


def load_raw(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as src:
        data = {key: src[key] for key in src.files}
    n = len(data["seeds"])
    for key in ("predicted_count", "intersection_count", "union_count"):
        if data[key].shape != (len(data["method_ids"]), n):
            raise ValueError(f"{path}: bad shape for {key}")
    if not (data["intersection_count"] <= data["predicted_count"]).all():
        raise ValueError(f"{path}: intersection exceeds predicted")
    if not (data["intersection_count"] <= data["actual_count"][None]).all():
        raise ValueError(f"{path}: intersection exceeds actual")
    return data


def per_sample_rows(paths: list[Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a per-class/cohort/method table plus pooled per-sample arrays."""
    rows: list[dict[str, Any]] = []
    pooled: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}
    for path in paths:
        data = load_raw(path)
        class_idx = int(data["class_idx"])
        actual = data["actual_count"].astype(np.int64)
        method_ids = [str(m) for m in data["method_ids"]]
        for cohort_id, coverage, _ in COHORT_SPECS:
            selected = cohort_mask(actual, coverage)
            for m_index, method_id in enumerate(method_ids):
                pred = data["predicted_count"][m_index].astype(np.int64)[selected]
                inter = data["intersection_count"][m_index].astype(np.int64)[selected]
                union = data["union_count"][m_index].astype(np.int64)[selected]
                act = actual[selected]
                store = pooled.setdefault((cohort_id, method_id), {"precision": [], "recall": [], "iou": []})
                store["precision"].append(inter[pred > 0] / pred[pred > 0])
                store["recall"].append(inter[act > 0] / act[act > 0])
                store["iou"].append(inter[union > 0] / union[union > 0])
                rows.append({
                    "class_idx": class_idx,
                    "cohort": cohort_id,
                    "method_id": method_id,
                    "n_samples": int(selected.sum()),
                    "sample_macro_precision": float(np.mean(inter[pred > 0] / pred[pred > 0])) if (pred > 0).any() else np.nan,
                    "sample_macro_precision_n": int((pred > 0).sum()),
                    "sample_macro_recall": float(np.mean(inter[act > 0] / act[act > 0])) if (act > 0).any() else np.nan,
                    "sample_macro_recall_n": int((act > 0).sum()),
                    "sample_macro_iou": float(np.mean(inter[union > 0] / union[union > 0])) if (union > 0).any() else np.nan,
                    "sample_macro_iou_n": int((union > 0).sum()),
                    "pooled_precision": inter.sum() / pred.sum() if pred.sum() > 0 else np.nan,
                    "pooled_recall": inter.sum() / act.sum() if act.sum() > 0 else np.nan,
                    "pooled_iou": inter.sum() / union.sum() if union.sum() > 0 else np.nan,
                    "mean_actual_coverage": float(act.mean() / N_PIXELS) if len(act) else np.nan,
                    "mean_predicted_coverage": float(pred.mean() / N_PIXELS) if len(pred) else np.nan,
                })
    return pd.DataFrame(rows), pooled


def overall_rows(per_class: pd.DataFrame, pooled: dict) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cohort_id, _, cohort_label in COHORT_SPECS:
        for spec in METHOD_SPECS:
            method_id = spec["method_id"]
            group = per_class[(per_class.cohort == cohort_id) & (per_class.method_id == method_id)]
            store = pooled[(cohort_id, method_id)]
            row: dict[str, Any] = {
                "cohort": cohort_id,
                "cohort_label": cohort_label,
                "method_id": method_id,
                "label": spec["label"],
                "n_classes": int(group.class_idx.nunique()),
                "n_samples": int(group.n_samples.sum()),
            }
            for metric in METRICS:
                values = np.concatenate(store[metric]) if store[metric] else np.empty(0)
                row[f"sample_macro_{metric}"] = float(values.mean()) if len(values) else np.nan
                row[f"sample_macro_{metric}_n"] = int(len(values))
                # 95% normal CI over samples (samples treated as independent).
                row[f"sample_macro_{metric}_se"] = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else np.nan
                class_values = group[f"sample_macro_{metric}"].dropna()
                row[f"class_macro_{metric}"] = float(class_values.mean()) if len(class_values) else np.nan
                row[f"class_macro_{metric}_std"] = float(class_values.std(ddof=1)) if len(class_values) > 1 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def write_markdown(overall: pd.DataFrame, path: Path, n_classes: int) -> None:
    lines = [
        f"# Linear prediction vs. Gaussian baseline: RIS precision / recall (alpha={ALPHA:.2f})",
        "",
        f"Classes: {n_classes} classes with CFG weights w1, w2, w2.5, w3, w3.5; evaluated on the w1 samples.",
        "Actual mask: |R|,|G|,|B| > alpha on the trained-model sample.",
        "Full analytic ODE: linear-Gaussian prediction from the paired initial noise.",
        "Gaussian baseline: one independent draw from N(mean, covariance) per sample;",
        "`|RGB| >= alpha` uses the same absolute definition as the actual mask, `RGB >= alpha` uses white only.",
        "Metrics are sample-macro means (mean of per-sample ratios); samples with a zero denominator are",
        "excluded separately for precision and recall. `+-` is the standard error over samples.",
        "",
        "| Cohort | Method | N samples | Precision | Recall | IoU |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in overall[overall.method_id.isin(REPORT_METHODS)].iterrows():
        lines.append(
            f"| {row.cohort_label} | {row.label} | {row.n_samples:,} | "
            f"{row.sample_macro_precision:.4f} +- {row.sample_macro_precision_se:.4f} (n={row.sample_macro_precision_n:,}) | "
            f"{row.sample_macro_recall:.4f} +- {row.sample_macro_recall_se:.4f} (n={row.sample_macro_recall_n:,}) | "
            f"{row.sample_macro_iou:.4f} |"
        )
    lines += ["", "## Class-macro (mean +- std over classes of per-class sample means)", "",
              "| Cohort | Method | Precision | Recall |", "|---|---|---:|---:|"]
    for _, row in overall[overall.method_id.isin(REPORT_METHODS)].iterrows():
        lines.append(
            f"| {row.cohort_label} | {row.label} | {row.class_macro_precision:.4f} +- {row.class_macro_precision_std:.4f} | "
            f"{row.class_macro_recall:.4f} +- {row.class_macro_recall_std:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def figure(overall: pd.DataFrame, figures_root: Path, cohorts: tuple[str, ...], stem: str, n_classes: int) -> None:
    metrics = ("precision", "recall")
    fig, axes = plt.subplots(len(cohorts), len(metrics), figsize=(11, 2.0 * len(cohorts) + 1.0), squeeze=False)
    method_ids = [spec["method_id"] for spec in METHOD_SPECS if spec["method_id"] in REPORT_METHODS]
    for r, cohort_id in enumerate(cohorts):
        subset = overall[overall.cohort == cohort_id].set_index("method_id")
        cohort_label = subset.cohort_label.iloc[0]
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            values = [subset.loc[m, f"sample_macro_{metric}"] for m in method_ids]
            errors = [subset.loc[m, f"sample_macro_{metric}_se"] for m in method_ids]
            y = np.arange(len(method_ids))[::-1]
            ax.barh(y, values, xerr=errors, color=[COLORS[m] for m in method_ids], height=0.65, error_kw={"lw": 0.8})
            for yi, v in zip(y, values):
                ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8)
            ax.set_yticks(y)
            ax.set_yticklabels([LABELS[m] for m in method_ids] if c == 0 else [""] * len(method_ids), fontsize=8)
            ax.set_xlim(0, 1.0)
            ax.set_title(f"{cohort_label}\n{metric.capitalize()}  (N={int(subset.loc[method_ids[0], 'n_samples']):,})", fontsize=9)
            ax.grid(axis="x", alpha=0.3)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
    fig.suptitle(
        f"RIS-mask overlap at alpha={ALPHA:.2f} | mean of per-sample metrics | {n_classes} classes (w1 samples)\n"
        "Linear analytic ODE from paired initial noise vs. independent Gaussian draw baseline",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(figures_root / f"{stem}.{ext}", dpi=200)
    plt.close(fig)


def classwise_figure(per_class: pd.DataFrame, figures_root: Path) -> None:
    method_ids = [spec["method_id"] for spec in METHOD_SPECS if spec["method_id"] in REPORT_METHODS]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    for r, cohort_id in enumerate(MAIN_COHORTS):
        for c, metric in enumerate(("precision", "recall")):
            ax = axes[r, c]
            for m in method_ids:
                sub = per_class[(per_class.cohort == cohort_id) & (per_class.method_id == m)].sort_values("class_idx")
                ax.plot(range(len(sub)), sub[f"sample_macro_{metric}"], "o-", ms=3, lw=1, color=COLORS[m], label=LABELS[m])
            ax.set_title(f"{dict((c[0], c[2]) for c in COHORT_SPECS)[cohort_id]} | {metric}", fontsize=9)
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            if r == 1:
                sub = per_class[(per_class.cohort == cohort_id) & (per_class.method_id == method_ids[0])].sort_values("class_idx")
                ax.set_xticks(range(len(sub)))
                ax.set_xticklabels(sub.class_idx.astype(str), rotation=90, fontsize=6)
                ax.set_xlabel("class index")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Per-class sample-macro precision / recall at alpha={ALPHA:.2f}", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(figures_root / f"classwise_precision_recall_alpha095.{ext}", dpi=200)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--expected-classes", type=int, default=50)
    args = parser.parse_args()
    root = args.results_root.resolve()
    paths = sorted((root / "raw").glob("class_*.npz"))
    if len(paths) != args.expected_classes:
        raise RuntimeError(f"expected {args.expected_classes} raw files, found {len(paths)}")
    per_class, pooled = per_sample_rows(paths)
    overall = overall_rows(per_class, pooled)
    tables = root / "tables"
    figures = root / "figures"
    tables.mkdir(exist_ok=True)
    figures.mkdir(exist_ok=True)
    per_class.to_csv(tables / "per_class_metrics.csv", index=False)
    overall.to_csv(tables / "overall_metrics.csv", index=False)
    write_markdown(overall, root / "precision_recall_sample_macro_alpha095.md", len(paths))
    figure(overall, figures, MAIN_COHORTS, "linear_vs_baseline_precision_recall_alpha095", len(paths))
    figure(overall, figures, tuple(c[0] for c in COHORT_SPECS), "linear_vs_baseline_precision_recall_alpha095_all_cohorts", len(paths))
    classwise_figure(per_class, figures)
    print(overall[["cohort", "label", "n_samples", "sample_macro_precision", "sample_macro_recall"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
