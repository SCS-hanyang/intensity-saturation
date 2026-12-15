#!/usr/bin/env python3
"""Side-by-side table: full analytic ODE prediction versus the Gaussian-sample baseline.

Reads the two CSVs written by compute_w1_full_ode_saturation_precision_recall.py and
compute_w1_gaussian_sample_baseline_precision_recall.py and writes CSV / LaTeX / Markdown / PNG+PDF.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/tables/source/make_ode_vs_gaussian_baseline_comparison.py').parent.parent
ODE = "w1_full_ode_saturation_precision_recall_50classes"
BASE = "w1_gaussian_sample_baseline_precision_recall_50classes"
STEM = "w1_saturation_precision_recall_ode_vs_gaussian_baseline_50classes"
COHORT_ORDER = ["all", "coverage_ge05", "coverage_ge10", "coverage_ge20", "coverage_ge50"]
METRICS = [("pooled_precision", "Pooled P"), ("pooled_recall", "Pooled R"),
           ("sample_mean_precision", "Sample-mean P"), ("sample_mean_recall", "Sample-mean R")]
fmt = lambda v: f"{v:.3f}"


def main():
    ode = pd.read_csv(OUT / f"{ODE}.csv")
    base = pd.read_csv(OUT / f"{BASE}.csv")
    keys = ["cohort", "cohort_label", "coverage_threshold", "composition", "composition_label", "n_samples"]
    for k in keys:
        assert (ode[k].fillna(-1) == base[k].fillna(-1)).all()
    merged = ode[keys].copy()
    for m, _ in METRICS:
        merged[f"ode_{m}"], merged[f"gaussian_{m}"] = ode[m], base[m]
    merged.to_csv(OUT / f"{STEM}.csv", index=False)

    # Markdown
    lines = ["# w=1 intensity-saturation precision / recall: full analytic ODE vs Gaussian-sample baseline (50 classes)", "",
             "Each cell is ODE / baseline. Definitions as in the two source tables (alpha = 0.95, one colour: min(W,B)/max(W,B) < 5%).", "",
             "| Cohort | Group | N | " + " | ".join(l for _, l in METRICS) + " |", "|---|---|---:|" + "---:|" * len(METRICS)]
    for r in merged.itertuples():
        cells = [f"{fmt(getattr(r, f'ode_{m}'))} / {fmt(getattr(r, f'gaussian_{m}'))}" for m, _ in METRICS]
        lines.append(f"| {r.cohort_label} | {r.composition_label} | {r.n_samples:,} | " + " | ".join(cells) + " |")
    (OUT / f"{STEM}.md").write_text("\n".join(lines) + "\n")

    # LaTeX: metric groups, each with ODE and Gaussian columns
    tex = [r"\begin{tabular}{llr" + "rr" * len(METRICS) + "}", r"\toprule",
           r"Cohort & Group & $N$ & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{l}}}" for _, l in METRICS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(METRICS))),
           r" & & & " + " & ".join("ODE & Gauss." for _ in METRICS) + r" \\", r"\midrule"]
    for ci, cohort in enumerate(COHORT_ORDER):
        sub = merged[merged.cohort == cohort]
        for i, r in enumerate(sub.itertuples()):
            label = r.cohort_label.replace("≥", r"$\geq$").replace("%", r"\%")
            first = rf"\multirow{{{len(sub)}}}{{*}}{{{label}}}" if i == 0 else ""
            vals = " & ".join(f"{fmt(getattr(r, f'ode_{m}'))} & {fmt(getattr(r, f'gaussian_{m}'))}" for m, _ in METRICS)
            tex.append(f"{first} & {r.composition_label} & {r.n_samples:,} & {vals} \\\\")
        if ci < len(COHORT_ORDER) - 1:
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"{STEM}.tex").write_text("\n".join(tex) + "\n")

    # Table figure
    col_labels = ["Cohort", "Group", "N"] + [c for _ in METRICS for c in ("ODE", "Gauss.")]
    cells = []
    for cohort in COHORT_ORDER:
        sub = merged[merged.cohort == cohort]
        for i, r in enumerate(sub.itertuples()):
            row = [r.cohort_label if i == 0 else "", r.composition_label, f"{r.n_samples:,}"]
            for m, _ in METRICS:
                row += [fmt(getattr(r, f"ode_{m}")), fmt(getattr(r, f"gaussian_{m}"))]
            cells.append(row)
    fs = 9.0
    fig, ax = plt.subplots(figsize=(12.5, 0.30 * (len(cells) + 4.5)))
    ax.axis("off")
    widths = [0.13, 0.11, 0.085] + [0.083] * (2 * len(METRICS))
    table = ax.table(cellText=cells, colLabels=col_labels, colWidths=widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(fs)
    table.scale(1, 1.45)
    for (r, c), cl in table.get_celld().items():
        cl.set_edgecolor("0.75")
        cl.set_linewidth(0.6)
        if r == 0:
            cl.set_text_props(weight="bold")
            cl.set_facecolor("0.92")
        elif c >= 3 and (c - 3) % 2 == 0:
            cl.set_facecolor("#EAF2FB")
        if r > 0 and c in (0, 1):
            cl._loc = "left"
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    for i, (_, label) in enumerate(METRICS):
        left = table[0, 3 + 2 * i].get_window_extent(renderer)
        right = table[0, 4 + 2 * i].get_window_extent(renderer)
        x0, y = inv.transform((left.x0, left.y1))
        x1 = inv.transform((right.x1, right.y1))[0]
        ax.text((x0 + x1) / 2, y + 0.012, label, ha="center", va="bottom", fontsize=fs + 1, weight="bold", transform=ax.transAxes)
        ax.plot([x0 + 0.004, x1 - 0.004], [y + 0.008, y + 0.008], color="0.3", lw=0.8, transform=ax.transAxes, clip_on=False)
    ax.text(0.5, 1.09, "w=1 intensity-saturation mask: full analytic ODE prediction vs Gaussian-sample baseline (50 classes, α = 0.95)",
            ha="center", va="bottom", fontsize=fs + 2, weight="bold", transform=ax.transAxes)
    ax.text(0.0, -0.02,
            "ODE: μ + U diag(√(λ/(λ+σ_max²))) Uᵀ(σ_max z − μ) from the initial noise z.  Gauss.: one independent draw μ + U diag(√λ) ε, ε ~ N(0, I), "
            "per initial noise.  Saturation: all RGB |value| > 0.95; cohorts by actual saturated coverage; one colour: min(W,B)/max(W,B) < 5%, "
            "coexistence: ≥ 5%; W=B=0 samples only in 'All'.  Pooled: Σ intersection / Σ predicted (P) or Σ actual (R).  Sample-mean: mean of "
            "per-sample ratios, zero-denominator samples excluded.",
            ha="left", va="top", fontsize=fs - 2, transform=ax.transAxes, wrap=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{STEM}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(merged.to_string(index=False))


if __name__ == "__main__":
    main()
