"""Generate app11 figures from the accompanying complete 28-run metrics snapshot.
Run: python /path/to/app11/source/plot_metrics.py
Requires matplotlib. Outputs PNG and vector PDF figures in app11.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app11/source/plot_metrics.py').parent
OUT = SOURCE.parent
SERIES = {"cfg_only": ("CFG", "#2a78d6", "o"),
          "cfg_cubic_z2": ("CFG + Ours", "#eb6834", "s")}
METRICS = [("precision", "Precision (higher is better)"), ("recall", "Recall (higher is better)"),
           ("eca10", "ECA@10 (lower is better)"), ("saturation", "HSV saturation (lower is better)")]
records = json.loads((SOURCE / "metrics_20k.json").read_text())

plt.rcParams.update({"font.size": 10, "axes.labelsize": 15, "legend.fontsize": 15,
                     "axes.spines.top": True, "axes.spines.right": True,
                     "axes.edgecolor": "#b5b4ae", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "grid.color": "#e8e7e3", "grid.linewidth": 0.6, "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})

for key, label in METRICS:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for method, (name, color, marker) in SERIES.items():
        rows = sorted((r for r in records if r["method"] == method), key=lambda r: r["weight"])
        ax.plot([r["weight"] for r in rows], [r[key] for r in rows],
                color=color, lw=1.6, marker=marker, ms=6, mec="#fcfcfb",
                mew=0.8, label=name, zorder=3)
    ax.set_xlabel("CFG weight")
    ax.set_ylabel(label)
    ax.grid(True, axis="y", zorder=0)
    ticks = sorted({r["weight"] for r in records})
    ax.set_xticks(ticks, labels=[f"{w:g}" for w in ticks])
    ax.tick_params(axis="x", labelsize=8, rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.margins(x=0.12)
    if key == "eca10":
        ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{key}_vs_weight.{ext}", dpi=160, transparent=False)
    plt.close(fig)
print(f"Saved four figures (PNG and PDF) from {len(records)} runs to {OUT}")
