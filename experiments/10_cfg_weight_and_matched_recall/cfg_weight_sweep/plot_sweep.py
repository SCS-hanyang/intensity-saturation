"""Plot the six metrics against CFG weight, cfg_only vs cfg_cubic_z2 on one axis per metric.
Re-run any time: it reads whatever metrics_20k.json files exist under /path/to/outputs/cfg_weight_sweep_20k."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/path/to/workspace/Linear_CFG/cfg_weight_sweep")
from common import EVAL_RUNS, run_dir

OUT = Path('/path/to/workspace/cfg_weight_sweep/plot_sweep.py').parent
SERIES = {"cfg_only": ("CFG only", "#2a78d6", "o"), "cfg_cubic_z2": ("CFG + cubic z2", "#eb6834", "s")}
METRICS = [("fid", "FID (lower is better)"), ("precision", "Precision (k=3)"), ("recall", "Recall (k=3)"),
           ("fd_dinov2", "FD DINOv2 (lower is better)"), ("eca10", "ECA@10 (lower is better)"), ("saturation", "Saturation")]
data = {m: {} for m in SERIES}
for method, w in EVAL_RUNS:
    f = run_dir(method, w) / "metrics_20k.json"
    if f.exists(): data[method][w] = json.loads(f.read_text())
n_done = sum(len(v) for v in data.values())

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b5b4ae", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "grid.color": "#e8e7e3", "grid.linewidth": 0.6, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})

def draw(ax, key, label):
    ends = []
    for method, (name, color, marker) in SERIES.items():
        ws = sorted(data[method]); ys = [data[method][w][key] for w in ws]
        if not ws: continue
        ax.plot(ws, ys, color=color, lw=1.6, marker=marker, ms=6, mec="#fcfcfb", mew=0.8, label=name, zorder=3)
        ends.append((ws[-1], ys[-1], name))
    # Direct labels at the line ends; push them apart vertically when the curves converge.
    lo, hi = ax.get_ylim(); offsets = {n: 0 for _, _, n in ends}
    if len(ends) == 2 and abs(ends[0][1] - ends[1][1]) < 0.06 * (hi - lo):
        top = max(ends, key=lambda e: e[1])[2]
        offsets = {n: (7 if n == top else -7) for _, _, n in ends}
    for x, y, name in ends:
        ax.annotate(name, (x, y), xytext=(6, offsets[name]), textcoords="offset points", va="center", fontsize=8.5, color="#0b0b0b")
    ax.set_xlabel("CFG weight w"); ax.set_ylabel(label); ax.grid(True, axis="y", zorder=0)
    ticks = sorted({w for m in data for w in data[m]})
    ax.set_xticks(ticks, labels=[f"{w:g}" for w in ticks], minor=False)
    ax.tick_params(axis="x", labelsize=8, rotation=45)
    plt.setp(ax.get_xticklabels(), ha="right")
    ax.margins(x=0.12)

for key, label in METRICS:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    draw(ax, key, label); ax.legend(frameon=False, loc="best")
    ax.set_title(f"{label} vs CFG weight, EDM2-S ImageNet-512, 20k images/run", fontsize=10.5, loc="left")
    fig.tight_layout(); fig.savefig(OUT / f"{key}_vs_weight.png", dpi=160); plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
for ax, (key, label) in zip(axes.ravel(), METRICS): draw(ax, key, label)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.995))
fig.suptitle("CFG only vs CFG + cubic z2 across guidance weight (EDM2-S ImageNet-512, 20k images per run, same seeds)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT / "all_metrics_vs_weight.png", dpi=160); plt.close(fig)

# Table view alongside the figures.
rows = ["| w | method | FID | precision | recall | FD_DINOv2 | ECA@10 | saturation |", "|---|---|---:|---:|---:|---:|---:|---:|"]
for w in sorted({w for m in data for w in data[m]}):
    for method in SERIES:
        r = data[method].get(w)
        rows.append(f"| {w:g} | {method} | " + (" | ".join(f"{r[k]:.4f}" for k, _ in METRICS) if r else "pending | | | | | ") + " |")
(OUT / "metrics_table.md").write_text("\n".join(rows) + "\n")
print(f"{n_done} runs plotted ->", OUT)
