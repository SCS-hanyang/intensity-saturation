"""Compare the two methods at equal recall: x-axis = recall, y = precision / ECA@10 / saturation, one curve per
method, each point labelled with its CFG weight.  Also interpolates the cubic curve at each cfg_only recall and
writes the matched deltas to recall_matched_table.md."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/path/to/workspace/Linear_CFG/cfg_weight_sweep")
from common import EVAL_RUNS, run_dir

OUT = Path('/path/to/workspace/cfg_weight_sweep/plot_recall_matched.py').parent
SERIES = {"cfg_only": ("CFG only", "#2a78d6", "o"), "cfg_cubic_z2": ("CFG + cubic z2", "#eb6834", "s")}
METRICS = [("precision", "Precision (k=3)", "higher is better"), ("eca10", "ECA@10", "lower is better"),
           ("saturation", "Saturation", "")]
data = {m: {} for m in SERIES}
for method, w in EVAL_RUNS:
    f = run_dir(method, w) / "metrics_20k.json"
    if f.exists(): data[method][w] = json.loads(f.read_text())

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ae",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "grid.color": "#e8e7e3", "grid.linewidth": 0.6,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})

def curve(method, key):
    ws = sorted(data[method]); r = np.array([data[method][w]["recall"] for w in ws]); y = np.array([data[method][w][key] for w in ws])
    return np.array(ws), r, y

def draw(ax, key, label, note):
    for method, (name, color, marker) in SERIES.items():
        ws, r, y = curve(method, key)
        ax.plot(r, y, color=color, lw=1.6, marker=marker, ms=6, mec="#fcfcfb", mew=0.8, label=name, zorder=3)
        for w, xi, yi in zip(ws, r, y):   # weight labels: cfg_only above, cubic below the marker
            ax.annotate(f"{w:g}", (xi, yi), xytext=(0, 7 if method == "cfg_only" else -11), textcoords="offset points",
                        ha="center", fontsize=7, color=color)
    ax.set_xlabel("Recall (k=3)"); ax.set_ylabel(label + (f"  ({note})" if note else "")); ax.grid(True, axis="y", zorder=0)
    ax.invert_xaxis()  # left = high recall (low w), right = low recall (high w), so w still increases left to right
    ax.margins(x=0.06, y=0.12)

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5))
for ax, (key, label, note) in zip(axes, METRICS): draw(ax, key, label, note)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 0.995))
fig.suptitle("At equal recall: CFG only vs CFG + cubic z2 (EDM2-S ImageNet-512, 20k/run; point labels = CFG weight w)",
             x=0.01, ha="left", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / "recall_matched_all.png", dpi=160); plt.close(fig)
for key, label, note in METRICS:
    fig, ax = plt.subplots(figsize=(7.5, 4.8)); draw(ax, key, label, note); ax.legend(frameon=False)
    ax.set_title(f"{label} at equal recall (point labels = CFG weight w)", fontsize=10.5, loc="left")
    fig.tight_layout(); fig.savefig(OUT / f"recall_matched_{key}.png", dpi=160); plt.close(fig)

# Matched table: interpolate the cubic curve (piecewise linear in recall) at each cfg_only recall.
wc, rc, _ = curve("cfg_cubic_z2", "precision"); order = np.argsort(rc)
rows = ["| cfg_only w | recall | cubic w (interp.) | precision only / cubic (delta) | ECA@10 only / cubic (delta) | saturation only / cubic (delta) |",
        "|---:|---:|---:|---|---|---|"]
for w in sorted(data["cfg_only"]):
    r0 = data["cfg_only"][w]["recall"]
    if not (rc.min() <= r0 <= rc.max()): rows.append(f"| {w:g} | {r0:.4f} | outside cubic range | | | |"); continue
    w_eq = np.interp(r0, rc[order], wc[order]); cells = []
    for key, _, _ in METRICS:
        _, _, yc = curve("cfg_cubic_z2", key); y_eq = np.interp(r0, rc[order], yc[order]); y0 = data["cfg_only"][w][key]
        cells.append(f"{y0:.4f} / {y_eq:.4f} ({y_eq - y0:+.4f})")
    rows.append(f"| {w:g} | {r0:.4f} | {w_eq:.2f} | " + " | ".join(cells) + " |")
(OUT / "recall_matched_table.md").write_text("\n".join(rows) + "\n"); print("\n".join(rows))
