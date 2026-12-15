"""Generate additional app11 metrics, reusing completed app17 HPS evaluations.
Run: python /path/to/app11/source/plot_additional_metrics.py
Requires matplotlib. Outputs PNG and vector PDF figures in app11.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app11/source/plot_additional_metrics.py').parent
OUT = SOURCE.parent
SERIES = {"cfg_only": ("CFG", "#2a78d6", "o"),
          "cfg_cubic_z2": ("CFG + Ours", "#eb6834", "s")}
METRICS = [("fd_dinov2", "FD DINOv2 (lower is better)"),
           ("hpsv2_1", "HPSv2.1 (higher is better)")]
records = json.loads((SOURCE / "metrics_20k.json").read_text())
import csv
missing = []
provenance = []
for r in records:
    candidates = [OUT.parent / "app17/results" / r["run"] / "hps.json",
                  OUT / "results" / r["run"] / "hps.json"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        missing.append(r["run"])
        continue
    h = json.loads(path.read_text())
    assert h["run"] == r["run"] and h["n"] == r["n_images"] == 20000
    r["hpsv2_1"] = h["hpsv2_1"]
    provenance.append(dict(run=r["run"], source=str(path.relative_to(OUT.parent)),
                           checkpoint_sha256=h["checkpoint_sha256"],
                           prompts_sha256=h["prompts_sha256"], indices_sha256=h["indices_sha256"]))
if missing:
    METRICS = METRICS[:1]
    print("Awaiting HPS:", missing)
else:
    for key in ("checkpoint_sha256", "prompts_sha256", "indices_sha256"):
        assert len({r[key] for r in provenance}) == 1
    (SOURCE / "metrics_with_hps_20k.json").write_text(json.dumps(records, indent=2) + "\n")
    (SOURCE / "hps_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
for key, _ in METRICS:
    with (OUT / f"{key}_vs_weight.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "weight", "run", "n_images", key])
        writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in records)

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
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{key}_vs_weight.{ext}", dpi=160, transparent=False)
    plt.close(fig)
print(f"Saved {len(METRICS)} figures (PNG and PDF) from {len(records)} runs to {OUT}")
