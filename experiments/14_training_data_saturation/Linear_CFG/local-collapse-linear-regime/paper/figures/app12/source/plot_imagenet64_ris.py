"""Two figures that add the ImageNet-1k training set (EDM ImageNet-64 preprocessing) as a reference bar or point
to existing generated-sample figures:

  ris_population_percent_with_imagenet : figure 4.4 (cfg_weight_signed_ris_balance_50classes_ratio5pct_strict_ris10pct_
      stacked_no_percentages_population_percent) with an "ImageNet" stacked bar left of w = 1. Bar heights are the
      percentage of all images whose saturated area is >= 10% and that are one sided / two sided; the top label is
      their sum.
  saturated_area_with_imagenet : app6 cfg_mechanism_saturated_area with an "ImageNet" position left of w = 1 carrying
      the training-set mean saturated area of the one-sided and two-sided cohorts (area x cohort indicator averaged
      over all images).

Generated-sample numbers are read from the CSVs copied from 4.4/source and app6/tmp/source/tables. ImageNet numbers
come from data/imagenet64/train_ris_summary.json (compute_imagenet64_ris.py). By default both references are shown:
the 50-class subset of the generated analysis (64,009 images) and all 1000 classes (1,281,167 images). Saturated
pixel = every channel > 0.95 or every channel < -0.95. --classes 50 / 1000 gives a single-reference variant.
"""
import argparse, csv, json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ap = argparse.ArgumentParser(); ap.add_argument("--output-dir", default=None)
ap.add_argument("--classes", choices=["both", "50", "1000"], default="both", help="ImageNet reference(s) to show: 50-class subset, all 1000 classes, or both (default)")
ARGS = ap.parse_args()
SRC = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app12/source/plot_imagenet64_ris.py').parent; D = SRC / "data" / "imagenet64"; OUT = Path(ARGS.output_dir) if ARGS.output_dir else SRC.parent; OUT.mkdir(parents=True, exist_ok=True)
summary = json.loads((D / "train_ris_summary.json").read_text())
REFS = [("1000", "ImageNet\n(1000 classes)"), ("50", "ImageNet\n(50 classes)")] if ARGS.classes == "both" else [(ARGS.classes, "ImageNet")]
IMS = [summary[f"classes_{c}"] for c, _ in REFS]; NREF = len(REFS)
ONE, TWO = "#4C78A8", "#E28E4B"
suffix = {"both": "", "50": "_50classes", "1000": "_1000classes"}[ARGS.classes]

# ---- Figure A: stacked population percent -------------------------------------------------------------------------
rows = sorted(csv.DictReader(open(D / "generated_ris_population_percent_4p4.csv")), key=lambda r: float(r["weight"]))
labels = [n for _, n in REFS] + [f"{float(r['weight']):g}" for r in rows]
one = [im["one_sided_population_percent"] for im in IMS] + [100 * int(r["one_sided_count"]) / int(r["total_generated_samples"]) for r in rows]
two = [im["two_sided_population_percent"] for im in IMS] + [100 * int(r["two_sided_count"]) / int(r["total_generated_samples"]) for r in rows]
tot = [a + b for a, b in zip(one, two)]
for r, t in zip(rows, tot[NREF:]): assert abs(t - float(r["plotted_population_percent"])) < 1e-6
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.labelsize": 13 * 1.1, "xtick.labelsize": 12 * 1.1,
                     "ytick.labelsize": 12 * 1.1, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, ax = plt.subplots(figsize=(10 + 1.2 * NREF, 6)); fig.subplots_adjust(left=.115, right=.975, bottom=.14, top=.88)
x = list(range(len(labels)))
ax.bar(x, one, width=.75, color=ONE, label="one sided"); ax.bar(x, two, bottom=one, width=.75, color=TWO, label="two sided")
for i, t in enumerate(tot):
    ax.annotate(f"{t:.2f}%", (i, t), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom", fontsize=13 * 1.1, fontweight="semibold", color="#172B40")
ax.axvline(NREF - .5, color="#9CA3AF", lw=.8, ls=(0, (4, 4)))
ax.set(ylim=(0, max(tot) * 1.12), xlim=(-.65, len(x) - .35), xlabel="CFG weight", ylabel="Percentage of saturated samples")
ax.set_xticks(x, labels); ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True)); ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
ax.set_axisbelow(True); ax.grid(axis="y", color="#E5E7EB", linewidth=.8); ax.tick_params(axis="both", length=0, pad=8)
for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#9CA3AF"); ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.04), ncol=2, frameon=False, fontsize=13)
for ext in ("png", "pdf"): fig.savefig(OUT / f"ris_population_percent_with_imagenet{suffix}.{ext}", dpi=250, facecolor="white")
plt.close(fig)
with open(OUT / f"ris_population_percent_with_imagenet{suffix}.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["source", "one_sided_percent", "two_sided_percent", "total_percent", "n_images"])
    for (c, _), im, a, b, t in zip(REFS, IMS, one, two, tot): w.writerow([f"ImageNet train (64x64, {c} classes)", f"{a:.4f}", f"{b:.4f}", f"{t:.4f}", im["n_images"]])
    for r, a, b, t in zip(rows, one[NREF:], two[NREF:], tot[NREF:]): w.writerow([f"CFG w={float(r['weight']):g}", f"{a:.4f}", f"{b:.4f}", f"{t:.4f}", r["total_generated_samples"]])

# ---- Figure B: mean saturated area, one-/two-sided cohorts ----------------------------------------------------------
area = list(csv.DictReader(open(D / "generated_saturated_area_app6.csv")))
W = sorted({float(r["weight"]) for r in area}); XIS = [-.15, .45] if NREF == 2 else [.4]; XSEP = .75
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 10, "ytick.labelsize": 10})
fig, ax = plt.subplots(figsize=(7.4 + 1.4 * (NREF - 1), 3.5), facecolor="white"); fig.subplots_adjust(left=.09, right=.98, bottom=.24, top=.95)
ax.set_axisbelow(True); ax.grid(axis="y", color="#E7E7E7", lw=.7)
ymax = 0
for group, name, color, marker, key in (("one_sided", "One-sided", ONE, "o", "mean_area_percent_one_sided"), ("two_sided", "Two-sided", TWO, "s", "mean_area_percent_two_sided")):
    ys = [float(next(r for r in area if r["group"] == group and float(r["weight"]) == w)["mean_area_percent"]) for w in W]
    ax.plot(W, ys, marker + "-", color=color, lw=2, ms=5, label=name)
    for j in (0, len(W) - 1): ax.annotate(f"{ys[j]:.2f}%", (W[j], ys[j]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=color)
    for xi, im in zip(XIS, IMS):
        yi = im[key]; ax.plot([xi], [yi], marker, color=color, ms=6, mec=color, mfc="white", mew=1.6)
        ax.annotate(f"{yi:.2f}%", (xi, yi), xytext=(0, 9) if group == "one_sided" else (8, 1), textcoords="offset points", ha="center" if group == "one_sided" else "left", fontsize=9, color=color)
        ymax = max(ymax, yi)
    ymax = max(ymax, max(ys))
ax.axvline(XSEP, color="#9CA3AF", lw=.8, ls=(0, (4, 4)))
ax.set(xlim=(XIS[0] - .25, 3.65), ylim=(0, 12), xlabel="CFG weight", ylabel="Saturated area (%)")
ax.set_xticks(XIS + W, [n for _, n in REFS] + [f"{w:.1f}" for w in W]); ax.legend(loc="upper left", frameon=False)
for ext in ("png", "pdf"): fig.savefig(OUT / f"saturated_area_with_imagenet{suffix}.{ext}", dpi=240, facecolor="white")
plt.close(fig)
with open(OUT / f"saturated_area_with_imagenet{suffix}.csv", "w", newline="") as h:
    w = csv.writer(h); w.writerow(["source", "one_sided_mean_area_percent", "two_sided_mean_area_percent"])
    for (c, _), im in zip(REFS, IMS): w.writerow([f"ImageNet train (64x64, {c} classes)", f"{im['mean_area_percent_one_sided']:.4f}", f"{im['mean_area_percent_two_sided']:.4f}"])
    for wt in W:
        g = {r["group"]: float(r["mean_area_percent"]) for r in area if float(r["weight"]) == wt}; w.writerow([f"CFG w={wt:g}", f"{g['one_sided']:.4f}", f"{g['two_sided']:.4f}"])
print("done", OUT)
