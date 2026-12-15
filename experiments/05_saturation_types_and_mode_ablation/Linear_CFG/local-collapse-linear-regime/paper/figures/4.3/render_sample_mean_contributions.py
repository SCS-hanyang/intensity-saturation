"""Recompute sample-mean contributions and export the section 4.3 bar panel."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.3/render_sample_mean_contributions.py').parent
SOURCE = ROOT / "_old/source"
sys.path.insert(0, str(SOURCE))
from recompute_ratio5pct import magnitude_table, MAG10


def main():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    blocks = {key: [] for key in ("counts", "signed", "denominator")}
    for cid in manifest["class_ids"]:
        with np.load(SOURCE / "data/magnitude" / f"class_{cid:03d}.npz") as raw:
            for key in blocks:
                blocks[key].append(raw[key])
    data = {key: np.concatenate(values) for key, values in blocks.items()}
    table = magnitude_table(data["counts"], data["signed"], data["denominator"], 20)
    reference = pd.read_csv(SOURCE / "data/tables" / f"{MAG10.replace('ratio10pct', 'ratio5pct')}.csv")
    fields = ["n_samples", "sample_mean_percent", "magnitude_pooled_percent"]
    np.testing.assert_array_equal(table[["group", "mode"]], reference[["group", "mode"]])
    np.testing.assert_allclose(table[fields], reference[fields], atol=1e-10, rtol=1e-12)
    table = table[table["mode"] <= 3]
    stem = "eigenmode_contributions_u3_ratio5pct_sample_mean"
    table.to_csv(ROOT / f"{stem}.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.titlesize": 14,
                         "axes.linewidth": .8, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(17., 5.4), facecolor="white")
    ax = fig.add_axes([.058, .16, .255, .64])
    groups = [("one_sided", "One sided area", "#4C78A8"),
              ("two_sided", "Two sided area", "#E28E4B"),
              ("low_ris_all_colors", "no saturated", "#999999")]
    for offset, (group, label, color) in zip((-.26, 0., .26), groups):
        sub = table[table.group == group].sort_values("mode")
        heights = sub.sample_mean_percent.to_numpy()
        bars = ax.bar(np.arange(1, 4) + offset, heights, width=.245,
                      color=color, edgecolor="white", linewidth=.55,
                      label=f"{label} (n={int(sub.n_samples.iloc[0]):,})")
        np.testing.assert_array_equal([bar.get_height() for bar in bars], heights)
    ax.set(xlabel="Eigenmode", ylabel="Contribution ratio (%)", xticks=np.arange(1, 4),
           xticklabels=[rf"$u_{{{i}}}$" for i in range(1, 4)], ylim=(0, 62),
           yticks=(0, 15, 30, 45, 60))
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls="--", color=".83", lw=.8)
    for text in [*ax.get_xticklabels(), ax.xaxis.label, ax.yaxis.label]:
        text.set_fontsize(text.get_fontsize() * 1.5)
    for text in ax.get_xticklabels():
        text.set_fontsize(text.get_fontsize() * 1.3)
    ax.legend(loc="upper right", fontsize=15 * .95, frameon=True,
              facecolor="white", edgecolor=".8", handlelength=1.5,
              handletextpad=.5, borderpad=.35, labelspacing=.25)
    fig.canvas.draw()
    bbox = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).padded(.1)
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"{stem}.{ext}", dpi=300, bbox_inches=bbox, facecolor="white")
    plt.close(fig)
    print(table[["group", "mode", *fields]].to_string(index=False))


if __name__ == "__main__":
    main()
