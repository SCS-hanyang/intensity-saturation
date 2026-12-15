"""Export arithmetic sample-mean contributions for u1-u5 and the residual."""
import json
import sys
from pathlib import Path

import plot_app3_u4_u5 as original
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/plot_sample_mean_contributions.py').parent.parent
RAW_SOURCE = ROOT.parent / "4.3/_old/source"
sys.path.insert(0, str(RAW_SOURCE))
from recompute_ratio5pct import magnitude_table, composition


def main():
    manifest = json.loads((RAW_SOURCE / "manifest.json").read_text())
    blocks = {key: [] for key in ("counts", "signed", "denominator")}
    for cid in manifest["class_ids"]:
        with np.load(RAW_SOURCE / "data/magnitude" / f"class_{cid:03d}.npz") as raw:
            for key in blocks:
                blocks[key].append(raw[key])
    data = {key: np.concatenate(values) for key, values in blocks.items()}
    counts, signed, denominator = (data[key] for key in blocks)
    table = magnitude_table(counts, signed, denominator, 20)
    reference = pd.read_csv(original.MAGNITUDE_PATH)
    np.testing.assert_array_equal(table[["group", "mode"]], reference[["group", "mode"]])
    fields = ["n_samples", "sample_mean_percent", "magnitude_pooled_percent"]
    np.testing.assert_allclose(table[fields], reference[fields], atol=1e-10, rtol=1e-12)
    one, two = composition(counts, 20)
    high = counts[:, 0] > .1 * 4096
    masks = {"one_sided": high & one, "two_sided": high & two,
             "low_ris_all_colors": (counts[:, 0] > 0) & (100 * counts[:, 0] < 4096)}
    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.titlesize": 14, "axes.linewidth": .8,
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.4, 4.456), facecolor="white")
    ax = fig.add_axes([.95 / 8.4, .75 / 4.456, 7.2 / 8.4, 3.456 / 4.456])
    records = []
    for offset, group in zip((-.26, 0., .26), original.BAR_COLORS):
        sub = table[table.group == group].sort_values("mode")
        top = sub.sample_mean_percent.to_numpy()
        keep = masks[group]
        residual = 100 * ((denominator[keep] - signed[keep].sum(axis=1)) / denominator[keep]).mean()
        np.testing.assert_allclose(residual, 100 - top.sum(), atol=1e-10)
        heights = np.r_[top, residual]
        np.testing.assert_allclose(heights.sum(), 100, atol=1e-10)
        n = int(keep.sum())
        bars = ax.bar(np.arange(1, 7) + offset, heights, width=.245,
                      color=original.BAR_COLORS[group], edgecolor="white", linewidth=.55,
                      label=f"{original.LEGEND_TEXT[group]} (n={n:,})")
        np.testing.assert_array_equal([bar.get_height() for bar in bars], heights)
        assert heights.min() >= original.BAR_YLIM[0] and heights.max() < original.BAR_YLIM[1]
        for mode, value in zip(["u1", "u2", "u3", "u4", "u5", "residual"], heights):
            records.append(dict(group=group, mode=mode, n_samples=n, sample_mean_percent=value))
    ax.set(xlabel="Eigenmode", ylabel="Contribution ratio (%)", xticks=np.arange(1, 7),
           xticklabels=[rf"$u_{{{i}}}$" for i in range(1, 6)] + ["Residual"],
           ylim=original.BAR_YLIM, yticks=original.BAR_YTICKS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls="--", color=".83", lw=.8)
    ax.legend(loc="upper center", fontsize=10, frameon=True, facecolor="white", edgecolor=".8")
    stem = original.BARS_STEM + "_sample_mean"
    original.save(fig, ROOT, stem)
    output = pd.DataFrame(records)
    output.to_csv(ROOT / f"{stem}.csv", index=False)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
