"""Export the combined and separate panels with selected text enlarged 1.5x."""
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.3/render_enlarged_labels.py').parent
SOURCE = ROOT / "_old/source"
sys.path.insert(0, str(SOURCE))
import split_section_4_3 as original
from render_figures import density_data


def cached_data(_):
    stem = "normalized_eigenmode_ablation_u3_ratio5pct_curves"
    normalized = pd.read_csv(SOURCE / f"{stem}_bins.csv")
    totals = pd.read_csv(SOURCE / f"{stem}_totals.csv")
    projections, _ = density_data()
    return normalized, totals, projections, {"totals": totals.to_dict("records")}


def main():
    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.titlesize": 14,
                         "axes.linewidth": .8, "pdf.fonttype": 42})
    with patch.object(original, "load_data", cached_data), \
         patch.object(Figure, "savefig"), patch.object(plt, "close"):
        original.draw_combined(ROOT, [])
        fig = plt.gcf()

    initial_positions = [ax.get_position().bounds for ax in fig.axes]
    initial_data = [[(line.get_xdata().copy(), line.get_ydata().copy())
                     for line in ax.lines] for ax in fig.axes]
    checks = []
    for ax in fig.axes:
        if ax.get_title().endswith(" removed"):
            before = ax.title.get_fontsize()
            ax.title.set_fontsize(before * 1.5)
            checks.append((ax.title, before))
            ax.set_ylabel("")
            for text in ax.texts:
                if text.get_text() == "2.14%":
                    x, y = text.get_position()
                    lower, upper = ax.get_xlim()
                    center = (lower - 2) / 2 if x < 0 else (2 + upper) / 2
                    before = text.get_fontsize()
                    text.set_position((center, y))
                    text.set_horizontalalignment("center")
                    text.set_fontsize(before * 1.5)
                    checks.append((text, before))
                    assert text.get_position() == (center, y)
        for text in [*ax.get_xticklabels(), ax.xaxis.label, ax.yaxis.label,
                     *(t for t in ax.texts if t.get_text().startswith("total "))]:
            before = text.get_fontsize()
            text.set_fontsize(before * 1.5)
            checks.append((text, before))
        for text in ax.texts:
            if text.get_text().startswith("total ") and text.get_color() == "#4C78A8":
                x, y = text.get_position()
                text.set_position((x, y + .025))

    bar = fig.axes[0]
    handles, labels = bar.get_legend_handles_labels()
    bar.legend(handles, labels, loc="upper right",
               fontsize=15 * .95, frameon=True, facecolor="white", edgecolor=".8",
               handlelength=1.5, handletextpad=.5, borderpad=.35, labelspacing=.25)
    for legend in fig.legends:
        for text in legend.get_texts():
            before = text.get_fontsize()
            text.set_fontsize(before * 1.5)
            checks.append((text, before))

    # Keep the original panel captions below the enlarged x-axis labels.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_bottom = min(ax.xaxis.label.get_window_extent(renderer).y0
                       for ax in fig.axes if ax.get_xlabel()) / fig.bbox.height
    for caption in fig.texts:
        caption.set_y(label_bottom - .12 / fig.get_figheight())
        caption.set_verticalalignment("top")

    assert all(text.get_fontsize() == size * 1.5 for text, size in checks)
    assert all(t.get_fontsize() == 15 * .95 for t in bar.get_legend().get_texts())
    mode_labels = [*bar.get_xticklabels(),
                   *(ax.xaxis.label for ax in fig.axes if ax.get_xlabel().startswith("$z_"))]
    for text in mode_labels:
        before = text.get_fontsize()
        text.set_fontsize(before * 1.3)
        assert text.get_fontsize() == before * 1.3
    for ax in fig.axes[1:]:
        if ax.get_xlabel().startswith("$z_"):
            ax.tick_params(axis="y", labelsize=10 * 1.3)
            assert all(text.get_fontsize() == 13 for text in ax.get_yticklabels())
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_bottom = min(ax.xaxis.label.get_window_extent(renderer).y0
                       for ax in fig.axes if ax.get_xlabel()) / fig.bbox.height
    for caption in fig.texts:
        caption.set_y(label_bottom - .12 / fig.get_figheight())
    for ax, position, lines in zip(fig.axes, initial_positions, initial_data):
        np.testing.assert_array_equal(ax.get_position().bounds, position)
        for line, (x, y) in zip(ax.lines, lines):
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)

    stems = [original.COMBINED_STEM, "eigenmode_contributions_u3_ratio5pct",
             "normalized_ablation_u3_ratio5pct_curves"]
    backup = ROOT / "_old/before_labels_1p5x"
    backup.mkdir(exist_ok=True)
    for stem in stems:
        for ext in ("png", "pdf"):
            target = ROOT / f"{stem}.{ext}"
            if target.exists() and not (backup / target.name).exists():
                shutil.copy2(target, backup / target.name)

    def save(stem, axes, legends, captions):
        for ax in fig.axes:
            ax.set_visible(ax in axes)
        for legend in fig.legends:
            legend.set_visible(legend in legends)
        for caption in fig.texts:
            caption.set_visible(caption in captions)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bounds = [ax.get_tightbbox(renderer) for ax in axes]
        bounds += [item.get_window_extent(renderer) for item in [*legends, *captions]]
        bbox = Bbox.union(bounds).transformed(fig.dpi_scale_trans.inverted()).padded(.1)
        for ext in ("png", "pdf"):
            fig.savefig(ROOT / f"{stem}.{ext}", dpi=300, bbox_inches=bbox, facecolor="white")
        print(stem, "saved")

    save(stems[0], fig.axes, fig.legends, fig.texts)
    save(stems[1], [bar], [], [])
    save(stems[2], fig.axes[1:], fig.legends, [])
    plt.close(fig)
    print("Validated 1.5x text sizes, unchanged axes dimensions and curve data.")


if __name__ == "__main__":
    main()
