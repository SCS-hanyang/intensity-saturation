#!/usr/bin/env python3
"""Build the three-example paper figure from local plot data and selected images."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from generate_selected_projection_ris import draw_panel

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/generate_combined_figure.py').parent
ROOT = SOURCE.parent


def read_rows(name):
    with (SOURCE / name).open() as handle:
        return list(csv.DictReader(handle))


def main():
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 6, "ytick.labelsize": 5.5,
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(5.5, 3.5), facecolor="white")

    with np.load(SOURCE / "combined_projection_ris.npz") as archive:
        data = {key: archive[key] for key in archive.files}
    selected = read_rows("combined_selected_saturation_images.csv")
    legend_handles = legend_labels = None
    for col, (class_idx, title) in enumerate([(143, "(a) Agreement example 1"),
                                             (361, "(b) Agreement example 2"),
                                             (418, "(c) Disagreement example")]):
        left = .09 + col * .302
        fig.text(left + .1455, .888, title, ha="center", weight="bold", fontsize=7)
        ax = fig.add_axes([left, .54, .291, .307])
        index = int(np.flatnonzero(data["classes"] == class_idx)[0])
        draw_panel(ax, data, index)
        for line in list(ax.lines):
            if line.get_linestyle() == ":" and any(
                np.all(np.asarray(line.get_xdata()) == boundary) for boundary in (-2, 2)
            ):
                line.remove()
                continue
            line.set_linewidth(.85 if line.get_linestyle() != ":" else .45)
            line.set_markersize(1)
        for annotation in ax.texts:
            if getattr(annotation, "arrow_patch", None) is not None:
                end_x, end_y = annotation.xy
                start_x, start_y = annotation.get_position()
                if np.isclose(start_x, end_x):
                    # Move tail arrows inward, preserving their signed lengths.
                    x = (.26 if start_x < .5 else .60) if class_idx == 418 else (.16 if start_x < .5 else .84)
                    annotation.xy = (x, end_y)
                    annotation.set_position((x, start_y))
                else:
                    annotation.xy = (end_x, .86)
                    annotation.set_position((start_x, .86))
                annotation.arrow_patch.set_arrowstyle("-|>", head_length=.4, head_width=.22)
                annotation.arrow_patch.set_linewidth(.7)
                annotation.arrow_patch.set_mutation_scale(6)
        ax.tick_params(pad=1.5, length=2, width=.5)
        for spine in ax.spines.values():
            spine.set_linewidth(.55)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .25, .5, .75, 1])
        if col > 0:
            ax.tick_params(axis="y", left=False, labelleft=False)
        if col > 0:
            ax.set_ylabel("")
        ax.set_xlabel(r"$z_1$", labelpad=1)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
        legend_handles, legend_labels = ax.get_legend_handles_labels()

        image_width = .137
        image_height = .9 * image_width * 5.5 / 3.5
        for column, side in enumerate(("left", "right")):
            group_column = (2 * col + column) % 3
            x = left + column * .151 + .0015 + (1 - group_column) * .003
            for wi, y in ((1, .2487), (2, .0427)):
                matches = [r for r in selected if int(r["class_idx"]) == class_idx
                           and int(r["weight"]) == wi and f"_{side}_" in r["example_id"]]
                assert len(matches) == 1
                path = ROOT / "source_images" / "Figure2" / Path(matches[0]["exported_png"]).name
                image_ax = fig.add_axes([x, y, image_width, image_height])
                image_ax.set_gid(f"{matches[0]['example_id']}_w{wi}")
                image_ax.imshow(Image.open(path), interpolation="nearest", aspect="auto")
                image_ax.set_xticks([])
                image_ax.set_yticks([])
                for spine in image_ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color("0.3")
                    spine.set_linewidth(.5)
                    spine.set_linestyle("-")
        if col == 0:
            for label, y in (("no\nguidance", .2487), ("CFG", .0427)):
                fig.text(left - .012, y + image_height / 2, label,
                         ha="right", va="center", fontsize=6.5)

    # Separate boxes group the first three and last three image columns.
    box_bottom = .034
    box_top = .25 + .9 * .14 * 5.5 / 3.5 + .006
    for x0, x1, label, color in ((.086, .534, "Decreased intensity saturation", "#d62728"),
                          (.541, .989, "Increased intensity saturation", "#1f77b4")):
        fig.add_artist(Rectangle((x0, box_bottom), x1 - x0, box_top - box_bottom,
                                 transform=fig.transFigure, fill=False,
                                 edgecolor=color, linewidth=1.0,
                                 linestyle="-", zorder=20))
        fig.text((x0 + x1) / 2, .011, label, ha="center", va="center",
                 fontsize=7)

    # One common CFG-weight legend serves all three example panels.
    fig.legend(legend_handles, legend_labels, loc="center", bbox_to_anchor=(.54, .965),
               ncol=5, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.2)
    for extension in ("png", "pdf"):
        path = ROOT / f"linear_cfg_saturation_combined.{extension}"
        fig.savefig(path, dpi=400)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
