#!/usr/bin/env python3
"""Render class 143/361 curves and select paired saturation changes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from generate_selected_projection_ris import draw_panel
from generate_saturation_pairs import load_images, display, write_csv

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/generate_projection_ris_143_361.py').parent
ROOT = SOURCE.parent
CONDITIONS = (("left_drop10", "left", .1, "decrease"),
              ("right_drop20", "right", .2, "decrease"),
              ("left_drop20", "left", .2, "decrease"),
              ("right_rise20", "right", .2, "increase"))


def plots(data):
    for class_idx in (143, 361):
        index = int(np.flatnonzero(data["classes"] == class_idx)[0])
        fig, ax = plt.subplots(figsize=(5.5, 2.5))
        draw_panel(ax, data, index)
        for line in list(ax.lines):
            if line.get_linestyle() == ":":
                line.remove()
        ax.set_ylim(0, 1)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.set_xlabel(r"$z_1$")
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, .88))
        for extension in ("png", "pdf"):
            fig.savefig(ROOT / f"projection_ris_class_{class_idx}.{extension}", dpi=220, bbox_inches="tight")
        plt.close(fig)


def candidates(data, data_root):
    groups = {name: [] for name, *_ in CONDITIONS}
    counts = []
    for class_idx in (143, 361):
        seeds = data[f"class_{class_idx}_seeds"]
        z = data[f"class_{class_idx}_z"]
        a, b = data[f"class_{class_idx}_counts"].astype(float) / 4096
        base = data_root / f"class_{class_idx}" / "cfg_samples"
        config = json.loads((base / "config.json").read_text())
        np.testing.assert_array_equal(seeds, np.arange(config["seeds"]["start"], config["seeds"]["end"] + 1))
        for condition, side, threshold, direction in CONDITIONS:
            if (class_idx == 143) != (condition in ("left_drop10", "right_drop20")):
                continue
            tail = z < -1.5 if side == "left" else z > 1.5
            crossing = ((a >= threshold) & (b <= threshold) if direction == "decrease"
                        else (a <= threshold) & (b >= threshold))
            indices = np.flatnonzero(tail & crossing)
            counts.append(dict(class_idx=class_idx, condition=condition, eligible_count=len(indices)))
            for index in indices:
                groups[condition].append(dict(class_idx=class_idx, condition=condition,
                    side=side, transition=direction, sample_index=int(index), seed=int(seeds[index]),
                    z_centered=float(z[index]), z_boundary=-1.5 if side == "left" else 1.5,
                    satu_area_w1=float(a[index]), satu_area_w2=float(b[index]),
                    area_threshold=threshold, alpha=.95,
                    change_magnitude=float(abs(b[index] - a[index])),
                    w1_path=str(base / "cfg/w1/final.npy"), w2_path=str(base / "cfg/w2/final.npy")))
    return groups, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--data-root", type=Path, default=Path("/path/to/outputs/Covariance_ImageNetGenerated"))
    args = parser.parse_args()
    with np.load(SOURCE / "projection_ris_143_361_data.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    plots(data)
    if args.plots_only:
        return
    groups, counts = candidates(data, args.data_root)
    selected = []
    output = ROOT / "tmp" / "classes_143_361"
    for condition, rows in groups.items():
        pools = [rows]
        for pool in pools:
            pool.sort(key=lambda r: (-r["change_magnitude"], r["class_idx"], r["seed"]))
            for rank, row in enumerate(pool[:args.count], 1):
                row = dict(row)
                row["selection_rank"] = rank
                row["example_id"] = f"class_{row['class_idx']}_{condition}_{rank:02d}_seed_{row['seed']:05d}"
                path = output / condition / f"{row['example_id']}.png"
                row["figure_path"] = str(path)
                images = load_images(row)
                path.parent.mkdir(parents=True, exist_ok=True)
                fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.05))
                for weight, (ax, image) in enumerate(zip(axes, images), 1):
                    ax.imshow(display(image), interpolation="nearest")
                    ax.set_title(f"w = {weight}\nSatu. Area: {row[f'satu_area_w{weight}']:.1%}", fontsize=10)
                    ax.axis("off")
                fig.suptitle(f"class {row['class_idx']} | seed {row['seed']} | z = {row['z_centered']:+.3f}", fontsize=10)
                fig.tight_layout(rect=(0, 0, 1, .93))
                fig.savefig(path, dpi=160, bbox_inches="tight")
                plt.close(fig)
                selected.append(row)
    write_csv(SOURCE / "saturation_candidates_143_361.csv", selected)
    write_csv(SOURCE / "saturation_candidate_counts_143_361.csv", counts)
    print(f"Saved {len(selected)} paired figures to {output}")


if __name__ == "__main__":
    main()
