#!/usr/bin/env python3
"""Select and render paired w1/w2 saturation examples from stored model outputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.2/source/generate_saturation_pairs.py').parent
DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")


def display(image):
    return np.clip((image.transpose(1, 2, 0).astype(float) + 1) / 2, 0, 1)


def load_images(row):
    images = []
    for weight in (1, 2):
        image = np.asarray(np.load(row[f"w{weight}_path"], mmap_mode="r")
                           [int(row["sample_index"])], dtype=np.float32)
        measured = np.all(np.abs(image) > 0.95, axis=0).mean()
        np.testing.assert_allclose(measured, float(row[f"satu_area_w{weight}"]),
                                   rtol=0, atol=0.5 / 4096)
        images.append(image)
    return images


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent / "tmp")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--export-example", help="Export the two individual images for a manifest example_id")
    args = parser.parse_args()
    manifest = SOURCE / "saturation_pair_candidates.csv"
    if args.export_example:
        with manifest.open() as file:
            matches = [row for row in csv.DictReader(file) if row["example_id"] == args.export_example]
        if len(matches) != 1:
            parser.error("example_id must match exactly one manifest row")
        export_dir = args.output_dir / "selected_images"
        export_dir.mkdir(parents=True, exist_ok=True)
        for weight, image in enumerate(load_images(matches[0]), 1):
            stem = export_dir / f"{args.export_example}_w{weight}"
            Image.fromarray(np.rint(display(image) * 255).astype(np.uint8)).save(stem.with_suffix(".png"))
            np.save(stem.with_suffix(".npy"), image)
        return

    previous_paths = set()
    if manifest.exists():
        with manifest.open() as file:
            previous_paths = {Path(row["figure_path"]) for row in csv.DictReader(file)}
    rows, summaries = [], []
    with np.load(SOURCE / "saturation_pair_selection_data.npz", allow_pickle=False) as data:
        for class_idx in (39, 456, 408):
            seeds = data[f"class_{class_idx}_seeds"]
            z = data[f"class_{class_idx}_z"]
            a, b = data[f"class_{class_idx}_counts"].astype(float) / 4096
            class_root = args.data_root / f"class_{class_idx}" / "cfg_samples"
            config = json.loads((class_root / "config.json").read_text())
            stored_seeds = np.arange(config["seeds"]["start"], config["seeds"]["end"] + 1)
            np.testing.assert_array_equal(seeds, stored_seeds)
            for side in ("left", "right"):
                decrease = class_idx == 39 and side == "right"
                direction = "disappeared" if decrease else "appeared"
                group = f"class_{class_idx:03d}_{side}_{direction}"
                z_boundary = -1.5 if class_idx == 408 and side == "left" else (-2.0 if side == "left" else 2.0)
                tail = z < z_boundary if side == "left" else z > z_boundary
                area_threshold = .1 if class_idx == 408 and side == "left" else .2
                if area_threshold == .1:
                    crossing = (a < area_threshold) & (b >= area_threshold)
                else:
                    crossing = (a > .2) & (b < .2) if decrease else (a < .2) & (b > .2)
                candidates = np.flatnonzero(tail & crossing)
                change = a - b if decrease else b - a
                order = np.lexsort((seeds[candidates], -change[candidates]))
                selected = candidates[order[:10]]
                summaries.append(dict(group=group, eligible_count=len(candidates),
                                      selected_count=len(selected), requested_count=10))
                print(f"{group}: {len(candidates)} eligible, {len(selected)} selected", flush=True)
                for rank, index in enumerate(selected, 1):
                    example_id = f"{group}_{rank:02d}_seed_{int(seeds[index]):05d}"
                    rows.append(dict(example_id=example_id, class_idx=class_idx, side=side,
                                     transition=direction, candidate_rank=rank,
                                     eligible_count=len(candidates), sample_index=int(index),
                                     seed=int(seeds[index]), z_centered=float(z[index]), z_boundary=z_boundary,
                                     satu_area_w1=float(a[index]), satu_area_w2=float(b[index]),
                                     area_change_w2_minus_w1=float(b[index]-a[index]),
                                     alpha=.95, area_threshold=area_threshold,
                                     w1_path=str(class_root / "cfg/w1/final.npy"),
                                     w2_path=str(class_root / "cfg/w2/final.npy"),
                                     figure_path=str((args.output_dir / group / f"{example_id}.png").resolve())))
    # Verify every selected image pair against the stored saturation counts.
    for row in rows:
        images = load_images(row)
        path = Path(row["figure_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.05))
        for weight, (ax, image) in enumerate(zip(axes, images), 1):
            ax.imshow(display(image), interpolation="nearest")
            ax.set_title(f"w = {weight}\nSatu. Area: {row[f'satu_area_w{weight}']:.1%}", fontsize=10)
            ax.axis("off")
        fig.suptitle(f"class {row['class_idx']:03d} | seed {row['seed']} | z = {row['z_centered']:+.3f}", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .93))
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    current_paths = {Path(row["figure_path"]) for row in rows}
    for old_path in previous_paths - current_paths:
        if old_path.is_relative_to(args.output_dir.resolve()):
            old_path.unlink(missing_ok=True)
    write_csv(manifest, rows)
    write_csv(SOURCE / "saturation_pair_candidate_counts.csv", summaries)
    print(f"Saved {len(rows)} pair figures and {manifest}")


if __name__ == "__main__":
    main()
