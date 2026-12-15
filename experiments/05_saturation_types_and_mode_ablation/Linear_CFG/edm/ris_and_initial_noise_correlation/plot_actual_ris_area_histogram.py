#!/usr/bin/env python3
"""Plot actual RIS coverage for the dataset used by the overlap metrics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_actual_ris_area_histogram.py').parent / "results/ris_mask_prediction")
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--bin-width", type=float, default=5.0, help="Bin width in percentage points; must divide 100.")
    parser.add_argument("--min-area", type=float, default=0.0, help="Minimum RIS area in percent (inclusive), aligned to a bin edge.")
    args = parser.parse_args()
    if not 0 < args.bin_width <= 100 or not np.isclose(100 / args.bin_width, round(100 / args.bin_width)):
        parser.error("--bin-width must be positive and divide 100")
    if not 0 <= args.min_area < 100 or not np.isclose(args.min_area / args.bin_width, round(args.min_area / args.bin_width)):
        parser.error("--min-area must be in [0, 100) and aligned to a bin edge")
    root = args.results_root
    manifest = json.loads((root / "validation.json").read_text())
    config = json.loads((root / "analysis_config.json").read_text())
    with (root / "tables/overall_metrics.csv").open() as f:
        reference = [r for r in csv.DictReader(f) if np.isclose(float(r["ris_threshold"]), args.alpha) and r["method_id"] == "full_heun"]
    all_row = next(r for r in reference if r["cohort"] == "all")
    n_pixels = int(all_row["total_pixels"]) // int(all_row["n_samples"])
    counts = []
    source_files = []
    for class_idx in manifest["classes"]:
        path = root / "raw" / f"class_{class_idx:03d}.npz"
        with np.load(path) as data:
            indices = np.flatnonzero(np.isclose(data["ris_thresholds"], args.alpha))
            assert indices.size == 1, path
            values = data["actual_count"][indices[0]].astype(np.int64)
            assert int(data["class_idx"]) == class_idx, path
            assert len(values) == len(np.unique(data["seeds"])) == manifest["samples_by_class"][str(class_idx)], path
            assert np.all((values >= 0) & (values <= n_pixels)), path
            counts.append(values)
        source_files.append(str(path.resolve()))
    counts = np.concatenate(counts)
    # Check the exact population and RIS pixel totals against the source figure's table.
    for row in reference:
        selected = counts if row["cohort"] == "all" else counts[counts >= int(np.ceil(float(row["coverage_threshold"]) * n_pixels))]
        assert len(selected) == int(row["n_samples"]), row["cohort"]
        assert int(selected.sum()) == int(row["actual_pixels"]), row["cohort"]
    total_images = len(counts)
    counts = counts[counts >= int(np.ceil(args.min_area / 100 * n_pixels))]
    if not len(counts):
        raise ValueError("No images meet the minimum RIS area")
    area = counts / n_pixels * 100
    edges = np.linspace(args.min_area, 100, round((100 - args.min_area) / args.bin_width) + 1)
    frequencies, _ = np.histogram(area, bins=edges)
    assert int(frequencies.sum()) == len(area)
    stem = f"actual_ris_area_histogram_alpha{args.alpha:.2f}".replace(".", "")
    if args.min_area > 0:
        stem += f"_area_ge{args.min_area:g}pct".replace(".", "p")
    for folder in ("figures", "tables"):
        (root / folder).mkdir(exist_ok=True)
    with (root / "tables" / f"{stem}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bin_left_percent", "bin_right_percent", "right_inclusive", "frequency"])
        for i, frequency in enumerate(frequencies):
            writer.writerow([edges[i], edges[i + 1], i == len(frequencies) - 1, int(frequency)])
    summary = {
        "alpha": args.alpha,
        "ris_mask": config["ris_mask"],
        "data_root": config["data_root"],
        "n_classes": len(manifest["classes"]),
        "n_images": len(area),
        "total_dataset_images": total_images,
        "minimum_area_percent_inclusive": args.min_area,
        "pixels_per_image": n_pixels,
        "bin_width_percentage_points": args.bin_width,
        "bin_convention": "[left, right), except final bin includes 100%; minimum-area filter is inclusive",
        "zero_area_images": int(np.sum(counts == 0)),
        "mean_area_percent": float(area.mean()),
        "median_area_percent": float(np.median(area)),
        "verified_against": str((root / "tables/overall_metrics.csv").resolve()),
        "source_files": source_files,
    }
    (root / "tables" / f"{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.bar(edges[:-1], frequencies, width=np.diff(edges), align="edge", color="#377eae", edgecolor="white", linewidth=0.8)
    ax.set(xlim=(args.min_area, 100), xlabel="RIS area (% of image)", ylabel="Frequency (number of images)")
    ax.set_xticks(np.unique(np.r_[args.min_area, np.arange(np.ceil(args.min_area / 10) * 10, 101, 10)]))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.2)
    filter_label = f", RIS area >= {args.min_area:g}%" if args.min_area > 0 else ""
    ax.set_title(f"Actual RIS area distribution ($\\alpha$ = {args.alpha:g}{filter_label})\n{len(area):,} images | Bin width: {args.bin_width:g} percentage points", pad=16)
    population_label = f"Selected: {len(area) / total_images:.2%} of all images" if args.min_area > 0 else f"Zero RIS area: {summary['zero_area_images']:,} images"
    ax.text(0.97, 0.95, f"Mean: {area.mean():.2f}%\nMedian: {np.median(area):.2f}%\n{population_label}", transform=ax.transAxes, ha="right", va="top", linespacing=1.6)
    for extension in ("png", "pdf"):
        fig.savefig(root / "figures" / f"{stem}.{extension}", dpi=220)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "source_files"}, indent=2))
    print(root / "figures" / f"{stem}.png")


if __name__ == "__main__":
    main()
