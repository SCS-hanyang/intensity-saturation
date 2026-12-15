#!/usr/bin/env python3
"""Compare signed RIS composition for paired w2 CFG and top-PC ablations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analyze_cfg_weight_signed_ris_balance import (
    DEFAULT_DATA_ROOT, DEFAULT_RESULTS_ROOT, PIXEL_THRESHOLD,
    MINORITY_TO_MAJORITY_RATIO, RIS_COVERAGE_THRESHOLDS,
    balanced_both_mask, one_color_dominant_mask, plot_summary, save_csv,
)
from ris_overlap_common import N_PIXELS, atomic_json, atomic_savez

NAME = "projected_cfg_w2_signed_ris_balance"
VARIANTS = ("CFG", "top1_ablated", "top2_ablated", "top4_ablated")
LABELS = ("w2", "w2 top1\n(remove u1)", "w2 top2\n(remove u1-u2)", "w2 top4\n(remove u1-u4)")
CATEGORIES = ("balanced_black_white", "one_color_dominant", "no_pure_black_or_white")


def measure(path: Path, cache: Path, batch_size: int, overwrite: bool) -> np.ndarray:
    """Keep per-image absolute/white/black counts with source-aware caching."""
    stat = path.stat()
    signature = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{PIXEL_THRESHOLD}"
    if cache.exists() and not overwrite:
        with np.load(cache) as stored:
            if str(stored["source_signature"]) == signature:
                return stored["counts"]
    images = np.load(path, mmap_mode="r")
    if images.ndim != 4 or images.shape[1:] != (3, 64, 64):
        raise ValueError(f"Unexpected image shape: {path}: {images.shape}")
    counts = np.empty((3, len(images)), dtype=np.uint16)
    for start in range(0, len(images), batch_size):
        stop = min(start + batch_size, len(images))
        block = np.asarray(images[start:stop], dtype=np.float32)
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite pixels: {path}, batch {start}")
        counts[0, start:stop] = np.all(np.abs(block) > PIXEL_THRESHOLD, axis=1).sum(axis=(1, 2))
        counts[1, start:stop] = np.all(block > PIXEL_THRESHOLD, axis=1).sum(axis=(1, 2))
        counts[2, start:stop] = np.all(block < -PIXEL_THRESHOLD, axis=1).sum(axis=(1, 2))
    assert np.all(counts[1].astype(int) + counts[2] <= counts[0])
    atomic_savez(cache, counts=counts, source_signature=np.asarray(signature))
    return counts


def summarize(counts: np.ndarray, threshold: float, w1_counts: np.ndarray | None = None) -> dict:
    absolute, white, black = counts
    cohort = absolute >= math.ceil(threshold * N_PIXELS)
    if w1_counts is not None:
        if w1_counts.shape != counts.shape:
            raise ValueError("w1 and target counts must have matching paired samples")
        cohort &= w1_counts[0] < math.ceil(threshold * N_PIXELS)
    both = balanced_both_mask(white, black, MINORITY_TO_MAJORITY_RATIO)
    one = one_color_dominant_mask(white, black, MINORITY_TO_MAJORITY_RATIO)
    masks = (both, one, (white == 0) & (black == 0))
    assert np.all(sum(mask.astype(int) for mask in masks) == 1)
    return dict(n_total_samples=len(absolute), n_ris_samples=int(cohort.sum()),
                **{f"n_{name}": int((cohort & mask).sum()) for name, mask in zip(CATEGORIES, masks)})


def add_rates(row: dict) -> dict:
    denominator = row["n_ris_samples"]
    row["percent_ris_of_all_samples"] = 100 * denominator / row["n_total_samples"] if row["n_total_samples"] else float("nan")
    assert sum(row[f"n_{name}"] for name in CATEGORIES) == denominator
    for name in CATEGORIES:
        fraction = row[f"n_{name}"] / denominator if denominator else float("nan")
        row[f"fraction_{name}"] = fraction
        row[f"percent_{name}"] = 100 * fraction
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--cutoffs", nargs="+", default=["20.61", "16.59", "13.26", "10.52", "8.28"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--cfg-induced", action="store_true",
                        help="Keep only samples below each RIS threshold at w1 and above it in each target condition")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    cutoffs = [f"{float(value):.2f}" for value in args.cutoffs]
    conditions = ["CFG"] + [f"t_{cutoff}/{variant}" for cutoff in cutoffs for variant in VARIANTS[1:]]
    if args.cfg_induced:
        conditions.append("no_guidance")
    name = NAME + ("_cfg_induced" if args.cfg_induced else "")
    roots, excluded = [], []
    for root in sorted(args.data_root.glob("class_*"), key=lambda p: int(p.name.split("_")[1])):
        experiment = root / "projected_cfg_experiment/w2"
        missing = [c for c in conditions if not all((experiment / c / f).is_file() for f in ("final.npy", "meta.json"))]
        if missing:
            excluded.append(dict(class_idx=int(root.name.split("_")[1]), missing=missing))
        else:
            roots.append(experiment)
    if not roots:
        raise ValueError("No classes have every requested condition")
    output = args.results_root / name
    cache_root = args.results_root / NAME
    print(f"[setup] {len(roots)} common classes, {len(conditions)} conditions", flush=True)
    per_class, sources, sample_counts = [], [], []
    for index, root in enumerate(roots):
        class_idx = int(root.parents[1].name.split("_")[1])
        measured = {}
        seed_reference = None
        for condition in conditions:
            path = root / condition / "final.npy"
            meta = json.loads(path.with_name("meta.json").read_text())
            seeds = meta["seeds"]
            if seed_reference is None:
                seed_reference = seeds
            if seeds != seed_reference or meta["class_idx"] != class_idx or meta["cfg_weight"] != 2:
                raise ValueError(f"Unpaired or incorrect source metadata: {path}")
            if meta["condition"] != condition:
                raise ValueError(f"Incorrect condition metadata: {path}")
            if condition == "no_guidance" and meta.get("no_guidance_formula") != "D_no = D_cond = D_uncond + 1*(D_cond-D_uncond)":
                raise ValueError(f"Cannot verify w1 reference semantics: {path}")
            counts = measure(path, cache_root / "raw" / f"class_{class_idx:03d}" / f"{condition.replace('/', '_')}.npz", args.batch_size, args.overwrite)
            if counts.shape[1] != meta["n_samples"] or counts.shape[1] != seeds["end"] - seeds["start"] + 1:
                raise ValueError(f"Sample count disagrees with metadata: {path}")
            measured[condition] = counts
            sources.append(dict(path=str(path), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns))
        sample_counts.append(measured["CFG"].shape[1])
        for cutoff in cutoffs:
            for variant in VARIANTS:
                condition = "CFG" if variant == "CFG" else f"t_{cutoff}/{variant}"
                for threshold in RIS_COVERAGE_THRESHOLDS:
                    per_class.append(add_rates(dict(class_idx=class_idx, cutoff=float(cutoff), variant=variant,
                        ris_min_coverage=threshold, **summarize(measured[condition], threshold,
                            measured.get("no_guidance") if args.cfg_induced else None))))
        print(f"[class {class_idx:03d}] {index + 1}/{len(roots)} measured and validated", flush=True)

    summary = []
    for cutoff in cutoffs:
        for variant in VARIANTS:
            for threshold in RIS_COVERAGE_THRESHOLDS:
                selected = [r for r in per_class if r["cutoff"] == float(cutoff) and r["variant"] == variant and r["ris_min_coverage"] == threshold]
                count_keys = ["n_total_samples", "n_ris_samples"] + [f"n_{name}" for name in CATEGORIES]
                summary.append(add_rates(dict(cutoff=float(cutoff), variant=variant, ris_min_coverage=threshold,
                    pixel_threshold=PIXEL_THRESHOLD, minority_to_majority_min_ratio=MINORITY_TO_MAJORITY_RATIO,
                    n_classes=len(roots), **{key: sum(row[key] for row in selected) for key in count_keys})))
    save_csv(summary, args.results_root / "tables" / f"{name}.csv")
    save_csv(per_class, args.results_root / "tables" / f"{name}_per_class.csv")
    description = f"{len(roots)} common classes, {sum(sample_counts):,} paired samples per condition"
    figures = []
    for cutoff in cutoffs:
        rows = [dict(row, weight=VARIANTS.index(row["variant"])) for row in summary if row["cutoff"] == float(cutoff)]
        stem = args.results_root / "figures" / f"{name}_t_{cutoff.replace('.', 'p')}"
        plot_summary(rows, stem, range(4), RIS_COVERAGE_THRESHOLDS, x_labels=LABELS,
                     x_label="CFG term eigenvector removal (w=2)",
                     title=f"{'CFG-induced' if args.cfg_induced else 'Black/white'} RIS composition: w2 eigenvector ablation (cutoff t={cutoff})",
                     cohort_description=description,
                     include_total=args.cfg_induced,
                     cohort_note=("CFG-induced cohort at each point: RIS(w1) < threshold and RIS(target) >= threshold; w1 = D_cond"
                                  if args.cfg_induced else None))
        figures.append(str(stem.with_suffix(".png")))
    atomic_json(output / "manifest.json", dict(data_root=args.data_root.resolve(),
        class_ids=[int(root.parents[1].name.split("_")[1]) for root in roots],
        excluded_classes=excluded, cutoffs=cutoffs, variants=VARIANTS, samples_per_class=sample_counts,
        pixel_threshold=PIXEL_THRESHOLD, ris_coverage_thresholds=RIS_COVERAGE_THRESHOLDS,
        minority_to_majority_min_ratio=MINORITY_TO_MAJORITY_RATIO,
        cohort_definition=("RIS(w1) < threshold AND RIS(target condition) >= threshold, separately for each condition and threshold"
                           if args.cfg_induced else "RIS(target condition) >= threshold"),
        w1_reference="w2/no_guidance/final.npy (D_cond, effective w=1)" if args.cfg_induced else None,
        validation="Finite image pixels, matching metadata class/weight, paired seed ranges and sample counts; categories partition every RIS cohort.",
        sources=sources, figures=figures))
    lines = ["# Projected CFG w2: signed RIS composition", "", description + ".", "",
        "Baseline: projected_cfg_experiment/w2/CFG/final.npy. All cutoffs use the same common classes and paired seeds.",
        "RIS: all three RGB channel magnitudes strictly > 0.95, covering >= 5%, 10%, or 20% of 4096 pixels.",
        "White: all channels > 0.95; black: all channels < -0.95.",
        "Both: min(black, white)/max(black, white) >= 5%; one-color-dominant: ratio < 5%, with max > 0.",
        "No pure black/white pixels: undefined ratio, reported separately in CSV. Rates use each condition's own RIS cohort.",
        "Projected updates end at the specified x_t; the step entering x_t uses the projected field, as recorded in source metadata.",
        "The original CFG-weight figure uses 47 classes x 10,000 samples; its counts are not directly comparable to this panel.", ""]
    if args.cfg_induced:
        lines += ["CFG-induced only: RIS(w1) < threshold AND RIS(target condition) >= threshold.",
                  "w1 uses paired w2/no_guidance/final.npy, whose metadata identifies D_cond (effective CFG weight 1).",
                  "Each point independently selects threshold-crossing seeds; the cohort is not fixed to baseline w2 seeds.",
                  "n_ris_samples is the CFG-induced cohort size and is the denominator of both composition rates.", ""]
    for cutoff in cutoffs:
        lines += [f"## Cutoff t={cutoff}", "", "| Condition | RIS | Both count / cohort (%) | One-color count / cohort (%) | Total RIS / all samples (%) |", "|---|---|---|---|---|"]
        for row in summary:
            if row["cutoff"] == float(cutoff):
                cells = [f"{row['n_' + name]:,} / {row['n_ris_samples']:,} ({row['percent_' + name]:.2f}%)" for name in CATEGORIES[:2]]
                cells.append(f"{row['n_ris_samples']:,} / {row['n_total_samples']:,} ({row['percent_ris_of_all_samples']:.2f}%)")
                lines.append(f"| {row['variant']} | {row['ris_min_coverage']:.0%} | " + " | ".join(cells) + " |")
        lines.append("")
    (args.results_root / "tables" / f"{name}.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
