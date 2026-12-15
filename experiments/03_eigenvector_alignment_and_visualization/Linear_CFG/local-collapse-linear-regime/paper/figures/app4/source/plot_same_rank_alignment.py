#!/usr/bin/env python3
"""Appendix figure: same-rank alignment |u_{c,i}^T u_{uc,i}| of the leading 50
conditional and unconditional eigenvectors, across classes.

The "same-rank" curve of
``edm/cpc_basis_alignment/results/figures/top10_individual_alignment.png``
(panel "Individual direction matching") extended to ranks 1-50 and drawn alone.
Reads ``data/same_rank_alignment_top50.npz`` from ``compute_same_rank_alignment.py``
and writes ``same_rank_alignment_top50.{png,pdf}`` to the parent ``app4`` directory,
plus ``same_rank_alignment_top50_bins.csv`` next to this script.  Solid: class median,
shading: class 10th-90th percentile, as in the original figure.  The ranks 1-10 must
reproduce the original ``per_rank_metrics.csv`` values, which the script asserts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/plot_same_rank_alignment.py').parent
DATA = SOURCE / "data" / "same_rank_alignment_top50.npz"
ORIGINAL = SOURCE.parents[4] / "edm" / "cpc_basis_alignment" / "results" / "per_rank_metrics.csv"
STEM = "same_rank_alignment_top50"
COLOR = "#4C78A8"


def check_against_original(classes: np.ndarray, cosine: np.ndarray) -> float:
    if not ORIGINAL.is_file():
        return float("nan")
    lookup = {(int(c), i + 1): cosine[r, i] for r, c in enumerate(classes) for i in range(cosine.shape[1])}
    worst = 0.0
    with ORIGINAL.open() as handle:
        for row in csv.DictReader(handle):
            if row["direction"] != "conditional_in_unconditional":
                continue
            key = (int(row["class_id"]), int(row["rank"]))
            if key in lookup:
                worst = max(worst, abs(lookup[key] - float(row["same_rank_cosine"])))
    if worst > 1e-4:
        raise ValueError(f"same-rank cosines disagree with the original top-10 table (max diff {worst:.2e})")
    return worst


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    args = parser.parse_args()

    with np.load(DATA) as d:
        classes, ranks, cosine = d["classes"], d["ranks"], d["same_rank_cosine"]
    n_classes, k = cosine.shape
    worst = check_against_original(classes, cosine)
    q10, med, q90 = np.quantile(cosine, [0.1, 0.5, 0.9], axis=0)
    mean = cosine.mean(axis=0)

    with (SOURCE / f"{STEM}_bins.csv").open("w") as handle:
        handle.write("rank,median,mean,q10,q90,min,max\n")
        for i in range(k):
            handle.write(f"{ranks[i]},{med[i]:.6f},{mean[i]:.6f},{q10[i]:.6f},{q90[i]:.6f},{cosine[:, i].min():.6f},{cosine[:, i].max():.6f}\n")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9.5})
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.fill_between(ranks, q10, q90, color=COLOR, alpha=0.16, linewidth=0, label="class 10th$-$90th percentile")
    ax.plot(ranks, med, color=COLOR, linewidth=2.0, marker="o", markersize=3.4, label="class median")
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("eigenvector rank $i$")
    ax.set_ylabel(r"same-rank alignment $|u_{c,i}^{\top} u_{uc,i}|$")
    ax.set_title("Same-rank matching of conditional and unconditional eigenvectors")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.98, 0.72, f"{n_classes} classes", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#333333")
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"{STEM}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    prov = {
        "input": str(DATA.relative_to(SOURCE)),
        "input_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "n_classes": int(n_classes),
        "classes": classes.tolist(),
        "ranks": int(k),
        "max_abs_diff_vs_original_top10": worst,
        "median_by_rank": {int(ranks[i]): float(med[i]) for i in range(k)},
        "outputs": [f"{STEM}.png", f"{STEM}.pdf", f"{STEM}_bins.csv"],
    }
    (SOURCE / f"{STEM}_provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({"n_classes": n_classes, "max_abs_diff_vs_original_top10": worst,
                      "median_rank": {r: round(float(med[r - 1]), 3) for r in (1, 2, 3, 5, 10, 20, 30, 50)}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
