#!/usr/bin/env python3
"""Appendix figure: best-match alignment of the leading unconditional eigenvectors.

For unconditional rank j = 1..50 the largest absolute cosine with any conditional
eigenvector, m_j = max_i |u_{uc,j}^T u_{c,i}|, across the 50 classes of the NRMSE
figure.  Solid: class median; shading: class 10th-90th percentile.  The same-rank
cosine |u_{uc,j}^T u_{c,j}| is drawn as a dashed reference.  Reads
``data/uncond_best_match_alignment_top50.npz`` (``compute_uncond_best_match_alignment.py``)
and writes ``uncond_best_match_alignment_top50.{png,pdf}`` to ``app4/`` plus a
per-rank CSV and a provenance record next to this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/plot_uncond_best_match_alignment.py').parent
DATA = SOURCE / "data" / "uncond_best_match_alignment_top50.npz"
STEM = "uncond_best_match_alignment_top50"
C_BEST, C_SAME = "#4C78A8", "#888888"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    args = parser.parse_args()

    with np.load(DATA) as d:
        classes, ranks = d["classes"], d["ranks"]
        best, same, best_rank = d["best_cosine"], d["same_rank_cosine"], d["best_cond_rank"]
    n_classes, k = best.shape
    b10, bmed, b90 = np.quantile(best, [0.1, 0.5, 0.9], axis=0)
    s10, smed, s90 = np.quantile(same, [0.1, 0.5, 0.9], axis=0)
    frac_same = (best_rank == ranks[None, :]).mean(0)

    with (SOURCE / f"{STEM}_by_rank.csv").open("w") as handle:
        handle.write("uncond_rank,n_classes,best_cosine_median,best_cosine_mean,best_cosine_q10,best_cosine_q90,"
                     "same_rank_cosine_median,same_rank_cosine_q10,same_rank_cosine_q90,frac_best_is_same_rank,median_best_cond_rank\n")
        for j in range(k):
            handle.write(f"{ranks[j]},{n_classes},{bmed[j]:.6f},{best[:, j].mean():.6f},{b10[j]:.6f},{b90[j]:.6f},"
                         f"{smed[j]:.6f},{s10[j]:.6f},{s90[j]:.6f},{frac_same[j]:.4f},{np.median(best_rank[:, j]):.1f}\n")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9.5})
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    ax.fill_between(ranks, b10, b90, color=C_BEST, alpha=0.16, linewidth=0)
    ax.plot(ranks, bmed, color=C_BEST, linewidth=2.0, marker="o", markersize=3.4,
            label=r"best match $\max_i |u_{uc,j}^{\top} u_{c,i}|$")
    ax.fill_between(ranks, s10, s90, color=C_SAME, alpha=0.12, linewidth=0)
    ax.plot(ranks, smed, color=C_SAME, linewidth=1.6, linestyle="--", marker="o", markersize=2.8,
            label=r"same rank $|u_{uc,j}^{\top} u_{c,j}|$")
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0.0, 1.03)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("unconditional eigenvector rank $j$")
    ax.set_ylabel("alignment with the class basis")
    ax.set_title("Best-match alignment of unconditional eigenvectors")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.02, 0.36, f"{n_classes} classes, full conditional basis searched\nsolid: median; shading: 10th$-$90th pct.",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.5, color="#333333")
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"{STEM}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_classes": int(n_classes), "ranks": int(k),
        "median_best_cosine_by_rank": {int(ranks[j]): round(float(bmed[j]), 4) for j in (0, 1, 2, 4, 9, 19, 29, 49)},
        "median_same_rank_cosine_by_rank": {int(ranks[j]): round(float(smed[j]), 4) for j in (0, 1, 2, 4, 9, 19, 29, 49)},
        "median_best_cosine_overall": float(np.median(best)),
        "frac_best_is_same_rank_overall": float((best_rank == ranks[None, :]).mean()),
    }
    (SOURCE / f"{STEM}_provenance.json").write_text(json.dumps({
        "input": str(DATA.relative_to(SOURCE)), "input_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "classes": classes.tolist(), "outputs": [f"{STEM}.png", f"{STEM}.pdf", f"{STEM}_by_rank.csv"], **summary}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
