#!/usr/bin/env python3
"""Two single-panel candidates that show the best-matching pair and its alignment
together (conditional -> unconditional direction, 50 classes, ranks 1-50).

A  ``best_match_alignment_offset_top50``: x = conditional rank i, y = best cosine
   max_j |u_{c,i}^T u_{uc,j}|, one point per class-rank pair coloured by the matched
   rank offset log2(j*(i)/i) (neutral = same rank, warm = matched to a lower
   unconditional rank, cool = to a higher one) and the class median as a black line.

B  ``overlap_matrix_top50``: class-mean cosine matrix mean_c |u_{c,i}^T u_{uc,j}| for
   i, j = 1..50 as a heatmap, with the class-median best match j*(i) marked per
   conditional rank.  Brightness = alignment, position = pairing.  Crops to ranks
   1-20 and 1-10 (``overlap_matrix_top20``, ``overlap_matrix_top10``) are written as
   well, with the diagonal j = i drawn.

Inputs: ``data/best_match_rank_top50.npz``, ``data/overlap_matrix_top50.npz``.
Outputs go to ``app4/`` as PNG and PDF; a provenance record is written here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/plot_best_match_single_panel.py').parent
DATA_BM = SOURCE / "data" / "best_match_rank_top50.npz"
DATA_OV = SOURCE / "data" / "overlap_matrix_top50.npz"
STEM_A = "best_match_alignment_offset_top50"
STEM_B = "overlap_matrix_top50"


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    parser.add_argument("--matrix-ranks", type=int, nargs="*", default=(20, 10),
                        help="additional overlap-matrix crops (with the diagonal drawn)")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9})

    with np.load(DATA_BM) as d:
        classes, ranks, j_star, best, same = d["classes"], d["ranks"], d["best_rank"], d["best_cosine"], d["same_rank_cosine"]
    n_classes, k = best.shape
    offset = np.log2(j_star / ranks[None, :])
    med = np.median(best, axis=0)
    smed = np.median(same, axis=0)

    # ---- A: alignment vs rank, colour = matched-rank offset
    fig, ax = plt.subplots(figsize=(7.0, 4.1))
    rng = np.random.default_rng(0)
    xs = np.broadcast_to(ranks[None, :], best.shape) + rng.uniform(-0.28, 0.28, size=best.shape)
    norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=2.0)
    order = np.argsort(np.abs(offset).ravel())          # same-rank (neutral) points drawn first
    sc = ax.scatter(xs.ravel()[order], best.ravel()[order], c=np.clip(offset.ravel()[order], -2, 2), cmap="coolwarm", norm=norm,
                    s=12, alpha=0.8, linewidths=0, zorder=2)
    ax.plot(ranks, med, color="#222222", linewidth=2.0, zorder=3, label="class median of the best cosine")
    ax.set_xlim(0.3, k + 0.7)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([1, 10, 20, 30, 40, 50])
    ax.set_xlabel("conditional eigenvector rank $i$")
    ax.set_ylabel(r"best cosine $\max_j |u_{c,i}^{\top} u_{uc,j}|$")
    ax.set_title("Best-matching unconditional eigenvector: alignment and rank offset")
    ax.grid(alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", loc="center left", bbox_to_anchor=(0.0, 0.3))
    cbar = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02, ticks=[-2, -1, 0, 1, 2])
    cbar.set_label(r"matched rank offset $\log_2 (j^*(i)/i)$")
    cbar.ax.set_yticklabels([r"$\leq -2$ ($j^*\leq i/4$)", "$-1$", "0", "$+1$", r"$\geq 2$ ($j^*\geq 4i$)"], fontsize=8)
    ax.text(0.98, 0.97, f"{n_classes} classes, one point per class-rank pair",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#333333")
    fig.tight_layout()
    save(fig, args.output_dir, STEM_A)

    # ---- B: class-mean overlap matrix with the median best match marked
    with np.load(DATA_OV) as d:
        if not np.array_equal(d["classes"], classes):
            raise ValueError("overlap matrix covers a different class set")
        overlap_mean = d["overlap_mean"]
    med_j = np.median(j_star, axis=0)
    for kk in (k, *args.matrix_ranks):
        stem = STEM_B if kk == k else f"overlap_matrix_top{kk}"
        sub = overlap_mean[:kk, :kk]
        fig, ax = plt.subplots(figsize=(6.2, 5.4))
        im = ax.imshow(sub.T, origin="lower", cmap="viridis", vmin=0, vmax=1,
                       extent=(0.5, kk + 0.5, 0.5, kk + 0.5), interpolation="nearest")
        if kk != k:
            ax.plot([0.5, kk + 0.5], [0.5, kk + 0.5], color="white", linestyle=":", linewidth=1.0, alpha=0.9, label="diagonal $j=i$")
        inside = (ranks <= kk) & (med_j <= kk)
        ax.scatter(ranks[inside], med_j[inside], s=16 if kk == k else 30, facecolors="none", edgecolors="white", linewidths=1.0,
                   label=r"class-median best match $j^*(i)$")
        ax.set_xlim(0.5, kk + 0.5)
        ax.set_ylim(0.5, kk + 0.5)
        ticks = [1, 10, 20, 30, 40, 50] if kk >= 30 else list(range(1, kk + 1)) if kk <= 20 else [1, 5, 10, 15, 20, 25]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xlabel("conditional eigenvector rank $i$")
        ax.set_ylabel("unconditional eigenvector rank $j$")
        ax.set_title(rf"Class-mean alignment $\overline{{|u_{{c,i}}^{{\top}} u_{{uc,j}}|}}$, ranks 1$-${kk}")
        ax.legend(frameon=True, framealpha=0.85, edgecolor="none", loc="upper left", fontsize=8.5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(f"mean absolute cosine over {n_classes} classes")
        fig.tight_layout()
        save(fig, args.output_dir, stem)

    prov = {"inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA_BM, DATA_OV)},
            "classes": classes.tolist(), "outputs": [f"{STEM_A}.png", f"{STEM_A}.pdf", f"{STEM_B}.png", f"{STEM_B}.pdf"] + [f"overlap_matrix_top{kk}.{e}" for kk in args.matrix_ranks for e in ("png", "pdf")],
            "overlap_mean_diag_1_to_10": [round(float(overlap_mean[i, i]), 4) for i in range(10)],
            "overlap_mean_max_offdiag": float(np.max(overlap_mean - np.diag(np.diag(overlap_mean))))}
    (SOURCE / "best_match_single_panel_provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({k_: v for k_, v in prov.items() if k_ not in ("inputs", "classes")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
