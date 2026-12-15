#!/usr/bin/env python3
"""Appendix figure: is the best-matching unconditional eigenvector of each leading
conditional eigenvector the one of the same rank?

Reads ``data/best_match_rank_top50.npz`` (``compute_best_match_rank.py``; 50 classes,
conditional ranks 1-50, best match over the full 12288-vector unconditional basis)
and writes ``best_match_rank_top50.{png,pdf}`` to the parent ``app4`` directory:

  (a) per conditional rank, the share of classes whose best match is the same rank,
      a different rank within the top 50, or a rank beyond 50 (stacked bars);
  (b) best-matching unconditional rank against conditional rank for every class-rank
      pair; points on the diagonal are same-rank matches.

``best_match_rank_top50_by_rank.csv`` (per-rank shares and cosines) and
``best_match_rank_top50_provenance.json`` are written next to this script.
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

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/plot_best_match_rank.py').parent
DATA = SOURCE / "data" / "best_match_rank_top50.npz"
STEM = "best_match_rank_top50"
C_SAME, C_OTHER, C_FAR = "#4C78A8", "#E28E4B", "#B0B0B0"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    args = parser.parse_args()

    with np.load(DATA) as d:
        classes, ranks = d["classes"], d["ranks"]
        best_rank, best_cos, same_cos = d["best_rank"], d["best_cosine"], d["same_rank_cosine"]
    n_classes, k = best_rank.shape
    same = best_rank == ranks[None, :]
    within = (~same) & (best_rank <= k)
    beyond = best_rank > k
    f_same, f_within, f_beyond = same.mean(0), within.mean(0), beyond.mean(0)

    with (SOURCE / f"{STEM}_by_rank.csv").open("w") as handle:
        handle.write("rank,n_classes,frac_same_rank,frac_other_rank_within_top50,frac_beyond_top50,"
                     "median_best_rank,median_abs_rank_offset,median_best_cosine,median_same_rank_cosine\n")
        for i in range(k):
            handle.write(f"{ranks[i]},{n_classes},{f_same[i]:.4f},{f_within[i]:.4f},{f_beyond[i]:.4f},"
                         f"{np.median(best_rank[:, i]):.1f},{np.median(np.abs(best_rank[:, i] - ranks[i])):.1f},"
                         f"{np.median(best_cos[:, i]):.4f},{np.median(same_cos[:, i]):.4f}\n")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    ax_a.bar(ranks, f_same, width=0.8, color=C_SAME, label="same rank ($j^*=i$)")
    ax_a.bar(ranks, f_within, width=0.8, bottom=f_same, color=C_OTHER, label=f"different rank, $j^*\\leq{k}$")
    ax_a.bar(ranks, f_beyond, width=0.8, bottom=f_same + f_within, color=C_FAR, label=f"$j^*>{k}$")
    ax_a.set_xlim(0.4, k + 0.6)
    ax_a.set_ylim(0, 1.0)
    ax_a.set_xticks([1, 10, 20, 30, 40, 50])
    ax_a.set_xlabel("conditional eigenvector rank $i$")
    ax_a.set_ylabel("share of classes")
    ax_a.set_title("(a) rank of the best-matching unconditional eigenvector")
    ax_a.legend(frameon=True, framealpha=0.92, edgecolor="none", loc="upper right", ncol=1,
                title=f"{n_classes} classes; same rank overall {same.mean():.1%} of pairs", title_fontsize=8.5)
    ax_a.grid(axis="y", alpha=0.22)

    rng = np.random.default_rng(0)
    xs = np.broadcast_to(ranks[None, :], best_rank.shape).astype(float) * np.exp(rng.uniform(-0.03, 0.03, size=best_rank.shape))
    ax_b.plot([0.8, k * 1.2], [0.8, k * 1.2], color="#444444", linestyle="--", linewidth=1.0, zorder=1, label="$j^*=i$")
    ax_b.scatter(xs[~same], best_rank[~same], s=9, color=C_OTHER, alpha=0.55, linewidths=0, label="different rank", zorder=2)
    ax_b.scatter(xs[same], best_rank[same], s=9, color=C_SAME, alpha=0.8, linewidths=0, label="same rank", zorder=3)
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(0.8, k * 1.2)
    ax_b.set_ylim(0.8, best_rank.max() * 1.2)
    ticks = [1, 2, 5, 10, 20, 50]
    ax_b.set_xticks(ticks)
    ax_b.set_xticklabels([str(t) for t in ticks])
    ax_b.set_yticks(ticks + [100])
    ax_b.set_yticklabels([str(t) for t in ticks + [100]])
    ax_b.minorticks_off()
    ax_b.set_xlabel("conditional eigenvector rank $i$")
    ax_b.set_ylabel(r"best-matching unconditional rank $j^*$")
    ax_b.set_title(r"(b) $j^* = \arg\max_j |u_{c,i}^{\top}u_{uc,j}|$ per class-rank pair")
    ax_b.legend(frameon=False, loc="lower right")
    ax_b.grid(alpha=0.22)
    for ax in (ax_a, ax_b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.output_dir / f"{STEM}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "n_classes": int(n_classes), "ranks": int(k), "unconditional_basis_size": 12288,
        "frac_same_rank_overall": float(same.mean()),
        "frac_same_rank_by_rank_1_to_10": [float(v) for v in f_same[:10]],
        "frac_best_within_top50": float((best_rank <= k).mean()),
        "max_best_rank": int(best_rank.max()),
        "median_best_cosine_overall": float(np.median(best_cos)),
        "median_same_rank_cosine_overall": float(np.median(same_cos)),
    }
    (SOURCE / f"{STEM}_provenance.json").write_text(json.dumps({
        "input": str(DATA.relative_to(SOURCE)), "input_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "classes": classes.tolist(), "outputs": [f"{STEM}.png", f"{STEM}.pdf", f"{STEM}_by_rank.csv"], **summary}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
