#!/usr/bin/env python3
"""Appendix figure: best-match eigenvector correspondence between the class and
unconditional bases, both search directions in one figure.

Combines ``best_match_rank_top50`` (conditional -> unconditional: j*(i) =
argmax_j |u_{c,i}^T u_{uc,j}| over the full unconditional basis) and
``uncond_best_match_alignment_top50`` (unconditional -> conditional: i*(j) =
argmax_i |u_{uc,j}^T u_{c,i}| over the full conditional basis) for the same 50
classes and ranks 1-50.

  (a) every class-rank pair in the (conditional rank, unconditional rank) plane:
      circles (i, j*(i)) and triangles (i*(j), j), coloured by the best cosine,
  (b) class median of the best cosine against the rank searched from, for both
      directions (shading: 10th-90th pct.).

Reads ``data/best_match_rank_top50.npz`` and ``data/uncond_best_match_alignment_top50.npz``
and writes ``best_match_combined_top50.{png,pdf}`` to ``app4/``, plus versions
restricted to source ranks 1-20 and 1-10 (``best_match_combined_top20``, ``..._top10``;
the search is still over the full basis, so matched ranks can exceed the cut; by
default these show the conditional -> unconditional direction only; the rank-10
version uses an x-axis up to 15 and a colour range of 0.6-1.0 so the leading ranks are
resolved, panel (b) also shows the same-rank cosine, titles and notes are omitted, and its two panels are also saved separately as
``best_match_combined_top10_a`` and ``..._b``), a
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
from matplotlib.lines import Line2D
import numpy as np

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app4/source/plot_best_match_combined.py').parent
DATA_C2U = SOURCE / "data" / "best_match_rank_top50.npz"
DATA_U2C = SOURCE / "data" / "uncond_best_match_alignment_top50.npz"
STEM = "best_match_combined_top50"
C_C2U, C_U2C, C_SAME = "#4C78A8", "#E28E4B", "#888888"
CMAP = "viridis"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    parser.add_argument("--crop-ranks", type=int, nargs="*", default=(20, 10), help="additional versions restricted to ranks 1..K")
    parser.add_argument("--crop-cond-only", action=argparse.BooleanOptionalAction, default=True,
                        help="draw the cropped versions with the conditional -> unconditional direction only")
    args = parser.parse_args()

    with np.load(DATA_C2U) as d:
        classes_a, ranks, j_star, cos_c2u, same_c2u = d["classes"], d["ranks"], d["best_rank"], d["best_cosine"], d["same_rank_cosine"]
    with np.load(DATA_U2C) as d:
        classes_b, i_star, cos_u2c, same_u2c = d["classes"], d["best_cond_rank"], d["best_cosine"], d["same_rank_cosine"]
    if not np.array_equal(classes_a, classes_b):
        raise ValueError("the two inputs cover different class sets")
    if np.abs(same_c2u - same_u2c).max() > 1e-6:
        raise ValueError("same-rank cosines disagree between the two inputs")
    n_classes, k = j_star.shape
    frac_same_c2u = (j_star == ranks[None]).mean(0)
    frac_same_u2c = (i_star == ranks[None]).mean(0)
    # mutual best matches: j*(i) = j and i*(j) = i
    mutual = np.zeros((n_classes, k), dtype=bool)
    for c in range(n_classes):
        for i in range(k):
            j = j_star[c, i]
            mutual[c, i] = j <= k and i_star[c, j - 1] == i + 1

    q = lambda a: np.quantile(a, [0.1, 0.5, 0.9], axis=0)  # noqa: E731
    c10, cmed, c90 = q(cos_c2u)
    u10, umed, u90 = q(cos_u2c)
    s10, smed, s90 = q(same_c2u)

    with (SOURCE / f"{STEM}_by_rank.csv").open("w") as handle:
        handle.write("rank,n_classes,cond_to_uncond_best_cosine_median,cond_to_uncond_best_cosine_q10,cond_to_uncond_best_cosine_q90,"
                     "cond_to_uncond_frac_same_rank,cond_to_uncond_median_best_rank,"
                     "uncond_to_cond_best_cosine_median,uncond_to_cond_best_cosine_q10,uncond_to_cond_best_cosine_q90,"
                     "uncond_to_cond_frac_same_rank,uncond_to_cond_median_best_rank,same_rank_cosine_median,frac_mutual_best_match\n")
        for r in range(k):
            handle.write(f"{ranks[r]},{n_classes},{cmed[r]:.6f},{c10[r]:.6f},{c90[r]:.6f},{frac_same_c2u[r]:.4f},{np.median(j_star[:, r]):.1f},"
                         f"{umed[r]:.6f},{u10[r]:.6f},{u90[r]:.6f},{frac_same_u2c[r]:.4f},{np.median(i_star[:, r]):.1f},"
                         f"{smed[r]:.6f},{mutual[:, r].mean():.4f}\n")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10.5, "legend.fontsize": 9})

    def draw(kk: int, stem: str, both: bool = True, xmax: float | None = None, cmin: float = 0.0, same_rank: bool = False, clean: bool = False) -> None:
        r = ranks[:kk]
        js, cc = j_star[:, :kk], cos_c2u[:, :kk]           # cond -> uncond, source ranks i <= kk
        is_, cu = i_star[:, :kk], cos_u2c[:, :kk]          # uncond -> cond, source ranks j <= kk
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.05, 1]})
        rng = np.random.default_rng(0)
        jit = lambda shape: np.exp(rng.uniform(-0.035, 0.035, size=shape))  # noqa: E731
        grid = np.broadcast_to(r[None, :], (n_classes, kk)).astype(float)
        lim_hi = (max(js.max(), is_.max(), kk) if both else max(js.max(), kk)) * 1.25
        x_hi = lim_hi if xmax is None else float(xmax)
        sc = ax_a.scatter((grid * jit(grid.shape)).ravel(), (js * jit(grid.shape)).ravel(), c=cc.ravel(), cmap=CMAP, vmin=cmin, vmax=1,
                          s=11 if kk > 20 else 18, marker="o", alpha=0.75, linewidths=0, zorder=2)
        if both:
            ax_a.scatter((is_ * jit(grid.shape)).ravel(), (grid * jit(grid.shape)).ravel(), c=cu.ravel(), cmap=CMAP, vmin=cmin, vmax=1,
                         s=13 if kk > 20 else 21, marker="^", alpha=0.75, linewidths=0, zorder=2)
        ax_a.set_xscale("log")
        ax_a.set_yscale("log")
        ax_a.set_xlim(0.8, x_hi)
        ax_a.set_ylim(0.8, lim_hi)
        yticks = [t for t in (1, 2, 5, 10, 20, 50, 100) if t <= lim_hi]
        xticks = [t for t in (1, 2, 5, 10, 20, 50, 100) if t <= x_hi]
        if xmax is not None and int(xmax) not in xticks:
            xticks.append(int(xmax))
        ax_a.set_xticks(xticks)
        ax_a.set_xticklabels([str(t) for t in xticks])
        ax_a.set_yticks(yticks)
        ax_a.set_yticklabels([str(t) for t in yticks])
        ax_a.minorticks_off()
        ax_a.set_xlabel("conditional eigenvector rank" if clean else "conditional eigenvector rank $i$")
        ax_a.set_ylabel("unconditional eigenvector rank" if clean else "unconditional eigenvector rank $j$")
        if not clean:
            ax_a.set_title(f"(a) best-matching pairs, {'both search directions' if both else 'cond. $\\to$ uncond.'}, ranks 1$-${kk}")
        ax_a.grid(alpha=0.22)
        handles = [Line2D([], [], marker="o", color="#555555", linestyle="", markersize=5, label=r"$(i,\;j^*(i))$: cond. $\to$ uncond.")]
        if both:
            handles.append(Line2D([], [], marker="^", color="#555555", linestyle="", markersize=5.5, label=r"$(i^*(j),\;j)$: uncond. $\to$ cond."))
        if not clean:
            ax_a.legend(handles=handles, frameon=True, framealpha=0.92, edgecolor="none", loc="upper left")
        cbar = fig.colorbar(sc, ax=ax_a, fraction=0.045, pad=0.02, extend="min" if cmin > 0 else "neither")
        cbar.set_label("$|u_{c}^{\\top} u_{uc}|$" if clean else "best cosine $|u_{c}^{\\top} u_{uc}|$")

        ax_b.fill_between(r, c10[:kk], c90[:kk], color=C_C2U, alpha=0.14, linewidth=0)
        ax_b.plot(r, cmed[:kk], color=C_C2U, linewidth=2.0, marker="o", markersize=3.2,
                  label="best matching" if clean else r"cond. $\to$ uncond.: $\max_j|u_{c,i}^{\top}u_{uc,j}|$ vs. $i$")
        if both:
            ax_b.fill_between(r, u10[:kk], u90[:kk], color=C_U2C, alpha=0.14, linewidth=0)
            ax_b.plot(r, umed[:kk], color=C_U2C, linewidth=2.0, marker="^", markersize=3.4, label=r"uncond. $\to$ cond.: $\max_i|u_{uc,j}^{\top}u_{c,i}|$ vs. $j$")
        if same_rank:
            ax_b.fill_between(r, s10[:kk], s90[:kk], color=C_SAME, alpha=0.12, linewidth=0)
            ax_b.plot(r, smed[:kk], color=C_SAME, linewidth=1.6, linestyle="--", marker="o", markersize=2.8,
                      label="same rank" if clean else r"same rank $|u_{c,i}^{\top}u_{uc,i}|$ vs. $i$")
        ax_b.set_xlim(0.5, kk + 0.5)
        ax_b.set_ylim(0, 1.03)
        ax_b.set_xticks([1, 10, 20, 30, 40, 50] if kk > 20 else list(range(1, kk + 1)) if kk <= 10 else [1, 5, 10, 15, 20])
        ax_b.set_xlabel("rank searched from ($i$ or $j$)" if both else "conditional eigenvector rank" if clean else "conditional eigenvector rank $i$")
        ax_b.set_ylabel("$|u_{c}^{\\top} u_{uc}|$" if clean else "best cosine, class median")
        if not clean:
            ax_b.set_title("(b) alignment of the best match")
        ax_b.grid(alpha=0.22)
        note = f"{n_classes} classes, ranks 1$-${kk}\nshading: 10th$-$90th pct." + (f"\nmutual best match: {mutual[:, :kk].mean():.1%}" if both else "")
        if clean:
            ax_b.legend(frameon=False, loc="lower left")
        elif same_rank:
            ax_b.legend(frameon=True, framealpha=0.92, edgecolor="none", loc="center left", bbox_to_anchor=(0.0, 0.5))
            ax_b.text(0.98, 0.5, note, transform=ax_b.transAxes, ha="right", va="center", fontsize=8.3, color="#333333")
        else:
            ax_b.legend(frameon=False, loc="lower left")
            ax_b.text(0.98, 0.04, note, transform=ax_b.transAxes, ha="right", va="bottom", fontsize=8.3, color="#333333")
        for ax in (ax_a, ax_b):
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(args.output_dir / f"{stem}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
        if clean:
            # also save each panel on its own, exactly as drawn in the combined figure
            for ax, suffix in ((ax_a, "a"), (ax_b, "b")):
                extent = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
                if suffix == "a":   # include the colour bar that belongs to panel (a)
                    extent = extent.union([extent, cbar.ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())])
                for ext in ("png", "pdf"):
                    fig.savefig(args.output_dir / f"{stem}_{suffix}.{ext}", dpi=220 if ext == "png" else None,
                                bbox_inches=extent.expanded(1.02, 1.02))
        plt.close(fig)

    draw(k, STEM)
    # rank-10 version: x-axis to 15, colour range 0.6-1.0, same-rank curve in (b), paper styling
    # (no titles, no notes, labels reduced to |u_c^T u_uc|)
    crop_style = {10: {"xmax": 15.0, "cmin": 0.6, "same_rank": True, "clean": True}}
    for kk in args.crop_ranks:
        draw(kk, f"best_match_combined_top{kk}", both=not args.crop_cond_only, **crop_style.get(kk, {}))

    summary = {
        "n_classes": int(n_classes), "ranks": int(k),
        "frac_same_rank_cond_to_uncond": float((j_star == ranks[None]).mean()),
        "frac_same_rank_uncond_to_cond": float((i_star == ranks[None]).mean()),
        "frac_mutual_best_match": float(mutual.mean()),
        "median_best_cosine_cond_to_uncond": float(np.median(cos_c2u)),
        "median_best_cosine_uncond_to_cond": float(np.median(cos_u2c)),
        "median_same_rank_cosine": float(np.median(same_c2u)),
    }
    (SOURCE / f"{STEM}_provenance.json").write_text(json.dumps({
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA_C2U, DATA_U2C)},
        "classes": classes_a.tolist(), "outputs": [f"{STEM}.png", f"{STEM}.pdf", f"{STEM}_by_rank.csv"] + [f"best_match_combined_top{kk}{sfx}.{e}" for kk in args.crop_ranks for sfx in ("", "_a", "_b") for e in ("png", "pdf")], **summary}, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
