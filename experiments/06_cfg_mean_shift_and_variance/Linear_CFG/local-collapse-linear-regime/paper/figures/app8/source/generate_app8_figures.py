#!/usr/bin/env python3
"""Appendix 8 figures: one-sided saturation change vs. top-1 eigenvector component change under CFG.

Reads the per-class caches in data/cache (produced by measure.py: saturation pixel counts and
top-25 covariance-eigenvector projections of the final w1/w2/w3 images) and produces
  ../quadrant_counts_top1.{png,pdf}
  ../scatter_dS_vs_dT_top1_thr5pp.{png,pdf}
  ../per_class_top1_thr5pp.{png,pdf}
plus data/tables/quadrant_summary.csv and data/tables/per_class_top1_thr5pp.csv.
Default: w1 -> w2 only. `--comparisons w3 --outdir ../tmp/w1_w3_only --tabdir ../tmp/w1_w3_only`
produces the w1 -> w3 counterpart; `--comparisons w2 w3` puts both side by side.

Definitions (per sample = (class, seed)):
  S_w = 100 * ris_pixels / 4096 if saturation is one-sided (max(B,W) > 0, 100*min(B,W) < 5*max(B,W)), else 0
        (--saturation whole: S_w = 100 * ris_pixels / 4096 for every sample, one- and two-sided alike)
  T_w = |u_1^T (x_final - mu_c)| / sqrt(lambda_1)
  dS = S_w - S_w1 (pp),  dT = T_w - T_w1;  eligible if |dS| >= threshold.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app8/source/generate_app8_figures.py').parent
CACHE = ROOT / "data/cache"
TAB = ROOT / "data/tables"
FIG = ROOT.parent
TAB.mkdir(parents=True, exist_ok=True)
NPIX = 4096
COMPARISONS = (("w1", "w2"),)   # overridden by --comparisons
THRESHOLDS = (3.0, 5.0)
K = 1
SCATTER_THR = 5.0
QUAD_SUFFIX = ""
TITLES = False   # --titles restores figure and panel titles
PER_CLASS_LEGEND = "upper left"   # or any matplotlib loc, or "none"
SATURATION = "one_sided"          # "one_sided": S = area if one-sided else 0; "whole": S = total saturated area
RATIO_PCT = 5.0
RNG = np.random.default_rng(20260922)

C_UP_UP, C_UP_DOWN, C_DOWN_UP, C_DOWN_DOWN = "#c2410c", "#f59e0b", "#0e7490", "#2563eb"
QUAD_COLORS = {("up", "up"): C_UP_UP, ("up", "down"): C_UP_DOWN,
               ("down", "up"): C_DOWN_UP, ("down", "down"): C_DOWN_DOWN}
ARROW = {"up": "↑", "down": "↓"}


def load_all() -> dict:
    files = sorted(CACHE.glob("class_*.npz"))
    assert len(files) == 50, f"expected 50 cached classes, found {len(files)}"
    classes, counts, proj, eig = [], [], [], []
    for f in files:
        with np.load(f, allow_pickle=False) as d:
            assert list(d["weights"]) == ["w1", "w2", "w3"] and float(d["alpha"]) == 0.95
            np.testing.assert_array_equal(d["seeds"], np.arange(10000))
            classes.append(int(d["class_idx"]))
            counts.append(d["counts"].astype(np.int64))
            proj.append(d["projection"].astype(np.float64))
            eig.append(d["eigenvalues"].astype(np.float64))
    counts, proj, eig = np.stack(counts, 1), np.stack(proj, 1), np.stack(eig)
    assert (counts[..., 1:].sum(-1) <= counts[..., 0]).all()
    return dict(classes=np.array(classes), counts=counts, proj=proj, eig=eig)


def build_frame(data: dict) -> pd.DataFrame:
    counts, proj, eig, classes = data["counts"], data["proj"], data["eig"], data["classes"]
    major = counts[..., 1:].max(-1)
    minor = counts[..., 1:].min(-1)
    one = (major > 0) & (100 * minor < RATIO_PCT * major)
    area = 100.0 * counts[..., 0] / NPIX                          # all saturated pixels, pp
    S = area * one if SATURATION == "one_sided" else area          # (3, C, N)
    T = np.abs(proj[..., 0]) / np.sqrt(eig[None, :, 0, None])     # (3, C, N)
    C, N = S.shape[1:]
    widx = {"w1": 0, "w2": 1, "w3": 2}
    rows = []
    for w1, w in COMPARISONS:
        a, b = widx[w1], widx[w]
        rows.append(pd.DataFrame(dict(
            comparison=f"{w1}->{w}", class_idx=np.repeat(classes, N), seed=np.tile(np.arange(N), C),
            S_w1=S[a].ravel(), S_w=S[b].ravel(), dS=(S[b] - S[a]).ravel(),
            T_w1=T[a].ravel(), T_w=T[b].ravel(), dT=(T[b] - T[a]).ravel())))
    return pd.concat(rows, ignore_index=True)


def quadrant_table(d: pd.DataFrame, thr: float) -> dict:
    sel = d[np.abs(d.dS) >= thr]
    out = dict(n_eligible=int(len(sel)), n_total=int(len(d)))
    for s_dir, s_mask in (("up", sel.dS >= thr), ("down", sel.dS <= -thr)):
        n_s = int(s_mask.sum())
        for t_dir, t_mask in (("up", sel.dT > 0), ("down", sel.dT < 0)):
            n = int((s_mask & t_mask).sum())
            out[f"S_{s_dir}__T_{t_dir}"] = dict(count=n, pct_within_S=100 * n / n_s if n_s else np.nan)
        out[f"S_{s_dir}__T_tie"] = int((s_mask & (sel.dT == 0)).sum())
    out["spearman"] = float(stats.spearmanr(sel.dS, sel.dT).statistic)
    out["pearson"] = float(stats.pearsonr(sel.dS, sel.dT).statistic)
    out["median_dT_S_up"] = float(sel.dT[sel.dS >= thr].median())
    out["median_dT_S_down"] = float(sel.dT[sel.dS <= -thr].median())
    return out


def save(fig, stem):
    fig.savefig(FIG / f"{stem}.png", dpi=170)
    fig.savefig(FIG / f"{stem}.pdf")
    plt.close(fig)


def plot_quadrant_grid(summary: dict):
    fig, axes = plt.subplots(len(THRESHOLDS), len(COMPARISONS), figsize=(4.8 * len(COMPARISONS) + 1.2, 4.2 * len(THRESHOLDS)), squeeze=False)
    cmap = LinearSegmentedColormap.from_list("q", ["#f8fafc", "#94a3b8", "#1e293b"])
    for i, thr in enumerate(THRESHOLDS):
        for j, (w1, w) in enumerate(COMPARISONS):
            ax = axes[i, j]
            q = summary[f"{w1}->{w}"][thr]
            mat = np.array([[q["S_up__T_up"]["count"], q["S_up__T_down"]["count"]],
                            [q["S_down__T_up"]["count"], q["S_down__T_down"]["count"]]], float)
            pct = np.array([[q["S_up__T_up"]["pct_within_S"], q["S_up__T_down"]["pct_within_S"]],
                            [q["S_down__T_up"]["pct_within_S"], q["S_down__T_down"]["pct_within_S"]]])
            ax.imshow(mat / max(mat.max(), 1), cmap=cmap, vmin=0, vmax=1)
            for r in range(2):
                for c in range(2):
                    color = "white" if mat[r, c] > 0.55 * mat.max() else "#0f172a"
                    ax.text(c, r, f"{int(mat[r, c]):,}\n({pct[r, c]:.1f}% of row)", ha="center", va="center",
                            fontsize=11, color=color, fontweight="bold")
            ax.set_xticks([0, 1], [r"$|u_1^\top(x-\mu)|$ ↑", r"$|u_1^\top(x-\mu)|$ ↓"])
            ax.set_yticks([0, 1], ["Sat. Area ↑", "Sat. Area ↓"])
            if TITLES: ax.set_title(f"{w1} → {w}   (n = {q['n_eligible']:,} / {q['n_total']:,} eligible)", fontsize=11)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    if TITLES: fig.suptitle(f"One-sided saturation change × top-{K} eigenvector component change\n"
                 f"(T = |u₁ᵀ(x−μ)|/√λ₁ of the final image; 50 classes × 10,000 seeds)", fontsize=12)
    fig.tight_layout()
    save(fig, f"quadrant_counts_top{K}{QUAD_SUFFIX}")


def plot_scatter(df: pd.DataFrame, thr: float):
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(6.5 * len(COMPARISONS), 5.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (w1, w) in zip(axes, COMPARISONS):
        d = df[df.comparison == f"{w1}->{w}"]
        rest = d[np.abs(d.dS) < thr]
        if len(rest) > 60000:
            rest = rest.iloc[RNG.choice(len(rest), 60000, replace=False)]
        ax.scatter(rest.dS, rest.dT, s=2, c="#cbd5e1", alpha=0.35, rasterized=True, lw=0,
                   label=f"|ΔS| < {thr:g} pp")
        sel = d[np.abs(d.dS) >= thr]
        for (sd, td), color in QUAD_COLORS.items():
            m = ((sel.dS > 0) if sd == "up" else (sel.dS < 0)) & ((sel.dT > 0) if td == "up" else (sel.dT < 0))
            ax.scatter(sel.dS[m], sel.dT[m], s=5, c=color, alpha=0.55, rasterized=True, lw=0,
                       label=f"sat {ARROW[sd]}, top-{K} {ARROW[td]}  (n={int(m.sum()):,})")
        ax.axhline(0, color="#64748b", lw=0.8)
        ax.axvline(thr, color="#64748b", lw=0.8, ls="--")
        ax.axvline(-thr, color="#64748b", lw=0.8, ls="--")
        rho = stats.spearmanr(sel.dS, sel.dT).statistic
        if TITLES: ax.set_title(f"{w1} → {w}   (Spearman ρ over |ΔS| ≥ {thr:g} pp: {rho:+.3f})", fontsize=11)
        ax.set_xlabel("Δ saturated area (pp)")
        ax.legend(fontsize=8, loc="upper left", markerscale=3, frameon=False)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Δ |u₁ᵀ(x−μ)| / √λ₁")
    if TITLES: fig.suptitle(f"Per-sample change in one-sided saturation vs change in top-{K} eigenvector component "
                 f"(50 classes × 10,000 seeds)", fontsize=12)
    fig.tight_layout()
    save(fig, f"scatter_dS_vs_dT_top{K}_thr{thr:g}pp")


def per_class_table(df: pd.DataFrame, thr: float) -> pd.DataFrame:
    rows = []
    for comp, g in df.groupby("comparison"):
        for cid, gc in g.groupby("class_idx"):
            up, dn = gc[gc.dS >= thr], gc[gc.dS <= -thr]
            rows.append(dict(comparison=comp, class_idx=cid,
                             n_S_up=len(up), n_S_up_T_up=int((up.dT > 0).sum()), n_S_up_T_down=int((up.dT < 0).sum()),
                             n_S_down=len(dn), n_S_down_T_up=int((dn.dT > 0).sum()), n_S_down_T_down=int((dn.dT < 0).sum()),
                             frac_T_up_given_S_up=(up.dT > 0).mean() if len(up) else np.nan,
                             frac_T_up_given_S_down=(dn.dT > 0).mean() if len(dn) else np.nan,
                             mean_dT_all=gc.dT.mean(), mean_dS_all=gc.dS.mean()))
    return pd.DataFrame(rows)


def plot_per_class(pc: pd.DataFrame, thr: float):
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(7 * len(COMPARISONS), 4.6), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, comp in zip(axes, [f"{a}->{b}" for a, b in COMPARISONS]):
        g = pc[pc.comparison == comp].sort_values("class_idx")
        x = np.arange(len(g))
        ax.bar(x - 0.2, 100 * g.frac_T_up_given_S_up, 0.4, color=C_UP_UP, label=f"P(top-{K} ↑ | Sat. Area ↑)")
        ax.bar(x + 0.2, 100 * g.frac_T_up_given_S_down, 0.4, color=C_DOWN_UP, label=f"P(top-{K} ↑ | Sat. Area ↓)")
        ax.axhline(50, color="#64748b", lw=0.8, ls="--")
        ax.set_xticks(x, g.class_idx, rotation=90, fontsize=7)
        if TITLES: ax.set_title(comp.replace("->", " → "), fontsize=11)
        ax.set_xlabel("class")
        ax.grid(axis="y", alpha=0.25)
        if PER_CLASS_LEGEND != "none":
            ax.legend(fontsize=8, frameon=False, loc=PER_CLASS_LEGEND)
    axes[0].set_ylabel(r"% of samples with $|u_1^\top(x-\mu)|$ ↑")
    axes[0].set_ylim(0, 100)
    if TITLES: fig.suptitle(f"Per-class share of top-{K} component increases among saturation-changed samples (|ΔS| ≥ {thr:g} pp)")
    fig.tight_layout()
    save(fig, f"per_class_top{K}_thr{thr:g}pp")


def main():
    global COMPARISONS, FIG, TAB
    ap = argparse.ArgumentParser()
    ap.add_argument("--comparisons", nargs="+", default=["w2"], help="target weights compared against w1 (default: w2)")
    ap.add_argument("--outdir", type=Path, default=FIG, help="figure output directory (default: app8/)")
    ap.add_argument("--tabdir", type=Path, default=TAB, help="table output directory")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[3.0, 5.0], help="|dS| thresholds (pp) for the quadrant grid")
    ap.add_argument("--scatter-thr", type=float, default=5.0, help="|dS| threshold (pp) for scatter and per-class figures")
    ap.add_argument("--titles", action="store_true", help="draw figure and panel titles (off by default)")
    ap.add_argument("--per-class-legend", default="upper left", help='legend location in the per-class figure, or "none"')
    ap.add_argument("--saturation", choices=("one_sided", "whole"), default="one_sided",
                    help="one_sided: S is the saturated area only for one-sided samples (else 0); whole: S is the total saturated area (one- and two-sided)")
    args = ap.parse_args()
    global THRESHOLDS, SCATTER_THR, QUAD_SUFFIX, TITLES, PER_CLASS_LEGEND, SATURATION
    TITLES = args.titles
    SATURATION = args.saturation
    PER_CLASS_LEGEND = args.per_class_legend
    THRESHOLDS, SCATTER_THR = tuple(args.thresholds), args.scatter_thr
    # default grid (3, 5 pp) keeps the bare name; any other threshold set is suffixed, e.g. _thr10pp
    QUAD_SUFFIX = "" if THRESHOLDS == (3.0, 5.0) else "_thr" + "_".join(f"{t:g}" for t in THRESHOLDS) + "pp"
    COMPARISONS = tuple(("w1", w) for w in args.comparisons)
    FIG, TAB = args.outdir, args.tabdir
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    df = build_frame(load_all())
    summary = {f"{w1}->{w}": {thr: quadrant_table(df[df.comparison == f"{w1}->{w}"], thr) for thr in THRESHOLDS}
               for w1, w in COMPARISONS}
    flat = [dict(comparison=c, threshold_pp=thr, T_definition=f"k{K}", n_eligible=q["n_eligible"],
                 S_up_T_up=q["S_up__T_up"]["count"], S_up_T_down=q["S_up__T_down"]["count"],
                 pct_T_up_given_S_up=q["S_up__T_up"]["pct_within_S"],
                 S_down_T_up=q["S_down__T_up"]["count"], S_down_T_down=q["S_down__T_down"]["count"],
                 pct_T_up_given_S_down=q["S_down__T_up"]["pct_within_S"],
                 spearman=q["spearman"], pearson=q["pearson"],
                 median_dT_S_up=q["median_dT_S_up"], median_dT_S_down=q["median_dT_S_down"])
            for c, s in summary.items() for thr, q in s.items()]
    pd.DataFrame(flat).to_csv(TAB / f"quadrant_summary{QUAD_SUFFIX}.csv", index=False)
    plot_quadrant_grid(summary)
    plot_scatter(df, SCATTER_THR)
    pc = per_class_table(df, SCATTER_THR)
    pc.to_csv(TAB / f"per_class_top{K}_thr{SCATTER_THR:g}pp.csv", index=False)
    plot_per_class(pc, SCATTER_THR)
    print(pd.DataFrame(flat).to_string(index=False))


if __name__ == "__main__":
    main()
