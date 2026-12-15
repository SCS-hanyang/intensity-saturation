#!/usr/bin/env python3
"""One-sided saturation change vs. top-eigenvector component change under CFG (w1 -> w2, w1 -> w3).

Per sample (class, seed):
  S_w  = one-sided saturation area in percentage points:
         100 * ris_pixels / 4096 if the sample's saturation is one-sided
         (max(B,W) > 0 and 20*min(B,W) < max(B,W)), else 0.
  T_w  = top-eigenvector component magnitude of the final image:
         k=1 : |u_1^T (x - mu)| / sqrt(lambda_1)
         k=5 : sqrt(sum_{i<=5} (u_i^T (x - mu))^2 / lambda_i)
  dS = S_w - S_w1,  dT = T_w - T_w1.
Samples with |dS| >= 3 pp (or 5 pp) are classified into a 2x2 table
(dS up/down) x (dT up/down), counted, visualised and scattered.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path('/path/to/workspace/Linear_CFG/edm/correlation_with_saturation_and_top_eigenvector_in_CFG/analyze.py').parent
CACHE = ROOT / "results/cache"
DATA = Path("/path/to/outputs/Covariance_ImageNetGenerated")
FIG = ROOT / "results/figures"
TAB = ROOT / "results/tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
NPIX = 4096
COMPARISONS = (("w1", "w2"), ("w1", "w3"))
THRESHOLDS = (3.0, 5.0)
KS = (1, 5)
RATIO_PCT = 5.0            # minor/major < 5 %  -> one-sided
RNG = np.random.default_rng(20260922)

# colour tokens (colour-blind safe, distinct in light/dark)
C_UP_UP = "#c2410c"      # S up, T up
C_UP_DOWN = "#f59e0b"    # S up, T down
C_DOWN_UP = "#0e7490"    # S down, T up
C_DOWN_DOWN = "#2563eb"  # S down, T down
QUAD_COLORS = {("up", "up"): C_UP_UP, ("up", "down"): C_UP_DOWN,
               ("down", "up"): C_DOWN_UP, ("down", "down"): C_DOWN_DOWN}
QUAD_LABEL = {"up": "↑", "down": "↓"}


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
    counts = np.stack(counts, 1)        # (3 weights, C, N, 3)
    proj = np.stack(proj, 1)            # (3, C, N, 25)
    eig = np.stack(eig)                 # (C, 25)
    assert (counts[..., 1:].sum(-1) <= counts[..., 0]).all()
    return dict(classes=np.array(classes), counts=counts, proj=proj, eig=eig)


def one_sided_area(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (one-sided saturation area in pp, type code) for counts[..., (ris, white, black)]."""
    major = counts[..., 1:].max(-1)
    minor = counts[..., 1:].min(-1)
    one = (major > 0) & (100 * minor < RATIO_PCT * major)
    two = (major > 0) & ~one
    typ = np.where(major == 0, 0, np.where(one, 1, 2))   # 0 none, 1 one-sided, 2 two-sided
    area = 100.0 * counts[..., 0] / NPIX
    return area * one, typ


def top_component(proj: np.ndarray, eig: np.ndarray, k: int) -> np.ndarray:
    z = proj[..., :k] / np.sqrt(eig[None, :, None, :k])
    return np.sqrt((z ** 2).sum(-1))


def build_frame(data: dict) -> pd.DataFrame:
    counts, proj, eig, classes = data["counts"], data["proj"], data["eig"], data["classes"]
    widx = {"w1": 0, "w2": 1, "w3": 2}
    S, typ = one_sided_area(counts)                       # (3, C, N)
    area = 100.0 * counts[..., 0] / NPIX
    T = {k: top_component(proj, eig, k) for k in KS}
    absp1 = np.abs(proj[..., 0])
    C, N = S.shape[1:]
    rows = []
    for w1, w in COMPARISONS:
        a, b = widx[w1], widx[w]
        df = pd.DataFrame(dict(
            comparison=f"{w1}->{w}",
            class_idx=np.repeat(classes, N), seed=np.tile(np.arange(N), C),
            S_w1=S[a].ravel(), S_w=S[b].ravel(), dS=(S[b] - S[a]).ravel(),
            area_w1=area[a].ravel(), area_w=area[b].ravel(),
            type_w1=typ[a].ravel(), type_w=typ[b].ravel(),
            white_w1=counts[a, ..., 1].ravel(), black_w1=counts[a, ..., 2].ravel(),
            white_w=counts[b, ..., 1].ravel(), black_w=counts[b, ..., 2].ravel(),
            p1_w1=proj[a, ..., 0].ravel(), p1_w=proj[b, ..., 0].ravel(),
            d_absp1_raw=(absp1[b] - absp1[a]).ravel(),
        ))
        for k in KS:
            df[f"T{k}_w1"] = T[k][a].ravel()
            df[f"T{k}_w"] = T[k][b].ravel()
            df[f"dT{k}"] = (T[k][b] - T[k][a]).ravel()
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def quadrant_table(df: pd.DataFrame, thr: float, k: int) -> dict:
    sel = df[np.abs(df.dS) >= thr]
    dT = sel[f"dT{k}"]
    out = {}
    for s_dir, s_mask in (("up", sel.dS >= thr), ("down", sel.dS <= -thr)):
        n_s = int(s_mask.sum())
        for t_dir, t_mask in (("up", dT > 0), ("down", dT < 0)):
            n = int((s_mask & t_mask).sum())
            out[f"S_{s_dir}__T_{t_dir}"] = dict(count=n, pct_within_S=(100 * n / n_s) if n_s else float("nan"))
        out[f"S_{s_dir}__T_tie"] = int((s_mask & (dT == 0)).sum())
        out[f"S_{s_dir}__n"] = n_s
    out["n_eligible"] = int(len(sel))
    out["n_total"] = int(len(df))
    if len(sel) > 2:
        out["spearman_dS_dT"] = float(stats.spearmanr(sel.dS, dT).statistic)
        out["pearson_dS_dT"] = float(stats.pearsonr(sel.dS, dT).statistic)
        out["mean_dT_S_up"] = float(dT[sel.dS >= thr].mean())
        out["mean_dT_S_down"] = float(dT[sel.dS <= -thr].mean())
        out["median_dT_S_up"] = float(dT[sel.dS >= thr].median())
        out["median_dT_S_down"] = float(dT[sel.dS <= -thr].median())
    return out


def plot_quadrant_grid(df: pd.DataFrame, k: int, summary: dict):
    fig, axes = plt.subplots(len(THRESHOLDS), len(COMPARISONS), figsize=(9.6, 8.4))
    cmap = LinearSegmentedColormap.from_list("q", ["#f8fafc", "#94a3b8", "#1e293b"])
    for i, thr in enumerate(THRESHOLDS):
        for j, (w1, w) in enumerate(COMPARISONS):
            ax = axes[i, j]
            comp = f"{w1}->{w}"
            q = summary[comp][f"thr{thr:g}"][f"k{k}"]
            mat = np.array([[q["S_up__T_up"]["count"], q["S_up__T_down"]["count"]],
                            [q["S_down__T_up"]["count"], q["S_down__T_down"]["count"]]], float)
            pct = np.array([[q["S_up__T_up"]["pct_within_S"], q["S_up__T_down"]["pct_within_S"]],
                            [q["S_down__T_up"]["pct_within_S"], q["S_down__T_down"]["pct_within_S"]]])
            ax.imshow(mat / max(mat.max(), 1), cmap=cmap, vmin=0, vmax=1)
            for r in range(2):
                for c in range(2):
                    color = "white" if mat[r, c] > 0.55 * mat.max() else "#0f172a"
                    ax.text(c, r, f"{int(mat[r, c]):,}\n({pct[r, c]:.1f}% of row)",
                            ha="center", va="center", fontsize=11, color=color, fontweight="bold")
            ax.set_xticks([0, 1], [f"top-{k} comp. ↑", f"top-{k} comp. ↓"])
            ax.set_yticks([0, 1], [f"one-sided sat.\n≥ +{thr:g} pp", f"one-sided sat.\n≤ −{thr:g} pp"])
            ax.set_title(f"{w1} → {w}   (n = {q['n_eligible']:,} / {q['n_total']:,} eligible)", fontsize=11)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
    tname = "|u₁ᵀ(x−μ)|/√λ₁" if k == 1 else "‖(uᵢᵀ(x−μ)/√λᵢ)ᵢ₌₁..₅‖"
    fig.suptitle(f"One-sided saturation change × top-{k} eigenvector component change\n"
                 f"(T = {tname} of the final image; 50 classes × 10,000 seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"quadrant_counts_top{k}.png", dpi=170)
    fig.savefig(FIG / f"quadrant_counts_top{k}.pdf")
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, k: int, thr: float):
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(13, 5.6), sharey=True)
    col = f"dT{k}"
    for ax, (w1, w) in zip(axes, COMPARISONS):
        comp = f"{w1}->{w}"
        d = df[df.comparison == comp]
        rest = d[np.abs(d.dS) < thr]
        if len(rest) > 60000:
            rest = rest.iloc[RNG.choice(len(rest), 60000, replace=False)]
        ax.scatter(rest.dS, rest[col], s=2, c="#cbd5e1", alpha=0.35, rasterized=True, lw=0,
                   label=f"|ΔS| < {thr:g} pp (subsampled)")
        sel = d[np.abs(d.dS) >= thr]
        for (sd, td), color in QUAD_COLORS.items():
            m = ((sel.dS > 0) if sd == "up" else (sel.dS < 0)) & ((sel[col] > 0) if td == "up" else (sel[col] < 0))
            ax.scatter(sel.dS[m], sel[col][m], s=5, c=color, alpha=0.55, rasterized=True, lw=0,
                       label=f"sat {QUAD_LABEL[sd]}, top-{k} {QUAD_LABEL[td]}  (n={int(m.sum()):,})")
        ax.axhline(0, color="#64748b", lw=0.8)
        ax.axvline(thr, color="#64748b", lw=0.8, ls="--")
        ax.axvline(-thr, color="#64748b", lw=0.8, ls="--")
        rho = stats.spearmanr(sel.dS, sel[col]).statistic if len(sel) > 2 else np.nan
        ax.set_title(f"{w1} → {w}   (Spearman ρ over |ΔS| ≥ {thr:g} pp: {rho:+.3f})", fontsize=11)
        ax.set_xlabel("Δ one-sided saturation area (pp)   [S_w − S_w1]")
        ax.legend(fontsize=8, loc="upper left", markerscale=3, frameon=False)
        ax.grid(alpha=0.25)
    ylabel = "Δ |u₁ᵀ(x−μ)| / √λ₁" if k == 1 else "Δ ‖standardised top-5 projection‖"
    axes[0].set_ylabel(ylabel)
    fig.suptitle(f"Per-sample change in one-sided saturation vs change in top-{k} eigenvector component "
                 f"(50 classes × 10,000 seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"scatter_dS_vs_dT_top{k}_thr{thr:g}pp.png", dpi=170)
    fig.savefig(FIG / f"scatter_dS_vs_dT_top{k}_thr{thr:g}pp.pdf")
    plt.close(fig)


def plot_scatter_zoom(df: pd.DataFrame, k: int, thr: float):
    """Eligible samples only, symmetric-log-ish view with marginal medians."""
    fig, axes = plt.subplots(1, len(COMPARISONS), figsize=(13, 5.6), sharey=True)
    col = f"dT{k}"
    for ax, (w1, w) in zip(axes, COMPARISONS):
        comp = f"{w1}->{w}"
        d = df[(df.comparison == comp) & (np.abs(df.dS) >= thr)]
        hb = ax.hexbin(d.dS, d[col], gridsize=70, bins="log", cmap="Blues", mincnt=1, linewidths=0.1)
        ax.axhline(0, color="#dc2626", lw=1)
        # binned median of dT along dS
        edges = np.arange(np.floor(d.dS.min()), np.ceil(d.dS.max()) + 2, 2.0)
        idx = np.digitize(d.dS, edges)
        cx, cy = [], []
        for b in np.unique(idx):
            m = idx == b
            if m.sum() >= 30:
                cx.append(d.dS[m].median()); cy.append(d[col][m].median())
        ax.plot(cx, cy, "o-", color="#dc2626", ms=3, lw=1.2, label="binned median ΔT (≥30 samples)")
        ax.set_title(f"{w1} → {w}   (n = {len(d):,} with |ΔS| ≥ {thr:g} pp)", fontsize=11)
        ax.set_xlabel("Δ one-sided saturation area (pp)")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.grid(alpha=0.25)
    fig.colorbar(hb, ax=axes, label="samples per bin (log)", pad=0.01)
    axes[0].set_ylabel("Δ |u₁ᵀ(x−μ)| / √λ₁" if k == 1 else "Δ ‖standardised top-5 projection‖")
    fig.savefig(FIG / f"hexbin_dS_vs_dT_top{k}_thr{thr:g}pp.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def to_img(x: np.ndarray) -> np.ndarray:
    return np.clip((x.astype(np.float32).transpose(1, 2, 0) + 1) / 2, 0, 1)


def plot_examples(df: pd.DataFrame, k: int, thr: float, w1: str, w: str, n_per: int = 4):
    comp = f"{w1}->{w}"
    d = df[(df.comparison == comp) & (np.abs(df.dS) >= thr)]
    col = f"dT{k}"
    fig, axes = plt.subplots(4, 2 * n_per, figsize=(2.0 * 2 * n_per, 2.55 * 4))
    quads = [("up", "up"), ("up", "down"), ("down", "up"), ("down", "down")]
    chosen = {}
    for r, (sd, td) in enumerate(quads):
        m = ((d.dS > 0) if sd == "up" else (d.dS < 0)) & ((d[col] > 0) if td == "up" else (d[col] < 0))
        sub = d[m]
        # spread across classes: pick largest |dS|*|dT| from distinct classes
        sub = sub.assign(score=np.abs(sub.dS) * np.abs(sub[col])).sort_values("score", ascending=False)
        sub = sub.drop_duplicates("class_idx").head(n_per)
        chosen[f"S_{sd}__T_{td}"] = sub[["class_idx", "seed", "dS", col]].to_dict("records")
        for c, (_, row) in enumerate(sub.iterrows()):
            cid, seed = int(row.class_idx), int(row.seed)
            for jj, ww in enumerate((w1, w)):
                img = np.load(DATA / f"class_{cid}/cfg_samples/cfg/{ww}/final.npy", mmap_mode="r")[seed]
                ax = axes[r, 2 * c + jj]
                ax.imshow(to_img(img))
                S = row.S_w1 if jj == 0 else row.S_w
                T = row[f"T{k}_w1"] if jj == 0 else row[f"T{k}_w"]
                ax.set_title(f"{ww}  c{cid} s{seed}\nS={S:.1f}pp  T={T:.2f}", fontsize=7.5)
                ax.axis("off")
        for c in range(len(sub), n_per):
            axes[r, 2 * c].axis("off"); axes[r, 2 * c + 1].axis("off")
        color = QUAD_COLORS[(sd, td)]
        axes[r, 0].text(-0.15, 0.5, f"sat {QUAD_LABEL[sd]}  /  top-{k} {QUAD_LABEL[td]}\n(n={int(m.sum()):,})",
                        transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=9, color=color, fontweight="bold")
    fig.suptitle(f"Example pairs per quadrant: {w1} → {w}, |ΔS| ≥ {thr:g} pp, T = top-{k} standardised component",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / f"examples_{w1}_{w}_top{k}_thr{thr:g}pp.png", dpi=150)
    plt.close(fig)
    return chosen


def per_class_table(df: pd.DataFrame, k: int, thr: float) -> pd.DataFrame:
    rows = []
    col = f"dT{k}"
    for comp, g in df.groupby("comparison"):
        for cid, gc in g.groupby("class_idx"):
            up = gc[gc.dS >= thr]; dn = gc[gc.dS <= -thr]
            rows.append(dict(comparison=comp, class_idx=cid,
                             n_S_up=len(up), n_S_up_T_up=int((up[col] > 0).sum()), n_S_up_T_down=int((up[col] < 0).sum()),
                             n_S_down=len(dn), n_S_down_T_up=int((dn[col] > 0).sum()), n_S_down_T_down=int((dn[col] < 0).sum()),
                             frac_T_up_given_S_up=(up[col] > 0).mean() if len(up) else np.nan,
                             frac_T_up_given_S_down=(dn[col] > 0).mean() if len(dn) else np.nan,
                             mean_dT_all=gc[col].mean(), mean_dS_all=gc.dS.mean()))
    return pd.DataFrame(rows)


def plot_per_class(pc: pd.DataFrame, k: int, thr: float):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for ax, comp in zip(axes, [f"{a}->{b}" for a, b in COMPARISONS]):
        g = pc[pc.comparison == comp].sort_values("class_idx")
        x = np.arange(len(g))
        ax.bar(x - 0.2, 100 * g.frac_T_up_given_S_up, 0.4, color=C_UP_UP, label=f"P(top-{k} ↑ | sat ≥ +{thr:g}pp)")
        ax.bar(x + 0.2, 100 * g.frac_T_up_given_S_down, 0.4, color=C_DOWN_UP, label=f"P(top-{k} ↑ | sat ≤ −{thr:g}pp)")
        ax.axhline(50, color="#64748b", lw=0.8, ls="--")
        ax.set_xticks(x, g.class_idx, rotation=90, fontsize=7)
        ax.set_title(comp.replace("->", " → "), fontsize=11)
        ax.set_xlabel("class")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    axes[0].set_ylabel(f"% of samples with top-{k} component ↑")
    axes[0].set_ylim(0, 100)
    fig.suptitle(f"Per-class share of top-{k} component increases among saturation-changed samples (|ΔS| ≥ {thr:g} pp)")
    fig.tight_layout()
    fig.savefig(FIG / f"per_class_top{k}_thr{thr:g}pp.png", dpi=160)
    plt.close(fig)


def main():
    data = load_all()
    df = build_frame(data)
    df.to_parquet(TAB / "per_sample.parquet", index=False)
    summary = {}
    for w1, w in COMPARISONS:
        comp = f"{w1}->{w}"
        d = df[df.comparison == comp]
        summary[comp] = {}
        # global (all samples) correlation for context
        summary[comp]["all_samples"] = {
            "n": int(len(d)),
            "frac_dS_ge_3": float((d.dS >= 3).mean()), "frac_dS_le_-3": float((d.dS <= -3).mean()),
            "frac_dS_ge_5": float((d.dS >= 5).mean()), "frac_dS_le_-5": float((d.dS <= -5).mean()),
            "mean_dS": float(d.dS.mean()),
            **{f"mean_dT{k}": float(d[f"dT{k}"].mean()) for k in KS},
            **{f"frac_dT{k}_up": float((d[f"dT{k}"] > 0).mean()) for k in KS},
            **{f"spearman_dS_dT{k}": float(stats.spearmanr(d.dS, d[f"dT{k}"]).statistic) for k in KS},
            "type_w1_counts": {int(a): int(b) for a, b in d.type_w1.value_counts().items()},
            "type_w_counts": {int(a): int(b) for a, b in d.type_w.value_counts().items()},
        }
        for thr in THRESHOLDS:
            summary[comp][f"thr{thr:g}"] = {}
            for k in KS:
                summary[comp][f"thr{thr:g}"][f"k{k}"] = quadrant_table(d, thr, k)
            # robustness: raw (unstandardised) |u1^T(x-mu)|
            tmp = d.rename(columns={"d_absp1_raw": "dT99"})
            summary[comp][f"thr{thr:g}"]["k1_raw_abs_p1"] = quadrant_table(tmp, thr, 99)
    examples = {}
    for k in KS:
        plot_quadrant_grid(df, k, summary)
        for thr in THRESHOLDS:
            plot_scatter(df, k, thr)
            plot_scatter_zoom(df, k, thr)
            pc = per_class_table(df, k, thr)
            pc.to_csv(TAB / f"per_class_top{k}_thr{thr:g}pp.csv", index=False)
            plot_per_class(pc, k, thr)
            for w1, w in COMPARISONS:
                examples[f"{w1}->{w}_top{k}_thr{thr:g}"] = plot_examples(df, k, thr, w1, w)
    # flat table
    flat = []
    for comp, s in summary.items():
        for thr in THRESHOLDS:
            for key, q in s[f"thr{thr:g}"].items():
                flat.append(dict(comparison=comp, threshold_pp=thr, T_definition=key,
                                 n_eligible=q["n_eligible"],
                                 S_up_T_up=q["S_up__T_up"]["count"], S_up_T_down=q["S_up__T_down"]["count"],
                                 pct_T_up_given_S_up=q["S_up__T_up"]["pct_within_S"],
                                 S_down_T_up=q["S_down__T_up"]["count"], S_down_T_down=q["S_down__T_down"]["count"],
                                 pct_T_up_given_S_down=q["S_down__T_up"]["pct_within_S"],
                                 spearman=q.get("spearman_dS_dT"), pearson=q.get("pearson_dS_dT"),
                                 median_dT_S_up=q.get("median_dT_S_up"), median_dT_S_down=q.get("median_dT_S_down")))
    pd.DataFrame(flat).to_csv(TAB / "quadrant_summary.csv", index=False)
    meta = dict(
        classes=data["classes"].tolist(), n_classes=50, seeds="0..9999", n_samples_per_comparison=500000,
        definitions=dict(
            saturation_pixel="all RGB channels |x| > 0.95 (white: all > 0.95, black: all < -0.95); float16 arrays cast to float32",
            one_sided=f"max(B,W) > 0 and 100*min(B,W) < {RATIO_PCT:g}*max(B,W)",
            S="100 * ris_pixels / 4096 if one-sided else 0  (percentage points)",
            T1="|u_1^T (x_final - mu_c)| / sqrt(lambda_1)",
            T5="sqrt(sum_{i<=5} (u_i^T (x_final - mu_c))^2 / lambda_i)",
            raw_abs_p1="|u_1^T (x_final - mu_c)| (unstandardised robustness check)",
            eligibility="|S_w - S_w1| >= threshold (3 pp or 5 pp)",
            T_direction="dT > 0 -> up, dT < 0 -> down (exact ties counted separately)",
            basis="ris_and_initial_noise_correlation/results/cache/class_XXX_top25.npz (leading eigenvectors of class covariance SVD)",
        ),
        examples=examples,
    )
    (ROOT / "results/summary.json").write_text(json.dumps(dict(meta=meta, summary=summary), indent=1, default=float))
    print(pd.DataFrame(flat).to_string(index=False))


if __name__ == "__main__":
    main()
