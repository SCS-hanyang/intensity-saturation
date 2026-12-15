#!/usr/bin/env python3
"""Appendix figures for eigenmodes u4 and u5 (5% composition cutoff).

Extends Figure 4.3 (``eigenmode_contributions_and_normalized_ablation_u3_ratio5pct_curves``)
to the fourth and fifth eigenmodes using the same packaged statistics, colors and
styles.  Three figures are written to the parent ``app3`` directory:

* ``eigenmode_contributions_u5_residual_ratio5pct``: panel (a) with pooled signed
  magnitude contributions for u1-u5 and the signed residual of all remaining modes
  (``100 - sum of u1-u5``; the top-5 shares plus the residual equal 100%).
* ``normalized_ablation_u4_removed_ratio5pct_curves``: panel (b) layout for u4 only.
* ``normalized_ablation_u5_removed_ratio5pct_curves``: panel (b) layout for u5 only.

Bar heights, curve values, palettes, line styles and axis conventions follow
``4.3/_old/source/split_section_4_3.py`` and ``plot_normalized_ablation.py``.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
import numpy as np
import pandas as pd

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/plot_app3_u4_u5.py').parent
DATA = SOURCE / "data"
BINS_PATH = DATA / "tables/original_projection_ris_area_comparison_ratio5pct_bins.csv"
SUMMARY_PATH = DATA / "tables/original_projection_ris_area_comparison_ratio5pct_summary.csv"
MAGNITUDE_PATH = DATA / "tables/w1_ris_top5_magnitude_contribution_ratio5pct_area_gt10pct_with_low_ris_lt1pct.csv"
EDGES = np.linspace(-4, 4, 65)
RANKS = (1, 2, 3, 4, 5)
EXTRA_RANKS = (4, 5)

COLORS = {"one_sided": "#4C78A8", "two_sided": "#E28E4B"}
BAR_COLORS = {**COLORS, "low_ris_all_colors": "#999999"}
LABELS = {"one_sided": "One sided", "two_sided": "Two sided"}
LEGEND_TEXT = {"one_sided": "One sided area", "two_sided": "Two sided area",
               "low_ris_all_colors": "no saturated"}

BARS_STEM = "eigenmode_contributions_u5_residual_ratio5pct"
BAR_YLIM, BAR_YTICKS = (0, 92), (0, 20, 40, 60, 80)
CURVE_STEM = "normalized_ablation_u{rank}_removed_ratio5pct_curves"
TABLE_STEM = "normalized_eigenmode_ablation_u5_ratio5pct_curves"
X_LIMIT = 3.1
LOG_LIMITS = (.125, 64)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def density_data():
    manifest = json.loads((SOURCE / "manifest.json").read_text())
    projections = []
    for cid in manifest["class_ids"]:
        with np.load(DATA / "projection_raw" / f"class_{cid:03d}.npz") as raw:
            projections.append(raw["z_top"])
    projections = np.stack(projections)
    assert projections.shape[0] == manifest["n_classes"] == len(manifest["class_ids"])
    assert projections.shape[1] == manifest["samples_per_class"]
    assert projections.shape[2] >= max(RANKS)
    return projections


def load_normalized(projections):
    """Normalize conditional means by each group's original whole-sample mean (ranks 1-5)."""
    bins = pd.read_csv(BINS_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    exported, totals = [], []
    for group in COLORS:
        for rank in RANKS:
            sub = bins[(bins.group == group) & (bins["rank"] == rank)].sort_values("bin_index")
            overall = summary[(summary.group == group) & (summary["rank"] == rank)].iloc[0]
            denominator = float(overall.baseline_mean_area)
            assert denominator > 0
            assert sub.n_samples.sum() == overall.n_pairs == np.prod(projections.shape[:2])
            for condition in ("baseline", "ablated"):
                weighted = np.sum(sub[f"{condition}_mean_area"] * sub.n_samples) / sub.n_samples.sum()
                np.testing.assert_allclose(weighted, overall[f"{condition}_mean_area"], atol=1e-12)
            change = 100 * (overall.ablated_mean_area / denominator - 1)
            np.testing.assert_allclose(change, -overall.relative_reduction_pct)
            totals.append(dict(group=group, rank=rank, baseline_mean_area=denominator,
                               ablated_mean_area=float(overall.ablated_mean_area),
                               total_change_percent=float(change), n_pairs=int(overall.n_pairs)))
            for _, row in sub.iterrows():
                record = dict(group=group, rank=rank, bin_index=int(row.bin_index),
                              bin_left=row.bin_left, bin_right=row.bin_right,
                              n_samples=int(row.n_samples), denominator=denominator)
                for condition in ("baseline", "ablated"):
                    for field in ("mean_area", "ci_low", "ci_high"):
                        record[f"{condition}_{field}_normalized"] = row[f"{condition}_{field}"] / denominator
                exported.append(record)
    normalized, totals = pd.DataFrame(exported), pd.DataFrame(totals)
    normalized.to_csv(SOURCE / f"{TABLE_STEM}_bins.csv", index=False)
    totals.to_csv(SOURCE / f"{TABLE_STEM}_totals.csv", index=False)
    return normalized, totals


def draw_curve_column(fig, ax_box, normalized, totals, projections, rank, show_ylabel=True):
    """One ``u_rank removed`` column: density header above normalized curves.

    ``ax_box`` is (left, bottom, width, height) in figure fractions of the full
    column; the header takes the top 10/64 and the curve axis the lower 51/64
    with the same relative offsets as ``plot_normalized_ablation.draw_panel``.
    """
    left, bottom, width, height = ax_box
    y = lambda value: bottom + height * value
    x = np.linspace(-X_LIMIT, X_LIMIT, 701)
    normal = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)

    density = fig.add_axes([left, y(.70), width, height * .10])
    hist = np.histogram(projections[:, :, rank - 1], EDGES)[0]
    values = hist / (np.prod(projections.shape[:2]) * np.diff(EDGES))
    density.stairs(values, EDGES, fill=True, color="#D9D9D9", linewidth=0)
    density.plot(x, normal, color="#929292", lw=.9)
    density.set(xlim=(-X_LIMIT, X_LIMIT), ylim=(0, .43), xticks=[], yticks=[])
    density.spines[["top", "left", "right"]].set_visible(False)
    density.spines["bottom"].set_color(".7")
    density.spines["bottom"].set_linewidth(.5)
    density.set_title(rf"$u_{{{rank}}}$ removed", fontsize=14, pad=10)
    tail = .5 * (math.erfc(2 / math.sqrt(2)) - math.erfc(3 / math.sqrt(2)))
    for position in (-2.08, 2.08):
        density.text(position, .305, f"{100 * tail:.2f}%", ha="center", va="center",
                     fontsize=8, color="#737373")
    if show_ylabel:
        density.set_ylabel(r"$p(z_i)$", rotation=0, labelpad=12, fontsize=11, color="#666666")

    ax = fig.add_axes([left, y(.16), width, height * .51])
    for lo, hi in ((-X_LIMIT, -2), (2, X_LIMIT)):
        ax.axvspan(lo, hi, color="#F4F4F4", zorder=0)
    for cutoff in (-3, -2, 2, 3):
        ax.axvline(cutoff, color="#CCCCCC", ls=":", lw=.65, zorder=1)
    ax.set_yscale("log", base=2)
    centers = .5 * (EDGES[:-1] + EDGES[1:])
    plotted = []
    for group, color in COLORS.items():
        sub = normalized[(normalized.group == group) & (normalized["rank"] == rank)
                         & normalized.bin_index.between(1, 64)].sort_values("bin_index")
        np.testing.assert_allclose(sub.bin_left, EDGES[:-1])
        for condition in ("baseline", "ablated"):
            mean = sub[f"{condition}_mean_area_normalized"].to_numpy()
            line, = ax.plot(centers, mean, color=color, ls="--" if condition == "baseline" else "-",
                            lw=1.65, zorder=2 if condition == "baseline" else 3)
            np.testing.assert_array_equal(line.get_ydata(), mean)
            np.testing.assert_array_equal(line.get_xdata(), centers)
            visible = mean[np.abs(centers) <= X_LIMIT]
            plotted.append(dict(group=group, condition=condition,
                                visible_min=float(visible.min()), visible_max=float(visible.max())))
            assert LOG_LIMITS[0] <= visible.min() and visible.max() <= LOG_LIMITS[1], (group, condition, rank)
        change = totals[(totals.group == group) & (totals["rank"] == rank)].iloc[0].total_change_percent
        ax.text(.50, .95 if group == "one_sided" else .86,
                f"total {change:+.1f}%".replace("-", "−"), transform=ax.transAxes,
                ha="center", va="top", color=color, fontsize=11, fontweight="bold")
    ax.axhline(1, color="#A0A0A0", lw=.8, zorder=1)
    ax.set(xlim=(-X_LIMIT, X_LIMIT), ylim=LOG_LIMITS, xticks=range(-3, 4), xlabel=rf"$z_{{{rank}}}$")
    ax.yaxis.set_major_locator(FixedLocator([.25, 1, 4, 16, 64]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.25", "1", "4", "16", "64"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="both", labelsize=10, length=3)
    ax.tick_params(axis="y", labelleft=show_ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DEDEDE", ls="--", lw=.6)
    ax.spines[["top", "right"]].set_visible(False)
    if show_ylabel:
        ax.set_ylabel("Saturated Area", fontsize=12, labelpad=9)
    return plotted


def curve_legend(fig, x, y, ncol=4):
    handles = [Line2D([], [], color=COLORS[g], lw=2.5, label=LABELS[g]) for g in COLORS]
    handles += [Line2D([], [], color="#484848", lw=1.7, ls="--", label="Before removal"),
                Line2D([], [], color="#484848", lw=1.7, ls="-", label="After removal")]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(x, y), ncol=ncol,
               frameon=False, fontsize=11, handlelength=2.3, columnspacing=1.7)


def save(fig, output_dir, stem):
    paths = []
    for ext in ("png", "pdf"):
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(path, flush=True)
        paths.append(path)
    plt.close(fig)
    return paths


def draw_bars(output_dir, table=None, method="magnitude_pooled"):
    """Panel (a) of Figure 4.3 extended to u1-u5 plus the residual, same bar geometry.

    The residual is the pooled signed contribution of every eigenmode beyond the
    fifth. Because the basis is orthonormal and complete, sum_i S_ni = D_n, so the
    residual share is ``100 - sum_{i<=5} magnitude_pooled_percent`` (the identity
    checked in ``plot_w1_ris_mode_contribution.py`` and used for its
    ``top5_and_residual`` table).
    """
    if table is None:
        table = pd.read_csv(MAGNITUDE_PATH)
    assert method in ("magnitude_pooled", "sample_mean")
    nm = len(RANKS)
    nb = nm + 1
    # Panel (a) in the split figure spans .255 x 17 in = 4.335 in by .64 x 5.4 in = 3.456 in.
    # Widen for five modes while keeping the per-mode spacing close to the original.
    panel_w, panel_h = 7.2, 3.456
    margin_l, margin_r, margin_b, margin_t = .95, .25, .75, .25
    fig_w, fig_h = panel_w + margin_l + margin_r, panel_h + margin_b + margin_t
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    ax = fig.add_axes([margin_l / fig_w, margin_b / fig_h, panel_w / fig_w, panel_h / fig_h])
    evidence = []
    for offset, group in zip((-.26, 0., .26), BAR_COLORS):
        sub = table[(table.group == group) & (table["mode"] <= nm)].sort_values("mode")
        np.testing.assert_array_equal(sub["mode"], np.arange(1, nm + 1))
        top = sub[f"{method}_percent"].to_numpy()
        # Pooled shares are additive: sum_n S_ni / sum_n D_n summed over modes.
        if method == "magnitude_pooled":
            np.testing.assert_allclose(top, 100 * sub.signed_magnitude / sub.actual_ris_magnitude)
        residual = 100 - top.sum()
        heights = np.r_[top, residual]
        n = int(sub.n_samples.iloc[0])
        assert (sub.n_samples == n).all()
        bars = ax.bar(np.arange(1, nb + 1) + offset, heights, width=.245, color=BAR_COLORS[group],
                      edgecolor="white", linewidth=.55, label=f"{LEGEND_TEXT[group]} (n={n:,})")
        np.testing.assert_array_equal([bar.get_height() for bar in bars], heights)
        assert heights.min() >= BAR_YLIM[0] and heights.max() < BAR_YLIM[1]
        evidence.append(dict(kind=f"{method}_bars", group=group, n=n, modes=list(range(1, nm + 1)),
                             values=top.tolist(), residual=float(residual)))
    ax.set(xlabel="Eigenmode", ylabel="Contribution ratio (%)", xticks=np.arange(1, nb + 1),
           xticklabels=[rf"$u_{{{i}}}$" for i in range(1, nm + 1)] + ["Residual"],
           ylim=BAR_YLIM, yticks=BAR_YTICKS)
    ax.set_axisbelow(True)
    ax.grid(axis="y", ls="--", color=".83", lw=.8)
    ax.legend(loc="upper center", fontsize=10, frameon=True, facecolor="white", edgecolor=".8")
    stem = BARS_STEM + ("_sample_mean" if method == "sample_mean" else "")
    paths = save(fig, output_dir, stem)
    return dict(stem=stem, files=[p.name for p in paths], magnitude_modes=list(range(1, nm + 1)),
                residual=f"100 - sum of u1-u5 {method} percent (signed contribution of all remaining modes)",
                ylim=list(BAR_YLIM), yticks=list(BAR_YTICKS), bar_width=.245, offsets=[-.26, 0., .26],
                evidence=evidence)


def draw_single_curve(output_dir, normalized, totals, projections, rank):
    """Panel (b) layout of Figure 4.3 restricted to one mode column."""
    # One column of panel (b) in the split figure is about 3.25 x 5.4 in; keep the
    # same aspect and give the legend room with two rows.
    fig_w, fig_h = 4.6, 5.4
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    left, right = .19, .96
    box = (left, 0., right - left, 1.)
    plotted = draw_curve_column(fig, box, normalized, totals, projections, rank, show_ylabel=True)
    curve_legend(fig, .5 * (left + right), .955, ncol=2)
    stem = CURVE_STEM.format(rank=rank)
    paths = save(fig, output_dir, stem)
    return dict(stem=stem, files=[p.name for p in paths], rank=rank, column=list(box),
                legend=dict(x=.5 * (left + right), y=.955, ncol=2), plotted_ranges=plotted,
                totals=totals[totals["rank"] == rank].to_dict("records"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.titlesize": 14, "axes.linewidth": .8,
                         "pdf.fonttype": 42})
    projections = density_data()
    normalized, totals = load_normalized(projections)
    bars = draw_bars(args.output_dir)
    curves = [draw_single_curve(args.output_dir, normalized, totals, projections, rank)
              for rank in EXTRA_RANKS]
    provenance = dict(
        derived_from="4.3/eigenmode_contributions_and_normalized_ablation_u3_ratio5pct_curves",
        source_scripts=["4.3/_old/source/split_section_4_3.py", "4.3/_old/source/plot_normalized_ablation.py",
                        "4.3/_old/source/render_figures.py"],
        color_ratio=.05, cfg_weight=1,
        classification="one sided: 20*min(B,W)<max(B,W); two sided: 20*min(B,W)>=max(B,W); positive maximum required",
        estimand="E[area * state-specific type indicator | original z_i bin] / E[area * original type indicator]",
        denominator="Original whole-sample mean for each color group, shared across modes and conditions",
        total_change="100 * (whole-sample ablated group mean / whole-sample original group mean - 1), all bins",
        sample_scope=f"All {int(np.prod(projections.shape[:2])):,} paired samples; no RIS-area cutoff in panel (b)",
        magnitude="100 * sum(S_ni) / sum(D_n) pooled within cohort; RIS area >10% cohorts and 0<area<1% gray reference; "
                  "residual bar = 100 - sum over u1-u5 (sum_i S_ni = D_n for the complete orthonormal basis)",
        x_limits=[-X_LIMIT, X_LIMIT], log_limits=list(LOG_LIMITS), y_ticks=[.25, 1, 4, 16, 64],
        curve_styles=dict(before="base-color dashed", after="base-color solid", colors=COLORS),
        tail_labels="Standard-normal P(2<Z<3)=2.14% per side shown on each single-mode figure",
        palette=BAR_COLORS,
        inputs={str(p.relative_to(SOURCE)): sha256(p) for p in (BINS_PATH, SUMMARY_PATH, MAGNITUDE_PATH,
                                                                 SOURCE / "manifest.json")},
        projection_raw=dict(n_files=len(list((DATA / "projection_raw").glob("*.npz"))),
                            shape=list(projections.shape)),
        tables=[f"{TABLE_STEM}_bins.csv", f"{TABLE_STEM}_totals.csv"],
        bars=bars, curves=curves,
        validation="All-bin weighted means match summary; total changes match relative reductions; "
                   "plotted curves within displayed log limits; bar heights equal table values")
    (SOURCE / "app3_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(totals[["group", "rank", "total_change_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
