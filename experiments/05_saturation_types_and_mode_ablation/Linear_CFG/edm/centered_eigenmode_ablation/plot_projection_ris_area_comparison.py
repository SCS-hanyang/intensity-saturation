#!/usr/bin/env python3
"""Conditional RIS area and paired changes, split by per-image composition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/plot_projection_ris_area_comparison.py').parent
GROUPS = ("all", "one_sided", "two_sided")
FINITE_EDGES = np.linspace(-4, 4, 65)
# Retain under/overflow in the tables and overall-mean reconstruction.
EDGES = np.r_[-np.inf, FINITE_EDGES, np.inf]
STEM = "original_projection_ris_area_comparison"


def composition(counts, ratio_pct=10.):
    major = counts[..., 1:].max(axis=-1)
    minor = counts[..., 1:].min(axis=-1)
    one = (major > 0) & (100 * minor < ratio_pct * major)
    two = (major > 0) & (100 * minor >= ratio_pct * major)
    residual = major == 0
    np.testing.assert_array_equal(one.astype(int) + two + residual, 1)
    return one, two, residual


def load_panel(args):
    reference = json.loads((ROOT / "results/original_projection_ris/analysis.json").read_text())
    classes = reference["class_ids"]
    projections, all_counts = [], []
    for cid in classes:
        class_dir = args.data_root / f"class_{cid}"
        ablation_dir = class_dir / "centered_eigenmode_ablation/w1"
        config = json.loads((ablation_dir / "config.json").read_text())
        assert config["class_idx"] == cid and config["n_samples"] == 10000
        assert config["seeds"] == {"start": 0, "end": 9999}
        assert config["ranks"] == [1, 2, 3, 4, 5]
        assert config["constraint"] == "u_i^T (x_T' - mu_c) = 0"
        paths = [class_dir / "cfg_samples/cfg/w1/final.npy"]
        paths += [ablation_dir / f"u{i}_removed/final.npy" for i in range(1, 6)]
        with np.load(args.counts_root / f"class_{cid:03d}.npz") as cached:
            assert int(cached["class_idx"]) == cid and float(cached["alpha"]) == .95
            np.testing.assert_array_equal(cached["columns"], ["absolute", "white", "black"])
            signatures = json.loads(str(cached["source_signatures"]))
            assert [r["path"] for r in signatures] == [str(p) for p in paths]
            for record, path in zip(signatures, paths):
                stat = path.stat()
                assert (stat.st_size, stat.st_mtime_ns) == (record["size"], record["mtime_ns"]), path
            counts = cached["counts"].astype(np.int64)
        assert counts.shape == (6, 10000, 3)
        assert np.all((counts >= 0) & (counts <= 4096))
        assert np.all(counts[..., 1:].sum(-1) <= counts[..., 0])
        with np.load(args.projection_root / "raw" / f"class_{cid:03d}.npz") as raw:
            assert int(raw["class_idx"]) == cid
            np.testing.assert_array_equal(raw["seed_values"], np.arange(10000))
            np.testing.assert_array_equal(raw["top_ranks"], np.arange(1, 6))
            ai, = np.flatnonzero(np.isclose(raw["alphas"], .95))
            for col, name in enumerate(("absolute_count", "white_count", "black_count")):
                np.testing.assert_array_equal(counts[0, :, col], raw[name][ai])
            z = raw["z_top"].astype(np.float64)
        with np.load(ablation_dir / "ris_metrics.npz") as metrics:
            assert int(metrics["class_idx"]) == cid and float(metrics["alpha"]) == .95
            np.testing.assert_array_equal(metrics["ranks"], np.arange(1, 6))
            np.testing.assert_array_equal(counts[0, :, 0] / 4096., metrics["baseline_coverage"])
            np.testing.assert_array_equal(counts[1:, :, 0].T / 4096., metrics["ablated_coverage"])
        assert z.shape == (10000, 5) and np.isfinite(z).all()
        projections.append(z)
        all_counts.append(counts)
    counts = np.stack(all_counts, axis=1)  # state, class, seed, count type
    area = counts[..., 0] / 4096.
    one, two, residual = composition(counts, args.ratio_pct)
    components = np.stack((area, area * one, area * two), axis=1)
    np.testing.assert_array_equal(components[:, 1] + components[:, 2] + area * residual, area)
    print(f"[validated] {len(classes)} classes, {area.shape[-1]:,} paired seeds; 342 source signatures", flush=True)
    return np.stack(projections), components, counts, classes


def summarize(z, components, repetitions, seed):
    nc, ns, nr = z.shape
    nb = len(EDGES) - 1
    n = nc * ns
    bins = np.searchsorted(EDGES[1:-1], z, side="right")
    counts = np.empty((nr, nb), dtype=np.int64)
    means = np.empty((nr, 2, 3, nb))
    pair_values = []
    for rank in range(nr):
        indices = bins[:, :, rank].ravel()
        counts[rank] = np.bincount(indices, minlength=nb)
        values = components[[0, rank + 1]].reshape(2, 3, n)
        pair_values.append(values)
        for state in range(2):
            for group in range(3):
                total = np.bincount(indices, weights=values[state, group], minlength=nb)
                means[rank, state, group] = np.divide(
                    total, counts[rank], out=np.full(nb, np.nan), where=counts[rank] > 0)
                np.testing.assert_allclose(np.nansum(means[rank, state, group] * counts[rank]) / n,
                                           values[state, group].mean(), atol=1e-12)
    boot = np.empty((repetitions, nr, 2, 3, nb))
    overall_boot = np.empty((repetitions, nr, 2, 3))
    rng = np.random.default_rng(seed)
    for rep in range(repetitions):
        # Same resampled classes and shared seeds for both states and all modes.
        cw = np.bincount(rng.integers(nc, size=nc), minlength=nc)
        sw = np.bincount(rng.integers(ns, size=ns), minlength=ns)
        weights = (cw[:, None] * sw[None, :]).ravel()
        for rank in range(nr):
            indices = bins[:, :, rank].ravel()
            denom = np.bincount(indices, weights=weights, minlength=nb)
            for state in range(2):
                for group in range(3):
                    total = np.bincount(indices, weights=pair_values[rank][state, group] * weights,
                                        minlength=nb)
                    boot[rep, rank, state, group] = np.divide(
                        total, denom, out=np.full(nb, np.nan), where=denom > 0)
                    overall_boot[rep, rank, state, group] = total.sum() / n
        if (rep + 1) % 50 == 0:
            print(f"[paired bootstrap] {rep + 1}/{repetitions}", flush=True)
    limits = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    delta_limits = np.nanpercentile(boot[:, :, 1] - boot[:, :, 0], [2.5, 97.5], axis=0)
    overall_limits = np.percentile(overall_boot[:, :, 1] - overall_boot[:, :, 0], [2.5, 97.5], axis=0)
    rows, overall = [], []
    for rank in range(nr):
        for g, group in enumerate(GROUPS):
            before, after = pair_values[rank][:, g].mean(axis=-1)
            overall.append(dict(group=group, rank=rank + 1, n_pairs=n,
                baseline_mean_area=before, ablated_mean_area=after,
                delta_area=after - before, delta_pp=100 * (after - before),
                delta_pp_ci_low=100 * overall_limits[0, rank, g],
                delta_pp_ci_high=100 * overall_limits[1, rank, g],
                relative_reduction_pct=100 * (before - after) / before if before else np.nan))
            for b in range(nb):
                row = dict(group=group, rank=rank + 1, bin_index=b, bin_left=EDGES[b],
                           bin_right=EDGES[b + 1], n_samples=counts[rank, b])
                for state, name in enumerate(("baseline", "ablated")):
                    row[f"{name}_mean_area"] = means[rank, state, g, b]
                    row[f"{name}_ci_low"] = limits[0, rank, state, g, b]
                    row[f"{name}_ci_high"] = limits[1, rank, state, g, b]
                row["delta_pp"] = 100 * (means[rank, 1, g, b] - means[rank, 0, g, b])
                row["delta_pp_ci_low"] = 100 * delta_limits[0, rank, g, b]
                row["delta_pp_ci_high"] = 100 * delta_limits[1, rank, g, b]
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(overall)


def random_projections(args, classes):
    """Five independent Gaussian unit directions per class, without orthogonalization."""
    import torch

    torch.set_num_threads(4)
    ns, dimension = 10000, 3 * 64 * 64
    latents = torch.empty((ns, dimension), dtype=torch.float32)
    for seed in range(ns):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        latents[seed] = torch.randn((3, 64, 64), generator=generator).reshape(-1)
    projections, vectors, checks = [], [], []
    selected = np.array([0, 1, 9, 99, 999, 9999])
    for cid in classes:
        rng = np.random.default_rng(np.random.SeedSequence([args.random_seed, cid]))
        directions = rng.standard_normal((dimension, 5))
        directions /= np.linalg.norm(directions, axis=0)
        np.testing.assert_allclose(np.linalg.norm(directions, axis=0), 1., atol=1e-12)
        random_z = (latents @ torch.from_numpy(directions).float()).numpy()
        direct = latents[selected].double().numpy() @ directions
        np.testing.assert_allclose(random_z[selected], direct, atol=1e-5, rtol=1e-5)
        # Independently check that replayed noise matches the original recorded samples.
        with np.load(args.projection_root / "cache" / f"class_{cid:03d}_top25.npz") as saved:
            basis = saved["basis"][:, :5].astype(np.float64)
        with np.load(args.projection_root / "raw" / f"class_{cid:03d}.npz") as saved:
            expected = saved["z_top"][selected]
        reproduced = latents[selected].double().numpy() @ basis
        np.testing.assert_allclose(reproduced, expected, atol=1e-4, rtol=1e-4)
        projections.append(random_z)
        vectors.append(directions)
        checks.append(dict(class_idx=cid, latent_replay_max_error=float(np.max(abs(reproduced - expected))),
                           random_projection_max_error=float(np.max(abs(random_z[selected] - direct))),
                           max_abs_top5_overlap=float(np.max(abs(basis.T @ directions)))))
    z = np.stack(projections).astype(np.float64)
    np.savez_compressed(args.output_root / "random_projection_vectors_and_values.npz",
                        class_ids=classes, seed_values=np.arange(ns), random_seed=args.random_seed,
                        vectors=np.stack(vectors), z_random=z)
    print(f"[random projections] {len(classes)} classes × 5 independent unit vectors", flush=True)
    return z, checks


def draw(z, table, overall, output, projection_kind="eigenmode", stem=STEM,
         selected_groups=GROUPS, ratio_pct=10.):
    plt.rcParams.update({"font.size": 10})
    titles = ("All RIS", f"One-sided RIS: minor/major < {ratio_pct:g}%",
              f"Two-sided RIS: minor/major >= {ratio_pct:g}%")
    random_axis = projection_kind == "random"
    baseline_color, ablated_color = "#d62728", "#1f77b4"
    grid = np.linspace(-4, 4, 401)
    normal = np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi)
    for g, group in enumerate(GROUPS):
        if group not in selected_groups:
            continue
        fig, axes = plt.subplots(3, 5, figsize=(19.5, 10.6),
                                 gridspec_kw={"height_ratios": [1.65, 2.5, 2.5]})
        group_overall = overall[overall.group == group]
        mean_max_pct = 110 * max(group_overall.baseline_mean_area.max(),
                                 group_overall.ablated_mean_area.max())
        data = table[(table.group == group) & (table.bin_index.between(1, 64))]
        visible = data[(data.bin_left >= -3.5) & (data.bin_right <= 3.5)]
        ymax = 1.1 * max(visible.baseline_ci_high.max(), visible.ablated_ci_high.max())
        dmin, dmax = min(0., visible.delta_pp_ci_low.min()), max(0., visible.delta_pp_ci_high.max())
        pad = max((dmax - dmin) * .10, .01)
        for rank in range(5):
            sub = data[data["rank"] == rank + 1]
            glob = overall[(overall.group == group) & (overall["rank"] == rank + 1)].iloc[0]
            summary_ax = axes[0, rank]
            summary_ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
            summary_ax.set_facecolor("#f5f6fa")
            for spine in summary_ax.spines.values():
                spine.set_visible(False)
            title = rf"$u_{{{rank + 1}}}$ removed"
            if random_axis:
                title += rf"; random $r_{{{rank + 1}}}$ axis"
            summary_ax.set_title(title, pad=9)
            reduction = glob.relative_reduction_pct
            change = "decrease" if reduction >= 0 else "increase"
            summary_ax.text(.5, .89, f"Mean area: {abs(reduction):.1f}% {change}",
                            ha="center", va="center", fontsize=12, weight="bold", color="#6a3d9a")
            summary_ax.text(.07, .69, f"Original {100 * glob.baseline_mean_area:.4f}%",
                            ha="left", va="center", fontsize=9, weight="bold", color=baseline_color)
            summary_ax.text(.93, .55, f"Ablated {100 * glob.ablated_mean_area:.4f}%",
                            ha="right", va="center", fontsize=9, weight="bold", color=ablated_color)
            # Shared, zero-based scale across all five cards; endpoints show actual means.
            before_x = .08 + .84 * 100 * glob.baseline_mean_area / mean_max_pct
            after_x = .08 + .84 * 100 * glob.ablated_mean_area / mean_max_pct
            summary_ax.plot([.08, .92], [.40, .40], color=".82", lw=2)
            summary_ax.annotate("", xy=(after_x, .40), xytext=(before_x, .40),
                                arrowprops=dict(arrowstyle="->", lw=2.5, color="#6a3d9a",
                                                shrinkA=0, shrinkB=0))
            summary_ax.plot(before_x, .40, "o", color=baseline_color, ms=7, zorder=4)
            summary_ax.plot(after_x, .40, "o", color=ablated_color, ms=7, zorder=4)
            summary_ax.text(.08, .28, "0", color=".45", fontsize=8, ha="center")
            summary_ax.text(.92, .28, f"{mean_max_pct:.3f}%", color=".45", fontsize=8, ha="center")
            summary_ax.text(.5, .15, f"Overall Δ = {glob.delta_pp:+.4f} pp",
                            ha="center", va="center", fontsize=11, weight="bold", color="#6a3d9a")
            summary_ax.text(.5, .015,
                            f"95% CI [{glob.delta_pp_ci_low:+.4f}, {glob.delta_pp_ci_high:+.4f}] pp",
                            ha="center", va="bottom", fontsize=8, color=".3")
            ax = axes[1, rank]
            hist = np.histogram(z[:, :, rank], FINITE_EDGES)[0]
            ax.stairs(hist / (z.shape[0] * z.shape[1] * np.diff(FINITE_EDGES)),
                      FINITE_EDGES, fill=True, color=".55", alpha=.32)
            ax.plot(grid, normal, color=".25", ls="--", lw=1.2)
            ax.set(ylim=(0, .43))
            right = ax.twinx()
            for name, color in (("baseline", baseline_color), ("ablated", ablated_color)):
                right.stairs(sub[f"{name}_mean_area"], FINITE_EDGES, baseline=None, color=color, lw=1.7)
                lo = sub[f"{name}_ci_low"].to_numpy()
                hi = sub[f"{name}_ci_high"].to_numpy()
                right.fill_between(FINITE_EDGES, np.r_[lo, lo[-1]], np.r_[hi, hi[-1]],
                                   step="post", color=color, alpha=.12, linewidth=0)
                right.axhline(glob[f"{name}_mean_area"], color=color, ls="--", lw=1.6)
            right.set_ylim(0, ymax)
            right.tick_params(axis="y", labelsize=8)
            delta_ax = axes[2, rank]
            delta_ax.axhline(0, color=".3", lw=.9)
            delta_ax.stairs(sub.delta_pp, FINITE_EDGES, baseline=None, color="#6a3d9a", lw=1.7)
            lo, hi = sub.delta_pp_ci_low.to_numpy(), sub.delta_pp_ci_high.to_numpy()
            delta_ax.fill_between(FINITE_EDGES, np.r_[lo, lo[-1]], np.r_[hi, hi[-1]],
                                  step="post", color="#6a3d9a", alpha=.16, linewidth=0)
            delta_ax.axhline(glob.delta_pp, color="#6a3d9a", ls="--", lw=1.6)
            delta_ax.set_ylim(dmin - pad, dmax + pad)
            for target in (ax, delta_ax):
                target.set(xlim=(-3.5, 3.5), xticks=range(-3, 4),
                           xlabel=rf"Original $z_{{{rank + 1}}}={'r' if random_axis else 'u'}_{{{rank + 1}}}^\top x_T/\sigma_T$")
                for threshold in (-2, 2):
                    target.axvline(threshold, color=".6", ls=":", lw=.9)
            if rank == 0:
                ax.set_ylabel("Original-noise density")
                delta_ax.set_ylabel("Ablated − original area (pp)")
            if rank == 4:
                symbol = r"\mathrm{Satu.Area}"
                if group != "all":
                    symbol += rf"_{{\mathrm{{{group.split('_')[0]}}}}}"
                right.set_ylabel(rf"$\mathbb{{E}}[{symbol}\mid Z_i=z_i]$")
        axis_title = "random-vector projection" if random_axis else "conditional mean saturation area"
        fig.suptitle(f"{titles[g]} — {axis_title} and paired change", y=.985, fontsize=17)
        fig.text(.5, .951, f"{z.shape[0]} classes × {z.shape[1]:,} paired seeds. "
                 "Each column compares original w1 with its own centered mode removal.", ha="center", fontsize=11)
        fig.text(.5, .928, "Top cards: overall mean area (%) and relative change; arrows share a zero-based scale across modes.",
                 ha="center", fontsize=10)
        if random_axis:
            fig.text(.5, .908, "Independent Gaussian unit vectors per class and column; fixed across samples and before/after comparisons.",
                     ha="center", fontsize=10)
        handles = [Patch(facecolor=".55", alpha=.32, label="All original noises"),
                   Line2D([], [], color=".25", ls="--", label=r"$\mathcal{N}(0,1)$"),
                   Line2D([], [], color=baseline_color, label="Original mean area"),
                   Line2D([], [], color=ablated_color, label="Ablated mean area"),
                   Line2D([], [], color=".35", ls="--", label="Horizontal dashed: overall mean")]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .072), ncol=5, frameon=False)
        definition = ("Satu.Area = RIS area / full image area" if group == "all" else
                      f"Satu.Area_{group.split('_')[0]} = Satu.Area × type indicator; type evaluated separately before/after")
        fig.text(.5, .047, definition + ". Bin denominator: ALL paired samples in that original-z bin.", ha="center", fontsize=9)
        fig.text(.5, .022, "RIS pixel: all RGB |value| > 0.95. No image-area cutoff. "
                 "Shading: paired 95% class-and-seed bootstrap CI. Negative Δ means reduction. Scales shared across modes.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .12, 1, .895), h_pad=2.3, w_pad=2.)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"{stem}_{group}_ratio{ratio_pct:g}pct.{ext}", dpi=220)
        plt.close(fig)
        print(f"[figure] {group}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-root", type=Path, default=ROOT.parent / "ris_and_initial_noise_correlation/results")
    parser.add_argument("--counts-root", type=Path, default=ROOT / "results/color_ris_reduction/counts")
    parser.add_argument("--data-root", type=Path, default=Path("/path/to/outputs/Covariance_ImageNetGenerated"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--projection-kind", choices=("eigenmode", "random"), default="eigenmode")
    parser.add_argument("--random-seed", type=int, default=20260913)
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260913)
    parser.add_argument("--ratio-pct", type=float, default=10.,
                        help="Minor/major percentage separating one-sided (<) from two-sided (>=) RIS")
    args = parser.parse_args()
    assert args.bootstrap >= 2
    if not 0 < args.ratio_pct <= 100:
        parser.error("--ratio-pct must be in (0, 100]")
    ratio_tag = f"ratio{args.ratio_pct:g}pct"
    random_axis = args.projection_kind == "random"
    stem = "random_projection_ris_area_comparison" if random_axis else STEM
    if args.output_root is None:
        args.output_root = ROOT / "results" / ("random_projection_ris" if random_axis else "original_projection_ris")
    args.output_root.mkdir(parents=True, exist_ok=True)
    z, components, counts, classes = load_panel(args)
    random_checks = None
    if random_axis:
        z, random_checks = random_projections(args, classes)
    table, overall = summarize(z, components, args.bootstrap, args.seed)
    for folder in ("figures", "tables"):
        (args.output_root / folder).mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_root / "tables" / f"{stem}_{ratio_tag}_bins.csv", index=False)
    overall.to_csv(args.output_root / "tables" / f"{stem}_{ratio_tag}_summary.csv", index=False)
    draw(z, table, overall, args.output_root / "figures", args.projection_kind, stem,
         ratio_pct=args.ratio_pct)
    one, two, residual = composition(counts, args.ratio_pct)
    metadata = dict(class_ids=classes, n_classes=len(classes), n_pairs=int(np.prod(z.shape[:2])),
        alpha=.95, image_area_cutoff=None, color_ratio=args.ratio_pct / 100,
        one_sided=f"max(B,W)>0 and 100*min(B,W)<{args.ratio_pct:g}*max(B,W)",
        two_sided=f"max(B,W)>0 and 100*min(B,W)>={args.ratio_pct:g}*max(B,W); exact {args.ratio_pct:g}% belongs here",
        area="Fraction of pixels with all RGB abs(value)>0.95, including mixed channel signs",
        estimand="E[area * state-specific type indicator | original Z_i in bin]; all group uses indicator=1",
        denominator="All class/seed pairs in each original-projection bin, including zero RIS",
        difference="100*(ablated conditional mean - original conditional mean), full-image percentage points",
        type_changes="Original and ablated images classified independently; differences include type transitions",
        projection=f"Original pre-ablation z_i = {'r_i' if random_axis else 'u_i'}^T x_T / sigma_T; same axis for both outcomes",
        no_black_or_white="Excluded from both type curves, included in all-RIS and all denominators",
        state_order=["original"] + [f"u{i}_removed" for i in range(1, 6)],
        one_sided_counts=one.sum(axis=(1, 2)).tolist(), two_sided_counts=two.sum(axis=(1, 2)).tolist(),
        residual_positive_area_counts=((counts[..., 0] > 0) & residual).sum(axis=(1, 2)).tolist(),
        residual_mean_area=((counts[..., 0] / 4096.) * residual).mean(axis=(1, 2)).tolist(),
        bin_edges=FINITE_EDGES.tolist(), tails="Under/overflow bins retained in CSV; displayed x range [-3.5,3.5]",
        bootstrap=dict(method="Paired two-way resampling of classes and shared seeds, same draws for every state/mode",
                       repetitions=args.bootstrap, seed=args.seed),
        validation="All source size/mtime signatures checked; class, rank, seed pairing verified; all cached counts match original raw arrays and ablation RIS metrics; exact composition partition and area decomposition; bin-weighted means including tails reconstruct global means",
        projection_root=str(args.projection_root), counts_root=str(args.counts_root), data_root=str(args.data_root))
    if random_axis:
        metadata["random_directions"] = dict(seed=args.random_seed,
            construction="For each class c: numpy default_rng(SeedSequence([seed,c])), 12288x5 iid N(0,1), each column divided by its L2 norm; no orthogonalization or selection by outcomes",
            mapping="Column i pairs u_i-removed outcomes with random r_i; class-specific vectors fixed across all seeds and both outcomes",
            artifact="random_projection_vectors_and_values.npz", validation=random_checks)
    metadata["figure_formats"] = ["png", "pdf"]
    (args.output_root / f"{stem}_{ratio_tag}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
