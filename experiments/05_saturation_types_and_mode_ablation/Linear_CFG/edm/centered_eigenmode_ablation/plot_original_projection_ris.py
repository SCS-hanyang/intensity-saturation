#!/usr/bin/env python3
"""Pair original noise projections with outcomes from centered mode ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EDGES = np.array([-np.inf, -3, -2.5, -2, -1.5, -1, -.5, 0,
                  .5, 1, 1.5, 2, 2.5, 3, np.inf])
ALPHA = .95
TAU = .20
PIXELS = 4096


def load_panel(args):
    projections, baselines, ablations, class_ids, checks = [], [], [], [], []
    paths = sorted((args.projection_root / "raw").glob("class_*.npz"))
    if not paths:
        raise FileNotFoundError(args.projection_root / "raw")
    for path in paths:
        with np.load(path) as raw:
            cid = int(raw["class_idx"])
            z = raw["z_top"][:, :5].astype(np.float32)
            seeds = raw["seed_values"].astype(np.int64)
            np.testing.assert_array_equal(raw["top_ranks"][:5], np.arange(1, 6))
            alpha_indices = np.flatnonzero(np.isclose(raw["alphas"], ALPHA))
            assert len(alpha_indices) == 1
            baseline = raw["absolute_count"][alpha_indices[0]].astype(np.float32) / PIXELS
        root = args.data_root / f"class_{cid}" / "centered_eigenmode_ablation/w1"
        config = json.loads((root / "config.json").read_text())
        assert config["class_idx"] == cid
        assert config["generation"]["num_steps"] == 32
        assert config["generation"]["sigma_max"] == 80
        assert config["constraint"] == "u_i^T (x_T' - mu_c) = 0"
        np.testing.assert_array_equal(config["ranks"], np.arange(1, 6))
        expected_seeds = np.arange(config["seeds"]["start"], config["seeds"]["end"] + 1)
        np.testing.assert_array_equal(seeds, expected_seeds)
        assert config["n_samples"] == len(seeds) == len(z) == len(baseline)
        with np.load(root / "ris_metrics.npz") as metrics:
            assert int(metrics["class_idx"]) == cid
            assert np.isclose(float(metrics["alpha"]), ALPHA)
            assert np.isclose(float(metrics["severe_threshold"]), TAU)
            np.testing.assert_array_equal(metrics["ranks"], np.arange(1, 6))
            np.testing.assert_array_equal(metrics["baseline_coverage"], baseline)
            ablated = metrics["ablated_coverage"].astype(np.float32)
        assert ablated.shape == z.shape == (len(seeds), 5)
        assert np.isfinite(z).all() and np.isfinite(ablated).all()
        assert ((ablated >= 0) & (ablated <= 1)).all()
        # Verify cached full-panel outcomes against stratified original image rows.
        selected = np.unique(np.r_[np.linspace(0, len(seeds) - 1, 25).astype(int),
                                   np.argmin(z, axis=0), np.argmax(z, axis=0)])
        for rank in range(5):
            images = np.load(root / f"u{rank + 1}_removed/final.npy", mmap_mode="r")
            assert images.shape == (len(seeds), 3, 64, 64)
            sample = images[selected].astype(np.float32)
            assert np.isfinite(sample).all()
            measured = np.all(np.abs(sample) > ALPHA, axis=1).mean(axis=(1, 2))
            np.testing.assert_array_equal(measured, ablated[selected, rank])
        projections.append(z)
        baselines.append(baseline)
        ablations.append(ablated)
        class_ids.append(cid)
        checks.append({"class_idx": cid, "verified_rows_per_mode": len(selected),
                       "n_samples": len(seeds), "seed_start": int(seeds[0]),
                       "seed_end": int(seeds[-1]),
                       "selected_projection_residual": config["maximum_selected_centered_projection_residual"]})
        print(f"[validated] class={cid} n={len(seeds)}", flush=True)
    assert len(class_ids) == len(set(class_ids))
    return np.stack(projections), np.stack(baselines), np.stack(ablations), class_ids, checks


def summarize(z, baseline, ablated, repetitions, seed):
    nc, ns, nr = z.shape
    nb = len(EDGES) - 1
    # Condition axis: original generation, generation after removing column i.
    coverage = np.stack([np.broadcast_to(baseline[:, :, None], z.shape), ablated], axis=0)
    event = coverage >= TAU
    bins = np.digitize(z, EDGES[1:-1]).astype(np.int8)
    counts = np.stack([np.bincount(bins[:, :, r].ravel(), minlength=nb) for r in range(nr)])
    means = np.empty((2, 2, nr, nb))
    mean_z = np.empty((nr, nb))
    for rank in range(nr):
        indices = bins[:, :, rank].ravel()
        mean_z[rank] = np.bincount(indices, weights=z[:, :, rank].ravel(), minlength=nb) / counts[rank]
        for condition in range(2):
            for outcome, values in enumerate((coverage, event)):
                means[condition, outcome, rank] = np.bincount(
                    indices, weights=values[condition, :, :, rank].ravel(), minlength=nb) / counts[rank]
    boot = np.empty((repetitions, 2, 2, nr, nb), dtype=np.float32)
    global_boot = np.empty((repetitions, 2, 2, nr), dtype=np.float32)
    rng = np.random.default_rng(seed)
    for rep in range(repetitions):
        ci = rng.integers(nc, size=nc)
        si = rng.integers(ns, size=ns)
        sampled_bins = bins[ci[:, None], si[None, :]]
        for condition in range(2):
            sampled_coverage = coverage[condition][ci[:, None], si[None, :]]
            sampled_event = sampled_coverage >= TAU
            for outcome, values in enumerate((sampled_coverage, sampled_event)):
                global_boot[rep, condition, outcome] = values.mean(axis=(0, 1))
                for rank in range(nr):
                    indices = sampled_bins[:, :, rank].ravel()
                    count = np.bincount(indices, minlength=nb)
                    total = np.bincount(indices, weights=values[:, :, rank].ravel(), minlength=nb)
                    boot[rep, condition, outcome, rank] = np.divide(
                        total, count, out=np.full(nb, np.nan), where=count > 0)
        if (rep + 1) % 50 == 0:
            print(f"[bootstrap] {rep + 1}/{repetitions}", flush=True)
    limits = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    delta_limits = np.nanpercentile(boot[:, 1] - boot[:, 0], [2.5, 97.5], axis=0)
    rows = []
    for rank in range(nr):
        for b in range(nb):
            row = {"rank": rank + 1, "bin_index": b, "bin_left": EDGES[b],
                   "bin_right": EDGES[b + 1], "n_samples": counts[rank, b], "mean_original_z": mean_z[rank, b]}
            for outcome, metric in enumerate(("mean_coverage", "event_rate")):
                for condition, name in enumerate(("baseline", "ablated")):
                    row[f"{name}_{metric}"] = means[condition, outcome, rank, b]
                    row[f"{name}_{metric}_ci_low"] = limits[0, condition, outcome, rank, b]
                    row[f"{name}_{metric}_ci_high"] = limits[1, condition, outcome, rank, b]
                row[f"delta_{metric}"] = means[1, outcome, rank, b] - means[0, outcome, rank, b]
                row[f"delta_{metric}_ci_low"] = delta_limits[0, outcome, rank, b]
                row[f"delta_{metric}_ci_high"] = delta_limits[1, outcome, rank, b]
            rows.append(row)
    overall = []
    for rank in range(nr):
        row = {"rank": rank + 1, "n_classes": nc, "n_pairs": nc * ns}
        for outcome, (metric, values) in enumerate(zip(("mean_coverage", "event_rate"), (coverage, event))):
            before, after = values[:, :, :, rank].mean(axis=(1, 2))
            row[f"baseline_{metric}"] = before
            row[f"ablated_{metric}"] = after
            row[f"relative_reduction_{metric}"] = (before - after) / before
            row[f"delta_{metric}"] = after - before
            interval = np.percentile(global_boot[:, 1, outcome, rank] - global_boot[:, 0, outcome, rank], [2.5, 97.5])
            row[f"delta_{metric}_ci_low"], row[f"delta_{metric}_ci_high"] = interval
        row["resolved_rate"] = np.mean(event[0, :, :, rank] & ~event[1, :, :, rank])
        row["introduced_rate"] = np.mean(~event[0, :, :, rank] & event[1, :, :, rank])
        overall.append(row)
    return pd.DataFrame(rows), pd.DataFrame(overall), coverage, event


def plot(z, event, table, figures, comparison, shared_row_yscale=False):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 13, "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 5, figsize=(17.2, 9.7))
    edges = np.linspace(-4, 4, 65)
    grid = np.linspace(-4, 4, 500)
    normal = np.exp(-grid**2 / 2) / np.sqrt(2 * np.pi)
    for rank in range(5):
        original_z = z[:, :, rank].ravel()
        ax = axes[0, rank]
        ax.hist(original_z, bins=edges, density=True, color=".45", alpha=.36, label="All original noises")
        ax.plot(grid, normal, "--", color=".22", lw=1.1)
        if comparison:
            ax.hist(original_z[event[0, :, :, rank].ravel()], bins=edges, density=True,
                    histtype="step", color=".40", linestyle="--", lw=1.4, label="Severe RIS: original")
        selected = original_z[event[1, :, :, rank].ravel()]
        if len(selected):
            ax.hist(selected, bins=edges, density=True, histtype="step", color="#d62728",
                    lw=1.8, label="Severe RIS: ablated")
        ax.set_title(rf"$u_{{{rank + 1}}}$ removed")
        ax.set_xlim(-4, 4)
        ax.set_ylim(bottom=0)
        if rank == 0:
            ax.set_ylabel("Projection density")
            ax.legend(fontsize=7, loc="upper left")
        subset = table[table["rank"] == rank + 1]
        x = subset["mean_original_z"].to_numpy()
        for row, metric, color, ylabel in ((1, "mean_coverage", "#1f77b4", "Mean RIS area fraction"),
                                           (2, "event_rate", "#d62728", r"$P(\mathrm{RIS\ area}\geq20\%)$")):
            ax = axes[row, rank]
            if comparison:
                ax.fill_between(x, subset[f"baseline_{metric}_ci_low"], subset[f"baseline_{metric}_ci_high"], color=".5", alpha=.12)
                ax.plot(x, subset[f"baseline_{metric}"], "--", color=".4", lw=1.5, label="Original generation")
            ax.fill_between(x, subset[f"ablated_{metric}_ci_low"], subset[f"ablated_{metric}_ci_high"], color=color, alpha=.20)
            ax.plot(x, subset[f"ablated_{metric}"], "o-", color=color, ms=3, lw=1.7, label="Ablated generation")
            upper = max(subset[f"baseline_{metric}_ci_high"].max(), subset[f"ablated_{metric}_ci_high"].max())
            ax.set_ylim(0, min(1., upper * 1.08))
            ax.set_xlim(-3.5, 3.5)
            if rank == 0:
                ax.set_ylabel(ylabel)
                if comparison:
                    ax.legend(fontsize=8, loc="upper center")
            if row == 2:
                ax.set_xlabel(rf"Original $z_{{{rank + 1}}}=u_{{{rank + 1}}}^\top x_T/\sigma_T$")
        for row in range(3):
            axes[row, rank].axvline(-2, color=".6", ls=":", lw=.9)
            axes[row, rank].axvline(2, color=".6", ls=":", lw=.9)
    if shared_row_yscale:
        density_upper = max(axes[0, rank].get_ylim()[1] for rank in range(5))
        for rank in range(5):
            axes[0, rank].set_ylim(0, density_upper)
        for row, metric in ((1, "mean_coverage"), (2, "event_rate")):
            upper = max(table[f"baseline_{metric}_ci_high"].max(),
                        table[f"ablated_{metric}_ci_high"].max())
            for rank in range(5):
                axes[row, rank].set_ylim(0, min(1., upper * 1.08))
    fig.suptitle("Original-noise projections and RIS after centered eigenmode ablation", fontsize=16, y=.985)
    fig.text(.5, .944, "Each column removes its own mode; outcomes use the resulting images.  "
             f"{z.shape[0]} classes, {z.shape[1]:,} paired seeds per class.", ha="center", fontsize=10)
    fig.text(.5, .012, "RIS pixel: all RGB channels satisfy |value| > 0.95. Severe RIS: area fraction >= 20%.  "
             "Shading: 95% class-and-seed bootstrap CI. Row 2-3 scales include the original curves.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .035, 1, .926), h_pad=1.6, w_pad=1.2)
    name = "original_projection_ris_ablation_comparison_tau20pct" if comparison else "main_original_projection_ris_ablation_tau20pct"
    if shared_row_yscale:
        name += "_shared_row_yscale"
    figures.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"{name}.{suffix}", dpi=220)
    plt.close(fig)
    print(f"[figure] {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("/path/to/outputs/Covariance_ImageNetGenerated"))
    parser.add_argument("--output-root", type=Path, default=Path('/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/plot_original_projection_ris.py').parent / "results/original_projection_ris")
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260907)
    args = parser.parse_args()
    z, baseline, ablated, class_ids, checks = load_panel(args)
    assert len(class_ids) == 57 and z.shape == (57, 10000, 5), "Expected the full 57-class paired panel"
    table, overall, coverage, event = summarize(z, baseline, ablated, args.bootstrap, args.seed)
    out = args.output_root
    (out / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "tables/original_projection_ris_bins.csv", index=False)
    overall.to_csv(out / "tables/paired_rank_summary.csv", index=False)
    plot(z, event, table, out / "figures", comparison=False)
    plot(z, event, table, out / "figures", comparison=True)
    plot(z, event, table, out / "figures", comparison=True, shared_row_yscale=True)
    manifest = {"class_ids": class_ids, "n_classes": len(class_ids), "n_seeds": z.shape[1],
                "projection": "original pre-ablation z_i = u_i^T x_T / sigma_T, copied from reference raw arrays",
                "outcome": "column i uses the final image generated from centered u_i-ablated initial noise",
                "intervention": "x_T' = x_T - u_i (u_i^T x_T - u_i^T mu_c)",
                "ris_mask": "all RGB channels satisfy abs(value) > 0.95", "severe_area_threshold": TAU,
                "bootstrap": {"method": "paired two-way class and shared seed resampling", "repetitions": args.bootstrap, "seed": args.seed},
                "projection_root": str(args.projection_root), "data_root": str(args.data_root),
                "validation": checks,
                "density": "Each severe-subset histogram is normalized separately within [-4, 4], following the reference figure.",
                "axis_scales": "Rows 2 and 3 include baseline confidence limits in all figures. The shared_row_yscale comparison figure uses one y-axis scale per row; other figures vary scales across ranks."}
    (out / "analysis.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(overall.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
