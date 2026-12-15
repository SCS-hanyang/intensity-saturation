#!/usr/bin/env python3
"""Top-five signed magnitude attribution in original w1 RIS, by composition."""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_projection_ris_area_comparison import ROOT, composition

STEM = "w1_ris_top5_magnitude_contribution_ratio10pct"
THRESHOLDS = (0., .05, .10, .20)
GROUPS = ("one_sided", "two_sided")
METHODS = ("sample_mean", "magnitude_pooled")
COLORS = ("#c74747", "#4487b8")


def signatures(paths):
    return [dict(path=str(p.resolve()), size=p.stat().st_size,
                 mtime_ns=p.stat().st_mtime_ns) for p in paths]


def measure(cid, args):
    image_path = args.data_root / f"class_{cid}/cfg_samples/cfg/w1/final.npy"
    meta_path = image_path.parent / "meta.json"
    config_path = image_path.parents[2] / "config.json"
    basis_path = args.reference_root / "cache" / f"class_{cid:03d}_top25.npz"
    raw_path = args.reference_root / "raw" / f"class_{cid:03d}.npz"
    source_paths = [image_path, basis_path, raw_path, meta_path, config_path]
    signature = signatures(source_paths)
    meta, config = json.loads(meta_path.read_text()), json.loads(config_path.read_text())
    assert meta["class_idx"] == cid and meta["weight"] == 1 and meta["n_samples"] == 10000
    assert config["n_samples"] == 10000
    assert config["seeds"]["start"] == 0 and config["seeds"]["end"] == 9999
    with np.load(raw_path) as raw:
        assert int(raw["class_idx"]) == cid
        np.testing.assert_array_equal(raw["seed_values"], np.arange(10000))
        ai, = np.flatnonzero(np.isclose(raw["alphas"], .95))
        counts = np.stack([raw[k][ai] for k in ("absolute_count", "white_count", "black_count")], axis=1).astype(np.int64)
    cache = args.output_root / "cache" / STEM / f"class_{cid:03d}.npz"
    if cache.exists():
        with np.load(cache) as d:
            if int(d["schema"]) == 1 and json.loads(str(d["sources"])) == signature:
                np.testing.assert_array_equal(d["counts"], counts)
                return {k: d[k] for k in ("counts", "signed", "unsigned", "denominator")}, signature
    with np.load(basis_path) as d:
        u = d["basis"][:, :5].astype(np.float64)
    assert u.shape == (12288, 5)
    # Match centered-ablation generation: normalize stored directions individually.
    # Some original covariance caches have float16 rounding in their vector norms.
    u /= np.linalg.norm(u, axis=0)
    np.testing.assert_allclose(u.T @ u, np.eye(5), atol=1e-4)
    images = np.load(image_path, mmap_mode="r")
    assert images.shape == (10000, 3, 64, 64)
    signed = np.zeros((10000, 5), dtype=np.float64)
    unsigned = np.zeros_like(signed)
    denominator = np.zeros(10000, dtype=np.float64)
    checked = False
    for start in range(0, 10000, args.batch_size):
        stop = min(start + args.batch_size, 10000)
        original = np.asarray(images[start:stop], dtype=np.float32)
        assert np.isfinite(original).all()
        mask = (np.abs(original) > .95).all(axis=1)
        measured = np.stack((mask.sum((1, 2)), (original > .95).all(1).sum((1, 2)),
                             (original < -.95).all(1).sum((1, 2))), axis=1)
        np.testing.assert_array_equal(measured, counts[start:stop])
        keep = measured[:, 0] > 0
        if not keep.any():
            continue
        ids = start + np.flatnonzero(keep)
        x = original[keep].reshape(-1, 12288).astype(np.float64)
        region = np.broadcast_to(mask[keep, None], (len(x), 3, 64, 64)).reshape(-1, 12288)
        coefficients = x @ u
        d = (np.abs(x) * region).sum(axis=1)
        s = coefficients * ((np.sign(x) * region) @ u)
        a = np.abs(coefficients) * (region.astype(np.float64) @ np.abs(u))
        assert (d > 0).all()
        assert (np.abs(s) <= a + 1e-8).all()
        if not checked:
            explicit = np.stack([(np.sign(x) * region * coefficients[:, i, None] * u[:, i]).sum(1)
                                 for i in range(5)], axis=1)
            np.testing.assert_allclose(s, explicit, atol=1e-8, rtol=1e-10)
            residual = x - coefficients @ u.T
            np.testing.assert_allclose(s.sum(1) + (np.sign(x) * residual * region).sum(1),
                                       d, atol=1e-8, rtol=1e-10)
            checked = True
        signed[ids], unsigned[ids], denominator[ids] = s, a, d
    assert checked
    np.testing.assert_array_equal(denominator > 0, counts[:, 0] > 0)
    assert signatures(source_paths) == signature, "Sources changed during measurement"
    cache.parent.mkdir(parents=True, exist_ok=True)
    result = dict(counts=counts, signed=signed, unsigned=unsigned, denominator=denominator)
    np.savez_compressed(cache, schema=1, sources=json.dumps(signature), class_idx=cid,
                        seed_values=np.arange(10000), **result)
    return result, signature


def summarize(blocks, classes):
    rows, cohorts = [], []
    for cid, d in zip(classes, blocks):
        one, two, residual = composition(d["counts"])
        previous = np.ones(10000, dtype=bool)
        for threshold in THRESHOLDS:
            eligible = d["counts"][:, 0] > threshold * 4096
            assert not np.any(eligible & ~previous)
            previous = eligible
            cohorts.append(dict(class_idx=cid, threshold=threshold, n_ris=int(eligible.sum()),
                                n_one_sided=int((eligible & one).sum()),
                                n_two_sided=int((eligible & two).sum()),
                                n_no_black_white=int((eligible & residual).sum())))
            for group, membership in zip(GROUPS, (one, two)):
                keep = eligible & membership
                denom = d["denominator"][keep]
                assert (denom > 0).all()
                signed = d["signed"][keep]
                unsigned = d["unsigned"][keep]
                shares = signed / denom[:, None]
                absolute_shares = unsigned / denom[:, None]
                for rank in range(5):
                    rows.append(dict(class_idx=cid, threshold=threshold, group=group, mode=rank + 1,
                        n_samples=int(keep.sum()), actual_ris_magnitude=float(denom.sum()),
                        signed_magnitude=float(signed[:, rank].sum()),
                        unsigned_magnitude=float(unsigned[:, rank].sum()),
                        sample_ratio_sum=float(shares[:, rank].sum()),
                        sample_unsigned_ratio_sum=float(absolute_shares[:, rank].sum())))
    per_class = pd.DataFrame(rows)
    sums = per_class.drop(columns="class_idx").groupby(["threshold", "group", "mode"], as_index=False).sum()
    sums["sample_mean_percent"] = 100 * sums.sample_ratio_sum / sums.n_samples.replace(0, np.nan)
    sums["magnitude_pooled_percent"] = 100 * sums.signed_magnitude / sums.actual_ris_magnitude.replace(0, np.nan)
    sums["sample_mean_unsigned_percent"] = 100 * sums.sample_unsigned_ratio_sum / sums.n_samples.replace(0, np.nan)
    sums["magnitude_pooled_unsigned_percent"] = 100 * sums.unsigned_magnitude / sums.actual_ris_magnitude.replace(0, np.nan)
    cohort_counts = pd.DataFrame(cohorts).drop(columns="class_idx").groupby("threshold", as_index=False).sum()
    np.testing.assert_array_equal(cohort_counts.n_ris,
                                 cohort_counts.n_one_sided + cohort_counts.n_two_sided + cohort_counts.n_no_black_white)
    totals = []
    for (threshold, group), sub in sums.groupby(["threshold", "group"]):
        for method in METHODS:
            top5 = float(sub[f"{method}_percent"].sum())
            totals.append(dict(threshold=threshold, group=group, method=method,
                               top5_percent=top5, residual_percent=100 - top5))
        expected = int(cohort_counts.loc[cohort_counts.threshold == threshold, f"n_{group}"].iloc[0])
        np.testing.assert_array_equal(sub.n_samples, expected)
    return per_class, sums, cohort_counts, pd.DataFrame(totals)


def cohort_label(threshold):
    return "All RIS samples (area > 0)" if threshold == 0 else f"RIS area > {threshold:.0%}"


def draw_panel(ax, summary, threshold, method, limits):
    for offset, group, color, label in zip((-.19, .19), GROUPS, COLORS, ("One sided", "Two sided")):
        sub = summary[(summary.threshold == threshold) & (summary.group == group)].sort_values("mode")
        y = sub[f"{method}_percent"].to_numpy()
        bars = ax.bar(np.arange(1, 6) + offset, y, width=.36, color=color,
                      edgecolor="white", linewidth=.6, label=f"{label} (n={int(sub.n_samples.iloc[0]):,})")
        ax.bar_label(bars, labels=[f"{v:.1f}" for v in y], padding=3, fontsize=9)
    ax.set(xticks=np.arange(1, 6), xticklabels=[rf"$u_{{{i}}}$" for i in range(1, 6)],
           xlabel="Eigenmode", ylabel="Magnitude contribution ratio (%)", ylim=limits)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.25, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color=".45", lw=.8)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.set_title("Mean of sample ratios" if method == "sample_mean" else "Ratio of pooled magnitudes", pad=12)


def plot(summary, root):
    vals = summary[[f"{m}_percent" for m in METHODS]].to_numpy()
    lower, upper = min(0., float(np.nanmin(vals))), max(0., float(np.nanmax(vals)))
    span = max(upper - lower, 5)
    limits = (lower - (.10 * span if lower < 0 else 0), upper + .26 * span)
    footer = ("RIS pixels: all RGB |x| > 0.95. One sided: minor/major < 10%; two sided: >= 10%.\n"
              "Signed attribution to actual RIS magnitude; fixed class eigenmodes. No top-5 renormalization.")
    for threshold in THRESHOLDS:
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5))
        for ax, method in zip(axes, METHODS):
            draw_panel(ax, summary, threshold, method, limits)
        fig.suptitle(f"w1 generated samples · {cohort_label(threshold)}", fontsize=16, y=.98)
        fig.text(.5, .91, "57 classes · original w1 outputs · top covariance eigenmodes u1–u5", ha="center", fontsize=10)
        fig.text(.5, .025, footer, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .12, 1, .88), w_pad=2)
        suffix = "all_ris" if threshold == 0 else f"area_gt{int(threshold * 100)}pct"
        for ext in ("png", "pdf"):
            fig.savefig(root / "figures" / f"{STEM}_{suffix}.{ext}", dpi=220)
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for ti, threshold in enumerate(THRESHOLDS):
        for mi, method in enumerate(METHODS):
            ax = axes[mi, ti]
            draw_panel(ax, summary, threshold, method, limits)
            ax.set_title(cohort_label(threshold) + "\n" + ax.get_title(), fontsize=12)
    fig.suptitle("w1 · Eigenmode contributions to RIS magnitude", fontsize=20, y=.98)
    fig.text(.5, .937, "57 classes · 10,000 original generated samples per class · same y-scale in all panels", ha="center", fontsize=11)
    fig.text(.5, .018, footer, ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .085, 1, .915), h_pad=2.5, w_pad=1.4)
    for ext in ("png", "pdf"):
        fig.savefig(root / "figures" / f"{STEM}_overview.{ext}", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/path/to/outputs/Covariance_ImageNetGenerated"))
    parser.add_argument("--reference-root", type=Path, default=ROOT.parent / "ris_and_initial_noise_correlation/results")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/original_projection_ris")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    assert args.batch_size > 0
    classes = json.loads((ROOT / "results/original_projection_ris/analysis.json").read_text())["class_ids"]
    assert len(classes) == 57
    for folder in ("figures", "tables"):
        (args.output_root / folder).mkdir(parents=True, exist_ok=True)
    blocks, sources = [], []
    started = time.monotonic()
    for j, cid in enumerate(classes):
        block, signature = measure(cid, args)
        blocks.append(block)
        sources.extend(signature)
        print(f"[measured] {j + 1}/{len(classes)} class {cid}; {time.monotonic() - started:.1f}s", flush=True)
    per_class, summary, cohorts, totals = summarize(blocks, classes)
    for suffix, table in (("per_class", per_class), ("summary", summary), ("cohorts", cohorts), ("top5_and_residual", totals)):
        table.to_csv(args.output_root / "tables" / f"{STEM}_{suffix}.csv", index=False)
    plot(summary, args.output_root)
    metadata = dict(class_ids=classes, weight=1, n_images=570000, eigenmodes=[1, 2, 3, 4, 5],
        samples="Original cfg_samples/cfg/w1/final.npy, same 57 classes and seeds 0..9999 as the ablation experiment",
        projection="a_i = u_i^T x, raw uncentered/unclipped generated output; fixed class covariance vectors individually normalized to unit length, as in centered-ablation generation",
        ris="all three RGB abs(x)>0.95; all RGB coordinates of those spatial pixels",
        one_sided="max(B,W)>0 and 10*min(B,W)<max(B,W)",
        two_sided="max(B,W)>0 and 10*min(B,W)>=max(B,W)",
        cohorts="RIS area strictly > 0, 5%, 10%, 20%; nested; selected separately within each color type",
        signed_numerator="S_ni = (u_i^T x_n) * sum_{p in RIS_n} sign(x_np) u_ip",
        denominator="D_n = sum_{p in RIS_n} abs(x_np)",
        sample_mean_percent="100 * mean_n(S_ni / D_n) among selected samples of that type",
        magnitude_pooled_percent="100 * sum_n(S_ni) / sum_n(D_n); weights each sample ratio by actual RIS magnitude",
        supplementary_unsigned="CSV also records sum_RIS abs(a_i*u_i) ratios; plots use signed additive attribution as in the existing magnitude-contribution analysis",
        normalization="Actual RIS magnitude denominator; no top5 renormalization. Top5 plus signed residual equals 100%; negative contributions retained",
        missing_colors="Positive-RIS images with B=W=0 excluded from both color groups; reported in cohort table",
        formats=["png", "pdf"], sources=sources,
        validation="Every image RIS/white/black count matched raw arrays; fixed basis orthonormality; direct per-mode reconstruction and signed residual identity checked per class; unsigned bounds; exact type partition, strict nested cohorts, sample counts and current source fingerprints checked")
    (args.output_root / f"{STEM}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lines = ["# w1 top eigenmode contributions to RIS magnitude", "",
        "Original w1 outputs: 57 classes × 10,000 samples. One-sided uses minor/major <10%; two-sided uses >=10% with at least one pure black/white RIS pixel. Cohorts: RIS area >0, >5%, >10%, >20%.", "",
        "For raw generated image x, a_i = u_i^T x. Signed magnitude S_ni = a_i sum_RIS sign(x)u_i; actual RIS magnitude D_n = sum_RIS |x|. The same fixed class covariance eigenmodes are used, individually normalized to unit length as in centered-ablation generation, without centering or sorting by per-sample contributions.", "",
        "- Sample mean: 100 mean(S_ni/D_n), equal weight per selected image.",
        "- Magnitude pooled: 100 sum(S_ni)/sum(D_n), weighted by actual RIS magnitude.",
        "- These plots show signed additive attribution, matching the existing magnitude analysis. Top-five shares are not rescaled to sum to 100%. Remaining attribution is in the residual table. Unsigned component ratios are supplementary CSV columns.", "",
        f"![Overview](figures/{STEM}_overview.png)", "",
        "| Cohort | Type | N | u1 mean / pooled (%) | u2 | u3 | u4 | u5 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (threshold, group), sub in summary.groupby(["threshold", "group"], sort=False):
        sub = sub.sort_values("mode")
        vals = [f"{r.sample_mean_percent:.2f} / {r.magnitude_pooled_percent:.2f}" for r in sub.itertuples()]
        lines.append(f"| {cohort_label(threshold)} | {group} | {int(sub.n_samples.iloc[0]):,} | " + " | ".join(vals) + " |")
    lines += ["", "Run from /path/to/workspace:", "", "```bash",
        "MPLCONFIGDIR=/tmp/user-matplotlib OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python Linear_CFG/edm/centered_eigenmode_ablation/plot_w1_ris_mode_contribution.py", "```", "",
        "Per-image measurements and source fingerprints are cached under cache/" + STEM + ". Validation details and full source paths are in the JSON. Figures are PNG/PDF only."]
    (args.output_root / f"README_{STEM}.md").write_text("\n".join(lines) + "\n")
    print(cohorts.to_string(index=False), flush=True)
    print(summary[["threshold", "group", "mode", "n_samples", "sample_mean_percent", "magnitude_pooled_percent"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
