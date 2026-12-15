#!/usr/bin/env python3
"""Measure non-RIS magnitude attribution in the existing high-RIS w1 cohorts."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_w1_ris_mode_contribution import ROOT, STEM as RIS_STEM, METHODS, signatures, composition
from plot_w1_ris_mode_contribution_low_ris_reference import COLORS, OUTPUT_STEM as LOW_STEM

STEM = "w1_nonris_top5_magnitude_contribution_ratio10pct"
THRESHOLDS = (.05, .10, .20)
OUT = ROOT / "results/original_projection_ris"


def measure(cid):
    ris_cache = OUT / "cache" / RIS_STEM / f"class_{cid:03d}.npz"
    with np.load(ris_cache) as data:
        assert int(data["schema"]) == 1 and int(data["class_idx"]) == cid
        np.testing.assert_array_equal(data["seed_values"], np.arange(10000))
        sources = json.loads(str(data["sources"]))
        assert signatures([Path(s["path"]) for s in sources]) == sources
        counts = data["counts"].copy()
        ris_signed, ris_denom = data["signed"].copy(), data["denominator"].copy()
    sample_ids = np.flatnonzero(counts[:, 0] > .05 * 4096)
    signature = signatures([ris_cache, *[Path(s["path"]) for s in sources]])
    cache = OUT / "cache" / STEM / f"class_{cid:03d}.npz"
    if cache.exists():
        with np.load(cache) as d:
            if int(d["schema"]) == 1 and json.loads(str(d["sources"])) == signature:
                np.testing.assert_array_equal(d["sample_index"], sample_ids)
                return {k: d[k] for k in ("counts", "signed", "denominator", "sample_index")}
    image_path, basis_path = (Path(s["path"]) for s in sources[:2])
    with np.load(basis_path) as d:
        u = d["basis"][:, :5].astype(np.float64)
    u /= np.linalg.norm(u, axis=0)
    np.testing.assert_allclose(u.T @ u, np.eye(5), atol=1e-4)
    images = np.load(image_path, mmap_mode="r")
    assert images.shape == (10000, 3, 64, 64)
    signed = np.empty((len(sample_ids), 5))
    denom = np.empty(len(sample_ids))
    for start in range(0, len(sample_ids), 256):
        ids = sample_ids[start:start + 256]
        original = images[ids].astype(np.float32)
        assert np.isfinite(original).all()
        ris = (np.abs(original) > .95).all(axis=1)
        np.testing.assert_array_equal(ris.sum((1, 2)), counts[ids, 0])
        x = original.reshape(-1, 12288).astype(np.float64)
        region = np.broadcast_to(~ris[:, None], original.shape).reshape(-1, 12288)
        coefficients = x @ u
        nonris_s = coefficients * ((np.sign(x) * region) @ u)
        nonris_d = (np.abs(x) * region).sum(axis=1)
        full_s = coefficients * (np.sign(x) @ u)
        np.testing.assert_allclose(nonris_s + ris_signed[ids], full_s, atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(nonris_d + ris_denom[ids], np.abs(x).sum(1), atol=1e-8, rtol=1e-12)
        if start == 0:
            explicit = np.stack([(np.sign(x) * region * coefficients[:, i, None] * u[:, i]).sum(1)
                                 for i in range(5)], axis=1)
            np.testing.assert_allclose(nonris_s, explicit, atol=1e-8, rtol=1e-10)
            residual = x - coefficients @ u.T
            np.testing.assert_allclose(nonris_s.sum(1) + (np.sign(x) * residual * region).sum(1), nonris_d,
                                       atol=1e-8, rtol=1e-10)
        signed[start:start + len(ids)], denom[start:start + len(ids)] = nonris_s, nonris_d
    assert (denom >= 0).all()
    np.testing.assert_allclose(signed[denom == 0], 0, atol=1e-10)
    assert signatures([ris_cache, *[Path(s["path"]) for s in sources]]) == signature
    result = dict(counts=counts[sample_ids], signed=signed, denominator=denom, sample_index=sample_ids)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, schema=1, class_idx=cid, sources=json.dumps(signature), **result)
    return result


def summarize(blocks, classes):
    rows = []
    for cid, d in zip(classes, blocks):
        one, two, _ = composition(d["counts"])
        for threshold in THRESHOLDS:
            eligible = d["counts"][:, 0] > threshold * 4096
            for group, mask in (("one_sided", one), ("two_sided", two), ("all_colors", np.ones(len(one), bool))):
                cohort = eligible & mask
                keep = cohort & (d["denominator"] > 0)
                denom, signed = d["denominator"][keep], d["signed"][keep]
                shares = signed / denom[:, None]
                for mode in range(5):
                    rows.append(dict(class_idx=cid, threshold=threshold, group=group, mode=mode + 1,
                        n_samples=int(cohort.sum()), n_defined=int(keep.sum()),
                        n_zero_nonris=int((cohort & ~keep).sum()),
                        signed_magnitude=float(signed[:, mode].sum()), actual_nonris_magnitude=float(denom.sum()),
                        sample_ratio_sum=float(shares[:, mode].sum())))
    per_class = pd.DataFrame(rows)
    summary = per_class.drop(columns="class_idx").groupby(["threshold", "group", "mode"], as_index=False).sum()
    summary["sample_mean_percent"] = 100 * summary.sample_ratio_sum / summary.n_defined.replace(0, np.nan)
    summary["magnitude_pooled_percent"] = 100 * summary.signed_magnitude / summary.actual_nonris_magnitude.replace(0, np.nan)
    reference = pd.read_csv(OUT / "tables" / f"{RIS_STEM}_summary.csv")
    for row in summary[summary.group != "all_colors"].itertuples():
        old = reference[(reference.threshold == row.threshold) & (reference.group == row.group) & (reference["mode"] == row.mode)]
        assert len(old) == 1 and int(old.n_samples.iloc[0]) == row.n_samples
    return per_class, summary


def plot(summary):
    ris = pd.read_csv(OUT / "tables" / f"{RIS_STEM}_summary.csv")
    low = pd.read_csv(OUT / "tables" / f"{LOW_STEM}.csv")
    low = low[low.group == "low_ris_all_colors"].sort_values("mode")
    selected = summary[summary.group != "all_colors"]
    fields = [f"{m}_percent" for m in METHODS]
    vals = np.r_[ris[ris.threshold > 0][fields].to_numpy().ravel(),
                 selected[fields].to_numpy().ravel(), low[fields].to_numpy().ravel()]
    lo, hi = min(0., vals.min()), max(0., vals.max())
    span = max(hi - lo, 5.)
    limits = (lo - (.10 * span if lo < 0 else 0), hi + .28 * span)

    def panel(ax, threshold, method, region):
        source = ris if region == "RIS" else summary
        offsets = (-.26, 0.) if region == "RIS" else (-.19, .19)
        width = .245 if region == "RIS" else .36
        for offset, group, label, color in zip(offsets, ("one_sided", "two_sided"),
                                               ("One sided", "Two sided"), COLORS[:2]):
            sub = source[(source.threshold == threshold) & (source.group == group)].sort_values("mode")
            count = int(sub.n_samples.iloc[0])
            count_text = f"n={count:,}"
            if region == "non-RIS" and sub.n_defined.iloc[0] != count:
                count_text = f"n={int(sub.n_defined.iloc[0]):,}/{count:,} defined"
            ax.bar(np.arange(1, 6) + offset, sub[f"{method}_percent"], width=width,
                   color=color, edgecolor="white", linewidth=.6, label=f"{label} ({count_text})")
        if region == "RIS":
            ax.bar(np.arange(1, 6) + .26, low[f"{method}_percent"], width=.245,
                   color=COLORS[2], edgecolor="white", linewidth=.6,
                   label=f"All colors, 0<RIS<1% (n={int(low.n_samples.iloc[0]):,})")
        ax.set(xticks=np.arange(1, 6), xticklabels=[rf"$u_{{{i}}}$" for i in range(1, 6)],
               xlabel="Eigenmode", ylabel=f"Contribution to {region} magnitude (%)", ylim=limits)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color=".45", lw=.8)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.set_title(f"{region} region · " + ("mean of sample ratios" if method == "sample_mean"
                                               else "ratio of pooled magnitudes"), fontsize=12, pad=12)

    stems = []
    for threshold in THRESHOLDS:
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 10))
        for row, region in enumerate(("RIS", "non-RIS")):
            for col, method in enumerate(METHODS):
                panel(axes[row, col], threshold, method, region)
        fig.suptitle(f"w1 · RIS area >{threshold:.0%}: RIS and non-RIS eigenmode contributions", fontsize=17, y=.98)
        fig.text(.5, .941, "57 classes · original w1 · same one-/two-sided samples in both rows", ha="center", fontsize=11)
        fig.text(.5, .032,
            "Each row uses its own region's actual magnitude as denominator. Non-RIS is the exact complement of the RIS mask.\n"
            "One sided: minor/major <10%; two sided: >=10%. Gray: low-RIS reference, RIS region only (top row).\n"
            "Signed attribution; no top-5 renormalization. Undefined zero-magnitude regions excluded. Shared y-scale; no bar value labels.",
            ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .13, 1, .915), h_pad=2.5, w_pad=2)
        stem = f"w1_ris_nonris_top5_magnitude_contribution_ratio10pct_area_gt{int(threshold * 100)}pct_with_low_ris_lt1pct"
        for ext in ("png", "pdf"):
            fig.savefig(OUT / "figures" / f"{stem}.{ext}", dpi=220)
        plt.close(fig)
        stems.append(stem)
    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    for col, threshold in enumerate(THRESHOLDS):
        for row, method in enumerate(METHODS):
            panel(axes[row, col], threshold, method, "non-RIS")
            axes[row, col].set_title(f"RIS area >{threshold:.0%}\n" + axes[row, col].get_title(), fontsize=11)
    fig.suptitle("w1 · Eigenmode contributions within non-RIS regions", fontsize=19, y=.98)
    fig.text(.5, .939, "Sample selection by RIS area; magnitude measured only outside RIS. Same cohorts as the original RIS plots.",
             ha="center", fontsize=11)
    fig.text(.5, .024, "One sided: minor/major <10%; two sided: >=10%. Actual non-RIS magnitude denominator; signed attribution; no top-5 renormalization.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .075, 1, .91), h_pad=2.6, w_pad=1.7)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"{STEM}_overview.{ext}", dpi=220)
    plt.close(fig)
    return stems


def main():
    meta = json.loads((OUT / f"{RIS_STEM}.json").read_text())
    classes = meta["class_ids"]
    blocks = []
    start = time.monotonic()
    for j, cid in enumerate(classes):
        blocks.append(measure(cid))
        if (j + 1) % 10 == 0 or j + 1 == len(classes):
            print(f"[non-RIS] {j + 1}/{len(classes)} classes; {time.monotonic() - start:.1f}s", flush=True)
    per_class, summary = summarize(blocks, classes)
    per_class.to_csv(OUT / "tables" / f"{STEM}_per_class.csv", index=False)
    summary.to_csv(OUT / "tables" / f"{STEM}_summary.csv", index=False)
    stems = plot(summary)
    definitions = dict(class_ids=classes, weight=1, thresholds=list(THRESHOLDS),
        selection="Original w1 images with RIS area strictly >5%, >10%, >20%; exactly the previous RIS cohorts",
        region="Exact spatial complement of RIS pixel mask all RGB abs(x)>0.95; includes all three RGB channels at each non-RIS pixel",
        coefficient="a_i=u_i^T x for full raw uncentered image; fixed individually normalized class covariance eigenvectors",
        numerator="S_ni = a_ni * sum_{p in nonRIS_n} sign(x_np) u_ip",
        denominator="D_n = sum_{p in nonRIS_n} abs(x_np)",
        sample_mean="100 * mean(S_ni/D_n) over defined samples",
        magnitude_pooled="100 * sum(S_ni)/sum(D_n)",
        zero_nonris="Non-RIS magnitude zero: undefined ratio, excluded from both estimators; counts reported",
        validation="Source fingerprints; per-image RIS counts; per-batch signed RIS+nonRIS=full attribution and magnitude identity; explicit per-mode and residual reconstruction per class; original cohort counts matched",
        colors=dict(one_sided=COLORS[0], two_sided=COLORS[1], all_colors=COLORS[2]),
        bar_value_labels=False, figure_formats=["png", "pdf"])
    (OUT / f"{STEM}.json").write_text(json.dumps(definitions, indent=2) + "\n")
    lines = ["# w1 non-RIS eigenmode contributions", "",
        "57 original w1 classes, 10,000 seeds per class. Samples are selected by RIS area >5%, >10%, or >20%. "
        "Non-RIS is the exact spatial complement of the all-RGB |x|>0.95 RIS mask. "
        "The full-image projection coefficient a_i=u_i^T x uses the same individually normalized covariance eigenmodes.", "",
        "For each region R, signed attribution is S_ni=a_ni sum_R sign(x)u_i, and its actual magnitude is D_n=sum_R |x|. "
        "Sample mean = 100 mean(S_ni/D_n); magnitude pooled = 100 sum(S_ni)/sum(D_n). "
        "Each panel's denominator comes from the region it measures. No top-five renormalization.", "",
        "Each threshold figure retains the previous one-/two-sided RIS results and low-RIS gray reference in the top row. "
        "The new bottom row measures non-RIS in the SAME high-RIS one-/two-sided samples. "
        "The gray low-RIS reference measures RIS only and is shown only in the top row.", "",
        "One sided is teal, two sided purple, all colors gray. Bar value labels are omitted. PNG and PDF only.", ""]
    for threshold, stem in zip(THRESHOLDS, stems):
        lines.append(f"- [RIS area >{threshold:.0%}: RIS + non-RIS comparison](figures/{stem}.png)")
    lines += [f"- [Non-RIS overview](figures/{STEM}_overview.png)", "",
        f"Tables: tables/{STEM}_summary.csv and tables/{STEM}_per_class.csv. "
        "n_samples retains the original cohort count; n_defined excludes zero non-RIS magnitude. "
        "The all_colors table rows additionally include every eligible color type, including mixed-sign-only RIS samples.", "",
        "Validation: every source fingerprint checked; measured RIS counts match existing caches; "
        "RIS+non-RIS signed contributions and magnitudes reconstruct whole-image values; "
        "direct spatial and residual attribution checked in every class; original color/threshold cohort counts matched.", "",
        "Run from /path/to/workspace:", "", "```bash",
        "MPLCONFIGDIR=/tmp/user-matplotlib OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python Linear_CFG/edm/centered_eigenmode_ablation/plot_w1_nonris_mode_contribution.py", "```"]
    (OUT / f"README_{STEM}.md").write_text("\n".join(lines) + "\n")
    print(summary[summary["mode"] == 1].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
