#!/usr/bin/env python3
"""Add a low-RIS reference to the existing >10% one-/two-sided comparison."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_w1_ris_mode_contribution import ROOT, STEM, METHODS, signatures, composition

OUTPUT_STEM = STEM + "_area_gt10pct_with_low_ris_lt1pct"
COLORS = ("#287f78", "#875394", "#999999")


def main():
    out = ROOT / "results/original_projection_ris"
    metadata = json.loads((out / f"{STEM}.json").read_text())
    original = pd.read_csv(out / "tables" / f"{STEM}_summary.csv")
    blocks, caches = [], []
    for cid in metadata["class_ids"]:
        path = out / "cache" / STEM / f"class_{cid:03d}.npz"
        with np.load(path) as data:
            assert int(data["schema"]) == 1 and int(data["class_idx"]) == cid
            np.testing.assert_array_equal(data["seed_values"], np.arange(10000))
            sources = json.loads(str(data["sources"]))
            assert signatures([Path(s["path"]) for s in sources]) == sources
            blocks.append({k: data[k] for k in ("counts", "signed", "denominator")})
        caches.append(str(path))
    counts = np.concatenate([b["counts"] for b in blocks])
    signed = np.concatenate([b["signed"] for b in blocks])
    denom = np.concatenate([b["denominator"] for b in blocks])
    np.testing.assert_array_equal(denom > 0, counts[:, 0] > 0)
    low = (counts[:, 0] > 0) & (100 * counts[:, 0] < 4096)
    # With 4096 spatial pixels, strict 0<area<1% selects exactly 1..40 pixels.
    np.testing.assert_array_equal(low, (counts[:, 0] >= 1) & (counts[:, 0] <= 40))
    one, two, _ = composition(counts)
    masks = {"one_sided": (counts[:, 0] > .10 * 4096) & one,
             "two_sided": (counts[:, 0] > .10 * 4096) & two,
             "low_ris_all_colors": low}
    rows = []
    for group, keep in masks.items():
        assert keep.any() and (denom[keep] > 0).all()
        shares = signed[keep] / denom[keep, None]
        sample_mean = 100 * shares.mean(axis=0)
        pooled = 100 * signed[keep].sum(axis=0) / denom[keep].sum()
        np.testing.assert_allclose(pooled, 100 * np.average(shares, weights=denom[keep], axis=0), atol=1e-10)
        if group != "low_ris_all_colors":
            previous = original[(original.threshold == .10) & (original.group == group)].sort_values("mode")
            np.testing.assert_array_equal(previous.n_samples, int(keep.sum()))
            np.testing.assert_allclose(sample_mean, previous.sample_mean_percent, atol=1e-10)
            np.testing.assert_allclose(pooled, previous.magnitude_pooled_percent, atol=1e-10)
            # Keep the preceding CSV values exactly for the two original bar series.
            sample_mean = previous.sample_mean_percent.to_numpy()
            pooled = previous.magnitude_pooled_percent.to_numpy()
        for i in range(5):
            rows.append(dict(group=group, mode=i + 1, n_samples=int(keep.sum()),
                             sample_mean_percent=sample_mean[i], magnitude_pooled_percent=pooled[i],
                             actual_ris_magnitude=float(denom[keep].sum()),
                             signed_magnitude=float(signed[keep, i].sum()),
                             ris_area_min_exclusive=0. if group == "low_ris_all_colors" else .10,
                             ris_area_max_exclusive=.01 if group == "low_ris_all_colors" else None))
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "tables" / f"{OUTPUT_STEM}.csv", index=False)
    # Preserve the old y-range unless a new low-RIS value needs more room.
    vals = np.r_[original[[f"{m}_percent" for m in METHODS]].to_numpy().ravel(),
                 summary[[f"{m}_percent" for m in METHODS]].to_numpy().ravel()]
    lower, upper = min(0., vals.min()), max(0., vals.max())
    span = max(upper - lower, 5)
    limits = (lower - (.10 * span if lower < 0 else 0), upper + .26 * span)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))
    labels = ("One sided, RIS >10%", "Two sided, RIS >10%", "All colors, 0<RIS<1%")
    for ax, method in zip(axes, METHODS):
        for offset, group, label, color in zip((-.26, 0., .26), masks, labels, COLORS):
            sub = summary[summary.group == group].sort_values("mode")
            values = sub[f"{method}_percent"].to_numpy()
            ax.bar(np.arange(1, 6) + offset, values, width=.245, color=color,
                          edgecolor="white", linewidth=.6, label=f"{label} (n={int(sub.n_samples.iloc[0]):,})")
        ax.set(xticks=np.arange(1, 6), xticklabels=[rf"$u_{{{i}}}$" for i in range(1, 6)],
               xlabel="Eigenmode", ylabel="Magnitude contribution ratio (%)", ylim=limits)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.25, ls="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.axhline(0, color=".45", lw=.8)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.set_title("Mean of sample ratios" if method == "sample_mean" else "Ratio of pooled magnitudes", pad=12)
    fig.suptitle("w1 · RIS >10% one-/two-sided samples with a low-RIS reference", fontsize=16, y=.98)
    fig.text(.5, .917, "57 classes · original w1 outputs · contribution measured within each image's RIS region", ha="center", fontsize=10)
    fig.text(.5, .027,
             "One sided: minor/major <10%; two sided: >=10%. Low-RIS reference pools all colors with 0<area<1%.\n"
             "Signed attribution / actual RIS magnitude. Zero-RIS samples excluded (undefined ratio). No top-5 renormalization.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, .88), w_pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{OUTPUT_STEM}.{ext}", dpi=220)
    plt.close(fig)
    details = dict(original_definition=metadata, measurement_caches=caches,
        high_ris="Original RIS>10% one-sided and two-sided sample counts and both ratios preserved exactly from summary CSV",
        low_ris="All color types, 0<RIS area<1%, equivalent to 1..40 of 4096 pixels",
        low_ris_samples=int(low.sum()), zero_ris_excluded=int((counts[:, 0] == 0).sum()),
        region="RIS pixels only, including the low-RIS reference; not whole-image magnitude",
        validation="Source fingerprints and class/seed checks; strict pixel-count threshold; original group ratios reconstructed; pooled ratios equal RIS-magnitude-weighted sample ratios",
        colors=dict(one_sided=COLORS[0], two_sided=COLORS[1], all_colors=COLORS[2]),
        bar_value_labels=False, formats=["png", "pdf"])
    (out / f"{OUTPUT_STEM}.json").write_text(json.dumps(details, indent=2) + "\n")
    (out / f"README_{OUTPUT_STEM}.md").write_text(
        "# Three-group eigenmode magnitude comparison\n\n"
        "The original RIS>10% one-sided and two-sided bars retain their exact earlier values. "
        "The third series includes all color types with 0<RIS area<1%, measuring only their RIS pixels. "
        "Zero-RIS images are excluded because their magnitude ratio is undefined.\n\n"
        "Left: arithmetic mean of each selected sample's signed contribution / actual RIS magnitude. "
        "Right: summed signed contribution / summed actual RIS magnitude. "
        "Same normalized class covariance modes, original uncentered w1 images, and 10% color-ratio definition as before.\n\n"
        f"![Comparison](figures/{OUTPUT_STEM}.png)\n\n"
        f"Values: tables/{OUTPUT_STEM}.csv. PNG and PDF only.\n\n"
        "Run from /path/to/workspace:\n\n```bash\n"
        "MPLCONFIGDIR=/tmp/user-matplotlib OPENBLAS_NUM_THREADS=4 .venv/bin/python "
        "Linear_CFG/edm/centered_eigenmode_ablation/plot_w1_ris_mode_contribution_low_ris_reference.py\n```\n")
    print(summary[["group", "mode", "n_samples", "sample_mean_percent", "magnitude_pooled_percent"]].to_string(index=False))
    print(out / "figures" / f"{OUTPUT_STEM}.png")


if __name__ == "__main__":
    main()
