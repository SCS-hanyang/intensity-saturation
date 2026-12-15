#!/usr/bin/env python3
"""Figures for appendix app6: eigenmode contributions to saturated magnitude versus CFG weight.

Reads the per-(class, weight) caches written by ``measure_contributions.py`` and builds,
for every CFG weight, the three cohorts of Figure 4.3 / app3 with the 5% color-ratio
definition:

* one sided:   saturated area > 10%, 20*min(B, W) <  max(B, W), max(B, W) > 0
* two sided:   saturated area > 10%, 20*min(B, W) >= max(B, W), max(B, W) > 0
* no saturated: 0 < saturated area < 1% (all color types; 1..40 of 4096 pixels)

Contribution of mode i in a cohort is the pooled ratio 100 * sum_n S_ni / sum_n D_n and the
residual is 100 minus the sum over u_1..u_5 (exact because the eigenbasis is complete).
Two figures are written to the parent ``app6`` directory (PNG and PDF):

* ``eigenmode_contributions_vs_cfg_weight_ratio5pct``: one panel per u_1..u_5 and the
  residual, grouped bars over CFG weight for the three cohorts.
* ``eigenmode_contributions_change_vs_w1_ratio5pct``: the same panels with the change of
  each pooled contribution relative to w=1, in percentage points.
* ``eigenmode_contributions_stacked_vs_cfg_weight_ratio5pct``: one panel per cohort, a
  100% stacked bar per CFG weight split into u_1..u_5 and the residual, with cohort sizes.
  ``..._w1to3`` is the same figure without the w=3.5 bars.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app6/tmp/source/plot_contributions.py').parent
CACHE = SOURCE / "data/cache"
TABLES = SOURCE / "tables"
N_MODES = 5
COLOR_RATIO = .05
HIGH_AREA, LOW_AREA = .10, .01
PIXELS = 4096
GROUPS = ("one_sided", "two_sided", "no_saturated")
COLORS = {"one_sided": "#4C78A8", "two_sided": "#E28E4B", "no_saturated": "#999999"}
LEGEND = {"one_sided": "One sided area (RIS > 10%)", "two_sided": "Two sided area (RIS > 10%)",
          "no_saturated": "no saturated (0 < RIS < 1%)"}
COMPONENTS = [rf"$u_{{{i}}}$" for i in range(1, N_MODES + 1)] + ["Residual"]
STEM_ABS = "eigenmode_contributions_vs_cfg_weight_ratio5pct"
STEM_DELTA = "eigenmode_contributions_change_vs_w1_ratio5pct"
STEM_STACK = "eigenmode_contributions_stacked_vs_cfg_weight_ratio5pct"
STACK_COLORS = ("#4C78A8", "#E28E4B", "#54A24B", "#B279A2", "#E45756", "#BAB0AC")
PANEL_TITLES = {"one_sided": "One sided area · RIS > 10%", "two_sided": "Two sided area · RIS > 10%",
                "no_saturated": "No saturated · 0 < RIS < 1%"}
BOOTSTRAP = dict(repetitions=2000, seed=20260921)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def composition(counts, ratio):
    major = counts[:, 1:].max(axis=1)
    minor = counts[:, 1:].min(axis=1)
    one = (major > 0) & (minor < ratio * major)
    two = (major > 0) & (minor >= ratio * major)
    np.testing.assert_array_equal(one.astype(int) + two + (major == 0), 1)
    return one, two


def cohort_masks(counts):
    area = counts[:, 0]
    one, two = composition(counts, COLOR_RATIO)
    high = area > HIGH_AREA * PIXELS
    low = (area > 0) & (area < LOW_AREA * PIXELS)
    np.testing.assert_array_equal(low, (area >= 1) & (area <= 40))
    return {"one_sided": high & one, "two_sided": high & two, "no_saturated": low}


def load(manifest):
    blocks = {}
    for cid in manifest["class_ids"]:
        for w in manifest["weights"]:
            path = CACHE / f"class_{cid:03d}_w{w:g}.npz"
            with np.load(path) as d:
                assert int(d["schema"]) == manifest["schema"] and int(d["class_idx"]) == cid
                assert float(d["weight"]) == w and float(d["alpha"]) == manifest["alpha"]
                np.testing.assert_array_equal(d["seed_values"], np.arange(manifest["samples_per_class"]))
                counts, signed, denom = d["counts"], d["signed"], d["denominator"]
            np.testing.assert_array_equal(denom > 0, counts[:, 0] > 0)
            assert signed.shape == (len(counts), N_MODES)
            blocks[(cid, w)] = dict(counts=counts, signed=signed, denominator=denom, path=path)
    return blocks


def summarize(manifest, blocks):
    per_class, rows, sizes = [], [], []
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    classes = manifest["class_ids"]
    for w in manifest["weights"]:
        # Per-class sums (needed for the pooled ratio and the class bootstrap).
        sums = {g: np.zeros((len(classes), N_MODES + 1)) for g in GROUPS}   # S_1..S_5, D
        ns = {g: np.zeros(len(classes), dtype=np.int64) for g in GROUPS}
        share_sums = {g: np.zeros((len(classes), N_MODES)) for g in GROUPS}
        for ci, cid in enumerate(classes):
            b = blocks[(cid, w)]
            masks = cohort_masks(b["counts"])
            for g in GROUPS:
                keep = masks[g]
                ns[g][ci] = keep.sum()
                if keep.any():
                    assert (b["denominator"][keep] > 0).all()
                    sums[g][ci, :N_MODES] = b["signed"][keep].sum(axis=0)
                    sums[g][ci, N_MODES] = b["denominator"][keep].sum()
                    share_sums[g][ci] = (b["signed"][keep] / b["denominator"][keep, None]).sum(axis=0)
                for i in range(N_MODES):
                    per_class.append(dict(weight=w, class_idx=cid, group=g, mode=i + 1, n_samples=int(keep.sum()),
                                          signed_magnitude=float(sums[g][ci, i]),
                                          actual_ris_magnitude=float(sums[g][ci, N_MODES])))
        for g in GROUPS:
            n = int(ns[g].sum())
            total_d = sums[g][:, N_MODES].sum()
            assert n > 0 and total_d > 0
            pooled = 100 * sums[g][:, :N_MODES].sum(axis=0) / total_d
            sample_mean = 100 * share_sums[g].sum(axis=0) / n
            # Class bootstrap of the pooled ratio (classes resampled with replacement).
            draws = rng.integers(0, len(classes), size=(BOOTSTRAP["repetitions"], len(classes)))
            boot_s = sums[g][draws].sum(axis=1)                    # (reps, 6)
            boot = 100 * boot_s[:, :N_MODES] / boot_s[:, N_MODES:]
            boot_res = 100 - boot.sum(axis=1)
            values = np.r_[pooled, 100 - pooled.sum()]
            lo = np.r_[np.percentile(boot, 2.5, axis=0), np.percentile(boot_res, 2.5)]
            hi = np.r_[np.percentile(boot, 97.5, axis=0), np.percentile(boot_res, 97.5)]
            for k, comp in enumerate(list(range(1, N_MODES + 1)) + ["residual"]):
                rows.append(dict(weight=w, group=g, component=comp, n_samples=n,
                                 magnitude_pooled_percent=float(values[k]),
                                 class_bootstrap_ci_low=float(lo[k]), class_bootstrap_ci_high=float(hi[k]),
                                 sample_mean_percent=float(sample_mean[k]) if k < N_MODES else float(100 - sample_mean.sum()),
                                 signed_magnitude=float(sums[g][:, k].sum()) if k < N_MODES else float(total_d - sums[g][:, :N_MODES].sum()),
                                 actual_ris_magnitude=float(total_d)))
            sizes.append(dict(weight=w, group=g, n_samples=n, n_classes_nonempty=int((ns[g] > 0).sum())))
    summary, per_class, sizes = pd.DataFrame(rows), pd.DataFrame(per_class), pd.DataFrame(sizes)
    # Pooled identity: signed_magnitude / actual_ris_magnitude reproduces the percent column.
    np.testing.assert_allclose(summary.magnitude_pooled_percent,
                               100 * summary.signed_magnitude / summary.actual_ris_magnitude, atol=1e-9)
    for (w, g), sub in summary.groupby(["weight", "group"]):
        np.testing.assert_allclose(sub.magnitude_pooled_percent.sum(), 100, atol=1e-9)
    return summary, per_class, sizes


def component_values(summary, w, g, column):
    sub = summary[(summary.weight == w) & (summary.group == g)]
    order = [str(i) for i in range(1, N_MODES + 1)] + ["residual"]
    sub = sub.set_index(sub.component.astype(str)).loc[order]
    return sub[column].to_numpy()


def draw(summary, weights, output_dir, delta):
    stem = STEM_DELTA if delta else STEM_ABS
    ws = [w for w in weights if not (delta and w == 1.)]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), facecolor="white")
    width, offsets = .245, (-.26, 0., .26)
    evidence = []
    for k, (ax, name) in enumerate(zip(axes.flat, COMPONENTS)):
        heights_all = []
        for offset, g in zip(offsets, GROUPS):
            values = np.array([component_values(summary, w, g, "magnitude_pooled_percent")[k] for w in ws])
            if delta:
                values = values - component_values(summary, 1., g, "magnitude_pooled_percent")[k]
            bars = ax.bar(np.arange(len(ws)) + offset, values, width=width, color=COLORS[g],
                          edgecolor="white", linewidth=.55, label=LEGEND[g])
            np.testing.assert_array_equal([b.get_height() for b in bars], values)
            ax.bar_label(bars, labels=[f"{v:+.1f}" if delta else f"{v:.1f}" for v in values],
                         padding=2, fontsize=7.2)
            heights_all.append(values)
            evidence.append(dict(component=name, group=g, weights=ws, values=values.tolist()))
        heights_all = np.concatenate(heights_all)
        lo, hi = min(0., heights_all.min()), max(0., heights_all.max())
        span = max(hi - lo, 2.)
        ax.set_ylim(lo - (.18 * span if lo < 0 else 0), hi + .22 * span)
        ax.set_xticks(np.arange(len(ws)))
        ax.set_xticklabels([f"{w:g}" for w in ws])
        ax.set_title(name, fontsize=13, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", ls="--", color=".83", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
        if delta:
            ax.axhline(0, color=".45", lw=.8)
        if k // 3 == 1:
            ax.set_xlabel("CFG weight")
        if k % 3 == 0:
            ax.set_ylabel("Change vs. $w=1$ (pp)" if delta else "Contribution ratio (%)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11,
               bbox_to_anchor=(.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, .955))
    paths = []
    for ext in ("png", "pdf"):
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(path.name)
        print(path, flush=True)
    plt.close(fig)
    return dict(stem=stem, files=paths, weights=ws, evidence=evidence)


def draw_stacked(summary, sizes, weights, output_dir, suffix=""):
    """One panel per cohort; each CFG weight is a 100% bar split into u1-u5 and the residual."""
    stem = STEM_STACK + suffix
    fig, axes = plt.subplots(1, 3, figsize=(14.4 if len(weights) > 4 else 12.4, 4.9), facecolor="white", sharey=True)
    evidence = []
    for ax, g in zip(axes, GROUPS):
        bottoms = np.zeros(len(weights))
        for k, (name, color) in enumerate(zip(COMPONENTS, STACK_COLORS)):
            values = np.array([component_values(summary, w, g, "magnitude_pooled_percent")[k] for w in weights])
            bars = ax.bar(np.arange(len(weights)), values, bottom=bottoms, width=.72, color=color,
                          edgecolor="white", linewidth=.6, label=name)
            for bar, v, b in zip(bars, values, bottoms):
                if v >= 3.0:
                    ax.text(bar.get_x() + bar.get_width() / 2, b + v / 2, f"{v:.1f}%", ha="center",
                            va="center", fontsize=8.2, color="white" if k != 5 else "#333333")
            evidence.append(dict(group=g, component=name, weights=list(weights), values=values.tolist()))
            bottoms = bottoms + values
        np.testing.assert_allclose(bottoms, 100, atol=1e-9)
        ns = [int(sizes[(sizes.weight == w) & (sizes.group == g)].n_samples.iloc[0]) for w in weights]
        ax.set_xticks(np.arange(len(weights)))
        ax.set_xticklabels([f"{w:g}\nN={n:,}" for w, n in zip(weights, ns)], fontsize=9.5)
        ax.set_xlabel("CFG weight")
        ax.set_title(PANEL_TITLES[g], fontsize=12.5, pad=8)
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Signed magnitude contribution (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=11,
               bbox_to_anchor=(.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, .93))
    paths = []
    for ext in ("png", "pdf"):
        path = output_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(path.name)
        print(path, flush=True)
    plt.close(fig)
    return dict(stem=stem, files=paths, weights=list(weights), colors=list(STACK_COLORS), evidence=evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SOURCE.parent)
    parser.add_argument("--weights", type=float, nargs="+", default=None,
                        help="subset of measured weights to plot (default: all measured)")
    args = parser.parse_args()
    manifest = json.loads((SOURCE / "data/measurement_manifest.json").read_text())
    weights = args.weights or manifest["weights"]
    assert all(w in manifest["weights"] for w in weights) and 1. in weights
    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.titlesize": 14, "axes.linewidth": .8,
                         "pdf.fonttype": 42})
    blocks = load(manifest)
    summary, per_class, sizes = summarize(manifest, blocks)
    TABLES.mkdir(exist_ok=True)
    summary.to_csv(TABLES / "contributions_by_cfg_weight_ratio5pct.csv", index=False)
    per_class.to_csv(TABLES / "per_class_contribution_sums_ratio5pct.csv", index=False)
    sizes.to_csv(TABLES / "cohort_sizes_by_cfg_weight_ratio5pct.csv", index=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = [draw(summary, weights, args.output_dir, delta=False),
               draw(summary, weights, args.output_dir, delta=True),
               draw_stacked(summary, sizes, weights, args.output_dir)]
    if 3.5 in weights:
        figures.append(draw_stacked(summary, sizes, [w for w in weights if w <= 3.], args.output_dir, suffix="_w1to3"))
    provenance = dict(
        classes=manifest["class_ids"], n_classes=len(manifest["class_ids"]),
        samples_per_class=manifest["samples_per_class"], weights_measured=manifest["weights"],
        weights_plotted=weights, alpha=manifest["alpha"], color_ratio=COLOR_RATIO,
        classification="one sided: 20*min(B,W)<max(B,W); two sided: 20*min(B,W)>=max(B,W); positive maximum required",
        cohorts={"one_sided": "saturated area > 10% (>409.6 of 4096 pixels), one sided",
                 "two_sided": "saturated area > 10%, two sided",
                 "no_saturated": "0 < saturated area < 1% (1..40 pixels), all color types"},
        magnitude="100 * sum_n S_ni / sum_n D_n pooled within (weight, cohort); S_ni = a_i * sum_R sign(x) u_i, "
                  "D_n = sum_R |x|; residual = 100 - sum over u1-u5 (sum_i S_ni = D_n for the complete basis)",
        basis=manifest["basis_root"], data_root=manifest["data_root"],
        w1_verification="per-class w=1 caches compared exactly against the earlier centered_eigenmode_ablation "
                        "measurement where available (see data/measurement_manifest.json log)",
        bootstrap={**BOOTSTRAP, "unit": "class", "level": .95},
        cache_hashes={p.name: sha256(p) for p in sorted(CACHE.glob("class_*.npz"))},
        tables=[p.name for p in sorted(TABLES.glob("*.csv"))], figures=figures,
        cohort_sizes=sizes.to_dict("records"))
    (SOURCE / "app6_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(sizes.pivot(index="weight", columns="group", values="n_samples").to_string())
    print(summary.pivot_table(index=["group", "component"], columns="weight",
                              values="magnitude_pooled_percent", sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
