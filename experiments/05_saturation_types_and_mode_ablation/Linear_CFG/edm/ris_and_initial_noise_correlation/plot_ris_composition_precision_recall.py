#!/usr/bin/env python3
"""Split the existing sample-macro overlap results by actual RIS composition."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = {"full_probability_ode": "Full analytic ODE", "full_heun": "Full linear Heun"}
COHORTS = [("all", None), ("coverage_ge05", .05), ("coverage_ge10", .1),
           ("coverage_ge20", .2), ("coverage_ge50", .5)]
GROUPS = {"one_color": "One color RIS", "coexistence": "Coexistence RIS"}


def composition_masks(white, black, ratio=.05):
    major, minor = np.maximum(white, black), np.minimum(white, black)
    # Integer comparison preserves the strict decimal-ratio boundary exactly.
    threshold = Fraction(str(ratio))
    below = threshold.denominator * minor < threshold.numerator * major
    return {"one_color": (major > 0) & below,
            "coexistence": (major > 0) & ~below,
            "no_white_black": major == 0}


def count_colors(images, alpha):
    x = np.asarray(images, dtype=np.float32)
    return [(mask).sum((1, 2), dtype=np.int64) for mask in
            ((np.abs(x) > alpha).all(1), (x > alpha).all(1), (x < -alpha).all(1))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path,
                        default=Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_ris_composition_precision_recall.py').parent / "results/ris_mask_prediction")
    parser.add_argument("--alpha", type=float, default=.95)
    parser.add_argument("--composition-ratio", type=float, default=.05,
                        help="One color requires min(W,B)/max(W,B) strictly below this ratio.")
    parser.add_argument("--reuse-samples", action="store_true",
                        help="Reuse validated color counts from the previous per-sample table.")
    args = parser.parse_args()
    if not 0 < args.composition_ratio <= 1:
        parser.error("--composition-ratio must be in (0, 1]")
    ratio = args.composition_ratio
    root, alpha = args.results_root, args.alpha
    config = json.loads((root / "analysis_config.json").read_text())
    manifest = json.loads((root / "validation.json").read_text())
    data_root = Path(config["data_root"])
    reference = pd.read_csv(root / "tables/overall_metrics.csv")
    cache_stem = f"composition_precision_recall_sample_macro_alpha{round(alpha * 100):03d}"
    stem = cache_stem
    if ratio != .05:
        stem += f"_minmax{ratio:g}".replace(".", "p")
    cached_samples, cached_sources = None, {}
    if args.reuse_samples:
        previous_audit = json.loads((root / "tables" / f"{cache_stem}.json").read_text())
        assert previous_audit["alpha"] == alpha
        cached_sources = {s["class_idx"]: s for s in previous_audit["sources"]}
        cached_samples = pd.read_csv(root / "tables" / f"{cache_stem}_per_sample.csv.gz")
        assert set(cached_samples.class_idx) == set(manifest["classes"])
    chunks, sources = [], []
    for class_idx in manifest["classes"]:
        path = root / "raw" / f"class_{class_idx:03d}.npz"
        with np.load(path) as d:
            assert int(d["class_idx"]) == class_idx
            ai, = np.flatnonzero(np.isclose(d["ris_thresholds"], alpha))
            seeds = d["seeds"].copy()
            # Both the original image storage and the signed-count cache use sample order.
            np.testing.assert_array_equal(seeds, np.arange(len(seeds)))
            assert len(seeds) == manifest["samples_by_class"][str(class_idx)]
            actual = d["actual_count"][ai].astype(np.int64)
            methods = list(d["method_ids"])
            predicted = {m: d["predicted_count"][ai, methods.index(m)].astype(np.int64) for m in METHODS}
            overlap = {m: d["intersection_count"][ai, methods.index(m)].astype(np.int64) for m in METHODS}
            for m in METHODS:
                union = d["union_count"][ai, methods.index(m)].astype(np.int64)
                np.testing.assert_array_equal(union, actual + predicted[m] - overlap[m])
                assert np.all((overlap[m] >= 0) & (overlap[m] <= np.minimum(actual, predicted[m])))
        if cached_samples is not None:
            frame = cached_samples[cached_samples.class_idx == class_idx].copy()
            np.testing.assert_array_equal(frame.seed, seeds)
            np.testing.assert_array_equal(frame.actual_count, actual)
            for m in METHODS:
                np.testing.assert_array_equal(frame[f"{m}_predicted_count"], predicted[m])
                np.testing.assert_array_equal(frame[f"{m}_intersection_count"], overlap[m])
            white, black = frame.white_count.to_numpy(), frame.black_count.to_numpy()
            assert np.all((white >= 0) & (black >= 0) & (white + black <= actual))
            masks = composition_masks(white, black, previous_audit["minority_to_majority_threshold"])
            np.testing.assert_array_equal(frame.composition,
                                          np.select(list(masks.values()), list(masks), default="invalid"))
            masks = composition_masks(white, black, ratio)
            frame["composition"] = np.select(list(masks.values()), list(masks), default="invalid")
            chunks.append(frame)
            sources.append(cached_sources[class_idx])
            continue
        image_path = data_root / f"class_{class_idx}/cfg_samples/cfg/w1/final.npy"
        images = np.load(image_path, mmap_mode="r")
        assert images.shape == (len(seeds), 3, 64, 64)
        cache = root.parent / "cfg_weight_signed_ris_balance/raw" / path.name
        use_cache = False
        if cache.exists():
            with np.load(cache) as d:
                if np.isclose(float(d["pixel_threshold"]), alpha):
                    assert int(d["class_idx"]) == class_idx
                    wi, = np.flatnonzero(np.isclose(d["weights"], 1.))
                    absolute, white, black = [d[k][wi].astype(np.int64) for k in
                                               ("absolute_count", "white_count", "black_count")]
                    np.testing.assert_array_equal(absolute, actual)
                    ids = np.array([0, len(seeds) // 2, len(seeds) - 1])
                    for expected, observed in zip((absolute, white, black), count_colors(images[ids], alpha)):
                        np.testing.assert_array_equal(expected[ids], observed)
                    use_cache = True
        if not use_cache:
            absolute, white, black = [np.empty(len(seeds), dtype=np.int64) for _ in range(3)]
            for start in range(0, len(seeds), 256):
                stop = min(start + 256, len(seeds))
                for target, observed in zip((absolute, white, black), count_colors(images[start:stop], alpha)):
                    target[start:stop] = observed
            np.testing.assert_array_equal(absolute, actual)
        assert np.all((white >= 0) & (black >= 0) & (white + black <= actual))
        masks = composition_masks(white, black, ratio)
        np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), np.ones(len(seeds)))
        frame = pd.DataFrame({"class_idx": class_idx, "seed": seeds, "actual_count": actual,
                              "white_count": white, "black_count": black})
        frame["composition"] = np.select(list(masks.values()), list(masks), default="invalid")
        for m in METHODS:
            frame[f"{m}_predicted_count"] = predicted[m]
            frame[f"{m}_intersection_count"] = overlap[m]
        chunks.append(frame)
        sources.append({"class_idx": class_idx, "overlap": str(path.resolve()),
                        "color_counts": str(cache.resolve() if use_cache else image_path),
                        "cached_counts_checked_against_images": use_cache})
        print(f"Validated class {class_idx:03d} ({'cached' if use_cache else 'recomputed'} colors)", flush=True)
    samples = pd.concat(chunks, ignore_index=True)
    rows, population = [], []
    for cohort, coverage in COHORTS:
        selected = samples if coverage is None else samples[samples.actual_count >= math.ceil(4096 * coverage)]
        # Reproduce the source figure before splitting, including its zero-denominator rule.
        for method in METHODS:
            if cohort == "coverage_ge05":
                # The original source figure has no 5%-coverage row.
                continue
            ref = reference[(np.isclose(reference.ris_threshold, alpha)) &
                            (reference.cohort == cohort) & (reference.method_id == method)].iloc[0]
            assert len(selected) == ref.n_samples
            assert selected.actual_count.sum() == ref.actual_pixels
            for metric, denom in [("precision", selected[f"{method}_predicted_count"]),
                                  ("recall", selected.actual_count)]:
                valid = denom > 0
                value = (selected.loc[valid, f"{method}_intersection_count"] / denom[valid]).mean()
                np.testing.assert_allclose(value, ref[f"sample_macro_{metric}"], rtol=1e-12, atol=1e-12)
        population.append({"cohort": cohort, "n_samples": len(selected),
                           **{g: int((selected.composition == g).sum()) for g in masks},
                           "zero_actual_ris": int((selected.actual_count == 0).sum()),
                           "mixed_sign_only_ris": int(((selected.actual_count > 0) &
                                                       (selected.composition == "no_white_black")).sum())})
        for group in GROUPS:
            subset = selected[selected.composition == group]
            for method, label in METHODS.items():
                row = {"ris_threshold": alpha, "minority_to_majority_threshold": ratio,
                       "cohort": cohort, "coverage_threshold": coverage,
                       "composition": group, "method_id": method, "method_label": label,
                       "n_samples": len(subset)}
                for metric, denom in [("precision", subset[f"{method}_predicted_count"]),
                                      ("recall", subset.actual_count)]:
                    valid = denom > 0
                    row[metric] = (subset.loc[valid, f"{method}_intersection_count"] / denom[valid]).mean()
                    row[f"{metric}_valid_n"] = int(valid.sum())
                rows.append(row)
    result = pd.DataFrame(rows)
    for directory in ("tables", "figures"):
        (root / directory).mkdir(exist_ok=True)
    result.to_csv(root / "tables" / f"{stem}.csv", index=False)
    samples.to_csv(root / "tables" / f"{stem}_per_sample.csv.gz", index=False)
    audit = {"alpha": alpha, "minority_to_majority_threshold": ratio,
             "one_color": f"max(W,B)>0 and min(W,B)/max(W,B)<{ratio:g}",
             "coexistence": f"max(W,B)>0 and min(W,B)/max(W,B)>={ratio:g}",
             "white": "all RGB > alpha", "black": "all RGB < -alpha",
             "overlap_mask": config["ris_mask"],
             "group_assignment": "actual w1 images; same sample groups for both predictors",
             "aggregation": "mean of per-sample ratios; zero denominators excluded independently per metric",
             "no_white_black": "excluded from both groups, including mixed-sign-only RIS",
             "n_classes": len(chunks), "populations": population,
             "source_figure_metrics_reproduced": True, "sources": sources}
    (root / "tables" / f"{stem}.json").write_text(json.dumps(audit, indent=2) + "\n")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(len(COHORTS), 2, figsize=(12, 3 * len(COHORTS)),
                             layout="constrained", sharex=True)
    colors = ["#3274a1", "#dd8452"]
    for ri, (cohort, coverage) in enumerate(COHORTS):
        cohort_title = "All samples with white/black RIS" if coverage is None else f"Actual coverage >= {coverage:.0%}"
        for ci, metric in enumerate(("precision", "recall")):
            ax = axes[ri, ci]
            for gi, (group, label) in enumerate(GROUPS.items()):
                group_rows = result[(result.cohort == cohort) & (result.composition == group)].set_index("method_id")
                for mi, method in enumerate(METHODS):
                    y = gi + (mi - .5) * .3
                    value = group_rows.loc[method, metric]
                    ax.barh(y, value, height=.26, color=colors[mi], label=METHODS[method] if gi == 0 else None)
                    if np.isfinite(value):
                        ax.text(value + .012, y, f"{value:.3f}", va="center", fontsize=10)
            group_counts = [int(result[(result.cohort == cohort) & (result.composition == g)].iloc[0].n_samples) for g in GROUPS]
            ax.set_yticks([0, 1], [f"{label}\nn={n:,}" for label, n in zip(GROUPS.values(), group_counts)])
            ax.invert_yaxis()
            ax.set(xlim=(0, 1.07), title=f"{cohort_title}\n{metric.capitalize()}")
            ax.set_xticks(np.arange(0, 1.01, .2))
            ax.grid(axis="x", alpha=.2)
            ax.set_axisbelow(True)
            ax.tick_params(labelbottom=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2)
    fig.suptitle(f"RIS-mask prediction by actual color composition | alpha={alpha:g}\n"
                 f"Sample-macro mean | One color: minority/majority < {ratio:.0%}; coexistence: >= {ratio:.0%}", fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(root / "figures" / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    lines = [f"# RIS composition precision / recall (alpha={alpha:g})", "",
             "Actual white: all RGB > alpha; actual black: all RGB < -alpha.",
             f"One color: min(W,B)/max(W,B) < {ratio:g}; coexistence: >= {ratio:g}.",
             "Samples with W=B=0 are excluded from both groups and counted in the JSON audit.",
             "Overlap uses the original absolute-RGB RIS mask. Metrics are sample-macro means;",
             "samples with zero metric denominator are excluded separately for precision and recall.", "",
             "| Coverage | Group | Method | N | Precision | Recall |", "|---|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['cohort']} | {row['composition']} | {row['method_label']} | "
                     f"{row['n_samples']:,} | {row['precision']:.6f} | {row['recall']:.6f} |")
    (root / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print(result.to_string(index=False))
    print(json.dumps(population, indent=2))
    print(root / "figures" / f"{stem}.png")


if __name__ == "__main__":
    main()
