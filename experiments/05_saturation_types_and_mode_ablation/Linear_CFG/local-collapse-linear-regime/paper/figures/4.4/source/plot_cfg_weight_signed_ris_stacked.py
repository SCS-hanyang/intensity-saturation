#!/usr/bin/env python3
"""Plot RIS >= 10% as stacked sample counts without titles or footnotes."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter, MaxNLocator, PercentFormatter


SOURCE_DIR = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/4.4/source/plot_cfg_weight_signed_ris_stacked.py').parent
FIGURE_DIR = SOURCE_DIR.parent


def strict_five_percent_rows():
    import numpy as np

    results = SOURCE_DIR.parents[4] / "edm/ris_and_initial_noise_correlation/results"
    manifest = json.loads((results / "cfg_weight_signed_ris_balance_50classes_manifest.json").read_text())
    weights = [1, 2, 2.5, 3, 3.5]
    counts = np.zeros((5, 4), dtype=np.int64)
    for class_id in manifest["common_class_ids"]:
        with np.load(results / "cfg_weight_signed_ris_balance/raw" / f"class_{class_id:03d}.npz") as raw:
            np.testing.assert_array_equal(raw["weights"], weights)
            cohort = raw["absolute_count"] >= 410
            white = raw["white_count"].astype(np.int64)
            black = raw["black_count"].astype(np.int64)
            minority = np.minimum(white, black)
            majority = np.maximum(white, black)
            valid = cohort & (majority > 0)
            # Integer comparisons preserve the exact 1/20 boundary.
            masks = [valid & (20 * minority < majority),
                     valid & (20 * minority > majority),
                     cohort & (majority == 0),
                     valid & (20 * minority == majority)]
            for j, mask in enumerate(masks):
                counts[:, j] += mask.sum(axis=1)
    with (results / "tables/cfg_weight_signed_ris_balance_50classes.csv").open(newline="") as handle:
        baseline = {float(r["weight"]): r for r in csv.DictReader(handle)
                    if float(r["ris_min_coverage"]) == .1}
    rows = []
    for weight, (one, two, other, equal) in zip(weights, counts.tolist()):
        ref = baseline[weight]
        assert one == int(ref["n_one_color_dominant"])
        assert two + equal == int(ref["n_balanced_black_white"])
        assert other == int(ref["n_no_pure_black_or_white"])
        assert one + two + other + equal == int(ref["n_ris_samples"])
        rows.append(dict(weight=weight, n_one_color_dominant=one,
                         n_balanced_black_white=two, n_no_pure_black_or_white=other,
                         n_equal_ratio=equal, n_ris_samples=one + two + other + equal,
                         n_total_samples=int(ref["n_total_samples"]),
                         minority_to_majority_min_ratio=.05))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-other", action="store_true",
                        help="Retain the full RIS denominator and show unclassified samples in gray.")
    parser.add_argument("--no-percentages", action="store_true",
                        help="Export a separate figure without percentage labels inside the bars.")
    parser.add_argument("--strict-five-percent", action="store_true",
                        help="Use ratio < 5%% and ratio > 5%%, excluding exact equality.")
    parser.add_argument("--population-percent", action="store_true",
                        help="Express bar heights and top labels as percentages of all generated samples.")
    args = parser.parse_args()
    source = SOURCE_DIR / "cfg_weight_signed_ris_balance_50classes_ratio10pct.csv"
    if args.strict_five_percent:
        rows = strict_five_percent_rows()
    else:
        with source.open(newline="") as handle:
            rows = sorted((r for r in csv.DictReader(handle)
                           if abs(float(r["ris_min_coverage"]) - .1) < 1e-9),
                          key=lambda r: float(r["weight"]))
    assert [float(r["weight"]) for r in rows] == [1, 2, 2.5, 3, 3.5]
    data = []
    for row in rows:
        one = int(row["n_one_color_dominant"])
        two = int(row["n_balanced_black_white"])
        other = int(row["n_no_pure_black_or_white"])
        equal = int(row.get("n_equal_ratio", 0))
        total = int(row["n_ris_samples"])
        assert one + two + other + equal == total
        other += equal
        plotted_total = total if args.include_other else one + two
        data.append(dict(weight=float(row["weight"]), one_sided_count=one,
                         two_sided_count=two, other_count=other,
                         full_ris_count=total, plotted_total=plotted_total,
                         one_sided_percent=100 * one / plotted_total,
                         two_sided_percent=100 * two / plotted_total,
                         other_percent=100 * other / plotted_total if args.include_other else 0))
        if args.strict_five_percent:
            data[-1]["equal_ratio_count"] = equal
            data[-1]["no_pure_color_count"] = other - equal
        if args.population_percent:
            population = int(row["n_total_samples"])
            assert population > 0 and total <= population
            data[-1].update(total_generated_samples=population,
                            plotted_population_percent=100 * plotted_total / population,
                            full_ris_population_percent=100 * total / population)
    stem = "cfg_weight_signed_ris_balance_50classes_ratio10pct_ris10pct_stacked"
    if args.strict_five_percent:
        stem = stem.replace("ratio10pct", "ratio5pct_strict")
    if args.include_other:
        stem += "_all_ris"
    if args.no_percentages:
        stem += "_no_percentages"
    if args.population_percent:
        stem += "_population_percent"
    with (SOURCE_DIR / f"{stem}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

    label_scale = 1.1 if args.strict_five_percent else 1.0
    title_scale = 1.728 if args.population_percent else 1.0
    tick_scale = 1.44 if args.population_percent else 1.0
    top_label_scale = 1.44 if args.population_percent else 1.0
    bar_width = .75 if args.strict_five_percent else .61
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.labelsize": 13 * label_scale * title_scale,
                         "xtick.labelsize": 12 * label_scale * tick_scale,
                         "ytick.labelsize": 12 * label_scale * tick_scale, "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.subplots_adjust(left=.135, right=.975, bottom=.12, top=.88)
    if args.population_percent:
        fig.subplots_adjust(left=.15, bottom=.15, top=.84)
    x = list(range(len(data)))
    bottom = [0.] * len(data)
    max_total = max(r["plotted_population_percent"] if args.population_percent else r["plotted_total"]
                    for r in data)
    series = [("one sided", "one_sided_count", "one_sided_percent", "#4C78A8", "white"),
              ("two sided", "two_sided_count", "two_sided_percent", "#E28E4B", "#322416")]
    if args.include_other:
        series.append(("other", "other_count", "other_percent", "#9A9A9A", "#374151"))
    for label, field, percent_field, color, text_color in series:
        heights = [100 * r[field] / r["total_generated_samples"] if args.population_percent else r[field]
                   for r in data]
        ax.bar(x, heights, bottom=bottom, width=bar_width, color=color, label=label)
        for i, height in enumerate(heights):
            if label != "other" and not args.no_percentages:
                ax.text(i, bottom[i] + height / 2, f"{data[i][percent_field]:.1f}%",
                        ha="center", va="center", color=text_color,
                        fontsize=9 if height < .05 * max_total else 14,
                        fontweight="semibold")
        bottom = [b + h for b, h in zip(bottom, heights)]
    for i, row in enumerate(data):
        expected = row["plotted_population_percent"] if args.population_percent else row["plotted_total"]
        assert abs(bottom[i] - expected) < 1e-9
        top_label = f"{expected:.1f}%" if args.population_percent else f"{row['plotted_total']:,}"
        ax.annotate(top_label, (i, bottom[i]),
                xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                fontsize=13 * label_scale * top_label_scale, fontweight="semibold", color="#172B40")
    ax.set(ylim=(0, max_total * 1.12), xlim=(-.65, len(data) - .35),
           xlabel="CFG weight", ylabel="Saturated samples (%)" if args.population_percent else "Number of samples")
    ax.set_xticks(x, [f"{r['weight']:g}" for r in data])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0) if args.population_percent
                                else StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E7EB", linewidth=.8)
    ax.tick_params(axis="both", length=0, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.04),
              ncol=len(series), frameon=False, fontsize=13 * title_scale)
    for extension in ("png", "pdf"):
        path = FIGURE_DIR / f"{stem}.{extension}"
        fig.savefig(path, dpi=250, facecolor="white")
        print(path)
    plt.close(fig)
    for row in data:
        print(row)


if __name__ == "__main__":
    main()
