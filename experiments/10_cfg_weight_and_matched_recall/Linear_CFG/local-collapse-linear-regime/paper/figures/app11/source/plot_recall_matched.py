"""Compare existing measured runs at approximately matched recall.

Run with Python and matplotlib. All outputs are written to app11.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app11/source/plot_recall_matched.py').parent
OUT = SOURCE.parent
TOLERANCE = 0.002
EPS = 1e-12
METRICS = [("precision", "Precision"), ("eca10", "ECA@10"),
           ("saturation", "HSV saturation")]


def match(reference, candidates):
    near = [r for r in candidates
            if abs(r["recall"] - reference["recall"]) <= TOLERANCE + EPS]
    if near:
        return min(near, key=lambda r: (abs(r["weight"] - reference["weight"]),
                                       abs(r["recall"] - reference["recall"]), r["weight"]))
    gap = min(abs(r["recall"] - reference["recall"]) for r in candidates)
    tied = [r for r in candidates if abs(r["recall"] - reference["recall"]) <= gap + EPS]
    return min(tied, key=lambda r: (abs(r["weight"] - reference["weight"]), r["weight"]))


def main():
    source = SOURCE / "metrics_20k.json"
    records = json.loads(source.read_text())
    baseline = sorted((r for r in records if r["method"] == "cfg_only"), key=lambda r: r["weight"])
    ours = sorted((r for r in records if r["method"] == "cfg_cubic_z2"), key=lambda r: r["weight"])
    assert len(baseline) == len(ours) == 14
    assert all(r["n_images"] == 20000 for r in records)
    rows = []
    for o in ours:
        b = match(o, baseline)
        row = {"baseline_method": b["method"], "ours_method": o["method"],
               "baseline_weight": b["weight"], "ours_weight": o["weight"],
               "baseline_run": b["run"], "ours_run": o["run"],
               "baseline_recall": b["recall"], "ours_recall": o["recall"],
               "recall_delta": o["recall"] - b["recall"],
               "within_tolerance": abs(o["recall"] - b["recall"]) <= TOLERANCE + EPS}
        for key, _ in METRICS:
            row[f"baseline_{key}"] = b[key]
            row[f"ours_{key}"] = o[key]
            row[f"delta_{key}"] = o[key] - b[key]
        rows.append(row)
    with (OUT / "recall_matched_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {"source": "source/metrics_20k.json",
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "recall_tolerance": TOLERANCE,
                "selection": "For each fixed CFG + Ours weight, choose the nearest CFG weight among runs within recall tolerance. If none qualify, minimize recall error, then weight distance. Final ties use smaller weight.",
                "measurement": "Existing measured 20k-image runs; each output metric is copied from the selected run. No interpolation or new image generation.",
                "protocol": records[0]["protocol"], "rows": rows}
    (OUT / "recall_matched_metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lines = ["# Recall-matched CFG / CFG + Ours comparison", "",
             "Each CFG + Ours weight is fixed as the reference. All metrics come from existing 20,000-image evaluations in `source/metrics_20k.json`.", "",
             f"Similar recall means absolute recall difference <= {TOLERANCE:g} (0.2 percentage points). Within this tolerance, select the CFG weight closest to the reference weight. When no candidate qualifies, select the smallest recall difference and break ties by weight distance. Final ties use the smaller weight.", "",
             "Rows marked `nearest only` exceed the tolerance. The sampled weight grid limits recall matching; these rows require additional weight evaluations for a closer comparison. Some Ours recalls fall below the minimum sampled CFG recall.", "",
             "Each metric cell reports CFG / Ours (Ours minus CFG). Precision and recall use k=3 and 50k real reference features. ECA@10 is the mean excess extreme-pixel fraction above 0.10; extreme pixels have all RGB channels >=249 or <=6. HSV saturation is mean pixel S averaged across images.", "",
             "| CFG w (matched) | Ours w (fixed) | CFG recall | Ours recall | Recall delta | Match | Precision: CFG / Ours (delta) | ECA@10: CFG / Ours (delta) | HSV S: CFG / Ours (delta) |",
             "|---:|---:|---:|---:|---:|---|---|---|---|"]
    for r in rows:
        cells = [f"{r['baseline_weight']:g}", f"{r['ours_weight']:g}",
                 f"{r['baseline_recall']:.5f}", f"{r['ours_recall']:.5f}",
                 f"{r['recall_delta']:+.5f}", "within tolerance" if r["within_tolerance"] else "nearest only"]
        cells += [f"{r[f'baseline_{key}']:.6f} / {r[f'ours_{key}']:.6f} ({r[f'delta_{key}']:+.6f})" for key, _ in METRICS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Plots use fixed CFG + Ours weight on the x-axis; blue labels show selected CFG weight. Asterisks flag recall differences exceeding tolerance.",
              "", "Reproduce: `python source/plot_recall_matched.py`", ""]
    (OUT / "recall_matched_table.md").write_text("\n".join(lines))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b5b4ae",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "grid.color": "#e8e7e3", "grid.linewidth": 0.6})

    def draw(ax, key, label):
        x = list(range(len(rows)))
        ax.plot(x, [r[f"baseline_{key}"] for r in rows], "o-", color="#2a78d6", label="CFG (matched)", lw=1.6)
        ax.plot(x, [r[f"ours_{key}"] for r in rows], "s-", color="#eb6834", label="CFG + Ours (fixed)", lw=1.6)
        for i, r in enumerate(rows):
            suffix = "" if r["within_tolerance"] else "*"
            ax.annotate(f"{r['baseline_weight']:g}{suffix}", (i, r[f"baseline_{key}"]),
                        xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8, color="#2a78d6")
        ax.set_xticks(x, [f"{r['ours_weight']:g}" for r in rows], rotation=45)
        ax.set_xlabel("Fixed CFG + Ours weight")
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.margins(y=0.25)
        ax.legend(frameon=False, fontsize=9)

    note = "Blue labels: selected CFG weight; * recall gap > 0.002. Existing 20k-image evaluations."
    for key, label in METRICS:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        draw(ax, key, label)
        ax.set_title("Approximately recall-matched comparison")
        fig.text(0.5, 0.015, note, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.045, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"recall_matched_{key}.{ext}", dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    for ax, (key, label) in zip(axes, METRICS):
        draw(ax, key, label)
    fig.suptitle("Approximately recall-matched comparison")
    fig.text(0.5, 0.015, note, ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"recall_matched_all.{ext}", dpi=180)
    plt.close(fig)
    print(f"Saved {len(rows)} matched pairs; {sum(r['within_tolerance'] for r in rows)} within recall tolerance.")


if __name__ == "__main__":
    main()
