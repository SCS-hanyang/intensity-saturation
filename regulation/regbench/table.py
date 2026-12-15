"""Render the full table exclusively from 24 validated 50k result records."""

import argparse, csv, json, math
from pathlib import Path
from . import ROOT
from .config import cases, MODELS, GUIDANCE, VARIANTS

METRICS = [
    ("eca10", r"ECA@10 $\downarrow$", 100, 2, False),
    ("hsv_saturation", r"HSV sat. $\downarrow$", 1, 2, False),
    ("precision", r"Precision $\uparrow$", 1, 2, True),
    ("hpsv2_1", r"HPSv2.1 $\uparrow$", 100, 2, True),
    ("fd_dinov2", r"FD$_{\mathrm{DINOv2}}$ $\downarrow$", 1, 1, False),
    ("recall", r"Recall $\uparrow$", 1, 2, True),
]


def validate(rows):
    ids = [r["case"] for r in rows]
    if len(ids) != 24 or len(set(ids)) != 24 or set(ids) != {c["id"] for c in cases()}:
        raise ValueError(
            "Exactly one result for each of the 24 fixed cases is required."
        )
    for r in rows:
        if r.get("n") != 50000 or r.get("protocol") != "paper-50k":
            raise ValueError(
                "Only 50,000-image paper results are accepted, never smoke or 8k results."
            )
        for k, _, _, _, _ in METRICS:
            if not isinstance(r.get(k), (int, float)) or not math.isfinite(r[k]):
                raise ValueError(f"Missing/non-finite {k} for {r['case']}.")
    return {r["case"]: r for r in rows}


def render(rows):
    lookup = validate(rows)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Evaluation using 50,000 generated images per configuration. Bold values indicate improvements at the displayed precision over the corresponding baseline.}",
        r"\label{tab:method_evaluation}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{CFG} & \multicolumn{2}{c}{APG} & \multicolumn{2}{c}{CFG++} & \multicolumn{2}{c}{guidance interval} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Metric & Base & + ours & Base & + ours & Base & + ours & Base & + ours \\",
    ]
    names = {"edm2-s": "EDM2-S", "edm2-xxl": "EDM2-XXL", "dit-xl2": "DiT-XL/2"}
    for model in MODELS:
        w = 2 if model == "edm2-xxl" else 4
        lines += [
            r"\midrule",
            r"\multicolumn{9}{l}{\textbf{"
            + names[model]
            + r"} ($w="
            + str(w)
            + r"$)} \\",
        ]
        for metric, label, scale, decimals, higher in METRICS:
            cells = []
            for g in GUIDANCE:
                n = (
                    2
                    if metric == "fd_dinov2" and model == "dit-xl2" and g == "cfgpp"
                    else decimals
                )
                a, b = [lookup[f"{model}__{g}__{v}"][metric] * scale for v in VARIANTS]
                sa, sb = f"{a:.{n}f}", f"{b:.{n}f}"
                improved = float(sb) > float(sa) if higher else float(sb) < float(sa)
                cells += [sa, r"\textbf{" + sb + "}" if improved else sb]
            lines.append(label + " & " + " & ".join(cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--results-root", help="Directory containing CASE/evaluation/metrics.json."
    )
    group.add_argument(
        "--reference",
        action="store_true",
        help="Render the bundled archived measurements, without performing evaluation.",
    )
    p.add_argument("--output", default="results/table.tex")
    a = p.parse_args()
    if a.reference:
        rows = json.loads((ROOT / "results/reference_50k.json").read_text())
    else:
        rows = []
        for c in cases():
            path = Path(a.results_root) / c["id"] / "evaluation/metrics.json"
            row = json.loads(path.read_text())
            if row["case"] != c["id"] or not row.get("input_hash"):
                raise ValueError(f"Case/provenance mismatch in {path}.")
            rows.append(row)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows))
    with out.with_suffix(".csv").open("w", newline="") as f:
        fields = ["case", "n"] + [m[0] for m in METRICS]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
