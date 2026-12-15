#!/usr/bin/env python3
"""Create the paper-style overall metric table in LaTeX and PNG formats."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd


HERE = Path('/path/to/workspace/Linear_CFG/edm2/method_performance/make_overall_table.py').parent
OUTPUT = HERE / "tables"
ORDER = [
    "cfg_only", "cfg_dt", "cfg_cubic_z15", "cfg_cubic_z2", "cfg_cubic_z3",
    "apg_only", "apg_dt", "apg_cubic_z15", "apg_cubic_z2", "apg_cubic_z3",
]
GUIDANCE = {
    "cfg_only": "CFG",
    "cfg_dt": "CFG + dynamic thresholding",
    "cfg_cubic_z15": r"CFG + ours ($z_{1.5}$)",
    "cfg_cubic_z2": r"CFG + ours ($z_2$)",
    "cfg_cubic_z3": r"CFG + ours ($z_3$)",
    "apg_only": "APG",
    "apg_dt": "APG + dynamic thresholding",
    "apg_cubic_z15": r"APG + ours ($z_{1.5}$)",
    "apg_cubic_z2": r"APG + ours ($z_2$)",
    "apg_cubic_z3": r"APG + ours ($z_3$)",
}
METRICS = [
    ("fid", r"FID $\downarrow$", "min", 1.0),
    ("precision", r"Pre. $\uparrow$", "max", 1.0),
    ("recall", r"Rec. $\uparrow$", "max", 1.0),
    ("inception_score", r"IS $\uparrow$", "max", 1.0),
    ("saturation", r"Satu. $\downarrow$", "min", 1.0),
    ("contrast", r"Contrast $\downarrow$", "min", 1.0),
    ("hpsv2_1", r"HPSv2.1 $\uparrow$", "max", 100.0),
    ("clipiqa", r"CLIP-IQA $\uparrow$", "max", 100.0),
]


def fmt(value: float) -> str:
    """Round at the third decimal place, displaying two decimal places."""
    return f"{value:.2f}"


def best_methods(block: pd.DataFrame, metric: str, direction: str) -> set[str]:
    best = block[metric].min() if direction == "min" else block[metric].max()
    return set(block.loc[block[metric] == best, "method"])


def table_body(data: pd.DataFrame) -> str:
    lines = []
    for group_idx, (family, methods) in enumerate((('CFG', ORDER[:5]), ('APG', ORDER[5:]))):
        block = data[data["method"].isin(methods)].set_index("method").loc[methods].reset_index()
        best = {
            metric: best_methods(block, metric, direction)
            for metric, _, direction, scale in METRICS
        }
        for row_idx, row in block.iterrows():
            method = row["method"]
            prefix = rf"\multirow{{5}}{{*}}{{{family}}}" if row_idx == 0 else ""
            cells = [prefix, GUIDANCE[method]]
            for metric, _, _, scale in METRICS:
                value = fmt(float(row[metric]) * scale)
                cells.append(rf"\textbf{{{value}}}" if method in best[metric] else value)
            line = " & ".join(cells) + r" \\"
            lines.append(line)
        if group_idx == 0:
            lines.append(r"\midrule")
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(HERE / "overall_metrics.csv").set_index("method").loc[ORDER].reset_index()
    headers = " & ".join(["Model", "Guidance"] + [label for _, label, _, _ in METRICS])
    body = table_body(data)
    fragment = rf"""\begin{{tabular}}{{@{{}}llrrrrrrrr@{{}}}}
\toprule
{headers} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
"""
    (OUTPUT / "overall_metrics_table.tex").write_text(fragment, encoding="utf-8")

    document = rf"""\documentclass[border=5pt]{{standalone}}
\usepackage{{booktabs}}
\usepackage{{multirow}}
\usepackage{{newtxtext,newtxmath}}
\begin{{document}}
\renewcommand{{\arraystretch}}{{1.16}}
\setlength{{\tabcolsep}}{{6pt}}
\small
{fragment}
\end{{document}}
"""
    source = OUTPUT / "overall_metrics_table_standalone.tex"
    source.write_text(document, encoding="utf-8")
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name],
        cwd=OUTPUT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile",
         "overall_metrics_table_standalone.pdf", "overall_metrics_table"],
        cwd=OUTPUT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(f"Saved table to {OUTPUT}")


if __name__ == "__main__":
    main()
