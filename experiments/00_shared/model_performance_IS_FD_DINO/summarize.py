#!/usr/bin/env python3
"""Collect results/*.json into summary.csv and summary.md."""
import csv, json
from pathlib import Path

HERE = Path('/path/to/workspace/model_performance_IS_FD_DINO/summarize.py').parent
rows = []
for p in sorted((HERE / "results").glob("*.json")):
    r = json.loads(p.read_text())
    rows.append({
        "server": r["server"], "dataset": r["dataset"], "method": r["method"],
        "n_images": r["n_images"], "fd_dinov2": r["fd_dinov2"],
        "inception_score": r["inception_score"], "inception_score_std": r["inception_score_std"],
        "inception_score_global": r["inception_score_global"],
        "image_root": r["image_root"], "gpu": r["runtime"]["gpu"], "host": r["runtime"]["host"],
    })
order = {"generated_50k": 0, "generated_50k_edm2-xxl": 1, "generated_50k_dit-xl2": 2}
rows.sort(key=lambda r: (r["server"], order.get(r["dataset"], 9), r["method"]))
with (HERE / "summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
lines = ["# FD_DINOv2 / Inception Score (50k images each)", "",
         "FD_DINOv2: lower is better (EDM2 protocol, ImageNet-512 reference). IS: higher is better (10 splits, mean ± std).", "",
         "| server | dataset | method | FD_DINOv2 | IS | IS std |", "|---|---|---|---:|---:|---:|"]
for r in rows:
    lines.append(f"| {r['server']} | {r['dataset']} | {r['method']} | {r['fd_dinov2']:.2f} | {r['inception_score']:.2f} | {r['inception_score_std']:.2f} |")
(HERE / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
