#!/usr/bin/env python3
"""Join image-distribution and perceptual-quality summaries into one CSV."""
import csv
import json
from pathlib import Path

METHODS = ("cfg_only", "apg_only", "cfg_cubic_z2", "cfg_cubic_z3", "apg_cubic_z2", "apg_cubic_z3")
ROOT = Path("/path/to/outputs/generated_50k_edm2-xxl")

rows = []
for method in METHODS:
    metric = json.loads((ROOT / method / "results.json").read_text())
    quality = json.loads((Path("hps_clipiqa_results") / f"{method}.json").read_text())
    rows.append({
        "method": method, "fid": metric["fid"], "is": metric["inception_score"],
        "is_std": metric["inception_score_std"], "precision": metric["precision"],
        "recall": metric["recall"], "saturation": metric["saturation"],
        "contrast": metric["contrast"], "hpsv2": quality["hpsv2_1"]["mean"],
        "clip_iqa": quality["clipiqa"]["mean"],
    })
with (ROOT / "all_metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
print(ROOT / "all_metrics.csv")
