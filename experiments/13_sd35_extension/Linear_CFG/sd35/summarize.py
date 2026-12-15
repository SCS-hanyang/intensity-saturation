#!/usr/bin/env python3
"""Summary table + paired differences vs. CFG for the SD-3.5 z_max sweep.

Reads ``<method>/results_n<N>.json``, ``<method>/hps_eca_n<N>.json`` and the per-image
arrays, writes ``results_n<N>.csv``, ``results_n<N>.md`` and ``paired_vs_cfg_n<N>.json``
under the output root. Paired statistics use the shared prompt/seed design: for each
method and per-image metric, mean(method - cfg), its standard error, and the fraction of
images where the method lowered the value.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import METHODS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outroot", required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    outroot = Path(args.outroot)
    n = args.n
    rows = []
    per_image = {}
    for spec in METHODS:
        name = spec["name"]
        res_path = outroot / name / f"results_n{n}.json"
        hps_path = outroot / name / f"hps_eca_n{n}.json"
        if not res_path.is_file():
            print(f"missing {res_path}")
            continue
        res = json.loads(res_path.read_text())
        hps = json.loads(hps_path.read_text()) if hps_path.is_file() else None
        dino_path = outroot / name / f"fd_dinov2_n{n}.json"
        dino = json.loads(dino_path.read_text()) if dino_path.is_file() else None
        row = {
            "method": name, "z_max": spec["z_max"] if spec["z_max"] is not None else "",
            "n": res["n_coco"], "FID": res["fid"], "FD_DINOv2": dino["fd_dinov2"] if dino else None,
            "Precision": res["precision"], "Recall": res["recall"],
            "Precision_DINOv2": dino["precision_dinov2"] if dino else None, "Recall_DINOv2": dino["recall_dinov2"] if dino else None,
            "IS": res["inception_score"], "IS_std": res["inception_score_std"], "CLIP": res["clip"],
            "Saturation": res["saturation"], "Contrast": res["contrast"],
            "ECA10_pct": 100 * hps["eca"]["ECA"] if hps else None,
            "CR10_pct": 100 * hps["eca"]["CR"] if hps else None,
            "HPSv21": hps["hpsv2_1"]["mean"] if hps else None,
            "HPSv21_sem": hps["hpsv2_1"]["sem"] if hps else None,
        }
        config_path = outroot / name / "coco" / "config.json"
        if config_path.is_file():
            cfg = json.loads(config_path.read_text())
            ts = cfg.get("treatment_stats") or {}
            row["mean_gain_pc"] = ",".join(f"{g:.4f}" for g in ts.get("mean_gain_per_pc", []))
        rows.append(row)
        arrays = {}
        m = outroot / name / f"per_image_metrics_n{n}.npz"
        if m.is_file():
            arrays.update({k: v for k, v in np.load(m).items()})
        h = outroot / name / f"per_image_hps_eca_n{n}.npz"
        if h.is_file():
            z = np.load(h)
            arrays["hpsv2_1"] = z["hpsv2_1"].astype(np.float64)
            arrays["extreme_frac"] = z["clip_frac"][:, 0]
        per_image[name] = arrays
    if not rows:
        raise FileNotFoundError("no results found")

    with (outroot / f"results_n{n}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fmt(v, d=3):
        return "" if v is None else f"{v:.{d}f}"

    md = [f"# SD-3.5-medium COCO w=4.5, first {n} prompts", "",
          "| Method | FID ↓ | FD_DINOv2 ↓ | Prec ↑ | Rec ↑ | IS ↑ | CLIP ↑ | Sat. | Contrast | ECA@10 (%) ↓ | HPSv2.1 ↑ |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        md.append(f"| {r['method']} | {fmt(r['FID'],2)} | {fmt(r['FD_DINOv2'],1)} | {fmt(r['Precision'])} | {fmt(r['Recall'])} | {fmt(r['IS'],2)} | "
                  f"{fmt(r['CLIP'],2)} | {fmt(r['Saturation'])} | {fmt(r['Contrast'])} | {fmt(r['ECA10_pct'],2)} | "
                  f"{fmt(r['HPSv21'],2)}{' ± ' + fmt(r['HPSv21_sem'],2) if r['HPSv21'] is not None else ''} |")

    paired = {}
    base = per_image.get("cfg", {})
    if base:
        md += ["", f"## Paired differences vs cfg (same prompt and seed, N={n})", "",
               "| Method | metric | mean diff | SE | diff / SE | fraction lower |", "|---|---|---:|---:|---:|---:|"]
        for spec in METHODS[1:]:
            name = spec["name"]
            arrays = per_image.get(name, {})
            paired[name] = {}
            for metric in ("saturation", "contrast", "clip", "hpsv2_1", "extreme_frac"):
                if metric not in arrays or metric not in base:
                    continue
                d = arrays[metric] - base[metric]
                mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
                paired[name][metric] = {"mean_diff": mean, "se": se, "t": mean / se if se else None,
                                        "fraction_lower": float((d < 0).mean()), "n": int(len(d))}
                md.append(f"| {name} | {metric} | {mean:+.5f} | {se:.5f} | {mean / se if se else float('nan'):+.2f} | {float((d < 0).mean()):.3f} |")
    (outroot / f"results_n{n}.md").write_text("\n".join(md) + "\n")
    (outroot / f"paired_vs_cfg_n{n}.json").write_text(json.dumps(paired, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
