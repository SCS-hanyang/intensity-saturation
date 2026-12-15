#!/usr/bin/env python3
"""Paired comparison table for runs in /path/to/outputs/generated_50k.

Reads per run: metrics_50k.json (FID, precision, recall, HPSv2.1), saturation_50k.json /
.npz (HSV saturation, RMS contrast) and clip_50k.csv (per-image extreme-intensity
fraction f_ext; ECA@10 = mean(max(f_ext - 0.10, 0))).  Writes results/<name>.md/.json.
Paired per-image deltas (same index = same seed) are reported for HPS, saturation,
contrast and f_ext.

    python3 compare.py --runs cfg_only cfg_dt --name cfg_only_vs_cfg_dt
"""
import argparse, csv, json, os
import numpy as np

ROOT = "/path/to/outputs/generated_50k"
HERE = os.path.dirname('/path/to/workspace/Linear_CFG/dt_full_range/compare.py')
TAU = 0.10


def load(run):
    d = os.path.join(ROOT, run)
    m = json.load(open(os.path.join(d, "metrics_50k.json")))
    sat = np.load(os.path.join(d, "saturation_50k.npz"))
    clip = list(csv.DictReader(open(os.path.join(d, "clip_50k.csv"))))
    hps = np.load(os.path.join(d, "hpsv2_1_50k.npz"))
    order = np.argsort(sat["indices"])
    f_ext = np.array([float(r["f_ext"]) for r in clip]); cidx = np.array([int(r["index"]) for r in clip])
    per = {"hps": hps["scores"][np.argsort(hps["indices"])], "saturation": sat["saturation"][order],
           "contrast": sat["contrast"][order], "f_ext": f_ext[np.argsort(cidx)]}
    assert all(len(v) == 50000 for v in per.values())
    return {"fid": m["fid"], "precision": m["precision"], "recall": m["recall"], "hpsv2_1": m["hpsv2_1"],
            "saturation": float(per["saturation"].mean()), "contrast": float(per["contrast"].mean()),
            "mean_f_ext": float(per["f_ext"].mean()), "CR@10": float((per["f_ext"] > TAU).mean()),
            "ECA@10": float(np.maximum(per["f_ext"] - TAU, 0).mean()), "n": m["n_generated"]}, per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    summary, per = {}, {}
    for r in a.runs:
        summary[r], per[r] = load(r)
    cols = [("FID ↓", "fid", "{:.4f}"), ("Precision ↑", "precision", "{:.4f}"), ("Recall ↑", "recall", "{:.4f}"),
            ("HPSv2.1 ↑", "hpsv2_1", "{:.5f}"), ("HSV sat.", "saturation", "{:.4f}"), ("Contrast", "contrast", "{:.4f}"),
            ("mean f_ext %", "mean_f_ext", "{:.2%}"), ("CR@10 %", "CR@10", "{:.2%}"), ("ECA@10 %", "ECA@10", "{:.2%}")]
    lines = ["| Method | N | " + " | ".join(c[0] for c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
    for r in a.runs:
        s = summary[r]
        lines.append(f"| {r} | {s['n']} | " + " | ".join(f.format(s[k]) for _, k, f in cols) + " |")
    md = "\n".join(lines)
    paired = {}
    if len(a.runs) == 2:
        b, t = a.runs
        rows = ["", f"Paired per-image deltas ({t} − {b}), same index = same initial noise:", "",
                "| Metric | mean Δ | std Δ | fraction Δ>0 |", "|---|---:|---:|---:|"]
        for k, name in (("hps", "HPSv2.1"), ("saturation", "HSV saturation"), ("contrast", "RMS contrast"), ("f_ext", "f_ext (clip fraction)")):
            d = per[t][k] - per[b][k]
            paired[k] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "frac_positive": float((d > 0).mean())}
            rows.append(f"| {name} | {d.mean():+.5f} | {d.std(ddof=1):.5f} | {(d > 0).mean():.3f} |")
        md += "\n" + "\n".join(rows)
    md += ("\n\nFID: EDM2 InceptionV3 features vs the ImageNet-512 training reference (img512.pkl). "
           "Precision/Recall: Kynkäänniemi k=3 vs the fixed 50k real Inception feature bank. "
           "HPSv2.1: prompt 'a photo of a {class_name}'. Saturation: mean HSV S per image. "
           "Contrast: population std of BT.601 grayscale in [0,1]. f_ext: fraction of pixels with all "
           "three channels ≥249 or ≤6 (|x|>0.95); CR@10 = P(f_ext>0.10); ECA@10 = E[max(f_ext−0.10,0)].\n")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    open(os.path.join(HERE, "results", a.name + ".md"), "w").write(md)
    json.dump({"summary": summary, "paired": paired}, open(os.path.join(HERE, "results", a.name + ".json"), "w"), indent=2)
    print(md)


if __name__ == "__main__":
    main()
