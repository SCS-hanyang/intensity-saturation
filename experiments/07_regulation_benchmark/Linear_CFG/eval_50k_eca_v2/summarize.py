#!/usr/bin/env python3
"""Summary table for all runs in runs.txt: FID, precision, recall, HPSv2.1, HSV saturation,
and ECA@10 with the revised pixel indicator (clip_v2_50k.csv).  Writes results/summary_50k.{md,json}."""
import csv, json, os
import numpy as np

ROOT = "/path/to/outputs/generated_50k"; HERE = os.path.dirname('/path/to/workspace/Linear_CFG/eval_50k_eca_v2/summarize.py'); TAU = 0.10
runs = [l.split() for l in open(os.path.join(HERE, "runs.txt")) if l.strip()]
summary = {}
for name, manifest in runs:
    d = os.path.join(ROOT, name)
    m = json.load(open(os.path.join(d, "metrics_50k.json")))
    sat = np.load(os.path.join(d, "saturation_50k.npz"))
    clip = list(csv.DictReader(open(os.path.join(d, "clip_v2_50k.csv"))))
    f = np.array([float(r["f_ext"]) for r in clip]); fw = np.array([float(r["f_white"]) for r in clip]); fb = np.array([float(r["f_black"]) for r in clip])
    assert m["n_generated"] == len(sat["saturation"]) == len(f) == 50000, name
    summary[name] = {"n": 50000, "fid": m["fid"], "precision": m["precision"], "recall": m["recall"], "hpsv2_1": m["hpsv2_1"],
                     "saturation": float(sat["saturation"].mean()), "contrast": float(sat["contrast"].mean()),
                     "mean_f_ext": float(f.mean()), "CR@10": float((f > TAU).mean()), "ECA@10": float(np.maximum(f - TAU, 0).mean()),
                     "ECA_white@10": float(np.maximum(fw - TAU, 0).mean()), "ECA_black@10": float(np.maximum(fb - TAU, 0).mean())}
cols = [("FID ↓", "fid", "{:.4f}"), ("Precision ↑", "precision", "{:.4f}"), ("Recall ↑", "recall", "{:.4f}"), ("HPSv2.1 ↑", "hpsv2_1", "{:.5f}"),
        ("HSV sat.", "saturation", "{:.4f}"), ("mean f_ext %", "mean_f_ext", "{:.2%}"), ("CR@10 %", "CR@10", "{:.2%}"), ("ECA@10 %", "ECA@10", "{:.2%}"),
        ("ECA_white@10 %", "ECA_white@10", "{:.2%}"), ("ECA_black@10 %", "ECA_black@10", "{:.2%}")]
lines = ["| Method | N | " + " | ".join(c[0] for c in cols) + " |", "|---|---:|" + "---:|" * len(cols)]
for name, _ in runs:
    s = summary[name]; lines.append(f"| {name} | {s['n']} | " + " | ".join(fmt.format(s[k]) for _, k, fmt in cols) + " |")
md = "\n".join(lines) + ("\n\nFID: EDM2 InceptionV3 features vs the ImageNet-512 training reference (img512.pkl). "
    "Precision/Recall: Kynkäänniemi k=3 vs the fixed 50k real Inception feature bank. HPSv2.1: prompt 'a photo of a {class_name}'. "
    "Saturation: mean HSV S per image. Clipped pixel (v2): C_i(p)=1{min_c x_c(p)>0.95 or max_c x_c(p)<-0.95} on x in [-1,1] "
    "(uint8: all channels ≥249 or all channels ≤6); f_ext = per-image mean of C_i; CR@10 = P(f_ext>0.10); ECA@10 = E[max(f_ext−0.10,0)]; "
    "ECA_white/ECA_black use only the white / black branch of C_i.\n")
open(os.path.join(HERE, "results", "summary_50k.md"), "w").write(md)
json.dump(summary, open(os.path.join(HERE, "results", "summary_50k.json"), "w"), indent=2)
print(md)
