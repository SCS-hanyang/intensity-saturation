"""Aggregate per-image clip fractions into CR@tau, CA@tau, ECA@tau tables."""
import csv, json, os
import numpy as np

D = os.path.dirname('/path/to/workspace/Linear_CFG/edm/intensity_saturation/summarize.py')
TAU = 0.10
MODELS = [("generated_50k", "EDM2-S"), ("generated_50k_edm2-xxl", "EDM2-XXL"), ("generated_50k_dit-xl2", "DiT-XL/2")]
ORDER = ["cfg_only", "apg_only", "cfgpp_only", "cfg_cubic_z2", "apg_cubic_z2", "cfgpp_cubic_z2", "cfgpp_cubic_z1p5"]

def load(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    idx = np.array([int(r["index"]) for r in rows])
    f = {k: np.array([float(r[k]) for r in rows]) for k in ("f_ext", "f_white", "f_black")}
    return idx, f

def stats(f, tau=TAU):
    over = f > tau
    return dict(n=len(f), mean_f=f.mean(), CR=over.mean(),
                CA=f[over].mean() if over.any() else float("nan"),
                ECA=np.maximum(f - tau, 0).mean())

out = []
for mdir, mname in MODELS:
    # 8k selection indices shared by the cfgpp sets of this model
    for meth in ORDER:
        for src in ("main", "node2"):
            p = os.path.join(D, "results", src, mdir, f"{meth}_50k.csv")
            if not os.path.exists(p):
                p = os.path.join(D, "results", src, mdir, f"{meth}.csv")
            if not os.path.exists(p):
                continue
            idx, f = load(p)
            rec = dict(model=mname, method=meth, source=src, **stats(f["f_ext"]))
            rec["white_ECA"] = stats(f["f_white"])["ECA"]
            rec["black_ECA"] = stats(f["f_black"])["ECA"]
            out.append(rec)

cols = ["model", "method", "source", "n", "mean_f", "CR", "CA", "ECA", "white_ECA", "black_ECA"]
with open(os.path.join(D, "results/eca_summary.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(out)
with open(os.path.join(D, "results/eca_summary.json"), "w") as fh:
    json.dump(dict(tau=TAU, threshold_uint8=dict(hi=249, lo=6), rows=out), fh, indent=1, default=float)

pct = lambda v: "  n/a" if v != v else f"{100*v:5.2f}"
lines = [f"tau = {TAU}; values in %. N column gives the image count used per set (50k where available, otherwise the 8k selection).", "",
         "| Model | Method | N | mean f | CR@10 | CA@10 | ECA@10 | ECA white | ECA black |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in out:
    lines.append(f"| {r['model']} | {r['method']} | {r['n']} | {pct(r['mean_f'])} | {pct(r['CR'])} | {pct(r['CA'])} | {pct(r['ECA'])} | "
                 f"{pct(r['white_ECA'])} | {pct(r['black_ECA'])} |")
md = "\n".join(lines)
open(os.path.join(D, "results/eca_summary.md"), "w").write(md + "\n")
print(md)
