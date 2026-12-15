"""Collect metrics_20k.json of every run into summary.csv / summary.md (one table per metric, weight x method)."""
import csv, json
from common import EVAL_RUNS, HERE, METHODS, WEIGHTS, STAGE, run_dir, run_name
M = ["fid", "precision", "recall", "fd_dinov2", "eca10", "saturation"]
rows = []
for method, w in EVAL_RUNS:
    f = run_dir(method, w) / f"metrics_{STAGE}.json"
    if f.exists():
        r = json.loads(f.read_text()); rows.append({"method": method, "weight": w, **{m: r[m] for m in M}, "n_images": r["n_images"]})
    else:
        print("missing", run_name(method, w))
rows.sort(key=lambda r: (r["method"], r["weight"]))
with open(HERE / "summary.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
ws = sorted({r["weight"] for r in rows}); by = {(r["method"], r["weight"]): r for r in rows}
md = [f"# CFG weight sweep, EDM2-S ImageNet-512, {STAGE} per run", "",
      "Same 20k noise seeds for every run (index % 50 < 20). cfg_only w=4 is the same subset of the existing 50k run.",
      "FID / FD_DINOv2 / recall carry the finite-sample bias of N=20k (see subset_size_study), so compare across weights, not with 50k values.", ""]
for m in M:
    md += [f"## {m}", "", "| w | " + " | ".join(METHODS) + " | delta (cubic - only) |", "|---|" + "---:|" * (len(METHODS) + 1)]
    for w in ws:
        v = [by.get((k, w), {}).get(m) for k in METHODS]
        d = (v[1] - v[0]) if None not in v else None
        md.append(f"| {w:g} | " + " | ".join("-" if x is None else f"{x:.4f}" for x in v) + " | " + ("-" if d is None else f"{d:+.4f}") + " |")
    md.append("")
(HERE / "summary.md").write_text("\n".join(md)); print("\n".join(md))
