"""Comparison tables per model, including the relevant existing runs in the same folder."""
import argparse, csv, json
from common import HERE, METHODS, MODELS, run_dir, indices, atomic_json, valid_record
EXTRA={"edm2-s":["cfgpp_only","cfgpp_cubic_z2"],"dit-xl2":["cfgpp_lam0p09","cfgpp_lam0p075","cfgpp_lam0p075_cubic_z1p5","cfgpp_only"]}
p=argparse.ArgumentParser(); p.add_argument("--root",default="/path/to/outputs"); p.add_argument("--stage",default="50k"); p.add_argument("--model",required=True); a=p.parse_args()
rows=[]; base=None
for method in [m for m,v in METHODS.items() if v["model"]==a.model]+EXTRA[a.model]:
    run=run_dir(a.root,a.model,method); mp=run/f"metrics_{a.stage}.json"
    if not mp.exists(): print("missing",method); continue
    metric=json.loads(mp.read_text()); cfg=json.loads((run/"config.json").read_text())
    hashes=[]
    for i in indices(a.stage):
        r=valid_record(run,i,metric["config_hash"],verify_image=False)
        if not r: raise RuntimeError(f"Incomplete {run} index {i}")
        hashes.append(r["noise_sha256"])
    if base is None: base=hashes
    else: assert base==hashes,"Methods used different initial Gaussian tensors"
    rows.append({"model":a.model,"method":method,"lambda":cfg["identity"]["lambda"],"z":cfg["identity"].get("z_max"),**{k:metric[k] for k in ("n_generated","fid","precision","recall","hpsv2_1")}})
tag=f"comparison_{a.stage}_{a.model}"; atomic_json(HERE/f"{tag}.json",rows)
with (HERE/f"{tag}.csv").open("w") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
head="| Model | Method | λ | z | N | FID ↓ | Precision ↑ | Recall ↑ | HPSv2.1 ↑ |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n"
lines=[f"| {r['model']} | {r['method']} | {r['lambda']} | {r['z']} | {r['n_generated']} | {r['fid']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['hpsv2_1']:.6f} |" for r in rows]
(HERE/f"{tag}.md").write_text(head+"\n".join(lines)+"\n\nAll paired initial-noise hashes match.\n"); print(head+"\n".join(lines))
