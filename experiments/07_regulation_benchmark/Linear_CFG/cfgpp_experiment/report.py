"""Validate paired noise hashes and write the final comparison."""
import argparse
import json
import csv
from common import HERE, MODELS, METHODS, run_dir, indices, atomic_json, valid_record

def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",default="/path/to/outputs")
    p.add_argument("--stage",choices=["8k","50k"],default="8k")
    p.add_argument("--model",choices=MODELS); p.add_argument("--selected-cubic",choices=METHODS)
    a=p.parse_args(); rows=[]
    for model in ([a.model] if a.model else MODELS):
        baseline=None
        for method in (["cfgpp_only",a.selected_cubic] if a.selected_cubic else METHODS):
            run=run_dir(a.root,model,method)
            metric=json.loads((run/f"metrics_{a.stage}.json").read_text())
            hashes=[]
            for i in indices(a.stage):
                record=valid_record(run,i,metric["config_hash"])
                if not record: raise RuntimeError(f"Incomplete {run} index {i}")
                hashes.append(record["noise_sha256"])
            if baseline is None: baseline=hashes
            else: assert baseline==hashes,"Methods used different initial Gaussian tensors"
            rows.append({k:metric[k] for k in ("model","method","n_generated","fid","precision","recall","hpsv2_1")})
    tag=f"comparison_{a.stage}"+(f"_{a.model}" if a.model else "")
    atomic_json(HERE/f"{tag}.json",rows)
    with (HERE/f"{tag}.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    header="| Model | Method | N | FID ↓ | Precision ↑ | Recall ↑ | HPSv2.1 ↑ |\n|---|---|---:|---:|---:|---:|---:|\n"
    lines=[f"| {r['model']} | {r['method']} | {r['n_generated']} | {r['fid']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['hpsv2_1']:.6f} |" for r in rows]
    (HERE/f"{tag}.md").write_text(header+"\n".join(lines)+"\n\nAll paired initial-noise hashes match. 8k and 50k results use different generated sample counts.\n")
    print(header+"\n".join(lines))

if __name__=="__main__": main()
