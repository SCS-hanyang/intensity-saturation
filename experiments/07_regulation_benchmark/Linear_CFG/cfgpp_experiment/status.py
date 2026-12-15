"""Read-only progress overview, including Slurm dependencies."""
import json
import subprocess
from common import HERE, MODELS, METHODS, run_dir

for model in MODELS:
    print(model)
    for method in METHODS:
        run=run_dir("/path/to/outputs",model,method)
        n=sum(1 for _ in (run/"records").glob("*.json"))
        metric=run/"metrics_8k.json"
        values=json.loads(metric.read_text()) if metric.exists() else None
        print(f"  {method:22s} {n:5d}/8000", "metrics complete" if values else "")
ledgers=list(HERE.glob("jobs_*.json"))
ids=[str(j["job_id"]) for p in ledgers for j in json.loads(p.read_text())]
if ids: subprocess.run(["squeue","-j",",".join(ids),"-o","%.18i %.12T %.40j %.40R"],check=False)
