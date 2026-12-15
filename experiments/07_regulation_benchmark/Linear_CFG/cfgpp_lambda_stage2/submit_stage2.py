"""node1 Blackwell chain, 3 shards per stage (all 3 bk GPUs):
 EDM2-S lam1p22 (50k) -> EDM2-S lam1p22_cubic_z2 (50k) -> DiT lam0p09 50k extension (sweep pkg) -> DiT lam0p09_cubic_z2 (50k).
Each generate stage is followed by 8k+50k evaluation and a per-model report; the next generate waits afterok on the previous generate."""
import json, shlex, subprocess, sys
from common import HERE, METHODS, atomic_json
SWEEP=HERE.parent/"cfgpp_lambda_sweep"
if not (HERE/"smoke/stage2.json").exists(): raise RuntimeError("Smoke has not passed")
ledger=HERE/"jobs_stage2_node1.json"
if ledger.exists() and "--resume" not in sys.argv: raise RuntimeError("Already submitted")
gpu=["--partition=node1","--nodelist=node1","--gres=gpu:bk:1"]
def sb(name,array,args,dep):
    cmd=["sbatch","--parsable","--account=ms",*gpu,"--ntasks=1","--cpus-per-task=4","--mem=40G","--time=4-00:00:00",
         f"--job-name={name}",f"--array={array}%3",f"--output={HERE}/logs/{name}_%A_%a.log"]
    if dep: cmd.append(f"--dependency=afterok:{dep}")
    return subprocess.check_output(cmd+[str(HERE/"worker.sh"),*args],text=True).strip().split(";")[0]
def report(model,stage,dep):
    cmd=["sbatch","--parsable","--account=ms","--partition=main","--ntasks=1","--cpus-per-task=1","--mem=2G","--time=00:30:00",
         f"--dependency=afterok:{dep}",f"--output={HERE}/logs/report_{model}_{stage}_%j.log","--wrap",
         shlex.join(["/usr/bin/python3",str(HERE/"report.py"),"--model",model,"--stage",stage])]
    return subprocess.check_output(cmd,text=True).strip().split(";")[0]
jobs=[]; dep=None
def stage(method):
    global dep
    k=list(METHODS).index(method); model=METHODS[method]["model"]
    g=sb(f"s2_{method}_gen",",".join(str(3*k+s) for s in range(3)),["generate",model,"50k","/path/to/outputs"],dep)
    e8=sb(f"s2_{method}_eval8k",str(k),["evaluate",model,"8k","/path/to/outputs"],g)
    e50=sb(f"s2_{method}_eval50k",str(k),["evaluate",model,"50k","/path/to/outputs"],g)
    jobs.extend([{"method":method,"action":"generate_50k","job_id":g,"afterok":dep},{"method":method,"action":"evaluate_8k","job_id":e8},
                 {"method":method,"action":"evaluate_50k","job_id":e50},{"method":method,"action":"report_50k","job_id":report(model,"50k",e50)}])
    dep=g; atomic_json(ledger,jobs)
stage("cfgpp_lam1p22"); stage("cfgpp_lam1p22_cubic_z2")
# DiT lambda 0.09 50k extension through the sweep package (its own identity), chained after the EDM2-S cubic generate
out=subprocess.check_output(["/usr/bin/python3",str(SWEEP/"submit50k.py"),"--stage","50k","--method","cfgpp_lam0p09","--partition","node1","--after",dep],text=True,cwd=SWEEP)
print(out); sweep_jobs=json.loads((SWEEP/"jobs_50k_node1_cfgpp_lam0p09.json").read_text())
dep=[j for j in sweep_jobs if j["action"]=="generate"][0]["job_id"]; jobs.append({"method":"cfgpp_lam0p09","action":"sweep_50k_chain","jobs":sweep_jobs}); atomic_json(ledger,jobs)
stage("cfgpp_lam0p09_cubic_z2")
print(json.dumps(jobs,indent=1))
