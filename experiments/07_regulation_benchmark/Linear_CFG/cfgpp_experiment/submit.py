"""Submit ordered 8k pipeline, or explicitly selected 50k extensions."""
import argparse
import json
import subprocess
import shlex
from common import HERE, MODELS, METHODS, atomic_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="/path/to/outputs")
    p.add_argument("--stage",choices=["8k","50k"],default="8k")
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--selected-cubic",choices=[m for m in METHODS if m!="cfgpp_only"])
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if a.stage=="50k" and (not a.model or not a.selected_cubic):
        p.error("50k requires --model and --selected-cubic: user selects after 8k")
    for model in MODELS:
        if not (HERE/"smoke"/f"{model}.json").exists():
            raise RuntimeError(f"Model smoke has not passed: {model}")
    if not (HERE/"smoke/metrics.json").exists(): raise RuntimeError("Metric smoke has not passed")
    tag=f"jobs_{a.stage}"+(f"_{a.model}_{a.selected_cubic}" if a.stage=="50k" else "")
    ledger=HERE/f"{tag}.json"
    if ledger.exists() and not a.resume: raise RuntimeError("Already submitted; use --resume only after checking prior jobs")
    if ledger.exists():
        old=json.loads(ledger.read_text())
        ids=[str(j["job_id"]) for j in old]
        active=subprocess.run(["squeue","--noheader","-j",",".join(ids)],capture_output=True,text=True)
        if active.stdout.strip(): raise RuntimeError("Prior jobs are still active; refusing duplicate submission")
    dependency=None; jobs=[]
    (HERE/"logs").mkdir(exist_ok=True)
    for model in ([a.model] if a.model else list(MODELS)):
        methods=list(range(4)) if a.stage=="8k" else [0,list(METHODS).index(a.selected_cubic)]
        for action in ("generate","evaluate"):
            array=",".join(str(m*3+s) for m in methods for s in range(3)) if action=="generate" else ",".join(map(str,methods))
            cmd=["sbatch","--parsable","--account=ms","--partition=node1","--nodelist=node1",
                "--gres=gpu:bk:1","--ntasks=1","--cpus-per-task=4","--mem=40G","--time=2-00:00:00",
                f"--job-name=cfgpp_{model}_{action}",f"--array={array}%3",
                f"--output={HERE}/logs/{model}_{action}_%A_%a.log"]
            if dependency: cmd.append(f"--dependency=afterok:{dependency}")
            cmd += [str(HERE/"worker.sh"),action,model,a.stage,a.root]
            job_id=subprocess.check_output(cmd,text=True).strip().split(";")[0]
            jobs.append({"model":model,"action":action,"stage":a.stage,"job_id":job_id,"depends_afterok":dependency})
            dependency=job_id
            atomic_json(ledger,jobs)
            print(json.dumps(jobs[-1]),flush=True)
    cmd=["sbatch","--parsable","--account=ms","--partition=main","--ntasks=1","--cpus-per-task=1","--mem=2G","--time=00:20:00",
         f"--dependency=afterok:{dependency}",f"--output={HERE}/logs/summary_%j.log",
         "--wrap",shlex.join(["/usr/bin/python3",str(HERE/"report.py"),"--root",a.root,"--stage",a.stage])]
    if a.model: cmd[-1]+=" "+shlex.join(["--model",a.model,"--selected-cubic",a.selected_cubic])
    job_id=subprocess.check_output(cmd,text=True).strip().split(";")[0]
    jobs.append({"action":"report","job_id":job_id,"depends_afterok":dependency})
    atomic_json(ledger,jobs)

if __name__=="__main__": main()
