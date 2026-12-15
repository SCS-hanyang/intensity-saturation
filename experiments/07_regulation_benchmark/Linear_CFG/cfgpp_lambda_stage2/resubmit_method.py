"""Resubmit one stage-2 method (generate 50k on 3 Blackwells, then 8k/50k evaluation and report) without dependencies."""
import json, shlex, subprocess, sys
from common import HERE, METHODS, atomic_json
method=sys.argv[1]; k=list(METHODS).index(method); model=METHODS[method]["model"]
gpu=["--partition=node1","--nodelist=node1","--gres=gpu:bk:1"]
def sb(name,array,args,dep):
    cmd=["sbatch","--parsable","--account=ms",*gpu,"--ntasks=1","--cpus-per-task=4","--mem=40G","--time=4-00:00:00",
         f"--job-name={name}",f"--array={array}%3",f"--output={HERE}/logs/{name}_%A_%a.log"]
    if dep: cmd.append(f"--dependency=afterok:{dep}")
    return subprocess.check_output(cmd+[str(HERE/"worker.sh"),*args],text=True).strip().split(";")[0]
g=sb(f"s2_{method}_gen",",".join(str(3*k+s) for s in range(3)),["generate",model,"50k","/path/to/outputs"],None)
e8=sb(f"s2_{method}_eval8k",str(k),["evaluate",model,"8k","/path/to/outputs"],g)
e50=sb(f"s2_{method}_eval50k",str(k),["evaluate",model,"50k","/path/to/outputs"],g)
rep=subprocess.check_output(["sbatch","--parsable","--account=ms","--partition=main","--ntasks=1","--cpus-per-task=1","--mem=2G","--time=00:30:00",
    f"--dependency=afterok:{e50}",f"--output={HERE}/logs/report_{model}_50k_%j.log","--wrap",
    shlex.join(["/usr/bin/python3",str(HERE/"report.py"),"--model",model,"--stage","50k"])],text=True).strip().split(";")[0]
jobs={"method":method,"resubmitted":True,"generate_50k":g,"evaluate_8k":e8,"evaluate_50k":e50,"report_50k":rep}
led=HERE/"jobs_stage2_node1.json"; old=json.loads(led.read_text()); old.append(jobs); atomic_json(led,old); print(json.dumps(jobs,indent=1))
