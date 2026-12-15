"""Submit the sweep: 27 generation tasks (one Blackwell each, 3 at a time), evaluation of each run on an
L4 as soon as its generation finishes (aftercorr), then a summary.  Usage: python3 submit.py [--eval-w4-job ID]"""
import json, subprocess, sys
from common import HERE, GEN_RUNS
def sb(*args):
    return subprocess.check_output(["sbatch", "--parsable", "--account=ms", *args], text=True).strip().split(";")[0]
ledger = HERE / "jobs.json"
if ledger.exists(): sys.exit("jobs.json exists: already submitted")
n = len(GEN_RUNS)
gen = sb("--partition=node1", "--nodelist=node1", "--gres=gpu:bk:1", "--ntasks=1", "--cpus-per-task=6", "--mem=48G",
         "--time=06:00:00", "--job-name=cws_gen", f"--array=0-{n-1}%3", f"--output={HERE}/logs/gen_%A_%a.log",
         str(HERE / "worker.sh"), "generate")
ev = sb("--partition=node1", "--nodelist=node1", "--gres=gpu:l4:1", "--ntasks=1", "--cpus-per-task=8", "--mem=40G",
        "--time=02:00:00", "--job-name=cws_eval", f"--array=0-{n-1}%2", f"--dependency=aftercorr:{gen}",
        f"--output={HERE}/logs/eval_%A_%a.log", str(HERE / "worker.sh"), "evaluate")
deps = [ev] + ([sys.argv[sys.argv.index("--eval-w4-job") + 1]] if "--eval-w4-job" in sys.argv else [])
summ = sb("--partition=main", "--ntasks=1", "--cpus-per-task=1", "--mem=4G", "--time=00:10:00", "--job-name=cws_summary",
          f"--dependency=afterok:{':'.join(deps)}", f"--output={HERE}/logs/summary_%j.log", str(HERE / "worker.sh"), "summarize")
jobs = {"generate": gen, "evaluate": ev, "summarize": summ, "runs": [f"{m} w={w}" for m, w in GEN_RUNS]}
ledger.write_text(json.dumps(jobs, indent=2)); print(json.dumps(jobs, indent=2))
