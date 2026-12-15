import subprocess,json
from pathlib import Path
h=Path('/path/to/workspace/z_max_sweep/evaluation_balanced10k')
def submit(args):
 job=subprocess.check_output(['sbatch','--parsable','--account=ms',*args],text=True).strip().split(';')[0];print(job,flush=True);return job
base=['--partition=main','--ntasks=1','--cpus-per-task=6','--mem=24G','--time=02:00:00',f'--output={h}/logs/%A_%a.out',f'--error={h}/logs/%A_%a.err']
j={}
j['reference']=submit(base+['--job-name=balanced-ref','--gres=gpu:a40:1',str(h/'run.sh'),'reference'])
j['ready_workers']=submit(base+['--job-name=balanced-eval','--gres=gpu:a40:1','--array=0-7%8',f'--dependency=afterok:{j["reference"]}','--wrap',f'bash {h}/run.sh worker --rank "$SLURM_ARRAY_TASK_ID" --world 8'])
(h/'submission.json').write_text(json.dumps(j,indent=2))
