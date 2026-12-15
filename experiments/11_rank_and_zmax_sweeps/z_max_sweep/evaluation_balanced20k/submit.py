import subprocess,json
from pathlib import Path
h=Path('/path/to/workspace/z_max_sweep/evaluation_balanced20k')
def sub(args):
 j=subprocess.check_output(['sbatch','--parsable','--account=ms',*args],text=True).strip().split(';')[0];print(j,flush=True);return j
base=['--ntasks=1','--cpus-per-task=6','--mem=32G','--time=02:00:00',f'--output={h}/logs/%A_%a.out',f'--error={h}/logs/%A_%a.err']
j={};j['reference']=sub(base+['--job-name=balanced20-ref','--partition=main','--gres=gpu:a40:1',str(h/'run.sh'),'reference'])
for name,partition,gres,array in [('a40','main','gpu:a40:1','0-7%8'),('blackwell','node1','gpu:bk:1','8-10%3')]:
 j[name]=sub(base+['--job-name=balanced20-eval',f'--partition={partition}',f'--gres={gres}',f'--array={array}',f'--dependency=afterok:{j["reference"]}','--wrap',f'bash {h}/run.sh worker --rank "$SLURM_ARRAY_TASK_ID" --world 11'])
(h/'submission.json').write_text(json.dumps(j,indent=2))
