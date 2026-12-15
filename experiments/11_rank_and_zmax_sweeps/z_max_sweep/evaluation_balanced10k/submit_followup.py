import subprocess,json
from pathlib import Path
h=Path('/path/to/workspace/z_max_sweep/evaluation_balanced10k');j=json.loads((h/'submission.json').read_text())
def sub(args):
 r=subprocess.check_output(['sbatch','--parsable','--account=ms',*args],text=True).strip().split(';')[0];print(r,flush=True);return r
cpu=['--partition=main','--ntasks=1','--cpus-per-task=4','--mem=8G','--time=01:00:00',f'--output={h}/logs/%j.out',f'--error={h}/logs/%j.err']
publish='/path/to/workspace/.venv/bin/python -u /path/to/workspace/z_max_sweep/publish_balanced10k.py'
j['publish_ready']=sub(cpu+['--job-name=balanced-publish',f'--dependency=afterok:{j["ready_workers"]}','--wrap',publish])
j['final_worker']=sub(['--partition=main','--ntasks=1','--cpus-per-task=6','--mem=24G','--time=02:00:00','--gres=gpu:a40:1','--job-name=balanced-final',f'--dependency=afterok:{j["ready_workers"]}:58981',f'--output={h}/logs/%j.out',f'--error={h}/logs/%j.err',str(h/'run.sh'),'worker','--world','1','--all'])
j['publish_final']=sub(cpu+['--job-name=balanced-publish',f'--dependency=afterok:{j["final_worker"]}:{j["publish_ready"]}','--wrap',publish])
(h/'submission.json').write_text(json.dumps(j,indent=2))
