import subprocess,json
from pathlib import Path
h=Path('/path/to/workspace/z_max_sweep/evaluation_dinov2_20k');jobs={}
for name,part,gres,array in [('a40','main','gpu:a40:1','0-7%8'),('blackwell','node1','gpu:bk:1','8-10%3')]:
 args=['sbatch','--parsable','--account=ms','--ntasks=1','--cpus-per-task=6','--mem=32G','--time=04:00:00','--job-name=dinov2-20k',f'--partition={part}',f'--gres={gres}',f'--array={array}',f'--output={h}/logs/%A_%a.out',f'--error={h}/logs/%A_%a.err',str(h/'run.sh')]
 jobs[name]=subprocess.check_output(args,text=True).strip().split(';')[0];print(name,jobs[name],flush=True)
(h/'submission.json').write_text(json.dumps(jobs,indent=2))
