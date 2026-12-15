import subprocess,json
from pathlib import Path
h=Path('/path/to/workspace/z_max_sweep/evaluation_balanced20k');j=json.loads((h/'submission.json').read_text())
cmd='cd /path/to/workspace && export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 && .venv/bin/python -u z_max_sweep/publish_balanced20k.py && .venv/bin/python -u z_max_sweep/evaluation_balanced20k/update_app13.py'
j['publish']=subprocess.check_output(['sbatch','--parsable','--account=ms','--partition=main','--ntasks=1','--cpus-per-task=4','--mem=8G','--time=01:00:00','--job-name=balanced20-plots',f'--dependency=afterok:{j["a40"]}:{j["blackwell"]}',f'--output={h}/logs/publish_%j.out',f'--error={h}/logs/publish_%j.err','--wrap',cmd],text=True).strip().split(';')[0]
(h/'submission.json').write_text(json.dumps(j,indent=2));print(j)
