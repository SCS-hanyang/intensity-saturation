"""Recompute Appendix A.2--A.5 from copied 50-class measurements only."""
from pathlib import Path
import subprocess,sys,os,json,time
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/run_cached_analyses.py').parents[1];SOURCE=ROOT.parent
JOBS=[('logsnr_collapse','analyze_logsnr_collapse.py','--output-dir'),('absolute_h_factorization','analyze_absolute_h_factorization.py','--output-root'),('strict_terminal_ordering','analyze_strict_terminal_ordering.py','--output-root'),('denoiser_residual_mediation','analyze_denoiser_residual_mediation.py','--output-root')]
def run(job):
 name,script,flag=job;cmd=[sys.executable,str(SOURCE/script),'--results-root',str(ROOT),flag,str(ROOT/name)]
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
 start=time.time()
 with (ROOT/'logs'/f'{name}.log').open('w') as f:
  result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
 record={'name':name,'command':cmd,'exit_code':result.returncode,'seconds':time.time()-start}
 print(json.dumps(record),flush=True);return record
if __name__=='__main__':
 assert len(list((ROOT/'_shared/per_class').glob('class_*/trajectory_coefficients.npz')))==50
 (ROOT/'logs').mkdir(exist_ok=True)
 with ThreadPoolExecutor(max_workers=4) as pool: records=list(pool.map(run,JOBS))
 (ROOT/'analysis_runs.json').write_text(json.dumps(records,indent=2)+'\n')
 sys.exit(int(any(r['exit_code'] for r in records)))
