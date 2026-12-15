"""Targeted hardware retuning; time real batches, retain original paired seeds."""
import argparse,json,os,sys,time,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
import common as c
import torch
from runtime import Runtime,Writer

def main():
 p=argparse.ArgumentParser();p.add_argument('profile',choices=['bk_base','bk_large','a40_large']);a=p.parse_args()
 c.install_signals();c.check_protocol();rt=Runtime()
 assert ('A40' if a.profile=='a40_large' else 'Blackwell') in torch.cuda.get_device_name()
 spec={'bk_base':dict(interval=256,fdg=512,epcfg=512,rescale=512),
       'bk_large':dict(interval=512,fdg=1024,epcfg=1024,rescale=1024),
       'a40_large':dict(interval=256,rescale=1024)}[a.profile]
 old=ROOT.with_name('edm2s_remaining_sweeps')
 dest=HERE/a.profile;dest.mkdir(exist_ok=True)
 for method,batch in spec.items():
  c.checkpoint_boundary();out=dest/f'{method}.json'
  if out.exists():continue
  reference=old/'benchmark'/f'b32_{method}_reference.pt'
  ref=torch.load(reference,map_location='cpu',weights_only=True)
  seeds={r['noise_seed'] for r in ref['rows']}
  rows=ref['rows']+[r for r in c.rows()[::13] if r['noise_seed'] not in seeds][:batch-128]
  assert len(rows)==batch
  task=c.tasks(method)[29]
  try:
   # Warm kernels at the actual shape without spending another full trajectory.
   rt.sample(method,rows,task,stop=2)
   prefix=None
   if method=='interval':prefix=rt.sample(method,rows,c.tasks(method)[0],stop=13).cpu()
   torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
   pixels=rt.decode(rt.sample(method,rows,task,prefix=prefix))
   writer=Writer();folder=c.IMAGE_ROOT/'_retune_seven'/a.profile/method
   try:
    for row,im in zip(rows,pixels):writer.submit(folder/row['image'],im)
   finally:writer.close()
   torch.cuda.synchronize();elapsed=time.monotonic()-start
   paired=dest/f'{method}_pixels.pt';torch.save(dict(rows=ref['rows'],pixels=torch.from_numpy(pixels[:128].copy())),paired)
   c.atomic_json(out,dict(method=method,batch=batch,n=batch,seconds=elapsed,images_per_second=batch/elapsed,
       peak_gpu_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),
       reference_file=str(reference),pixels_file=str(paired),protocol_sha256=c.sha(ROOT/'protocol.json'),
       interval_prefix_excluded=(method=='interval'),status='measured'))
   print(out.read_text(),flush=True)
  except torch.cuda.OutOfMemoryError as e:
   c.atomic_json(out,dict(method=method,batch=batch,status='OOM',reason=str(e)));torch.cuda.empty_cache()
 # Release generation model memory before LPIPS subprocess.
 del rt;torch.cuda.empty_cache()
 for method in spec:
  record=json.loads((dest/f'{method}.json').read_text())
  if record['status']=='OOM':continue
  cmd=[str(c.WORKSPACE/'.venv-iqa/bin/python'),str(ROOT/'verify_transfer_pixels.py'),
       '--reference',record['reference_file'],'--candidate',record['pixels_file'],
       '--output',str(dest/f'{method}_visual.json')]
  result=subprocess.run(cmd)
  assert (dest/f'{method}_visual.json').exists(), 'Comparison failed before evidence was saved'
  if result.returncode:print('VISUAL CANDIDATE REJECTED',method,flush=True)
 c.atomic_json(dest/'complete.json',dict(status='complete',methods=list(spec),job=os.getenv('SLURM_JOB_ID')))
if __name__=='__main__':main()
