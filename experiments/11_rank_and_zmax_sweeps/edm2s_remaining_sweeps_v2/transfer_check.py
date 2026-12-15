"""Validate a destination GPU with paired visual similarity, preserving batch sizes."""
import argparse
import os
import subprocess
import torch
import common as c
from runtime import Runtime

def main():
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,required=True);p.add_argument('--hardware',required=True);a=p.parse_args()
    c.install_signals();c.check_protocol();rt=Runtime()
    work=c.ROOT/'transfers';work.mkdir(exist_ok=True)
    for method in c.METHODS[a.shard::4]:
        c.checkpoint_boundary();selected=c.selection(method);batch=selected['batch']
        ref=torch.load(selected['reference_file'],map_location='cpu',weights_only=True)
        rows=ref['rows']
        if batch>128:
            seeds={r['noise_seed'] for r in rows}
            extra=[r for r in c.rows()[::26] if r['noise_seed'] not in seeds]
            rows=rows+extra[:512-len(rows)]
        task=c.tasks(method)[29];results=[]
        for i in range(0,len(rows),batch):results.append(rt.decode(rt.sample(method,rows[i:i+batch],task)))
        import numpy as np
        pixels=np.concatenate(results)[:len(ref['rows'])]
        path=work/f'{a.hardware}_{method}_pixels.pt'
        torch.save(dict(pixels=torch.from_numpy(pixels),rows=ref['rows']),path)
        subprocess.run([str(c.WORKSPACE/'.venv-iqa/bin/python'),str(c.ROOT/'verify_transfer_pixels.py'),
            '--reference',selected['reference_file'],'--candidate',str(path),'--output',str(work/f'{a.hardware}_{method}.json')],check=True)
    c.atomic_json(work/f'{a.hardware}_{a.shard}.json',dict(status='passed',gpu=torch.cuda.get_device_name(),selection_sha256=c.sha(c.ROOT/'selection.json')))

if __name__=='__main__':main()
