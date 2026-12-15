"""Paired visual comparison candidates; original frozen sweep is read-only."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c
import torch
from runtime import Runtime,Writer

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,choices=[128,256,512],required=True);a=p.parse_args()
    c.check_protocol();assert 'A40' in torch.cuda.get_device_name()
    dest=HERE/f'b{a.batch}';dest.mkdir(exist_ok=True)
    if a.batch==128:
        original=json.loads((c.ROOT/'benchmark/b128.json').read_text())
        for method in c.METHODS:
            c.atomic_json(dest/f'{method}.json',dict(method=method,batch=128,
                pixels_file=str(c.ROOT/'benchmark'/f'b128_{method}_reference.pt'),
                measurement=next(m for m in original['measurements'] if m['method']==method),
                source='existing paired A40 benchmark'))
        return
    rt=Runtime()
    for method in c.METHODS:
        result=dest/f'{method}.json'
        if result.exists():continue
        ref=torch.load(c.ROOT/'benchmark'/f'b32_{method}_reference.pt',weights_only=True,map_location='cpu')
        paired=ref['rows'];seeds={r['noise_seed'] for r in paired}
        extra=[r for r in c.rows()[::26] if r['noise_seed'] not in seeds]
        rows=paired+extra[:512-len(paired)];assert len(rows)==512
        task=c.tasks(method)[29];prefix={}
        try:
            # Warm candidate shape, then measure generation + decode + async PNG writes.
            warm=rows[:a.batch]
            rt.decode(rt.sample(method,warm,task))
            if method=='interval':
                for i in range(0,512,a.batch):prefix[i]=rt.sample(method,rows[i:i+a.batch],c.tasks(method)[0],stop=13).cpu()
            writer=Writer();saved=[];torch.cuda.synchronize();start=time.monotonic()
            output=c.IMAGE_ROOT/'_perceptual_benchmark'/f'b{a.batch}'/method
            try:
                for i in range(0,512,a.batch):
                    chunk=rows[i:i+a.batch];x=rt.sample(method,chunk,task,prefix=prefix.get(i));pixels=rt.decode(x)
                    if i==0:paired_pixels=torch.from_numpy(pixels[:128].copy())
                    for row,im in zip(chunk,pixels):writer.submit(output/row['image'],im)
            finally:writer.close()
            torch.cuda.synchronize();seconds=time.monotonic()-start
            image_bytes=sum((output/r['image']).stat().st_size for r in rows)
            path=dest/f'{method}_pixels.pt';torch.save(dict(rows=paired,pixels=paired_pixels),path)
            c.atomic_json(result,dict(method=method,batch=a.batch,pixels_file=str(path),
                measurement=dict(method=method,batch=a.batch,n=512,seconds=seconds,images_per_second=512/seconds,
                    mean_png_bytes=image_bytes/512,peak_gpu_bytes=torch.cuda.max_memory_allocated()),
                protocol_sha256=c.sha(c.ROOT/'protocol.json'),gpu=torch.cuda.get_device_name()))
            print(result.read_text(),flush=True)
        except torch.cuda.OutOfMemoryError as exc:
            c.atomic_json(result,dict(method=method,batch=a.batch,status='OOM',reason=str(exc)))
            torch.cuda.empty_cache()

if __name__=='__main__':main()
