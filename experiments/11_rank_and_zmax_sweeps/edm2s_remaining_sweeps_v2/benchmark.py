"""Three A40 workers compare b32/b64/b128 with correctness gates."""
import argparse
import json
import os
import time
import common as c
import torch
import numpy as np
from PIL import Image
from runtime import Runtime, Writer, reference, Guidance, gen

def delta(x,y):
    dif=(x.double()-y.double())
    return dict(max_abs=float(dif.abs().max()),rmse=float(dif.square().mean().sqrt()),
                relative_rmse=float(dif.square().mean().sqrt()/y.double().square().mean().sqrt().clamp_min(1e-9)))

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,choices=[32,64,128],required=True)
    p.add_argument('--hardware',choices=['a40','blackwell'],default='a40');a=p.parse_args()
    c.install_signals();c.check_protocol()
    assert ('A40' if a.hardware=='a40' else 'Blackwell') in torch.cuda.get_device_name()
    rt=Runtime(); manifest=c.rows(); sample=manifest[::78][:256]
    checks=[]; measurements=[]
    # Seed labels are explicit manifest fields; test nontrivial class/seed combinations.
    test=sample[:128]
    for method in c.METHODS:
        c.checkpoint_boundary()
        # Exact operator check, including low-energy fallback.
        if method in ['epcfg','rescale']:
            op=Guidance(dict(kind=method,**c.settings(method)))
            old=reference.Guidance(dict(kind=method,**c.settings(method)))
            for scale in [0.,1.,1e-8]:
                x=torch.randn(4,4,64,64,device='cuda')*scale; u=torch.randn_like(x)*scale
                assert torch.equal(op(x,u),old(x,u)), 'Guidance algebra changed'
            assert op.stats()==old.stats()
        for task in [c.tasks(method)[0], c.tasks(method)[1], c.tasks(method)[29]]:
            # Same batch and original sampler must be bit-identical for full-range guidance.
            rows=test[:8]
            current=rt.sample(method,rows,task)
            if method!='interval':
                noise=gen.make_initial_noise([int(r['noise_seed']) for r in rows],(4,64,64),rt.device)
                original=gen.sample_batch(rt.cond,rt.uncond,noise,[int(r['class_idx']) for r in rows],
                    rt.schedule,rt.operation(method,True),frozenset(range(1,32)),rt.damping(method,task),None,False)
                assert torch.equal(current,original), (method,task,delta(current,original))
            else:
                prefix=rt.sample(method,rows,c.tasks(method)[0],stop=13).cpu()
                cached=rt.sample(method,rows,task,prefix=prefix)
                assert torch.equal(current,cached), 'Prefix cache changed trajectory'
            checks.append(dict(method=method,task=task['run'],reference_exact=True))
        # Compare candidate batch against the original b32 trajectory on 128 paired samples.
        task=c.tasks(method)[29]
        original=torch.cat([rt.sample(method,test[i:i+32],task) for i in range(0,128,32)])
        candidate=torch.cat([rt.sample(method,test[i:i+a.batch],task) for i in range(0,128,a.batch)])
        d=delta(candidate,original)
        pixels0=rt.decode(original); pixels1=rt.decode(candidate)
        pd=np.abs(pixels0.astype(np.int16)-pixels1.astype(np.int16))
        d.update(pixel_mean_abs=float(pd.mean()),pixel_max_abs=int(pd.max()),pixel_equal_fraction=float((pd==0).mean()))
        validation=c.ROOT/'benchmark'/f'b{a.batch}_{method}_reference.pt'
        validation.parent.mkdir(parents=True,exist_ok=True)
        torch.save(dict(rows=test,latents=candidate.cpu(),pixels=torch.from_numpy(pixels1)),validation)
        valid=(d['relative_rmse']<=1e-3 and d['pixel_mean_abs']<=.10 and d['pixel_max_abs']<=3)
        checks.append(dict(method=method,batch=a.batch,batch_validation=d,passed=valid))
        # Warmed full pipeline: sampling, decoding, bounded asynchronous PNG saving and drain.
        prefix_chunks={}
        if method=='interval':
            for i in range(0,len(sample),a.batch):
                prefix_chunks[i]=rt.sample(method,sample[i:i+a.batch],c.tasks(method)[0],stop=13).cpu()
        work=c.IMAGE_ROOT/'_benchmark'/f'b{a.batch}'/method
        writer=Writer(); torch.cuda.synchronize(); started=time.monotonic()
        try:
            for i in range(0,len(sample),a.batch):
                rows=sample[i:i+a.batch]
                latent=rt.sample(method,rows,task,prefix=prefix_chunks.get(i))
                pixels=rt.decode(latent)
                for row,im in zip(rows,pixels):writer.submit(work/row['image'],im)
        finally: writer.close()
        torch.cuda.synchronize(); seconds=time.monotonic()-started
        sizes=[]
        for row in sample:
            path=work/row['image']; sizes.append(path.stat().st_size)
            with Image.open(path) as im: assert im.size==(512,512) and im.mode=='RGB'; im.load()
        # Round trip exactly preserves the final batch's uint8 pixels.
        for row,pixel in zip(rows,pixels):
            with Image.open(work/row['image']) as im: assert np.array_equal(np.asarray(im),pixel)
        measurements.append(dict(method=method,batch=a.batch,n=len(sample),seconds=seconds,
             images_per_second=len(sample)/seconds,mean_png_bytes=sum(sizes)/len(sizes),
             peak_gpu_bytes=torch.cuda.max_memory_allocated(),eligible=valid,
             interval_prefix_excluded=(method=='interval')))
        c.atomic_json(c.ROOT/'benchmark'/f'b{a.batch}.partial.json',dict(checks=checks,measurements=measurements))
        print(json.dumps(measurements[-1]),flush=True)
    c.atomic_json(c.ROOT/'benchmark'/f'b{a.batch}.json',dict(status='complete',checks=checks,
        measurements=measurements,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        job=os.getenv('SLURM_JOB_ID'),protocol_sha256=c.sha(c.ROOT/'protocol.json')))

if __name__=='__main__':
    try:main()
    except torch.cuda.OutOfMemoryError as exc:
        import sys
        batch=int(sys.argv[sys.argv.index('--batch')+1])
        partial=c.ROOT/'benchmark'/f'b{batch}.partial.json'
        data=json.loads(partial.read_text()) if partial.exists() else dict(checks=[],measurements=[])
        completed={m['method'] for m in data['measurements']}
        for method in c.METHODS:
            if method not in completed:data['measurements'].append(dict(method=method,batch=batch,eligible=False,reason='OOM'))
        data.update(status='complete',gpu=torch.cuda.get_device_name(),protocol_sha256=c.sha(c.ROOT/'protocol.json'),oom=str(exc))
        c.atomic_json(c.ROOT/'benchmark'/f'b{batch}.json',data)
