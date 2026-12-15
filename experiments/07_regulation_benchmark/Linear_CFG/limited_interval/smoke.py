import argparse
import time
import json
import torch
from PIL import Image
from experiment import HERE, atomic
from runtime import Runtime

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--batch',type=int,default=16);p.add_argument('--tag',default='bk')
    a=p.parse_args(); rt=Runtime(a.model)
    ids=[0,50]
    x=rt.sample(ids,False); trace=list(rt.trace)
    y=rt.sample(ids,True,disable_cubic=True)
    assert torch.equal(x,y), 'Ours-disabled must reproduce baseline including ancestral noise'
    y=rt.sample(ids,True)
    assert not torch.equal(x,y), 'Ours must change samples'
    assert [t['step'] for t in trace if t['cfg']]==rt.schedule['active_steps']
    assert [t['step'] for t in rt.trace if t['ours']]==rt.schedule['active_steps']
    assert rt.cubic.stats()['applications']==len(ids)*len(rt.active)
    image=rt.decode(y)
    assert image.shape==(2,512,512,3) and str(image.dtype)=='uint8'
    folder=HERE/'smoke'/a.model;folder.mkdir(parents=True,exist_ok=True)
    for i,img in enumerate(image): Image.fromarray(img).save(folder/f'ours_{a.tag}_{i}.png')
    for i,img in enumerate(rt.decode(x)): Image.fromarray(img).save(folder/f'baseline_{a.tag}_{i}.png')
    benchmark={}
    for ours in [False,True]:
        torch.cuda.synchronize();start=time.monotonic()
        x=rt.sample(list(range(100,100+a.batch)),ours);rt.decode(x)
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        benchmark['ours' if ours else 'baseline']=dict(batch=a.batch,seconds=elapsed,images_per_second=a.batch/elapsed)
    result=dict(passed=True,model=a.model,gpu=torch.cuda.get_device_name(),torch=torch.__version__,
                schedule=rt.schedule,cubic=rt.cubic.config(),benchmark=benchmark)
    atomic(folder/('result.json' if a.tag=='bk' else f'result_{a.tag}.json'),result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
