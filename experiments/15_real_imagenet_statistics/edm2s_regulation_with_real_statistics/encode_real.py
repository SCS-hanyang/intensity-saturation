"""Encode each selected real image once; cache normalized posterior means/summed variances."""
import argparse,json,time,os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
import experiment as e
from regbench.metric_core import center_crop_imagenet
from training.encoders import StabilityVAEEncoder
from pool_queue import Queue

class Images(Dataset):
    def __init__(self,paths,indices):self.paths,self.indices=paths,indices
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        idx=self.indices[i]
        with Image.open(self.paths[idx]) as f:a=np.asarray(f.convert('RGB'))
        return torch.from_numpy(center_crop_imagenet(512,a).copy()).permute(2,0,1),idx

@torch.inference_mode()
def encode_shard(a,ctx):
    sig,hw,paths=ctx['signature'],ctx['hardware'],ctx['paths'];todo=[]
    selected=[v for i,v in enumerate(e.blocks(a.n)) if i%a.shards==a.shard]
    if a.smoke:selected=selected[:1]
    for lo,hi in selected:
        dest=e.cache_path(lo,hi);meta=dest.with_suffix('.json')
        if dest.exists() and meta.exists():
            m=json.loads(meta.read_text())
            if m['signature']==sig and m['sha256']==e.sha(dest):continue
        todo.append((lo,hi))
    e.atomic(e.ROOT/'logs'/f'encoding_hw_{a.shard}.json',hw)
    if not todo:return
    if ctx['encoder'] is None:
        spec=json.loads((e.ROOT/'assets.json').read_text())['models']['edm2-s']
        encoder=StabilityVAEEncoder(vae_name=spec['vae'],batch_size=ctx['batch']);encoder.init(torch.device('cuda'))
        if ctx['channels_last']:encoder._vae.to(memory_format=torch.channels_last)
        ctx['encoder']=encoder
    encoder=ctx['encoder']
    scale=torch.tensor(encoder.scale,device='cuda').reshape(1,4,1,1)
    bias=torch.tensor(encoder.bias,device='cuda').reshape(1,4,1,1)
    indices=[i for lo,hi in todo for i in range(lo,hi)]
    loader=DataLoader(Images(paths,indices),batch_size=32,num_workers=4,pin_memory=True,shuffle=False)
    start=time.time();means=[];variances=[];idxs=[];block=0;done=0
    for images,idx in loader:
        images=images.cuda(non_blocking=True)
        if ctx['channels_last']:images=images.contiguous(memory_format=torch.channels_last)
        raw=encoder.encode_pixels(images)
        m,std=raw.chunk(2,1);m=(m*scale+bias).flatten(1);v=(std*scale).square().flatten(1)
        assert torch.isfinite(m).all() and torch.isfinite(v).all()
        means.append(m.cpu().numpy());variances.append(v.cpu().numpy());idxs.extend(idx.tolist())
        # DataLoader batches can straddle the 50k/100k stage boundaries.
        while len(idxs)>=todo[block][1]-todo[block][0]:
            lo,hi=todo[block];count=hi-lo
            allm=np.concatenate(means);allv=np.concatenate(variances)
            mm,vv=allm[:count],allv[:count]
            assert idxs[:count]==list(range(lo,hi))
            parity=np.arange(lo,hi)%2
            sums=np.stack([vv[parity==j].sum(0,dtype=np.float64) for j in [0,1]])
            dest=e.cache_path(lo,hi);dest.parent.mkdir(parents=True,exist_ok=True)
            tmp=dest.with_suffix('.pending')
            with open(tmp,'wb') as f:np.savez(f,mean=mm,posterior_var_sum=sums,lo=lo,hi=hi)
            tmp.replace(dest)
            e.atomic(dest.with_suffix('.json'),dict(signature=sig,sha256=e.sha(dest),lo=lo,hi=hi,hardware=hw,execution_revision=ctx['revision'],encoder_batch=ctx['batch'],channels_last=ctx['channels_last']))
            done+=count;block+=1;idxs=idxs[count:];means=[allm[count:]];variances=[allv[count:]]
            progress=dict(stage='encode',target=a.n,shard=a.shard,encoded_this_session=done,total_this_session=len(indices),
                          encoder_batch=ctx['batch'],channels_last=ctx['channels_last'],seconds=time.time()-start,images_per_second=done/(time.time()-start),hardware=hw)
            e.atomic(e.ROOT/'logs'/f'encoding_progress_{a.shard}.json',progress)
            if block%4==0 or block==len(todo):print(json.dumps(progress),flush=True)
            if block==len(todo):break
    assert block==len(todo) and len(idxs)==0


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=3);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    assert a.shards>=1 and 0<=a.shard<a.shards
    sig=e.check();hw=e.hw();torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    settings=e.protocol()['execution']['encoder']
    ctx=dict(signature=sig,hardware=hw,paths=e.paths(),encoder=None,batch=settings['batch'],
             channels_last=settings['channels_last'],revision=e.sha(e.ROOT/'protocol.json'))
    encode_shard(a,ctx)
    # The dispatcher holds the initial task lock. Reuse this process/model for
    # additional immediately claimable shards, with an independent lock per shard.
    # A later GPU can still join and claim any remaining shard.
    if a.smoke:return
    initial=a.shard;queue=Queue(e.ROOT/'queue',sig)
    for shard in range(a.shards):
        if shard==initial:continue
        if (e.ROOT/'queue/failure.json').exists():raise RuntimeError('Another worker failed')
        name=f'encode_{a.n}_{shard}';lock=queue.claim(name)
        if lock is None:continue
        try:
            start=time.time();a.shard=shard
            print(json.dumps(dict(event='persistent_encoder_claim',task=name,hardware=hw)),flush=True)
            encode_shard(a,ctx)
            queue.finish(name,dict(worker=os.getenv('SLURM_ARRAY_TASK_ID'),job=os.getenv('SLURM_JOB_ID'),
                hardware=hw,seconds=time.time()-start,execution_revision=ctx['revision'],persistent_encoder=True))
        finally:lock.close()

if __name__=='__main__':main()
