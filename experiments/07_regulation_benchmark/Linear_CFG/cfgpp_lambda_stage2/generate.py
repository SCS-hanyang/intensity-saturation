"""DDIM CFG++ paired generation, lambda+cubic variant (guidance and z taken from METHODS)."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
import socket
import sys
import time
from pathlib import Path
from common import (HERE, LINEAR, MODELS, METHODS, disable_triton, assert_no_triton_kernels,
                    atomic_json, sha, indices, subset, image_rel, read_config, valid_record)
disable_triton()
import numpy as np
import torch
from PIL import Image
sys.path.insert(0,str(LINEAR/"edm2"))
import generate_50k_variants as edm

def noise_cpu(selected, shape=(4,64,64)):
    return torch.stack([torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(i), dtype=torch.float32) for i in selected])

def edm_update(x, dc, du, sigma, sigma_next, guidance=0.6):
    """VE-coordinate deterministic DDIM: guided x0, unconditional renoising."""
    du=du.to(x.dtype); dc=dc.to(x.dtype)
    return du + guidance*(dc-du) + (sigma_next/sigma)*(x-du)

def ddim_update(scheduler, x, ec, eu, timestep, guidance=0.6):
    e=(eu+guidance*(ec-eu)).to(x.dtype)
    prev=int(timestep)-scheduler.config.num_train_timesteps//scheduler.num_inference_steps
    ap=scheduler.alphas_cumprod[prev] if prev>=0 else scheduler.final_alpha_cumprod
    # DDIMScheduler performs x0 prediction with exactly the source configuration.
    # eta=0; substitute only the renoising epsilon, never the x0 estimate.
    base=scheduler.step(e,timestep,x,eta=0.0).prev_sample
    return (base+(1-ap.to(x.device)).sqrt()*(eu.to(x.dtype)-e)).to(x.dtype)

class Runtime:
    def __init__(self, model, z, device="cuda", guidance=0.6):
        self.guidance=float(guidance); self.model=model; self.device=torch.device(device); self.spec=MODELS[model]
        self.cubic=None
        if model=="dit-xl2":
            sys.path.insert(0,str(LINEAR/"dit-xl2"))
            import dit_runtime as dit
            self.dit=dit
            self.pipe=dit.load_pipeline(str(self.spec["model"]),self.device)
            s=self.pipe.scheduler
            assert s.config.prediction_type=="epsilon" and not s.config.clip_sample and not s.config.thresholding
            self.sigmas=dit.effective_sigmas(self.pipe,self.spec["steps"],self.device).double()
        else:
            self.cond=edm.base.load_edm2_model(str(self.spec["cond"]),self.device,"cond")
            self.uncond=edm.base.load_edm2_model(str(self.spec["uncond"]),self.device,"uncond")
            self.sigmas=edm.base.build_sigma_schedule(32,0.002,80.,7.,device=self.device)
            from training.encoders import StabilityVAEEncoder
            self.encoder=StabilityVAEEncoder()
            self.encoder.init(self.device)
        self.set_z(z)

    def set_z(self,z):
        self.cubic=None if z is None else edm.CubicPCDamping(str(self.spec["basis"]),z,self.device,16384,self.sigmas,list(range(1,self.spec["steps"])))

    @torch.inference_mode()
    def sample(self, selected):
        noise=noise_cpu(selected)
        hashes=[__import__("hashlib").sha256(n.numpy().tobytes()).hexdigest() for n in noise]
        if self.model=="dit-xl2":
            p=self.pipe; s=p.scheduler
            s.set_timesteps(self.spec["steps"],device=self.device)
            x=noise.to(self.device,p.transformer.dtype)
            labels=torch.tensor([i//50 for i in selected],device=self.device)
            labels=torch.cat([labels,torch.full_like(labels,1000)])
            for step,t in enumerate(s.timesteps):
                if self.cubic is not None and step>0:
                    root=s.alphas_cumprod[int(t)].to(self.device).double().sqrt()
                    x=(self.cubic(x.double()/root,step)*root).to(x.dtype)
                v=s.scale_model_input(x,t)
                out=p.transformer(torch.cat([v,v]),timestep=t.expand(2*len(selected)),class_labels=labels).sample
                ec,eu=out[:,:4].chunk(2)
                x=ddim_update(s,x,ec,eu,t,guidance=self.guidance)
        else:
            x=noise.to(self.device,torch.float64)*self.sigmas[0]
            cl=edm.make_class_labels(self.cond,[i//50 for i in selected],self.device)
            ul=edm.make_uncond_labels(self.uncond,len(selected),self.device)
            for step,(sig,nxt) in enumerate(zip(self.sigmas[:-1],self.sigmas[1:])):
                if self.cubic is not None: x=self.cubic(x,step)
                v=x.float()
                dc=self.cond(v,sig,cl,force_fp32=False)
                du=self.uncond(v,sig,ul,force_fp32=False)
                x=edm_update(x,dc,du,sig,nxt,guidance=self.guidance)
        if not torch.isfinite(x).all(): raise RuntimeError("Non-finite generated latents")
        return x,hashes

    @torch.inference_mode()
    def decode(self,latents):
        if self.model=="dit-xl2":
            out=self.dit.decode(self.pipe,latents,batch_size=8)
            # Match existing DiT output quantization.
            return (out*255).round().clamp(0,255).to(torch.uint8).permute(0,2,3,1).numpy()
        return torch.cat([self.encoder.decode(x.float()) for x in latents.split(8)]).permute(0,2,3,1).cpu().numpy()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="/path/to/outputs")
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--stage",choices=["8k","50k"],default="8k")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,choices=[3],default=3)
    p.add_argument("--batch",type=int,default=48)
    p.add_argument("--limit",type=int,help="Generate at most this many missing images for integration validation")
    a=p.parse_args()
    assert 0<=a.shard<a.shards
    assert_no_triton_kernels()
    run,cfg=read_config(a.root,a.model,a.method)
    import diffusers
    assert torch.__version__==cfg["identity"]["generation_torch"]
    assert diffusers.__version__==cfg["identity"]["generation_diffusers"]
    for path,h in cfg["identity"]["asset_sha256"].items():
        if sha(path)!=h: raise RuntimeError(f"Asset changed: {path}")
    for path,h in cfg["identity"]["code_sha256"].items():
        if sha(path)!=h: raise RuntimeError(f"Code changed: {path}; prepare a new identity before generation")
    # All stages share a shard lock; 50k may only extend completed 8k.
    lock=open(run/f"shard_{a.shard}.lock","w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    selected=indices(a.stage)[a.shard::a.shards]
    todo=[i for i in selected if not valid_record(run,i,cfg["config_hash"])]
    if a.limit is not None:
        assert a.limit>0
        todo=todo[:a.limit]
    print(json.dumps({"model":a.model,"method":a.method,"stage":a.stage,"shard":a.shard,"remaining":len(todo),"gpu":torch.cuda.get_device_name(),"torch":torch.__version__}),flush=True)
    if not todo: return
    spec_m=METHODS[a.method]; assert spec_m["model"]==a.model==cfg["identity"]["model"]
    runtime=Runtime(a.model,spec_m["z"],guidance=spec_m["lambda"])
    assert abs(runtime.guidance-cfg["identity"]["lambda"])<1e-12 and cfg["identity"]["z_max"]==spec_m["z"] and (runtime.cubic is not None)==(spec_m["z"] is not None)
    if runtime.cubic:
        atomic_json(run/f"cubic_schedule_shard{a.shard}.json",runtime.cubic.config())
    subset_set=set(subset()); started=time.time(); done=0; pos=0; batch=a.batch
    while pos<len(todo):
        chunk=todo[pos:pos+batch]
        try:
            latents,hashes=runtime.sample(chunk)
            images=runtime.decode(latents)
        except torch.cuda.OutOfMemoryError:
            if batch==1: raise
            torch.cuda.empty_cache(); batch=max(1,batch//2)
            print(f"OOM: reducing batch to {batch}",flush=True)
            continue
        for i,img,h in zip(chunk,images,hashes):
            path=run/image_rel(i); path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(f".{os.getpid()}.tmp")
            Image.fromarray(img).save(tmp,format="PNG")
            with Image.open(tmp) as check:
                check.load()
                assert check.size==(512,512) and check.mode=="RGB"
            with open(tmp,"rb") as f: os.fsync(f.fileno())
            os.replace(tmp,path)
            atomic_json(run/"records"/f"{i:08d}.json",{
                "index":i,"noise_seed":i,"class_idx":i//50,"image":image_rel(i),
                "source_host":"node2","source_root":cfg["identity"]["source"]["source_root"],
                "source_index":i,"subset_8k":i in subset_set,"noise_sha256":h,
                "image_sha256":sha(path),"config_hash":cfg["config_hash"],
                "completed":True,"host":socket.gethostname(),"job_id":os.getenv("SLURM_JOB_ID"),
                "torch":torch.__version__,"batch_size":len(chunk)})
        pos+=len(chunk); done+=len(chunk)
        elapsed=time.time()-started
        status={"completed_this_invocation":done,"total_shard":len(selected),"remaining":len(todo)-pos,"images_per_second":done/elapsed,"elapsed_seconds":elapsed,"stage":a.stage}
        if runtime.cubic: status["cubic_stats"]=runtime.cubic.stats()
        atomic_json(run/f"progress_{a.stage}_shard{a.shard}.json",status)
        print(json.dumps(status),flush=True)
    if all(valid_record(run,i,cfg["config_hash"]) for i in selected):
        atomic_json(run/f"complete_{a.stage}_shard{a.shard}.json",{"config_hash":cfg["config_hash"],"indices":selected})

if __name__=="__main__": main()
