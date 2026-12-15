"""Original Heun/guidance algebra, deferred counters and optional prefix cache."""
import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import common as c
import numpy as np
import torch
from PIL import Image
import generate_50k_variants as gen
import analyze_black_bg_real_edm2 as base
from fdg_guidance import FDGGuidance

spec = importlib.util.spec_from_file_location('reference_ep_rescale', c.BENCHMARK/'CFG_rescale_EP_CFG/guidance.py')
reference = importlib.util.module_from_spec(spec); spec.loader.exec_module(reference)

class Guidance(reference.Guidance):
    """Identical arithmetic; counters stay on device until the end of a run."""
    def __init__(self, task):
        super().__init__(task)
        self.fallbacks = torch.zeros((), dtype=torch.int64, device='cuda')
    def stats(self):
        return dict(calls=self.calls, zero_denominator_fallbacks=int(self.fallbacks))
    @torch.no_grad()
    def __call__(self, conditional, unconditional, advance=True):
        cc, uu = conditional.double(), unconditional.double()
        guided = uu+self.task['weight']*(cc-uu); self.calls += 1
        if self.task['kind'] == 'rescale':
            sc=cc.std((1,2,3),keepdim=True,correction=1)
            sg=guided.std((1,2,3),keepdim=True,correction=1)
            valid=sg>1e-12
            ratio=torch.where(valid,sc/sg.clamp_min(1e-12),torch.ones_like(sg))
            self.fallbacks += (~valid).sum()
            return guided*((1-self.task['phi'])+self.task['phi']*ratio)
        energy=self.energy(torch.cat([cc,guided]),self.task['low'],self.task['high'])
        ec,eg=energy.chunk(2); valid=eg>1e-12
        ratio=torch.where(valid,(ec/eg.clamp_min(1e-12)).sqrt(),torch.ones_like(eg))
        self.fallbacks += (~valid).sum()
        return guided*ratio[:,None,None,None]

class Runtime:
    def __init__(self):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        self.device=torch.device('cuda')
        self.cond=base.load_edm2_model(str(c.COND),self.device,name='cond')
        self.uncond=base.load_edm2_model(str(c.UNCOND),self.device,name='uncond')
        self.schedule=base.build_sigma_schedule(32,.002,80.,7.,device=self.device)
        from training.encoders import StabilityVAEEncoder
        self.vae=StabilityVAEEncoder(); self.vae.init(self.device)

    def operation(self, method, original=False):
        if method=='fdg': return FDGGuidance(**c.settings(method))
        if method=='interval': return gen.CFGGuidance(4.) if hasattr(gen,'CFGGuidance') else None
        return (reference.Guidance if original else Guidance)(dict(kind=method,**c.settings(method)))

    def damping(self, method, task):
        if not task['n_pcs']: return None
        active=list(range(13,20)) if method=='interval' else list(range(1,32))
        return gen.CubicPCDamping(str(c.EDM/f'edm2-img512-s-uncond/basis_{task["pcs"]}.pt'),
                                 task['z_max'],self.device,16384,self.schedule,active)

    @torch.inference_mode()
    def sample(self, method, rows, task, prefix=None, stop=32, original=False):
        classes=[int(r['class_idx']) for r in rows]
        cl=gen.make_class_labels(self.cond,classes,self.device)
        ul=gen.make_uncond_labels(self.uncond,len(rows),self.device)
        if prefix is None:
            noise=gen.make_initial_noise([int(r['noise_seed']) for r in rows],(4,64,64),self.device)
            x=noise*self.schedule[0]; start=0
        else:
            assert method=='interval' and prefix.shape==(len(rows),4,64,64) and prefix.dtype==torch.float64
            x=prefix.to(self.device); start=13
        op=self.operation(method,original); damp=self.damping(method,task)
        active=set(range(13,20)) if method=='interval' else set(range(1,32))
        def denoise(state,sigma,is_active):
            dc=self.cond(state.float(),sigma,cl,force_fp32=False)
            if method=='interval' and not is_active: return dc.double()
            du=self.uncond(state.float(),sigma,ul,force_fp32=False)
            if method=='interval': return du.double()+4.*(dc.double()-du.double())
            return op(dc,du,advance=True)
        for step in range(start,stop):
            sig,nxt=self.schedule[step],self.schedule[step+1]
            on=step in active
            if on and damp is not None: x=damp(x,step)
            den=denoise(x,sig,on); d=(x-den)/sig
            predicted=x+(nxt-sig)*d
            if step<31:
                dp=(predicted-denoise(predicted,nxt,on))/nxt
                x=x+(nxt-sig)*.5*(d+dp)
            else: x=predicted
        assert torch.isfinite(x).all()
        return x

    @torch.inference_mode()
    def decode(self, x):
        out=torch.cat([self.vae.decode(v.float()) for v in x.split(16)])
        return out.permute(0,2,3,1).cpu().numpy()

class Writer:
    """Bounded asynchronous queue; errors propagate before marking a run complete."""
    def __init__(self, workers=4, compress=1):
        self.pool=ThreadPoolExecutor(max_workers=workers); self.pending=deque(); self.compress=compress
    def submit(self, path, image):
        while len(self.pending)>=256: self.pending.popleft().result()
        self.pending.append(self.pool.submit(self.write,path,image.copy()))
    def write(self, path, image):
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(f'.{os.getpid()}.tmp')
        Image.fromarray(image).save(tmp,format='PNG',compress_level=self.compress)
        tmp.replace(path)
    def close(self):
        try:
            self.drain()
        finally: self.pool.shutdown(wait=True)
    def drain(self):
        while self.pending: self.pending.popleft().result()
