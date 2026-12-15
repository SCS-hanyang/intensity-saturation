"""EDM2-S DDIM CFG++ copied mathematically from cfgpp_lambda_stage2/generate.py."""
import ast
import os
import common as c
import torch
import generate_50k_variants as edm

def configure_runtime():
    os.environ['TORCH_COMPILE_DISABLE']='1'
    os.environ['TORCHDYNAMO_DISABLE']='1'
    os.environ['XFORMERS_DISABLED']='1'
    import diffusers
    assert torch.__version__=='2.12.0+cu130'
    assert diffusers.__version__=='0.37.1'
    try:
        import triton.runtime.jit
        from triton.compiler.compiler import CompiledKernel
        def forbidden(*args,**kwargs):
            raise RuntimeError('Triton kernel launch forbidden; match reference eager implementation')
        triton.runtime.jit.JITFunction.run=forbidden
        CompiledKernel.__getitem__=forbidden
    except ImportError:
        pass

def update(x,dc,du,sigma,sigma_next,guidance=1.22):
    du=du.to(x.dtype); dc=dc.to(x.dtype)
    return du+guidance*(dc-du)+(sigma_next/sigma)*(x-du)

@torch.inference_mode()
def sample(cond,uncond,noise,classes,schedule,contraction=None,guidance=1.22):
    x=noise.to(torch.float64)*schedule[0]
    cl=edm.make_class_labels(cond,classes,noise.device)
    ul=edm.make_uncond_labels(uncond,len(classes),noise.device)
    for step,(sig,nxt) in enumerate(zip(schedule[:-1],schedule[1:])):
        if contraction is not None:
            x=contraction(x,step)
        v=x.float()
        dc=cond(v,sig,cl,force_fp32=False)
        du=uncond(v,sig,ul,force_fp32=False)
        x=update(x,dc,du,sig,nxt,guidance)
    return x

def validate_reference():
    path=c.WORKSPACE/'Linear_CFG/cfgpp_lambda_stage2/generate.py'
    tree=ast.parse(path.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='edm_update')
    ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),'exec'),ns)
    rng=torch.Generator().manual_seed(31415)
    x=torch.randn((3,4,4,4),generator=rng,dtype=torch.float64)
    dc=torch.randn(x.shape,generator=rng);du=torch.randn(x.shape,generator=rng)
    for nxt in [torch.tensor(3.,dtype=torch.float64),torch.tensor(0.,dtype=torch.float64)]:
        sig=torch.tensor(5.,dtype=torch.float64)
        assert torch.equal(update(x,dc,du,sig,nxt),ns['edm_update'](x,dc,du,sig,nxt,guidance=1.22))
    # Mock-network trajectory checks: explicit labels, exactly 32 calls per branch,
    # no Heun corrector, and the full trajectory equals a reference DDIM loop.
    class Net:
        def __init__(self,conditional):
            self.label_dim=1000 if conditional else 0;self.calls=0
        def __call__(self,x,sig,labels,force_fp32=False):
            self.calls+=1
            offset=labels.argmax(1).reshape(-1,1,1,1)/1000 if labels is not None else 0.
            return x/(1+sig.float())+offset
    schedule=edm.base.build_sigma_schedule(32,.002,80.,7.,device='cpu')
    classes=[999,1,9];cond=Net(True);uncond=Net(False)
    got=sample(cond,uncond,x,classes,schedule)
    assert cond.calls==32 and uncond.calls==32
    ref=x*schedule[0];rc=Net(True);ru=Net(False)
    cl=edm.make_class_labels(rc,classes,x.device)
    for sig,nxt in zip(schedule[:-1],schedule[1:]):
        ref=ns['edm_update'](ref,rc(ref.float(),sig,cl),ru(ref.float(),sig,None),sig,nxt,guidance=1.22)
    assert torch.equal(got,ref)
