"""Numerical checks before committing 150k generations."""
import json
import os
import fdg_common as c
import torch
from kornia.geometry.transform import build_laplacian_pyramid, pyrup
from fdg_guidance import FDGGuidance

def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2412)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    x, u = [torch.randn(3,4,64,64,device=device) for _ in range(2)]
    errors = {}
    for weight in (1.,3.,4.):
        actual = FDGGuidance(weight,weight)(x,u)
        target = u.double()+weight*(x.double()-u.double())
        error = float((actual-target).abs().max())
        assert error < 1e-5, error
        errors[f'cfg_equal_weights_{weight}'] = error
    op = FDGGuidance(1,4)
    actual = op(x,u)
    # Independent linear-operator identity: amplify only high-pass residual.
    delta = x-u
    hi = delta-pyrup(build_laplacian_pyramid(delta,2)[1])
    target = x+3*hi
    assert torch.allclose(actual,target.double(),atol=1e-5,rtol=1e-5)
    assert torch.allclose(actual,torch.cat([op(x[i:i+1],u[i:i+1]) for i in range(3)]),atol=1e-5,rtol=1e-5)
    const = torch.ones_like(x)
    assert torch.allclose(op(const,torch.zeros_like(x)),const.double(),atol=1e-6,rtol=1e-6)
    assert torch.isfinite(actual).all()
    # Check sampler calls FDG in both Heun evaluations; damping runs only once per active step.
    import generate_50k_variants as gen
    import analyze_black_bg_real_edm2 as base
    class Net:
        label_dim=1000
        def __init__(self,scale): self.scale=scale
        def __call__(self,x,sigma,labels,**kw): return x*self.scale
    class Damping:
        def __init__(self): self.steps=[]
        def __call__(self,x,step): self.steps.append(step); return x*.99
    op=FDGGuidance(1,4); damping=Damping()
    schedule=base.build_sigma_schedule(32,.002,80.,7.,device=torch.device(device))
    z=gen.sample_batch(Net(.1),Net(.05),x,[0,1,2],schedule,op,frozenset(range(1,32)),damping)
    assert op.calls==63 and damping.steps==list(range(1,32))
    assert torch.isfinite(z).all()
    basis=c.EDM/'edm2-img512-s-uncond/basis_0-4.pt'
    treatment=gen.CubicPCDamping(str(basis),2.5,torch.device(device),16384,schedule,list(range(1,32)))
    assert treatment.selected==list(range(5)) and treatment.alpha==.08
    result=dict(passed=True,device=device,torch=torch.__version__,errors=errors,
                heun_guidance_calls=op.calls,damping_steps=damping.steps,
                ours=dict(r=5,z_max=2.5,alpha=treatment.alpha))
    suffix = '_'+os.environ['SLURM_JOB_ID'] if 'SLURM_JOB_ID' in os.environ else ''
    c.atomic_json(c.HERE/f'test_{device}{suffix}.json',result)
    print(json.dumps(result))

if __name__=='__main__': main()
