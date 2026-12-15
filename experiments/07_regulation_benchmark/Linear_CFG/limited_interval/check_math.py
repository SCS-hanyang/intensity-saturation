"""CPU checks against upstream iDDPM and window-normalized cubic operator."""
import sys
from unittest.mock import patch
import torch
from experiment import HERE, SPECS, schedule
from runtime import edm
sys.path.insert(0,str(HERE/'vendor'))
from diffusion import create_diffusion

def main():
    torch.manual_seed(20260924)
    diffusion=create_diffusion('250')
    x=torch.randn(2,4,3,3);noise=torch.randn_like(x)
    def model(v,t):
        return torch.cat([v*.1,torch.ones_like(v)*.2],dim=1)
    for step in [249,175,40,0]:
        t=torch.full((2,),step,dtype=torch.long)
        out=diffusion.p_mean_variance(model,x,t,clip_denoised=False)
        actual=out['mean']+(step!=0)*torch.exp(.5*out['log_variance'])*noise
        with patch('torch.randn_like',return_value=noise):
            reference=diffusion.p_sample(model,x,t,clip_denoised=False)['sample']
        assert torch.equal(actual,reference),step
    for model,spec in SPECS.items():
        s=schedule(model)
        if model.startswith('edm2'):assert s['active_steps']==list(range(13,20))
        cubic=edm.CubicPCDamping(spec['basis'],2.,torch.device('cpu'),16384,
                               torch.tensor(s['sigmas'],dtype=torch.float64),s['active_steps'])
        assert cubic.selected==list(range(5))
        total=(cubic.weights*cubic.reference_scale_sq/cubic.scale_sq).sum(0)
        assert torch.allclose(total,torch.ones_like(total),atol=1e-12)
        x=torch.randn(2,4,64,64,dtype=torch.float64)
        assert torch.equal(x,cubic(x,0))
        step=s['active_steps'][0];before=(x.flatten(1)-cubic.mean)@cubic.U
        y=cubic(x,step);after=(y.flatten(1)-cubic.mean)@cubic.U
        assert torch.all(after.abs()<=before.abs()+1e-8)
        assert torch.all(before*after>=0)
    print('PASS: official iDDPM stochastic update, EDM boundaries, top-5 basis, active-window normalization, inactive identity, sign-preserving damping')

if __name__=='__main__':main()
