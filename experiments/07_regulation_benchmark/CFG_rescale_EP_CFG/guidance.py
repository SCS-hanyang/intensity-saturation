"""Per-image x0-space CFG-rescale and robust squared-energy EP-CFG."""
import torch

class Guidance:
    advance_on_corrector=True
    momentum_per=None

    def __init__(self,task):
        self.task=task;self.calls=0;self.fallbacks=0

    def reset(self): pass
    def config(self):
        return dict(**self.task,prediction_space='x0 latent',reduction='per sample C,H,W',
                    energy='sum of squared coefficients between own 45th/55th squared-value percentiles',
                    quantile_interpolation='linear',cfg_std_dtype='float64',energy_quantile_dtype='float32',
                    energy_sum_dtype='float64',return_dtype='float64',
                    std_correction=1,stability_eps=1e-12,zero_denominator='identity scale fallback')
    def stats(self): return dict(calls=self.calls,zero_denominator_fallbacks=self.fallbacks)

    @staticmethod
    def energy(x,low,high):
        square=x.float().flatten(1).square()
        bounds=torch.quantile(square,torch.tensor([low/100,high/100],device=x.device),dim=1,interpolation='linear')
        mask=(square>=bounds[0,:,None]) & (square<=bounds[1,:,None])
        return (square*mask).sum(1,dtype=torch.float64)

    @torch.no_grad()
    def __call__(self,conditional,unconditional,advance=True):
        # CFG baseline matches the established float64 CFG operator.
        c,u=conditional.double(),unconditional.double()
        guided=u+self.task['weight']*(c-u)
        self.calls+=1
        kind=self.task['kind']
        if kind=='cfg': return guided
        if kind=='rescale':
            std_c=c.std((1,2,3),keepdim=True,correction=1)
            std_g=guided.std((1,2,3),keepdim=True,correction=1)
            valid=std_g>1e-12
            ratio=torch.where(valid,std_c/std_g.clamp_min(1e-12),torch.ones_like(std_g))
            self.fallbacks+=int((~valid).sum())
            return guided*((1-self.task['phi'])+self.task['phi']*ratio)
        if kind=='epcfg':
            values=self.energy(torch.cat([c,guided]),self.task['low'],self.task['high'])
            ec,eg=values.chunk(2);valid=eg>1e-12
            ratio=torch.where(valid,(ec/eg.clamp_min(1e-12)).sqrt(),torch.ones_like(eg))
            self.fallbacks+=int((~valid).sum())
            return guided*ratio[:,None,None,None]
        raise ValueError(kind)
