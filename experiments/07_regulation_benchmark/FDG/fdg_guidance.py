"""FDG Algorithm 2, two Laplacian levels, parallel_weights=[1,1].

Weights are explicitly named low/high; Kornia pyramid order is high/low.
Guidance acts on denoised latents (x0), not RGB or epsilon predictions.
The optional projection is omitted because parallel + orthogonal = diff.
"""
import fdg_common  # adds isolated pinned Kornia to sys.path
import torch
import kornia
from kornia.geometry.transform import build_laplacian_pyramid, pyrup

class FDGGuidance:
    advance_on_corrector = True
    momentum_per = None
    kind = 'fdg'

    def __init__(self, low, high):
        self.low, self.high = float(low), float(high)
        self.calls = 0

    def reset(self):
        pass

    def config(self):
        return dict(kind=self.kind, low=self.low, high=self.high,
                    guidance_scale_high_to_low=[self.high,self.low],
                    prediction_space='x0 latent', levels=2, parallel_weights=[1.,1.],
                    transform='Kornia Laplacian pyramid', kornia=kornia.__version__,
                    border_type='reflect', align_corners=False,
                    guidance_dtype='float32', sampler_return_dtype='float64')

    def stats(self):
        return dict(guidance_calls=self.calls)

    @torch.no_grad()
    def __call__(self, d_cond, d_uncond, advance=True):
        pc = build_laplacian_pyramid(d_cond.float(), 2, border_type='reflect', align_corners=False)
        pu = build_laplacian_pyramid(d_uncond.float(), 2, border_type='reflect', align_corners=False)
        bands = [c + (s-1.)*(c-u) for c,u,s in zip(pc,pu,[self.high,self.low])]
        self.calls += 1
        return (pyrup(bands[1], border_type='reflect', align_corners=False)+bands[0]).double()
