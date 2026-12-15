"""CFG++ updates in VE and VP/DDIM coordinates."""

import torch


def edm_update(x, dc, du, sigma, sigma_next, guidance=0.6):
    """VE-coordinate deterministic DDIM: guided x0, unconditional renoising."""
    du = du.to(x.dtype)
    dc = dc.to(x.dtype)
    return du + guidance * (dc - du) + (sigma_next / sigma) * (x - du)


def ddim_update(scheduler, x, ec, eu, timestep, guidance=0.6):
    e = (eu + guidance * (ec - eu)).to(x.dtype)
    prev = (
        int(timestep)
        - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    )
    ap = scheduler.alphas_cumprod[prev] if prev >= 0 else scheduler.final_alpha_cumprod
    # DDIMScheduler performs x0 prediction with exactly the source configuration.
    # eta=0; substitute only the renoising epsilon, never the x0 estimate.
    base = scheduler.step(e, timestep, x, eta=0.0).prev_sample
    return (base + (1 - ap.to(x.device)).sqrt() * (eu.to(x.dtype) - e)).to(x.dtype)
