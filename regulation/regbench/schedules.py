"""Match the original nearest-boundary interval selection."""

SPECS = {
    "edm2-s": {"bounds": [0.6, 5.0]},
    "edm2-xxl": {"bounds": [0.6, 5.0]},
    "dit-xl2": {"bounds": [0.45, 1.23]},
}


def interval_schedule(model):
    import numpy as np

    if model.startswith("edm2"):
        sigmas = (
            80 ** (1 / 7) + np.arange(32) / 31 * (0.002 ** (1 / 7) - 80 ** (1 / 7))
        ) ** 7
        timesteps = None
    else:
        from diffusion import create_diffusion

        diffusion = create_diffusion("250")
        sigmas = np.sqrt((1 - diffusion.alphas_cumprod) / diffusion.alphas_cumprod)[
            ::-1
        ]
        timesteps = list(reversed(diffusion.timestep_map))
    lo, hi = SPECS[model]["bounds"]
    start = int(np.abs(sigmas - hi).argmin())
    stop = int(np.abs(sigmas - lo).argmin())
    assert 0 < start < stop < len(sigmas)
    return dict(
        sigmas=sigmas.tolist(),
        timesteps=timesteps,
        active_steps=list(range(start, stop)),
        sigma_hi=float(sigmas[start]),
        sigma_lo=float(sigmas[stop]),
        boundary_policy="nearest actual schedule boundary; entering indices start <= i < stop",
    )
