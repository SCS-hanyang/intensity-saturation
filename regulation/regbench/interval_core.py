"""Heun and official DiT iDDPM interval samplers from the evaluated runs."""

import torch
from . import edm_core as edm
from .cubic import CubicPCDamping
from .schedules import interval_schedule as schedule


class Runtime:
    def __init__(self, model, spec, device="cuda", load_cubic=True):
        self.model = model
        self.spec = spec
        self.device = torch.device(device)
        self.schedule = schedule(model)
        self.sigmas = torch.tensor(
            self.schedule["sigmas"], dtype=torch.float64, device=self.device
        )
        self.active = set(self.schedule["active_steps"])
        self.cubic = (
            CubicPCDamping(
                self.spec["basis"],
                2.0,
                self.device,
                16384,
                self.sigmas,
                self.schedule["active_steps"],
            )
            if load_cubic
            else None
        )
        if self.cubic is not None:
            assert self.cubic.U.shape[1] == 5 and list(self.cubic.selected) == list(
                range(5)
            )
        if model.startswith("edm2"):
            self.cond = edm.load_edm2_model(self.spec["cond"], self.device, "cond")
            self.uncond = edm.load_edm2_model(
                self.spec["uncond"], self.device, "uncond"
            )
            from training.encoders import StabilityVAEEncoder

            self.encoder = StabilityVAEEncoder(vae_name=self.spec["vae"])
            self.encoder.init(self.device)
        else:
            from diffusers import DiTPipeline

            self.pipe = DiTPipeline.from_pretrained(
                self.spec["model"], torch_dtype=torch.float16, local_files_only=True
            )
            self.pipe.transformer.to(self.device).eval().requires_grad_(False)
            self.pipe.vae.to(self.device).eval().requires_grad_(False)
            from diffusion import create_diffusion

            self.diffusion = create_diffusion("250")

    @torch.inference_mode()
    def sample(self, indices, ours=False, disable_cubic=False):
        noise = torch.stack(
            [
                torch.randn(
                    (4, 64, 64),
                    generator=torch.Generator().manual_seed(i),
                    dtype=torch.float32,
                )
                for i in indices
            ]
        )
        classes = torch.tensor([i // 50 for i in indices], device=self.device)
        if self.cubic is not None:
            self.cubic.reset_stats()
        self.trace = []
        if self.model.startswith("edm2"):
            x = noise.to(self.device, torch.float64) * self.sigmas[0]
            cl = edm.make_class_labels(self.cond, classes.tolist(), self.device)
            ul = edm.make_uncond_labels(self.uncond, len(indices), self.device)
            levels = torch.cat([self.sigmas, self.sigmas.new_zeros(1)])

            def denoise(v, s, active):
                dc = self.cond(v.float(), s, cl, force_fp32=False).double()
                if not active:
                    return dc
                du = self.uncond(v.float(), s, ul, force_fp32=False).double()
                return du + self.spec["weight"] * (dc - du)

            for step, (sig, nxt) in enumerate(zip(levels[:-1], levels[1:])):
                active = step in self.active
                if active and ours and not disable_cubic:
                    x = self.cubic(x, step)
                d = (x - denoise(x, sig, active)) / sig
                predicted = x + (nxt - sig) * d
                if step < 31:
                    dp = (predicted - denoise(predicted, nxt, active)) / nxt
                    x = x + (nxt - sig) * 0.5 * (d + dp)
                else:
                    x = predicted
                self.trace.append(
                    dict(
                        step=step,
                        cfg=active,
                        ours=bool(active and ours and not disable_cubic),
                    )
                )
        else:
            # Float32 ancestral state, FP16 transformer/VAE; learned variance retained.
            x = noise.to(self.device)
            generators = [
                torch.Generator(device=self.device).manual_seed(1000000000 + i)
                for i in indices
            ]
            null = torch.full_like(classes, 1000)
            for step, t in enumerate(range(self.diffusion.num_timesteps - 1, -1, -1)):
                active = step in self.active
                abar = float(self.diffusion.alphas_cumprod[t])
                if active and ours and not disable_cubic:
                    root = abar**0.5
                    x = (self.cubic(x.double() / root, step) * root).float()

                def model_fn(v, original_t):
                    if active:
                        out = self.pipe.transformer(
                            torch.cat([v, v]).half(),
                            timestep=torch.cat([original_t, original_t]),
                            class_labels=torch.cat([classes, null]),
                        ).sample.float()
                        dc, du = out.chunk(2)
                        guided = dc.clone()
                        # Official DiT forward_with_cfg: first 3 epsilon channels only.
                        guided[:, :3] = du[:, :3] + self.spec["weight"] * (
                            dc[:, :3] - du[:, :3]
                        )
                        return guided
                    return self.pipe.transformer(
                        v.half(), timestep=original_t, class_labels=classes
                    ).sample.float()

                ts = torch.full(
                    (len(indices),), t, device=self.device, dtype=torch.long
                )
                out = self.diffusion.p_mean_variance(
                    model_fn, x, ts, clip_denoised=False
                )
                eps = torch.stack(
                    [
                        torch.randn((4, 64, 64), generator=g, device=self.device)
                        for g in generators
                    ]
                )
                x = out["mean"] + (t != 0) * torch.exp(0.5 * out["log_variance"]) * eps
                self.trace.append(
                    dict(
                        step=step,
                        cfg=active,
                        ours=bool(active and ours and not disable_cubic),
                    )
                )
        assert torch.isfinite(x).all(), "Non-finite latents"
        return x

    @torch.inference_mode()
    def decode(self, x):
        if self.model.startswith("edm2"):
            return (
                torch.cat([self.encoder.decode(v.float()) for v in x.split(8)])
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
        out = []
        for v in x.split(8):
            y = self.pipe.vae.decode(
                (v / self.pipe.vae.config.scaling_factor).half()
            ).sample
            out.append(
                ((y / 2 + 0.5).clamp(0, 1).float() * 255)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
            )
        return torch.cat(out).numpy()
