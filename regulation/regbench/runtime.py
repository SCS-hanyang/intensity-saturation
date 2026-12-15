"""Model adapters for the four guidance methods and their regulated counterparts."""

import torch
from . import edm_core as edm
from .cubic import CubicPCDamping
from .guidance import build_guidance
from .cfgpp_core import edm_update, ddim_update


class Runtime:
    def __init__(self, case, spec, device="cuda"):
        self.case, self.spec, self.device = case, spec, torch.device(device)
        self.is_dit = case["model"] == "dit-xl2"
        self.cubic = None
        self.interval = None
        if case["guidance"] == "interval":
            from .interval_core import Runtime as IntervalRuntime

            self.interval = IntervalRuntime(
                case["model"],
                dict(spec, weight=case["weight"]),
                device,
                load_cubic=case["variant"] == "ours",
            )
            return
        if self.is_dit:
            from . import dit_core as dit

            self.dit = dit
            self.pipe = dit.load_pipeline(spec["model"], self.device)
            self.sigmas = dit.effective_sigmas(
                self.pipe, case["steps"], self.device
            ).double()
            if case["variant"] == "ours":
                if case["guidance"] == "cfgpp":
                    self.cubic = CubicPCDamping(
                        spec["basis"],
                        2.0,
                        self.device,
                        16384,
                        self.sigmas,
                        list(range(1, case["steps"])),
                    )
                else:
                    self.cubic = dit.CubicDamping(
                        spec["basis"], 2.0, self.sigmas, self.device
                    )
        else:
            self.cond = edm.load_edm2_model(spec["cond"], self.device, "conditional")
            self.uncond = edm.load_edm2_model(
                spec["uncond"], self.device, "unconditional"
            )
            self.sigmas = edm.build_sigma_schedule(
                32, 0.002, 80.0, 7.0, device=self.device
            )
            from training.encoders import StabilityVAEEncoder

            self.encoder = StabilityVAEEncoder(vae_name=spec["vae"])
            self.encoder.init(self.device)
            if case["variant"] == "ours":
                self.cubic = CubicPCDamping(
                    spec["basis"],
                    2.0,
                    self.device,
                    16384,
                    self.sigmas,
                    list(range(1, 32)),
                )

    @torch.inference_mode()
    def sample(self, indices):
        c = self.case
        if self.interval is not None:
            return self.interval.sample(indices, ours=c["variant"] == "ours")
        if c["guidance"] in ("cfg", "apg"):
            if self.is_dit:
                return self.dit.sample_latents(
                    self.pipe,
                    indices,
                    [i // 50 for i in indices],
                    num_steps=c["steps"],
                    guidance_kind=c["guidance"],
                    guidance_weight=c["weight"],
                    apg_eta=0.0,
                    apg_radius=2.5,
                    apg_beta=-0.75,
                    cubic=self.cubic,
                )
            guidance = build_guidance(
                c["guidance"],
                c["weight"],
                eta=0.0,
                radius=2.5,
                beta=-0.75,
                momentum_per="eval",
            )
            noise = edm.make_initial_noise(indices, (4, 64, 64), self.device)
            return edm.sample_batch(
                self.cond,
                self.uncond,
                noise,
                [i // 50 for i in indices],
                self.sigmas,
                guidance,
                frozenset(range(1, 32)),
                contraction=self.cubic,
            )
        # CFG++ uses unconditional renoising, unlike CFG.
        noise = torch.stack(
            [
                torch.randn(
                    (4, 64, 64),
                    generator=torch.Generator(device="cpu").manual_seed(i),
                    dtype=torch.float32,
                )
                for i in indices
            ]
        )
        if self.is_dit:
            p, s = self.pipe, self.pipe.scheduler
            s.set_timesteps(c["steps"], device=self.device)
            x = noise.to(self.device, p.transformer.dtype)
            labels = torch.tensor([i // 50 for i in indices], device=self.device)
            labels = torch.cat([labels, torch.full_like(labels, 1000)])
            for step, t in enumerate(s.timesteps):
                if self.cubic is not None and step > 0:
                    root = s.alphas_cumprod[int(t)].to(self.device).double().sqrt()
                    x = (self.cubic(x.double() / root, step) * root).to(x.dtype)
                v = s.scale_model_input(x, t)
                out = p.transformer(
                    torch.cat([v, v]),
                    timestep=t.expand(2 * len(indices)),
                    class_labels=labels,
                ).sample
                ec, eu = out[:, :4].chunk(2)
                x = ddim_update(s, x, ec, eu, t, guidance=c["coefficient"])
        else:
            x = noise.to(self.device, torch.float64) * self.sigmas[0]
            cl = edm.make_class_labels(
                self.cond, [i // 50 for i in indices], self.device
            )
            ul = edm.make_uncond_labels(self.uncond, len(indices), self.device)
            for step, (sig, nxt) in enumerate(zip(self.sigmas[:-1], self.sigmas[1:])):
                if self.cubic is not None:
                    x = self.cubic(x, step)
                v = x.float()
                dc = self.cond(v, sig, cl, force_fp32=False)
                du = self.uncond(v, sig, ul, force_fp32=False)
                x = edm_update(x, dc, du, sig, nxt, guidance=c["coefficient"])
        if not torch.isfinite(x).all():
            raise RuntimeError("Non-finite generated latents.")
        return x

    @torch.inference_mode()
    def decode(self, x):
        if self.interval is not None:
            return self.interval.decode(x)
        if self.is_dit:
            out = self.dit.decode(self.pipe, x, batch_size=8)
            return (
                (out * 255)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .numpy()
            )
        return (
            torch.cat([self.encoder.decode(v.float()) for v in x.split(8)])
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
