#!/usr/bin/env python3
"""Guidance operators for the 50k metric comparison (EDM2 latent space).

Two interchangeable operators with one call signature, so the sampler in
``generate_50k_variants.py`` does not branch on which one it holds.

``CFGGuidance``
    Standard classifier-free guidance, in EDM2's own form.  ``generate_images.py``
    computes ``ref_Dx.lerp(Dx, guidance)`` with ``ref_Dx`` the unconditional
    prediction, which is ``D_u + w * (D_c - D_u)``.

``APGGuidance``
    Adaptive Projected Guidance, from Sadat et al., ICLR 2025, "Eliminating
    Oversaturation and Artifacts of High Guidance Scales in Diffusion Models".
    The complete update is the paper's section 4.6, in the operation order its
    section 4.7 specifies (momentum, norm rescaling, projection, parallel
    weighting, guided addition):

        dD     = D_c - D_u
        m      = dD + beta * m_prev
        m_bar  = m * min(1, r / ||m||)                      (skipped when r <= 0)
        m_par  = (<m_bar, D_c> / <D_c, D_c>) * D_c
        m_orth = m_bar - m_par
        D_apg  = D_c + (w - 1) * (m_orth + eta * m_par)

    Three details that are easy to get wrong, all fixed by the paper:

    * The buffer stores ``m`` *before* norm rescaling.  Section 4.6 writes the
      recursion as ``m_t = dD_t + beta * m_{t-1}``, not ``beta * m_bar_{t-1}``.
      Storing the rescaled vector gives a different algorithm.
    * Inner products and norms are per sample, over channel, height and width
      (section 4.7, last paragraph).
    * The projection runs in float64 (section 4.7, last paragraph).  The sampler
      already carries state in float64, so the returned prediction stays there.

    EDM2-S hyperparameters, from the paper's table in section 7.5:
    ``w = 4``, ``eta = 0``, ``r = 2.5``, ``beta = -0.75``.

Momentum cadence
----------------
EDM2's default sampler is second-order Heun, which evaluates the guided denoiser
twice per step, and the paper never says how the momentum recursion interacts
with that.  Its samplers with published step-level detail (DDIM, DPM++, PNDM,
UniPC, section 8.2) all evaluate once per step, so the ambiguity does not arise
there.

EDM2 implements guidance as a closure wrapping the network
(``generate_images.py``, ``def denoise(x, t)``), called once by the predictor and
once by the corrector.  A drop-in APG replacement therefore advances the buffer
on every denoiser call, which is what ``momentum_per="eval"`` does, and it is the
default here because it is what the paper's EDM2 rows most likely ran.

``momentum_per="step"`` advances once per Heun step: the corrector sees the same
``m_prev`` as the predictor and does not commit its own momentum.  That keeps
both evaluations of a step on a single vector field, which is what Heun's
second-order accuracy assumes, but it moves ``beta`` away from the condition it
was tuned under.  The choice is recorded in every run config.
"""

import torch

__all__ = ["CFGGuidance", "APGGuidance", "build_guidance"]

WORK_DTYPE = torch.float64


def _per_sample_shape(reference: torch.Tensor):
    """Broadcast shape for a per-sample scalar against ``reference``."""
    return [-1] + [1] * (reference.ndim - 1)


class CFGGuidance:
    """``D_u + w * (D_c - D_u)``, matching EDM2's ``lerp`` form."""

    kind = "cfg"

    def __init__(self, weight: float):
        self.weight = float(weight)
        # Stateless. Declared so the sampler can use one interface.
        self.momentum_per = None
        self.advance_on_corrector = True

    def reset(self) -> None:
        return None

    def config(self) -> dict:
        return {"kind": self.kind, "weight": self.weight}

    def stats(self) -> dict:
        return {}

    @torch.no_grad()
    def __call__(self, d_cond, d_uncond, advance: bool = True):
        d_cond = d_cond.to(WORK_DTYPE)
        d_uncond = d_uncond.to(WORK_DTYPE)
        return d_uncond + self.weight * (d_cond - d_uncond)


class APGGuidance:
    """Adaptive Projected Guidance. See the module docstring for the equations."""

    kind = "apg"

    def __init__(
        self,
        weight: float,
        eta: float = 0.0,
        radius: float = 2.5,
        beta: float = -0.75,
        momentum_per: str = "eval",
    ):
        if momentum_per not in ("eval", "step"):
            raise ValueError('momentum_per must be "eval" or "step"')
        self.weight = float(weight)
        self.eta = float(eta)
        self.radius = float(radius)
        self.beta = float(beta)
        self.momentum_per = momentum_per
        self.advance_on_corrector = momentum_per == "eval"
        self._momentum = None
        self.n_calls = 0
        self.n_advances = 0
        self.n_rescaled_samples = 0

    def reset(self) -> None:
        """Clear the buffer. Must be called once per trajectory (``m_0 = 0``).

        The counters are deliberately *not* cleared: they accumulate over the
        whole run so the config record shows how often the radius actually bound
        across 50,000 images, not just in the last batch.
        """
        self._momentum = None

    def config(self) -> dict:
        return {
            "kind": self.kind,
            "weight": self.weight,
            "eta": self.eta,
            "radius": self.radius,
            "beta": self.beta,
            "momentum_per": self.momentum_per,
            "momentum_stores": "pre-rescaling m_t, per paper section 4.6",
            "reduction": "per sample over channel, height, width",
            "projection_dtype": "float64",
        }

    def stats(self) -> dict:
        return {
            "guidance_calls": self.n_calls,
            "momentum_advances": self.n_advances,
            "rescaled_sample_calls": self.n_rescaled_samples,
        }

    @torch.no_grad()
    def __call__(self, d_cond, d_uncond, advance: bool = True):
        d_cond = d_cond.to(WORK_DTYPE)
        diff = d_cond - d_uncond.to(WORK_DTYPE)

        if self._momentum is None:
            self._momentum = torch.zeros_like(diff)
        elif self._momentum.shape != diff.shape:
            raise RuntimeError(
                "momentum buffer shape changed mid-trajectory; call reset() "
                "once per batch before sampling"
            )

        # Momentum. The buffer keeps the pre-rescaling vector.
        m = diff + self.beta * self._momentum
        if advance:
            self._momentum = m
            self.n_advances += 1
        self.n_calls += 1

        # Norm rescaling onto the radius-r sphere.
        m_bar = m
        if self.radius > 0.0:
            norm = m.reshape(m.shape[0], -1).norm(dim=1)
            hit = norm > self.radius
            scale = torch.ones_like(norm)
            scale[hit] = self.radius / norm[hit]
            self.n_rescaled_samples += int(hit.sum().item())
            m_bar = m * scale.reshape(_per_sample_shape(m))

        # Projection onto the conditional prediction.
        flat_bar = m_bar.reshape(m_bar.shape[0], -1)
        flat_cond = d_cond.reshape(d_cond.shape[0], -1)
        denom = (flat_cond * flat_cond).sum(dim=1)
        numer = (flat_bar * flat_cond).sum(dim=1)
        tiny = torch.finfo(WORK_DTYPE).tiny
        coef = torch.where(
            denom > 0, numer / denom.clamp_min(tiny), torch.zeros_like(denom)
        )
        m_par = coef.reshape(_per_sample_shape(d_cond)) * d_cond
        m_orth = m_bar - m_par

        update = m_orth + self.eta * m_par
        return d_cond + (self.weight - 1.0) * update


def build_guidance(kind: str, weight: float, **kwargs):
    """Construct a guidance operator by name.

    Unused APG keywords are ignored for ``kind="cfg"`` so the caller can pass one
    keyword set for both.
    """
    if kind == "cfg":
        return CFGGuidance(weight=weight)
    if kind == "apg":
        return APGGuidance(
            weight=weight,
            eta=kwargs.get("eta", 0.0),
            radius=kwargs.get("radius", 2.5),
            beta=kwargs.get("beta", -0.75),
            momentum_per=kwargs.get("momentum_per", "eval"),
        )
    raise ValueError(f'unknown guidance kind "{kind}"')
