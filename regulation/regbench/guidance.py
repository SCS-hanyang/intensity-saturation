"""CFG and APG with per-evaluation momentum (the paper configuration)."""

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
