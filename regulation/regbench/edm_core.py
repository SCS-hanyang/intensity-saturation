"""EDM2 checkpoint loading and the original noise schedule."""

import os, pickle
from typing import Sequence, Optional
import torch


def build_sigma_schedule(
    num_steps, sigma_min, sigma_max, rho, round_fn=None, device="cpu"
) -> torch.Tensor:
    step_idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_idx / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    if round_fn is not None:
        t_steps = round_fn(t_steps)
    return torch.cat([t_steps, torch.zeros_like(t_steps[:1])])


def load_edm2_model(path: str, device: torch.device, name="model"):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model pickle not found: {path}")
    print(f"  loading {name}: {os.path.basename(path)} ...")
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except (ImportError, ModuleNotFoundError) as e:
        raise RuntimeError(
            f"Cannot unpickle {path}. EDM2 pickles store classes from "
            f"`training.networks_edm2` / `torch_utils`; run from the NVlabs/edm2 "
            f"repo root or put it on PYTHONPATH.\nOriginal error: {e}"
        )
    if isinstance(data, dict):
        for key in ("ema", "net", "model"):
            if key in data:
                net = data[key]
                break
        else:
            raise KeyError(f"No model in pickle. Keys = {list(data.keys())}")
    else:
        net = data
    net = net.to(device).eval().requires_grad_(False)
    print(
        f"    img_resolution={net.img_resolution}  img_channels={net.img_channels}  "
        f"label_dim={getattr(net, 'label_dim', 0)}  (EDM2 latent)"
    )
    return net


def make_class_labels(net, class_indices: Sequence[int], device: torch.device):
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim == 0:
        return None
    idx = torch.as_tensor(list(class_indices), device=device, dtype=torch.long)
    if int(idx.min()) < 0 or int(idx.max()) >= label_dim:
        raise ValueError(
            f"class index out of range for label_dim={label_dim}: "
            f"[{int(idx.min())}, {int(idx.max())}]"
        )
    labels = torch.zeros(idx.numel(), label_dim, device=device, dtype=torch.float32)
    labels[torch.arange(idx.numel(), device=device), idx] = 1.0
    return labels


def make_uncond_labels(net, batch: int, device: torch.device):
    label_dim = int(getattr(net, "label_dim", 0))
    if label_dim == 0:
        return None
    return torch.zeros(batch, label_dim, device=device, dtype=torch.float32)


def make_initial_noise(
    seeds: Sequence[int], shape: Sequence[int], device: torch.device
) -> torch.Tensor:
    """Per-seed CPU float32 draw promoted to float64.

    Matches ``prevent_local_collapse_edm2.make_initial_noise`` and the original
    generator, so a seed here means the same noise as in the earlier experiments.
    """
    out = torch.empty((len(seeds), *shape), device=device, dtype=torch.float64)
    for row, seed in enumerate(seeds):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        out[row] = torch.randn(tuple(shape), generator=generator).to(
            device=device, dtype=torch.float64
        )
    return out


@torch.no_grad()
def sample_batch(
    cond_net,
    uncond_net,
    noise: torch.Tensor,
    class_indices: Sequence[int],
    schedule: torch.Tensor,
    guidance,
    active_steps: frozenset,
    contraction: object = None,
    dt_percentile: Optional[float] = None,
    force_fp32: bool = False,
) -> torch.Tensor:
    """One deterministic Heun trajectory per row. Returns final latents."""
    batch = noise.shape[0]
    device = noise.device
    cond_labels = make_class_labels(cond_net, class_indices, device)
    uncond_labels = make_uncond_labels(uncond_net, batch, device)
    guidance.reset()

    def guided(x: torch.Tensor, sigma: torch.Tensor, advance: bool) -> torch.Tensor:
        x32 = x.to(torch.float32)
        d_cond = cond_net(x32, sigma, cond_labels, force_fp32=force_fp32)
        d_uncond = uncond_net(x32, sigma, uncond_labels, force_fp32=force_fp32)
        return guidance(d_cond, d_uncond, advance=advance)

    x = noise * schedule[0]
    num_steps = len(schedule) - 1

    for step in range(num_steps):
        sigma_cur, sigma_next = schedule[step], schedule[step + 1]
        active = step in active_steps

        if active and contraction is not None:
            x = contraction(x, step)

        denoised = guided(x, sigma_cur, advance=True)
        d_cur = (x - denoised) / sigma_cur
        predicted = x + (sigma_next - sigma_cur) * d_cur

        if step < num_steps - 1:
            denoised_next = guided(
                predicted, sigma_next, advance=guidance.advance_on_corrector
            )
            d_prime = (predicted - denoised_next) / sigma_next
            x = x + (sigma_next - sigma_cur) * 0.5 * (d_cur + d_prime)
        else:
            x = predicted

    return x
