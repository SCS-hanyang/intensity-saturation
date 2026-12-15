# Portions (ImageNet center cropping and EDM2 metric conventions) derived from
# NVIDIA EDM2, Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES.
# See vendor/edm2/LICENSE.txt (CC BY-NC-SA 4.0).
"""Metric kernels retained from the 50,000-image evaluations."""

from typing import Callable, Optional, Sequence, Tuple
import numpy as np
import PIL.Image
import torch

GRAYSCALE_WEIGHTS = (0.299, 0.587, 0.114)


def center_crop_imagenet(image_size: int, arr: np.ndarray) -> np.ndarray:
    """ADM center crop, copied from EDM2 ``dataset_tool.py`` (center-crop-dhariwal).

    This must match the preprocessing EDM2 used to build the ImageNet-512
    dataset, otherwise the real features sit in a different distribution than the
    generated ones.
    """
    pil_image = PIL.Image.fromarray(arr)
    while min(*pil_image.size) >= 2 * image_size:
        new_size = tuple(x // 2 for x in pil_image.size)
        assert len(new_size) == 2
        pil_image = pil_image.resize(new_size, resample=PIL.Image.Resampling.BOX)

    scale = image_size / min(*pil_image.size)
    new_size = tuple(round(x * scale) for x in pil_image.size)
    assert len(new_size) == 2
    pil_image = pil_image.resize(new_size, resample=PIL.Image.Resampling.BICUBIC)

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size]


class ImagePathDataset(torch.utils.data.Dataset):
    """Reads an explicit, ordered list of image files as uint8 HWC RGB."""

    def __init__(
        self,
        paths: Sequence[str],
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> np.ndarray:
        arr = np.array(PIL.Image.open(self.paths[i]).convert("RGB"))
        if self.transform is not None:
            arr = self.transform(arr)
        return np.ascontiguousarray(arr)


def make_loader(
    paths: Sequence[str],
    batch_size: int,
    num_workers: int,
    transform=None,
) -> torch.utils.data.DataLoader:
    return torch.utils.data.DataLoader(
        ImagePathDataset(paths, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=(2 if num_workers > 0 else None),
        drop_last=False,
    )


class FeatureAccumulator:
    """Streaming mu and sigma, in EDM2's exact form."""

    def __init__(self, dim: int, device: torch.device):
        self.cum_mu = torch.zeros(dim, dtype=torch.float64, device=device)
        self.cum_sigma = torch.zeros(dim, dim, dtype=torch.float64, device=device)
        self.n = 0

    def add(self, features: torch.Tensor) -> None:
        f = features.to(torch.float64)
        self.cum_mu += f.sum(0)
        self.cum_sigma += f.T @ f
        self.n += int(f.shape[0])

    def finalize(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.n < 2:
            raise ValueError("need at least two samples for a covariance")
        mu = self.cum_mu / self.n
        sigma = (self.cum_sigma - torch.outer(mu, mu) * self.n) / (self.n - 1)
        return mu.cpu().numpy(), sigma.cpu().numpy()


def kth_nn_radii(feats: torch.Tensor, k: int = 3, chunk: int = 1024) -> torch.Tensor:
    """Distance from each row to its k-th nearest neighbour, excluding itself."""
    n = feats.shape[0]
    if n <= k:
        raise ValueError(f"need more than k={k} samples, got {n}")
    sq = (feats * feats).sum(dim=1)
    radii = torch.empty(n, device=feats.device, dtype=feats.dtype)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        d2 = sq[a:b, None] + sq[None, :] - 2.0 * (feats[a:b] @ feats.T)
        d2.clamp_(min=0)
        # index 0 of the k+1 smallest is the row itself, at distance 0
        vals, _ = torch.topk(d2, k + 1, dim=1, largest=False)
        radii[a:b] = vals[:, k].sqrt()
    return radii


def fraction_covered(
    query: torch.Tensor,
    reference: torch.Tensor,
    reference_radii: torch.Tensor,
    chunk: int = 1024,
) -> float:
    """Fraction of ``query`` rows inside the k-NN ball of at least one reference row."""
    sq_r = (reference * reference).sum(dim=1)
    sq_q = (query * query).sum(dim=1)
    r2 = reference_radii**2
    hits = 0
    for a in range(0, query.shape[0], chunk):
        b = min(a + chunk, query.shape[0])
        d2 = sq_q[a:b, None] + sq_r[None, :] - 2.0 * (query[a:b] @ reference.T)
        d2.clamp_(min=0)
        hits += int((d2 <= r2[None, :]).any(dim=1).sum().item())
    return hits / float(query.shape[0])


def precision_recall(
    real: torch.Tensor, fake: torch.Tensor, k: int = 3, chunk: int = 1024
) -> Tuple[float, float]:
    """Kynkaanniemi et al. 2019 improved precision and recall."""
    real_radii = kth_nn_radii(real, k, chunk)
    fake_radii = kth_nn_radii(fake, k, chunk)
    precision = fraction_covered(fake, real, real_radii, chunk)
    recall = fraction_covered(real, fake, fake_radii, chunk)
    return precision, recall


def saturation_contrast(
    images_nhwc_uint8: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-image HSV saturation mean and RMS contrast, both on a [0, 1] scale."""
    x = images_nhwc_uint8.to(torch.float32) / 255.0
    max_c = x.amax(dim=-1)
    min_c = x.amin(dim=-1)
    saturation = torch.where(
        max_c > 0, (max_c - min_c) / max_c.clamp_min(1e-12), torch.zeros_like(max_c)
    )
    r, g, b = GRAYSCALE_WEIGHTS
    gray = r * x[..., 0] + g * x[..., 1] + b * x[..., 2]
    return (
        saturation.flatten(1).mean(dim=1),
        gray.flatten(1).std(dim=1, unbiased=False),
    )


import numpy as np
from scipy.linalg import sqrtm


def frechet_distance(mu_a, sigma_a, mu_b, sigma_b):
    # sqrtm's deprecated disp argument was removed in the installed SciPy.
    s = sqrtm(np.dot(sigma_a, sigma_b))
    return float(
        np.real(np.square(mu_a - mu_b).sum() + np.trace(sigma_a + sigma_b - 2 * s))
    )
