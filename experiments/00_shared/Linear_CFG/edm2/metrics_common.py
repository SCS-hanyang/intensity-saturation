#!/usr/bin/env python3
"""Shared metric machinery for the 50k comparison.

FID reproduces EDM2's ``calculate_metrics.py`` exactly, because the reference
statistics we compare against (``dataset-refs/img512.pkl``) were produced by it:
the same InceptionV3 pickle, the same 2048-d ``return_features=True`` output, the
same mu and sigma accumulation, and the same Frechet formula.  Deviating on any
of those makes the number incomparable to the reference.

Precision and Recall follow Kynkaanniemi et al. 2019, k-nearest-neighbour
manifold estimation with k = 3, on the same InceptionV3 features.  The APG paper
reports these through the ADM evaluation suite at 10,000 images; ours are
computed here at 50,000 against a class-matched real subset, so they are
comparable within this experiment and not against the paper's table.

Saturation and Contrast follow the APG paper's section 6.2: saturation is the
mean of the HSV saturation channel, contrast is RMS contrast, the standard
deviation of grayscale pixel values, both averaged over images.  The paper does
not name a grayscale formula, so BT.601 luma is used and recorded.
"""

import pickle
import warnings
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import PIL.Image
import scipy.linalg
import torch

import dnnlib

INCEPTION_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/"
    "files/metrics/inception-2015-12-05.pkl"
)
IMG512_REF_URL = "https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl"
GRAYSCALE_WEIGHTS = (0.299, 0.587, 0.114)  # BT.601 luma


# ---------------------------------------------------------------------------
# Feature detector
# ---------------------------------------------------------------------------

class InceptionV3Detector:
    """The StyleGAN3 InceptionV3 pickle, as EDM2 uses it for FID."""

    feature_dim = 2048

    def __init__(self, verbose: bool = True):
        with dnnlib.util.open_url(INCEPTION_URL, verbose=verbose) as handle:
            self.model = pickle.load(handle)

    @torch.no_grad()
    def __call__(self, images_nchw_uint8: torch.Tensor) -> torch.Tensor:
        """``images_nchw_uint8``: NCHW, uint8, 3 channels. Returns (N, 2048) float32."""
        return self.model.to(images_nchw_uint8.device)(
            images_nchw_uint8, return_features=True
        )

    @torch.no_grad()
    def probabilities(self, images_nchw_uint8: torch.Tensor) -> torch.Tensor:
        """Return the 1008-way probabilities used by the official StyleGAN IS."""
        return self.model.to(images_nchw_uint8.device)(
            images_nchw_uint8, no_output_bias=True
        )


class DINOv2Detector:
    """EDM2's FD-DINOv2 detector: DINOv2 ViT-L/14 CLS embedding."""

    feature_dim = 1024

    def __init__(self, resize_mode: str = "torch"):
        self.resize_mode = resize_mode
        warnings.filterwarnings("ignore", "xFormers is not available")
        torch.hub.set_dir(dnnlib.make_cache_dir_path("torch_hub"))
        self.model = torch.hub.load(
            "facebookresearch/dinov2:main",
            "dinov2_vitl14",
            trust_repo=True,
            verbose=False,
            skip_validation=True,
        )
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, images_nchw_uint8: torch.Tensor) -> torch.Tensor:
        if self.resize_mode == "pil":
            device = images_nchw_uint8.device
            x = images_nchw_uint8.to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            x = np.stack(
                [
                    np.uint8(
                        PIL.Image.fromarray(xx, "RGB").resize(
                            (224, 224), PIL.Image.Resampling.BICUBIC
                        )
                    )
                    for xx in x
                ]
            )
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
        elif self.resize_mode == "torch":
            x = torch.nn.functional.interpolate(
                images_nchw_uint8.to(torch.float32),
                size=(224, 224),
                mode="bicubic",
                antialias=True,
            )
        else:
            raise ValueError(f"invalid resize mode: {self.resize_mode}")

        x = x.to(torch.float32) / 255.0
        mean = torch.as_tensor(
            [0.485, 0.456, 0.406], dtype=x.dtype, device=x.device
        ).reshape(1, -1, 1, 1)
        std = torch.as_tensor(
            [0.229, 0.224, 0.225], dtype=x.dtype, device=x.device
        ).reshape(1, -1, 1, 1)
        return self.model.to(x.device)((x - mean) / std)


# ---------------------------------------------------------------------------
# Image reading
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# FID
# ---------------------------------------------------------------------------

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


def load_reference_stats(path_or_url: str, verbose: bool = True) -> dict:
    with dnnlib.util.open_url(path_or_url, verbose=verbose) as handle:
        if path_or_url.lower().endswith(".npz"):
            return {"fid": dict(np.load(handle))}
        return pickle.load(handle)


def frechet_distance(
    mu_a: np.ndarray, sigma_a: np.ndarray, mu_b: np.ndarray, sigma_b: np.ndarray
) -> float:
    """Same expression as EDM2 ``calculate_metrics_from_stats``."""
    m = np.square(mu_a - mu_b).sum()
    s, _ = scipy.linalg.sqrtm(np.dot(sigma_a, sigma_b), disp=False)
    return float(np.real(m + np.trace(sigma_a + sigma_b - s * 2)))


# ---------------------------------------------------------------------------
# Precision and Recall
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Saturation and Contrast (APG section 6.2)
# ---------------------------------------------------------------------------

def saturation_contrast(images_nhwc_uint8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
