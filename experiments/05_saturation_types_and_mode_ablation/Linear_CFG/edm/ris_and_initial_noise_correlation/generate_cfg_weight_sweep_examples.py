#!/usr/bin/env python3
"""Generate a 20-class, six-weight CFG sweep from RIS-transition seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/generate_cfg_weight_sweep_examples.py').parent
EDM_ROOT = SCRIPT_DIR.parents[0]
if str(EDM_ROOT) not in sys.path:
    sys.path.insert(0, str(EDM_ROOT))

DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
DEFAULT_RAW_ROOT = SCRIPT_DIR / "results" / "cfg_ris_mask_prediction" / "raw"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "results" / "cfg_weight_sweep_examples"
DEFAULT_COND_MODEL = EDM_ROOT / "pretrained" / "edm-imagenet-64x64-cond-adm.pkl"
DEFAULT_UNCOND_MODEL = EDM_ROOT / "pretrained" / "network-snapshot-048000.pkl"
WEIGHTS = (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
IMAGE_SHAPE = (3, 64, 64)
N_PIXELS = 64 * 64


def torch_load(path: Path, *, mmap: bool = False) -> Any:
    kwargs: dict[str, Any] = {"map_location": "cpu", "weights_only": False}
    if mmap:
        kwargs["mmap"] = True
    return torch.load(path, **kwargs)


def load_mean(path: Path) -> torch.Tensor:
    value = torch_load(path)
    if isinstance(value, dict):
        tensors = [item for item in value.values() if isinstance(item, torch.Tensor)]
        if len(tensors) != 1:
            raise TypeError(f"cannot identify mean tensor in {path}")
        value = tensors[0]
    mean = torch.as_tensor(value, dtype=torch.float64).reshape(-1)
    if mean.numel() != int(np.prod(IMAGE_SHAPE)):
        raise ValueError(f"unexpected mean shape in {path}: {tuple(mean.shape)}")
    return mean


def ris_count(images: np.ndarray, threshold: float) -> np.ndarray:
    mask = np.all(np.abs(images) > float(threshold), axis=1)
    return mask.sum(axis=(1, 2), dtype=np.int64)


def select_transition_samples(
    raw_root: Path,
    n_examples: int,
    threshold: float,
    minimum_w2_coverage: float,
) -> list[dict[str, Any]]:
    """Select one strongest transition seed per class, then rank across classes."""
    minimum_pixels = math.ceil(float(minimum_w2_coverage) * N_PIXELS)
    per_class: list[dict[str, Any]] = []
    for path in sorted(raw_root.glob("class_*.npz")):
        with np.load(path) as source:
            weights = source["weights"].astype(np.float64)
            thresholds = source["ris_thresholds"].astype(np.float64)
            if not np.any(np.isclose(weights, 2.0)):
                continue
            w1_index = int(np.flatnonzero(np.isclose(weights, 1.0))[0])
            w2_index = int(np.flatnonzero(np.isclose(weights, 2.0))[0])
            threshold_index = int(
                np.flatnonzero(np.isclose(thresholds, threshold))[0]
            )
            actual = source["actual_count"]
            candidates = np.flatnonzero(
                (actual[w1_index, threshold_index] == 0)
                & (actual[w2_index, threshold_index] >= minimum_pixels)
            )
            if len(candidates) == 0:
                continue
            w2_counts = actual[w2_index, threshold_index, candidates]
            row_index = int(candidates[int(np.argmax(w2_counts))])
            per_class.append(
                {
                    "class_idx": int(source["class_idx"]),
                    "row_index": row_index,
                    "seed": int(source["seeds"][row_index]),
                    "w1_ris_pixels_stored": int(
                        actual[w1_index, threshold_index, row_index]
                    ),
                    "w2_ris_pixels_stored": int(
                        actual[w2_index, threshold_index, row_index]
                    ),
                    "n_transition_candidates_in_class": int(len(candidates)),
                }
            )
    per_class.sort(
        key=lambda row: (-row["w2_ris_pixels_stored"], row["class_idx"])
    )
    selected = per_class[:n_examples]
    if len(selected) != n_examples:
        raise ValueError(
            f"requested {n_examples} distinct classes and found {len(selected)}"
        )
    if len({row["class_idx"] for row in selected}) != n_examples:
        raise AssertionError("selected classes must be distinct")
    return selected


def mean_direction_metadata(
    selected: list[dict[str, Any]], data_root: Path
) -> None:
    """Classify the sign-invariant top-PC mean component by brightness slope."""
    unconditional_mean = load_mean(data_root / "uncond" / "mean.pt")
    for row in selected:
        class_idx = int(row["class_idx"])
        class_root = data_root / f"class_{class_idx}"
        conditional_mean = load_mean(class_root / "mean.pt")
        covariance = torch_load(class_root / "covariance.pt", mmap=True)
        if not isinstance(covariance, (tuple, list)) or len(covariance) < 2:
            raise TypeError(f"unsupported covariance payload for class {class_idx}")
        top_eigenvector = torch.as_tensor(covariance[0])[:, 0].to(torch.float64)
        delta_mean = conditional_mean - unconditional_mean
        coefficient = float(torch.dot(top_eigenvector, delta_mean))
        invariant_component = coefficient * top_eigenvector
        channel_slopes = invariant_component.reshape(IMAGE_SHAPE).mean(dim=(1, 2))
        brightness_slope = float(invariant_component.mean())
        row.update(
            {
                "top_pc_mean_coefficient_a": coefficient,
                "mean_brightness_slope_of_a_u1": brightness_slope,
                "red_slope_of_a_u1": float(channel_slopes[0]),
                "green_slope_of_a_u1": float(channel_slopes[1]),
                "blue_slope_of_a_u1": float(channel_slopes[2]),
                "top_pc_direction": "black" if brightness_slope < 0 else "white",
            }
        )
        del covariance


def load_edm_model(path: Path, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError(path)
    print(f"[model] loading {path}", flush=True)
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if isinstance(payload, dict):
        for key in ("ema", "net", "model"):
            if key in payload:
                network = payload[key]
                break
        else:
            raise KeyError(f"model object missing in {path}")
    else:
        network = payload
    return network.to(device).eval().requires_grad_(False)


def build_sigma_schedule(
    network,
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    schedule = (
        sigma_max ** (1 / rho)
        + step_indices / (num_steps - 1)
        * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    if hasattr(network, "round_sigma"):
        schedule = network.round_sigma(schedule)
    return torch.cat((schedule, torch.zeros_like(schedule[:1])))


def make_initial_noise(
    seeds: Sequence[int], device: torch.device
) -> torch.Tensor:
    noise = torch.empty(
        (len(seeds), *IMAGE_SHAPE), dtype=torch.float64, device=device
    )
    for index, seed in enumerate(seeds):
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        noise[index] = torch.randn(IMAGE_SHAPE, generator=generator).to(
            device=device, dtype=torch.float64
        )
    return noise


def make_labels(
    network, class_indices: Sequence[int], device: torch.device
) -> torch.Tensor | None:
    label_dim = int(getattr(network, "label_dim", 0))
    if label_dim == 0:
        return None
    labels = torch.zeros(
        len(class_indices), label_dim, dtype=torch.float32, device=device
    )
    rows = torch.arange(len(class_indices), device=device)
    columns = torch.as_tensor(class_indices, dtype=torch.long, device=device)
    labels[rows, columns] = 1.0
    return labels


@torch.inference_mode()
def guided_denoise(
    conditional_network,
    unconditional_network,
    images: torch.Tensor,
    sigma: torch.Tensor,
    labels: torch.Tensor | None,
    weight: float,
    guidance_sigma_min: float | None,
) -> torch.Tensor:
    effective_weight = float(weight)
    if guidance_sigma_min is not None and float(sigma) < guidance_sigma_min:
        effective_weight = 1.0
    images32 = images.to(torch.float32)
    if effective_weight == 1.0:
        return conditional_network(images32, sigma, labels).to(torch.float64)
    conditional = conditional_network(images32, sigma, labels).to(torch.float64)
    unconditional = unconditional_network(images32, sigma, None).to(torch.float64)
    return unconditional + effective_weight * (conditional - unconditional)


@torch.inference_mode()
def sample_cfg(
    conditional_network,
    unconditional_network,
    initial_noise: torch.Tensor,
    labels: torch.Tensor | None,
    schedule: torch.Tensor,
    weight: float,
    guidance_sigma_min: float | None,
) -> torch.Tensor:
    current = initial_noise * schedule[0]
    num_steps = len(schedule) - 1
    for step in range(num_steps):
        sigma_current = schedule[step]
        sigma_next = schedule[step + 1]
        denoised_current = guided_denoise(
            conditional_network,
            unconditional_network,
            current,
            sigma_current,
            labels,
            weight,
            guidance_sigma_min,
        )
        derivative_current = (current - denoised_current) / sigma_current
        proposed = current + (sigma_next - sigma_current) * derivative_current
        if step < num_steps - 1:
            denoised_next = guided_denoise(
                conditional_network,
                unconditional_network,
                proposed,
                sigma_next,
                labels,
                weight,
                guidance_sigma_min,
            )
            derivative_next = (proposed - denoised_next) / sigma_next
            current = current + (sigma_next - sigma_current) * 0.5 * (
                derivative_current + derivative_next
            )
        else:
            current = proposed
    return current


def load_stored_weight_images(
    selected: list[dict[str, Any]],
    data_root: Path,
    weight: float,
) -> np.ndarray:
    images: list[np.ndarray] = []
    for row in selected:
        path = (
            data_root
            / f"class_{row['class_idx']}"
            / "cfg_samples"
            / "cfg"
            / f"w{weight:g}"
            / "final.npy"
        )
        images.append(
            np.asarray(
                np.load(path, mmap_mode="r")[int(row["row_index"])],
                dtype=np.float32,
            )
        )
    return np.stack(images, axis=0)


def make_figure(
    selected: list[dict[str, Any]],
    images: np.ndarray,
    coverage: np.ndarray,
    output_path: Path,
    threshold: float,
    minimum_w2_coverage: float,
    guidance_sigma_min: float | None,
) -> None:
    n_rows = len(selected)
    n_columns = len(WEIGHTS)
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(12.5, 33.5),
        gridspec_kw={"wspace": 0.025, "hspace": 0.075},
    )
    for column, weight in enumerate(WEIGHTS):
        axes[0, column].set_title(f"CFG weight = {weight:g}", fontsize=12, weight="bold")
    for row_index, row in enumerate(selected):
        for column in range(n_columns):
            axis = axes[row_index, column]
            display = np.clip(
                (images[row_index, column].transpose(1, 2, 0) + 1.0) / 2.0,
                0.0,
                1.0,
            )
            axis.imshow(display, interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            axis.text(
                0.98,
                0.03,
                f"RIS {coverage[row_index, column] * 100:.1f}%",
                transform=axis.transAxes,
                ha="right",
                va="bottom",
                fontsize=7,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.62, "pad": 1.6, "edgecolor": "none"},
            )
            if coverage[row_index, column] >= minimum_w2_coverage:
                axis.add_patch(
                    Rectangle(
                        (0, 0),
                        1,
                        1,
                        transform=axis.transAxes,
                        fill=False,
                        edgecolor="#e32636",
                        linewidth=2.0,
                    )
                )
            if column == 0:
                direction = str(row["top_pc_direction"])
                axis.set_ylabel(
                    f"class {row['class_idx']} | seed {row['seed']}\n"
                    f"a*u1: {direction}",
                    fontsize=8.5,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=67,
                )
    schedule_label = (
        "CFG at every sigma"
        if guidance_sigma_min is None
        else f"Sigma-gated CFG: requested weight at sigma >= {guidance_sigma_min:g}; "
        f"conditional w=1 at sigma < {guidance_sigma_min:g}"
    )
    figure.suptitle(
        "Same-seed nonlinear EDM CFG sweep for RIS-transition samples\n"
        f"{schedule_label}\n"
        f"Source full-CFG selection: 20 classes; w1 RIS=0; w2 RIS coverage >= "
        f"{minimum_w2_coverage * 100:.0f}% (strict |RGB| > {threshold:.2f})",
        fontsize=14.5,
        weight="bold",
        y=0.998,
    )
    figure.text(
        0.5,
        0.003,
        "Images are clipped to [-1,1] for display. Red border: RIS coverage >= 20%. "
        "a = <u1, mu_c-mu_uc>; black/white is the mean-brightness direction of a*u1.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    figure.subplots_adjust(left=0.17, right=0.995, top=0.950, bottom=0.018)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


def write_metadata_csv(path: Path, selected: list[dict[str, Any]]) -> None:
    fieldnames = list(selected[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(selected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cond-model", type=Path, default=DEFAULT_COND_MODEL)
    parser.add_argument("--uncond-model", type=Path, default=DEFAULT_UNCOND_MODEL)
    parser.add_argument("--n-examples", type=int, default=20)
    parser.add_argument("--ris-threshold", type=float, default=0.95)
    parser.add_argument("--minimum-w2-coverage", type=float, default=0.20)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--sigma-min", type=float, default=0.002)
    parser.add_argument("--sigma-max", type=float, default=80.0)
    parser.add_argument("--rho", type=float, default=7.0)
    parser.add_argument(
        "--guidance-sigma-min",
        type=float,
        default=None,
        help="Use the requested CFG weight at sigma values at least this large and w=1 below it",
    )
    parser.add_argument("--figure-name", default="cfg_weight_sweep_20x6.png")
    parser.add_argument("--images-name", default="generated_images.npz")
    parser.add_argument("--metadata-name", default="selected_samples.csv")
    parser.add_argument("--manifest-name", default="manifest.json")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n_examples != 20:
        raise ValueError("the requested figure requires exactly 20 examples")
    args.output_root.mkdir(parents=True, exist_ok=True)
    selected = select_transition_samples(
        args.raw_root,
        args.n_examples,
        args.ris_threshold,
        args.minimum_w2_coverage,
    )
    mean_direction_metadata(selected, args.data_root)
    print(
        "[selection] "
        + ", ".join(
            f"class {row['class_idx']}/seed {row['seed']}"
            for row in selected
        ),
        flush=True,
    )

    device = torch.device(args.device)
    conditional_network = load_edm_model(args.cond_model, device)
    unconditional_network = load_edm_model(args.uncond_model, device)
    schedule = build_sigma_schedule(
        conditional_network,
        args.num_steps,
        args.sigma_min,
        args.sigma_max,
        args.rho,
        device,
    )
    class_indices = [int(row["class_idx"]) for row in selected]
    seeds = [int(row["seed"]) for row in selected]
    initial_noise = make_initial_noise(seeds, device)
    labels = make_labels(conditional_network, class_indices, device)
    generated: list[np.ndarray] = []
    started = time.perf_counter()
    weight_sources: dict[str, str] = {}
    for weight in WEIGHTS:
        if args.guidance_sigma_min is None and weight > 0:
            result_numpy = load_stored_weight_images(selected, args.data_root, weight)
            weight_sources[f"{weight:g}"] = "stored paired-seed nonlinear EDM generation"
            action = "stored"
        else:
            result = sample_cfg(
                conditional_network,
                unconditional_network,
                initial_noise,
                labels,
                schedule,
                weight,
                args.guidance_sigma_min,
            )
            if not torch.isfinite(result).all():
                raise FloatingPointError(f"non-finite generated image at weight {weight:g}")
            result_numpy = result.to(device="cpu", dtype=torch.float32).numpy()
            weight_sources[f"{weight:g}"] = (
                "new paired-seed nonlinear EDM generation; requested CFG weight at "
                f"sigma >= {args.guidance_sigma_min:g}, conditional w=1 below cutoff"
                if args.guidance_sigma_min is not None
                else "new paired-seed nonlinear EDM generation"
            )
            action = "generation"
        generated.append(result_numpy)
        print(
            f"[{action}] w={weight:g} elapsed={time.perf_counter() - started:.1f}s",
            flush=True,
        )
    images = np.stack(generated, axis=1)
    counts = np.stack(
        [ris_count(images[:, column], args.ris_threshold) for column in range(len(WEIGHTS))],
        axis=1,
    )
    coverage = counts.astype(np.float64) / N_PIXELS
    for row_index, row in enumerate(selected):
        for column, weight in enumerate(WEIGHTS):
            tag = str(weight).replace("-", "minus_").replace(".", "p")
            row[f"generated_ris_pixels_w_{tag}"] = int(counts[row_index, column])
            row[f"generated_ris_coverage_w_{tag}"] = float(coverage[row_index, column])

    if args.guidance_sigma_min is None:
        w1_index = WEIGHTS.index(1.0)
        w2_index = WEIGHTS.index(2.0)
        if np.any(counts[:, w1_index] != 0):
            raise AssertionError("selected stored w1 images must have zero RIS pixels")
        if np.any(
            counts[:, w2_index]
            < math.ceil(args.minimum_w2_coverage * N_PIXELS)
        ):
            raise AssertionError("selected stored w2 images must meet the RIS coverage rule")

    image_path = args.output_root / args.figure_name
    make_figure(
        selected,
        images,
        coverage,
        image_path,
        args.ris_threshold,
        args.minimum_w2_coverage,
        args.guidance_sigma_min,
    )
    np.savez_compressed(
        args.output_root / args.images_name,
        images=images,
        weights=np.asarray(WEIGHTS, dtype=np.float64),
        class_indices=np.asarray(class_indices, dtype=np.int32),
        seeds=np.asarray(seeds, dtype=np.int64),
        ris_threshold=np.asarray(args.ris_threshold),
        ris_counts=counts,
        ris_coverage=coverage,
        guidance_sigma_min=np.asarray(
            np.nan if args.guidance_sigma_min is None else args.guidance_sigma_min
        ),
    )
    write_metadata_csv(args.output_root / args.metadata_name, selected)
    manifest = {
        "selection": {
            "rule": "w1 has zero RIS pixels and w2 has at least 20% RIS coverage",
            "ris_mask": "all three channels satisfy absolute value > threshold",
            "ris_threshold": args.ris_threshold,
            "minimum_w2_coverage": args.minimum_w2_coverage,
            "ranking": "strongest w2 RIS coverage per class, then top 20 distinct classes",
        },
        "weights": WEIGHTS,
        "guidance_form": "D_uncond + w*(D_cond-D_uncond)",
        "weight_sources": weight_sources,
        "guidance_sigma_min": args.guidance_sigma_min,
        "guidance_schedule": (
            "requested weight at every denoiser evaluation"
            if args.guidance_sigma_min is None
            else "requested weight when sigma >= cutoff; conditional w=1 when sigma < cutoff"
        ),
        "sampler": {
            "name": "deterministic EDM Heun",
            "num_steps": args.num_steps,
            "sigma_min": args.sigma_min,
            "sigma_max": args.sigma_max,
            "rho": args.rho,
        },
        "direction_definition": {
            "a": "dot(u1, mu_c-mu_uc)",
            "sign_invariant_component": "a*u1",
            "black": "mean(a*u1) < 0",
            "white": "mean(a*u1) >= 0",
        },
        "selected": selected,
        "outputs": {
            "figure": str(image_path.resolve()),
            "images": str((args.output_root / args.images_name).resolve()),
            "metadata": str((args.output_root / args.metadata_name).resolve()),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output_root / args.manifest_name).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[figure] {image_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
