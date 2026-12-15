#!/usr/bin/env python3
"""Select class-balanced u2/u3 tail samples and plot their generated images."""

from __future__ import annotations

import argparse
import csv
import textwrap
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/plot_u2_u3_tail_examples.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
TAIL_THRESHOLD = 2.5
RIS_ALPHA = 0.95
SEVERE_TAU = 0.20
N_PIXELS = 64 * 64
SELECTION_SEED = 20260907
SAMPLES_PER_DIRECTION = 20
NEGATIVE_COLOR = "#2b6cb0"
POSITIVE_COLOR = "#c53030"


def load_class_names() -> Sequence[str]:
    """Use torchvision's bundled ImageNet-1K category list (no download)."""
    from torchvision.models import ResNet50_Weights

    categories = ResNet50_Weights.DEFAULT.meta["categories"]
    if len(categories) != 1000:
        raise ValueError(f"expected 1,000 ImageNet categories, found {len(categories)}")
    return categories


def load_payloads(results_root: Path) -> dict[int, dict[str, np.ndarray]]:
    payloads: dict[int, dict[str, np.ndarray]] = {}
    raw_paths = sorted((results_root / "raw").glob("class_*.npz"))
    if not raw_paths:
        raise FileNotFoundError(f"no class_*.npz files under {results_root / 'raw'}")

    for path in raw_paths:
        with np.load(path) as data:
            class_idx = int(data["class_idx"])
            ranks = data["top_ranks"].astype(np.int64)
            if 2 not in ranks or 3 not in ranks:
                raise ValueError(f"{path} does not contain both u2 and u3")
            alphas = data["alphas"].astype(np.float64)
            alpha_index = int(np.argmin(np.abs(alphas - RIS_ALPHA)))
            if not np.isclose(alphas[alpha_index], RIS_ALPHA, atol=1e-12):
                raise ValueError(f"{path} does not contain alpha={RIS_ALPHA}")
            rank_indices = [int(np.flatnonzero(ranks == rank)[0]) for rank in (2, 3)]
            payloads[class_idx] = {
                "seed": data["seed_values"].astype(np.int64),
                "z": data["z_top"][:, rank_indices].astype(np.float32),
                "coverage": (
                    data["absolute_count"][alpha_index].astype(np.float32) / N_PIXELS
                ),
            }
    return payloads


def eligible_indices(z: np.ndarray, sign: str, threshold: float) -> np.ndarray:
    if sign == "negative":
        return np.flatnonzero(z < -threshold)
    if sign == "positive":
        return np.flatnonzero(z > threshold)
    raise ValueError(f"unknown sign: {sign}")


def select_class_ids(
    payloads: dict[int, dict[str, np.ndarray]],
    ranks: Sequence[int],
    per_sign: int,
    threshold: float,
    seed: int,
) -> dict[tuple[int, str], list[int]]:
    """Maximize class diversity, including across the two direction panels."""
    rng = np.random.default_rng(seed)
    class_order = rng.permutation(sorted(payloads)).tolist()
    globally_used: set[int] = set()
    selected: dict[tuple[int, str], list[int]] = {}

    for rank in ranks:
        direction_used: set[int] = set()
        for sign in ("negative", "positive"):
            eligible_classes = [
                class_idx
                for class_idx in class_order
                if eligible_indices(
                    payloads[class_idx]["z"][:, rank - 2], sign, threshold
                ).size
                > 0
            ]
            preferred = [
                class_idx
                for class_idx in eligible_classes
                if class_idx not in globally_used and class_idx not in direction_used
            ]
            fallback = [
                class_idx
                for class_idx in eligible_classes
                if class_idx not in direction_used and class_idx not in preferred
            ]
            chosen = (preferred + fallback)[:per_sign]
            if len(chosen) != per_sign:
                raise ValueError(
                    f"only {len(chosen)} distinct classes are available for u{rank} "
                    f"{sign} tail; requested {per_sign}"
                )
            selected[(rank, sign)] = chosen
            direction_used.update(chosen)
            globally_used.update(chosen)
    return selected


def representative_tail_index(z: np.ndarray, eligible: np.ndarray) -> int:
    """Choose the sample nearest the class/sign tail's median absolute z."""
    absolute_z = np.abs(z[eligible].astype(np.float64))
    target = float(np.median(absolute_z))
    order = np.lexsort((eligible, np.abs(absolute_z - target)))
    return int(eligible[int(order[0])])


def select_examples(
    payloads: dict[int, dict[str, np.ndarray]],
    class_names: Sequence[str],
    threshold: float,
    selection_seed: int,
    n_per_direction: int,
) -> list[dict[str, Any]]:
    if n_per_direction % 2:
        raise ValueError("n_per_direction must be even to balance projection signs")
    per_sign = n_per_direction // 2
    selected_classes = select_class_ids(
        payloads, (2, 3), per_sign, threshold, selection_seed
    )

    rows: list[dict[str, Any]] = []
    for rank in (2, 3):
        for sign in ("negative", "positive"):
            for class_idx in selected_classes[(rank, sign)]:
                payload = payloads[class_idx]
                z = payload["z"][:, rank - 2]
                eligible = eligible_indices(z, sign, threshold)
                sample_index = representative_tail_index(z, eligible)
                coverage = float(payload["coverage"][sample_index])
                rows.append(
                    {
                        "direction": f"u{rank}",
                        "rank": rank,
                        "sign": sign,
                        "class_idx": class_idx,
                        "class_name": class_names[class_idx],
                        "sample_index": sample_index,
                        "seed": int(payload["seed"][sample_index]),
                        "z": float(z[sample_index]),
                        "abs_z": float(abs(z[sample_index])),
                        "ris_coverage_alpha095": coverage,
                        "severe_ris_coverage_ge_020": coverage >= SEVERE_TAU,
                        "eligible_pool_size_for_class_sign": int(eligible.size),
                    }
                )
    return rows


def save_table(rows: Sequence[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[table] {path}", flush=True)


def plot_direction(
    rows: Sequence[dict[str, Any]],
    data_root: Path,
    output_stem: Path,
    rank: int,
    threshold: float,
) -> None:
    selected = [row for row in rows if int(row["rank"]) == rank]
    if len(selected) != SAMPLES_PER_DIRECTION:
        raise ValueError(
            f"expected {SAMPLES_PER_DIRECTION} examples for u{rank}, found {len(selected)}"
        )

    figure, axes = plt.subplots(4, 5, figsize=(13.0, 11.2), squeeze=False)
    for axis, row in zip(axes.flat, selected, strict=True):
        class_idx = int(row["class_idx"])
        sample_index = int(row["sample_index"])
        final_path = (
            data_root
            / f"class_{class_idx}"
            / "cfg_samples"
            / "cfg"
            / "w1"
            / "final.npy"
        )
        if not final_path.is_file():
            raise FileNotFoundError(final_path)
        final = np.load(final_path, mmap_mode="r")
        image = np.asarray(final[sample_index], dtype=np.float32)
        display = np.clip((image.transpose(1, 2, 0) + 1.0) / 2.0, 0.0, 1.0)
        axis.imshow(display, interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])

        sign_color = NEGATIVE_COLOR if row["sign"] == "negative" else POSITIVE_COLOR
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color(sign_color)
            spine.set_linewidth(3.0)
        class_name = textwrap.shorten(str(row["class_name"]), width=25, placeholder="...")
        axis.set_title(
            f"class {class_idx}: {class_name}\n"
            f"seed {int(row['seed'])}  |  z={float(row['z']):+.2f}  |  "
            f"RIS={float(row['ris_coverage_alpha095']):.1%}",
            fontsize=8.2,
            pad=5,
        )

    figure.suptitle(
        rf"$u_{{{rank}}}$ tail examples: $|z_{{{rank}}}|>{threshold:g}$ (CFG $w=1$)",
        fontsize=16,
        y=0.985,
    )
    figure.legend(
        handles=(
            Patch(facecolor="none", edgecolor=NEGATIVE_COLOR, linewidth=3, label="negative tail (10)"),
            Patch(facecolor="none", edgecolor=POSITIVE_COLOR, linewidth=3, label="positive tail (10)"),
        ),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.952),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    figure.text(
        0.5,
        0.015,
        "20 distinct classes; one typical sample per class/sign tail "
        "(closest to that tail's median |z|). RIS = fraction of pixels with "
        r"$|R|,|G|,|B|>0.95$.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0.015, 0.04, 0.985, 0.925), h_pad=1.45, w_pad=0.8)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=250, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__.split("\n")[0],
    )
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--threshold", type=float, default=TAIL_THRESHOLD)
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--n-per-direction", type=int, default=SAMPLES_PER_DIRECTION)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.n_per_direction != SAMPLES_PER_DIRECTION:
        raise ValueError(
            f"the 4x5 layout requires --n-per-direction={SAMPLES_PER_DIRECTION}"
        )
    results_root = args.results_root.resolve()
    data_root = args.data_root.resolve()
    payloads = load_payloads(results_root)
    rows = select_examples(
        payloads,
        load_class_names(),
        args.threshold,
        args.selection_seed,
        args.n_per_direction,
    )
    save_table(
        rows,
        results_root / "tables" / "u2_u3_abs_z_gt_2p5_examples.csv",
    )
    for rank in (2, 3):
        plot_direction(
            rows,
            data_root,
            results_root / "figures" / f"u{rank}_abs_z_gt_2p5_examples",
            rank,
            args.threshold,
        )
    all_classes = {int(row["class_idx"]) for row in rows}
    print(
        f"[done] selected={len(rows)} unique_classes={len(all_classes)} "
        f"threshold={args.threshold:g}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
