#!/usr/bin/env python3
"""Create baseline/method contact sheets for recovered monochrome failures."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image


HERE = Path('/path/to/workspace/Linear_CFG/edm2/visualize_failure_examples.py').parent
IMAGE_ROOT = Path("/path/to/outputs/generated_50k")
ARTIFACT_ROOT = HERE / "target_artifact_results"
QUALITY_ROOT = HERE / "hps_clipiqa_results"
OUTPUT_ROOT = HERE / "failure_subset_results"
PAIRS = (("cfg_only", "cfg_cubic_z2"), ("apg_only", "apg_cubic_z2"))


def load(method):
    a = pd.read_csv(ARTIFACT_ROOT / f"{method}.csv")
    q = pd.read_csv(
        QUALITY_ROOT / f"{method}.csv",
        usecols=["index", "noise_seed", "class_idx", "hpsv2_1", "clipiqa"],
    )
    return a.merge(q, on=["index", "noise_seed", "class_idx"])


def main():
    for baseline_name, method_name in PAIRS:
        baseline = load(baseline_name)
        method = load(method_name)
        keys = ["index", "noise_seed", "class_idx"]
        joined = baseline.merge(method, on=keys, suffixes=("_base", "_method"))
        candidates = joined[
            (joined["target_top1_base"] == 0)
            & (joined["target_top1_method"] == 1)
            & (joined["mono_fraction_base"] >= 0.3)
            & (joined["mono_fraction_method"] < joined["mono_fraction_base"])
            & (joined["clipiqa_method"] > joined["clipiqa_base"])
        ].copy()
        candidates["clip_delta"] = candidates["clipiqa_method"] - candidates["clipiqa_base"]
        candidates["mono_delta"] = candidates["mono_fraction_method"] - candidates["mono_fraction_base"]
        selected = candidates.sort_values(
            ["clip_delta", "mono_delta"], ascending=[False, True]
        ).head(10)

        fig, axes = plt.subplots(len(selected), 2, figsize=(8, 3.6 * len(selected)))
        for row, (_, sample) in enumerate(selected.iterrows()):
            for col, (name, suffix) in enumerate(
                ((baseline_name, "base"), (method_name, "method"))
            ):
                path = IMAGE_ROOT / name / sample[f"image_{suffix}"]
                with Image.open(path) as image:
                    axes[row, col].imshow(image.convert("RGB"))
                axes[row, col].axis("off")
                axes[row, col].set_title(
                    f"{name} | {sample['class_name_base']} | seed {sample['noise_seed']}\n"
                    f"p(target)={sample[f'target_prob_{suffix}']:.3f}, "
                    f"mono={sample[f'mono_fraction_{suffix}']:.3f}, "
                    f"CLIP-IQA={sample[f'clipiqa_{suffix}']:.3f}",
                    fontsize=9,
                )
        fig.suptitle(
            f"Recovered target failures with reduced monochrome area: "
            f"{baseline_name} → {method_name}",
            fontsize=14,
        )
        fig.tight_layout()
        fig.savefig(
            OUTPUT_ROOT / f"{baseline_name}_to_{method_name}_examples.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)


if __name__ == "__main__":
    main()
