#!/usr/bin/env python3
"""Summarize HPSv2.1/CLIP-IQA results with paired class-bootstrap CIs."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path('/path/to/workspace/Linear_CFG/edm2/summarize_hps_clipiqa.py').parent / "hps_clipiqa_results"
METHODS = (
    "cfg_only", "cfg_dt", "cfg_cubic_z2", "cfg_cubic_z3",
    "apg_only", "apg_dt", "apg_cubic_z2", "apg_cubic_z3",
)
PAIRS = (
    ("cfg_only", "cfg_dt"),
    ("cfg_only", "cfg_cubic_z2"),
    ("cfg_only", "cfg_cubic_z3"),
    ("apg_only", "apg_dt"),
    ("apg_only", "apg_cubic_z2"),
    ("apg_only", "apg_cubic_z3"),
)
METRICS = ("hpsv2_1", "clipiqa")


def main():
    frames = {method: pd.read_csv(ROOT / f"{method}.csv") for method in METHODS}
    summary = []
    for method, frame in frames.items():
        for metric in METRICS:
            values = frame[metric]
            summary.append({
                "method": method,
                "metric": metric,
                "n": len(values),
                "mean": values.mean(),
                "std": values.std(),
                "sem": values.sem(),
                "median": values.median(),
            })
    pd.DataFrame(summary).to_csv(ROOT / "summary.csv", index=False, float_format="%.8f")

    rng = np.random.default_rng(20260812)
    paired = []
    for baseline, method in PAIRS:
        base = frames[baseline].sort_values(["class_idx", "noise_seed"]).reset_index(drop=True)
        test = frames[method].sort_values(["class_idx", "noise_seed"]).reset_index(drop=True)
        keys = ["class_idx", "noise_seed"]
        if not base[keys].equals(test[keys]):
            raise ValueError(f"paired keys differ: {baseline} vs {method}")
        for metric in METRICS:
            delta = test[metric].to_numpy() - base[metric].to_numpy()
            class_delta = (
                pd.DataFrame({"class_idx": base["class_idx"], "delta": delta})
                .groupby("class_idx")["delta"].mean().to_numpy()
            )
            boot = np.empty(10000)
            for idx in range(len(boot)):
                boot[idx] = rng.choice(class_delta, len(class_delta), replace=True).mean()
            low, high = np.quantile(boot, [0.025, 0.975])
            paired.append({
                "baseline": baseline,
                "method": method,
                "metric": metric,
                "mean_delta": delta.mean(),
                "paired_win_rate": np.mean(delta > 0),
                "class_win_rate": np.mean(class_delta > 0),
                "class_bootstrap_ci95_low": low,
                "class_bootstrap_ci95_high": high,
            })
    pd.DataFrame(paired).to_csv(
        ROOT / "paired_comparisons.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
