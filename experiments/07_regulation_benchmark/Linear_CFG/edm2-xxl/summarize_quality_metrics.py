#!/usr/bin/env python3
"""Join HPSv2.1, CLIP-IQA, and ImageReward and compare paired samples."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path('/path/to/workspace/Linear_CFG/edm2-xxl/summarize_quality_metrics.py').parent
HPS_CLIPIQA_ROOT = HERE / "hps_clipiqa_results"
IR_ROOT = HERE / "ir_results"
OUTPUT_ROOT = HERE / "quality_comparison"
METHODS = ("cfg_only", "cfg_cubic_z2", "cfg_cubic_z3")
PAIRS = (
    ("cfg_only", "cfg_cubic_z2"),
    ("cfg_only", "cfg_cubic_z3"),
    ("cfg_cubic_z3", "cfg_cubic_z2"),
)
METRICS = ("hpsv2_1", "clipiqa", "ir")
KEYS = ["index", "noise_seed", "class_idx"]


def load_method(method: str) -> pd.DataFrame:
    quality = pd.read_csv(HPS_CLIPIQA_ROOT / f"{method}.csv")
    ir = pd.read_csv(IR_ROOT / f"{method}.csv")
    if not quality[KEYS].equals(ir[KEYS]):
        raise ValueError(f"HPS/CLIP-IQA and IR keys differ for {method}")
    return quality.merge(ir[KEYS + ["ir"]], on=KEYS, validate="one_to_one")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    frames = {method: load_method(method) for method in METHODS}

    summary = []
    for method, frame in frames.items():
        for metric in METRICS:
            values = frame[metric]
            summary.append(
                {
                    "method": method,
                    "metric": metric,
                    "n": len(values),
                    "mean": values.mean(),
                    "std": values.std(),
                    "sem": values.sem(),
                    "median": values.median(),
                    "p05": values.quantile(0.05),
                    "p95": values.quantile(0.95),
                }
            )
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(OUTPUT_ROOT / "summary.csv", index=False, float_format="%.8f")

    rng = np.random.default_rng(20260813)
    paired = []
    for baseline, method in PAIRS:
        base = frames[baseline].sort_values(KEYS).reset_index(drop=True)
        test = frames[method].sort_values(KEYS).reset_index(drop=True)
        if not base[KEYS].equals(test[KEYS]):
            raise ValueError(f"paired keys differ: {baseline} vs {method}")
        for metric in METRICS:
            delta = test[metric].to_numpy() - base[metric].to_numpy()
            class_delta = (
                pd.DataFrame({"class_idx": base["class_idx"], "delta": delta})
                .groupby("class_idx")["delta"]
                .mean()
                .to_numpy()
            )
            selections = rng.integers(
                0, len(class_delta), size=(10000, len(class_delta)), endpoint=False
            )
            boot = class_delta[selections].mean(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975])
            paired.append(
                {
                    "baseline": baseline,
                    "method": method,
                    "metric": metric,
                    "mean_delta": delta.mean(),
                    "paired_win_rate": np.mean(delta > 0),
                    "class_win_rate": np.mean(class_delta > 0),
                    "class_bootstrap_ci95_low": low,
                    "class_bootstrap_ci95_high": high,
                }
            )
    paired_frame = pd.DataFrame(paired)
    paired_frame.to_csv(
        OUTPUT_ROOT / "paired_comparisons.csv", index=False, float_format="%.8f"
    )

    wide = summary_frame.pivot(index="method", columns="metric", values="mean")
    wide = wide.loc[list(METHODS), list(METRICS)].reset_index()
    wide.to_csv(OUTPUT_ROOT / "means.csv", index=False, float_format="%.8f")
    print(wide.to_string(index=False))
    print()
    print(paired_frame.to_string(index=False))


if __name__ == "__main__":
    main()
