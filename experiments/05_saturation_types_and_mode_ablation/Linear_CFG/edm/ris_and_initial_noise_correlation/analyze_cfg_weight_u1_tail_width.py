#!/usr/bin/env python3
"""Compare moderate-CFG u1-tail coverage with the w=1 reference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_cfg_weight_u1_tail_width.py').parent
DEFAULT_RESULTS_ROOT = SCRIPT_DIR / "results"
DEFAULT_CFG_ROOT = DEFAULT_RESULTS_ROOT / "cfg_ris" / "cfg_ris_mask_prediction"
DEFAULT_PROJECTION_ROOT = DEFAULT_RESULTS_ROOT
DEFAULT_CPC_RESULTS = SCRIPT_DIR.parent / "cpc_basis_alignment" / "results"
DEFAULT_OUTPUT_TABLE = (
    DEFAULT_RESULTS_ROOT
    / "tables"
    / "cfg_weights_2_to_3p5_vs_w1_u1_tails_abs_z_gt_2p5.csv"
)
DEFAULT_OUTPUT_REPORT = (
    DEFAULT_RESULTS_ROOT
    / "tables"
    / "cfg_weights_2_to_3p5_vs_w1_u1_tails_abs_z_gt_2p5.md"
)
DEFAULT_REFERENCE_WEIGHT = 1.0
DEFAULT_WEIGHTS = (2.0, 2.5, 3.0, 3.5)
TAILS = ("negative", "positive")
N_PIXELS = 64 * 64


def parse_float_list(value: str) -> tuple[float, ...]:
    values = tuple(float(token.strip()) for token in value.split(",") if token.strip())
    if len(values) < 2:
        raise argparse.ArgumentTypeError(
            "at least two comma-separated weights required"
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("weights must be unique")
    if any(right <= left for left, right in zip(values, values[1:])):
        raise argparse.ArgumentTypeError("weights must be strictly increasing")
    return values


def locate(values: np.ndarray, target: float, label: str, path: Path) -> int:
    matches = np.flatnonzero(np.isclose(values, target, rtol=0.0, atol=1e-12))
    if len(matches) != 1:
        raise ValueError(f"{path}: found {len(matches)} matches for {label}={target:g}")
    return int(matches[0])


def rank_one(
    rows: list[dict[str, object]], label: str, path: Path
) -> dict[str, object]:
    matches = [row for row in rows if int(row["rank"]) == 1]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one rank-1 row in {label}")
    return matches[0]


def weight_label(weight: float) -> str:
    return f"w{weight:g}".replace(".", "p")


def load_rows(
    cfg_root: Path,
    projection_root: Path,
    cpc_results: Path,
    weights: Sequence[float],
    reference_weight: float,
    alpha: float,
    tail_threshold: float,
    expected_classes: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cfg_path in sorted((cfg_root / "raw").glob("class_*.npz")):
        with np.load(cfg_path) as cfg:
            stored_weights = cfg["weights"].astype(np.float64)
            if not all(
                np.any(np.isclose(stored_weights, weight, rtol=0.0, atol=1e-12))
                for weight in (reference_weight, *weights)
            ):
                continue
            class_idx = int(cfg["class_idx"])
            weight_indices = [
                locate(stored_weights, weight, "CFG weight", cfg_path)
                for weight in (reference_weight, *weights)
            ]
            alpha_index = locate(
                cfg["ris_thresholds"].astype(np.float64),
                alpha,
                "RIS threshold",
                cfg_path,
            )
            seeds = cfg["seeds"].astype(np.int64)
            coverage = (
                cfg["actual_count"][weight_indices, alpha_index].astype(np.float64)
                / N_PIXELS
            )
            lambda_c1_stored = float(cfg["lambda_c"][0])
            lambda_uc_on_c1 = float(cfg["lambda_uc_projected"][0])

        projection_path = projection_root / "raw" / f"class_{class_idx:03d}.npz"
        if not projection_path.is_file():
            raise FileNotFoundError(projection_path)
        with np.load(projection_path) as projection:
            if int(projection["class_idx"]) != class_idx:
                raise ValueError(f"class mismatch in {projection_path}")
            if not np.array_equal(seeds, projection["seed_values"].astype(np.int64)):
                raise ValueError(
                    f"seed order mismatch between {cfg_path} and {projection_path}"
                )
            rank_index = locate(
                projection["top_ranks"].astype(np.float64),
                1.0,
                "projection rank",
                projection_path,
            )
            sigma_t = float(projection["sigma_t"])
            if not np.isfinite(sigma_t) or sigma_t <= 0.0:
                raise ValueError(f"invalid sigma_t in {projection_path}")
            z1_centered = projection["z_top"][:, rank_index].astype(np.float64)
            z1_centered -= (
                float(projection["mu_projection_top"][rank_index]) / sigma_t
            )

        tail_masks = {
            "negative": z1_centered < -tail_threshold,
            "positive": z1_centered > tail_threshold,
        }
        tail_means: dict[str, np.ndarray] = {}
        for tail, mask in tail_masks.items():
            if not np.any(mask):
                raise ValueError(f"class {class_idx}: no samples in {tail} u1 tail")
            tail_means[tail] = coverage[:, mask].mean(axis=1)

        larger_than_reference = {
            tail: bool(np.all(tail_means[tail][1:] > tail_means[tail][0]))
            for tail in TAILS
        }
        smaller_than_reference = {
            tail: bool(np.all(tail_means[tail][1:] < tail_means[tail][0]))
            for tail in TAILS
        }
        if all(larger_than_reference.values()):
            classification = "both_tail_larger_than_w1"
        elif all(smaller_than_reference.values()):
            classification = "both_tail_smaller_than_w1"
        else:
            classification = "mixed_relative_to_w1"

        cpc_path = cpc_results / "per_class" / f"class_{class_idx}.json"
        if not cpc_path.is_file():
            raise FileNotFoundError(cpc_path)
        with cpc_path.open() as handle:
            cpc = json.load(handle)
        if int(cpc["class_id"]) != class_idx:
            raise ValueError(f"class mismatch in {cpc_path}")
        conditional = rank_one(
            cpc["topk"]["individual_conditional"],
            "individual_conditional",
            cpc_path,
        )
        unconditional = rank_one(
            cpc["topk"]["individual_unconditional"],
            "individual_unconditional",
            cpc_path,
        )
        lambda_c1 = float(conditional["eigenvalue"])
        lambda_uc1 = float(unconditional["eigenvalue"])
        if not np.isclose(lambda_c1, lambda_c1_stored, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"conditional top eigenvalue mismatch for class {class_idx}"
            )

        row: dict[str, object] = {
            "class_idx": class_idx,
            "classification": classification,
            "negative_tail_n_samples": int(tail_masks["negative"].sum()),
            "positive_tail_n_samples": int(tail_masks["positive"].sum()),
        }
        for tail in TAILS:
            compared_weights = (reference_weight, *weights)
            for weight, mean in zip(compared_weights, tail_means[tail], strict=True):
                row[f"{tail}_tail_mean_coverage_{weight_label(weight)}"] = float(mean)
            for weight, mean in zip(weights, tail_means[tail][1:], strict=True):
                row[
                    f"{tail}_tail_delta_{weight_label(weight)}_minus_"
                    f"{weight_label(reference_weight)}"
                ] = float(mean - tail_means[tail][0])
            row[f"{tail}_tail_all_cfg_gt_reference"] = larger_than_reference[tail]
            row[f"{tail}_tail_all_cfg_lt_reference"] = smaller_than_reference[tail]
        row.update(
            {
                "lambda_c1": lambda_c1,
                "lambda_uc1": lambda_uc1,
                "lambda_c1_over_lambda_uc1": lambda_c1 / lambda_uc1,
                "lambda_c1_gt_lambda_uc1": lambda_c1 > lambda_uc1,
                "lambda_c1_lt_lambda_uc1": lambda_c1 < lambda_uc1,
                "lambda_uc_on_c1": lambda_uc_on_c1,
                "lambda_c1_over_lambda_uc_on_c1": lambda_c1 / lambda_uc_on_c1,
                "lambda_c1_gt_lambda_uc_on_c1": lambda_c1 > lambda_uc_on_c1,
                "lambda_c1_lt_lambda_uc_on_c1": lambda_c1 < lambda_uc_on_c1,
                "top1_abs_cosine": float(conditional["same_rank_cosine"]),
            }
        )
        rows.append(row)

    if len(rows) != expected_classes:
        raise ValueError(
            f"expected {expected_classes} classes with the requested weights, "
            f"found {len(rows)}"
        )
    return pd.DataFrame(rows).sort_values("class_idx").reset_index(drop=True)


def class_ids(table: pd.DataFrame) -> str:
    if table.empty:
        return "(none)"
    return ", ".join(f"{value:03d}" for value in table["class_idx"])


def write_report(
    path: Path,
    table: pd.DataFrame,
    weights: Sequence[float],
    reference_weight: float,
    alpha: float,
    tail_threshold: float,
) -> None:
    wider = table.loc[table["classification"] == "both_tail_larger_than_w1"]
    narrower = table.loc[table["classification"] == "both_tail_smaller_than_w1"]
    other = table.loc[table["classification"] == "mixed_relative_to_w1"]
    wider_gt = wider.loc[wider["lambda_c1_gt_lambda_uc1"]]
    wider_not_gt = wider.loc[~wider["lambda_c1_gt_lambda_uc1"]]
    narrower_lt = narrower.loc[narrower["lambda_c1_lt_lambda_uc1"]]
    narrower_not_lt = narrower.loc[~narrower["lambda_c1_lt_lambda_uc1"]]
    wider_projected_gt = int(wider["lambda_c1_gt_lambda_uc_on_c1"].sum())
    narrower_projected_lt = int(
        narrower["lambda_c1_lt_lambda_uc_on_c1"].sum()
    )

    report = f"""# Moderate-CFG centered-u1 tail comparison with w=1

## Definition

- Reference: w={reference_weight:g}.
- CFG weights compared separately with the reference: {", ".join(f"w={weight:g}" for weight in weights)}.
- RIS threshold: alpha={alpha:g} (absolute RGB criterion).
- Centered coordinate: z1c = u_c,1^T (x_T - mu_c) / sigma_T.
- Tails: negative z1c < -{tail_threshold:g}; positive z1c > {tail_threshold:g}.
- `both_tail_larger_than_w1`: every CFG weight has higher mean RIS coverage than w={reference_weight:g} in both tails.
- `both_tail_smaller_than_w1`: every CFG weight has lower mean RIS coverage than w={reference_weight:g} in both tails.
- Monotonicity across CFG weights is not used.
- w=5 and w=8 are intentionally excluded because the requested moderate-weight comparison avoids the larger accumulated error and abrupt changes at those weights.

## Selected classes

- Both-tail wider: {len(wider)}/{len(table)} classes: {class_ids(wider)}
- Both-tail narrower: {len(narrower)}/{len(table)} classes: {class_ids(narrower)}
- Mixed relative to w={reference_weight:g}: {len(other)}/{len(table)} classes: {class_ids(other)}

## Eigenvalue checks

Here lambda_c,1 and lambda_uc,1 are the leading eigenvalues of the conditional and unconditional covariance matrices, respectively.

- Wider group, lambda_c,1 > lambda_uc,1: {len(wider_gt)}/{len(wider)}. Therefore the all-class claim is **{str(len(wider_not_gt) == 0).lower()}**.
  - Satisfying classes: {class_ids(wider_gt)}
  - Counterexamples: {class_ids(wider_not_gt)}
- Narrower group, lambda_c,1 < lambda_uc,1: {len(narrower_lt)}/{len(narrower)}. Therefore the all-class claim is **{str(len(narrower_not_lt) == 0).lower()}** within this selected panel.
  - Satisfying classes: {class_ids(narrower_lt)}
  - Counterexamples: {class_ids(narrower_not_lt)}

For the alternative conditional-basis quantity u_c,1^T Sigma_uc u_c,1, the wider-group greater-than check is {wider_projected_gt}/{len(wider)}, and the narrower-group less-than check is {narrower_projected_lt}/{len(narrower)}. The substantive conclusions are unchanged.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--cfg-root", type=Path, default=DEFAULT_CFG_ROOT)
    parser.add_argument(
        "--projection-root", type=Path, default=DEFAULT_PROJECTION_ROOT
    )
    parser.add_argument("--cpc-results", type=Path, default=DEFAULT_CPC_RESULTS)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_OUTPUT_TABLE)
    parser.add_argument("--output-report", type=Path, default=DEFAULT_OUTPUT_REPORT)
    parser.add_argument(
        "--reference-weight", type=float, default=DEFAULT_REFERENCE_WEIGHT
    )
    parser.add_argument("--weights", type=parse_float_list, default=DEFAULT_WEIGHTS)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--tail-threshold", type=float, default=2.5)
    parser.add_argument("--expected-classes", type=int, default=47)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    if args.tail_threshold <= 0.0 or args.expected_classes < 1:
        raise ValueError("tail threshold and expected class count must be positive")
    if any(
        np.isclose(args.reference_weight, weight, rtol=0.0, atol=1e-12)
        for weight in args.weights
    ):
        raise ValueError("reference weight must not also appear in CFG weights")
    table = load_rows(
        args.cfg_root.resolve(),
        args.projection_root.resolve(),
        args.cpc_results.resolve(),
        args.weights,
        args.reference_weight,
        args.alpha,
        args.tail_threshold,
        args.expected_classes,
    )
    output_table = args.output_table.resolve()
    output_table.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_table, index=False)
    write_report(
        args.output_report.resolve(),
        table,
        args.weights,
        args.reference_weight,
        args.alpha,
        args.tail_threshold,
    )

    wider = table.loc[table["classification"] == "both_tail_larger_than_w1"]
    narrower = table.loc[table["classification"] == "both_tail_smaller_than_w1"]
    print(f"[table] {output_table}", flush=True)
    print(f"[report] {args.output_report.resolve()}", flush=True)
    print(
        f"[summary] classes={len(table)} wider={len(wider)} narrower={len(narrower)} "
        f"wider_lambda_c1_gt_lambda_uc1="
        f"{int(wider['lambda_c1_gt_lambda_uc1'].sum())}/{len(wider)} "
        f"narrower_lambda_c1_lt_lambda_uc1="
        f"{int(narrower['lambda_c1_lt_lambda_uc1'].sum())}/{len(narrower)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
