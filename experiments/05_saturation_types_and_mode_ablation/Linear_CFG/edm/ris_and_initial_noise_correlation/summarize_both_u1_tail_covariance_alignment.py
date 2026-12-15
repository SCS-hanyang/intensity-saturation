#!/usr/bin/env python3
"""Summarize top-1 conditional/unconditional covariance alignment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/summarize_both_u1_tail_covariance_alignment.py').parent
DEFAULT_SELECTION_TABLE = (
    SCRIPT_DIR
    / "results"
    / "tables"
    / "cfg_w2_ris_disappearance_both_u1_tails_examples.csv"
)
DEFAULT_CPC_RESULTS = SCRIPT_DIR.parent / "cpc_basis_alignment" / "results"
DEFAULT_OUTPUT_TABLE = (
    SCRIPT_DIR
    / "results"
    / "tables"
    / "both_u1_tail_decrease_covariance_top1_alignment.csv"
)
DEFAULT_OUTPUT_STEM = (
    SCRIPT_DIR
    / "results"
    / "figures"
    / "both_u1_tail_decrease_covariance_top1_alignment"
)


def rank_one(rows: list[dict[str, object]], label: str, path: Path) -> dict[str, object]:
    matches = [row for row in rows if int(row["rank"]) == 1]
    if len(matches) != 1:
        raise ValueError(f"{path}: expected one rank-1 row in {label}")
    return matches[0]


def load_selected_class_context(path: Path) -> pd.DataFrame:
    selected = pd.read_csv(path)
    required = {
        "class_idx",
        "tail",
        "tail_mean_coverage_w1",
        "tail_mean_coverage_w2",
    }
    missing = required.difference(selected.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")

    context_rows: list[dict[str, float | int]] = []
    for class_idx, group in selected.groupby("class_idx", sort=True):
        tail_context: dict[str, tuple[float, float]] = {}
        for tail in ("negative", "positive"):
            tail_rows = group.loc[group["tail"] == tail]
            if tail_rows.empty:
                raise ValueError(f"class {class_idx}: missing {tail} tail")
            w1_values = tail_rows["tail_mean_coverage_w1"].unique()
            w2_values = tail_rows["tail_mean_coverage_w2"].unique()
            if len(w1_values) != 1 or len(w2_values) != 1:
                raise ValueError(f"class {class_idx}: inconsistent {tail} tail means")
            mean_w1 = float(w1_values[0])
            mean_w2 = float(w2_values[0])
            if not mean_w2 < mean_w1:
                raise ValueError(f"class {class_idx}: {tail} tail does not decrease")
            tail_context[tail] = (mean_w1, mean_w2)
        context_rows.append(
            {
                "class_idx": int(class_idx),
                "negative_tail_mean_w1": tail_context["negative"][0],
                "negative_tail_mean_w2": tail_context["negative"][1],
                "positive_tail_mean_w1": tail_context["positive"][0],
                "positive_tail_mean_w2": tail_context["positive"][1],
            }
        )
    return pd.DataFrame(context_rows)


def load_alignment(context: pd.DataFrame, cpc_results: Path) -> pd.DataFrame:
    rows: list[dict[str, float | int | bool]] = []
    for item in context.itertuples(index=False):
        class_idx = int(item.class_idx)
        path = cpc_results / "per_class" / f"class_{class_idx}.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open() as handle:
            result = json.load(handle)
        if int(result["class_id"]) != class_idx:
            raise ValueError(f"class mismatch in {path}")

        topk = result["topk"]
        conditional = rank_one(
            topk["individual_conditional"], "individual_conditional", path
        )
        unconditional = rank_one(
            topk["individual_unconditional"], "individual_unconditional", path
        )
        abs_cosine = float(conditional["same_rank_cosine"])
        reverse_cosine = float(unconditional["same_rank_cosine"])
        if not np.isclose(abs_cosine, reverse_cosine, rtol=0.0, atol=1e-7):
            raise ValueError(f"asymmetric top-1 cosine in {path}")
        lambda_c1 = float(conditional["eigenvalue"])
        lambda_uc1 = float(unconditional["eigenvalue"])
        if not 0.0 <= abs_cosine <= 1.0 + 1e-6:
            raise ValueError(f"invalid top-1 cosine in {path}: {abs_cosine}")
        if lambda_c1 < 0.0 or lambda_uc1 <= 0.0:
            raise ValueError(f"invalid top-1 eigenvalue in {path}")

        rows.append(
            {
                "class_idx": class_idx,
                "top1_abs_cosine": min(abs_cosine, 1.0),
                "top1_squared_overlap": min(abs_cosine, 1.0) ** 2,
                "top1_angle_deg": math.degrees(
                    math.acos(np.clip(abs_cosine, 0.0, 1.0))
                ),
                "lambda_c1": lambda_c1,
                "lambda_uc1": lambda_uc1,
                "lambda_c1_over_lambda_uc1": lambda_c1 / lambda_uc1,
                "lambda_c1_minus_lambda_uc1": lambda_c1 - lambda_uc1,
                "lambda_c1_lt_lambda_uc1": lambda_c1 < lambda_uc1,
                "negative_tail_mean_w1": float(item.negative_tail_mean_w1),
                "negative_tail_mean_w2": float(item.negative_tail_mean_w2),
                "positive_tail_mean_w1": float(item.positive_tail_mean_w1),
                "positive_tail_mean_w2": float(item.positive_tail_mean_w2),
            }
        )
    return pd.DataFrame(rows).sort_values("class_idx").reset_index(drop=True)


def plot_summary(table: pd.DataFrame, output_stem: Path) -> None:
    x = np.arange(len(table))
    labels = [f"{value:03d}" for value in table["class_idx"]]
    cosine = table["top1_abs_cosine"].to_numpy()
    ratio = table["lambda_c1_over_lambda_uc1"].to_numpy()

    figure, axes = plt.subplots(2, 1, figsize=(12.2, 7.8), sharex=True)

    axes[0].bar(x, cosine, width=0.68, color="#4c78a8")
    axes[0].set_ylim(0.0, 1.06)
    axes[0].set_ylabel(r"$|u_{c,1}^{\mathsf{T}}u_{uc,1}|$")
    axes[0].set_title("Top-1 eigenvector alignment (sign-invariant)")
    axes[0].grid(axis="y", alpha=0.2)
    for x_value, value in zip(x, cosine, strict=True):
        axes[0].text(
            x_value,
            value + 0.018,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    colors = np.where(ratio < 1.0, "#54a24b", "#e45756")
    axes[1].bar(x, ratio, width=0.68, color=colors)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set_ylim(0.0, max(1.08, 1.12 * float(ratio.max())))
    axes[1].set_ylabel(r"$\lambda_{c,1}/\lambda_{uc,1}$")
    axes[1].set_xlabel("ImageNet class index")
    axes[1].set_title(
        r"Top-1 eigenvalue ratio (green: $\lambda_{c,1}<\lambda_{uc,1}$)"
    )
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].set_xticks(x, labels)
    for x_value, value in zip(x, ratio, strict=True):
        axes[1].text(
            x_value,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    lambda_uc_values = table["lambda_uc1"].to_numpy()
    if not np.allclose(lambda_uc_values, lambda_uc_values[0], atol=1e-6, rtol=0.0):
        raise ValueError("unconditional top-1 eigenvalue differs across class caches")
    count_lt = int(table["lambda_c1_lt_lambda_uc1"].sum())
    figure.suptitle(
        "Covariance top-1 comparison for classes with decreasing mean RIS in "
        "both $u_1$ tails\n"
        rf"$\lambda_{{uc,1}}={lambda_uc_values[0]:.3f}$; "
        rf"$\lambda_{{c,1}}<\lambda_{{uc,1}}$ for {count_lt}/{len(table)} classes",
        fontsize=13,
        y=0.99,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(f"[figure] {output_stem.with_suffix('.png')}", flush=True)
    print(f"[figure] {output_stem.with_suffix('.pdf')}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument(
        "--selection-table", type=Path, default=DEFAULT_SELECTION_TABLE
    )
    parser.add_argument("--cpc-results", type=Path, default=DEFAULT_CPC_RESULTS)
    parser.add_argument("--output-table", type=Path, default=DEFAULT_OUTPUT_TABLE)
    parser.add_argument("--output-stem", type=Path, default=DEFAULT_OUTPUT_STEM)
    parser.add_argument("--expected-classes", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    context = load_selected_class_context(args.selection_table.resolve())
    if len(context) != args.expected_classes:
        raise ValueError(
            f"expected {args.expected_classes} selected classes and found {len(context)}"
        )
    table = load_alignment(context, args.cpc_results.resolve())
    args.output_table.resolve().parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_table.resolve(), index=False)
    print(f"[table] {args.output_table.resolve()}", flush=True)
    plot_summary(table, args.output_stem.resolve())
    print(
        f"[summary] abs-cosine={table['top1_abs_cosine'].min():.6f}--"
        f"{table['top1_abs_cosine'].max():.6f}; "
        f"lambda_c1<lambda_uc1="
        f"{int(table['lambda_c1_lt_lambda_uc1'].sum())}/{len(table)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
