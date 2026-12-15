#!/usr/bin/env python3
"""Convergence-checked mean/covariance/basis from unconditional SD-1.5 latent shards.

Copied from ``sd35.prepare_uncond_stats`` (same estimator, thresholds and checks);
only the model constants, default z_max list and metadata strings differ.

Generation happens elsewhere (``prepare_uncond_latents`` array tasks); this script only
reads shards. It runs in two stages:

``--stage initial``
    Compare the top-k eigensystem of the first ``comparison_num`` samples with the one
    from the first ``initial_num - probe_size`` samples, probing the damping on the
    reserved last ``probe_size`` rows. Writes ``convergence_<initial_num>.json``. If every
    check passes, the final statistics (mean.pt, covariance.pt, stats_metadata.json,
    basis_0-<k-1>.pt) are computed from the first ``initial_num`` samples and the marker
    ``converged_at_<initial_num>`` is created. Otherwise the marker
    ``extend_to_<max_num>`` is created.

``--stage final``
    Skips when ``converged_at_<initial_num>`` exists. Otherwise compares the
    ``initial_num`` eigensystem with the one from ``max_num - probe_size`` samples,
    writes ``convergence_<max_num>.json`` and saves the statistics from all ``max_num``
    samples regardless of the outcome. ``stats_metadata.json`` records which checks
    failed and by how much (``unmet_checks``).

The estimator, thresholds and check definitions are those of
``sd21.prepare_uncond_stats``; only the damping probe uses this experiment's z_max list.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from sd21.prepare_uncond_stats import (
    load_probe_rows,
    randomized_covariance_eigh,
    streaming_mean,
    subspace_convergence,
)

from .common import DEFAULT_NUM_STEPS, DEFAULT_RESOLUTION, MODEL_ID

SHARD_RE = re.compile(r"^latents_(\d{8})_(\d{8})\.pt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--shard_dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--stage", choices=("initial", "final"), required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--num_steps", type=int, default=DEFAULT_NUM_STEPS)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--initial_num", type=int, default=10_000)
    parser.add_argument("--max_num", type=int, default=20_000)
    parser.add_argument("--comparison_num", type=int, default=5_000)
    parser.add_argument("--probe_size", type=int, default=512)
    parser.add_argument("--rank", type=int, default=6)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--oversample", type=int, default=8)
    parser.add_argument("--power_iters", type=int, default=2)
    parser.add_argument("--projection_seed", type=int, default=1234)
    parser.add_argument("--z_max_list", default="2,2.5")
    parser.add_argument("--max_principal_angle_deg", type=float, default=5.0)
    parser.add_argument("--max_projector_distance", type=float, default=0.05)
    parser.add_argument("--max_eigenvalue_rel_change", type=float, default=0.05)
    parser.add_argument("--min_relative_eigengap", type=float, default=0.02)
    parser.add_argument("--max_gain_mean_abs_diff", type=float, default=0.02)
    parser.add_argument("--max_damped_output_rel_rmse", type=float, default=0.01)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def list_shards(shard_dir: Path) -> list[tuple[int, int, Path]]:
    shards = []
    for path in shard_dir.iterdir():
        match = SHARD_RE.match(path.name)
        if match:
            shards.append((int(match.group(1)), int(match.group(2)), path))
    shards.sort()
    return shards


def prefix_paths(shards: list[tuple[int, int, Path]], count: int) -> list[Path]:
    """Shards that exactly cover rows [0, count)."""
    paths = []
    expected = 0
    for start, stop, path in shards:
        if start != expected:
            raise FileNotFoundError(f"shard gap: expected a shard starting at {expected}, found {path.name}")
        if stop > count:
            raise ValueError(f"shard {path.name} crosses the requested prefix boundary {count}")
        paths.append(path)
        expected = stop
        if expected == count:
            return paths
    raise FileNotFoundError(f"only {expected} rows available, {count} requested")


def estimate_stats(paths: list[Path], args: argparse.Namespace, device: torch.device):
    started = time.time()
    mean, count = streaming_mean(paths)
    vectors, eigenvalues = randomized_covariance_eigh(
        paths, mean, count, args.rank, args.oversample, args.power_iters, args.projection_seed, device
    )
    print(f"estimated top-{args.rank} eigensystem from {count} samples in {time.time() - started:.0f}s: "
          f"{[round(float(v), 2) for v in eigenvalues]}", flush=True)
    return mean, vectors, eigenvalues, count


def cubic_probe_output(rows, mean, vectors, eigenvalues, top_k: int, z_max: float):
    basis = vectors[:, :top_k].to(torch.float64)
    values = eigenvalues[:top_k].to(torch.float64).clamp_min(torch.finfo(torch.float64).eps)
    centered = rows - mean.to(torch.float64).reshape(1, -1)
    coordinates = centered @ basis
    z_sq = coordinates.square() / values.reshape(1, -1)
    gain = torch.rsqrt(1.0 + z_sq / z_max**2)
    return rows + ((gain - 1.0) * coordinates) @ basis.T, gain


def damping_convergence(probe, small, large, top_k: int, z_max_list: list[float]) -> dict:
    mean_small, vectors_small, values_small, _ = small
    mean_large, vectors_large, values_large, _ = large
    reference_rms = (probe - mean_large.reshape(1, -1)).square().mean().sqrt().clamp_min(torch.finfo(torch.float64).eps)
    result = {}
    for z_max in z_max_list:
        small_output, small_gain = cubic_probe_output(probe, mean_small, vectors_small, values_small, top_k, z_max)
        large_output, large_gain = cubic_probe_output(probe, mean_large, vectors_large, values_large, top_k, z_max)
        result[f"z_max_{z_max:g}"] = {
            "mean_gain_small": float(small_gain.mean()),
            "mean_gain_large": float(large_gain.mean()),
            "mean_gain_abs_diff": abs(float(small_gain.mean() - large_gain.mean())),
            "damped_output_rel_rmse": float((small_output - large_output).square().mean().sqrt() / reference_rms),
        }
    return result


def assess_convergence(small, large, probe, args: argparse.Namespace) -> dict:
    z_max_list = [float(value) for value in args.z_max_list.split(",") if value.strip()]
    subspace = subspace_convergence(small[1], small[2], large[1], large[2], args.top_k)
    damping = damping_convergence(probe, small, large, args.top_k, z_max_list)
    max_gain_difference = max(row["mean_gain_abs_diff"] for row in damping.values())
    max_output_rel_rmse = max(row["damped_output_rel_rmse"] for row in damping.values())
    measured = {
        "principal_angle": (subspace["max_principal_angle_deg"], "<=", args.max_principal_angle_deg),
        "projector_distance": (subspace["projector_distance"], "<=", args.max_projector_distance),
        "eigenvalue_change": (subspace["max_eigenvalue_relative_change"], "<=", args.max_eigenvalue_rel_change),
        "eigengap": (subspace["relative_boundary_eigengap"], ">=", args.min_relative_eigengap),
        "damping_gain": (max_gain_difference, "<=", args.max_gain_mean_abs_diff),
        "damping_output": (max_output_rel_rmse, "<=", args.max_damped_output_rel_rmse),
    }
    checks = {}
    unmet = {}
    for name, (value, relation, threshold) in measured.items():
        passed = value <= threshold if relation == "<=" else value >= threshold
        checks[name] = bool(passed)
        if not passed:
            unmet[name] = {
                "measured": float(value),
                "relation": relation,
                "threshold": float(threshold),
                "ratio_to_threshold": float(value / threshold) if threshold else None,
            }
    return {
        "passed": all(checks.values()),
        "sample_counts": {"small": small[3], "large": large[3]},
        "top_k": args.top_k,
        "thresholds": {
            "max_principal_angle_deg": args.max_principal_angle_deg,
            "max_projector_distance": args.max_projector_distance,
            "max_eigenvalue_relative_change": args.max_eigenvalue_rel_change,
            "min_relative_eigengap": args.min_relative_eigengap,
            "max_gain_mean_abs_diff": args.max_gain_mean_abs_diff,
            "max_damped_output_rel_rmse": args.max_damped_output_rel_rmse,
        },
        "checks": checks,
        "unmet_checks": unmet,
        "subspace": subspace,
        "damping": damping,
        "z_max_list": z_max_list,
        "max_gain_mean_abs_diff": max_gain_difference,
        "max_damped_output_rel_rmse": max_output_rel_rmse,
        "probe_size": int(probe.shape[0]),
        "probe_source": "last rows of the larger prefix, excluded from both covariance estimates",
    }


def save_final(stats, args: argparse.Namespace, outdir: Path, shards, convergence_reports: dict, final_convergence: dict, stopping_reason: str) -> None:
    mean, vectors, eigenvalues, count = stats
    torch.save(mean.to(torch.float32), outdir / "mean.pt")
    u = vectors.to(torch.float32)
    s = eigenvalues.to(torch.float32)
    torch.save((u, s, u.T.contiguous()), outdir / "covariance.pt")
    first_shard = torch.load(shards[0][2], map_location="cpu", weights_only=True)
    metadata = {
        "model": args.model,
        "sample_count": count,
        "seed_range": [0, count],
        "num_steps": args.num_steps,
        "resolution": args.resolution,
        "latent_shape": list(first_shard.shape[1:]),
        "flat_dim": mean.numel(),
        "covariance_format": "randomized leading eigensystem tuple (U, S, U.T)",
        "rank": args.rank,
        "oversample": args.oversample,
        "power_iters": args.power_iters,
        "projection_seed": args.projection_seed,
        "eigenvalues": s.tolist(),
        "explained_fraction_of_trace": None,
        "basis_source": "unconditional empty-prompt clean latents (guidance_scale=1, DDIM 50 steps, eta=0, leading)",
        "adaptive_sampling": {
            "initial_num": args.initial_num,
            "max_num": args.max_num,
            "comparison_num": args.comparison_num,
            "probe_size": args.probe_size,
            "extension_triggered": stopping_reason != "all initial convergence checks passed",
            "selected_generated_sample_count": count,
            "stopping_reason": stopping_reason,
            "convergence_reports": convergence_reports,
            "final_convergence_passed": final_convergence["passed"],
            "unmet_checks": final_convergence["unmet_checks"],
            "final_convergence": final_convergence,
        },
    }
    (outdir / "stats_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    selected = list(range(args.top_k))
    basis = u[:, selected].contiguous()
    gram = basis.T.to(torch.float64) @ basis.to(torch.float64)
    error = float((gram - torch.eye(args.top_k, dtype=torch.float64)).abs().max())
    if error > 1e-4:
        raise ValueError(f"selected covariance columns have orthonormality error {error:.3e}")
    payload = {
        "U": basis,
        "mean": mean.to(torch.float32),
        "eigenvalues": s[selected],
        "selected": selected,
        "shrink_pcs": f"0-{args.top_k - 1}",
        "flat_dim": mean.numel(),
        "ortho_err": error,
        "source_mean": str((outdir / "mean.pt").resolve()),
        "source_covariance": str((outdir / "covariance.pt").resolve()),
        "source_metadata": metadata,
    }
    basis_path = outdir / f"basis_0-{args.top_k - 1}.pt"
    torch.save(payload, basis_path)
    print(f"saved mean.pt, covariance.pt, stats_metadata.json and {basis_path.name} "
          f"(passed={final_convergence['passed']}, unmet={list(final_convergence['unmet_checks'])})", flush=True)


def main() -> None:
    args = parse_args()
    if not args.comparison_num < args.initial_num < args.max_num:
        raise ValueError("require comparison_num < initial_num < max_num")
    if args.rank < args.top_k + 1:
        raise ValueError("rank must include top_k plus the next eigenvalue for the eigengap")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(args.shard_dir)
    device = torch.device(args.device)
    converged_marker = outdir / f"converged_at_{args.initial_num}"
    extend_marker = outdir / f"extend_to_{args.max_num}"
    initial_report_path = outdir / f"convergence_{args.initial_num}.json"
    final_report_path = outdir / f"convergence_{args.max_num}.json"

    shards = list_shards(shard_dir)
    if args.stage == "initial":
        paths = prefix_paths(shards, args.initial_num)
        comparison_paths = prefix_paths(shards, args.comparison_num)
        fit_paths = prefix_paths(shards, args.initial_num - args.probe_size)
        comparison_stats = estimate_stats(comparison_paths, args, device)
        fit_stats = estimate_stats(fit_paths, args, device)
        probe = load_probe_rows(paths, args.probe_size)
        convergence = assess_convergence(comparison_stats, fit_stats, probe, args)
        initial_report_path.write_text(json.dumps(convergence, indent=2), encoding="utf-8")
        print(json.dumps({"initial_convergence": convergence}, indent=2), flush=True)
        if convergence["passed"]:
            final_stats = estimate_stats(paths, args, device)
            save_final(final_stats, args, outdir, shards, {str(args.initial_num): str(initial_report_path)}, convergence,
                       "all initial convergence checks passed")
            converged_marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
            print(f"converged at {args.initial_num}; marker {converged_marker.name} written")
        else:
            extend_marker.write_text(json.dumps(convergence["unmet_checks"], indent=2) + "\n")
            print(f"initial checks failed ({list(convergence['unmet_checks'])}); extend to {args.max_num}")
        return

    if converged_marker.is_file():
        print(f"{converged_marker.name} exists; final statistics were already saved from {args.initial_num} samples")
        return
    if not initial_report_path.is_file():
        raise FileNotFoundError(f"run --stage initial first ({initial_report_path} missing)")
    initial_convergence = json.loads(initial_report_path.read_text(encoding="utf-8"))
    paths = prefix_paths(shards, args.max_num)
    initial_paths = prefix_paths(shards, args.initial_num)
    fit_paths = prefix_paths(shards, args.max_num - args.probe_size)
    initial_stats = estimate_stats(initial_paths, args, device)
    fit_stats = estimate_stats(fit_paths, args, device)
    probe = load_probe_rows(paths, args.probe_size)
    convergence = assess_convergence(initial_stats, fit_stats, probe, args)
    convergence["initial_stage"] = {
        "passed": initial_convergence["passed"],
        "unmet_checks": initial_convergence.get("unmet_checks", {}),
    }
    final_report_path.write_text(json.dumps(convergence, indent=2), encoding="utf-8")
    print(json.dumps({"extended_convergence": convergence}, indent=2), flush=True)
    final_stats = estimate_stats(paths, args, device)
    reason = (
        "extended stage passed all convergence checks"
        if convergence["passed"]
        else "maximum adaptive stage reached; saved without full convergence (see unmet_checks)"
    )
    save_final(final_stats, args, outdir, shards,
               {str(args.initial_num): str(initial_report_path), str(args.max_num): str(final_report_path)},
               convergence, reason)


if __name__ == "__main__":
    main()
