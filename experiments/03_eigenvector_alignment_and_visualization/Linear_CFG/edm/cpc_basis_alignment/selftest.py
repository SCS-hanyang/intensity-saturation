#!/usr/bin/env python3
"""Synthetic regression tests for CPC alignment metrics."""

from __future__ import annotations

import math

import torch

from cpc_metrics import (
    directional_offdiag_from_overlap,
    exact_commutator_score,
    lowrank_commutator_from_overlap,
    topk_alignment_metrics,
)


def random_orthogonal(d: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=generator, dtype=torch.float64))
    return Q


def covariance(U: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
    return U @ torch.diag(S) @ U.T


def check_interval_contains_exact(Ua, a, Ub, b) -> None:
    M = Ua.T @ Ub
    estimate = lowrank_commutator_from_overlap(M, a, b, a.numel(), b.numel())
    exact = exact_commutator_score(covariance(Ua, a), covariance(Ub, b))
    # The low-rank identity subtracts two O(||AB||_F^2) terms. Exact shared
    # bases therefore leave a few 1e-9 of float64 cancellation residue.
    assert abs(estimate["point"] - exact) < 1e-8, (estimate, exact)
    assert estimate["lower"] - 1e-8 <= exact <= estimate["upper"] + 1e-8


def main() -> None:
    d = 24
    k = 5
    Q = random_orthogonal(d, 0)
    a = torch.linspace(30, 1, d, dtype=torch.float64)
    b = torch.linspace(25, 0.5, d, dtype=torch.float64)

    # Exact shared basis.
    check_interval_contains_exact(Q, a, Q, b)
    M = Q.T @ Q
    shared = lowrank_commutator_from_overlap(M, a, b, d, d)
    assert shared["point"] < 1e-8
    offdiag = directional_offdiag_from_overlap(M, b, d)
    assert offdiag["point"] < 1e-10
    metrics, _ = topk_alignment_metrics(Q, a, Q, b, k, 10, [8.0], 0.01)
    assert abs(metrics["subspace_overlap"] - 1) < 1e-10
    assert metrics["operator"]["8"]["c_in_u_diagonal_action_error"] < 1e-10

    # A non-commuting two-dimensional rotation.
    angle = math.radians(32)
    R = torch.eye(d, dtype=torch.float64)
    R[:2, :2] = torch.tensor(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]],
        dtype=torch.float64,
    )
    Qr = Q @ R
    check_interval_contains_exact(Q, a, Qr, b)
    rotated = lowrank_commutator_from_overlap(Q.T @ Qr, a, b, d, d)
    assert rotated["point"] > 1e-5

    # Rotation inside a degenerate eigenspace is not a CPC violation.  Individual
    # saved vectors differ, while the covariance operators still commute.
    a_deg = a.clone()
    a_deg[:2] = 30
    degenerate_exact = exact_commutator_score(covariance(Q, a_deg), covariance(Qr, b))
    assert degenerate_exact < 1e-10
    degenerate = lowrank_commutator_from_overlap(Q.T @ Qr, a_deg, b, d, d)
    assert degenerate["point"] < 1e-8

    # Spectral permutation: best-match ranks recover shared directions even when
    # same-rank cosines do not.
    permutation = torch.arange(d)
    permutation[:4] = torch.tensor([2, 3, 0, 1])
    Up = Q[:, permutation]
    bp = b[permutation]
    perm_metrics, _ = topk_alignment_metrics(Q, a, Up, bp, 4, 8, [8.0], 0.01)
    assert all(row["best_other_cosine"] > 1 - 1e-10 for row in perm_metrics["individual_conditional"])

    print("CPC metric self-test passed")


if __name__ == "__main__":
    main()

