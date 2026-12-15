#!/usr/bin/env python3
"""Small deterministic tests for masks and statistical helpers."""

from __future__ import annotations

import numpy as np
import torch

try:
    from .aggregate import (
        ClassPayload,
        binary_auc,
        combined_bin_rows,
        fit_u_shape,
        per_class_metrics,
        rankdata,
        risk_metrics,
        spearman,
        two_way_bootstrap,
    )
    from .analyze import make_latents, ris_counts
except ImportError:
    from aggregate import (
        ClassPayload,
        binary_auc,
        combined_bin_rows,
        fit_u_shape,
        per_class_metrics,
        rankdata,
        risk_metrics,
        spearman,
        two_way_bootstrap,
    )
    from analyze import make_latents, ris_counts


def test_ris_masks() -> None:
    images = torch.zeros((4, 3, 2, 2), dtype=torch.float32)
    images[0, :, 0, 0] = 0.96
    images[1, :, 0, 0] = torch.tensor([0.96, -0.96, 0.96])
    images[2, :, 0, 0] = -0.96
    images[3, :, 0, 0] = 0.95
    absolute, same, black, white = ris_counts(images, (0.95,))
    np.testing.assert_array_equal(absolute.numpy(), np.asarray([[1, 1, 1, 0]]))
    np.testing.assert_array_equal(same.numpy(), np.asarray([[1, 0, 1, 0]]))
    np.testing.assert_array_equal(black.numpy(), np.asarray([[0, 0, 1, 0]]))
    np.testing.assert_array_equal(white.numpy(), np.asarray([[1, 0, 0, 0]]))


def test_seed_reproduction() -> None:
    first = make_latents((0, 1, 2))
    second = make_latents((0, 1, 2))
    torch.testing.assert_close(first, second, rtol=0.0, atol=0.0)
    assert not torch.equal(first[0], first[1])


def test_rank_helpers() -> None:
    ranks = rankdata(np.asarray([0.0, 1.0, 1.0, 3.0]))
    np.testing.assert_allclose(ranks, np.asarray([1.0, 2.5, 2.5, 4.0]))
    x = np.arange(20, dtype=np.float64)
    assert np.isclose(spearman(x, x), 1.0)
    outcome = x >= 10
    assert np.isclose(binary_auc(x, outcome), 1.0)


def test_tail_and_u_shape() -> None:
    z = np.linspace(-3.0, 3.0, 1001)
    event = np.abs(z) > 1.75
    metrics = risk_metrics(np.abs(z), event, 2.0)
    assert metrics["risk_ratio"] > 10.0
    _, beta_z, beta_z2, _ = fit_u_shape(z, event)
    assert abs(beta_z) < beta_z2
    assert beta_z2 > 0.0


def test_aggregate_pipeline() -> None:
    rng = np.random.default_rng(1234)
    payloads = []
    for class_idx in range(3):
        z_top = rng.normal(size=(300, 5))
        noise = rng.normal(scale=0.01, size=300)
        coverage = np.clip(0.01 + 0.035 * z_top[:, 0] ** 2 + noise, 0.0, 1.0)
        payloads.append(
            ClassPayload(
                class_idx=class_idx,
                seeds=np.arange(300),
                z_top=z_top,
                z_lower=rng.normal(size=(300, 5)),
                z_random=rng.normal(size=(300, 5)),
                top_ranks=np.arange(1, 6),
                lower_ranks=np.arange(21, 26),
                coverage=coverage,
                event=coverage >= 0.10,
            )
        )
    direction, tail = per_class_metrics(payloads)
    assert len(direction) == 3 * 15
    assert len(tail) == 3 * 15 * 4
    curve, top_tail, combined_tail = two_way_bootstrap(payloads, 10, 99)
    assert len(curve) == 5 * 14
    assert len(top_tail) == 5 * 4
    assert len(combined_tail) == 4 + 5
    _, combined_bins = combined_bin_rows(payloads)
    assert set(combined_bins["score"]) == {"top5_max", "top5_l2"}


def main() -> int:
    test_ris_masks()
    test_seed_reproduction()
    test_rank_helpers()
    test_tail_and_u_shape()
    test_aggregate_pipeline()
    print("selftest passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
