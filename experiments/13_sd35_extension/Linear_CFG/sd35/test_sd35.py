"""CPU checks for the SD-3.5 method table and the rectified-flow cubic operator."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import torch

from .common import METHODS, CubicPCDamping, flow_sigmas


class FakeFlowScheduler:
    """Mimics FlowMatchEulerDiscreteScheduler.sigmas / timesteps for 4 steps."""

    def __init__(self) -> None:
        self.timesteps = torch.tensor([1000.0, 800.0, 500.0, 200.0])
        self.sigmas = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0])


def make_basis(path: Path, dim: int = 12, pcs: int = 3) -> None:
    q, _ = torch.linalg.qr(torch.randn(dim, pcs, dtype=torch.float64))
    torch.save(
        {
            "U": q.float(),
            "mean": torch.zeros(dim),
            "eigenvalues": torch.tensor([9.0, 4.0, 1.0]),
            "selected": list(range(pcs)),
            "source_metadata": {"model": "m", "num_steps": 4},
        },
        path,
    )


def test_method_order() -> None:
    assert [method["name"] for method in METHODS] == ["cfg", "cfg_cubic_z15", "cfg_cubic_z2", "cfg_cubic_z25"]
    assert [method["z_max"] for method in METHODS] == [None, 1.5, 2.0, 2.5]


def test_flow_sigma_coordinates() -> None:
    sigma, one_minus_t = flow_sigmas(FakeFlowScheduler(), torch.device("cpu"))
    assert math.isinf(float(sigma[0]))
    torch.testing.assert_close(one_minus_t, torch.tensor([0.0, 0.2, 0.5, 0.8], dtype=torch.float64))
    torch.testing.assert_close(sigma[1:], torch.tensor([4.0, 1.0, 0.25], dtype=torch.float64))


def test_damping_first_step_excluded_and_weights_normalized() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        basis = Path(tmp) / "basis.pt"
        make_basis(basis)
        damping = CubicPCDamping(str(basis), 2.0, FakeFlowScheduler(), torch.device("cpu"),
                                 expected_model="m", expected_num_steps=4)
        assert damping.active_steps == [1, 2, 3]
        # weights normalized so that sum_i w_i * s_ref^2 / s_i^2 = 1 for every PC
        weighted = (damping.weights * damping.scale_sq[-1:, :] / damping.scale_sq).sum(dim=0)
        torch.testing.assert_close(weighted, torch.ones(3, dtype=torch.float64))
        x = torch.randn(2, 12)
        assert torch.equal(damping(x.clone(), 0), x)


def test_damping_shrinks_only_selected_directions_and_maps_back() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        basis = Path(tmp) / "basis.pt"
        make_basis(basis)
        damping = CubicPCDamping(str(basis), 2.0, FakeFlowScheduler(), torch.device("cpu"))
        U = damping.U
        step = 2  # t = 0.5, one_minus_t = 0.5, sigma = 1
        x_sigma = 30.0 * U[:, 0] + 0.1 * U[:, 2]
        orth = torch.randn(12, dtype=torch.float64)
        orth = orth - U @ (U.T @ orth)
        x_sigma = x_sigma + orth
        x_t = (x_sigma * 0.5).reshape(1, -1).float()
        y_t = damping(x_t.clone(), step)
        y_sigma = y_t.double().reshape(-1) / 0.5
        # orthogonal complement untouched
        torch.testing.assert_close(y_sigma - U @ (U.T @ y_sigma), orth, atol=1e-4, rtol=1e-4)
        c_in = U.T @ x_sigma
        c_out = U.T @ y_sigma
        # big coefficient on PC0 shrinks, tiny coefficient on PC2 essentially unchanged
        assert c_out[0] < 0.9 * c_in[0] and c_out[0] > 0
        assert abs(float(c_out[2] - c_in[2])) < 1e-3
        # gain formula
        row = damping.step_to_row[step]
        z_sq = c_in.square() / damping.scale_sq[row]
        gain = torch.rsqrt(1.0 + damping.two_alpha_w[row] * z_sq)
        torch.testing.assert_close(c_out, gain * c_in, atol=1e-4, rtol=1e-4)
        assert damping.stats()["applications"] == 1


def test_step_mismatch_rejected() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        basis = Path(tmp) / "basis.pt"
        make_basis(basis)
        try:
            CubicPCDamping(str(basis), 2.0, FakeFlowScheduler(), torch.device("cpu"), expected_num_steps=40)
        except ValueError as error:
            assert "differ" in str(error)
        else:
            raise AssertionError("expected a step-count mismatch error")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
