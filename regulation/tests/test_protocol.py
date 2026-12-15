import copy, json, tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from regbench import ROOT
from regbench.config import cases, get_case
from regbench.guidance import CFGGuidance, APGGuidance
from regbench.cubic import CubicPCDamping
from regbench.cfgpp_core import edm_update, ddim_update
from regbench.schedules import interval_schedule
from regbench.table import validate, render
from regbench.evaluate import pixels
from regbench.metric_core import precision_recall, FeatureAccumulator, frechet_distance
from regbench.io import validated_inputs, atomic_json, digest, finalize


class ProtocolTests(unittest.TestCase):
    def test_grid_and_fixed_coefficients(self):
        c = cases()
        self.assertEqual(len(c), 24)
        self.assertEqual(len({x["id"] for x in c}), 24)
        for model, weight, lam in [
            ("edm2-s", 4, 1.22),
            ("edm2-xxl", 2, 0.6),
            ("dit-xl2", 4, 0.09),
        ]:
            for v in ["base", "ours"]:
                self.assertEqual(get_case(f"{model}__cfgpp__{v}")["coefficient"], lam)
                self.assertEqual(get_case(f"{model}__cfg__{v}")["weight"], weight)
                self.assertEqual(
                    get_case(f"{model}__apg__{v}")["apg"],
                    dict(eta=0.0, radius=2.5, beta=-0.75, momentum_per="eval"),
                )

    def test_apg_projection_and_reset(self):
        dc = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        du = torch.tensor([[0.0, -2.0]], dtype=torch.float64)
        g = APGGuidance(4, eta=0, radius=0, beta=-0.75)
        self.assertTrue(
            torch.equal(g(dc, du), torch.tensor([[1.0, 6.0]], dtype=torch.float64))
        )
        self.assertTrue(
            torch.equal(g(dc, du), torch.tensor([[1.0, 1.5]], dtype=torch.float64))
        )
        g.reset()
        self.assertTrue(
            torch.equal(g(dc, du), torch.tensor([[1.0, 6.0]], dtype=torch.float64))
        )
        self.assertTrue(torch.equal(CFGGuidance(1)(dc, du), dc))

    def test_cubic_preserves_orthogonal_component_and_uses_normalized_dose(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "basis.pt"
            torch.save(
                dict(
                    U=torch.tensor([[1.0], [0.0]], dtype=torch.float64),
                    mean=torch.zeros(2),
                    eigenvalues=torch.tensor([4.0]),
                    selected=[0],
                    shrink_pcs="0",
                ),
                p,
            )
            op = CubicPCDamping(
                str(p),
                2.0,
                torch.device("cpu"),
                2,
                torch.tensor([5.0, 2.0, 1.0]),
                [1, 2],
            )
            x = torch.tensor([[20.0, 7.0]], dtype=torch.float64)
            self.assertTrue(torch.equal(op(x, 0), x))
            y = op(op(x, 1), 2)
            # c^-2 accumulates to c_initial^-2 + 1/(z_max^2*s_reference^2).
            expected = 1 / np.sqrt(1 / 400 + 1 / (4 * 5))
            self.assertAlmostEqual(y[0, 0].item(), expected, places=10)
            self.assertEqual(y[0, 1].item(), 7.0)
            self.assertGreater(y[0, 0].item(), 0.0)

    def test_cfgpp_unconditional_renoising(self):
        x = torch.tensor([3.0])
        dc = torch.tensor([2.0])
        du = torch.tensor([1.0])
        self.assertEqual(
            edm_update(x, dc, du, 2.0, 1.0, guidance=0.6).item(),
            torch.tensor(2.6).item(),
        )
        self.assertEqual(
            edm_update(x, dc, du, 2.0, 0.0, guidance=0.6).item(),
            torch.tensor(1.6).item(),
        )
        from diffusers import DDIMScheduler

        s = DDIMScheduler(num_train_timesteps=1000, clip_sample=False)
        s.set_timesteps(250)
        t = s.timesteps[20]
        ec = torch.ones(1, 4, 2, 2) * 0.4
        eu = torch.ones_like(ec) * 0.1
        x = torch.ones_like(ec) * 0.7
        guided = eu + 0.09 * (ec - eu)
        a = s.alphas_cumprod[t]
        ap = s.alphas_cumprod[t - 4]
        x0 = (x - (1 - a).sqrt() * guided) / a.sqrt()
        expected = ap.sqrt() * x0 + (1 - ap).sqrt() * eu
        torch.testing.assert_close(ddim_update(s, x, ec, eu, t, 0.09), expected)

    def test_interval_boundaries(self):
        for model in ["edm2-s", "edm2-xxl"]:
            d = interval_schedule(model)
            self.assertEqual(d["active_steps"], list(range(13, 20)))
            self.assertAlmostEqual(d["sigma_hi"], 4.999111350343298)
        d = interval_schedule("dit-xl2")
        self.assertEqual(len(d["timesteps"]), 250)
        self.assertLess(abs(d["sigma_hi"] - 1.23), 0.02)
        self.assertLess(abs(d["sigma_lo"] - 0.45), 0.02)
        self.assertNotIn(0, d["active_steps"])

    def test_pixel_thresholds_and_averaging(self):
        x = torch.tensor(
            [[[[249, 249, 249], [6, 6, 6], [248, 249, 249], [0, 0, 255]]]],
            dtype=torch.uint8,
        )
        f, s = pixels(x)
        self.assertEqual(f.item(), 0.5)
        self.assertAlmostEqual(s.item(), (1 / 249 + 1) / 4, places=6)
        self.assertAlmostEqual(max(f.item() - 0.1, 0), 0.4)

    def test_metrics_on_analytic_features(self):
        x = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]])
        p, r = precision_recall(x, x, k=3, chunk=2)
        self.assertEqual((p, r), (1.0, 1.0))
        a = FeatureAccumulator(2, torch.device("cpu"))
        a.add(x[:2])
        a.add(x[2:])
        mu, cov = a.finalize()
        np.testing.assert_allclose(mu, x.numpy().mean(0), atol=1e-7)
        np.testing.assert_allclose(cov, np.cov(x.numpy(), rowvar=False), atol=1e-12)
        self.assertAlmostEqual(frechet_distance(mu, cov, mu, cov), 0.0, places=10)

    def test_full_table_and_rejection_of_8k(self):
        rows = json.loads((ROOT / "results/reference_50k.json").read_text())
        r = validate(rows)
        self.assertEqual(f"{r['edm2-xxl__cfgpp__base']['recall']:.2f}", "0.40")
        self.assertEqual(f"{r['edm2-xxl__cfgpp__ours']['recall']:.2f}", "0.39")
        self.assertIn("24.65", render(rows))
        bad = copy.deepcopy(rows)
        bad[0]["n"] = 8000
        with self.assertRaises(ValueError):
            validate(bad)
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        with self.assertRaises(ValueError):
            validate(rows[:-1] + [rows[0]])

    def test_smoke_is_never_a_full_evaluation(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            atomic_json(p / "config.json", dict(protocol="smoke", n=1))
            atomic_json(p / "completion.json", dict(complete=True))
            with self.assertRaises(ValueError):
                validated_inputs(p)
            with self.assertRaises(ValueError):
                finalize(p)


if __name__ == "__main__":
    unittest.main()
