#!/usr/bin/env python3
"""SD-1.5 generation at CFG weight 12.5 (cfg, apg, cfgpp, interval; base and ours).

Adds the w=12.5 runs to methods.METHODS / methods.RUNS at import time and calls generate.main(),
so generate.py / methods.py / common.py stay byte-identical (their code_sha256 guards the resumable
w=7.5 runs). The full spec of each run is written to config_shard*.json ("method").
  cfg      : w = 12.5
  apg      : w = 12.5, eta = 0, r = 12.5 (r = w, SDXL ratio in APG paper), beta = -0.75
  cfgpp    : lambda = 1.0 (CFG++ Table 1, SD v1.5: omega = 12.5 <-> lambda = 1.0)
  interval : w = 12.5, sigma in (0.28, 5.42]
"""
from __future__ import annotations

from . import methods

W = 12.5
EXTRA = {
    "cfg_w12p5": {"kind": "cfg", "weight": W},
    "apg_w12p5": {"kind": "apg", "weight": W, "eta": 0.0, "radius": 12.5, "beta": -0.75},
    "cfgpp_l1p0": {"kind": "cfgpp", "lambda": 1.0},
    "interval_w12p5": {"kind": "interval", "weight": W, "sigma_lo": methods.INTERVAL_SIGMA[0],
                       "sigma_hi": methods.INTERVAL_SIGMA[1]},
}
RUNS_W12P5 = [f"{name}__{variant}" for name in EXTRA for variant in ("base", "ours")]
methods.METHODS.update(EXTRA)
methods.RUNS.extend(r for r in RUNS_W12P5 if r not in methods.RUNS)

from . import generate  # noqa: E402  (after the registry update; argparse choices = methods.RUNS)

if __name__ == "__main__":
    generate.main()
