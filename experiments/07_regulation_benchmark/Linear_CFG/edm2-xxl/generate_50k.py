#!/usr/bin/env python3
"""Six-method EDM2-XXL entry point, using the tested EDM2 Heun implementation."""

import sys
from pathlib import Path

EDM2 = Path('/path/to/workspace/Linear_CFG/edm2-xxl/generate_50k.py').parents[1] / "edm2"
sys.path.insert(0, str(EDM2))
import generate_50k_variants as core  # noqa: E402

core.METHODS = [
    core._method("cfg_only", "cfg", "none"),
    core._method("apg_only", "apg", "none"),
    core._method("cfg_cubic_z2", "cfg", "cubic", z_max=2.0),
    core._method("cfg_cubic_z3", "cfg", "cubic", z_max=3.0),
    core._method("apg_cubic_z2", "apg", "cubic", z_max=2.0),
    core._method("apg_cubic_z3", "apg", "cubic", z_max=3.0),
]

if __name__ == "__main__":
    core.main()
