#!/usr/bin/env python3
from pathlib import Path
import runpy

runpy.run_path(str(Path('/path/to/workspace/Linear_CFG/edm2-xxl/evaluate_hps_clipiqa.py').parents[1] / "edm2" / "evaluate_hps_clipiqa.py"), run_name="__main__")
