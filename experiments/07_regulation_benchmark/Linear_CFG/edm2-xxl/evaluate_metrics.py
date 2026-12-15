#!/usr/bin/env python3
from pathlib import Path
import runpy

runpy.run_path(str(Path('/path/to/workspace/Linear_CFG/edm2-xxl/evaluate_metrics.py').parents[1] / "common_50k" / "evaluate_metrics.py"), run_name="__main__")
