"""Recompute the matched 50-class inputs from raw data."""
from pathlib import Path
import runpy
runpy.run_path(str(Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app16/source/prepare_inputs.py').with_name('recompute_50classes.py')),run_name='__main__')
