"""Reproducible generation and evaluation for the 24 paper configurations."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# EDM2 pickles import these original module names. No external checkout is needed.
for component in ("edm2", "dit", "dinov2"):
    path = str(Path(__file__).resolve().parent / "vendor" / component)
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("XFORMERS_DISABLED", "1")
__version__ = "1.0.0"
