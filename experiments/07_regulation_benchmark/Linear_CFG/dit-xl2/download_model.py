#!/usr/bin/env python3
"""Save the complete official diffusers DiT-XL/2-512 model in this folder."""
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path('/path/to/workspace/Linear_CFG/dit-xl2/download_model.py').parent / "pretrained" / "DiT-XL-2-512"
snapshot_download("facebook/DiT-XL-2-512", local_dir=target)
print(target)
