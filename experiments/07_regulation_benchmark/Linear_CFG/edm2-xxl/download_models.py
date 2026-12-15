#!/usr/bin/env python3
"""Download the exact EDM2-XXL guided pair into this experiment directory."""

from pathlib import Path
from urllib.request import urlopen

ROOT = "https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions"
FILES = (
    "edm2-img512-xxl-0939524-0.015.pkl",
    "edm2-img512-xs-uncond-2147483-0.015.pkl",
)


def main() -> None:
    target = Path('/path/to/workspace/Linear_CFG/edm2-xxl/download_models.py').parent / "pretrained"
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        out = target / name
        if out.is_file() and out.stat().st_size > 0:
            print(f"exists: {out}")
            continue
        partial = out.with_suffix(out.suffix + ".partial")
        print(f"downloading {ROOT}/{name} -> {out}", flush=True)
        with urlopen(f"{ROOT}/{name}") as src, partial.open("wb") as dst:
            while block := src.read(8 << 20):
                dst.write(block)
        partial.replace(out)
        print(f"saved {out} ({out.stat().st_size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
