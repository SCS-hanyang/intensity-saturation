"""Download exact public checkpoints and verify their recorded SHA-256 hashes."""

import argparse, json, os, shutil, urllib.request
from pathlib import Path
from . import ROOT
from .io import sha, atomic_json

EDM_FILES = [
    "edm2-img512-s-2147483-0.070.pkl",
    "edm2-img512-s-uncond-2147483-0.070.pkl",
    "edm2-img512-xxl-0939524-0.015.pkl",
    "edm2-img512-xs-uncond-2147483-0.015.pkl",
]
URLS = {
    name: "https://nvlabs-fi-cdn.nvidia.com/edm2/posthoc-reconstructions/" + name
    for name in EDM_FILES
}
URLS.update(
    {
        "inception-2015-12-05.pkl": "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl",
        "img512.pkl": "https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl",
        "dinov2_vitl14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
    }
)
SNAPSHOTS = {
    "DiT-XL-2-512": (
        "facebook/DiT-XL-2-512",
        "101a3d462b22d64c4afdd4d0c8c59a2c0b961b99",
    ),
    "sd-vae-ft-mse": (
        "stabilityai/sd-vae-ft-mse",
        "31f26fdeee1355a5c34592e401dd41e45d25a493",
    ),
}


def download(url, target):
    if target.exists():
        return
    tmp = target.with_suffix(target.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 << 20)
    os.replace(tmp, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", default="checkpoints")
    p.add_argument("--evaluation", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    target = Path(a.target).resolve()
    target.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "assets/checkpoint_hashes.json").read_text())
    names = list(EDM_FILES) + list(SNAPSHOTS)
    if a.evaluation:
        names += [
            "inception-2015-12-05.pkl",
            "img512.pkl",
            "dinov2_vitl14_pretrain.pth",
            "HPS_v2.1_compressed.pt",
        ]
    if not a.verify_only:
        from huggingface_hub import snapshot_download, hf_hub_download

        for name in names:
            print("preparing", name, flush=True)
            if name in URLS:
                download(URLS[name], target / name)
            elif name in SNAPSHOTS:
                repo, revision = SNAPSHOTS[name]
                snapshot_download(
                    repo,
                    revision=revision,
                    local_dir=target / name,
                    allow_patterns=list(manifest[name]),
                )
            else:
                path = hf_hub_download(
                    "xswu/HPSv2",
                    name,
                    revision="697403c78157020a1ae59d23f111aa58ced35b0a",
                )
                if not (target / name).exists():
                    shutil.copyfile(path, target / name)
    verified = {}
    for name in names:
        for rel, expected in manifest[name].items():
            path = target / name / rel if rel else target / name
            if not path.is_file() or sha(path) != expected:
                raise ValueError(f"Checkpoint hash mismatch or missing file: {path}")
            verified[str(path.relative_to(target))] = expected
    atomic_json(target / "verified.json", verified)
    print("All selected assets match recorded hashes.")


if __name__ == "__main__":
    main()
