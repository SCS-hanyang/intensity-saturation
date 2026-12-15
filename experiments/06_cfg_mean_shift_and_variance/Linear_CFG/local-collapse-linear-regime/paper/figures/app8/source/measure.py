#!/usr/bin/env python3
"""Per-sample saturation counts and top-eigenvector projections for w1/w2/w3 CFG samples.

For each of the 50 classes that hold cfg_samples/cfg/{w1,w2,w2.5,w3,w3.5} we read the
final images of w1, w2 and w3 (10,000 seeds each, seed-aligned) and cache, per sample:
  * ris/white/black saturated pixel counts (alpha = 0.95, all three RGB channels)
  * projections of the class-mean-centred final image onto the top-25 covariance
    eigenvectors (same cached basis used by ris_and_initial_noise_correlation).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app8/source/measure.py').parent
DATA = Path("/path/to/outputs/Covariance_ImageNetGenerated")
BASIS_CACHE = Path("/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/results/cache")
OUT = ROOT / "data/cache"
WEIGHTS = ("w1", "w2", "w3")
REQUIRED = ("w1", "w2", "w2.5", "w3", "w3.5")
ALPHA = 0.95
NPIX = 64 * 64
DIM = 3 * 64 * 64
TOPK = 25


def discover_classes() -> list[int]:
    classes = []
    for root in DATA.glob("class_*"):
        if all((root / f"cfg_samples/cfg/{w}/final.npy").is_file() for w in REQUIRED):
            classes.append(int(root.name.split("_")[1]))
    return sorted(classes)


def load_mean(cid: int) -> np.ndarray:
    m = torch.load(DATA / f"class_{cid}/mean.pt", map_location="cpu")
    if isinstance(m, dict):
        m = next(iter(m.values()))
    m = torch.as_tensor(m).reshape(-1).to(torch.float32)
    assert m.numel() == DIM
    return m.numpy()


def load_basis(cid: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(BASIS_CACHE / f"class_{cid:03d}_top25.npz") as d:
        basis = d["basis"].astype(np.float32)
        eig = d["eigenvalues"].astype(np.float64)
        err = float(d["orthogonality_error"])
    assert basis.shape == (DIM, TOPK) and eig.shape == (TOPK,) and err < 2e-2
    assert np.all(np.diff(eig) <= 1e-6 * eig[0]), "eigenvalues must be descending"
    return basis, eig


def signature(path: Path) -> dict:
    st = path.stat()
    return dict(path=str(path), size=st.st_size, mtime_ns=st.st_mtime_ns)


def measure_class(cid: int, device: str, batch: int = 500) -> Path:
    out = OUT / f"class_{cid:03d}.npz"
    paths = {w: DATA / f"class_{cid}/cfg_samples/cfg/{w}/final.npy" for w in WEIGHTS}
    sigs = {w: signature(p) for w, p in paths.items()}
    if out.is_file():
        with np.load(out, allow_pickle=False) as d:
            if json.loads(str(d["source_signatures"])) == sigs:
                return out
    metadata_verified = True
    for w in WEIGHTS:
        mp = paths[w].parent / "meta.json"
        if not mp.is_file():          # classes 534/535/555 were stored without meta.json
            metadata_verified = False
            continue
        meta = json.loads(mp.read_text())
        assert meta["class_idx"] == cid and float(meta["weight"]) == float(w[1:])
        assert meta["n_samples"] == 10000 and meta["mode"] == "cfg"
    cp = DATA / f"class_{cid}/cfg_samples/config.json"
    if cp.is_file():
        config = json.loads(cp.read_text())
        assert config["seeds"] == {"start": 0, "end": 9999, "n": 10000}
        assert config["num_steps"] == 32 and config["sigma_max"] == 80.0 and config["rho"] == 7.0
    else:
        metadata_verified = False

    mean = torch.from_numpy(load_mean(cid)).to(device)
    basis_np, eig = load_basis(cid)
    basis = torch.from_numpy(basis_np).to(device)
    n = 10000
    counts = np.zeros((len(WEIGHTS), n, 3), np.int32)   # ris, white, black
    proj = np.zeros((len(WEIGHTS), n, TOPK), np.float32)
    for wi, w in enumerate(WEIGHTS):
        arr = np.load(paths[w], mmap_mode="r")
        assert arr.shape == (n, 3, 64, 64) and arr.dtype == np.float16
        for s in range(0, n, batch):
            x = torch.from_numpy(np.ascontiguousarray(arr[s:s + batch])).to(device).float()
            assert torch.isfinite(x).all()
            counts[wi, s:s + batch, 0] = (x.abs() > ALPHA).all(1).sum((1, 2)).cpu().numpy()
            counts[wi, s:s + batch, 1] = (x > ALPHA).all(1).sum((1, 2)).cpu().numpy()
            counts[wi, s:s + batch, 2] = (x < -ALPHA).all(1).sum((1, 2)).cpu().numpy()
            proj[wi, s:s + batch] = ((x.reshape(len(x), DIM) - mean) @ basis).cpu().numpy()
    assert (counts[..., 1:].sum(-1) <= counts[..., 0]).all() and (counts <= NPIX).all()
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, class_idx=cid, seeds=np.arange(n), weights=np.array(WEIGHTS), alpha=ALPHA,
        count_columns=np.array(["ris", "white", "black"]), counts=counts,
        projection=proj, eigenvalues=eig, top_ranks=np.arange(1, TOPK + 1),
        metadata_verified=metadata_verified,
        projection_definition="u_k^T (x_final - mu_class); u_k = k-th leading covariance eigenvector",
        source_signatures=json.dumps(sigs, sort_keys=True),
    )
    tmp.rename(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    classes = discover_classes()
    assert len(classes) == 50, len(classes)
    t0 = time.time()
    for i, cid in enumerate(classes):
        p = measure_class(cid, args.device)
        print(f"[{i + 1:2d}/50] class {cid:3d} -> {p.name}  ({time.time() - t0:6.1f}s)", flush=True)
    (ROOT / "data/classes.json").write_text(json.dumps(dict(classes=classes, n=len(classes)), indent=1))


if __name__ == "__main__":
    main()
