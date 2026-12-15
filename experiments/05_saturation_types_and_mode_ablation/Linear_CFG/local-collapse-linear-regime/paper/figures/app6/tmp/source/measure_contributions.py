#!/usr/bin/env python3
"""Eigenmode contributions to saturated-region magnitude as a function of CFG weight.

For every class with cached CFG samples at all requested weights, each raw generated
image x (float16 final.npy, no clipping) is decomposed in the fixed class covariance
eigenmodes u_1..u_5 (same normalized basis as Figure 4.3 / app3).  With the saturated
region R = {pixels with |x| > 0.95 in all three channels},

    a_i  = u_i^T x
    S_ni = a_i * sum_{R} sign(x) u_i          (signed contribution of mode i inside R)
    D_n  = sum_{R} |x|                        (actual saturated magnitude)

and, because the eigenvectors form a complete orthonormal basis, sum_i S_ni = D_n.
Per (class, weight) the script caches counts (RIS, white, black pixels), S_n1..S_n5 and
D_n for all 10,000 seeds under ``data/cache``.  ``plot_contributions.py`` builds the
cohort summaries and figures from those caches.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

SOURCE = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app6/tmp/source/measure_contributions.py').parent
DATA_ROOT = Path("/path/to/outputs/Covariance_ImageNetGenerated")
BASIS_ROOT = Path("/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/results/cache")
W1_REFERENCE = Path("/path/to/workspace/Linear_CFG/edm/centered_eigenmode_ablation/results/"
                    "original_projection_ris/cache/w1_ris_top5_magnitude_contribution_ratio10pct")
WEIGHTS = (1., 2., 2.5, 3., 3.5)
ALPHA = .95
N_MODES = 5
SCHEMA = 1


def wtag(w):
    return f"w{w:g}"


def signatures(paths):
    return [dict(path=str(Path(p).resolve()), size=Path(p).stat().st_size,
                 mtime_ns=Path(p).stat().st_mtime_ns) for p in paths]


def complete_classes(weights):
    classes = []
    for p in DATA_ROOT.glob("class_*"):
        cid = int(p.name.split("_")[1])
        if all((p / f"cfg_samples/cfg/{wtag(w)}/final.npy").is_file() for w in weights):
            classes.append(cid)
    return sorted(classes)


def load_basis(cid):
    with np.load(BASIS_ROOT / f"class_{cid:03d}_top25.npz") as d:
        u = d["basis"][:, :N_MODES].astype(np.float64)
    # Same convention as plot_w1_ris_mode_contribution.py: normalize each stored direction.
    u /= np.linalg.norm(u, axis=0)
    np.testing.assert_allclose(u.T @ u, np.eye(N_MODES), atol=1e-4)
    return u


def measure(task):
    cid, w, batch = task
    image_path = DATA_ROOT / f"class_{cid}/cfg_samples/cfg/{wtag(w)}/final.npy"
    meta_path = image_path.parent / "meta.json"
    config_path = image_path.parents[2] / "config.json"
    basis_path = BASIS_ROOT / f"class_{cid:03d}_top25.npz"
    # Three classes (534, 535, 555) have neither meta.json nor config.json; the array shape
    # (10000, 3, 64, 64) is still asserted and the seed range is recorded as unverified.
    sources = [image_path, basis_path] + [q for q in (meta_path, config_path) if q.is_file()]
    signature = signatures(sources)
    cache = SOURCE / "data/cache" / f"class_{cid:03d}_{wtag(w)}.npz"
    if cache.exists():
        with np.load(cache) as d:
            if int(d["schema"]) == SCHEMA and json.loads(str(d["sources"])) == signature:
                return cid, w, "cached"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        assert meta["class_idx"] == cid and float(meta["weight"]) == w and meta["n_samples"] == 10000
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        assert config["class_idx"] == cid and w in [float(v) for v in config["cfg_weights"]]
        assert config["n_samples"] == 10000 and config["seeds"]["start"] == 0 and config["seeds"]["end"] == 9999
    u = load_basis(cid)
    images = np.load(image_path, mmap_mode="r")
    assert images.shape == (10000, 3, 64, 64) and images.dtype == np.float16
    counts = np.zeros((10000, 3), dtype=np.int64)
    signed = np.zeros((10000, N_MODES), dtype=np.float64)
    denominator = np.zeros(10000, dtype=np.float64)
    checked = False
    for start in range(0, 10000, batch):
        stop = min(start + batch, 10000)
        original = np.asarray(images[start:stop], dtype=np.float32)
        assert np.isfinite(original).all()
        ris = (np.abs(original) > ALPHA).all(axis=1)
        counts[start:stop] = np.stack((ris.sum((1, 2)), (original > ALPHA).all(1).sum((1, 2)),
                                       (original < -ALPHA).all(1).sum((1, 2))), axis=1)
        keep = counts[start:stop, 0] > 0
        if not keep.any():
            continue
        ids = start + np.flatnonzero(keep)
        x = original[keep].reshape(-1, 12288).astype(np.float64)
        region = np.broadcast_to(ris[keep, None], (len(x), 3, 64, 64)).reshape(-1, 12288)
        coefficients = x @ u
        s = coefficients * ((np.sign(x) * region) @ u)
        d = (np.abs(x) * region).sum(axis=1)
        assert (d > 0).all()
        if not checked:
            explicit = np.stack([(np.sign(x) * region * coefficients[:, i, None] * u[:, i]).sum(1)
                                 for i in range(N_MODES)], axis=1)
            np.testing.assert_allclose(s, explicit, atol=1e-8, rtol=1e-10)
            residual = x - coefficients @ u.T
            np.testing.assert_allclose(s.sum(1) + (np.sign(x) * residual * region).sum(1), d,
                                       atol=1e-8, rtol=1e-10)
            checked = True
        signed[ids], denominator[ids] = s, d
    np.testing.assert_array_equal(denominator > 0, counts[:, 0] > 0)
    assert counts[:, 1].max() <= counts[:, 0].max() and (counts[:, 1] + counts[:, 2] <= counts[:, 0]).all()
    if w == 1. and (W1_REFERENCE / f"class_{cid:03d}.npz").is_file():
        # Independent earlier measurement of the same w=1 images: must agree exactly.
        with np.load(W1_REFERENCE / f"class_{cid:03d}.npz") as ref:
            np.testing.assert_array_equal(ref["counts"], counts)
            np.testing.assert_allclose(ref["signed"], signed, atol=1e-6, rtol=1e-9)
            np.testing.assert_allclose(ref["denominator"], denominator, atol=1e-6, rtol=1e-9)
        status = "measured+verified_against_w1_reference"
    else:
        status = "measured" + ("" if meta_path.is_file() else "+meta_missing") + ("" if config_path.is_file() else "+config_missing")
    assert signatures(sources) == signature, "sources changed during measurement"
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, schema=SCHEMA, class_idx=cid, weight=w, alpha=ALPHA,
                        seed_values=np.arange(10000), sources=json.dumps(signature),
                        counts=counts, signed=signed, denominator=denominator)
    os.replace(tmp, cache)
    return cid, w, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=float, nargs="+", default=list(WEIGHTS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()
    classes = complete_classes(args.weights)
    print(f"{len(classes)} classes with all weights {args.weights}: {classes}", flush=True)
    tasks = [(cid, w, args.batch_size) for cid in classes for w in args.weights]
    log = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (cid, w, status) in enumerate(pool.map(measure, tasks), 1):
            print(f"[{i}/{len(tasks)}] class {cid} {wtag(w)}: {status}", flush=True)
            log.append(dict(class_idx=cid, weight=w, status=status))
    manifest = dict(schema=SCHEMA, alpha=ALPHA, n_modes=N_MODES, weights=args.weights,
                    class_ids=classes, samples_per_class=10000,
                    data_root=str(DATA_ROOT), basis_root=str(BASIS_ROOT),
                    w1_reference=str(W1_REFERENCE), log=log)
    (SOURCE / "data/measurement_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
