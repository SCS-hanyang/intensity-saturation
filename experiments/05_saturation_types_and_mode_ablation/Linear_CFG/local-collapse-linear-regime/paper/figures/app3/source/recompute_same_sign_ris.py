"""Recompute both contribution plots with RGB>=0.95 OR RGB<=-0.95 RIS.

Run with --data-root pointing to the original EDM class directories containing
class_<id>/cfg_samples/cfg/w1/final.npy (10,000 samples per class).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plot_app3_u4_u5 as plot

ROOT = Path('/path/to/workspace/Linear_CFG/local-collapse-linear-regime/paper/figures/app3/source/recompute_same_sign_ris.py').parent.parent
OLD_SOURCE = ROOT.parent / "4.3/_old/source"
sys.path.insert(0, str(OLD_SOURCE))
from recompute_ratio5pct import magnitude_table


def measure(cid, image_path, basis_path, batch_size):
    images = np.load(image_path, mmap_mode="r")
    assert images.shape == (10000, 3, 64, 64), (image_path, images.shape)
    with np.load(basis_path) as raw:
        u = raw["basis"][:, :5].astype(np.float64)
    u /= np.linalg.norm(u, axis=0)
    np.testing.assert_allclose(u.T @ u, np.eye(5), atol=1e-4)
    reference_path = OLD_SOURCE / "data/magnitude" / f"class_{cid:03d}.npz"
    if not reference_path.exists():
        reference_path = ROOT.parent / f"app6/tmp/source/data/cache/class_{cid:03d}_w1.npz"
    with np.load(reference_path) as raw:
        old = {key: raw[key] for key in ("counts", "signed", "denominator")}
    counts = np.zeros((len(images), 3), dtype=np.int64)
    signed = np.zeros((len(images), 5), dtype=np.float64)
    denominator = np.zeros(len(images), dtype=np.float64)
    residual = np.zeros(len(images), dtype=np.float64)
    for start in range(0, len(images), batch_size):
        stop = min(start + batch_size, len(images))
        image = np.asarray(images[start:stop], dtype=np.float32)
        assert np.isfinite(image).all()
        x = image.reshape(len(image), -1).astype(np.float64)
        coefficients = x @ u
        # Confirm the images and basis reproduce the previously plotted inputs.
        old_mask = (np.abs(image) > .95).all(axis=1)
        old_region = np.broadcast_to(old_mask[:, None], image.shape).reshape(x.shape)
        np.testing.assert_array_equal(old_mask.sum((1, 2)), old["counts"][start:stop, 0])
        np.testing.assert_allclose((np.abs(x) * old_region).sum(1), old["denominator"][start:stop], atol=1e-8, rtol=1e-10)
        np.testing.assert_allclose(coefficients * ((np.sign(x) * old_region) @ u), old["signed"][start:stop], atol=1e-8, rtol=1e-10)
        white = (image >= .95).all(axis=1)
        black = (image <= -.95).all(axis=1)
        mask = white | black
        assert not (white & black).any()
        counts[start:stop] = np.stack([m.sum((1, 2)) for m in (mask, white, black)], axis=1)
        region = np.broadcast_to(mask[:, None], image.shape).reshape(x.shape)
        sign_region = np.sign(x) * region
        signed[start:stop] = coefficients * (sign_region @ u)
        denominator[start:stop] = (np.abs(x) * region).sum(1)
        remainder = x - coefficients @ u.T
        residual[start:stop] = (remainder * sign_region).sum(1)
        np.testing.assert_allclose(signed[start:stop].sum(1) + residual[start:stop], denominator[start:stop], atol=1e-8, rtol=1e-10)
    np.testing.assert_array_equal(counts[:, 0], counts[:, 1:].sum(1))
    np.testing.assert_array_equal(denominator > 0, counts[:, 0] > 0)
    return dict(counts=counts, signed=signed, denominator=denominator, residual=residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--basis-root", type=Path, default=ROOT.parents[3] / "edm/ris_and_initial_noise_correlation/results/cache")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    assert args.batch_size > 0
    classes = json.loads((OLD_SOURCE / "manifest.json").read_text())["class_ids"]
    inputs = [(cid, args.data_root / f"class_{cid}/cfg_samples/cfg/w1/final.npy",
               args.basis_root / f"class_{cid:03d}_top25.npz") for cid in classes]
    missing = [str(path) for _, image, basis in inputs for path in (image, basis) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required original inputs missing:\n" + "\n".join(missing))
    blocks, sources = [], []
    for cid, image, basis in inputs:
        blocks.append(measure(cid, image, basis, args.batch_size))
        sources.extend(dict(path=str(p.resolve()), size=p.stat().st_size,
                            mtime_ns=p.stat().st_mtime_ns) for p in (image, basis))
        print(f"Validated and recomputed class {cid} ({len(blocks)}/{len(classes)})", flush=True)
    data = {key: np.concatenate([block[key] for block in blocks]) for key in blocks[0]}
    table = magnitude_table(data["counts"], data["signed"], data["denominator"], 20)
    plt.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "stix",
                         "font.size": 12, "axes.titlesize": 14, "axes.linewidth": .8,
                         "pdf.fonttype": 42})
    staged = ROOT / "source/same_sign_ris"
    staged.mkdir(exist_ok=True)
    evidence = []
    for method in ("magnitude_pooled", "sample_mean"):
        evidence.append(plot.draw_bars(staged, table=table, method=method))
        rows = []
        for group, sub in table.groupby("group", sort=False):
            values = sub.sort_values("mode")[f"{method}_percent"].to_numpy()
            values = np.r_[values, 100 - values.sum()]
            np.testing.assert_allclose(values.sum(), 100, atol=1e-10)
            for mode, value in zip(["u1", "u2", "u3", "u4", "u5", "residual"], values):
                rows.append(dict(group=group, mode=mode, n_samples=int(sub.n_samples.iloc[0]),
                                 **{f"{method}_percent": value}))
        pd.DataFrame(rows).to_csv(staged / f"{evidence[-1]['stem']}.csv", index=False)
    table.to_csv(staged / "magnitude_contributions.csv", index=False)
    np.savez_compressed(staged / "per_sample.npz", **data)
    metadata = dict(mask="all RGB >= 0.95 OR all RGB <= -0.95 (inclusive)",
                    cohorts="one/two: union area > 10%; minority/majority < 5% or >= 5%; gray: 0 < union area < 1%",
                    class_ids=classes, samples_per_class=10000, cfg_weight=1,
                    sources=sources, plots=evidence,
                    validation="Old measurements reproduced; white/black union counts checked; direct residual identity checked per sample")
    (staged / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
    backup = ROOT / "_old/before_same_sign_ris"
    backup.mkdir(parents=True, exist_ok=True)
    for result in evidence:
        for extension in ("png", "pdf", "csv"):
            name = f"{result['stem']}.{extension}"
            target = ROOT / name
            if target.exists() and not (backup / name).exists():
                shutil.copy2(target, backup / name)
            shutil.copy2(staged / name, target)
    print(table[["group", "mode", "n_samples", "sample_mean_percent", "magnitude_pooled_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
