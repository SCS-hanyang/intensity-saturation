#!/usr/bin/env python3
"""ECA@10 only (CPU) for one SD-1.5 run, same definition as sd35/evaluate_hps_eca.py.

ECA@10: per-image fraction f of pixels whose RGB channels are all extreme
        (uint8 >= 249 or <= 6); ECA@tau = mean(max(f - tau, 0)), tau = 0.10.
"""
from __future__ import annotations

import argparse
import json
import socket
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HI, LO, TAU = 249, 6, 0.10


def fracs(path: str):
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"))
    hi, lo = (arr >= HI).all(-1), (arr <= LO).all(-1)
    return float((hi | lo).mean()), float(hi.mean()), float(lo.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--outroot", type=Path, default=Path("/path/to/outputs/generated_sd15"))
    ap.add_argument("--prompts", type=Path, default=Path("/path/to/outputs/generated_sd15/_reference/prompts/coco50k.jsonl"))
    ap.add_argument("--copy_to", type=Path, default=None, help="extra dir for the json (NFS)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--existing_only", action="store_true",
                    help="partial run: evaluate only the PNGs already written (output eca_partial_n*.json)")
    ap.add_argument("--compare_to", default=None,
                    help="run whose per_image_eca_n50000.npz is re-summarised on the same image indices")
    args = ap.parse_args()

    run_dir = args.outroot / args.run
    records = [json.loads(l) for l in args.prompts.open() if l.strip()]
    if args.existing_only:  # PNGs appear atomically (written to .tmp, then os.replace)
        records = [r for r in records if (run_dir / r["relative_path"]).is_file()]
    index = np.array([r["index"] for r in records], dtype=np.int64)
    paths = [str(run_dir / r["relative_path"]) for r in records]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} images; first is {missing[0]}")

    t0, n = time.time(), len(paths)
    clip_frac = np.empty((n, 3), dtype=np.float64)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, fr in enumerate(ex.map(fracs, paths, chunksize=64)):
            clip_frac[i] = fr
            if (i + 1) % 5000 == 0 or i + 1 == n:
                print(f"{args.run}: {i + 1}/{n} ({(i + 1) / (time.time() - t0):.0f} img/s)", flush=True)

    def summary(cf):
        f = cf[:, 0]
        return {"tau": TAU, "mean_f": float(f.mean()), "CR": float((f > TAU).mean()),
                "CA": float(f[f > TAU].mean()) if (f > TAU).any() else None,
                "ECA": float(np.maximum(f - TAU, 0).mean()),
                "ECA_white": float(np.maximum(cf[:, 1] - TAU, 0).mean()),
                "ECA_black": float(np.maximum(cf[:, 2] - TAU, 0).mean())}

    f = clip_frac[:, 0]
    result = {
        "run": args.run, "n_images": n, "image_root": str(run_dir),
        "eca": {"tau": TAU, "mean_f": float(f.mean()), "CR": float((f > TAU).mean()),
                "CA": float(f[f > TAU].mean()) if (f > TAU).any() else None,
                "ECA": float(np.maximum(f - TAU, 0).mean()),
                "ECA_white": float(np.maximum(clip_frac[:, 1] - TAU, 0).mean()),
                "ECA_black": float(np.maximum(clip_frac[:, 2] - TAU, 0).mean())},
        "protocol": {"clip_threshold_uint8": {"hi": HI, "lo": LO}, "prompts": str(args.prompts)},
        "partial": bool(args.existing_only),
        "runtime": {"seconds": round(time.time() - t0, 1), "host": socket.gethostname()},
    }
    if args.compare_to:
        ref = np.load(args.outroot / args.compare_to / "per_image_eca_n50000.npz")["clip_frac"]
        result["compare_same_indices"] = {"run": args.compare_to, "eca": summary(ref[index])}
    tag = f"eca_partial_n{n}" if args.existing_only else f"eca_n{n}"
    np.savez(run_dir / f"per_image_{tag}.npz", clip_frac=clip_frac, index=index)
    text = json.dumps(result, indent=2) + "\n"
    (run_dir / f"{tag}.json").write_text(text)
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        (args.copy_to / f"{args.run}__{tag}.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
