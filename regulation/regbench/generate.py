"""Generate a paper case; resumable atomic images with configuration-bound hashes."""

import argparse
import fcntl
import importlib.metadata
import json
import os
import time
from pathlib import Path
from . import ROOT
from .config import assets, cases, get_case
from .io import atomic_json, digest, sha, image_rel, valid_record, finalize


def asset_hashes(case, spec):
    keys = ["model"] if case["model"] == "dit-xl2" else ["cond", "uncond", "vae"]
    if case["variant"] == "ours":
        keys.append("basis")
    hashes = {}
    for key in keys:
        p = Path(spec[key])
        if not p.exists():
            raise FileNotFoundError(f"Missing {key}: {p}. Prepare assets first.")
        files = (
            sorted(
                x
                for x in p.rglob("*")
                if x.is_file()
                and not any(v.startswith(".") for v in x.relative_to(p).parts)
            )
            if p.is_dir()
            else [p]
        )
        for f in files:
            logical = key + "/" + str(f.relative_to(p)) if p.is_dir() else key
            hashes[logical] = sha(f)
    # Relocating assets is allowed; substituting a different checkpoint or basis
    # under the paper case name is not.
    expected = json.loads((ROOT / "assets/checkpoint_hashes.json").read_text())
    names = {
        "edm2-s": {
            "cond": "edm2-img512-s-2147483-0.070.pkl",
            "uncond": "edm2-img512-s-uncond-2147483-0.070.pkl",
            "vae": "sd-vae-ft-mse",
        },
        "edm2-xxl": {
            "cond": "edm2-img512-xxl-0939524-0.015.pkl",
            "uncond": "edm2-img512-xs-uncond-2147483-0.015.pkl",
            "vae": "sd-vae-ft-mse",
        },
        "dit-xl2": {"model": "DiT-XL-2-512"},
    }[case["model"]]
    for key, name in names.items():
        for rel, value in expected[name].items():
            logical = key + "/" + rel if rel else key
            if hashes.get(logical) != value:
                raise ValueError(f"Paper checkpoint mismatch: {logical}")
    if case["variant"] == "ours":
        bases = json.loads((ROOT / "assets/bases/provenance.json").read_text())
        if hashes["basis"] != bases[case["model"]]["packaged_file_sha256"]:
            raise ValueError("Use the supplied paper basis for a paper case.")
    return hashes


def generate(
    case,
    asset_config,
    output,
    batch=4,
    shard=0,
    shards=1,
    smoke=0,
    limit=None,
    device="cuda",
):
    import numpy as np
    import torch
    from PIL import Image
    from .runtime import Runtime

    if batch < 1 or shards < 1 or not 0 <= shard < shards or not 0 <= smoke <= 50000:
        raise ValueError("Invalid batch, shard, or smoke count.")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive.")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    spec = asset_config["models"][case["model"]]
    versions = {
        k: importlib.metadata.version(k)
        for k in ["torch", "torchvision", "diffusers", "numpy", "Pillow"]
    }
    identity = dict(
        case=case,
        assets=asset_hashes(case, spec),
        versions=versions,
        code={
            str(p.relative_to(ROOT)): sha(p)
            for p in sorted((ROOT / "regbench").rglob("*.py"))
        },
        batch=batch,
        protocol="smoke" if smoke else "paper-50k",
        n=smoke or 50000,
    )
    config_hash = digest(identity)
    run = Path(output) / ("smoke" if smoke else "paper-50k") / case["id"]
    run.mkdir(parents=True, exist_ok=True)
    with (run / "config.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg_path = run / "config.json"
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())
            if old["identity"] != identity or old["config_hash"] != config_hash:
                raise ValueError(
                    "Refusing incompatible resume; use a new output directory."
                )
        else:
            atomic_json(
                cfg_path,
                dict(
                    identity=identity,
                    config_hash=config_hash,
                    protocol=identity["protocol"],
                    n=identity["n"],
                ),
            )
    # Every invocation must use the same number of shards until the run is finalized.
    with (run / "sharding.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = run / "sharding.json"
        if p.exists() and json.loads(p.read_text())["shards"] != shards:
            raise ValueError("Cannot change shard count during a run.")
        atomic_json(p, dict(shards=shards))
    with (run / f"shard_{shard}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selected = list(range(smoke or 50000))[shard::shards]
        todo = [i for i in selected if not valid_record(run, i, config_hash)]
        if limit is not None:
            todo = todo[:limit]
        if todo:
            runtime = Runtime(case, spec, device)
            start = time.time()
            for pos in range(0, len(todo), batch):
                chunk = todo[pos : pos + batch]
                latents = runtime.sample(chunk)
                if not torch.isfinite(latents).all():
                    raise RuntimeError("Non-finite sampled latents.")
                images = runtime.decode(latents)
                if len(images) != len(chunk):
                    raise ValueError("Sampler returned an incomplete batch.")
                for i, im in zip(chunk, images):
                    if im.shape != (512, 512, 3) or im.dtype != np.uint8:
                        raise ValueError("Expected 512x512 RGB uint8.")
                    p = run / image_rel(i)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(f".{os.getpid()}.tmp")
                    Image.fromarray(im).save(tmp, format="PNG")
                    os.replace(tmp, p)
                    atomic_json(
                        run / "records" / f"{i:08d}.json",
                        dict(
                            index=i,
                            noise_seed=i,
                            class_idx=i // 50,
                            image=image_rel(i),
                            image_sha256=sha(p),
                            config_hash=config_hash,
                        ),
                    )
                print(
                    f"{case['id']}: {min(pos + batch, len(todo))}/{len(todo)} missing images, {time.time() - start:.1f}s",
                    flush=True,
                )
            del runtime
            torch.cuda.empty_cache()
        atomic_json(
            run / f"shard_{shard}.json",
            dict(
                shard=shard,
                shards=shards,
                complete=all(valid_record(run, i, config_hash) for i in selected),
                n=len(selected),
            ),
        )
    if smoke:
        atomic_json(
            run / "smoke_result.json",
            dict(case=case["id"], n=smoke, protocol="smoke", not_for_paper_table=True),
        )
    elif shards == 1 and limit is None:
        finalize(run)
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--case", required=True, choices=[c["id"] for c in cases()] + ["all"]
    )
    p.add_argument("--assets", default="configs/assets.json")
    p.add_argument("--output", default="outputs")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="Small diagnostic run in a separate namespace; cannot be evaluated as paper-50k.",
    )
    p.add_argument(
        "--limit",
        type=int,
        help="Generate this many missing paper images, then stop; resume with identical options.",
    )
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cfg = assets(a.assets)
    selected = cases() if a.case == "all" else [get_case(a.case)]
    for c in selected:
        print(
            generate(
                c, cfg, a.output, a.batch, a.shard, a.shards, a.smoke, a.limit, a.device
            )
        )


if __name__ == "__main__":
    main()
