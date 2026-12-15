"""Atomic writes, hashes and strict full-set manifest validation."""

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def image_rel(i):
    if not 0 <= i < 50000:
        raise ValueError("Paper indices must be in [0, 50000).")
    return f"images/class{i // 50:04d}/img{i:08d}.png"


def valid_record(run, i, config_hash):
    try:
        r = json.loads((run / "records" / f"{i:08d}.json").read_text())
        p = run / image_rel(i)
        return (
            r["index"] == i
            and r["class_idx"] == i // 50
            and r["config_hash"] == config_hash
            and r["image_sha256"] == sha(p)
        )
    except (OSError, ValueError, KeyError):
        return False


def finalize(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    if cfg["protocol"] != "paper-50k" or cfg["n"] != 50000:
        raise ValueError("A smoke/subset run cannot become a paper result.")
    for i in range(50000):
        if not valid_record(run, i, cfg["config_hash"]):
            raise ValueError(f"Missing, altered, or incompatible image {i}.")
    if len(list((run / "images").rglob("*.png"))) != 50000:
        raise ValueError("Expected exactly 50,000 PNGs.")
    p = run / "manifest.csv"
    tmp = p.with_suffix(".pending")
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "noise_seed", "class_idx", "image", "image_sha256"])
        for i in range(50000):
            r = json.loads((run / "records" / f"{i:08d}.json").read_text())
            writer.writerow([i, i, i // 50, image_rel(i), r["image_sha256"]])
    os.replace(tmp, p)
    atomic_json(
        run / "completion.json",
        dict(
            n=50000,
            complete=True,
            config_hash=cfg["config_hash"],
            manifest_sha256=sha(p),
        ),
    )


def validated_inputs(run):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    completion = json.loads((run / "completion.json").read_text())
    if (
        cfg["protocol"] != "paper-50k"
        or cfg["n"] != 50000
        or not completion["complete"]
    ):
        raise ValueError("Evaluation requires a completed paper-50k run.")
    if cfg["config_hash"] != digest(cfg["identity"]):
        raise ValueError("Configuration has changed.")
    if cfg["identity"]["protocol"] != "paper-50k" or cfg["identity"]["n"] != 50000:
        raise ValueError("Identity is not a complete paper protocol.")
    from .config import validate_case

    validate_case(cfg["identity"]["case"])
    if completion["config_hash"] != cfg["config_hash"] or completion[
        "manifest_sha256"
    ] != sha(run / "manifest.csv"):
        raise ValueError("Completion/configuration/manifest mismatch.")
    rows = list(csv.DictReader((run / "manifest.csv").open()))
    if len(rows) != 50000 or len(list((run / "images").rglob("*.png"))) != 50000:
        raise ValueError("Exactly 50,000 images and rows are required.")
    for i, row in enumerate(rows):
        if (
            int(row["index"]),
            int(row["noise_seed"]),
            int(row["class_idx"]),
            row["image"],
        ) != (i, i, i // 50, image_rel(i)):
            raise ValueError(f"Invalid manifest row {i}.")
        if sha(run / row["image"]) != row["image_sha256"]:
            raise ValueError(f"Image changed: {row['image']}")
    return cfg, [str(run / r["image"]) for r in rows]
