#!/usr/bin/env python3
"""Fold per-range ``configs/config_*.json`` files into one ``config.json`` per method.

Also verifies that every manifest image exists and reports the count per method.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import METHODS, image_path, json_ready, read_jsonl


def merge_method(split_root: Path, records) -> dict:
    parts = sorted(split_root.glob("configs/config_*.json"))
    if not parts:
        raise FileNotFoundError(f"no range configs under {split_root}")
    configs = [json.loads(path.read_text(encoding="utf-8")) for path in parts]
    ranges = sorted(tuple(config["range"]) for config in configs)
    covered = 0
    for start, stop in ranges:
        if start != covered:
            raise ValueError(f"{split_root}: range gap or overlap at {covered} (next range starts at {start})")
        covered = stop
    missing = [record.relative_path for record in records if not image_path(split_root, record).is_file()]
    statuses = {config["status"] for config in configs}
    merged = dict(configs[0])
    merged.pop("range", None)
    merged["status"] = "complete" if statuses == {"complete"} and not missing and covered == len(records) else "incomplete"
    merged["num_records"] = len(records)
    merged["images_present"] = len(records) - len(missing)
    merged["missing_images"] = missing[:20]
    merged["ranges"] = [
        {
            "range": config["range"],
            "status": config["status"],
            "environment": config["environment"],
            "guidance_stats": config.get("guidance_stats"),
            "treatment_stats": config.get("treatment_stats"),
        }
        for config in sorted(configs, key=lambda item: item["range"][0])
    ]
    merged["environment"] = {
        "hosts": sorted({config["environment"].get("host") for config in configs}),
        "torch": configs[0]["environment"].get("torch"),
        "total_seconds": round(sum(config["environment"].get("seconds", 0.0) for config in configs), 2),
        "generated_total": sum(config["environment"].get("generated_this_run", 0) for config in configs),
    }
    treatment_stats = [config.get("treatment_stats") for config in configs if config.get("treatment_stats")]
    if treatment_stats:
        total = sum(stat["applications"] for stat in treatment_stats)
        pcs = len(treatment_stats[0]["mean_gain_per_pc"])
        merged["treatment_stats"] = {
            "applications": total,
            "mean_gain_per_pc": [
                sum(stat["mean_gain_per_pc"][k] * stat["applications"] for stat in treatment_stats) / total for k in range(pcs)
            ],
            "fraction_gain_below_0.9_per_pc": [
                sum(stat["fraction_gain_below_0.9_per_pc"][k] * stat["applications"] for stat in treatment_stats) / total
                for k in range(pcs)
            ],
            "max_abs_z_per_pc": [max(stat["max_abs_z_per_pc"][k] for stat in treatment_stats) for k in range(pcs)],
        }
    merged.pop("guidance_stats", None)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outroot", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--split", default="coco")
    parser.add_argument("--limit", type=int, default=None, help="treat the first N records as the full split")
    args = parser.parse_args()
    records = read_jsonl(args.prompts)
    if args.limit is not None:
        records = records[: args.limit]
    summary = {}
    for spec in METHODS:
        split_root = Path(args.outroot) / spec["name"] / args.split
        if not split_root.is_dir():
            summary[spec["name"]] = "missing"
            continue
        merged = merge_method(split_root, records)
        (split_root / "config.json").write_text(json.dumps(json_ready(merged), indent=2), encoding="utf-8")
        summary[spec["name"]] = {"status": merged["status"], "images_present": merged["images_present"]}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
