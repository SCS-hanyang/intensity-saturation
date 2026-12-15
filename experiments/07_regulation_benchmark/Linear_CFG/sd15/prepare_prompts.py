#!/usr/bin/env python3
"""COCO-50k prompt manifest for SD-1.5.

Same rule as the SD-2.1/SD-3.5 COCO-30k manifest (``sd21.prepare_prompts.prepare_coco``:
captions_val2017 sorted by annotation id, ``random.Random(2026).randrange`` with
replacement, seed = index), extended to 50,000 rows. Because sampling is sequential,
rows 0-29,999 are identical to the SD-3.5 manifest; this is verified when
``--check_prefix`` is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sd21.prepare_prompts import prepare_coco, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--coco_annotations", default="/path/to/datasets/coco/annotations/captions_val2017.json")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--coco_count", type=int, default=50_000)
    parser.add_argument("--coco_seed", type=int, default=2026)
    parser.add_argument("--generation_seed", type=int, default=0)
    parser.add_argument("--check_prefix", default="/path/to/outputs/generated_sd35/_reference/prompts/coco30k.jsonl")
    args = parser.parse_args()

    records, metadata = prepare_coco(Path(args.coco_annotations), args.coco_count, args.coco_seed, args.generation_seed)
    outdir = Path(args.outdir)
    name = f"coco{args.coco_count // 1000}k.jsonl"

    prefix_rows = 0
    if args.check_prefix:
        with open(args.check_prefix, encoding="utf-8") as handle:
            reference = [json.loads(line) for line in handle if line.strip()]
        for record, row in zip(records, reference):
            if (record.prompt, record.seed, record.annotation_id) != (row["prompt"], row["seed"], row["annotation_id"]):
                raise ValueError(f"row {record.index} differs from {args.check_prefix}")
        prefix_rows = len(reference)

    unique_annotations = len({record.annotation_id for record in records})
    unique_text = len({record.prompt for record in records})
    metadata.update(
        {
            "paper_protocol": "COCO 2017 val captions, SD-3.5 sampling rule extended to 50k",
            "identical_prefix": {"source": args.check_prefix, "rows": prefix_rows},
            "unique_annotation_ids": unique_annotations,
            "unique_caption_texts": unique_text,
            "repeated_rows_by_annotation": len(records) - unique_annotations,
        }
    )
    write_jsonl(outdir / name, records)
    (outdir / "prompt_protocol.json").write_text(json.dumps({"coco": metadata}, indent=2), encoding="utf-8")
    print(json.dumps({"file": str(outdir / name), **{k: metadata[k] for k in ("identical_prefix", "unique_annotation_ids", "repeated_rows_by_annotation")}}))


if __name__ == "__main__":
    main()
