#!/usr/bin/env python3
"""Build a deterministic source-only archive with a per-file SHA-256 manifest."""

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDED_PARTS = {
    "__pycache__",
    ".git",
    ".ruff_cache",
    ".pytest_cache",
    "checkpoints",
    "outputs",
}


def included(path):
    rel = path.relative_to(ROOT)
    if any(p in EXCLUDED_PARTS or p.startswith(".venv") for p in rel.parts):
        return False
    if rel.as_posix() in ("configs/assets.json", "checksums.sha256"):
        return False
    if rel.parts[:2] == ("assets", "references") and path.suffix == ".pt":
        return False
    return path.suffix not in (".pyc", ".pyo", ".partial", ".zip")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=str(ROOT.parent / "paper_source_code.zip"))
    a = p.parse_args()
    out = Path(a.output).resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("Write the archive outside the source folder.")
    files = sorted(p for p in ROOT.rglob("*") if p.is_file() and included(p))
    if any(p.is_symlink() for p in files):
        raise ValueError("Submission files must be self-contained, not symlinks.")
    hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    manifest = ROOT / "checksums.sha256"
    manifest.write_text("".join(f"{h}  {name}\n" for name, h in hashes.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in sorted(files + [manifest]):
            info = zipfile.ZipInfo(
                "paper_source_code/" + str(path.relative_to(ROOT)),
                date_time=(2020, 1, 1, 0, 0, 0),
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o755 if path.suffix == ".sh" else 0o644) << 16
            archive.writestr(info, path.read_bytes())
    checksum = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(out.suffix + ".sha256").write_text(f"{checksum}  {out.name}\n")
    print(f"{len(files) + 1} files; {out.stat().st_size:,} bytes; SHA256 {checksum}")


if __name__ == "__main__":
    main()
