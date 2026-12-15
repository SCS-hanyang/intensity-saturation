"""Run on node2; snapshot original provenance and export real reference to NFS."""
import csv
import json
import shutil
from common import HERE, MODELS, atomic_json, sha

def main():
    assets = HERE / "assets"
    assets.mkdir(exist_ok=True)
    result = {}
    for name, spec in MODELS.items():
        from pathlib import Path
        source = Path("/path/to/outputs") / spec["folder"]
        cfg = json.loads((source / "cfg_only/config.json").read_text())
        cubic = json.loads((source / "cfg_cubic_z2/config.json").read_text())
        manifest = source / "cfg_only/manifest.csv"
        with manifest.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 50000
        assert sorted((int(r["index"]), int(r["noise_seed"]), int(r["class_idx"])) for r in rows) == [(i,i,i//50) for i in range(50000)]
        ref = source / "_reference/real_inception_50k.pt"
        ref_hash = sha(ref)
        dst = assets / f"real_{ref_hash}.pt"
        if not dst.exists(): shutil.copyfile(ref, dst)
        assert sha(dst) == ref_hash
        shutil.copyfile(manifest, assets / f"{name}_original_manifest.csv")
        atomic_json(assets / f"{name}_original_config.json", cfg)
        atomic_json(assets / f"{name}_original_cubic_config.json", cubic)
        model_paths = [cfg["model"][k]["path"] for k in ("cond", "uncond")] if name != "dit-xl2" else [cfg["model"]["path"]]
        expected = [str(spec[k]) for k in ("cond", "uncond")] if name != "dit-xl2" else [str(spec["model"])]
        assert model_paths == expected, (model_paths, expected)
        result[name] = {"source_host":"node2", "source_root":str(source),
            "original_config":cfg, "original_cubic_config":cubic,
            "manifest_sha256":sha(manifest), "real_features":str(dst),
            "real_features_sha256":ref_hash, "basis_sha256":sha(spec["basis"])}
        print(name, "validated 50,000 original indices", flush=True)
    atomic_json(assets / "source_audit.json", result)

if __name__ == "__main__": main()
