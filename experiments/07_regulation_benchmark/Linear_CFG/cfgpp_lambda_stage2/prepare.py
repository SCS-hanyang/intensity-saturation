"""Prepare immutable identities for stage 2 methods (per-method model, lambda, z)."""
import argparse, json
from pathlib import Path
from common import HERE, LINEAR, MODELS, METHODS, atomic_json, digest, sha, subset, run_dir
SOURCE=HERE.parent/"cfgpp_experiment"
def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",default="/path/to/outputs"); a=p.parse_args()
    import torch, diffusers
    audit=json.loads((SOURCE/"assets/source_audit.json").read_text()); selected=subset()
    code=list(HERE.glob("*.py"))+[LINEAR/"edm2/generate_50k_variants.py",LINEAR/"edm2/metrics_common.py",
        LINEAR/"edm2/evaluate_hps_clipiqa.py",LINEAR/"dit-xl2/dit_runtime.py",LINEAR/"edm2/training/encoders.py"]
    code_hashes={str(x):sha(x) for x in code}
    for method,m in METHODS.items():
        model=m["model"]; spec=MODELS[model]; files={}
        for key in ("cond","uncond","model","basis"):
            if key not in spec: continue
            path=spec[key]; entries=sorted(x for x in path.rglob("*") if x.is_file()) if path.is_dir() else [path]
            files.update({str(x):sha(x) for x in entries})
        assert files[str(spec["basis"])]==audit[model]["basis_sha256"]
        if model!="dit-xl2":
            vae=[x for x in Path("~/.cache/dnnlib/diffusers").rglob("snapshots/*/*") if x.is_file()]
            assert vae, "Original EDM2 VAE cache missing"; files.update({str(x):sha(x) for x in vae})
        run=run_dir(a.root,model,method)
        identity={"schema":1,"model":model,"method":method,"lambda":m["lambda"],"z_max":m["z"],
            "sampler":"DDIM CFG++","eta":0.,"steps":spec["steps"],
            "edm_sigma_schedule":{"min":0.002,"max":80.,"rho":7.},
            "cubic":{"pcs":[0,1,2,3,4],"exclude_step_zero":True,"sigma_window":None},
            "sweep":{"purpose":"CFG omega=4 equivalent lambda per model (EDM2-S 32-step: 1.22; DiT 250-step: 0.09)",
                     "reference":"cfgpp_experiment (lambda 0.6), cfgpp_lambda_sweep (DiT 8k sweep)","approved":"2026-09-20"},
            "noise":{"rng":"torch.Generator(cpu), float32 torch.randn","shape":[4,64,64],"seed":"original index",
                     "state_dtype":"float16" if model=="dit-xl2" else "float64"},
            "universe":{"count":50000,"class_count":1000,"per_class":50},
            "subset":{"seed":20260915,"rng":"python random.Random.sample","sha256":digest(selected)},
            "source":audit[model],"asset_sha256":files,"code_sha256":code_hashes,
            "generation_torch":torch.__version__,"generation_diffusers":diffusers.__version__,"triton":False,"torch_compile":False}
        cfg={"identity":identity,"config_hash":digest(identity)}; path=run/"config.json"
        if path.exists():
            if json.loads(path.read_text())!=cfg: raise RuntimeError(f"Refusing incompatible resume: {path}")
        else: atomic_json(path,cfg)
        atomic_json(run/"selection_8k.json",{"indices":selected,"sha256":digest(selected),"per_class":8})
        atomic_json(run/"universe_50k.json",{"indices":list(range(50000)),"class_idx":"index // 50","noise_seed":"index"})
        print(method,m,"prepared",run,flush=True)
if __name__=="__main__": main()
