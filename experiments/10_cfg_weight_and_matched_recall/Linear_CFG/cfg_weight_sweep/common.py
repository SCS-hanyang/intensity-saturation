"""CFG weight sweep, EDM2-S ImageNet-512, 20k images per run (20 per class, index % 50 < 20).

Two methods at 13 weights each, plus cfg_cubic_z2 at w=4.0 (cfg_only w=4.0 is taken from the
existing 50k run with the same indices).  Sampler, seeds, models and the cubic-z2 operator are
exactly those of edm2/generate_50k_variants.py (deterministic Heun 32 steps, noise_seed = index,
cubic damping on all steps 1..31 with z_max = 2, basis_0-4).
"""
from pathlib import Path

HERE = Path('/path/to/workspace/Linear_CFG/cfg_weight_sweep/common.py').parent
LINEAR = HERE.parent
EDM2 = LINEAR / "edm2"
OUTROOT = Path("/path/to/outputs/cfg_weight_sweep_20k")
SOURCE_50K = Path("/path/to/outputs/generated_50k/cfg_only")  # w=4.0 cfg_only, reused
REAL_INCEPTION = LINEAR / "cfgpp_experiment/assets/real_a8910ff798a22c57c2e0d09b80a408c336b87c3cafd0165d63c516c62e31fe64.pt"
PYTHON = "/path/to/workspace/.venv/bin/python"

WEIGHTS = [1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.25, 3.5, 4.5, 5.0, 5.5, 6.0, 7.0]
METHODS = {"cfg_only": None, "cfg_cubic_z2": 2.0}   # name -> z_max (None = no treatment)
NUM_CLASSES, PER_CLASS, PER_CLASS_KEEP = 1000, 50, 20
STAGE = "20k"

def wtag(w):
    return "w" + (f"{w:g}".replace(".", "p"))

def run_name(method, w):
    return f"{method}_{wtag(w)}"

# Generation tasks: weights interleaved so both methods progress together, low weights first.
GEN_RUNS = [(m, w) for w in WEIGHTS for m in METHODS] + [("cfg_cubic_z2", 4.0)]
# Evaluation tasks: the generated runs plus the reused cfg_only w=4.0.
EVAL_RUNS = GEN_RUNS + [("cfg_only", 4.0)]

def indices():
    return [PER_CLASS * c + j for c in range(NUM_CLASSES) for j in range(PER_CLASS_KEEP)]

def image_rel(i):
    return f"images/class{i // PER_CLASS:04d}/img{i:08d}.png"

def run_dir(method, w):
    return OUTROOT / run_name(method, w)

def images_root(method, w):
    """Where the PNGs live: the reused 50k run for cfg_only w=4, otherwise the run directory."""
    return SOURCE_50K if (method, w) == ("cfg_only", 4.0) else run_dir(method, w)
