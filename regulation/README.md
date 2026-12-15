# Supplementary code: guidance with covariance-based cubic regulation

This submission contains the implementation, image-generation pipeline, and
metric evaluation for **24 configurations**: three ImageNet-512 models × four
guidance methods × baseline/regulated variants. All paper results use **50,000
generated images per configuration**, with 50 images for each of 1,000 classes.

The code has been consolidated from the evaluated experiment implementations.
It runs from this directory without access to the original experiment tree,
cluster scheduler, server names, or private paths. Downloadable model weights,
ImageNet images, generated images, and large feature caches are not bundled.
The three compact PCA bases used by the experiments **are included**; their
numerical tensors are unchanged. Third-party runtime code and licenses are
included under `regbench/vendor/`.

## Contents

| Location | Purpose |
|---|---|
| `configs/cases.json` | All 24 fixed experimental configurations |
| `regbench/guidance.py`, `cfgpp_core.py` | CFG, APG, and CFG++ update rules |
| `regbench/cubic.py`, `dit_core.py` | Cubic regulation in EDM/VP latent coordinates |
| `regbench/interval_core.py`, `schedules.py` | Guidance interval and official DiT iDDPM |
| `regbench/generate.py`, `finalize.py` | Generation, sharding, verified resume, manifests |
| `regbench/evaluate.py`, `metric_core.py`, `detectors.py` | Six table metrics; FID also retained |
| `regbench/prepare_assets.py`, `prepare_reference.py`, `prepare_basis.py` | Preparation of checkpoints, real-image features, and optional new PCA estimates |
| `assets/bases/` | Three original bases with cleaned metadata and tensor hashes |
| `assets/prompts.json` | Exact 1,000 class prompts used for HPSv2.1 |
| `results/reference_50k.json`, `table_50k.tex`, `table_50k.csv` | Archived corrected measurements and generated table |
| `tests/` | Mathematical and protocol regression tests |
| `docs/` | Detailed protocol, provenance, validation scope, and attribution |

## 1. Environment

Use Python 3.12 on Linux with a CUDA-capable NVIDIA GPU. The validation machine
uses a 48 GiB GPU; batch size 1 is useful for a small smoke test and batch size 4
is the default for generation. Generation of all cases produces **1.2 million
512×512 PNGs** and is a substantial compute/storage workload.

Generation and evaluation originally used different software versions. Use two
environments if reproducing those versions:

```bash
python3.12 -m venv .venv-gen
.venv-gen/bin/python -m pip install -r requirements-generation.txt

python3.12 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r requirements-evaluation.txt
```

Install CUDA-compatible PyTorch wheels for your platform. The recorded original
builds used CUDA 13.0. The pinned files describe recorded environments; a clean
online dependency installation was not rerun during packaging. See
[`docs/VALIDATION.md`](docs/VALIDATION.md) for checks actually performed.
Run the commands below from the submission root. No editable installation is
needed. `python -m regbench...` imports the local package directly.

## 2. Assets

```bash
cp configs/assets.example.json configs/assets.json
.venv-gen/bin/python -m regbench.prepare_assets --target checkpoints --evaluation
```

This downloads the four EDM2 checkpoints, the pinned DiT and VAE snapshots, and
the Inception, DINOv2, HPSv2.1 and ImageNet reference-statistics files. It verifies
recorded SHA-256 hashes. The dataset itself is not downloaded. On an offline
machine, copy previously obtained assets into the configured locations and run
`--verify-only --evaluation`. Paths in `configs/assets.json` are resolved
relative to that JSON file, so the project can be relocated.

**EDM2-XXL uses the XS unconditional checkpoint** (`...xs-uncond...0.015.pkl`).
Do not replace it with an XXL unconditional model. The supplied PCA basis is
specific to that guidance model. Generation verifies the model and basis hashes.

## 3. Prepare the real reference for precision/recall

Obtain ImageNet training data under its own access terms. The directory must
contain the 1,000 synset folders. The code selects the first 50 filenames in each
sorted synset and uses the original ADM/EDM2 center crop at 512 pixels.

```bash
.venv-eval/bin/python -m regbench.prepare_reference \
  --imagenet /path/to/imagenet/train \
  --assets configs/assets.json \
  --out assets/references/real_50k.pt
```

Set each model's `real_features` field in `configs/assets.json` to
`../assets/references/real_50k.pt`, or supply the corresponding original feature
bank for each model. The original runs cached their banks separately; their file
and tensor hashes are in `assets/references/provenance.json`. Recomputing the
same selection can produce small floating-point differences. Original feature
banks are not redistributed in this compact submission. Precision/recall always
use 50,000 real features with `k=3`; published aggregate ImageNet statistics alone
are insufficient for these two metrics.

## 4. Small generation test

```bash
CUDA_VISIBLE_DEVICES=0 .venv-gen/bin/python -m regbench.generate \
  --case edm2-s__cfg__ours --assets configs/assets.json \
  --output outputs --batch 1 --smoke 2
```

Use `--case all --smoke 1` to exercise all 24 configurations. Smoke outputs are
stored under `outputs/smoke/`; the evaluator and table generator reject them as
paper results. A diagnostic detector test can be run independently:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-eval/bin/python -m regbench.smoke_metrics \
  --assets configs/assets.json \
  --images outputs/smoke/edm2-s__cfg__ours/images/class0000/img00000000.png
```

The default class index is 0; set `--class-index` if testing another class. This
checks Inception/DINO feature extraction and HPS execution; it does not estimate
distribution metrics from a tiny sample.

## 5. Generate all 50,000 images

```bash
CUDA_VISIBLE_DEVICES=0 .venv-gen/bin/python -m regbench.generate \
  --case edm2-s__cfg__ours --assets configs/assets.json --output outputs --batch 4
```

Remove `--smoke` to generate the full set. Use `--case all` to run the 24 cases
sequentially. The case naming scheme is:

```text
{edm2-s,edm2-xxl,dit-xl2}__{cfg,apg,cfgpp,interval}__{base,ours}
```

The output layout is
`outputs/paper-50k/CASE/images/classCCCC/imgIIIIIIII.png`, with `class=I//50` and
initial noise seed `I`. Identical indices start from identical CPU noise across
methods. Each completed image has a hash-bound record. Interrupted runs resume
by repeating the same command; files with invalid/missing records are regenerated.
Changing the case, checkpoint, source code, library versions, or batch size
requires a new output directory. Existing experimental data are never silently
reused under different settings.

To split one case across two GPUs, run these in separate terminals:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-gen/bin/python -m regbench.generate \
  --case edm2-s__cfg__ours --assets configs/assets.json --output outputs \
  --batch 4 --shards 2 --shard 0
CUDA_VISIBLE_DEVICES=1 .venv-gen/bin/python -m regbench.generate \
  --case edm2-s__cfg__ours --assets configs/assets.json --output outputs \
  --batch 4 --shards 2 --shard 1
```

After **both** finish:

```bash
.venv-gen/bin/python -m regbench.finalize \
  --run outputs/paper-50k/edm2-s__cfg__ours
```

Finalization verifies every image hash and writes a 50,000-row manifest. A
single-process full run finalizes automatically. `--limit N` intentionally stops
a paper run after N missing images; rerun without that option to complete it.

## 6. Evaluate and render the table

```bash
CUDA_VISIBLE_DEVICES=0 .venv-eval/bin/python -m regbench.evaluate \
  --run outputs/paper-50k/edm2-s__cfg__ours --assets configs/assets.json
```

Each case is evaluated in three restartable stages: `core` (ECA, HSV saturation,
precision, recall and optional FID), `dino`, and `hps`. Use `--stage` to run one
stage at a time. They share an input fingerprint and cannot be merged across
sample counts or incompatible assets. Full image hashes are rechecked before
evaluation. Per-image pixel/HPS scores and Inception features are retained.

After evaluating all cases:

```bash
.venv-eval/bin/python -m regbench.table \
  --results-root outputs/paper-50k --output results/recomputed_table.tex
```

To inspect the **archived measurements** without running any model:

```bash
python -m regbench.table --reference --output results/table_50k.tex
```

This last command only formats stored results. It is not a new evaluation.
The LaTeX fragment uses `booktabs` and `amsmath`. Values are rounded once from
full precision; ECA and HPS are multiplied by 100 for display. The included table
contains the corrected 50k values, including EDM2-XXL CFG++ Recall **0.40/0.39**.

`bash scripts/run_all.sh configs/assets.json outputs` runs all generation,
evaluation and table rendering sequentially. It uses `.venv-gen/bin/python` and
`.venv-eval/bin/python`; override them with `GEN_PYTHON` and `EVAL_PYTHON` if needed.

## 7. Tests and optional basis estimation

```bash
.venv-gen/bin/python -m unittest discover -s tests -v
```

The supplied bases are the authoritative ones for the paper. Optional
`python -m regbench.prepare_basis --model MODEL --assets configs/assets.json
--out new_basis/MODEL` implements the original estimator families: dense
50k covariance/SVD for EDM2-S, and a rank-20 streaming PCA sketch over up to 20k
unconditional samples for EDM2-XXL and DiT. The latter two original runs reached
the sample cap before satisfying the convergence test; this is recorded in
`assets/bases/provenance.json`. This preparation does **not** change the
50,000-image size of the subsequent evaluation. Regenerating a basis introduces
sampling/numerical differences and does not silently replace the paper basis.

See [`docs/PROTOCOL.md`](docs/PROTOCOL.md),
[`docs/VALIDATION.md`](docs/VALIDATION.md), and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for additional details.

## Build a source-only submission archive

```bash
python scripts/build_archive.py --output ../paper_source_code.zip
```

The archive includes per-file checksums and omits downloaded checkpoints,
outputs, private asset configuration, large feature banks, and Python caches.
After extraction, run `sha256sum -c checksums.sha256` inside the source folder.
