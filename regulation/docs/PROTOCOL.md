# Experimental protocol

## Fixed configuration matrix

| Model | CFG/APG weight | CFG++ coefficient | CFG/APG sampler | CFG++ sampler | Interval sampler | Steps |
|---|---:|---:|---|---|---|---:|
| EDM2-S | 4 | 1.22 | deterministic Heun | deterministic DDIM in VE coordinates | deterministic Heun | 32 |
| EDM2-XXL | 2 | 0.6 | deterministic Heun | deterministic DDIM in VE coordinates | deterministic Heun | 32 |
| DiT-XL/2 | 4 | 0.09 | deterministic DDIM | deterministic DDIM | official DiT iDDPM, learned-range variance | 250 |

Every row/method has a baseline and a regulated variant. Regulation uses the
first five unconditional covariance eigenvectors and `z_max=2` (`alpha=1/8`).
All APG runs use `eta=0`, radius `2.5`, beta `-0.75`, with momentum advanced on
every denoiser evaluation (including EDM2 Heun correctors).

The EDM2 sigma schedule is `rho=7`, `sigma_max=80`, `sigma_min=0.002` with a final
zero, no churn. EDM2 state is float64 and network inputs are float32. DiT DDIM
uses a float16 transformer, VAE and state. DiT iDDPM uses float32 ancestral state
with float16 transformer/VAE inference. Eager PyTorch and TF32 settings match the
source runs; compilation and xFormers are disabled.

## Guidance definitions

- CFG: `D_u + w * (D_c - D_u)`.
- APG: momentum is stored before radius rescaling, then decomposed parallel and
  orthogonal to the conditional prediction; output is
  `D_c + (w-1) * (m_orth + eta*m_parallel)`. Projections use float64.
- CFG++: guide the clean prediction, but use the unconditional prediction for
  renoising. `cfgpp_core.py` contains the separate VE and VP/DDIM forms.
- Guidance interval: use the listed CFG weight only inside the active interval;
  outside it use weight 1 (conditional prediction).

## Cubic regulation

For an entering latent state `x`, with covariance basis `U`, unconditional mean
`mu` and eigenvalues `lambda_k`:

```text
c_k       = [(x - mu) U]_k
s_ik^2    = lambda_k + sigma_i^2
omega_ik  = sigma_i^2 / (lambda_k + sigma_i^2)^2
w_ik      = omega_ik / sum_j(omega_jk * s_ref,k^2 / s_jk^2)
g_ik      = 1 / sqrt(1 + 2 * alpha * w_ik * c_k^2 / s_ik^2)
x_new     = x + ((g_i - 1) * c) U^T
```

`alpha = 1/(2*z_max^2)`, and `s_ref` is evaluated at the last active entering
sigma. Full-range experiments apply regulation once at the start of each step
except step 0. In VP/DiT coordinates, regulation is applied to
`y=x_t/sqrt(alpha_bar_t)` and converted back to `x_t`. No damping is applied to
raw initial noise or to the Heun corrector state separately.

For interval runs, weights are renormalized over the active steps only, with the
reference scale at the last active step. This is part of the evaluated method;
using full-range weights and merely gating them is a different experiment.

## Interval boundary convention

EDM2 uses target bounds `(0.60,5.00]` and DiT `(0.45,1.23]`. As in the evaluated
implementation, the start and stop are selected as the nearest actual schedule
boundaries, then steps `start <= i < stop` are active. For EDM2 this is steps
13 through 19, with actual boundary sigmas approximately 4.999111 and 0.597700.
For a Heun predictor/corrector pair the same entering-step gate is retained for
both evaluations. This avoids silently changing the boundary policy.

DiT interval guidance follows the official DiT convention: CFG acts on the
**first three epsilon channels**; the remaining conditional epsilon channel and
learned variance channels are preserved. The other DiT DDIM comparisons guide
all four epsilon channels. The original iDDPM sampling code is vendored from
DiT commit `ed81ce2229091fd4ecc9a223645f95cf379d582b`.

## Seeds and images

Index `i` ranges from 0 to 49,999; class is `i//50`. Initial noise is drawn with a
separate CPU torch generator seeded with `i` in float32, then cast to the model's
state precision. All methods share this initial-noise mapping. DiT iDDPM also
uses a CUDA generator seeded with `1,000,000,000+i` per image for ancestral noise,
reused across its steps. These extra draws are absent from DDIM.

PNG quantization is intentionally preserved: EDM2 uses its original VAE encoder
and truncates the clamped `[0,1]*255` values to uint8. DiT uses rounding to uint8.
Changing quantization can alter ECA near its thresholds.

## Metrics

All six metrics consume the same 50,000 generated PNGs, without selecting an
8k tuning subset. A complete manifest and image hashes are verified before
execution.

| Metric | Definition / implementation |
|---|---|
| ECA@10 | For each image, `f` is the fraction of pixels whose RGB channels are all >=249 or all <=6; average `max(f-0.10,0)` over images. |
| HSV saturation | Mean HSV S over native-resolution pixels, then over images; S=0 when the RGB maximum is zero. |
| Precision / Recall | Improved k-NN manifold coverage, `k=3`, StyleGAN InceptionV3 2048-D features; 50k generated and 50k class-balanced real images. |
| HPSv2.1 | Normalized image/text cosine score using the HPS v2.1 checkpoint and `a photo of a {class name}`; exact prompts supplied. |
| FD_DINOv2 | Fréchet distance in DINOv2 ViT-L/14 CLS features; float32 bicubic antialiased resize to 224, ImageNet normalization; NVIDIA ImageNet-512 reference statistics. |

Raw results store ECA and HPS as fractions/scores. The table multiplies them by
100, rounds once from full precision, and leaves other metrics unscaled.
FD_DINOv2 is displayed to one decimal except the DiT CFG++ pair (two decimals,
as in the paper). Bold values compare the displayed values; ties after rounding
are not bolded. FID is additionally cached for provenance but is not in this table.

## Numerical reproduction and archived results

The archived results combine original experiment evaluations. Model/checkpoint,
PCA tensor, code and measurement-source hashes are included. The underlying
samplers and metric definitions are preserved, but bit-for-bit regeneration
across PyTorch/CUDA/GPU/batch-size changes is not promised.

Three separate real-feature banks were used historically; a newly computed
bank uses the same class-balanced selection and preprocessing but may differ
numerically. Use the original bank for exact historical-reference comparisons.
The bundled banks' metadata and tensor hashes identify those references; large
feature arrays and ImageNet pixels are not included in this code submission.

EDM2-XXL CFG++ baseline FD_DINOv2 uses the later 50k measurement
`50.7625234670093` (display 50.8); an earlier evaluation returned
`50.74875317192778`. This is a recorded evaluation-version difference, not a
change to its generation coefficient. Other archived values are from the
source evaluations recorded in `docs/reference_provenance.json`.

## Basis estimation scope

The delivered mean, eigenvalues, and basis tensors are unchanged from the runs.
EDM2-S statistics were formed from 50k unconditional latents using dense
population covariance and float64 SVD. EDM2-XXL and DiT use rank-20
IncrementalPCA, retaining five components, over 20k unconditional latents. Both
streaming estimators reached their sample cap without satisfying the configured
stability criteria; no claim of convergence is made. The optional regeneration
CLI preserves these estimator families. Finite-sample and numerical changes in
new estimates change the intervention, so paper runs require the supplied bases.
