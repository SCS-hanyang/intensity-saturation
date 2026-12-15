# Validation performed on this submission

These checks validate the packaged implementations and execution paths. They do
**not** constitute a new full reproduction of the paper's 1.2 million images.

## Completed checks

- Nine automated tests pass: the complete case matrix and coefficients, APG
  projection/momentum/reset, the cubic closed-form cumulative dose and untouched
  orthogonal component, both CFG++ update forms, interval boundaries, exact ECA
  thresholds/HSV averaging, feature covariance/precision/recall/Fréchet kernels,
  corrected table values and rejection of 8k/incomplete tables, and rejection of
  smoke outputs by the full evaluator.
- **All 24 configurations generated one 512×512 RGB PNG each**, from real
  checkpoints on an NVIDIA A40 (48 GiB), using batch size 1. This exercised
  conditional/unconditional checkpoint loading, regulation, all four samplers,
  VAE decoding, atomic PNG writes, and per-image records.
- All three model asset sets and packaged basis hashes were checked against
  the recorded identities. Bundled PCA `U`, mean and eigenvalue tensors match
  the original tensor hashes; only private path metadata was removed.
- Inception, DINOv2 and HPSv2.1 executed on two existing 512×512 images. Feature
  shapes were `(2,2048)` and `(2,1024)`; outputs were finite. HPS score differences
  from archived per-image values were approximately `3.10e-5` and `2.69e-5`.
- Thirteen locally available historical images were compared with packaged
  generation at sample index 0. Mean absolute RGB differences ranged from
  `0.0402` to `1.0344` on the 0–255 scale. They are **not byte-identical**; these
  comparisons used batch size 1 and do not reproduce every original batch/
  hardware setting. This check must not be interpreted as full metric parity.
- A source-only ZIP was extracted into a separate temporary directory; all nine
  tests and archived-table rendering passed there with an empty PYTHONPATH.
  All packaged file checksums verified.
- Source syntax compilation and undefined-name checks passed. The generated
  LaTeX table compiled with `pdflatex`, `booktabs`, and `amsmath`.
- The corrected reference table contains all 24 cases and uses only 50k
  measurement values. It is an archived reference, separate from recomputation.

Machine-readable, path-free summaries are in `docs/validation/`.

## Scope not executed during packaging

- No full 50,000-image regeneration or neural metric evaluation for any case.
- No new ImageNet reference-bank extraction or unconditional PCA estimation.
- No fresh network download of the multi-gigabyte checkpoints, and no clean
  online dependency installation; existing matching assets/environments were
  used. The preparation scripts and exact expected hashes are supplied.
- No claim of bitwise parity across CUDA, PyTorch, GPU or batching changes.

The core generation algorithms retain the original mathematical operations.
Packaging changes replace experiment-specific paths/entry points with a
configuration file, enforce immutable case/asset identities, add verified
resumption and full-50k validation, and centralize table rendering.
