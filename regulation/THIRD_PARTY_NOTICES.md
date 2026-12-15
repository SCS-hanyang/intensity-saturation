# Third-party code and assets

Third-party code retains its upstream copyright headers and licenses. Bundling
it here does not relicense it. This source archive is prepared as research
supplementary material; no new license is asserted over third-party code,
model weights, or datasets.

| Component | Origin | Included license |
|---|---|---|
| EDM2 checkpoint runtime (`dnnlib`, `torch_utils`, `training`) | https://github.com/NVlabs/edm2 | `regbench/vendor/edm2/LICENSE.txt` (CC BY-NC-SA 4.0) |
| DiT iDDPM diffusion implementation | https://github.com/facebookresearch/DiT, commit `ed81ce2229091fd4ecc9a223645f95cf379d582b` | `regbench/vendor/dit/LICENSE.txt` (CC BY-NC 4.0) |
| DINOv2 backbone/hub support | https://github.com/facebookresearch/dinov2; exact locally evaluated source files archived here | `regbench/vendor/dinov2/LICENSE` (Apache 2.0) |

The ImageNet center-crop and Fréchet evaluation conventions in
`regbench/metric_core.py` follow the EDM2 evaluation implementation; corresponding
EDM2 notices apply to derived code. Upstream source headers in vendored files
are left intact. `docs/vendor_hashes.json` records the supplied source snapshot.

External dependencies are installed rather than bundled: PyTorch/torchvision,
Diffusers, Hugging Face Hub, HPSv2, NumPy, SciPy and scikit-learn. The fixed HPS
prompt list uses torchvision's ImageNet category names.

## Assets obtained separately

- EDM2 pretrained weights and aggregate ImageNet reference statistics: NVIDIA
  EDM2 public distribution, exact filenames/hashes in `assets/checkpoint_hashes.json`.
- DiT-XL/2-512: https://huggingface.co/facebook/DiT-XL-2-512
- EDM2 VAE: https://huggingface.co/stabilityai/sd-vae-ft-mse
- HPSv2.1: https://huggingface.co/xswu/HPSv2
- DINOv2 ViT-L/14: upstream Meta checkpoint.
- StyleGAN InceptionV3 detector: NVIDIA public metrics checkpoint.
- ImageNet training images: obtained by the reproducer under ImageNet's terms.

The supplied PCA bases contain compact aggregate statistics from unconditional
model samples, not ImageNet pixels. Large pretrained weights, feature banks,
and generated datasets are intentionally not part of this source archive.

## Method references

- Karras et al., *Analyzing and Improving the Training Dynamics of Diffusion
  Models* (EDM2), 2024.
- Peebles and Xie, *Scalable Diffusion Models with Transformers* (DiT), 2023.
- Ho and Salimans, *Classifier-Free Diffusion Guidance*, 2022.
- Sadat et al., *Eliminating Oversaturation and Artifacts of High Guidance Scales
  in Diffusion Models* (APG), 2025.
- Chung et al., *CFG++: Manifold-constrained Classifier Free Guidance for
  Diffusion Models*, 2024.
- Kynkäänniemi et al., *Improved Precision and Recall Metric for Assessing
  Generative Models*, 2019.

Full version identifiers, source file hashes and exact numerical settings are
provided alongside the implementation, without introducing a paper title or
author identity into this supplementary archive.
