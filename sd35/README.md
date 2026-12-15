# Regulation step on Stable Diffusion 3.5 Medium

`generate.py` samples SD 3.5 Medium with classifier-free guidance and writes two images per prompt from the same initial noise: plain CFG, and CFG with our regulation step. Defaults follow the paper: CFG weight 4.5, 40 steps, 1024x1024, `r = 5`, `z_max = 1.5`.

## Run

```bash
pip install torch diffusers transformers sentencepiece protobuf accelerate
huggingface-cli login          # the model is gated; accept its license on the model page first

python generate.py --examples examples.json --out outputs                     # the ten pairs of the paper
python generate.py --prompt "A person looking at a train going by." --seed 5134 --out outputs
```

A GPU with about 24 GB of memory is enough at the default `bfloat16` precision. Small pixel differences from the stored images are expected across GPU models and library versions.

## How the step is applied

SD 3.5 is a rectified-flow model with state `x_t = (1 - t) x_0 + t eps`. The step is computed in the coordinate `y = x_t / (1 - t) = x_0 + sigma eps` with `sigma = t / (1 - t)`, where the reference scale of eigenvector `k` is `sqrt(lambda_k + sigma^2)`, and the result is multiplied by `(1 - t)` again. It is applied to the latent at the start of every step except the first, where `t = 1`.

## Files

| File | Contents |
|---|---|
| `generate.py` | Self-contained sampling code with the `Regulation` class. |
| `assets/sd35_medium_uncond_basis_r5.pt` | Unconditional mean (262,144 values), five leading covariance eigenvectors and eigenvalues of the 16x128x128 latent, estimated from 20,000 unconditional samples. Details in the `.json` file next to it. |
| `assets/coco30k_prompts.jsonl.gz` | The 30,000 captions used for the quantitative evaluation, sampled with replacement from the MS-COCO 2017 validation captions (sampling seed 2026). The initial-noise seed of each image equals its index. |
| `examples.json` | Index, seed and prompt of the ten pairs of Figure 35. |
| `examples/` | The ten pairs: `<index>_cfg.png` and `<index>_cfg_ours.png`. |

## Examples

![CFG (left of each pair) and CFG with our regulation step (right)](examples/overview.jpg)

| Index (seed) | Prompt |
|---|---|
| 3892 | A woman wearing a creepy  mask standing next to a child. |
| 5134 | A person looking at a train going by. |
| 6052 | A train with lights on traveling on train tracks. |
| 7158 | a male and female a cake and a candle |
| 7443 | A dark skinned woman posses beneath an umbrella. |
| 8057 | A picture of a cell phone Calculator and a computer. |
| 10490 | A crows of people standing outside of a train. |
| 10970 | A desk containing a desktop and laptop computers. |
| 14552 | A man with a silly look playing a game with remote controllers. |
| 20663 | basketball players walking across a court with their coach |

Prompts are MS-COCO captions and are kept verbatim, including their original spelling. Images 6052 and 7443 are stored at 768x768, the others at 1024x1024.

## Quantitative results

30,000 images per method (Table 17 of the paper).

| Metric | CFG | CFG + ours |
|---|---|---|
| FID (lower is better) | 21.70 | 21.56 |
| FD-DINOv2 (lower is better) | 224.4 | 223.7 |
| Precision | 0.74 | 0.75 |
| Recall | 0.34 | 0.35 |
| HPSv2.1 | 28.59 | 28.68 |
| HSV saturation (lower is better) | 0.35 | 0.33 |
| ECA@10 (lower is better) | 0.96 | 0.51 |

The scripts used for the full 30,000-image run and its evaluation are in [`../experiments/13_sd35_extension/`](../experiments/13_sd35_extension/).
