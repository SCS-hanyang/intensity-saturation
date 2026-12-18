# Understanding Intensity Saturation in Diffusion Models through Data Covariance

[Changsu Shin](https://github.com/SCS-hanyang), Sungyoon Lee<br>
Department of Artificial Intelligence, Hanyang University<br>
ICLR 2027

[Project page](https://scs-hanyang.github.io/intensity-saturation/) | [Paper](https://openreview.net/forum?id=IulkmLt3Qk) | [Class statistics](statistics/README.md)

![Images generated with CFG, APG and CFG++ on EDM2-XXL, without and with our regulation step](assets/figures/fig7_regulation_examples.png)

*Top: EDM2-XXL samples with CFG, APG and CFG++. Bottom: the same guidance methods, initial noise and class labels with our regulation step added.*

Diffusion models often produce images in which broad regions are excessively bright or dark. We call this **intensity saturation**. This repository contains the code for our analysis of where it comes from, and for the regulation step we propose to reduce it.

## Summary

**Saturation comes from large coefficients along the leading eigenvectors.** Along the leading eigenvectors of the data covariance, the coefficient of a generated image is approximately a linear function of its value in the initial noise. These eigenvectors represent broad brightness variations, so a large initial coefficient stays large and makes a broad region too bright or too dark. Saturated regions can therefore be predicted from the initial noise, without running the network.

![Intensity saturation and its linearity from the initial noise](assets/figures/fig1_saturation_and_linearity.png)

**Guidance changes the type and the area of saturation.** Without guidance, saturation is mostly one-sided (dark or bright). Under classifier-free guidance, dark and bright regions more often appear together and the saturated area grows on average. For an individual sample, however, guidance can increase or decrease saturation. A linear analysis of CFG (mean shift and variance scaling along the top eigenvector) explains which way it goes from the class and the initial coefficient.

![Initial coefficients and changes in saturated area with CFG](assets/figures/fig6_cfg_initial_coefficients.png)

**A regulation step reduces excessive saturation.** At each sampling step we damp large coefficients along the `r` leading eigenvectors of the unconditional covariance and leave small ones nearly unchanged:

```
a_k  <-  a_k / sqrt(1 + w_k(sigma) * z_k^2 / z_max^2),      z_k = a_k / sqrt(lambda_k + sigma^2)
```

Here `a_k = u_k^T (x - mu)` is the current coefficient along eigenvector `u_k`, `lambda_k` is its eigenvalue, and `w_k(sigma)` distributes the correction across noise levels. The step needs no extra network evaluations and can be combined with different guidance methods. We use `r = 5` and `z_max = 2` for the ImageNet models.

## Results

Selected rows of Table 2 in the paper (50,000 images per setting, ImageNet 512x512). ECA@10 measures the average image area that is saturated beyond 10% of the image, multiplied by 100. Lower is better for ECA@10 and FD-DINOv2.

| Model | Guidance | ECA@10 | Precision | HPSv2.1 | FD-DINOv2 | Recall |
|---|---|---|---|---|---|---|
| EDM2-S | CFG (w = 4) | 8.83 | 0.79 | 24.74 | 94.5 | 0.37 |
| | CFG + ours | **6.26** | **0.80** | **24.94** | **92.3** | 0.36 |
| EDM2-XXL | CFG (w = 2) | 3.01 | 0.85 | 24.97 | 32.6 | 0.49 |
| | CFG + ours | **1.47** | **0.87** | **25.14** | 32.8 | 0.47 |
| DiT-XL/2 | CFG (w = 4) | 8.00 | 0.89 | 25.62 | 96.4 | 0.20 |
| | CFG + ours | **4.89** | **0.91** | **26.05** | **93.8** | 0.19 |

All 24 settings (three models, four guidance methods, with and without our step) are in [`regulation/results/table_50k.csv`](regulation/results/table_50k.csv). Recall generally decreases slightly, which the paper discusses.

## Repository layout

| Folder | Contents |
|---|---|
| [`regulation/`](regulation/) | The regulation step with CFG, APG, CFG++ and guidance interval on EDM2-S, EDM2-XXL and DiT-XL/2, including generation, the six metrics and the table. This is the code submitted with the paper. |
| [`saturation_prediction/`](saturation_prediction/) | Predicting saturated regions of unguided EDM samples from the initial noise, with 17 examples from the paper. |
| [`sd35/`](sd35/) | The regulation step on Stable Diffusion 3.5 Medium, with the prompts and image pairs shown in the paper. |
| [`statistics/`](statistics/) | Description of the per-class mean and covariance of the EDM ImageNet-64 model (50 classes and the unconditional model) and the download link. |
| [`experiments/`](experiments/) | Analysis code behind each figure, table and appendix of the paper. |
| [`docs/`](docs/) | Source of the project page. |

## Quick start

### Predict saturated regions from the initial noise

Download the class statistics ([`statistics/README.md`](statistics/README.md)), then:

```bash
pip install numpy torch pillow
cd saturation_prediction
python predict.py --stats /path/to/EDM_ImageNet64_statistics --examples examples/examples.npz --out outputs
```

This needs no network weights. Each output shows a generated sample and the same sample with the region predicted from its initial noise overlaid in red.

![Samples and predicted saturated regions](saturation_prediction/examples/overview.png)

### Stable Diffusion 3.5 Medium with the regulation step

```bash
pip install torch diffusers transformers sentencepiece protobuf accelerate
cd sd35
python generate.py --examples examples.json --out outputs
```

Each prompt is generated twice from the same initial noise, with CFG and with CFG plus our step. See [`sd35/README.md`](sd35/README.md).

![CFG (left of each pair) and CFG with our regulation step (right) on SD 3.5 Medium](sd35/examples/overview.jpg)

### ImageNet benchmark (EDM2-S, EDM2-XXL, DiT-XL/2)

See [`regulation/README.md`](regulation/README.md) for environment setup, checkpoint preparation, a small generation test, the full 50,000-image runs and metric evaluation.

## Citation

```bibtex
@inproceedings{shin2027intensity,
  title   = {Understanding Intensity Saturation in Diffusion Models through Data Covariance},
  author  = {Shin, Changsu and Lee, Sungyoon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year    = {2027},
  url     = {https://openreview.net/forum?id=IulkmLt3Qk}
}
```

## License and third-party material

This repository includes code derived from [EDM](https://github.com/NVlabs/edm) and [EDM2](https://github.com/NVlabs/edm2) (CC BY-NC-SA 4.0), [DiT](https://github.com/facebookresearch/DiT) (CC BY-NC 4.0) and [DINOv2](https://github.com/facebookresearch/dinov2) (Apache 2.0). Those files keep their original licenses. Pretrained models, ImageNet and MS-COCO are not redistributed and must be obtained under their own terms. Details are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

No separate license has been attached to the authors' own code yet. Until one is added, please contact the authors before reusing it beyond reproducing the results of the paper.
