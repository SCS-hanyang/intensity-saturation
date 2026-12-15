# Analysis code by paper section

This folder holds the scripts behind the figures, tables and appendices of the paper, grouped by experiment. They are the scripts as they were run on our cluster, with data, logs and generated images removed.

**Before running a script, set its paths.** Locations on our machines were replaced by placeholders:

| Placeholder | Meaning |
|---|---|
| `/path/to/workspace` | Root under which the folders named `Linear_CFG/...` in this directory were laid out |
| `/path/to/outputs` | Generated images, latents and class statistics (the EDM statistics are in [`../statistics/`](../statistics/README.md)) |
| `/path/to/datasets` | ImageNet, MS-COCO and the Hugging Face cache |

`.sh` and `.sbatch` files are Slurm job scripts and need the partition, node and account names of your own cluster. Self-contained and tested entry points for the main results are in [`../regulation/`](../regulation/), [`../saturation_prediction/`](../saturation_prediction/) and [`../sd35/`](../sd35/).

| Folder | Paper items |
|---|---|
| `00_shared` | Shared model, sampler, guidance and metric code (EDM and EDM2 utilities) |
| `01_covariance_and_bases` | Mean, covariance and eigenvector estimation: Section 3, Appendices A, O, P |
| `02_initial_final_linearity` | Figure 1(b), Appendices B and C, Figures 8 to 18, Tables 4 to 8 |
| `03_eigenvector_alignment_and_visualization` | Figure 2, Appendices D and E, Figures 19 and 20 |
| `04_saturation_prediction` | Figure 1(a,c,d), Table 1, Appendices F and G, Figure 21, Tables 9 to 11 |
| `05_saturation_types_and_mode_ablation` | Figures 3 to 5, Appendices H and I, Figures 22 and 23 |
| `06_cfg_mean_shift_and_variance` | Figure 6, Appendices J to M, Figures 24 to 27 |
| `07_regulation_benchmark` | Section 5, Figure 7, Table 2, Appendices O, P, X (FDG, CFG-rescale, EP-CFG), Tables 13, 14, 19 |
| `08_dynamic_thresholding` | Appendix N, Figure 28, Table 12 |
| `09_eca_and_image_quality` | Appendix Q, Figure 29 |
| `10_cfg_weight_and_matched_recall` | Appendix R, Figures 30 and 31 |
| `11_rank_and_zmax_sweeps` | Appendix S, Figures 32 and 33 |
| `12_brightness_and_diversity` | Appendix T, Table 15, Figure 34 |
| `13_sd35_extension` | Appendix U, Table 17, Figure 35 |
| `14_training_data_saturation` | Appendix V, Figure 36 |
| `15_real_imagenet_statistics` | Appendix A.1 and Table 3 (statistics from real ImageNet images, independent evaluation seeds), Appendix W and Table 18 (regulation with real ImageNet statistics) |

Files under `00_shared/Linear_CFG/edm` and `00_shared/Linear_CFG/edm2` that come from the NVIDIA EDM and EDM2 repositories keep their original headers and license (see [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)).
