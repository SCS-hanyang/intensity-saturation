#!/usr/bin/env python3
"""Cosine similarity between the class-conditional top-1 eigenvector u1_c and the unconditional
top-1 eigenvector u1_u, compared between classes where the per-class saturation/top-1 association
is reversed (P(T1 up | S up) < P(T1 up | S down), |dS| >= 5 pp) and the remaining classes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = Path('/path/to/workspace/Linear_CFG/edm/correlation_with_saturation_and_top_eigenvector_in_CFG/cond_uncond_u1_cosine.py').parent
DATA = Path("/path/to/outputs/Covariance_ImageNetGenerated")
BASIS = ROOT.parent / "ris_and_initial_noise_correlation/results/cache"
OUT = ROOT / "results/cond_uncond_u1_cosine"
OUT.mkdir(parents=True, exist_ok=True)
KS = (1, 3, 5, 10)

U, S, _ = torch.load(DATA / "uncond/covariance.pt", map_location="cpu", mmap=True)
assert torch.all(S[1:] <= S[:-1] + 1e-6 * S[0])
Uu = U[:, :max(KS)].to(torch.float64).numpy()          # unconditional leading eigenvectors
lam_u = S[:max(KS)].to(torch.float64).numpy()

rows = []
for f in sorted(BASIS.glob("class_*_top25.npz")):
    cid = int(f.name.split("_")[1])
    if not (ROOT / "results/cache" / f"class_{cid:03d}.npz").is_file():
        continue                                        # keep to the 50 analysed classes
    with np.load(f) as d:
        Bc = d["basis"].astype(np.float64); lam_c = d["eigenvalues"]
    u1 = Bc[:, 0] / np.linalg.norm(Bc[:, 0])
    r = dict(class_idx=cid, cos_u1c_u1u=float(abs(u1 @ Uu[:, 0])), lambda1_cond=float(lam_c[0]),
             lambda1_ratio_cond_over_uncond=float(lam_c[0] / lam_u[0]))
    for k in KS:                                        # energy of u1_c inside the top-k unconditional subspace
        r[f"energy_u1c_in_uncond_top{k}"] = float(np.sum((u1 @ Uu[:, :k]) ** 2))
    # which unconditional eigenvector is u1_c most aligned with
    c = np.abs(u1 @ Uu); r["best_uncond_rank"] = int(np.argmax(c) + 1); r["best_uncond_cos"] = float(c.max())
    rows.append(r)
df = pd.DataFrame(rows).sort_values("class_idx").reset_index(drop=True)
assert len(df) == 50

for comp in ("w2", "w3"):
    pc = pd.read_csv(ROOT / "results/tables/per_class_top1_thr5pp.csv")
    pc = pc[pc.comparison == f"w1->{comp}"].set_index("class_idx")
    df[f"gap_{comp}"] = (pc.frac_T_up_given_S_up - pc.frac_T_up_given_S_down).reindex(df.class_idx).values * 100
    df[f"reversed_{comp}"] = df[f"gap_{comp}"] < 0
df.to_csv(OUT / "per_class.csv", index=False)

report = {}
for comp in ("w2", "w3"):
    rev, non = df[df[f"reversed_{comp}"]], df[~df[f"reversed_{comp}"]]
    r = dict(reversed_classes=rev.class_idx.tolist(), n_reversed=len(rev), n_not_reversed=len(non))
    for col in ["cos_u1c_u1u"] + [f"energy_u1c_in_uncond_top{k}" for k in KS]:
        r[col] = dict(reversed_mean=float(rev[col].mean()), reversed_values=[round(v, 4) for v in rev[col]],
                      not_reversed_mean=float(non[col].mean()), not_reversed_median=float(non[col].median()),
                      not_reversed_min=float(non[col].min()), not_reversed_max=float(non[col].max()),
                      mannwhitney_p=float(stats.mannwhitneyu(rev[col], non[col], alternative="two-sided").pvalue))
    r["spearman_gap_vs_cos"] = stats.spearmanr(df[f"gap_{comp}"], df.cos_u1c_u1u)._asdict()
    r["spearman_gap_vs_energy_top5"] = stats.spearmanr(df[f"gap_{comp}"], df.energy_u1c_in_uncond_top5)._asdict()
    report[f"w1->{comp}"] = r
(OUT / "summary.json").write_text(json.dumps(report, indent=1, default=float))

pd.set_option("display.width", 200)
print(df[["class_idx", "cos_u1c_u1u", "energy_u1c_in_uncond_top5", "best_uncond_rank", "best_uncond_cos", "gap_w2", "reversed_w2", "gap_w3", "reversed_w3"]].round(3).to_string(index=False))
print(json.dumps({c: {k: v for k, v in r.items() if k in ("reversed_classes", "cos_u1c_u1u", "energy_u1c_in_uncond_top5", "spearman_gap_vs_cos")} for c, r in report.items()}, indent=1, default=float))
