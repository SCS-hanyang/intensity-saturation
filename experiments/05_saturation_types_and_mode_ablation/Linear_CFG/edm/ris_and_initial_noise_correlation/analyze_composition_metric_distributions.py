#!/usr/bin/env python3
"""Reproduce the composition figure and inspect sample/class heterogeneity.

Run with the workspace's .venv/bin/python. No model inference is required.
All distributions are exact (no sample subsampling); plotted ECDFs compress ties.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_ris_composition_precision_recall import COHORTS, GROUPS, METHODS, composition_masks

STEM = "composition_precision_recall_sample_macro_alpha095_minmax0p1"
COLORS = ["#3274a1", "#dd8452"]
METRICS = ("precision", "recall")
QUANTILES = [.01, .05, .1, .25, .5, .75, .9, .95, .99]
QKEYS = ["q01", "q05", "q10", "q25", "median", "q75", "q90", "q95", "q99"]


def describe(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"valid_n": 0, **{k: np.nan for k in ["mean", "std", *QKEYS,
                "zero_fraction", "one_fraction", "below_0p1_fraction", "above_0p9_fraction"]}}
    return {"valid_n": len(v), "mean": float(v.mean()), "std": float(v.std()),
            **dict(zip(QKEYS, np.quantile(v, QUANTILES))),
            "zero_fraction": float(np.mean(v == 0)), "one_fraction": float(np.mean(v == 1)),
            "below_0p1_fraction": float(np.mean(v < .1)),
            "above_0p9_fraction": float(np.mean(v > .9))}


def cohort_title(cohort):
    coverage = dict(COHORTS)[cohort]
    return "All W/B RIS" if coverage is None else f"Coverage >= {coverage:.0%}"


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def grid(title, ylabel):
    fig, axes = plt.subplots(5, 4, figsize=(19, 16), layout="constrained")
    fig.suptitle(title + "\nalpha=0.95 | minority/majority boundary=10%", fontsize=17)
    for ri, (cohort, _) in enumerate(COHORTS):
        for gi, (group, label) in enumerate(GROUPS.items()):
            for mi, metric in enumerate(METRICS):
                ax = axes[ri, gi * 2 + mi]
                ax.set_title(f"{cohort_title(cohort)} | {label}\n{metric.capitalize()}", fontsize=10)
                ax.set_ylabel(ylabel)
                ax.grid(alpha=.17)
                ax.set_axisbelow(True)
    return fig, axes


def method_legend(fig, extra=()):
    handles = [Line2D([], [], color=c, lw=2, label=label)
               for c, label in zip(COLORS, METHODS.values())]
    fig.legend(handles=[*handles, *extra], loc="outside lower center", ncol=4, fontsize=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path,
                        default=Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_composition_metric_distributions.py').parent / "results/ris_mask_prediction")
    args = parser.parse_args()
    root = args.results_root
    out = root / "composition_distributions_alpha095_minmax0p1"
    for folder in [out, out / "tables", out / "figures"]:
        folder.mkdir(exist_ok=True)
    source = root / "tables" / f"{STEM}_per_sample.csv.gz"
    samples = pd.read_csv(source)
    audit = json.loads((root / "tables" / f"{STEM}.json").read_text())
    assert audit["alpha"] == .95 and audit["minority_to_majority_threshold"] == .1
    assert not samples.duplicated(["class_idx", "seed"]).any()
    assert samples.class_idx.nunique() == audit["n_classes"]
    masks = composition_masks(samples.white_count, samples.black_count, .1)
    np.testing.assert_array_equal(samples.composition,
                                 np.select(list(masks.values()), list(masks), default="invalid"))
    assert (samples.white_count + samples.black_count <= samples.actual_count).all()
    # Validate cached counts against the raw arrays, including sample identity.
    for cls, sub in samples.groupby("class_idx", sort=True):
        with np.load(root / "raw" / f"class_{cls:03d}.npz") as raw:
            ai, = np.flatnonzero(np.isclose(raw["ris_thresholds"], .95))
            np.testing.assert_array_equal(sub.seed, raw["seeds"])
            np.testing.assert_array_equal(sub.actual_count, raw["actual_count"][ai])
            for method in METHODS:
                mi = list(raw["method_ids"]).index(method)
                for name in ("predicted_count", "intersection_count"):
                    np.testing.assert_array_equal(sub[f"{method}_{name}"], raw[name][ai, mi])
    for method in METHODS:
        intersection = samples[f"{method}_intersection_count"]
        predicted = samples[f"{method}_predicted_count"]
        assert ((intersection >= 0) & (intersection <= np.minimum(predicted, samples.actual_count))).all()
        for metric, denominator in [("precision", predicted), ("recall", samples.actual_count)]:
            samples[f"{method}_{metric}"] = intersection / denominator.replace(0, np.nan)
    samples["actual_coverage"] = samples.actual_count / 4096
    samples.to_csv(out / "tables/per_sample_metrics.csv.gz", index=False)
    from torchvision.models import ResNet50_Weights
    names = ResNet50_Weights.DEFAULT.meta["categories"]
    reference = pd.read_csv(root / "tables" / f"{STEM}.csv")
    sample_rows, class_rows, influence_rows, tail_rows, extreme_rows = [], [], [], [], []
    subsets = {}
    for cohort, coverage in COHORTS:
        selected = samples if coverage is None else samples[samples.actual_count >= math.ceil(4096 * coverage)]
        for group in GROUPS:
            sub = selected[selected.composition == group]
            subsets[cohort, group] = sub
            for method in METHODS:
                ref = reference[(reference.cohort == cohort) & (reference.composition == group)
                                & (reference.method_id == method)].iloc[0]
                assert len(sub) == ref.n_samples
                for metric in METRICS:
                    key = dict(cohort=cohort, composition=group, method_id=method, metric=metric)
                    column = f"{method}_{metric}"
                    valid = sub[sub[column].notna()]
                    v = np.sort(valid[column].to_numpy())
                    stats = describe(v)
                    np.testing.assert_allclose(stats["mean"], ref[metric], rtol=1e-12, atol=1e-12)
                    assert stats["valid_n"] == ref[f"{metric}_valid_n"]
                    sample_rows.append({**key, "n_samples": len(sub), "undefined_n": len(sub)-len(v), **stats})
                    local_classes = []
                    for cls, csub in sub.groupby("class_idx"):
                        cs = describe(csub[column])
                        row = {**key, "class_idx": int(cls), "class_name": names[int(cls)],
                               "n_samples": len(csub), "undefined_n": len(csub)-cs["valid_n"], **cs}
                        local_classes.append(row)
                    c = pd.DataFrame(local_classes)
                    nonempty = c[c.valid_n > 0].copy()
                    n, mean = len(v), v.mean()
                    total = v.sum()
                    c["valid_sample_weight"] = c.valid_n / n
                    c["leave_class_out_mean"] = (total - c.valid_n*c["mean"].fillna(0)) / (n-c.valid_n)
                    c["leave_class_out_delta"] = c.leave_class_out_mean - mean
                    class_rows.extend(c.to_dict("records"))
                    worst = c.loc[c.leave_class_out_delta.abs().idxmax()]
                    sst = ((v-mean)**2).sum()
                    between = (nonempty.valid_n * (nonempty["mean"]-mean)**2).sum()
                    k = min(5, len(nonempty)-1)
                    low_c = nonempty.nsmallest(k, "mean")
                    high_c = nonempty.nlargest(k, "mean")
                    def without_classes(frame):
                        return (total-(frame.valid_n*frame["mean"]).sum())/(n-frame.valid_n.sum())
                    influence_rows.append({**key, "sample_mean": mean,
                        "class_equal_mean": nonempty["mean"].mean(),
                        "class_equal_minus_sample_mean": nonempty["mean"].mean()-mean,
                        "class_mean_min": nonempty["mean"].min(), "class_mean_max": nonempty["mean"].max(),
                        "represented_classes": len(nonempty), "classes_n_ge30": int((nonempty.valid_n>=30).sum()),
                        "between_class_variance_fraction": between/sst if sst else np.nan,
                        "top5_classes_sample_share": nonempty.nlargest(5, "valid_n").valid_n.sum()/n,
                        "max_abs_leave_class_out_delta": abs(worst.leave_class_out_delta),
                        "most_influential_class": int(worst.class_idx),
                        "most_influential_class_name": worst.class_name,
                        "most_influential_class_n": int(worst.valid_n),
                        "most_influential_class_mean": worst["mean"],
                        "most_influential_class_delta": worst.leave_class_out_delta,
                        "drop_bottom5_classes_mean": without_classes(low_c),
                        "drop_top5_classes_mean": without_classes(high_c),
                        "bottom5_class_ids": ";".join(low_c.class_idx.astype(str)),
                        "top5_class_ids": ";".join(high_c.class_idx.astype(str)),
                        "max_abs_leave_sample_out_delta": max(abs((mean-v[0])/(n-1)), abs((mean-v[-1])/(n-1)))})
                    for fraction in [0, .01, .05, .1]:
                        cut = int(np.floor(n*fraction))
                        for mode, values in [("drop_low", v[cut:]), ("drop_high", v[:n-cut]),
                                             ("drop_both", v[cut:n-cut])]:
                            tail_rows.append({**key, "tail_fraction": fraction, "removed_per_tail": cut,
                                              "mode": mode, "remaining_n": len(values),
                                              "mean": values.mean(), "delta": values.mean()-mean})
                    for direction, ordered in [("lowest", valid.nsmallest(10, column)),
                                               ("highest", valid.nlargest(10, column))]:
                        for _, row in ordered.iterrows():
                            extreme_rows.append({**key, "direction": direction, "class_idx": row.class_idx,
                                "class_name": names[int(row.class_idx)], "seed": row.seed,
                                "value": row[column], "actual_count": row.actual_count,
                                "predicted_count": row[f"{method}_predicted_count"],
                                "intersection_count": row[f"{method}_intersection_count"]})
        print(f"Validated and summarized {cohort}", flush=True)
    summary, classes, influence, tails = map(pd.DataFrame, [sample_rows, class_rows, influence_rows, tail_rows])
    for name, frame in [("sample_distribution_summary", summary), ("per_class_metrics", classes),
                        ("class_influence_summary", influence), ("sample_tail_sensitivity", tails),
                        ("extreme_sample_ids", pd.DataFrame(extreme_rows))]:
        frame.to_csv(out / "tables" / f"{name}.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = grid("Per-sample precision / recall distributions (exact ECDF)", "Fraction of valid samples <= x")
    for ri, (cohort, _) in enumerate(COHORTS):
        for gi, group in enumerate(GROUPS):
            sub = subsets[cohort, group]
            for mi, metric in enumerate(METRICS):
                ax = axes[ri, gi*2+mi]
                for method, color in zip(METHODS, COLORS):
                    v = sub[f"{method}_{metric}"].dropna().to_numpy()
                    x, counts = np.unique(v, return_counts=True)
                    ax.step(np.r_[0, x, 1], np.r_[0, counts.cumsum()/len(v), 1], where="post", color=color)
                    ax.axvline(v.mean(), color=color, lw=1, linestyle="--", alpha=.8)
                    ax.plot(np.median(v), .5, marker="o", color=color, ms=5)
                ode = summary[(summary.cohort==cohort)&(summary.composition==group)&
                              (summary.metric==metric)&(summary.method_id=="full_probability_ode")].iloc[0]
                ax.text(.98, .04, f"ODE n={ode.valid_n:,}\nmean {ode['mean']:.3f} | median {ode['median']:.3f}\n"
                        f"P(x=0)={ode.zero_fraction:.1%}", ha="right", transform=ax.transAxes, fontsize=9,
                        bbox=dict(facecolor="white", alpha=.85, edgecolor="none"))
                ax.set(xlim=(0,1), ylim=(0,1.02), xlabel=metric.capitalize())
    method_legend(fig, [Line2D([], [], color="gray", linestyle="--", label="Sample mean"),
                        Line2D([], [], color="gray", marker="o", linestyle="none", label="Sample median")])
    save(fig, out, "01_sample_distributions")
    fig, axes = grid("Distribution of class means | each point = one class (equal class weight)", "Method")
    for ri, (cohort, _) in enumerate(COHORTS):
        for gi, group in enumerate(GROUPS):
            for mi, metric in enumerate(METRICS):
                ax = axes[ri, gi*2+mi]
                for pos, (method, color) in enumerate(zip(METHODS, COLORS)):
                    c = classes[(classes.cohort==cohort)&(classes.composition==group)&
                                (classes.metric==metric)&(classes.method_id==method)&(classes.valid_n>0)]
                    vals = c["mean"].to_numpy()
                    bp = ax.boxplot([vals], positions=[pos], vert=False, widths=.35, showfliers=False,
                                    patch_artist=True, manage_ticks=False)
                    bp["boxes"][0].set(facecolor=color, alpha=.18)
                    jitter = .13*np.sin(np.arange(len(c))*2.4)
                    enough = c.valid_n.to_numpy() >= 30
                    ax.scatter(vals[enough], (pos+jitter)[enough], s=16, color=color, alpha=.65)
                    ax.scatter(vals[~enough], (pos+jitter)[~enough], s=22, facecolors="none", edgecolors=color)
                    inf = influence[(influence.cohort==cohort)&(influence.composition==group)&
                                    (influence.metric==metric)&(influence.method_id==method)].iloc[0]
                    ax.scatter(inf.sample_mean, pos, color="black", marker="D", s=24, zorder=5)
                    ax.text(.99, .97-pos*.12, f"{'ODE' if pos==0 else 'Heun'}: {len(c)} classes; "
                            f"{(~enough).sum()} with n<30", ha="right", va="top", transform=ax.transAxes, fontsize=8)
                ax.set(xlim=(0,1), ylim=(-.5,1.8), yticks=[0,1], yticklabels=["ODE","Heun"], xlabel="Within-class sample mean")
    method_legend(fig, [Line2D([], [], color="black", marker="D", linestyle="none", label="Original sample-macro mean"),
                        Line2D([], [], color="gray", marker="o", markerfacecolor="none", linestyle="none", label="Class n < 30")])
    save(fig, out, "02_class_mean_distributions")
    fig, axes = grid("Sensitivity to removing extreme samples | dashed: upper tail; solid: lower tail", "Change in mean (percentage points)")
    for ri, (cohort, _) in enumerate(COHORTS):
        for gi, group in enumerate(GROUPS):
            for mi, metric in enumerate(METRICS):
                ax = axes[ri, gi*2+mi]
                for method, color in zip(METHODS, COLORS):
                    t = tails[(tails.cohort==cohort)&(tails.composition==group)&
                              (tails.metric==metric)&(tails.method_id==method)]
                    for mode, style in [("drop_low", "-"), ("drop_high", "--")]:
                        s = t[t["mode"]==mode]
                        ax.plot(s.tail_fraction*100, s.delta*100, color=color, ls=style, marker="o", ms=3)
                ax.axhline(0, color="gray", lw=.6)
                ax.set(xlabel="Samples removed (%)", xticks=[0,1,5,10], ylim=(-10.5,10.5))
    method_legend(fig)
    save(fig, out, "03_sample_tail_sensitivity")
    fig, axes = grid("Class influence on the original sample-macro mean", "Change in mean (percentage points)")
    for ri, (cohort, _) in enumerate(COHORTS):
        for gi, group in enumerate(GROUPS):
            for mi, metric in enumerate(METRICS):
                ax = axes[ri, gi*2+mi]
                for pos, (method, color) in enumerate(zip(METHODS, COLORS)):
                    c = classes[(classes.cohort==cohort)&(classes.composition==group)&
                                (classes.metric==metric)&(classes.method_id==method)&(classes.valid_n>0)]
                    inf = influence[(influence.cohort==cohort)&(influence.composition==group)&
                                    (influence.metric==metric)&(influence.method_id==method)].iloc[0]
                    ax.scatter(pos+.12*np.sin(np.arange(len(c))*2.4), c.leave_class_out_delta*100,
                               color=color, s=15, alpha=.6)
                    ax.scatter(pos+2, inf.class_equal_minus_sample_mean*100, color=color, marker="D", s=35)
                    ax.text(.03, .97-pos*.11, f"{'ODE' if pos==0 else 'Heun'} max: class {inf.most_influential_class} "
                            f"({inf.most_influential_class_delta*100:+.2f} pp)", transform=ax.transAxes, va="top", fontsize=8)
                ax.axhline(0, color="gray", lw=.7)
                ax.set(xticks=[0,1,2,3], xticklabels=["ODE\nLOCO", "Heun\nLOCO", "ODE\nequal", "Heun\nequal"],
                       ylim=(-5.5,5.5), xlim=(-.4,3.4))
    method_legend(fig, [Line2D([], [], color="gray", marker="o", linestyle="none", label="LOCO: leave one class out"),
                        Line2D([], [], color="gray", marker="D", linestyle="none", label="Equal weight per class")])
    save(fig, out, "04_class_influence")
    class_ids = sorted(samples.class_idx.unique())
    for method in METHODS:
        fig, axes = plt.subplots(1, 4, figsize=(19,20), layout="constrained", sharey=True)
        fig.suptitle(f"{METHODS[method]} | class means and valid sample counts\n"
                     "Cells: mean / n | gray: no valid sample | *: n < 30", fontsize=16)
        for gi, group in enumerate(GROUPS):
            for mi, metric in enumerate(METRICS):
                ax = axes[gi*2+mi]
                c = classes[(classes.composition==group)&(classes.metric==metric)&(classes.method_id==method)]
                means = c.pivot(index="class_idx", columns="cohort", values="mean").reindex(index=class_ids, columns=[x[0] for x in COHORTS])
                counts = c.pivot(index="class_idx", columns="cohort", values="valid_n").reindex_like(means).fillna(0)
                cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#e5e5e5")
                im = ax.imshow(means, vmin=0, vmax=1, cmap=cmap, aspect="auto")
                for i in range(len(class_ids)):
                    for j in range(5):
                        v, n = means.iloc[i,j], int(counts.iloc[i,j])
                        if n:
                            ax.text(j,i,f"{v:.2f}/{n}{'*' if n<30 else ''}", ha="center", va="center",
                                    fontsize=6.5, color="white" if v<.48 else "black")
                ax.set(title=f"{GROUPS[group]} | {metric.capitalize()}", xticks=range(5),
                       xticklabels=["All",">=5%",">=10%",">=20%",">=50%"], yticks=range(len(class_ids)),
                       yticklabels=[f"{c:03d} {names[c][:22]}" for c in class_ids])
                ax.tick_params(axis="y", labelsize=8)
        fig.colorbar(im, ax=axes, shrink=.35, label="Within-class sample mean")
        save(fig, out, f"05_class_heatmap_{method}")
    # Each page exposes the within-class sample spread; intervals are quantiles, not CIs.
    with PdfPages(out / "figures/06_within_class_sample_distributions.pdf") as pdf:
        for cohort, _ in COHORTS:
            for group in GROUPS:
                fig, axes = plt.subplots(1,2,figsize=(14,18),layout="constrained",sharey=True)
                fig.suptitle(f"{cohort_title(cohort)} | {GROUPS[group]}\n"
                             "Within-class sample distribution: thin P10-P90; thick P25-P75; dot median; x mean")
                for mi, metric in enumerate(METRICS):
                    ax=axes[mi]
                    for offset,(method,color) in enumerate(zip(METHODS,COLORS)):
                        c=classes[(classes.cohort==cohort)&(classes.composition==group)&
                                  (classes.metric==metric)&(classes.method_id==method)].set_index("class_idx").reindex(class_ids)
                        y=np.arange(len(class_ids))+(offset-.5)*.28
                        ax.hlines(y,c.q10,c.q90,color=color,lw=.8,alpha=.55)
                        ax.hlines(y,c.q25,c.q75,color=color,lw=3,alpha=.7)
                        ax.scatter(c["median"],y,color=color,s=10)
                        ax.scatter(c["mean"],y,color=color,s=15,marker="x")
                    ax.set(xlim=(-.01,1.01),title=metric.capitalize(),yticks=range(len(class_ids)),
                           yticklabels=[f"{c:03d} {names[c][:22]}" for c in class_ids])
                    ax.grid(axis="x",alpha=.2); ax.tick_params(axis="y",labelsize=8)
                axes[0].invert_yaxis(); method_legend(fig); pdf.savefig(fig); plt.close(fig)
    report(out, summary, influence, tails, len(samples))
    (out / "validation.json").write_text(json.dumps({"source":str(source.resolve()),
        "alpha":.95,"composition_ratio":.1,"n_input_samples":len(samples),"n_classes":len(class_ids),
        "raw_counts_and_sample_identity_checked":True,"source_mean_checks_passed":len(summary),
        "zero_denominators":"excluded separately per metric; stored as NaN",
        "class_mean":"mean of valid sample ratios within class/cohort/composition",
        "sample_identity":["class_idx","seed"], "quantiles":"numpy linear interpolation",
        "tail_removal":"floor(n * fraction); each metric ranked independently; ties arbitrary",
        "between_class_variance_fraction":"sum n_c*(mean_c-mean)^2 / sum (x-mean)^2; descriptive, not causal",
        "cohorts":"nested, not independent", "plots_use_all_samples":True},indent=2)+"\n")
    print(out.resolve(),flush=True)


def report(out, summary, influence, tails, n):
    ode_all = influence[(influence.method_id=="full_probability_ode")&(influence.cohort=="all")]
    ode_samples = summary[summary.method_id=="full_probability_ode"]
    def get_sample(cohort, group, metric):
        return ode_samples[(ode_samples.cohort==cohort)&(ode_samples.composition==group)&
                           (ode_samples.metric==metric)].iloc[0]
    overall_p = get_sample("all", "one_color", "precision")
    high_p = get_sample("coverage_ge50", "one_color", "precision")
    high_r = get_sample("coverage_ge50", "one_color", "recall")
    coexist = influence[(influence.method_id=="full_probability_ode")&
                        (influence.cohort=="coverage_ge10")&(influence.composition=="coexistence")&
                        (influence.metric=="recall")].iloc[0]
    top5 = tails[(tails.method_id=="full_probability_ode")&(tails.cohort=="all")&
                 (tails.composition=="one_color")&(tails.metric=="precision")&
                 (tails.tail_fraction==.05)&(tails["mode"]=="drop_high")].iloc[0]
    lines=["# 클래스·샘플별 precision / recall 분포", "",
           "## 분석 조건", "",
           f"- 원본 {n:,}개 샘플, 57개 클래스(각 10,000개). 샘플 식별자는 `(class_idx, seed)`.",
           "- α=0.95, one-color: min(W,B)/max(W,B)<0.1, coexistence: ≥0.1. W=B=0 제외.",
           "- Coverage는 원본과 같은 absolute-RGB RIS 픽셀 수 / 4096이며 white+black 비율이 아니다.",
           "- Precision=intersection/predicted, recall=intersection/actual. 분모 0은 지표별로 제외(NaN).",
           "  예측이 0이고 실제 RIS가 존재하면 precision은 미정의지만 recall은 0으로 포함한다.",
           "- 원본 그림의 40개 평균과 유효 표본 수를 재현하고, 57개 raw NPZ의 count/seed를 검증했다.",
           "- 클래스 평균은 클래스 내 sample-macro 평균. Class-equal은 유효 클래스 평균의 단순평균.",
           "  클래스별 표본 수는 조건 필터 이후 다르며, n<30은 그림에서 별도 표시했다.", "",
           "## 관측 결과", "",
           "아래 수치는 ODE 기준이며 Heun 분포도 비슷한 양상을 보인다.", "",
           f"- **전체 조건은 특정 클래스 하나가 평균을 좌우하는 형태는 아니다.** 클래스 하나 제거 시 "
           f"최대 변화는 {ode_all.max_abs_leave_class_out_delta.max()*100:.2f} pp다. "
           f"클래스 간 평균 차이에 해당하는 분산은 {ode_all.between_class_variance_fraction.min():.1%}–"
           f"{ode_all.between_class_variance_fraction.max():.1%}이며 나머지는 클래스 내부 샘플 변동이다.",
           f"- **전체 precision 평균은 전형적 샘플보다 높다.** One-color 평균 {overall_p['mean']:.3f}, "
           f"중앙값 {overall_p['median']:.3f}, 0 비율 {overall_p.zero_fraction:.1%}. "
           f"상위 5%를 제거하면 평균 {top5['mean']:.3f} ({top5.delta*100:+.2f} pp). "
           "소수의 단일 샘플보다는 넓고 비대칭적인 샘플 분포가 핵심이다.",
           f"- **높은 coverage의 높은 precision / 낮은 recall은 다수 샘플에서도 관찰된다.** "
           f"Coverage ≥50% one-color: precision 중앙값 {high_p['median']:.3f}, "
           f"precision>0.9 비율 {high_p.above_0p9_fraction:.1%}; recall 중앙값 {high_r['median']:.3f}, "
           f"P25–P75={high_r.q25:.3f}–{high_r.q75:.3f}.",
           f"- **Coverage 필터 이후 coexistence recall은 클래스 구성의 영향을 받는다.** "
           f"≥10%에서는 sample-macro {coexist.sample_mean:.3f} vs class-equal {coexist.class_equal_mean:.3f} "
           f"({coexist.class_equal_minus_sample_mean*100:+.2f} pp). "
           f"Class {coexist.most_influential_class} ({coexist.most_influential_class_name}, "
           f"n={coexist.most_influential_class_n:,}, 클래스 recall={coexist.most_influential_class_mean:.3f}) "
           f"제외 시 {coexist.most_influential_class_delta*100:+.2f} pp다.",
           "- **≥50% coexistence는 희소하다.** 249개 샘플, 42개 유효 클래스 중 41개가 n<30이다. "
           "이 조건의 클래스별 극단값은 표본 수와 함께 해석해야 한다.", "",
           "## 그림", "",
           "1. [샘플 분포 ECDF](figures/01_sample_distributions.png): 누적분포, 평균(점선), 중앙값(점).",
           "2. [클래스 평균 분포](figures/02_class_mean_distributions.png): 각 점이 한 클래스. 검은 마름모는 원본 평균.",
           "3. [샘플 꼬리 제거 민감도](figures/03_sample_tail_sensitivity.png): 지표 하위/상위 1%, 5%, 10% 제거 후 평균 변화.",
           "4. [클래스 영향](figures/04_class_influence.png): 클래스 하나 제거(LOCO) 및 클래스 균등 가중 평균 변화.",
           "5. [ODE 클래스별 평균/표본 수](figures/05_class_heatmap_full_probability_ode.png), "
           "[Heun 클래스별 평균/표본 수](figures/05_class_heatmap_full_heun.png).",
           "6. [클래스 내부 샘플 분포 10페이지 PDF](figures/06_within_class_sample_distributions.pdf): "
           "P10–P90, 사분위 범위, 중앙값, 평균. 구간은 신뢰구간이 아니다.", "",
           "## 주요 수치 (ODE)", "",
           "Heun을 포함한 전체 수치는 CSV와 그림에 저장했다. pp는 percentage point(평균 차이×100).", "",
           "|조건|그룹|지표|유효 N|평균|중앙값|P25–P75|0 비율|", "|---|---|---|---:|---:|---:|---|---:|"]
    for _,s in summary[summary.method_id=="full_probability_ode"].iterrows():
        lines.append(f"|{cohort_title(s.cohort)}|{s.composition}|{s.metric}|{s.valid_n:,}|{s['mean']:.3f}|"
                     f"{s['median']:.3f}|{s.q25:.3f}–{s.q75:.3f}|{s.zero_fraction:.1%}|")
    lines += ["", "## 클래스 영향 (ODE)", "",
              "클래스 간 분산 비율은 전체 샘플 변동 중 클래스 평균 차이에 해당하는 비율이다. "
              "작으면 같은 클래스 안의 샘플 차이가 더 크다는 뜻이며, 인과적 설명력으로 해석하지 않는다.", "",
              "|조건|그룹|지표|유효 클래스(n≥30)|class-equal − 원본(pp)|최대 영향 클래스|제외 시 Δ(pp)|클래스 간 분산 비율|",
              "|---|---|---|---:|---:|---|---:|---:|"]
    for _,s in influence[influence.method_id=="full_probability_ode"].iterrows():
        lines.append(f"|{cohort_title(s.cohort)}|{s.composition}|{s.metric}|{s.represented_classes} ({s.classes_n_ge30})|"
                     f"{s.class_equal_minus_sample_mean*100:+.2f}|{s.most_influential_class}: "
                     f"{s.most_influential_class_name}|{s.most_influential_class_delta*100:+.2f}|"
                     f"{s.between_class_variance_fraction:.1%}|")
    lines += ["", "## 해석 시 주의", "",
              "- 평균과 중앙값이 다르거나 사분위 범위가 넓으면 평균 하나를 전형적 샘플의 성능으로 보기는 어렵다.",
              "- 한 샘플의 영향과 꼬리 집단의 영향은 다르다. sample-macro에서는 모든 유효 샘플의 가중치가 동일하다.",
              "- 꼬리 제거는 관측 지표값으로 선택한 민감도 분석이며, 제거 후 값을 개선된 성능 추정치로 사용하면 안 된다.",
              "- 높은 coverage의 희소 클래스는 평균 변동이 크다. class-equal은 소수 표본 클래스에도 동일 가중치를 주므로 "
              "원본보다 반드시 더 적절한 추정치는 아니다.",
              "- Coverage 조건은 중첩되며 같은 샘플이 여러 조건에 포함된다. 클래스 집합도 조건별로 달라질 수 있다.",
              "- extreme_sample_ids.csv는 값이 같은 샘플 중 일부 식별자만 제공하며, 유일한 이상치 목록이 아니다.", "",
              "## 재현", "", "```bash", "/path/to/workspace/.venv/bin/python "
              + str(Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_composition_metric_distributions.py')), "```", "",
              "표: `tables/per_sample_metrics.csv.gz`, `sample_distribution_summary.csv`, `per_class_metrics.csv`, "
              "`class_influence_summary.csv`, `sample_tail_sensitivity.csv`, `extreme_sample_ids.csv`."]
    (out / "report_ko.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
