#!/usr/bin/env python3
"""Build a standalone academic-English report for eigenmode decorrelation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from string import Template
from typing import Any

from build_causal_report import (
    DEFAULT_ENDPOINT_ROOT,
    DEFAULT_H_ROOT,
    DEFAULT_SCALE_ROOT,
    DEFAULT_STEP_ROOT,
    DEFAULT_DENOISER_RESIDUAL_ROOT,
    image_data_uri,
    load_endpoint,
    make_endpoint_loss_figure,
)


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/build_academic_english_report.py').parent
DEFAULT_OUTPUT = DEFAULT_STEP_ROOT / "report.html"
DEFAULT_STRICT_ROOT = SCRIPT_DIR / "results" / "strict_terminal_ordering"
DEFAULT_WIDE_MODE_ROOT = SCRIPT_DIR / "results" / "wide_mode_validation"


def transition_table_rows(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for fraction in ("0.10", "0.50", "0.90"):
        item = summary["transition_crossings"][fraction]
        rows.append(
            "<tr>"
            f"<td>{100 * float(fraction):.0f}%</td>"
            f"<td>{item['slope']:.3f}</td>"
            f"<td>[{item['slope_class_bootstrap_p025']:.3f}, "
            f"{item['slope_class_bootstrap_p975']:.3f}]</td>"
            f"<td>{item['r2']:.3f}</td>"
            f"<td>{item['within_rank_correlation_median']:.3f}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def endpoint_rank_rows(summary: dict[str, Any]) -> str:
    selected = {1, 2, 3, 5, 10}
    rows: list[str] = []
    for item in summary["rank_summary"]:
        if int(item["rank"]) not in selected:
            continue
        rows.append(
            "<tr>"
            f"<td>{int(item['rank'])}</td>"
            f"<td>{item['lambda_mean']:.2f}</td>"
            f"<td>{item['final_r2_mean']:.4f}</td>"
            f"<td>{1.0 - item['final_r2_mean']:.4f}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def wide_mode_overall_rows(comparison: dict[str, Any]) -> str:
    rows: list[str] = []
    for mode_count in (10, 30, 50):
        item = comparison["mode_counts"][str(mode_count)]["all_modes"]
        rows.append(
            "<tr>"
            f"<td>{mode_count}</td>"
            f"<td>1–{mode_count}</td>"
            f"<td>{item['rows']}</td>"
            f"<td>{item['trajectory_nrmse_median']:.4f}</td>"
            f"<td>{item['endpoint_relative_error_median']:.4f}</td>"
            f"<td>{item['global_endpoint_correlation']:.4f}</td>"
            f"<td>{item['within_class_endpoint_correlation_median']:.4f}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def wide_mode_band_rows(comparison: dict[str, Any]) -> str:
    rows: list[str] = []
    bands = comparison["mode_counts"]["50"]["rank_bands"]
    for label in ("1-10", "11-30", "31-50"):
        item = bands[label]
        rows.append(
            "<tr>"
            f"<td>{label.replace('-', '–')}</td>"
            f"<td>{item['rows']}</td>"
            f"<td>{item['trajectory_nrmse_median']:.4f}</td>"
            f"<td>{item['endpoint_relative_error_median']:.4f}</td>"
            f"<td>{item['global_endpoint_correlation']:.4f}</td>"
            f"<td>{item['within_class_endpoint_correlation_median']:.4f}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def wide_mode_mediation_rows(comparison: dict[str, Any]) -> str:
    rows: list[str] = []
    for mode_count in (10, 30, 50):
        item = comparison["mode_counts"][str(mode_count)]["mediation"]
        bootstrap = item["class_bootstrap"]
        rows.append(
            "<tr>"
            f"<td>{mode_count}</td>"
            f"<td>{item['total_fixed_effect_slope']:.4f}</td>"
            f"<td>{item['residual_fixed_effect_slope']:.4f}</td>"
            f"<td>{100 * item['mediated_fraction']:.1f}%</td>"
            f"<td>[{100 * bootstrap['mediated_fraction_p025']:.1f}%, "
            f"{100 * bootstrap['mediated_fraction_p975']:.1f}%]</td>"
            "</tr>"
        )
    return "\n".join(rows)


REPORT = Template(
    r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Eigenvalue-Dependent Decorrelation Timing and Terminal Linear Association</title>
  <script>
    window.MathJax = {
      tex: {
        inlineMath: [['\\(', '\\)']],
        displayMath: [['\\[', '\\]']],
        processEscapes: true
      },
      chtml: { scale: 1.0 }
    };
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
  <style>
    :root {
      --ink:#17202e; --muted:#596679; --paper:#f8fafc; --card:#fff;
      --line:#dce3ec; --blue:#205b8f; --blue-soft:#eaf3fb;
      --green:#176b57; --green-soft:#eaf7f1; --amber:#966315;
      --amber-soft:#fff6df; --red:#a7443f; --red-soft:#fff0ee;
      --violet:#6750a4; --shadow:0 12px 34px rgba(24,38,60,.08);
    }
    * { box-sizing:border-box; }
    html { scroll-behavior:smooth; }
    body { margin:0; color:var(--ink); background:linear-gradient(180deg,#f1f6fb 0,#fff 25rem); font-family:Inter,"IBM Plex Sans",Arial,sans-serif; line-height:1.7; }
    main { max-width:1140px; margin:0 auto; padding:0 25px 80px; }
    header { padding:76px 0 42px; }
    h1 { max-width:1040px; margin:0 0 18px; font-size:clamp(2.15rem,4.6vw,3.75rem); line-height:1.14; letter-spacing:-.04em; }
    h2 { margin:58px 0 18px; font-size:1.72rem; letter-spacing:-.02em; }
    h3 { margin:32px 0 10px; font-size:1.18rem; }
    p { margin:10px 0 15px; }
    .subtitle { max-width:950px; color:var(--muted); font-size:1.08rem; }
    .hero-eq { margin:28px 0 18px; padding:24px; border-radius:16px; background:#13263a; color:#fff; text-align:center; font:600 1.3rem Georgia,serif; box-shadow:var(--shadow); }
    nav { position:sticky; top:0; z-index:3; display:flex; gap:7px; overflow:auto; padding:10px; margin:0 -10px 30px; background:rgba(248,250,252,.94); border:1px solid var(--line); border-radius:13px; backdrop-filter:blur(10px); }
    nav a { white-space:nowrap; color:var(--blue); text-decoration:none; padding:5px 9px; font-size:.82rem; font-weight:650; }
    section { scroll-margin-top:76px; }
    .lead { color:#334257; font-size:1.02rem; }
    .equation { margin:15px 0; padding:17px 20px; overflow:auto; border-left:4px solid var(--blue); background:var(--blue-soft); font-size:1.03rem; line-height:1.75; }
    .equation.major { font-size:1.16rem; text-align:center; border-left:0; border:1px solid #bfd6e8; border-radius:12px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:15px; }
    .card { padding:19px; background:var(--card); border:1px solid var(--line); border-radius:14px; box-shadow:var(--shadow); }
    .tag,.pill { display:inline-block; border-radius:999px; padding:3px 9px; font-size:.76rem; font-weight:750; letter-spacing:.02em; }
    .tag { color:var(--blue); background:var(--blue-soft); }
    .proved { color:var(--green); background:var(--green-soft); }
    .partial { color:var(--amber); background:var(--amber-soft); }
    .unsupported { color:var(--red); background:var(--red-soft); }
    .note,.success,.warning { margin:18px 0; padding:16px 18px; border-radius:12px; }
    .note { background:var(--blue-soft); border:1px solid #c9deed; }
    .success { background:var(--green-soft); border:1px solid #badfce; }
    .warning { background:var(--amber-soft); border:1px solid #ecd49e; }
    .table-wrap { overflow:auto; margin:17px 0 22px; border:1px solid var(--line); border-radius:12px; background:#fff; }
    table { width:100%; border-collapse:collapse; font-size:.91rem; }
    th,td { padding:11px 13px; text-align:left; vertical-align:top; border-bottom:1px solid var(--line); }
    th { background:#f3f6fa; color:#334257; font-weight:750; }
    tr:last-child td { border-bottom:0; }
    figure { margin:24px 0 11px; }
    figure img { display:block; width:100%; height:auto; border:1px solid var(--line); border-radius:14px; background:#fff; }
    figcaption { margin-top:9px; color:var(--muted); font-size:.87rem; }
    .proof-step { display:grid; grid-template-columns:42px 1fr; gap:14px; margin:20px 0; }
    .step-no { width:36px; height:36px; display:grid; place-items:center; border-radius:50%; background:var(--blue); color:#fff; font-weight:800; }
    .metric-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:16px 0; }
    .metric { padding:15px; border:1px solid var(--line); border-radius:12px; background:#fff; color:var(--muted); }
    .metric strong { display:block; color:var(--ink); font-size:1.45rem; }
    code { color:#394962; overflow-wrap:anywhere; }
    .small { color:var(--muted); font-size:.86rem; }
    footer { margin-top:64px; padding-top:20px; border-top:1px solid var(--line); color:var(--muted); font-size:.84rem; }
    @media (max-width:700px) { .proof-step { grid-template-columns:1fr; } .step-no { display:none; } }
  </style>
</head>
<body>
<main>
  <header>
    <span class="pill proved">Definitions · scaling prediction · cross-class validation · class-conditional theorem</span>
    <h1>Eigenvalue-Dependent Decorrelation Timing and Terminal Linear Association in Class-Conditional EDM Sampling</h1>
    <p class="subtitle">This report separates three claims that must not be conflated: a cross-class master-curve law for normalized decorrelation timing, a class-conditional theorem relating transition location to terminal linear association with the initial noise projection, and a model-dependent residual pathway associated with local denoiser nonlinearity.</p>
    <div class="hero-eq">\(\lambda_{c,i}\uparrow\;\Longrightarrow\;\tau_{c,i}\downarrow\;\Longrightarrow\;1-R^2_{c,i,f}\text{ does not increase}\;\Longrightarrow\;R^2_{c,i,f}\text{ does not decrease}\)</div>
  </header>

  <nav aria-label="Report sections">
    <a href="#terms">1. Terms</a><a href="#measurement">2. Measurement</a><a href="#prediction">3. Timing prediction</a><a href="#timing-evidence">4. Timing evidence</a><a href="#theorem">5. Theorem</a><a href="#factorization">6. Factorization</a><a href="#residual">7. Residual pathway</a><a href="#endpoint">8. Endpoint check</a><a href="#claims">9. Claims</a><a href="#repro">10. Reproducibility</a>
  </nav>

  <section id="terms">
    <h2>1. Terminology and notation</h2>
    <p class="lead">All comparisons involving eigenmodes are made within the covariance basis of a specified class. Terms with specialized meanings in this report are defined before use.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Symbol or term</th><th>Operational definition</th><th>Interpretation</th></tr></thead>
      <tbody>
        <tr><td>\(c,i\)</td><td>Class index and eigenmode index</td><td>Mode \(i\) is defined in the covariance basis of class \(c\).</td></tr>
        <tr><td>\(u_{c,i},\lambda_{c,i}\)</td><td>\(\Sigma_cu_{c,i}=\lambda_{c,i}u_{c,i}\)</td><td>Class covariance eigenvector and eigenvalue.</td></tr>
        <tr><td>\(q_{c,i}\)</td><td>\(q_{c,i}=u_{c,i}^{\top}x_T\)</td><td>Projection of the initial diffusion state. Centering and nonzero affine rescaling do not change squared correlation.</td></tr>
        <tr><td>\(a_{c,i}(\tau)\)</td><td>\(a_{c,i}(\tau)=u_{c,i}^{\top}[x(\tau)-\mu_c]\)</td><td>Projection of the evolving sample on the same mode.</td></tr>
        <tr><td>Reverse-time coordinate \(\tau\)</td><td>\(\tau=\log(\sigma_T/\sigma)\), restricted to \(\sigma&gt;0\)</td><td>\(\tau\) increases along reverse sampling. A <em>smaller transition location</em> means a larger \(\sigma\) and an earlier position on this coordinate; it does not mean a larger instantaneous decay rate.</td></tr>
        <tr><td>Squared linear association \(R^2_{c,i}(\tau)\)</td><td>\(R^2_{c,i}(\tau)=\operatorname{Corr}^2[q_{c,i},a_{c,i}(\tau)]\) across paired seeds</td><td>Fraction of variance linearly associated with the initial noise projection.</td></tr>
        <tr><td>Decorrelation loss \(D_{c,i}(\tau)\)</td><td>\(D_{c,i}(\tau)=1-R^2_{c,i}(\tau)\)</td><td>Fraction of the current mode variance orthogonal to its best linear prediction from \(q_{c,i}\).</td></tr>
        <tr><td>Terminal decorrelation amplitude \(L_{c,i}\)</td><td>\(L_{c,i}=D_{c,i}(T)=1-R^2_{c,i,f}\)</td><td>The endpoint loss amplitude. The informal phrase <em>final plateau</em> refers to this terminal level.</td></tr>
        <tr><td>Normalized decorrelation progress \(P_{c,i}(\tau)\)</td><td>\(P_{c,i}(\tau)=D_{c,i}(\tau)/L_{c,i}\)</td><td>Fraction of terminal decorrelation accumulated by \(\tau\). \(P(0)=0\) and \(P(T)=1\).</td></tr>
        <tr><td>\(p\)-level transition location \(\tau_{c,i}^{(p)}\)</td><td>\(\tau_{c,i}^{(p)}=\inf\{\tau:P_{c,i}(\tau)\ge p\}\)</td><td>Measured location at which \(p\) of the terminal decorrelation has accumulated.</td></tr>
        <tr><td>Scaling coordinate \(z_{c,i}\)</td><td>\(z_{c,i}=\log\sigma-\kappa\log\lambda_{c,i}\)</td><td>Horizontal coordinate used to align transition locations. The SNR prediction is \(\kappa=1/2\); the empirical optimum is \(\kappa=0.4\).</td></tr>
        <tr><td>Master-curve alignment (data or scaling collapse)</td><td>\(P_{c,i}(\sigma)\approx F(z_{c,i})\) for one function \(F\) across classes and modes</td><td>Many curves become approximately coincident after vertical normalization and horizontal rescaling. It does <strong>not</strong> mean that \(R^2\) itself “collapses” or approaches zero.</td></tr>
        <tr><td>Odds \(H_{c,i}(\tau)\)</td><td>\(H_{c,i}(\tau)=[1-R^2_{c,i}(\tau)]/R^2_{c,i}(\tau)\)</td><td>Monotone transform of decorrelation loss used for the endpoint theorem.</td></tr>
        <tr><td>Effective forcing envelope \(\ell_c(\tau)\)</td><td>Class-specific absolute-time factor in \(dH/d\tau\)</td><td>An effective population-level \(H\)-generation envelope; not a raw neural-network force or score norm.</td></tr>
        <tr><td>Shifted kernel \(k_c\)</td><td>Class-specific nonnegative transition profile centered at a latent location \(\tau_{c,i}\)</td><td>Represents a common within-class transition shape under the separable approximation.</td></tr>
        <tr><td>Strictness integral \(\Delta_{c,j,i}\)</td><td>\(\Delta_{c,j,i}=\int k_c(s)[\ell_c(\tau_{c,i}+s)-\ell_c(\tau_{c,j}+s)]\,ds\), where \(\tau_{c,j}&lt;\tau_{c,i}\)</td><td>\(\Delta_{c,j,i}&gt;0\) is the additional condition that changes the theorem's non-strict endpoint ordering into a strict ordering.</td></tr>
        <tr><td>Empirical mediation</td><td>Reduction of the \(\log\lambda\) slope in held-out endpoint residuals after subtracting each class mean (class fixed-effect removal)</td><td>A descriptive predictive decomposition. Without intervention or an identified causal graph, it is not causal mediation.</td></tr>
        <tr><td>Class-conditional claim</td><td>A comparison among modes after fixing c</td><td>Does not license direct ordering of absolute endpoints across different classes.</td></tr>
        <tr><td>Cross-class validation</td><td>A fitted relationship is evaluated on classes excluded from fitting</td><td>Tests approximate generalization beyond a single class.</td></tr>
        <tr><td>Class-macro mean</td><td>Arithmetic mean of a statistic after assigning equal weight to every class</td><td>Prevents classes with more observations from dominating displayed curves.</td></tr>
        <tr><td>Mode-held-out validation</td><td>Within one class and a chosen rank range of \(M\) leading modes, \(M-1\) modes fit a model and the excluded mode is predicted; exclusion rotates over all \(M\) modes</td><td>Tests whether a class-specific relationship predicts an unseen mode rather than merely interpolating fitted modes. The primary analysis uses \(M=10\), and the rank-range stress test uses \(M\in\{10,30,50\}\).</td></tr>
        <tr><td>Held-pair-out validation</td><td>Within one class, eight modes fit a model and the remaining two modes define a target pair</td><td>Prevents the target pair's absolute H amplitudes from directly fitting its strictness integral.</td></tr>
        <tr><td>Active transition region</td><td>\(0.05\le P_{c,i}\le0.95\)</td><td>Excludes the nearly constant initial and terminal portions when evaluating transition-location alignment.</td></tr>
        <tr><td>Held-out \(Q^2\)</td><td>\(1-\sum(y-\hat y)^2/\sum(y-\bar y)^2\) on excluded classes</td><td>Out-of-sample coefficient of determination; larger is better and values need not be nonnegative.</td></tr>
        <tr><td>NRMSE</td><td>Root-mean-square prediction error divided by the stated endpoint amplitude</td><td>Dimensionless prediction error; smaller is better.</td></tr>
        <tr><td>Class-cluster bootstrap interval</td><td>Percentile interval obtained by resampling whole classes with replacement</td><td>Preserves dependence among modes and states from the same class.</td></tr>
        <tr><td>Monotone I-spline model</td><td>Integrated spline basis with nonnegative coefficients</td><td>Flexible function class that enforces a nondecreasing effective envelope.</td></tr>
      </tbody>
    </table></div>
  </section>

  <section id="measurement">
    <h2>2. Population definition of decorrelation</h2>
    <p>For fixed \(c\) and \(i\), the population least-squares projection of \(a_{c,i}(\tau)\) on \(q_{c,i}\) gives the orthogonal decomposition</p>
    <div class="equation">\[a_{c,i}(\tau)-\mathbb E[a_{c,i}(\tau)]=\beta_{c,i}(\tau)\bigl(q_{c,i}-\mathbb E[q_{c,i}]\bigr)+\eta_{c,i}(\tau),\qquad \operatorname{Cov}\!\left[q_{c,i},\eta_{c,i}(\tau)\right]=0.\]</div>
    <p>Consequently,</p>
    <div class="equation">\[R^2_{c,i}(\tau)=\frac{\beta_{c,i}^2\operatorname{Var}(q_{c,i})}{\beta_{c,i}^2\operatorname{Var}(q_{c,i})+\operatorname{Var}(\eta_{c,i})},\qquad D_{c,i}(\tau)=\frac{\operatorname{Var}(\eta_{c,i})}{\beta_{c,i}^2\operatorname{Var}(q_{c,i})+\operatorname{Var}(\eta_{c,i})}.\]</div>
    <p>Thus \(D\) is exactly the fraction of variance not explained by the best linear predictor based on the initial projection. The experiment estimates these population quantities across $step_seeds paired seeds per class. Tiny sampling reversals in \(P\) are removed by its cumulative maximum only when computing transition crossings and \(H\)-generation rates.</p>
    <div class="note"><strong>Amplitude–timing decomposition.</strong> Since \(L_{c,i}=1-R^2_{c,i,f}\) and \(P_{c,i}=D_{c,i}/L_{c,i}\), the identity \(R^2_{c,i}(\tau)=1-L_{c,i}P_{c,i}(\tau)\) separates terminal amplitude from normalized temporal progress.</div>
  </section>

  <section id="prediction">
    <h2>3. Mode-SNR prediction for transition location</h2>
    <p>Along class covariance mode \(i\), the data variance is \(\lambda_{c,i}\) and the additive diffusion-noise variance is \(\sigma^2\). The corresponding mode signal-to-noise ratio is</p>
    <div class="equation">\[\operatorname{SNR}_{c,i}(\sigma)=\frac{\lambda_{c,i}}{\sigma^2}.\]</div>
    <p>Assume that data-dependent nonlinear dynamics begin near a common effective threshold \(\chi\). Then</p>
    <div class="equation">\[\frac{\lambda_{c,i}}{\sigma_{c,i,\mathrm{tr}}^2}=\chi\quad\Longrightarrow\quad \log\sigma_{c,i,\mathrm{tr}}=\frac12\log\lambda_{c,i}-\frac12\log\chi.\]</div>
    <p>The prespecified alignment coordinate is therefore</p>
    <div class="equation major">\[z_{c,i}=\log\sigma-\frac12\log\lambda_{c,i}.\]</div>
    <p>A larger eigenvalue predicts a larger transition \(\sigma\). Because EDM sampling proceeds from \(\sigma=80\) toward \(\sigma=0\), a larger transition \(\sigma\) is equivalent to a smaller reverse-time location \(\tau_{c,i}^{(p)}\).</p>
    <div class="warning"><strong>Status of this argument.</strong> The SNR calculation predicts a scale for transition location, not decorrelation by itself. An exactly Gaussian denoiser is linear and need not reduce \(R^2\). Whether the learned nonlinear trajectory obeys the predicted alignment is an empirical question tested next.</div>
  </section>

  <section id="timing-evidence">
    <h2>4. Cross-class evidence for eigenvalue-dependent transition location</h2>
    <p class="lead">The analysis uses $step_classes classes, the leading $step_topk modes per class, $step_seeds paired seeds, and $step_states saved states. Common curves are evaluated by five-fold class-held-out prediction.</p>

    <h3>4.1 Unnormalized \(R^2\) does not isolate timing</h3>
    <p>Because \(R^2_{c,i}(\tau)=1-L_{c,i}P_{c,i}(\tau)\), a horizontal timing shift cannot remove mode-dependent vertical endpoint amplitudes. For unnormalized \(R^2\), the class-held-out \(Q^2\) is $raw_unaligned_q2 on \(\log\sigma\) and $raw_aligned_q2 after imposing the one-half log-eigenvalue shift; the optimal coefficient is $raw_best_shift.</p>
    <figure><img src="$raw_r2_image" alt="Unnormalized squared-correlation trajectories before and after log-SNR alignment"><figcaption>Figure 1. Class-macro mode curves before and after the prespecified horizontal shift. Different terminal amplitudes remain visible, so failure of an unnormalized master curve is not evidence against an eigenvalue-dependent timing shift.</figcaption></figure>

    <h3>4.2 Removing terminal amplitude yields strong master-curve alignment</h3>
    <p>Vertical normalization by \(L_{c,i}\) leaves the dimensionless progress \(P_{c,i}\). On the active transition region, \(0.05\le P\le0.95\), the cross-class results are:</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Horizontal coordinate</th><th>Held-out RMSE</th><th>Held-out \(Q^2\)</th><th>Status</th></tr></thead>
      <tbody>
        <tr><td>\(\log\sigma\)</td><td>$progress_unaligned_rmse</td><td>$progress_unaligned_q2</td><td>No eigenvalue shift</td></tr>
        <tr><td>\(\log\sigma-\tfrac12\log\lambda_{c,i}\)</td><td>$progress_aligned_rmse</td><td>$progress_aligned_q2</td><td>Prespecified SNR prediction</td></tr>
        <tr><td>\(\log\sigma-$progress_best_shift\log\lambda_{c,i}\)</td><td><strong>$progress_best_rmse</strong></td><td><strong>$progress_best_q2</strong></td><td>Empirical optimum</td></tr>
      </tbody>
    </table></div>
    <figure><img src="$progress_image" alt="Master-curve alignment of terminal-amplitude-normalized decorrelation progress"><figcaption>Figure 2. Class-macro mode curves on unshifted \(\log\sigma\), the prespecified one-half shift, and the empirical 0.4 shift. The quantitative values in the table use actual class-specific eigenvalues and class-held-out prediction rather than only these macro means.</figcaption></figure>
    <div class="success"><strong>Primary timing result.</strong> The prespecified SNR coordinate increases active-transition \(Q^2\) from $progress_unaligned_q2 to $progress_aligned_q2 and reduces RMSE from $progress_unaligned_rmse to $progress_aligned_rmse. The empirical coefficient $progress_best_shift reaches \(Q^2=$progress_best_q2\) and RMSE=$progress_best_rmse. Normalized timing is therefore approximately shared across classes and modes after eigenvalue-dependent horizontal alignment.</div>
    <figure><img src="$collapse_scan_image" alt="Held-out master-curve error across eigenvalue-shift coefficients"><figcaption>Figure 3. Coefficient scan for unnormalized \(R^2\) and normalized active-transition progress. The contrast separates terminal-amplitude variation from horizontal transition-location variation.</figcaption></figure>

    <h3>4.3 Quantitative transition-crossing scaling</h3>
    <p>For each class and mode, \(\sigma_{\mathrm{cross}}^{(p)}\) is interpolated at \(P=p\). The regression \(\log\sigma_{\mathrm{cross}}^{(p)}=b_p+\gamma_p\log\lambda_{c,i}\) gives:</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Progress level \(p\)</th><th>\(\gamma_p\)</th><th>Class-bootstrap 95% interval</th><th>Fit \(R^2\)</th><th>Median within-rank correlation</th></tr></thead>
      <tbody>$transition_rows</tbody>
    </table></div>
    <figure><img src="$transition_image" alt="Scaling of decorrelation transition crossings with class covariance eigenvalue"><figcaption>Figure 4. Each point is one class–mode pair. Positive \(\gamma\) places larger-eigenvalue transitions at larger \(\sigma\) and hence smaller reverse-time locations. The observed \(\gamma\) decreases from approximately 0.42 to 0.37 across the transition and is close to, but not equal to, the idealized one-half exponent.</figcaption></figure>
    <div class="note"><strong>Scope.</strong> The normalized master curve is an approximate cross-class regularity. Absolute \(R^2\) endpoints are not cross-class universal, and the measured \(p\)-level crossings remain operational proxies for the latent kernel locations used in the theorem below.</div>
  </section>

  <section id="theorem">
    <h2>5. Class-conditional theorem for terminal linear association</h2>
    <p class="lead">Fix one class c. The cross-class master curve motivates the transition ordering, but the terminal-order theorem is explicitly within-class.</p>
    <div class="grid">
      <article class="card"><h3><span class="tag">A1 · transition ordering</span></h3><div class="equation">\[\lambda_{c,j}&gt;\lambda_{c,i}\quad\Longrightarrow\quad\tau_{c,j}&lt;\tau_{c,i}.\]</div><p>The larger-eigenvalue mode has a smaller reverse-time transition location.</p></article>
      <article class="card"><h3><span class="tag">A2 · separable \(H\) generation</span></h3><div class="equation">\[\frac{dH_{c,i}}{d\tau}=\ell_c(\tau)k_c(\tau-\tau_{c,i}).\]</div><p>\(\ell_c\) and \(k_c\) may differ by class but are shared across modes within a class. The exact form excludes mode-specific amplitude factors.</p></article>
      <article class="card"><h3><span class="tag">A3 · envelope ordering</span></h3><div class="equation">\[\ell_c(\tau)\ \text{is nondecreasing over the union of transition supports}.\]</div><p>A later placement of the same nonnegative kernel does not receive a smaller effective \(H\)-generation envelope.</p></article>
    </div>

    <div class="proof-step"><div class="step-no">1</div><div><h3>Endpoint odds</h3><p>Since \(H=(1-R^2)/R^2\) and \(H(0)=0\), A2 gives</p><div class="equation">\[H_{c,i,f}=\int k_c(s)\ell_c(\tau_{c,i}+s)\,ds.\]</div></div></div>
    <div class="proof-step"><div class="step-no">2</div><div><h3>Pairwise ordering</h3><p>If \(\lambda_{c,j}&gt;\lambda_{c,i}\), A1 gives \(\tau_{c,j}&lt;\tau_{c,i}\). With nonnegative \(k_c\) and nondecreasing \(\ell_c\),</p><div class="equation">\[H_{c,j,f}-H_{c,i,f}=\int k_c(s)\left[\ell_c(\tau_{c,j}+s)-\ell_c(\tau_{c,i}+s)\right]ds\le0.\]</div></div></div>
    <div class="proof-step"><div class="step-no">3</div><div><h3>Terminal \(R^2\)</h3><p>The map \(H\mapsto H/(1+H)=1-R^2\) is strictly increasing. Therefore,</p><div class="equation major">\[\lambda_{c,j}&gt;\lambda_{c,i}\quad\Longrightarrow\quad 1-R^2_{c,j,f}\le1-R^2_{c,i,f}\quad\Longrightarrow\quad R^2_{c,j,f}\ge R^2_{c,i,f}.\]</div></div></div>
    <div class="note"><strong>Non-strict versus strict conclusion.</strong> A1–A3 establish only that the larger-eigenvalue mode has <em>no smaller</em> terminal \(R^2\). Equality is possible when \(\ell_c\) is constant on the kernel-weighted comparison region. Strict inequality requires the additional condition<div class="equation">\[\Delta_{c,j,i}=\int k_c(s)\left[\ell_c(\tau_{c,i}+s)-\ell_c(\tau_{c,j}+s)\right]ds&gt;0,\]</div>which yields \(H_{c,j,f}&lt;H_{c,i,f}\) and hence \(R^2_{c,j,f}&gt;R^2_{c,i,f}\).</div>
    <div class="warning"><strong>Why transition location alone is insufficient.</strong> A family \(D_{c,i}(\tau)=L_{c,i}F(\tau-\tau_{c,i})\) permits arbitrary, independent choices of \(\tau_{c,i}\) and \(L_{c,i}\). A2 and A3 are the additional conditions that link horizontal location to terminal amplitude.</div>
  </section>

  <section id="factorization">
    <h2>6. Empirical tests of the endpoint-linking assumptions</h2>
    <h3>6.1 Mode-held-out absolute \(H\)-generation factorization</h3>
    <p>Each class receives independent functions \(\ell_c\) and \(k_c\). The operational location is the 50% crossing of monotone \(H\) progress, which does not use absolute endpoint amplitude. Nine modes fit \(\log(dH/d\tau)=\log\ell_c(\tau)+\log k_c(\tau-\tau_{c,i})\); the tenth mode tests the unnormalized \(H\) trajectory and endpoint. This is repeated across all 100 classes.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Mode-held-out model</th><th>Trajectory NRMSE</th><th>Endpoint relative error</th><th>Global endpoint correlation</th><th>Median within-class correlation</th></tr></thead>
      <tbody>
        <tr><td>Shifted kernel only</td><td>$h_shift_traj</td><td>$h_shift_endpoint</td><td>$h_shift_corr</td><td>$h_shift_within</td></tr>
        <tr><td>Absolute-time factorization</td><td><strong>$h_factor_traj</strong></td><td><strong>$h_factor_endpoint</strong></td><td><strong>$h_factor_corr</strong></td><td><strong>$h_factor_within</strong></td></tr>
        <tr><td>Monotone-envelope factorization</td><td>$h_mono_traj</td><td>$h_mono_endpoint</td><td>$h_mono_corr</td><td>$h_mono_within</td></tr>
      </tbody>
    </table></div>
    <figure><img src="$h_factor_image" alt="Mode-held-out validation of class-specific absolute H-generation factorization"><figcaption>Figure 5. Absolute endpoint prediction and trajectory/amplitude errors. No universal \(\ell\) or \(k\) is imposed across classes.</figcaption></figure>
    <div class="warning"><strong>A2 status: useful approximation, not exact factorization.</strong> The factorized model substantially outperforms a shifted kernel alone, but the median endpoint relative error remains $h_factor_endpoint. As a nonpredictive diagnostic, multiplicatively rescaling each held-out predicted trajectory to its observed endpoint reduces trajectory NRMSE to $h_factor_oracle, identifying mode-dependent amplitude as the principal remaining error.</div>

    <h3>6.2 Rank-range stress test with 10, 30, and 50 leading modes</h3>
    <p>The primary test above uses only the first ten covariance eigenmodes. To determine whether its conclusion is confined to that rank range, the full experiment was regenerated for the first 50 modes using the same $wide_classes classes, $wide_seeds paired seeds, and $wide_states saved states. For each \(M\in\{10,30,50\}\), one mode is excluded, the class-specific factorization is fitted on the other \(M-1\) modes, and the excluded trajectory and endpoint are predicted. Thus every reported row remains genuinely mode-held-out. As a numerical equivalence audit, the first ten regenerated \(R^2\) trajectories agree with the original cache to RMSE $wide_cache_r2_rmse and maximum absolute difference $wide_cache_r2_max.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Modes in fit</th><th>Evaluated ranks</th><th>Held-out predictions</th><th>Trajectory NRMSE</th><th>Endpoint relative error</th><th>Global endpoint correlation</th><th>Median within-class correlation</th></tr></thead>
      <tbody>$wide_mode_overall_rows</tbody>
    </table></div>
    <figure><img src="$wide_mode_image" alt="Mode-held-out absolute H factorization across 10, 30, and 50 leading covariance modes"><figcaption>Figure 6. Aggregate error and endpoint correlation when the mode-held-out fit and evaluation range is expanded from 10 to 30 and 50 leading modes. Solid blue curves evaluate all ranks included in each fit; dashed orange curves restrict evaluation to ranks 1–10.</figcaption></figure>
    <p>Across all included ranks, trajectory NRMSE decreases from $wide_10_traj to $wide_30_traj and $wide_50_traj, while endpoint relative error decreases from $wide_10_endpoint to $wide_30_endpoint and $wide_50_endpoint. This is evidence that the approximate factorization remains predictive through rank 50. It is <strong>not</strong> an apples-to-apples improvement of the original top-ten modes, because increasing \(M\) also changes the evaluated mode population. On the fixed rank-1–10 subset, trajectory NRMSE is $wide_lead10_10_traj, $wide_lead10_30_traj, and $wide_lead10_50_traj for the 10-, 30-, and 50-mode fits, respectively; the corresponding endpoint errors are $wide_lead10_10_endpoint, $wide_lead10_30_endpoint, and $wide_lead10_50_endpoint. The original leading-mode errors therefore remain essentially stable.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Rank band in the 50-mode fit</th><th>Held-out predictions</th><th>Trajectory NRMSE</th><th>Endpoint relative error</th><th>Global endpoint correlation</th><th>Median within-class correlation</th></tr></thead>
      <tbody>$wide_mode_band_rows</tbody>
    </table></div>
    <div class="note"><strong>Fine ordering becomes harder in the low-variance tail.</strong> Ranks 31–50 retain low absolute trajectory and endpoint errors, but their median within-class endpoint correlation is $wide_tail_within. The factorization therefore captures the broad endpoint scale over ranks 1–50 more accurately than it resolves the relative ordering among nearby low-eigenvalue modes.</div>
    <div class="table-wrap"><table>
      <thead><tr><th>Modes included</th><th>Total fixed-effect slope</th><th>Held-out residual slope</th><th>Descriptive fraction mediated</th><th>Class-bootstrap 95% interval</th></tr></thead>
      <tbody>$wide_mode_mediation_rows</tbody>
    </table></div>
    <p>The descriptive timing–envelope fraction increases from $wide_10_mediated% over ranks 1–10 to $wide_30_mediated% over ranks 1–30 and $wide_50_mediated% over ranks 1–50. Consequently, the earlier statement that approximately 20% of the eigenvalue association remains after factorization is specific to the top-ten estimand. It must not be carried unchanged to the wider rank ranges: the corresponding residual fraction is approximately $wide_50_residual_fraction% for ranks 1–50. Conversely, the increase cannot be interpreted as causal evidence or as removal of a fixed residual mechanism, because changing the rank range changes both the fitted data and the target population.</p>
    <p>The effective-envelope ordering is also stable under this extension: the fitted envelope slope is positive in 100% of classes for all three rank ranges, while the fraction locally nondecreasing at every sampled support point is 92% for ten modes and 100% for both 30 and 50 modes.</p>
    <div class="success"><strong>Rank-range conclusion.</strong> The class-specific absolute \(H\)-generation factorization is not a top-ten-only phenomenon: its mode-held-out trajectory and endpoint predictions remain accurate through rank 50. The result supports a broad rank range for the approximate factorization, while neither exact mode-independence nor uniformly accurate fine ordering in the low-variance tail is established.</div>

    <h3>6.3 Ordering of the effective absolute-time envelope</h3>
    <p>The unconstrained estimate of \(\ell_c\) is evaluated only on each class's observed transition support. A separate I-spline model constrains \(\log\ell_c\) to be nondecreasing.</p>
    <div class="metric-grid">
      <div class="metric"><strong>$h_force_positive%</strong>classes with positive envelope slope</div>
      <div class="metric"><strong>$h_force_rho</strong>median Spearman association between \(\tau\) and \(\log\ell_c\)</div>
      <div class="metric"><strong>$h_force_full%</strong>classes locally nondecreasing at every sampled support point</div>
    </div>
    <figure><img src="$h_forcing_image" alt="Ordering of the class-specific effective absolute-time H-generation envelope"><figcaption>Figure 7. Relative envelope curves on observed transition supports, the unconstrained slope distribution, and the predictive cost of enforcing monotonicity.</figcaption></figure>
    <div class="success"><strong>A3 status: strongly supported conditional on the fitted factorization.</strong> The envelope slope is positive in $h_force_positive% of classes, with median $h_force_slope and class-bootstrap 95% interval [$h_force_slope_low,$h_force_slope_high]. The monotonicity constraint changes median trajectory NRMSE from $h_factor_traj to $h_mono_traj.</div>

    <h3>6.4 Held-pair-out test of the strictness condition</h3>
    <p>For each of the 45 eigenmode pairs in a class, the two target modes are excluded and the unconstrained factorization is fitted on the other eight modes. The fitted \(\ell_c\) and \(k_c\) then determine \(\Delta_{c,j,i}\) on the common observed shifted-time support. This test uses the target modes' normalized 50% transition locations but not their absolute terminal \(H\) amplitudes.</p>
    <div class="metric-grid">
      <div class="metric"><strong>$strict_timing%</strong>\(\lambda\)-ordered pairs satisfying the A1 timing order</div>
      <div class="metric"><strong>$strict_integral%</strong>eligible pairs with held-pair-out \(\Delta&gt;0\)</div>
      <div class="metric"><strong>$strict_observed%</strong>eligible pairs with observed strict terminal ordering</div>
      <div class="metric"><strong>$strict_significant%</strong>eligible pairs whose unadjusted paired-seed 95% interval is strictly positive</div>
    </div>
    <figure><img src="$strict_image" alt="Held-pair-out test of the weighted strictness integral and terminal ordering"><figcaption>Figure 8. Pairwise strictness integral, held-pair-out endpoint difference, observed endpoint difference, and class-cluster bootstrap intervals. The displayed individual paired-seed intervals are exploratory and unadjusted for 4,500 pairwise comparisons.</figcaption></figure>
    <p>Among $strict_pairs timing-ordered pairs, the class-macro strict-integral fraction is $strict_integral% with 95% class-bootstrap interval [$strict_integral_low%,$strict_integral_high%]. Its correlation with the observed terminal \(\Delta H\) is $strict_corr with interval [$strict_corr_low,$strict_corr_high]. Observed strict ordering is less frequent for adjacent modes ($strict_adjacent%) than across all eligible pairs, as expected when the transition-location separation and predicted effect are small.</p>
    <div class="warning"><strong>Interpretive limit.</strong> This is strong class-population evidence that the additional weighted-increase condition is present in the fitted mechanism; it is not a mathematical proof of strict positivity for every mode pair. The observed endpoint is significantly reversed in $strict_reversed% of eligible pairs under unadjusted paired-seed intervals, and A2 remains approximate rather than exact.</div>

    <h3>6.5 Descriptive mediation by transition location and absolute-time envelope</h3>
    <p>After removing class fixed effects, the total slope of \(\log H_{c,i,f}\) against \(\log\lambda_{c,i}\) is $h_total_slope. The held-out factorization residual slope is $h_residual_slope, with class-bootstrap 95% interval [$h_residual_low,$h_residual_high]. The factorization accounts for $h_mediated% of the total slope.</p>
    <figure><img src="$h_mediation_image" alt="Within-class total and residual eigenvalue association after H factorization"><figcaption>Figure 9. The timing–envelope pathway accounts for most, but not all, of the within-class eigenvalue association.</figcaption></figure>
  </section>

  <section id="residual">
    <h2>7. Mode-dependent local denoiser nonlinearity as a residual pathway</h2>
    <p>The local affine superposition error is defined by</p>
    <div class="equation">\[\nu_{c,i}(\tau)=\log\!\left(1-\operatorname{Corr}^2\!\left[u_{c,i}^{\top}D(\alpha x_1+\beta x_2),\;u_{c,i}^{\top}\{\alpha D(x_1)+\beta D(x_2)\}\right]\right).\]</div>
    <p>One contemporaneous term \(b_c\nu_{c,i}(\tau)\) is added to the class-specific \(\log H\)-generation model. The target mode is excluded from fitting. In the primary audit, \(H\) and \(\nu\) are measured on disjoint halves of the 1,024 seeds and the assignment is reversed, eliminating shared finite-sample noise.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Disjoint-sample mode-held-out model</th><th>Trajectory NRMSE</th><th>Endpoint relative error</th><th>Residual slope</th><th>Total-slope fraction explained</th></tr></thead>
      <tbody>
        <tr><td>Timing–envelope factorization</td><td>$dn_base_traj</td><td>$dn_base_endpoint</td><td>$dn_base_slope</td><td>$dn_base_total%</td></tr>
        <tr><td>+ local affine superposition error</td><td><strong>$dn_aug_traj</strong></td><td><strong>$dn_aug_endpoint</strong></td><td><strong>$dn_aug_slope</strong></td><td><strong>$dn_aug_total%</strong></td></tr>
      </tbody>
    </table></div>
    <figure><img src="$dn_mediation_image" alt="Disjoint-sample predictive audit of local denoiser nonlinearity"><figcaption>Figure 10. Residual eigenvalue association, mode-held-out prediction errors, and descriptive slope decomposition before and after adding the local nonlinearity covariate.</figcaption></figure>
    <p>The added covariate accounts for $dn_previous_explained% of the residual left by the timing–envelope model, with class-bootstrap 95% interval [$dn_previous_low%,$dn_previous_high%]. All $dn_fit_count held-out coefficients have the predicted positive sign: greater local affine error is associated with greater H generation.</p>
    <p>The association is concentrated in EDM intervals 0–15 (\(\sigma\) approximately 80 to 2.90): using only this segment reduces endpoint error to $dn_early_endpoint and trajectory NRMSE to $dn_early_traj. The late segment alone gives $dn_late_endpoint and $dn_late_traj and is not distinguishable from the baseline by class bootstrap. Correct temporal alignment also outperforms the time-reversed control, whose trajectory NRMSE is $dn_reverse_traj.</p>
    <div class="warning"><strong>Incomplete mediation remains.</strong> The augmented residual slope is $dn_aug_slope with 95% interval [$dn_aug_low,$dn_aug_high], which excludes zero. Approximately $dn_remaining_total% of the total slope remains unexplained. These are predictive observational results, not an intervention on denoiser linearity.</div>
  </section>

  <section id="endpoint">
    <h2>8. Independent endpoint consistency check</h2>
    <p>An independent experiment with seeds 0–9,999 evaluates $endpoint_classes classes and the leading $endpoint_topk modes. Every class has a negative within-class slope of terminal decorrelation loss against \(\log\lambda\); the median per-class linear-fit \(R^2\) is $endpoint_fit_r2.</p>
    <figure><img src="$endpoint_loss_image" alt="Terminal decorrelation loss as a function of class covariance eigenvalue"><figcaption>Figure 11. Class-specific trajectories and pooled-bin summaries. This endpoint result is broadly consistent with the theorem's non-strict ordering but is not reused as evidence for the mediating mechanism.</figcaption></figure>
    <div class="table-wrap"><table>
      <thead><tr><th>Rank</th><th>Mean \(\lambda\)</th><th>Mean terminal \(R^2\)</th><th>Mean terminal decorrelation loss</th></tr></thead>
      <tbody>$rank_rows</tbody>
    </table></div>
  </section>

  <section id="claims">
    <h2>9. Supported and unsupported claims</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Claim</th><th>Status</th><th>Evidence or limitation</th></tr></thead>
      <tbody>
        <tr><td>Normalized decorrelation timing admits an approximately shared cross-class master curve after eigenvalue-dependent horizontal alignment.</td><td><span class="pill proved">Strongly supported</span></td><td>Prespecified held-out \(Q^2=$progress_aligned_q2\); optimum-coefficient \(Q^2=$progress_best_q2\).</td></tr>
        <tr><td>Larger \(\lambda\) corresponds to a smaller reverse-time transition location.</td><td><span class="pill proved">Strongly supported operationally</span></td><td>Positive crossing exponents at 10%, 50%, and 90%; exact one-half scaling is not observed.</td></tr>
        <tr><td>Under A1–A3, larger \(\lambda\) implies no smaller terminal \(R^2\) within a fixed class.</td><td><span class="pill proved">Mathematically established conditionally</span></td><td>The theorem gives \(R^2_{\mathrm{high}\ \lambda,f}\ge R^2_{\mathrm{low}\ \lambda,f}\); equality remains possible.</td></tr>
        <tr><td>The additional weighted strictness condition \(\Delta&gt;0\) is present in the fitted mechanism.</td><td><span class="pill proved">Strongly supported empirically</span></td><td>Held-pair-out \(\Delta\) is positive for $strict_integral% of timing-ordered pairs; observed strict endpoint ordering occurs in $strict_observed%.</td></tr>
        <tr><td>The approximate class-specific absolute \(H\)-generation factorization is confined to the leading ten modes.</td><td><span class="pill unsupported">Rejected</span></td><td>Mode-held-out validation remains accurate through rank 50: trajectory NRMSE $wide_50_traj, endpoint relative error $wide_50_endpoint, and global endpoint correlation $wide_50_corr.</td></tr>
        <tr><td>The exact mode-independent factorization in A2 holds.</td><td><span class="pill unsupported">Rejected as exact</span></td><td>Held-out amplitude residuals remain and retain eigenvalue dependence.</td></tr>
        <tr><td>Mode-dependent local denoiser nonlinearity explains most of the factorization residual.</td><td><span class="pill proved">Predictively supported</span></td><td>$dn_previous_explained% of the prior residual is explained under disjoint-sample cross-fitting.</td></tr>
        <tr><td>The measured pathways completely mediate the eigenvalue–endpoint relation.</td><td><span class="pill unsupported">Rejected</span></td><td>Augmented residual-slope interval [$dn_aug_low,$dn_aug_high] excludes zero.</td></tr>
        <tr><td>Interventional identification of the proposed causal mechanism.</td><td><span class="pill unsupported">Not established.</span></td><td>No intervention shifts transition location or local denoiser linearity while holding the remaining dynamics invariant.</td></tr>
        <tr><td>Absolute \(R^2\) is a universal function of \(\lambda\) across classes.</td><td><span class="pill unsupported">Rejected</span></td><td>Terminal amplitudes are class- and mode-dependent; universality applies approximately to normalized timing, not absolute endpoints.</td></tr>
        <tr><td>Terminal \(R^2\) is affine in \(\log\lambda\).</td><td><span class="pill partial">Empirically approximate</span></td><td>Monotone ordering follows from A1–A3; affine dependence additionally requires an approximately affine response of the integrated envelope over the observed range.</td></tr>
      </tbody>
    </table></div>
    <div class="success"><strong>Strongest warranted conclusion.</strong> Class covariance eigenvalues organize the horizontal locations of normalized decorrelation transitions across classes and modes. Under A1–A3, the class-conditional theorem converts this location ordering into no smaller terminal \(R^2\) for larger-eigenvalue modes. The additional condition required for strict inequality is strongly supported at the class-population level, and the approximate class-specific factorization remains predictive in mode-held-out tests through rank 50. Nevertheless, the factorization is not exact, fine within-class ordering weakens among ranks 31–50, and strict observed ordering is not universal across individual pairs. Mode-dependent local denoiser nonlinearity explains most of the top-ten residual association, while neither complete empirical mediation nor interventional causality is established.</div>
  </section>

  <section id="repro">
    <h2>10. Reproducibility</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>Analysis</th><th>Scope</th><th>Location</th></tr></thead>
      <tbody>
        <tr><td>Timing master curve and transition crossings</td><td>$step_classes classes · top $step_topk · $step_seeds seeds · $step_states states</td><td><code>$step_root</code></td></tr>
        <tr><td>Absolute \(H\) factorization and effective envelope</td><td>Class-specific 9-mode fit \(\to\) 1-mode test</td><td><code>$h_root</code></td></tr>
        <tr><td>Rank-range stress test of absolute \(H\) factorization</td><td>100 classes · top 10, 30, and 50 · 1,024 seeds · mode-held-out within class</td><td><code>$wide_mode_root</code></td></tr>
        <tr><td>Strict terminal ordering</td><td>Class-specific 8-mode fit \(\to\) 2-mode pair test</td><td><code>$strict_root</code></td></tr>
        <tr><td>Local-denoiser residual pathway</td><td>Two-way 512/512 disjoint-sample cross-fit</td><td><code>$dn_root</code></td></tr>
        <tr><td>Independent endpoint check</td><td>$endpoint_classes classes · top $endpoint_topk · seeds 0–9,999</td><td><code>$endpoint_root</code></td></tr>
      </tbody>
    </table></div>
    <p>Timing analysis: <code>$timing_script</code><br>Absolute-H analysis: <code>$h_script</code><br>Wide-mode comparison: <code>$wide_mode_script</code><br>Strict-ordering analysis: <code>$strict_script</code><br>Local-nonlinearity residual analysis: <code>$dn_script</code><br>Report generator: <code>$report_script</code></p>
    <p class="small">All eleven evidence figures are embedded as base64-encoded PNG images. Mathematical notation is authored with LaTeX delimiters and rendered by the pinned MathJax 3.2.2 CDN script; if that script is unavailable, the LaTeX source remains visible. No new trajectory generation is required to reproduce the report from the cached results.</p>
  </section>

  <footer>Academic-English report · generated from cached EDM trajectory analyses · 2026-09-03</footer>
</main>
</body>
</html>
"""
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description=__doc__,
    )
    parser.add_argument("--step-root", type=Path, default=DEFAULT_STEP_ROOT)
    parser.add_argument("--endpoint-root", type=Path, default=DEFAULT_ENDPOINT_ROOT)
    parser.add_argument("--scale-root", type=Path, default=DEFAULT_SCALE_ROOT)
    parser.add_argument("--h-root", type=Path, default=DEFAULT_H_ROOT)
    parser.add_argument("--wide-mode-root", type=Path, default=DEFAULT_WIDE_MODE_ROOT)
    parser.add_argument("--strict-root", type=Path, default=DEFAULT_STRICT_ROOT)
    parser.add_argument(
        "--denoiser-residual-root", type=Path, default=DEFAULT_DENOISER_RESIDUAL_ROOT
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    step_root = args.step_root.resolve()
    endpoint_root = args.endpoint_root.resolve()
    scale_root = args.scale_root.resolve()
    h_root = args.h_root.resolve()
    wide_mode_root = args.wide_mode_root.resolve()
    strict_root = args.strict_root.resolve()
    dn_root = args.denoiser_residual_root.resolve()
    output = args.output.resolve()

    step_summary_path = step_root / "summary.json"
    h_summary_path = h_root / "summary.json"
    wide_comparison_path = wide_mode_root / "comparison.json"
    wide_cache_equivalence_path = wide_mode_root / "cache_equivalence.json"
    wide_top50_summary_path = wide_mode_root / "top50" / "summary.json"
    strict_summary_path = strict_root / "summary.json"
    dn_summary_path = dn_root / "summary.json"
    scale_summary_path = scale_root / "summary.json"
    for path in (
        step_summary_path,
        h_summary_path,
        wide_comparison_path,
        wide_cache_equivalence_path,
        wide_top50_summary_path,
        strict_summary_path,
        dn_summary_path,
        scale_summary_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    step_summary = json.loads(step_summary_path.read_text())
    h_summary = json.loads(h_summary_path.read_text())
    wide_comparison = json.loads(wide_comparison_path.read_text())
    wide_cache_equivalence = json.loads(wide_cache_equivalence_path.read_text())
    wide_top50_summary = json.loads(wide_top50_summary_path.read_text())
    strict_summary = json.loads(strict_summary_path.read_text())
    dn_summary = json.loads(dn_summary_path.read_text())
    _ = json.loads(scale_summary_path.read_text())  # validates the ancillary cache
    endpoint = load_endpoint(endpoint_root)
    endpoint_figure = step_root / "figures" / "final_loss_vs_lambda.png"
    make_endpoint_loss_figure(endpoint, endpoint_figure)

    collapse = step_summary["class_held_out_curve_cv"]
    progress = collapse["progress_active"]
    unnormalized = collapse["raw_r2_all"]
    h_models = h_summary["absolute_factorization"]["models"]
    h_mediation = h_summary["absolute_factorization"]["mediation"]
    h_forcing = h_summary["forcing_ordering"]
    wide_counts = wide_comparison["mode_counts"]
    wide_10_all = wide_counts["10"]["all_modes"]
    wide_30_all = wide_counts["30"]["all_modes"]
    wide_50_all = wide_counts["50"]["all_modes"]
    wide_10_lead = wide_counts["10"]["leading_ten"]
    wide_30_lead = wide_counts["30"]["leading_ten"]
    wide_50_lead = wide_counts["50"]["leading_ten"]
    wide_50_tail = wide_counts["50"]["rank_bands"]["31-50"]
    wide_dataset = wide_top50_summary["dataset"]
    strict_bootstrap = strict_summary["class_macro_bootstrap"]
    strict_ordered = strict_summary["timing_ordered_pairs"]
    strict_adjacent = strict_summary["adjacent_timing_ordered_pairs"]
    strict_correlation = strict_summary["strict_integral_observed_delta_correlation"]
    dn_crossfit = dn_summary["disjoint_crossfit"]
    dn_models = dn_crossfit["models"]
    dn_mediation = dn_crossfit["mediation"]
    dn_bootstrap = dn_crossfit["class_bootstrap"]
    dataset = step_summary["dataset"]

    values: dict[str, Any] = {
        "transition_rows": transition_table_rows(step_summary),
        "rank_rows": endpoint_rank_rows(step_summary),
        "wide_mode_overall_rows": wide_mode_overall_rows(wide_comparison),
        "wide_mode_band_rows": wide_mode_band_rows(wide_comparison),
        "wide_mode_mediation_rows": wide_mode_mediation_rows(wide_comparison),
        "raw_r2_image": image_data_uri(step_root / "figures" / "r2_curve_collapse.png"),
        "progress_image": image_data_uri(step_root / "figures" / "decorrelation_progress_collapse.png"),
        "collapse_scan_image": image_data_uri(step_root / "figures" / "collapse_coefficient_scan.png"),
        "transition_image": image_data_uri(step_root / "figures" / "transition_scaling.png"),
        "h_factor_image": image_data_uri(h_root / "figures" / "absolute_h_factorization_validation.png"),
        "wide_mode_image": image_data_uri(
            wide_mode_root / "figures" / "mode_count_comparison.png"
        ),
        "h_forcing_image": image_data_uri(h_root / "figures" / "forcing_ordering_validation.png"),
        "h_mediation_image": image_data_uri(h_root / "figures" / "mediation_residual.png"),
        "strict_image": image_data_uri(
            strict_root / "figures" / "strict_terminal_ordering.png"
        ),
        "dn_mediation_image": image_data_uri(dn_root / "figures" / "denoiser_residual_mediation.png"),
        "endpoint_loss_image": image_data_uri(endpoint_figure),
        "raw_unaligned_q2": f"{unnormalized['raw_log_sigma']['q2']:.4f}",
        "raw_aligned_q2": f"{unnormalized['actual_half_log_snr']['q2']:.4f}",
        "raw_best_shift": f"{unnormalized['best_actual_shift']['coefficient']:.3f}",
        "progress_unaligned_rmse": f"{progress['raw_log_sigma']['rmse']:.4f}",
        "progress_unaligned_q2": f"{progress['raw_log_sigma']['q2']:.4f}",
        "progress_aligned_rmse": f"{progress['actual_half_log_snr']['rmse']:.4f}",
        "progress_aligned_q2": f"{progress['actual_half_log_snr']['q2']:.4f}",
        "progress_best_shift": f"{progress['best_actual_shift']['coefficient']:.3f}",
        "progress_best_rmse": f"{progress['best_actual_shift']['rmse']:.4f}",
        "progress_best_q2": f"{progress['best_actual_shift']['q2']:.4f}",
        "h_shift_traj": f"{h_models['shift']['trajectory_nrmse_median']:.3f}",
        "h_shift_endpoint": f"{h_models['shift']['endpoint_relative_error_median']:.3f}",
        "h_shift_corr": f"{h_models['shift']['global_endpoint_correlation']:.3f}",
        "h_shift_within": f"{h_models['shift']['within_class_endpoint_correlation_median']:.3f}",
        "h_factor_traj": f"{h_models['factor']['trajectory_nrmse_median']:.3f}",
        "h_factor_endpoint": f"{h_models['factor']['endpoint_relative_error_median']:.3f}",
        "h_factor_corr": f"{h_models['factor']['global_endpoint_correlation']:.3f}",
        "h_factor_within": f"{h_models['factor']['within_class_endpoint_correlation_median']:.3f}",
        "h_factor_oracle": f"{h_models['factor']['oracle_trajectory_nrmse_median']:.3f}",
        "h_mono_traj": f"{h_models['monotone']['trajectory_nrmse_median']:.3f}",
        "h_mono_endpoint": f"{h_models['monotone']['endpoint_relative_error_median']:.3f}",
        "h_mono_corr": f"{h_models['monotone']['global_endpoint_correlation']:.3f}",
        "h_mono_within": f"{h_models['monotone']['within_class_endpoint_correlation_median']:.3f}",
        "h_force_positive": f"{100 * h_forcing['positive_slope_fraction']:.1f}",
        "h_force_full": f"{100 * h_forcing['fully_nondecreasing_fraction']:.1f}",
        "h_force_rho": f"{h_forcing['spearman_median']:.3f}",
        "h_force_slope": f"{h_forcing['slope_median']:.3f}",
        "h_force_slope_low": f"{h_forcing['slope_median_bootstrap_p025']:.3f}",
        "h_force_slope_high": f"{h_forcing['slope_median_bootstrap_p975']:.3f}",
        "h_total_slope": f"{h_mediation['total_fixed_effect_slope']:.3f}",
        "h_residual_slope": f"{h_mediation['residual_fixed_effect_slope']:.3f}",
        "h_residual_low": f"{h_mediation['class_bootstrap']['residual_slope_p025']:.3f}",
        "h_residual_high": f"{h_mediation['class_bootstrap']['residual_slope_p975']:.3f}",
        "h_mediated": f"{100 * h_mediation['mediated_fraction']:.1f}",
        "wide_10_traj": f"{wide_10_all['trajectory_nrmse_median']:.4f}",
        "wide_30_traj": f"{wide_30_all['trajectory_nrmse_median']:.4f}",
        "wide_50_traj": f"{wide_50_all['trajectory_nrmse_median']:.4f}",
        "wide_10_endpoint": f"{wide_10_all['endpoint_relative_error_median']:.4f}",
        "wide_30_endpoint": f"{wide_30_all['endpoint_relative_error_median']:.4f}",
        "wide_50_endpoint": f"{wide_50_all['endpoint_relative_error_median']:.4f}",
        "wide_50_corr": f"{wide_50_all['global_endpoint_correlation']:.4f}",
        "wide_lead10_10_traj": f"{wide_10_lead['trajectory_nrmse_median']:.4f}",
        "wide_lead10_30_traj": f"{wide_30_lead['trajectory_nrmse_median']:.4f}",
        "wide_lead10_50_traj": f"{wide_50_lead['trajectory_nrmse_median']:.4f}",
        "wide_lead10_10_endpoint": f"{wide_10_lead['endpoint_relative_error_median']:.4f}",
        "wide_lead10_30_endpoint": f"{wide_30_lead['endpoint_relative_error_median']:.4f}",
        "wide_lead10_50_endpoint": f"{wide_50_lead['endpoint_relative_error_median']:.4f}",
        "wide_tail_within": f"{wide_50_tail['within_class_endpoint_correlation_median']:.4f}",
        "wide_10_mediated": f"{100 * wide_counts['10']['mediation']['mediated_fraction']:.1f}",
        "wide_30_mediated": f"{100 * wide_counts['30']['mediation']['mediated_fraction']:.1f}",
        "wide_50_mediated": f"{100 * wide_counts['50']['mediation']['mediated_fraction']:.1f}",
        "wide_50_residual_fraction": f"{100 * (1 - wide_counts['50']['mediation']['mediated_fraction']):.1f}",
        "wide_classes": int(wide_dataset["classes"]),
        "wide_seeds": int(wide_dataset["seeds_per_class"]),
        "wide_states": int(wide_dataset["positive_noise_states"]) + 1,
        "wide_cache_r2_rmse": f"{wide_cache_equivalence['r2_rmse']:.2e}",
        "wide_cache_r2_max": f"{wide_cache_equivalence['r2_max_abs_difference']:.2e}",
        "strict_timing": f"{100 * strict_bootstrap['timing_ordered_fraction']['class_macro_mean']:.1f}",
        "strict_integral": f"{100 * strict_bootstrap['eligible_strict_integral_positive_fraction']['class_macro_mean']:.1f}",
        "strict_integral_low": f"{100 * strict_bootstrap['eligible_strict_integral_positive_fraction']['class_cluster_bootstrap_p025']:.1f}",
        "strict_integral_high": f"{100 * strict_bootstrap['eligible_strict_integral_positive_fraction']['class_cluster_bootstrap_p975']:.1f}",
        "strict_observed": f"{100 * strict_bootstrap['eligible_observed_endpoint_strict_fraction']['class_macro_mean']:.1f}",
        "strict_significant": f"{100 * strict_bootstrap['eligible_observed_strict_unadjusted_95_fraction']['class_macro_mean']:.1f}",
        "strict_reversed": f"{100 * strict_bootstrap['eligible_observed_reversed_unadjusted_95_fraction']['class_macro_mean']:.1f}",
        "strict_adjacent": f"{100 * strict_bootstrap['adjacent_observed_endpoint_strict_fraction']['class_macro_mean']:.1f}",
        "strict_pairs": strict_ordered["pairs"],
        "strict_corr": f"{strict_correlation['pearson']:.3f}",
        "strict_corr_low": f"{strict_correlation['pearson_class_cluster_bootstrap_p025']:.3f}",
        "strict_corr_high": f"{strict_correlation['pearson_class_cluster_bootstrap_p975']:.3f}",
        "dn_base_traj": f"{dn_models['baseline']['trajectory_nrmse_median']:.3f}",
        "dn_base_endpoint": f"{dn_models['baseline']['endpoint_relative_error_median']:.3f}",
        "dn_base_slope": f"{dn_mediation['baseline_residual_slope']:.3f}",
        "dn_base_total": f"{100 * dn_mediation['baseline_total_explained_fraction']:.1f}",
        "dn_aug_traj": f"{dn_models['affine_error']['trajectory_nrmse_median']:.3f}",
        "dn_aug_endpoint": f"{dn_models['affine_error']['endpoint_relative_error_median']:.3f}",
        "dn_aug_slope": f"{dn_mediation['augmented_residual_slope']:.3f}",
        "dn_aug_low": f"{dn_bootstrap['augmented_residual_p025']:.3f}",
        "dn_aug_high": f"{dn_bootstrap['augmented_residual_p975']:.3f}",
        "dn_aug_total": f"{100 * dn_mediation['augmented_total_explained_fraction']:.1f}",
        "dn_remaining_total": f"{100 * (1 - dn_mediation['augmented_total_explained_fraction']):.1f}",
        "dn_previous_explained": f"{100 * dn_mediation['fraction_of_previous_residual_explained']:.1f}",
        "dn_previous_low": f"{100 * dn_bootstrap['previous_residual_explained_p025']:.1f}",
        "dn_previous_high": f"{100 * dn_bootstrap['previous_residual_explained_p975']:.1f}",
        "dn_fit_count": 2 * int(dn_summary["design"]["classes"]) * int(dn_summary["design"]["modes_per_class"]),
        "dn_early_endpoint": f"{dn_models['affine_early_half']['endpoint_relative_error_median']:.3f}",
        "dn_early_traj": f"{dn_models['affine_early_half']['trajectory_nrmse_median']:.3f}",
        "dn_late_endpoint": f"{dn_models['affine_late_half']['endpoint_relative_error_median']:.3f}",
        "dn_late_traj": f"{dn_models['affine_late_half']['trajectory_nrmse_median']:.3f}",
        "dn_reverse_traj": f"{dn_models['affine_time_reversed']['trajectory_nrmse_median']:.3f}",
        "endpoint_classes": endpoint["class_count"],
        "endpoint_topk": endpoint["top_k"],
        "endpoint_fit_r2": f"{endpoint['median_log_fit_r2']:.4f}",
        "step_classes": dataset["class_count"],
        "step_topk": dataset["top_k"],
        "step_seeds": dataset["seed_count"],
        "step_states": dataset["state_count"],
        "step_root": str(step_root),
        "h_root": str(h_root),
        "wide_mode_root": str(wide_mode_root),
        "strict_root": str(strict_root),
        "dn_root": str(dn_root),
        "endpoint_root": str(endpoint_root),
        "timing_script": str(SCRIPT_DIR / "analyze_logsnr_collapse.py"),
        "h_script": str(SCRIPT_DIR / "analyze_absolute_h_factorization.py"),
        "wide_mode_script": str(SCRIPT_DIR / "compare_wide_mode_validation.py"),
        "strict_script": str(SCRIPT_DIR / "analyze_strict_terminal_ordering.py"),
        "dn_script": str(SCRIPT_DIR / "analyze_denoiser_residual_mediation.py"),
        "report_script": str(Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/build_academic_english_report.py')),
    }
    html = REPORT.substitute(values)

    if re.search(r"[가-힣]", html):
        raise AssertionError("the academic-English report contains Hangul")
    if re.search(r"\$[A-Za-z_][A-Za-z0-9_]*", html):
        raise AssertionError("unresolved template placeholder")
    if "mathjax@3.2.2/es5/tex-chtml.js" not in html:
        raise AssertionError("pinned MathJax renderer is missing")
    if html.count(r"\(") != html.count(r"\)"):
        raise AssertionError("unbalanced inline LaTeX delimiters")
    if html.count(r"\[") != html.count(r"\]"):
        raise AssertionError("unbalanced display LaTeX delimiters")
    if "<sub>" in html or "<sup>" in html:
        raise AssertionError("legacy HTML math markup remains")
    if html.count("data:image/png;base64") != 11:
        raise AssertionError("expected exactly eleven embedded evidence figures")
    figure_numbers = [int(item) for item in re.findall(r"<figcaption>Figure (\d+)\.", html)]
    if figure_numbers != list(range(1, 12)):
        raise AssertionError(f"unexpected figure sequence: {figure_numbers}")
    section_ids = (
        "terms", "measurement", "prediction", "timing-evidence", "theorem",
        "factorization", "residual", "endpoint", "claims", "repro",
    )
    positions = [html.index(f'id="{item}"') for item in section_ids]
    if positions != sorted(positions):
        raise AssertionError("report sections are out of order")
    required_terms = (
        "Master-curve alignment (data or scaling collapse)",
        "smaller transition location",
        "Empirical mediation",
        "Class-conditional claim",
        "Cross-class validation",
        "Class-macro mean",
        "Mode-held-out validation",
        "Active transition region",
        "Held-out \\(Q^2\\)",
        "Class-cluster bootstrap interval",
    )
    if any(term not in html for term in required_terms):
        raise AssertionError("a required technical term is not defined")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(f"[report] {output}")
    print(f"[size] {output.stat().st_size / (1024 ** 2):.2f} MiB")


if __name__ == "__main__":
    main()
