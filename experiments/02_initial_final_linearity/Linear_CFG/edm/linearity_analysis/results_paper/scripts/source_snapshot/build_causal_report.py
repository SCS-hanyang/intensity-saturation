#!/usr/bin/env python3
"""Build a focused standalone report for the timing-to-final-loss theorem.

The report deliberately separates three layers:

1. a conditional mathematical theorem,
2. experiments that test each assumption of that theorem, and
3. observations that are related but are not used in the proof.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from string import Template
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/build_causal_report.py').parent
DEFAULT_STEP_ROOT = SCRIPT_DIR / "results" / "logsnr_collapse"
DEFAULT_ENDPOINT_ROOT = SCRIPT_DIR.parent / "eigenvectors_linearity" / "results"
DEFAULT_SCALE_ROOT = SCRIPT_DIR / "results" / "raw_r2_sigmaL_scaling"
DEFAULT_H_ROOT = SCRIPT_DIR / "results" / "absolute_h_factorization"
DEFAULT_DENOISER_RESIDUAL_ROOT = SCRIPT_DIR / "results" / "denoiser_residual_mediation"
DEFAULT_OUTPUT = DEFAULT_STEP_ROOT / "r2_loglambda_causal_report.html"


def image_data_uri(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def fit_r2(x: np.ndarray, y: np.ndarray) -> float:
    prediction = np.polyval(np.polyfit(x, y, 1), x)
    total = np.sum((y - np.mean(y)) ** 2)
    return float(1.0 - np.sum((y - prediction) ** 2) / total)


def load_endpoint(endpoint_root: Path, top_k: int = 50) -> dict[str, Any]:
    paths = sorted((endpoint_root / "per_class").glob("class_*_metrics.npz"))
    if not paths:
        raise FileNotFoundError(endpoint_root / "per_class")

    class_ids: list[int] = []
    lambdas: list[np.ndarray] = []
    losses: list[np.ndarray] = []
    per_class_slopes: list[float] = []
    per_class_fit_r2: list[float] = []
    spectra_alpha: list[float] = []
    spectra_fit_r2: list[float] = []
    max_r2_definition_difference = 0.0

    for path in paths:
        with np.load(path, allow_pickle=False) as payload:
            lam = np.asarray(payload["lambda"][:top_k], dtype=np.float64)
            endpoint_r2 = np.asarray(
                payload["r2_pred_to_gen"][:top_k], dtype=np.float64
            )
            direct_r2 = np.asarray(payload["r2_q"][:top_k], dtype=np.float64)
            rank = np.asarray(payload["rank"][:top_k], dtype=np.float64)

        log_lambda = np.log(lam)
        loss = 1.0 - endpoint_r2
        slope = float(np.polyfit(log_lambda, loss, 1)[0])
        alpha = -float(np.polyfit(np.log(rank), log_lambda, 1)[0])

        class_ids.append(int(path.stem.split("_")[1]))
        lambdas.append(lam)
        losses.append(loss)
        per_class_slopes.append(slope)
        per_class_fit_r2.append(fit_r2(log_lambda, loss))
        spectra_alpha.append(alpha)
        spectra_fit_r2.append(fit_r2(np.log(rank), log_lambda))
        max_r2_definition_difference = max(
            max_r2_definition_difference,
            float(np.nanmax(np.abs(endpoint_r2 - direct_r2))),
        )

    return {
        "class_ids": np.asarray(class_ids, dtype=np.int64),
        "lambdas": np.stack(lambdas),
        "losses": np.stack(losses),
        "class_count": len(paths),
        "top_k": top_k,
        "negative_slope_count": int(np.sum(np.asarray(per_class_slopes) < 0.0)),
        "median_loss_slope": float(np.median(per_class_slopes)),
        "median_log_fit_r2": float(np.median(per_class_fit_r2)),
        "spectrum_alpha_median": float(np.median(spectra_alpha)),
        "spectrum_fit_r2_median": float(np.median(spectra_fit_r2)),
        "max_r2_definition_difference": max_r2_definition_difference,
    }


def make_endpoint_loss_figure(endpoint: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lambdas = endpoint["lambdas"]
    losses = endpoint["losses"]

    fig, ax = plt.subplots(figsize=(10.8, 6.0), constrained_layout=True)
    for lam, loss in zip(lambdas, losses):
        order = np.argsort(lam)
        ax.plot(
            lam[order],
            loss[order],
            color="#4f7cac",
            alpha=0.13,
            linewidth=0.9,
        )

    flat_log_lambda = np.log(lambdas.reshape(-1))
    flat_loss = losses.reshape(-1)
    edges = np.quantile(flat_log_lambda, np.linspace(0.0, 1.0, 17))
    centre: list[float] = []
    median: list[float] = []
    low: list[float] = []
    high: list[float] = []
    for left, right in zip(edges[:-1], edges[1:]):
        mask = (flat_log_lambda >= left) & (flat_log_lambda <= right)
        centre.append(float(np.exp(np.median(flat_log_lambda[mask]))))
        median.append(float(np.median(flat_loss[mask])))
        low.append(float(np.percentile(flat_loss[mask], 25)))
        high.append(float(np.percentile(flat_loss[mask], 75)))

    centre_array = np.asarray(centre)
    ax.fill_between(centre_array, low, high, color="#e76f51", alpha=0.18)
    ax.plot(
        centre_array,
        median,
        color="#d1493f",
        linewidth=3.0,
        marker="o",
        markersize=4,
        label="pooled-bin median (IQR)",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"class covariance eigenvalue $\lambda_i$")
    ax.set_ylabel(r"final decorrelation loss $1-R^2_{i,f}$")
    ax.set_title("Final initial-mode memory loss decreases with eigenvalue")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(loc="upper right")
    ax.text(
        0.025,
        0.95,
        (
            f"negative within-class slope: {endpoint['negative_slope_count']}"
            f"/{endpoint['class_count']}\n"
            f"median per-class fit $R^2$: {endpoint['median_log_fit_r2']:.3f}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.9},
    )
    fig.savefig(output, dpi=190)
    plt.close(fig)


def rank_loss_rows(step_summary: dict[str, Any]) -> str:
    selected = {1, 2, 3, 5, 10}
    rows = []
    for item in step_summary["rank_summary"]:
        if int(item["rank"]) not in selected:
            continue
        rows.append(
            "<tr>"
            f"<td>{int(item['rank'])}</td>"
            f"<td>{item['lambda_mean']:.2f}</td>"
            f"<td>{1.0 - item['final_r2_mean']:.4f}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def transition_rows(step_summary: dict[str, Any]) -> str:
    rows = []
    for fraction in ("0.10", "0.50", "0.90"):
        item = step_summary["transition_crossings"][fraction]
        rows.append(
            "<tr>"
            f"<td>{int(100 * float(fraction))}%</td>"
            f"<td>{item['slope']:.3f}</td>"
            f"<td>[{item['slope_class_bootstrap_p025']:.3f}, "
            f"{item['slope_class_bootstrap_p975']:.3f}]</td>"
            f"<td>{item['r2']:.3f}</td>"
            f"<td>{item['within_rank_correlation_median']:.3f}</td>"
            "</tr>"
        )
    return "\n".join(rows)


REPORT = Template(
    r"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>λᵢ, decorrelation timing, 최종 R²: 정의·예측·실험·조건부 증명</title>
  <style>
    :root {
      --ink:#18212f; --muted:#5d6878; --paper:#fbfcfe; --card:#ffffff;
      --line:#dfe5ed; --blue:#205b8f; --blue-soft:#eaf3fb; --green:#17705a;
      --green-soft:#eaf7f1; --amber:#9a6517; --amber-soft:#fff6df;
      --red:#a7443f; --red-soft:#fff0ee; --violet:#6750a4; --shadow:0 12px 36px rgba(22,35,55,.08);
    }
    * { box-sizing:border-box; }
    html { scroll-behavior:smooth; }
    body { margin:0; color:var(--ink); background:linear-gradient(180deg,#f4f8fc 0,#fff 22rem); font-family:Inter,Pretendard,"Noto Sans KR",system-ui,sans-serif; line-height:1.72; }
    main { max-width:1120px; margin:0 auto; padding:0 24px 72px; }
    header { padding:76px 0 38px; }
    h1 { font-size:clamp(2rem,4.8vw,3.75rem); line-height:1.16; letter-spacing:-.045em; margin:0 0 18px; max-width:980px; }
    h2 { font-size:1.65rem; letter-spacing:-.025em; margin:0 0 18px; }
    h3 { font-size:1.18rem; margin:30px 0 12px; }
    p { margin:10px 0; }
    .subtitle { max-width:880px; font-size:1.12rem; color:var(--muted); }
    .hero-eq { margin:28px 0 18px; padding:24px 28px; border-radius:18px; background:#13273d; color:white; font:600 clamp(1.25rem,2.7vw,2rem)/1.5 Georgia,"Times New Roman",serif; text-align:center; box-shadow:var(--shadow); }
    .status-line { display:flex; gap:10px; flex-wrap:wrap; margin-top:18px; }
    .pill { display:inline-flex; align-items:center; padding:7px 11px; border-radius:999px; font-size:.84rem; font-weight:750; }
    .proved { background:var(--green-soft); color:var(--green); }
    .partial { background:var(--amber-soft); color:var(--amber); }
    .missing { background:var(--red-soft); color:var(--red); }
    nav { position:sticky; top:0; z-index:5; display:flex; gap:7px; overflow:auto; padding:10px 0; margin-bottom:14px; background:rgba(251,252,254,.93); backdrop-filter:blur(12px); border-bottom:1px solid var(--line); }
    nav a { white-space:nowrap; text-decoration:none; color:#304154; background:white; border:1px solid var(--line); border-radius:999px; padding:6px 10px; font-size:.82rem; }
    section { margin:22px 0; padding:34px; background:var(--card); border:1px solid var(--line); border-radius:22px; box-shadow:var(--shadow); }
    .lead { font-size:1.05rem; color:#344357; }
    .note,.warning,.success,.missing-box { margin:18px 0; padding:16px 18px; border-radius:12px; }
    .note { background:var(--blue-soft); border-left:4px solid var(--blue); }
    .warning { background:var(--amber-soft); border-left:4px solid var(--amber); }
    .success { background:var(--green-soft); border-left:4px solid var(--green); }
    .missing-box { background:var(--red-soft); border:1px dashed #dc8c85; }
    .equation { margin:16px 0; padding:17px 20px; overflow:auto; border:1px solid #d7e1ec; border-radius:12px; background:#f8fbfe; text-align:center; font:1.08rem/1.75 Georgia,"Times New Roman",serif; }
    .equation.major { font-size:1.24rem; border-color:#9fc4e4; background:#edf6fd; }
    .grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:15px; }
    .card { padding:18px; border:1px solid var(--line); border-radius:14px; background:#fcfdff; }
    .card h3 { margin:0 0 8px; }
    .assumption { border-top:4px solid var(--violet); }
    .tag { display:inline-block; padding:3px 8px; margin-right:6px; border-radius:6px; background:#eee9fb; color:#4f3c88; font-size:.76rem; font-weight:800; letter-spacing:.02em; }
    .identity-tag { background:var(--green-soft); color:var(--green); }
    .proof-step { display:grid; grid-template-columns:48px 1fr; gap:14px; margin:18px 0; }
    .step-no { width:42px; height:42px; display:grid; place-items:center; border-radius:12px; background:#203d5b; color:white; font-weight:850; }
    .chain { display:flex; align-items:stretch; justify-content:center; gap:10px; flex-wrap:wrap; margin:22px 0; }
    .chain .node { min-width:145px; padding:14px; text-align:center; border-radius:12px; border:1px solid #b9cce0; background:#f5f9fd; font-weight:750; }
    .chain .arrow { align-self:center; color:var(--blue); font-size:1.5rem; font-weight:900; }
    .table-wrap { overflow:auto; margin:16px 0; }
    table { width:100%; border-collapse:collapse; min-width:660px; font-size:.92rem; }
    th,td { padding:11px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
    th { background:#f1f5f9; color:#304154; font-size:.82rem; text-transform:none; }
    figure { margin:22px 0 8px; }
    figure img { display:block; width:100%; height:auto; border:1px solid var(--line); border-radius:14px; background:white; }
    figcaption { color:var(--muted); font-size:.88rem; margin-top:9px; }
    .metric-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:16px 0; }
    .metric { padding:15px; border:1px solid var(--line); border-radius:12px; background:#fafcff; }
    .metric strong { display:block; font-size:1.35rem; color:var(--blue); }
    .status-table td:first-child { font-weight:800; white-space:nowrap; }
    details { margin:12px 0; border:1px solid var(--line); border-radius:12px; background:#fcfdff; }
    summary { cursor:pointer; padding:15px 17px; font-weight:800; }
    details > div { padding:0 17px 17px; }
    code { padding:2px 5px; border-radius:5px; background:#edf1f5; overflow-wrap:anywhere; }
    .small { font-size:.86rem; color:var(--muted); }
    footer { padding:24px 0; color:var(--muted); font-size:.84rem; text-align:center; }
    @media(max-width:760px) { section{padding:23px 18px}.grid,.metric-grid{grid-template-columns:1fr}.proof-step{grid-template-columns:40px 1fr}.chain .arrow{transform:rotate(90deg);width:100%;text-align:center} }
    @media print { body{background:white} nav{display:none} section{box-shadow:none;break-inside:avoid} details>div{display:block} }
  </style>
</head>
<body>
<main>
  <header>
    <div class="pill proved">정의 → timing 예측 → collapse 실험 → 조건부 endpoint 정리</div>
    <h1>왜 큰 λ<sub>i</sub> mode는 더 일찍 decorrelate하면서도 최종 R²가 더 큰가?</h1>
    <p class="subtitle">이 문서는 decorrelation과 transition을 먼저 정확히 정의하고, mode SNR이 예측하는 λ-dependent timing을 유도한다. 이어서 final plateau를 제거했을 때 실제 trajectory가 collapse하는지 검증하고, 그 timing이 작은 최종 손실로 이어지는 조건과 남은 mode별 denoiser-linearity 경로를 순서대로 정리한다.</p>
    <div class="hero-eq">λ<sub>i</sub> ↑ &nbsp;⇒&nbsp; transition이 더 이름 &nbsp;⇒&nbsp; 1 − R<sup>2</sup><sub>i,f</sub> ↓</div>
    <div class="status-line"><span class="pill proved">A1–A3를 전제로 한 조건부 부호 정리</span></div>
  </header>

  <nav aria-label="report sections">
    <a href="#definitions">1. 정의</a><a href="#timing-model">2. λ→timing</a><a href="#assumptions">3. 정리 가정</a><a href="#proof">4. 증명</a><a href="#assumption-tests">5. 실험</a><a href="#outcome">6. 결론 검산</a><a href="#extra">7. 부가 관찰</a><a href="#verdict">8. 판정</a><a href="#repro">9. 재현</a>
  </nav>

  <section id="definitions">
    <h2>1. Decorrelation, final plateau, transition의 정확한 정의</h2>
    <p class="lead">하나의 class를 고정하고 class 첨자는 생략한다. 모든 비교는 그 class의 covariance eigenmodes 사이에서 이루어진다.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>기호</th><th>정의</th><th>의미</th></tr></thead>
      <tbody>
        <tr><td>λ<sub>i</sub>, u<sub>i</sub></td><td>Σu<sub>i</sub> = λ<sub>i</sub>u<sub>i</sub></td><td>고정 class covariance의 i번째 eigenvalue/eigenvector</td></tr>
        <tr><td>q<sub>i</sub></td><td>u<sub>i</sub><sup>⊤</sup>x<sub>T</sub></td><td>initial noise의 i-mode projection; centering은 correlation을 바꾸지 않는다.</td></tr>
        <tr><td>a<sub>i</sub>(τ)</td><td>u<sub>i</sub><sup>⊤</sup>(x<sub>τ</sub>−μ)</td><td>sampling 도중 같은 mode의 coefficient</td></tr>
        <tr><td>R<sup>2</sup><sub>i</sub>(τ)</td><td>Corr²(q<sub>i</sub>,a<sub>i</sub>(τ))</td><td>initial-mode linear memory</td></tr>
        <tr><td>D<sub>i</sub>(τ)</td><td>1−R<sup>2</sup><sub>i</sub>(τ)</td><td>시점 τ까지 잃은 initial-mode linear memory</td></tr>
        <tr><td>L<sub>i</sub></td><td>D<sub>i</sub>(T)=1−R<sup>2</sup><sub>i,f</sub></td><td>mode별 final decorrelation plateau; 증명할 endpoint 대상</td></tr>
        <tr><td>P<sub>i</sub>(τ)</td><td>D<sub>i</sub>(τ)/L<sub>i</sub></td><td>최종 decorrelation 중 현재까지 누적된 비율. P(0)=0, P(T)=1.</td></tr>
        <tr><td>τ∈[0,T]</td><td>유한한 reverse-sampling progress coordinate</td><td>sampling과 함께 증가한다. Positive-noise transition 범위에서는 −log σ와 같은 방향이다. σ=0에서 발산하는 log 좌표를 endpoint 정의에 사용하지 않는다.</td></tr>
        <tr><td>τ<sub>i</sub><sup>(p)</sup></td><td>inf{τ:P<sub>i</sub>(τ)≥p}</td><td>최종 decorrelation의 p만큼이 누적되는 measured transition crossing</td></tr>
        <tr><td>τ<sub>i</sub></td><td>A2의 i-mode kernel location</td><td>작을수록 더 이른 latent transition. 실험의 τ<sub>i</sub><sup>(p)</sup>는 이 위치의 operational proxy다.</td></tr>
      </tbody>
    </table></div>
    <h3>왜 1−R²가 decorrelation인가</h3>
    <p>각 시점의 coefficient를 initial projection q<sub>i</sub>에 population least squares로 투영하면 항상 다음 직교분해가 존재한다.</p>
    <div class="equation">a<sub>i</sub>(τ)−E[a<sub>i</sub>(τ)] = β<sub>i</sub>(τ){q<sub>i</sub>−E[q<sub>i</sub>]}+η<sub>i</sub>(τ), &nbsp; Cov(q<sub>i</sub>,η<sub>i</sub>)=0.</div>
    <div class="equation">R²<sub>i</sub>(τ)= β²<sub>i</sub>Var(q<sub>i</sub>)/{β²<sub>i</sub>Var(q<sub>i</sub>)+Var(η<sub>i</sub>)},<br>D<sub>i</sub>(τ)=1−R²<sub>i</sub>(τ)=Var(η<sub>i</sub>)/{β²<sub>i</sub>Var(q<sub>i</sub>)+Var(η<sub>i</sub>)}.</div>
    <p>따라서 D는 q<sub>i</sub>로 선형 예측되지 않는 orthogonal innovation의 분산 비율이다. 이것이 이 문서에서 decorrelation의 정의다. 실험에서는 1,024 seeds의 아주 작은 nonmonotone fluctuation을 제거하기 위해 P의 cumulative maximum을 crossing 계산에 사용했다.</p>
    <div class="note"><strong>“빨리”의 정확한 뜻:</strong> 이 문서에서 “decorrelation이 빨리 일어난다”는 transition 위치 τ<sub>i</sub>가 sampling 초반으로 이동한다는 뜻이다. 순간 감소율이 더 크다는 뜻은 아니다.</div>
  </section>

  <section id="timing-model">
    <h2>2. 왜 λ<sub>i</sub>가 transition timing을 이동시킬 것으로 예측하는가</h2>
    <p class="lead">이 절은 순수한 항등식이 아니라 Gaussian/local-linear reference가 주는 model-dependent timing prediction이다. 이후 실험이 이 예측을 실제 EDM trajectory에서 검증한다.</p>
    <p>Class covariance eigenmode i에서 data variance는 λ<sub>i</sub>, noise variance는 σ²이므로 mode signal-to-noise ratio는</p>
    <div class="equation">SNR<sub>i</sub>(σ)=λ<sub>i</sub>/σ².</div>
    <p>서로 다른 mode가 같은 유효 SNR κ에서 data-dependent/nonlinear transition을 시작한다고 가정하면</p>
    <div class="equation">λ<sub>i</sub>/σ²<sub>i,tr</sub>=κ &nbsp;⇒&nbsp; σ<sub>i,tr</sub>=√(λ<sub>i</sub>/κ)<br>⇒ log σ<sub>i,tr</sub>=½log λ<sub>i</sub>−½log κ.</div>
    <p>그러므로 공통 transition curve를 비교할 자연스러운 좌표는</p>
    <div class="equation major">z<sub>i</sub>=log σ−½log λ<sub>i</sub></div>
    <p>이며, λ가 큰 mode는 더 큰 σ에서 같은 SNR에 도달한다. EDM reverse sampling은 σ=80에서 시작해 감소하므로 이는 더 이른 sampling 시점이다. τ=log(σ<sub>T</sub>/σ)를 쓰면 τ<sub>i,tr</sub>=constant−½log λ<sub>i</sub>가 된다.</p>
    <div class="warning"><strong>논리적 한계:</strong> Gaussian denoiser 자체는 선형이므로 이 계산만으로 R² 감소를 만들지는 않는다. 위 식은 nonlinear learned dynamics가 작동하기 시작하는 timing scale을 예측한다. 실제 decorrelation이 이 좌표에서 collapse하는지는 수학적 항등식이 아니라 Section 5의 핵심 실험이다.</div>
  </section>

  <section id="assumptions">
    <h2>3. Timing을 최종 R²에 연결하는 조건부 정리의 가정</h2>
    <p class="lead">아래 세 항목은 수학적 항등식이 아니다. 데이터 분포와 학습된 diffusion dynamics에 의존하므로 실험 검증 대상이다.</p>
    <div class="grid">
      <article class="card assumption">
        <h3><span class="tag">A1 · timing</span> λ가 transition을 앞당긴다</h3>
        <div class="equation">λ<sub>j</sub> &gt; λ<sub>i</sub> &nbsp;⇒&nbsp; τ<sub>j</sub> &lt; τ<sub>i</sub>.<br><small>Smooth family이면 dτ/d log λ = −γ(λ) &lt; 0.</small></div>
        <p>정리에는 이 순서만 필요하다. τ≈A−γlog λ는 이를 표현하는 경험적 근사다.</p>
      </article>
      <article class="card assumption">
        <h3><span class="tag">A2 · separable forcing</span> 공통 kernel과 절대시점 forcing이 분리된다</h3>
        <div class="equation">dH<sub>i</sub>/dτ = ℓ(τ) k(τ−τ<sub>i</sub>),<br>ℓ(τ)≥0, &nbsp; k(s)≥0, &nbsp; ∫k(s)ds=1, &nbsp; ∫s k(s)ds=0.</div>
        <p>ℓ은 단일 trajectory의 score나 denoiser force가 아니라 population loss-odds H의 effective envelope다. 고정 class의 모든 mode가 같은 ℓ과 centered kernel k를 사용하고, λ 또는 mode가 H에 들어가는 유일한 경로는 τ<sub>i</sub>라고 가정한다. 즉 mode별 자유 amplitude나 직접 λ 효과를 허용하지 않는 exclusion restriction이다. 모든 i에 대해 τ<sub>i</sub>+supp(k)⊂(0,T)여서 경계항도 없다.</p>
      </article>
      <article class="card assumption">
        <h3><span class="tag">A3 · ordering</span> 후반 transition일수록 forcing이 약해지지 않는다</h3>
        <div class="equation">ℓ(τ) is nondecreasing on &nbsp;⋃<sub>i</sub>[τ<sub>i</sub>+supp(k)].<br><small>미분 가능하면 ℓ′(τ)≥0.</small></div>
        <p>낮은 σ의 더 늦은 시점에서 일어나는 같은 양의 transition이 더 작은 decorrelation을 만들 수 없다는 가정이다. 전 구간의 denoiser nonlinearity가 단조여야 한다는 뜻은 아니며, transition들이 차지하는 범위에서만 요구된다.</p>
      </article>
      <article class="card">
        <h3><span class="tag identity-tag">수학적 정칙성</span> 실험 가정이 아닌 정의역 조건</h3>
        <p>분산이 유한하고 Var(q<sub>i</sub>)&gt;0이며 regression signal이 0이 아닌 범위를 다룬다. k는 적분 가능하다. 미분형 corollary에는 dominated differentiation이 가능한 매끄러움을 추가한다.</p>
      </article>
    </div>
  </section>

  <section id="proof">
    <h2>4. A1–A3에서 목표 명제를 유도</h2>

    <div class="proof-step"><div class="step-no">1</div><div>
      <h3><span class="tag identity-tag">항등식</span> Initial memory와 orthogonal innovation을 분리한다</h3>
      <p>q<sub>i</sub>에 대한 a<sub>i</sub>(τ)의 population least-squares projection을 쓰면 항상 다음과 같이 직교분해할 수 있다.</p>
      <div class="equation">a<sub>i</sub>(τ)−E[a<sub>i</sub>(τ)] = β<sub>i</sub>(τ)(q<sub>i</sub>−E[q<sub>i</sub>]) + η<sub>i</sub>(τ),<br>Cov(q<sub>i</sub>,η<sub>i</sub>(τ)) = 0.</div>
      <p>그러므로 correlation loss의 odds를 H<sub>i</sub>라고 정의하면 다음 식들은 정확하다.</p>
      <div class="equation">R<sup>2</sup><sub>i</sub>(τ) = β²<sub>i</sub>Var(q<sub>i</sub>) / [β²<sub>i</sub>Var(q<sub>i</sub>)+Var(η<sub>i</sub>)]<br>H<sub>i</sub>(τ) ≡ [1−R²<sub>i</sub>(τ)]/R²<sub>i</sub>(τ) = Var(η<sub>i</sub>)/[β²<sub>i</sub>Var(q<sub>i</sub>)]</div>
      <div class="equation">L<sub>i</sub> = 1−R²<sub>i,f</sub> = H<sub>i,f</sub> / (1+H<sub>i,f</sub>).</div>
      <p>초기에는 a<sub>i</sub>(0)가 q<sub>i</sub>의 상수 이동이므로 R²<sub>i</sub>(0)=1, H<sub>i</sub>(0)=0이다. 따라서 H<sub>i,f</sub>가 작아지면 L<sub>i</sub>도 반드시 작아진다.</p>
    </div></div>

    <div class="proof-step"><div class="step-no">2</div><div>
      <h3><span class="tag">A2 사용</span> Endpoint loss odds를 누적 forcing으로 쓴다</h3>
      <div class="equation">H<sub>i,f</sub> = H<sub>i</sub>(0)+∫<sub>0</sub><sup>T</sup>ℓ(τ)k(τ−τ<sub>i</sub>)dτ<br>= ∫<sub>ℝ</sub>k(s)ℓ(τ<sub>i</sub>+s)ds.</div>
      <p>H<sub>i</sub>(0)=0을 사용했고 두 번째 줄은 s=τ−τ<sub>i</sub> 치환이다. τ<sub>i</sub>+supp(k)⊂(0,T)이므로 이동하는 적분 경계에서 추가항이 생기지 않는다. A2의 exclusion restriction에 의해 mode 차이는 τ<sub>i</sub>로만 들어간다.</p>
    </div></div>

    <div class="proof-step"><div class="step-no">3</div><div>
      <h3><span class="tag">A1·A3 사용</span> 두 discrete modes의 endpoint를 직접 비교한다</h3>
      <p>λ<sub>j</sub>&gt;λ<sub>i</sub>이면 A1에 의해 τ<sub>j</sub>&lt;τ<sub>i</sub>다. ℓ은 nondecreasing이고 k≥0이므로 모든 s에서 더 이른 kernel이 더 크지 않은 forcing을 받는다.</p>
      <div class="equation">H<sub>j,f</sub>−H<sub>i,f</sub><br>= ∫<sub>ℝ</sub>k(s)[ℓ(τ<sub>j</sub>+s)−ℓ(τ<sub>i</sub>+s)]ds &nbsp;≤&nbsp; 0.</div>
      <p>L(H)=H/(1+H)는 strictly increasing이므로 즉시 L<sub>j</sub>≤L<sub>i</sub>를 얻는다. 이 pairwise 증명은 실제 discrete eigenmodes에 미분 가능한 λ-family를 가정하지 않는다.</p>
    </div></div>

    <div class="proof-step"><div class="step-no">4</div><div>
      <h3><span class="tag identity-tag">Smooth corollary</span> 연속 표기로 쓴 같은 부호</h3>
      <p>τ(log λ)와 ℓ이 미분 가능한 경우 γ(λ)=−dτ/dlog λ&gt;0으로 두면 pairwise 결과를 다음 미분식으로 쓸 수 있다.</p>
      <div class="equation major">d(1−R²<sub>i,f</sub>)/d log λ<sub>i</sub><br>= − γ(λ<sub>i</sub>)/[1+H<sub>i,f</sub>]² · ∫<sub>ℝ</sub>k(s)ℓ′(τ<sub>i</sub>+s)ds &nbsp;≤&nbsp; 0.</div>
    </div></div>

    <div class="chain" aria-label="proof dependency chain">
      <div class="node">λ<sub>i</sub> ↑</div><div class="arrow">→</div>
      <div class="node">τ<sub>i</sub> ↓<br><small>A1</small></div><div class="arrow">→</div>
      <div class="node">약한 절대시점 forcing에 kernel 배치<br><small>A2·A3</small></div><div class="arrow">→</div>
      <div class="node">H<sub>i,f</sub> ↓</div><div class="arrow">→</div>
      <div class="node">1−R²<sub>i,f</sub> ↓</div>
    </div>
    <div class="success"><strong>조건부 정리:</strong> A1–A3가 성립하면, 같은 class 안에서 λ<sub>i</sub>가 클수록 transition 위치가 더 작고, 최종 decorrelation loss 1−R²<sub>i,f</sub>는 커지지 않으며(≤), terminal R²는 작아지지 않는다(≥). ℓ이 상수이면 등호가 가능하다. 두 mode 사이에서 k(s)[ℓ(τ<sub>i</sub>+s)−ℓ(τ<sub>j</sub>+s)]&gt;0인 s의 집합이 양의 measure를 가질 때에만 부등호가 엄격하다.</div>

    <h3>왜 timing 사실 하나만으로는 충분하지 않은가</h3>
    <div class="equation">1−R²<sub>i</sub>(τ) = L<sub>i</sub>F(τ−τ<sub>i</sub>)</div>
    <p>이 식에서는 τ<sub>i</sub>와 L<sub>i</sub>를 서로 독립적으로 선택할 수 있다. 따라서 “전환이 이르다”만 알아서는 최종 손실의 순서를 정할 수 없다. A2와 A3가 timing을 endpoint amplitude에 연결하는 바로 그 조건이다.</p>
  </section>

  <section id="assumption-tests">
    <h2>5. Timing 예측과 조건부 정리의 실험 검증</h2>
    <p class="lead">여기서부터 실험 결과를 제시한다. 특히 5.1–5.3은 λ가 decorrelation timing을 이동시킨다는 A1을 직접 검증한다. 위의 pairwise endpoint 증명에는 아래 수치가 사용되지 않았다.</p>

    <h3>5.1 정규화 전 R²에는 timing과 final plateau가 함께 들어 있다</h3>
    <p>정규화 전 curve는 다음처럼 두 성분을 동시에 가진다.</p>
    <div class="equation">R²<sub>i</sub>(τ)=1−L<sub>i</sub>P<sub>i</sub>(τ).</div>
    <p>L<sub>i</sub>=1−R²<sub>i,f</sub>가 mode마다 다르므로, timing P<sub>i</sub>가 정확히 shift 관계를 가져도 absolute R² curve는 하나로 collapse할 필요가 없다. 실제 class-held-out common-curve prediction에서 log σ만 사용한 Q²는 $raw_unaligned_q2였고, 이 값에 이론적 ½log λ shift를 강제하면 Q²가 $raw_aligned_q2로 개선되지 않았다. 최적 coefficient도 $raw_best_shift였다.</p>
    <figure><img src="$raw_r2_image" alt="unnormalized R-squared trajectory and log-SNR alignment"><figcaption>Figure 1. 왼쪽은 정규화 전 R²를 log σ에 그린 것이고 오른쪽은 ½log λ만큼 이동한 것이다. Mode별 final plateau가 다르기 때문에 timing alignment만으로 수직 amplitude 차이가 사라지지 않는다. 이것은 λ가 timing을 제어하지 않는다는 반증이 아니라, timing과 endpoint amplitude를 같은 observable에서 분리하지 않았기 때문이다.</figcaption></figure>

    <h3>5.2 Final plateau를 제거하면 timing이 강하게 collapse</h3>
    <p>각 mode의 최종 감소량 L<sub>i</sub>로 나누어</p>
    <div class="equation major">P<sub>i</sub>(τ)=[1−R²<sub>i</sub>(τ)]/[1−R²<sub>i,f</sub>]</div>
    <p>를 만들면 endpoint amplitude는 제거되고 “최종 decorrelation의 몇 %가 언제 누적되었는가”만 남는다. 이 active transition 구간(P∈[0.05,0.95])을 5-fold class-held-out common curve로 예측한 결과는 다음과 같다.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Timing coordinate</th><th>Class-held-out RMSE</th><th>Q²</th><th>해석</th></tr></thead>
      <tbody>
        <tr><td>log σ</td><td>$progress_unaligned_rmse</td><td>$progress_unaligned_q2</td><td>λ shift 없음</td></tr>
        <tr><td>log σ−½log λ</td><td><strong>$progress_aligned_rmse</strong></td><td><strong>$progress_aligned_q2</strong></td><td>SNR의 사전 예측</td></tr>
        <tr><td>log σ−$progress_best_shift log λ</td><td><strong>$progress_best_rmse</strong></td><td><strong>$progress_best_q2</strong></td><td>데이터에서 선택된 최적 shift</td></tr>
      </tbody>
    </table></div>
    <figure><img src="$progress_image" alt="plateau-normalized decorrelation timing collapse"><figcaption>Figure 2. 왼쪽은 P를 log σ에 그린 결과, 가운데는 이론이 사전에 예측한 ½log λ shift, 오른쪽은 class-held-out RMSE가 최소인 $progress_best_shift log λ shift다. Final plateau를 제거하자 rank별 transition curve가 거의 하나로 collapse한다.</figcaption></figure>
    <div class="success"><strong>핵심 timing 결과:</strong> 이론적 ½ shift만으로 active-transition Q²가 $progress_unaligned_q2→$progress_aligned_q2로 증가하고 RMSE가 $progress_unaligned_rmse→$progress_aligned_rmse로 감소했다. 최적 coefficient $progress_best_shift에서는 Q²=$progress_best_q2, RMSE=$progress_best_rmse였다. 따라서 λ가 final plateau뿐 아니라 decorrelation의 horizontal timing을 실제로 제어한다는 예측이 강하게 지지된다.</div>
    <figure><img src="$collapse_scan_image" alt="class-held-out lambda alignment coefficient scan"><figcaption>Figure 3. 왼쪽의 정규화 전 R²에서는 최적 shift가 0이지만, 오른쪽의 plateau-normalized active transition에서는 최적값이 $progress_best_shift이며 이론적 0.5에 가깝다. 이 대비가 amplitude와 timing을 분리해야 하는 이유를 정량적으로 보여준다.</figcaption></figure>

    <h3>5.3 Transition crossing의 정량 scaling</h3>
    <p>100 classes × top-10 modes × 1,024 paired seeds의 33-state trajectory에서, 자기 최종 손실의 10%, 50%, 90%에 도달하는 fractional-progress crossing을 각각 측정했다. log σ<sub>cross</sub> = b + γ log λ의 γ가 모두 양수였다.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Crossing</th><th>γ</th><th>Class-bootstrap 95% interval</th><th>Fit R²</th><th>같은 rank 내 corr 중앙값</th></tr></thead>
      <tbody>$transition_rows</tbody>
    </table></div>
    <figure><img src="$transition_image" alt="log eigenvalue and transition sigma scaling"><figcaption>Figure 4. 모든 점은 class–mode 하나다. 양의 slope는 큰 λ가 더 높은 σ, 즉 더 이른 reverse-sampling 시점에서 crossing한다는 A1을 지지한다. 정확한 SNR 예측 γ=0.5보다는 관측 γ≈0.42→0.37이 작다.</figcaption></figure>
    <div class="warning"><strong>A1 판정: operational timing ordering과 near-log-SNR collapse가 강하게 지지됨.</strong> Plateau-normalized curve collapse와 1,000개 class–mode crossing이 같은 방향을 보였다. 다만 fractional crossing은 A2의 latent kernel location τ<sub>i</sub>의 proxy이고, γ가 crossing fraction에 따라 0.420→0.366으로 변하므로 exact rigid shift나 γ=1/2까지 성립하는 것은 아니다.</div>

    <h3>5.4 A2 — class-specific absolute H-generation factorization</h3>
    <p>각 class에 별도의 ℓ<sub>c</sub>,k<sub>c</sub>를 허용했다. Timing은 absolute amplitude를 사용하지 않는 H의 50% crossing으로 측정했다. 한 class의 9개 mode로 log(dH/dτ)=log ℓ<sub>c</sub>(τ)+log k<sub>c</sub>(τ−τ<sub>c,i</sub>)를 적합한 뒤, 남은 한 mode의 정규화하지 않은 H trajectory와 H<sub>f</sub>를 예측했다. 이를 100 classes의 top-10 전체에 반복했다.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Mode-held-out model</th><th>Trajectory NRMSE 중앙값</th><th>Endpoint 상대오차 중앙값</th><th>Endpoint corr</th><th>Class 내 corr 중앙값</th></tr></thead>
      <tbody>
        <tr><td>Shifted kernel only</td><td>$h_shift_traj</td><td>$h_shift_endpoint</td><td>$h_shift_corr</td><td>$h_shift_within</td></tr>
        <tr><td>Absolute factorization</td><td><strong>$h_factor_traj</strong></td><td><strong>$h_factor_endpoint</strong></td><td><strong>$h_factor_corr</strong></td><td><strong>$h_factor_within</strong></td></tr>
        <tr><td>Monotone ℓ factorization</td><td>$h_mono_traj</td><td>$h_mono_endpoint</td><td>$h_mono_corr</td><td>$h_mono_within</td></tr>
      </tbody>
    </table></div>
    <figure><img src="$h_factor_image" alt="mode-held-out absolute H factorization validation"><figcaption>Figure 5. 왼쪽은 1,000개 held-out class–mode의 absolute H<sub>f</sub> 예측이다. 가운데와 오른쪽은 trajectory 및 endpoint amplitude error다. Class를 합쳐 하나의 ℓ,k를 강제하지 않았으며, 각 class에서 9 modes→1 mode로 검증했다.</figcaption></figure>
    <div class="warning"><strong>A2 판정: 유용한 근사로 지지되지만 exact factorization은 아님.</strong> Shift-only 대비 trajectory error는 크게 감소하고 class 내부 endpoint 순서도 잘 예측했다. 그러나 endpoint 상대오차가 $h_factor_endpoint 남고, 직접 log λ endpoint control의 오차 $h_direct_endpoint보다 작지 않다. Endpoint amplitude로 oracle 보정하면 trajectory NRMSE가 $h_factor_oracle까지 내려가므로 남은 오차의 주성분은 mode별 amplitude다.</div>

    <h3>5.5 A3 — transition support에서 절대시점 forcing의 순서</h3>
    <p>Amplitude 제약을 두지 않은 factorization에서 ℓ<sub>c</sub>(τ)를 먼저 추정했다. Transition support 안에서 τ와 log ℓ<sub>c</sub>의 Spearman correlation 및 slope를 class별로 계산하고, 별도로 ℓ<sub>c</sub>를 nondecreasing I-spline으로 강제한 모델의 held-out 성능을 비교했다.</p>
    <div class="metric-grid">
      <div class="metric"><strong>$h_force_positive%</strong>positive slope classes</div>
      <div class="metric"><strong>$h_force_rho</strong>median Spearman(τ, log ℓ<sub>c</sub>)</div>
      <div class="metric"><strong>$h_force_full%</strong>fully nondecreasing classes</div>
    </div>
    <figure><img src="$h_forcing_image" alt="class-specific absolute-time forcing ordering"><figcaption>Figure 6. 왼쪽은 각 class의 실제 transition support에서만 표시한 상대 ℓ<sub>c</sub>(τ), 가운데는 unconstrained slope 분포다. 오른쪽에서 monotone-forcing 제약은 unconstrained prediction과 거의 같은 오차를 보인다.</figcaption></figure>
    <div class="success"><strong>A3 판정: fitted factorization 안에서 강하게 지지됨.</strong> Unconstrained slope는 $h_force_positive% classes에서 양수였고 중앙값은 $h_force_slope (class-bootstrap 95% [$h_force_slope_low,$h_force_slope_high])였다. Monotone 제약 후 trajectory NRMSE는 $h_factor_traj→$h_mono_traj로 거의 변하지 않았다.</div>
    <div class="warning"><strong>해석 제한:</strong> ℓ<sub>c</sub>는 factorization 아래에서 식별되는 effective envelope다. A2가 exact하지 않으므로 A3는 독립적인 물리량의 무가정 측정이 아니라, 근사 factorization 내부의 ordering 결과다.</div>

    <h3>5.6 A1+A2+A3의 empirical mediation 판정</h3>
    <p>Class fixed effect를 제거한 log H<sub>f</sub>–log λ slope는 $h_total_slope였다. Factorization prediction을 뺀 residual slope는 $h_residual_slope이고 class-bootstrap 95% interval은 [$h_residual_low,$h_residual_high]로 0을 포함하지 않았다. 설명된 slope 비율은 $h_mediated% (95% [$h_mediated_low%,$h_mediated_high%])였다.</p>
    <figure><img src="$h_mediation_image" alt="total and residual lambda association after factorization"><figcaption>Figure 7. Factorization은 λ–H<sub>f</sub> class 내 slope의 대부분을 설명하지만, residual에도 체계적인 λ 의존성이 남는다.</figcaption></figure>
    <div class="warning"><strong>결론: 완전한 empirical mediation은 기각된다.</strong> 현재 모델은 약 $h_mediated%를 매개하지만 나머지 $h_residual_percent%가 residual direct association으로 남는다. 따라서 “이른 transition이 작은 final loss를 설명하는 주요 경로”는 지지되지만 “그 경로만으로 전부 설명된다”는 주장은 성립하지 않는다. Residual이 0이었더라도 intervention 없는 observational mediation은 완전한 인과 증명과 동일하지 않다.</div>

    <h3>5.7 A2 residual audit — mode별 denoiser 비선형성</h3>
    <p>Exact A2가 금지했던 mode별 amplitude 경로를 직접 검사했다. 각 class·mode·시점에서 mixed-input denoiser와 두 denoiser output의 linear combination 사이의 affine-invariant 국소 오차를</p>
    <div class="equation">z<sub>c,i</sub>(τ)=log{1−Corr²[u<sub>c,i</sub><sup>⊤</sup>D(αx₁+βx₂), u<sub>c,i</sub><sup>⊤</sup>{αD(x₁)+βD(x₂)}]}</div>
    <p>로 정의하고, baseline에 b<sub>c</sub>z<sub>c,i</sub>(τ)를 한 항만 추가했다. Target mode는 적합에서 제외했다. 더 엄격한 주 분석에서는 H를 계산하는 512 seeds와 z를 계산하는 512 seeds를 완전히 분리하고 두 방향으로 교차시켰다. 따라서 같은 seed의 유한표본 오차가 결과를 만들 수 없다.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Disjoint-seed mode-held-out model</th><th>Trajectory NRMSE</th><th>Endpoint 상대오차</th><th>Residual slope</th><th>전체 slope 설명률</th></tr></thead>
      <tbody>
        <tr><td>Timing factorization</td><td>$dn_base_traj</td><td>$dn_base_endpoint</td><td>$dn_base_slope</td><td>$dn_base_total%</td></tr>
        <tr><td>+ local affine nonlinearity</td><td><strong>$dn_aug_traj</strong></td><td><strong>$dn_aug_endpoint</strong></td><td><strong>$dn_aug_slope</strong></td><td><strong>$dn_aug_total%</strong></td></tr>
      </tbody>
    </table></div>
    <figure><img src="$dn_mediation_image" alt="disjoint-sample denoiser nonlinearity residual mediation"><figcaption>Figure 8. 위: timing factorization 전후가 아니라, baseline residual과 local denoiser nonlinearity를 추가한 뒤의 residual을 비교한다. 아래 왼쪽은 disjoint-seed held-out prediction, 아래 오른쪽은 descriptive slope decomposition이다.</figcaption></figure>
    <div class="success"><strong>판정: 사용자가 지적한 denoiser linearity 차이는 이전 residual의 대부분을 설명한다.</strong> Disjoint-seed 분석에서 기존 residual의 $dn_previous_explained% (class-bootstrap 95% [$dn_previous_low%,$dn_previous_high%])가 추가로 설명되었다. Endpoint 상대오차는 $dn_base_endpoint→$dn_aug_endpoint, trajectory NRMSE는 $dn_base_traj→$dn_aug_traj로 감소했다. 모든 $dn_fit_count개의 held-out fit에서 더 큰 국소 비선형 오차가 더 큰 H-generation과 연결되는 coefficient가 양수였다.</div>
    <div class="note"><strong>효과는 실제로 초반부에 집중된다.</strong> EDM interval 전반부(step 0–15, σ≈80→2.90)의 지표만 넣어도 endpoint error는 $dn_base_endpoint→$dn_early_endpoint, trajectory NRMSE는 $dn_base_traj→$dn_early_traj로 개선되었고 두 class-bootstrap 차이 interval이 모두 0보다 작았다. 후반부만 넣은 값은 각각 $dn_late_endpoint와 $dn_late_traj였으며 baseline 대비 차이 interval이 모두 0을 포함했다. 따라서 첨부 heatmap의 초반 rankwise linearity 차이가 단순 시각적 패턴을 넘어 실제 추가 예측 정보를 가진다.</div>
    <div class="note"><strong>단순 λ proxy만 넣은 결과와의 구분:</strong> log λ를 rate model에 직접 넣으면 residual slope를 기계적으로 거의 0으로 만들 수 있지만 endpoint 오차는 $dn_lambda_endpoint였다. 실제 시점별 denoiser 비선형성은 이보다 낮은 $dn_aug_endpoint를 달성했다. 시점 순서를 뒤집은 control의 trajectory NRMSE는 $dn_reverse_traj였고, 올바른 시점별 지표의 $dn_aug_traj보다 나빴다. 즉 rank 표지 하나뿐 아니라 비선형성의 시간 배치에도 예측 정보가 있다.</div>
    <div class="warning"><strong>그러나 이전의 “20%” 전부는 아니다.</strong> Augmented residual slope는 $dn_aug_slope이고 95% interval [$dn_aug_low,$dn_aug_high]가 여전히 0을 포함하지 않는다. 전체 λ–H<sub>f</sub> slope 중 약 $dn_remaining_total%가 남으므로 complete empirical mediation과 causal mediation은 여전히 성립하지 않는다. 이 분해는 관측적·예측적 mediation이며 denoiser linearity를 개입해 바꾼 실험은 아니다.</div>
  </section>

  <section id="outcome">
    <h2>6. 정리가 예측하는 endpoint 방향의 기존 검산 — 증명에는 미사용</h2>
    <p>독립적인 0–9,999 seeds, $endpoint_classes classes, top-$endpoint_topk modes에서 1−R²<sub>i,f</sub>를 직접 계산했다. 모든 $endpoint_classes classes에서 log λ에 대한 손실 slope가 음수였고, class별 선형 fit R²의 중앙값은 $endpoint_fit_r2였다.</p>
    <figure><img src="$endpoint_loss_image" alt="final decorrelation loss versus eigenvalue"><figcaption>Figure 9. 옅은 선은 class별 top-50 mode, 굵은 선과 band는 전체 quantile-bin 중앙값과 IQR이다. 큰 λ에서 최종 손실이 작다는 정리의 예측 방향과 일치한다. 이 endpoint 관찰 자체는 매개 경로의 증거로 재사용하지 않는다.</figcaption></figure>
    <div class="table-wrap"><table>
      <thead><tr><th>Rank</th><th>평균 λ</th><th>평균 1−R²<sub>i,f</sub></th></tr></thead>
      <tbody>$rank_loss_rows</tbody>
    </table></div>
    <div class="note"><strong>해석 범위:</strong> A1과 endpoint 방향이 동시에 관측됐다는 사실은 조건부 정리와 일치한다. A2·A3 후처리 분석은 주요 mediation 경로를 지지했지만, residual λ association 때문에 완전한 mediation은 성립하지 않았다.</div>
  </section>

  <section id="extra">
    <h2>7. 증명에 사용되지 않은 부가 관찰</h2>
    <p class="lead">아래 결과들은 이미 수행했거나 논의한 내용이지만 A1–A3 정리의 전제도, 증명 단계도 아니다.</p>

    <details>
      <summary>Power-law covariance spectrum — 측정 완료, 증명과 무관</summary>
      <div><p>ImageNet class covariance에서 λ<sub>i</sub>≈Ki<sup>−α</sup>의 class별 log-log fit R² 중앙값은 $spectrum_fit_r2, α 중앙값은 $spectrum_alpha였다. 이 성질은 rank가 log λ의 proxy처럼 보이는 이유를 설명할 뿐이다.</p><p><strong>중요:</strong> 이 근사는 자연 영상과 현재 feature geometry에 의존한다. 임의의 multivariate Gaussian toy dataset에서는 eigenvalue spectrum을 자유롭게 정할 수 있으며 power law가 필요 없다. 본 증명은 rank나 λ≈Ki<sup>−α</sup>를 어느 단계에서도 사용하지 않는다.</p></div>
    </details>

    <details>
      <summary>ℓ(τ)의 log-time affine 근사 — 선택적 설명, 아직 미측정</summary>
      <div><p>추가로 ℓ(τ)≈a+bτ라고 가정하면 H<sub>i,f</sub>가 log λ<sub>i</sub>에 affine해지고, 제한된 범위에서 1−R²<sub>i,f</sub>도 log λ와 거의 선형으로 보일 수 있다. 이 가정은 단조 방향을 증명하는 데 필요하지 않다.</p><div class="missing-box"><strong>필요한 선택 실험:</strong> A2에서 분리한 ℓ(τ)에 affine model과 spline model을 class-held-out으로 비교한다.<br>Affine-vs-spline ΔRMSE: <strong>— (미실시)</strong></div></div>
    </details>

    <details>
      <summary>Class linearity scale σ<sub>L,c</sub> — 측정 완료, 본 증명과 무관</summary>
      <div><p>독립 denoiser-additivity 실험에서 측정한 σ<sub>L,c</sub>를 이용해 λ<sub>c,i</sub>/σ²<sub>L,c</sub>로 class 차이를 보정하면 endpoint R² prediction의 class-held-out RMSE가 $scale_reduction% 감소하고 Q²는 $scale_q2였다. 이는 class별 intercept/scale 차이를 설명하는 별도 결과다.</p><p>본 정리는 하나의 class 안에서 mode timing과 최종 손실의 순서를 다루므로 이 ratio를 사용하지 않는다.</p></div>
    </details>

    <details>
      <summary>q<sub>i</sub> 직접 측정과 기존 affine prediction — 정의 검증, mechanism 증명과 무관</summary>
      <div><p>R²(q<sub>i</sub>,a<sub>i,f</sub>)와 기존 affine coefficient를 사용한 R²의 최대 절대차는 $r2_definition_difference였다. Affine predictor가 q<sub>i</sub>의 비상수 affine transform이므로 correlation 제곱이 보존된다는 항등식과 일치한다.</p></div>
    </details>
  </section>

  <section id="verdict">
    <h2>8. 최종 판정: 무엇이 유도되었고 무엇이 남았는가</h2>
    <div class="table-wrap"><table class="status-table">
      <thead><tr><th>항목</th><th>상태</th><th>정확한 의미</th></tr></thead>
      <tbody>
        <tr><td>수학적 부호 정리</td><td><span class="pill proved">완료</span></td><td>A1–A3 아래 λ<sub>j</sub>&gt;λ<sub>i</sub> ⇒ 1−R²<sub>j,f</sub>≤1−R²<sub>i,f</sub>를 pairwise하게 유도했다.</td></tr>
        <tr><td>A1 timing ordering</td><td><span class="pill proved">강한 관측 지지</span></td><td>Plateau 제거 후 active-transition Q²가 $progress_unaligned_q2→$progress_aligned_q2로 증가했고 best shift $progress_best_shift에서는 $progress_best_q2였다. 100×10 crossing에서도 γ&gt;0이다.</td></tr>
        <tr><td>A2 separable forcing</td><td><span class="pill partial">근사적으로 지지</span></td><td>Mode-held-out absolute trajectory NRMSE $h_factor_traj, endpoint 상대오차 $h_factor_endpoint. Residual amplitude가 남는다.</td></tr>
        <tr><td>A3 forcing ordering</td><td><span class="pill proved">조건부 지지</span></td><td>Fitted factorization에서 $h_force_positive% classes의 forcing slope가 양수이고 monotone 제약의 예측 손실이 거의 없다.</td></tr>
        <tr><td>Mode별 denoiser 비선형성</td><td><span class="pill proved">추가 경로 지지</span></td><td>Disjoint-seed, mode-held-out 분석에서 기존 residual의 $dn_previous_explained%를 설명하고 trajectory NRMSE를 $dn_base_traj→$dn_aug_traj로 낮춘다.</td></tr>
        <tr><td>예측 endpoint 방향</td><td><span class="pill proved">정합성 관찰</span></td><td>$endpoint_classes/$endpoint_classes classes에서 λ 증가에 따라 final loss slope가 음수지만 매개 경로의 증거로 재사용하지 않는다.</td></tr>
        <tr><td>완전한 empirical mediation</td><td><span class="pill missing">기각</span></td><td>Denoiser 비선형성을 추가한 뒤에도 residual slope $dn_aug_slope의 95% interval이 0을 포함하지 않는다.</td></tr>
      </tbody>
    </table></div>
    <div class="success"><strong>현재 가능한 가장 강한 결론:</strong> Class-specific absolute factorization은 held-out mode의 H trajectory와 endpoint 순서를 잘 예측하며, 그 안에서 후반 forcing이 강해진다는 ordering도 지지된다. 따라서 “이른 transition이 작은 final loss로 이어지는 주요 경로”에는 강한 empirical evidence가 있다.</div>
    <div class="warning"><strong>남는 한계:</strong> Timing factorization은 전체 λ–H<sub>f</sub> slope의 약 $h_mediated%를 설명했고, mode별 denoiser 비선형성을 추가하면 disjoint-seed 기준 $dn_aug_total%까지 증가했다. 그래도 residual slope가 유의하게 남으므로 exact A2와 완전한 empirical mediation은 기각된다. Timing이나 denoiser linearity에 대한 intervention이 없으므로 완전한 causal mediation도 아니다.</div>
  </section>

  <section id="repro">
    <h2>9. 사용한 기존 실험과 재현 위치</h2>
    <div class="table-wrap"><table>
      <thead><tr><th>용도</th><th>범위</th><th>위치</th></tr></thead>
      <tbody>
        <tr><td>A1 timing 및 A2·A3 absolute H 분석</td><td>$step_classes classes · top-$step_topk · $step_seeds seeds · $step_states states</td><td><code>$step_root</code><br><code>$h_root</code></td></tr>
        <tr><td>Mode별 denoiser 비선형성 residual audit</td><td>100 classes · top-10 · 512/512 disjoint-seed two-way cross-fit</td><td><code>$dn_root</code></td></tr>
        <tr><td>Endpoint 방향 검산</td><td>$endpoint_classes classes · top-$endpoint_topk · seeds 0–9,999</td><td><code>$endpoint_root</code></td></tr>
        <tr><td>부가 class-scale 관찰</td><td>독립 additivity scale + endpoint held-out prediction</td><td><code>$scale_root</code></td></tr>
      </tbody>
    </table></div>
    <p>Timing 분석: <code>$timing_script</code><br>Absolute H 분석: <code>$h_script</code><br>Denoiser residual 분석: <code>$dn_script</code><br>이 보고서 생성: <code>$report_script</code><br>Machine-readable timing summary: <code>$step_summary_path</code><br>Machine-readable H summary: <code>$h_summary_path</code><br>Machine-readable denoiser residual summary: <code>$dn_summary_path</code></p>
    <p class="small">새 trajectory 생성 없이 기존 100-class cache를 class별로 후처리했다. 아홉 figure는 HTML 안에 포함되어 있다.</p>
  </section>

  <footer>Focused conditional-proof report · generated 2026-09-02</footer>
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
    dn_root = args.denoiser_residual_root.resolve()
    output = args.output.resolve()

    step_summary_path = step_root / "summary.json"
    scale_summary_path = scale_root / "summary.json"
    h_summary_path = h_root / "summary.json"
    dn_summary_path = dn_root / "summary.json"
    if not step_summary_path.is_file():
        raise FileNotFoundError(step_summary_path)
    if not scale_summary_path.is_file():
        raise FileNotFoundError(scale_summary_path)
    if not h_summary_path.is_file():
        raise FileNotFoundError(h_summary_path)
    if not dn_summary_path.is_file():
        raise FileNotFoundError(dn_summary_path)

    step_summary = json.loads(step_summary_path.read_text())
    scale_summary = json.loads(scale_summary_path.read_text())
    h_summary = json.loads(h_summary_path.read_text())
    dn_summary = json.loads(dn_summary_path.read_text())
    endpoint = load_endpoint(endpoint_root)

    endpoint_figure = step_root / "figures" / "final_loss_vs_lambda.png"
    make_endpoint_loss_figure(endpoint, endpoint_figure)

    collapse = step_summary["class_held_out_curve_cv"]
    progress = collapse["progress_active"]
    unnormalized = collapse["raw_r2_all"]
    scale_model = scale_summary["endpoint_primary"]["models"]["ratio_linear"]
    h_models = h_summary["absolute_factorization"]["models"]
    h_mediation = h_summary["absolute_factorization"]["mediation"]
    h_forcing = h_summary["forcing_ordering"]
    dn_crossfit = dn_summary["disjoint_crossfit"]
    dn_models = dn_crossfit["models"]
    dn_mediation = dn_crossfit["mediation"]
    dn_bootstrap = dn_crossfit["class_bootstrap"]
    dataset = step_summary["dataset"]

    substitutions = {
        "transition_rows": transition_rows(step_summary),
        "transition_image": image_data_uri(
            step_root / "figures" / "transition_scaling.png"
        ),
        "raw_r2_image": image_data_uri(
            step_root / "figures" / "r2_curve_collapse.png"
        ),
        "progress_image": image_data_uri(
            step_root / "figures" / "decorrelation_progress_collapse.png"
        ),
        "collapse_scan_image": image_data_uri(
            step_root / "figures" / "collapse_coefficient_scan.png"
        ),
        "raw_unaligned_q2": f"{unnormalized['raw_log_sigma']['q2']:.4f}",
        "raw_aligned_q2": f"{unnormalized['actual_half_log_snr']['q2']:.4f}",
        "raw_best_shift": f"{unnormalized['best_actual_shift']['coefficient']:.3f}",
        "progress_unaligned_q2": f"{progress['raw_log_sigma']['q2']:.4f}",
        "progress_unaligned_rmse": f"{progress['raw_log_sigma']['rmse']:.4f}",
        "progress_aligned_rmse": f"{progress['actual_half_log_snr']['rmse']:.4f}",
        "progress_aligned_q2": f"{progress['actual_half_log_snr']['q2']:.4f}",
        "progress_best_shift": f"{progress['best_actual_shift']['coefficient']:.3f}",
        "progress_best_rmse": f"{progress['best_actual_shift']['rmse']:.4f}",
        "progress_best_q2": f"{progress['best_actual_shift']['q2']:.4f}",
        "h_factor_image": image_data_uri(
            h_root / "figures" / "absolute_h_factorization_validation.png"
        ),
        "h_forcing_image": image_data_uri(
            h_root / "figures" / "forcing_ordering_validation.png"
        ),
        "h_mediation_image": image_data_uri(
            h_root / "figures" / "mediation_residual.png"
        ),
        "dn_mediation_image": image_data_uri(
            dn_root / "figures" / "denoiser_residual_mediation.png"
        ),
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
        "h_direct_endpoint": f"{h_summary['absolute_factorization']['direct_endpoint_control']['endpoint_relative_error_median']:.3f}",
        "h_force_positive": f"{100.0 * h_forcing['positive_slope_fraction']:.1f}",
        "h_force_full": f"{100.0 * h_forcing['fully_nondecreasing_fraction']:.1f}",
        "h_force_rho": f"{h_forcing['spearman_median']:.3f}",
        "h_force_slope": f"{h_forcing['slope_median']:.3f}",
        "h_force_slope_low": f"{h_forcing['slope_median_bootstrap_p025']:.3f}",
        "h_force_slope_high": f"{h_forcing['slope_median_bootstrap_p975']:.3f}",
        "h_total_slope": f"{h_mediation['total_fixed_effect_slope']:.3f}",
        "h_residual_slope": f"{h_mediation['residual_fixed_effect_slope']:.3f}",
        "h_residual_low": f"{h_mediation['class_bootstrap']['residual_slope_p025']:.3f}",
        "h_residual_high": f"{h_mediation['class_bootstrap']['residual_slope_p975']:.3f}",
        "h_mediated": f"{100.0 * h_mediation['mediated_fraction']:.1f}",
        "h_mediated_low": f"{100.0 * h_mediation['class_bootstrap']['mediated_fraction_p025']:.1f}",
        "h_mediated_high": f"{100.0 * h_mediation['class_bootstrap']['mediated_fraction_p975']:.1f}",
        "h_residual_percent": f"{100.0 * (1.0 - h_mediation['mediated_fraction']):.1f}",
        "dn_base_traj": f"{dn_models['baseline']['trajectory_nrmse_median']:.3f}",
        "dn_base_endpoint": f"{dn_models['baseline']['endpoint_relative_error_median']:.3f}",
        "dn_base_slope": f"{dn_mediation['baseline_residual_slope']:.3f}",
        "dn_base_total": f"{100.0 * dn_mediation['baseline_total_explained_fraction']:.1f}",
        "dn_aug_traj": f"{dn_models['affine_error']['trajectory_nrmse_median']:.3f}",
        "dn_aug_endpoint": f"{dn_models['affine_error']['endpoint_relative_error_median']:.3f}",
        "dn_aug_slope": f"{dn_mediation['augmented_residual_slope']:.3f}",
        "dn_aug_low": f"{dn_bootstrap['augmented_residual_p025']:.3f}",
        "dn_aug_high": f"{dn_bootstrap['augmented_residual_p975']:.3f}",
        "dn_aug_total": f"{100.0 * dn_mediation['augmented_total_explained_fraction']:.1f}",
        "dn_remaining_total": f"{100.0 * (1.0 - dn_mediation['augmented_total_explained_fraction']):.1f}",
        "dn_previous_explained": f"{100.0 * dn_mediation['fraction_of_previous_residual_explained']:.1f}",
        "dn_previous_low": f"{100.0 * dn_bootstrap['previous_residual_explained_p025']:.1f}",
        "dn_previous_high": f"{100.0 * dn_bootstrap['previous_residual_explained_p975']:.1f}",
        "dn_fit_count": (
            2
            * int(dn_summary["design"]["classes"])
            * int(dn_summary["design"]["modes_per_class"])
        ),
        "dn_early_endpoint": f"{dn_models['affine_early_half']['endpoint_relative_error_median']:.3f}",
        "dn_early_traj": f"{dn_models['affine_early_half']['trajectory_nrmse_median']:.3f}",
        "dn_late_endpoint": f"{dn_models['affine_late_half']['endpoint_relative_error_median']:.3f}",
        "dn_late_traj": f"{dn_models['affine_late_half']['trajectory_nrmse_median']:.3f}",
        "dn_lambda_endpoint": f"{dn_models['log_lambda']['endpoint_relative_error_median']:.3f}",
        "dn_reverse_traj": f"{dn_models['affine_time_reversed']['trajectory_nrmse_median']:.3f}",
        "endpoint_loss_image": image_data_uri(endpoint_figure),
        "endpoint_classes": endpoint["class_count"],
        "endpoint_topk": endpoint["top_k"],
        "endpoint_fit_r2": f"{endpoint['median_log_fit_r2']:.4f}",
        "rank_loss_rows": rank_loss_rows(step_summary),
        "spectrum_fit_r2": f"{endpoint['spectrum_fit_r2_median']:.4f}",
        "spectrum_alpha": f"{endpoint['spectrum_alpha_median']:.3f}",
        "scale_reduction": f"{scale_model['rmse_reduction_vs_log_lambda_percent']:.2f}",
        "scale_q2": f"{scale_model['q2']:.4f}",
        "r2_definition_difference": f"{endpoint['max_r2_definition_difference']:.3e}",
        "step_classes": dataset["class_count"],
        "step_topk": dataset["top_k"],
        "step_seeds": dataset["seed_count"],
        "step_states": dataset["state_count"],
        "step_root": str(step_root),
        "endpoint_root": str(endpoint_root),
        "scale_root": str(scale_root),
        "h_root": str(h_root),
        "dn_root": str(dn_root),
        "timing_script": str(SCRIPT_DIR / "analyze_logsnr_collapse.py"),
        "h_script": str(SCRIPT_DIR / "analyze_absolute_h_factorization.py"),
        "dn_script": str(SCRIPT_DIR / "analyze_denoiser_residual_mediation.py"),
        "report_script": str(Path('/path/to/workspace/Linear_CFG/edm/linearity_analysis/results_paper/scripts/source_snapshot/build_causal_report.py')),
        "step_summary_path": str(step_summary_path),
        "h_summary_path": str(h_summary_path),
        "dn_summary_path": str(dn_summary_path),
    }
    html = REPORT.substitute(substitutions)

    forbidden = ("raw R²", "raw R^2", "Raw R²", "Raw R^2")
    if any(term in html for term in forbidden):
        raise AssertionError("the focused report must not use ambiguous raw-R2 terminology")
    expected_order = (
        'id="definitions"',
        'id="timing-model"',
        'id="assumptions"',
        'id="proof"',
        'id="assumption-tests"',
        'id="outcome"',
        'id="extra"',
        'id="verdict"',
        'id="repro"',
    )
    positions = [html.index(marker) for marker in expected_order]
    if positions != sorted(positions):
        raise AssertionError("report sections are out of order")
    if html.count("data:image/png;base64") != 9:
        raise AssertionError("expected exactly nine embedded evidence figures")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    print(f"[report] {output}")
    print(f"[size] {output.stat().st_size / (1024 ** 2):.2f} MiB")


if __name__ == "__main__":
    main()
