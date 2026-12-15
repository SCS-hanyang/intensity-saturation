#!/usr/bin/env python
"""
compute_class_stats_edm2.py

EDM2 latent diffusion (edm2-img512-s-2147483-0.070.pkl) 로 클래스별 샘플을 생성하고,
기존 EDM v1 픽셀 스크립트와 "동일한 포맷" 으로 mean.pt / covariance.pt 를 계산/저장한다.

[핵심: 어떤 공간에서 통계를 계산하는가]
    EDM2 sampler 의 출력 x_next 는 *정규화된 final latent* (diffusion 이 실제로 작동하는 공간)
    이다. encoder.decode() 를 거쳐야 비로소 픽셀이 된다. 본 스크립트는 디코딩하지 않고
    이 latent 에서 바로 mean / covariance 를 계산한다. CFG / CPC / PCA 분석이 일어나는 공간과
    일치시키기 위함이다.
        - final latent 정규화 규약 (EDM2 StabilityVAEEncoder): final_mean=0, final_std=0.5,
          per-channel raw_mean/raw_std 로 스케일된 4채널 latent.
        - d = img_channels * img_resolution^2 = 4 * 64 * 64 = 16384  (픽셀 12288 과 다름)

[EDM v1 대비 바뀐 점]
    1) net.round_sigma / net.sigma_min / net.sigma_max 가 EDM2 Precond 에는 *없다*.
       sampler 인자 sigma_min=0.002, sigma_max=80 만 사용한다.
    2) EDM2 기본 sampler = deterministic Heun, num_steps=32, S_churn=0.
    3) fp16 은 net.use_fp16 경로 (cuda 에서 fp16 연산, 출력 D_x 는 항상 fp32).
    4) 모델 로딩: data = pickle.load(f); net = data['ema'].
       img512 latent 모델은 data['encoder'] 에 VAE 가 동봉돼 있다 (디코딩 시각화용).

[저장 포맷 — 기존과 100% 동일]
    mean.pt        : torch.float32, cpu, shape (d,)              # d = 4*64*64, 정규화 latent 공간
    covariance.pt  : tuple(U, S, Vh), 모두 float32/cpu
                     C = U @ diag(S) @ Vh,  S 내림차순 비음수, U 열이 PC 방향

실행 (edm2 레포 루트에서, dnnlib/torch_utils/training 이 PYTHONPATH 에 잡히는 위치):
    # 셀프테스트 (클러스터/모델 불필요, CPU 에서 즉시 검증)
    python compute_class_stats_edm2.py --self-test

    # 핵심 분석 클래스만 직접 지정해서 계산
    python compute_class_stats_edm2.py --classes 207 947 504 817 --num-images 50000 --steps 32

    # 50k 생성 시간 추정 (1배치만)
    python compute_class_stats_edm2.py --classes 207 --benchmark --steps 32
"""

import argparse
import math
import os
import pickle
import random
import time

import numpy as np
import torch

try:
    import dnnlib  # EDM2 레포의 dnnlib (셀프테스트에는 불필요)
except Exception:
    dnnlib = None


# 기존 픽셀 캐시가 이미 있던 10개 클래스. (latent 캐시는 새로 만드는 것이므로
# 이 EXCLUDE 는 latent 작업에서 의미가 다르다. 핵심 분석 클래스 207/947/504/817 이
# 여기 들어있으니, latent 재현에는 --classes 로 직접 지정하는 것을 권장한다.)
EXCLUDE = {0, 31, 64, 207, 430, 483, 504, 817, 933, 947}

_DTYPE_MAP = {"float64": torch.float64, "float32": torch.float32, "bf16": torch.bfloat16}


# ---------------------------------------------------------------------------
# 후보 클래스 선택 (--classes 미지정 시 fallback). 0~999 에서 EXCLUDE 제외, stratified.
# ---------------------------------------------------------------------------
def select_candidates(num_total=1000, num_select=90, exclude=EXCLUDE, seed=0):
    rng = random.Random(seed)
    pool = [i for i in range(num_total) if i not in exclude]
    bins = np.array_split(np.array(pool), num_select)
    selected = []
    for b in bins:
        b = b.tolist()
        if len(b) == 0:
            continue
        selected.append(int(rng.choice(b)))
    return sorted(selected)


# ---------------------------------------------------------------------------
# EDM2 deterministic Heun sampler (latent 공간 조건부 생성).
#   - net.round_sigma / net.sigma_min/max 미사용 (EDM2 Precond 에 없음).
#   - S_churn=0 이면 churn 없음 (완전 재현 가능, generator 만으로 결정).
# ---------------------------------------------------------------------------
@torch.no_grad()
def edm2_sample_batch(
    net, batch_size, class_idx, device,
    num_steps=32, sigma_min=0.002, sigma_max=80.0, rho=7.0,
    S_churn=0.0, S_min=0.0, S_max=float("inf"), S_noise=1.0,
    generator=None, compute_dtype=torch.float32, use_fp16=True,
):
    # 초기 노이즈: latent shape [B, 4, 64, 64] (net 속성에서 자동 결정)
    latents = torch.randn(
        [batch_size, net.img_channels, net.img_resolution, net.img_resolution],
        device=device, generator=generator,
    )

    # class one-hot 고정 (label_dim==0 이면 unconditional)
    class_labels = None
    if getattr(net, "label_dim", 0) > 0:
        class_labels = torch.zeros([batch_size, net.label_dim], device=device)
        class_labels[:, class_idx] = 1

    # 스케줄 (float64 로 정확히 계산). EDM2 는 round_sigma / net.sigma_min/max 없음.
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (sigma_max ** (1 / rho) + step_indices / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])  # t_N = 0

    # EDM2 Precond 내장 fp16 경로 토글 (cuda 에서만 의미, 출력 D_x 는 fp32)
    prev_use_fp16 = getattr(net, "use_fp16", False)
    if hasattr(net, "use_fp16"):
        net.use_fp16 = bool(use_fp16 and device.type == "cuda")

    def denoise(x, t):
        return net(x, t, class_labels).to(compute_dtype)

    x_next = latents.to(compute_dtype) * t_steps[0].to(compute_dtype)
    try:
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next

            # 일시적 noise 증가 (deterministic 기본: S_churn=0 -> skip)
            if S_churn > 0 and (S_min <= float(t_cur) <= S_max):
                gamma = min(S_churn / num_steps, math.sqrt(2) - 1)
                t_hat = t_cur + gamma * t_cur
                x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt().to(compute_dtype) \
                    * S_noise * torch.randn_like(x_cur)
            else:
                t_hat = t_cur
                x_hat = x_cur

            # Euler step
            d_cur = (x_hat - denoise(x_hat, t_hat)) / t_hat.to(compute_dtype)
            x_next = x_hat + (t_next - t_hat).to(compute_dtype) * d_cur

            # 2nd order correction
            if i < num_steps - 1:
                d_prime = (x_next - denoise(x_next, t_next)) / t_next.to(compute_dtype)
                x_next = x_hat + (t_next - t_hat).to(compute_dtype) * (0.5 * d_cur + 0.5 * d_prime)
    finally:
        if hasattr(net, "use_fp16"):
            net.use_fp16 = prev_use_fp16

    # 정규화된 final latent 공간 그대로 반환 (decode/clip 안 함)
    return x_next  # [B, C, H, W], compute_dtype


# ---------------------------------------------------------------------------
# 한 클래스에 대한 mean / covariance 계산 + 저장 (스트리밍 모멘트, 메모리 N 비의존)
# ---------------------------------------------------------------------------
def compute_one_class(net, class_idx, args, device, subdir=None, seed_tag=None) :
    sub = subdir if subdir is not None else f"class_{class_idx}"
    out_dir = os.path.join(args.out_root, f"class_{class_idx}")
    mean_path = os.path.join(out_dir, "mean.pt")
    cov_path = os.path.join(out_dir, "covariance.pt")

    if os.path.exists(mean_path) and os.path.exists(cov_path):
        print(f"[skip] class_{class_idx} already has mean.pt & covariance.pt")
        return

    os.makedirs(out_dir, exist_ok=True)

    d = net.img_channels * net.img_resolution * net.img_resolution  # 4*64*64 = 16384
    # 스트리밍 1/2차 모멘트 누적기 (float64). d=16384 -> sum_xx 는 16384^2*8 ~= 2.1 GB.
    sum_x = torch.zeros(d, dtype=torch.float64, device=device)
    sum_xx = torch.zeros(d, d, dtype=torch.float64, device=device)
    n_done = 0

    gen = torch.Generator(device=device)
    st = class_idx if seed_tag is None else seed_tag
    gen.manual_seed(args.seed * 100003 + st)

    print(f"\n[class_{class_idx}] generating {args.num_images} latents "
          f"| steps={args.steps} | S_churn={args.s_churn} | batch={args.batch} "
          f"| d={d} | device={device}")

    t_start = time.time()
    while n_done < args.num_images:
        b = min(args.batch, args.num_images - n_done)
        tb = time.time()

        gen_class = 0 if class_idx is None else class_idx

        x = edm2_sample_batch(
            net, b, class_idx, device,
            num_steps=args.steps, sigma_min=args.sigma_min, sigma_max=args.sigma_max,
            rho=args.rho, S_churn=args.s_churn, S_min=args.s_min,
            S_max=args.s_max, S_noise=args.s_noise, generator=gen,
            compute_dtype=_DTYPE_MAP[args.precision], use_fp16=args.fp16,
        )
        # 모멘트 누적은 항상 float64
        x = x.reshape(b, d).to(torch.float64)
        sum_x += x.sum(dim=0)
        sum_xx += x.t() @ x
        n_done += b

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - tb
        ips = b / dt
        nfe = (2 * args.steps - 1)
        eta = (args.num_images - n_done) / max(ips, 1e-9)
        print(f"    {n_done:>6d}/{args.num_images} | {dt:6.2f}s/batch "
              f"| {ips:7.1f} img/s | ~{ips*nfe:9.0f} NFE/s | ETA {eta/60:6.1f} min")

    total_gen = time.time() - t_start

    # ---- mean / covariance (population: 1/N) ----
    mean = sum_x / n_done
    cov = sum_xx / n_done - torch.outer(mean, mean)
    cov = 0.5 * (cov + cov.t())  # 수치 대칭화

    print(f"[class_{class_idx}] generation done in {total_gen/60:.1f} min. running SVD (d={d}) ...")
    t_svd = time.time()
    cov_for_svd = cov.cpu() if getattr(args, "svd_cpu", False) else cov
    U, S, Vh = torch.linalg.svd(cov_for_svd)  # float64 SVD
    print(f"[class_{class_idx}] SVD done in {time.time()-t_svd:.1f}s")

    # 기존 포맷에 맞춰 float32 / cpu 저장
    mean_cpu = mean.to(torch.float32).cpu().contiguous()
    cov_tuple = (
        U.to(torch.float32).cpu().contiguous(),
        S.to(torch.float32).cpu().contiguous(),
        Vh.to(torch.float32).cpu().contiguous(),
    )

    torch.save(mean_cpu, mean_path)
    torch.save(cov_tuple, cov_path)

    print(f"[class_{class_idx}] saved:")
    print(f"    {mean_path}  shape={tuple(mean_cpu.shape)} dtype={mean_cpu.dtype}")
    print(f"    {cov_path}   U{tuple(cov_tuple[0].shape)} "
          f"S{tuple(cov_tuple[1].shape)} Vh{tuple(cov_tuple[2].shape)}")
    print(f"    S[:5] = {[round(v,4) for v in cov_tuple[1][:5].tolist()]}")
    print(f"[class_{class_idx}] WALL TIME (gen+svd+save) = {(time.time()-t_start)/60:.1f} min")


# ---------------------------------------------------------------------------
# 벤치마크: 측정용 1배치만 생성해 50k 생성 시간 추정 (cov/SVD 시간 제외).
# ---------------------------------------------------------------------------
@torch.no_grad()
def benchmark_class(net, class_idx, args, device):
    print(f"\n========== BENCHMARK (class_{class_idx}, latent) ==========")
    print(f"steps={args.steps} | batch={args.batch} | S_churn={args.s_churn} "
          f"| target num_images={args.num_images}")

    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed * 100003 + class_idx)

    print("\n[warmup] one batch (not measured) ...", flush=True)
    t0 = time.time()
    _ = edm2_sample_batch(
        net, args.batch, class_idx, device,
        num_steps=args.steps, sigma_min=args.sigma_min, sigma_max=args.sigma_max,
        rho=args.rho, S_churn=args.s_churn, S_min=args.s_min,
        S_max=args.s_max, S_noise=args.s_noise, generator=gen,
        compute_dtype=_DTYPE_MAP[args.precision], use_fp16=args.fp16,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"[warmup] done in {time.time()-t0:.2f}s (excluded)", flush=True)

    print(f"\n[measure] generating {args.batch} latents (1 batch) ...", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.time()
    _ = edm2_sample_batch(
        net, args.batch, class_idx, device,
        num_steps=args.steps, sigma_min=args.sigma_min, sigma_max=args.sigma_max,
        rho=args.rho, S_churn=args.s_churn, S_min=args.s_min,
        S_max=args.s_max, S_noise=args.s_noise, generator=gen,
        compute_dtype=_DTYPE_MAP[args.precision], use_fp16=args.fp16,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    batch_time = time.time() - t_start

    ips = args.batch / batch_time
    nfe = 2 * args.steps - 1
    total_sec = args.num_images / ips
    n_batches = math.ceil(args.num_images / args.batch)

    print("\n---------- RESULT ----------")
    print(f"measured batch       : {args.batch} latents in {batch_time:.2f}s")
    print(f"throughput           : {ips:.2f} img/s  (~{ips*nfe:,.0f} NFE/s)")
    print(f"batches for {args.num_images} : {n_batches}")
    print(f"estimated time / class (gen only): "
          f"{total_sec:,.0f} sec = {total_sec/60:.1f} min = {total_sec/3600:.2f} h")
    print("(cov/SVD time excluded)")
    print("----------------------------")


# ---------------------------------------------------------------------------
# 가속 전/후 비교: 동일 시드 baseline(float64) vs 가속(현재 args) latent 생성.
# 정량 diff(latent rel-L2) 는 항상 출력. 시각화는 --decode-vis 시 동봉 VAE 로 디코딩,
# 실패하거나 미지정이면 latent 채널0 heatmap 으로 대체 (VAE 다운로드 불필요).
# ---------------------------------------------------------------------------
@torch.no_grad()
def compare_accel(net, class_idx, args, device, encoder=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = args.compare_n
    print(f"\n========== ACCEL COMPARE (class_{class_idx}, latent, n={n}) ==========")

    def run(compute_dtype, use_amp, tag):
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed * 100003 + class_idx)  # 동일 시드 -> 동일 latents
        t0 = time.time()
        x = edm2_sample_batch(
            net, n, class_idx, device,
            num_steps=args.steps, sigma_min=args.sigma_min, sigma_max=args.sigma_max,
            rho=args.rho, S_churn=args.s_churn, S_min=args.s_min,
            S_max=args.s_max, S_noise=args.s_noise, generator=gen,
            compute_dtype=compute_dtype, use_fp16=use_amp,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"  [{tag}] {n} latents in {dt:.2f}s ({n/dt:.1f} img/s)")
        return x.float().cpu(), dt

    x_base, t_base = run(torch.float64, False, "baseline fp64/no-fp16")
    x_acc, t_acc = run(_DTYPE_MAP[args.precision], args.fp16,
                       f"accel {args.precision}/fp16={args.fp16}")

    diff = x_acc - x_base
    l2_per = diff.flatten(1).norm(dim=1)
    base_norm = x_base.flatten(1).norm(dim=1)
    rel = l2_per / base_norm.clamp_min(1e-8)
    print(f"\n  latent per-image rel L2 (accel vs baseline): "
          f"mean={rel.mean():.4f}  max={rel.max():.4f}  min={rel.min():.4f}")
    print(f"  speedup (gen wall): {t_base/max(t_acc,1e-9):.2f}x")

    # ---- 시각화 ----
    k = min(8, n)
    decoded = None
    if args.decode_vis and encoder is not None:
        try:
            encoder.init(device)
            db = encoder.decode(x_base[:k].to(device)).float().cpu()
            da = encoder.decode(x_acc[:k].to(device)).float().cpu()
            # decode 출력이 [0,255] 면 /255
            scale = 255.0 if max(db.max(), da.max()) > 1.5 else 1.0
            decoded = (db / scale, da / scale)
            print("  [decode-vis] VAE decode 성공 -> RGB 시각화")
        except Exception as e:
            print(f"  [decode-vis] VAE decode 실패 ({e}); latent ch0 heatmap 으로 대체")

    fig, axes = plt.subplots(3, k, figsize=(2 * k, 6.6))
    if decoded is not None:
        db, da = decoded
        ddiff = (da - db).abs().mean(1) * 5.0
        for j in range(k):
            axes[0, j].imshow(db[j].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[1, j].imshow(da[j].permute(1, 2, 0).clamp(0, 1).numpy())
            axes[2, j].imshow(ddiff[j].numpy(), cmap="inferno", vmin=0, vmax=1)
        row_titles = ["baseline\n(decoded)", "accel\n(decoded)", "|diff|RGB\n(x5)"]
    else:
        # latent 채널0 heatmap (VAE 불필요)
        for j in range(k):
            axes[0, j].imshow(x_base[j, 0].numpy(), cmap="viridis")
            axes[1, j].imshow(x_acc[j, 0].numpy(), cmap="viridis")
            axes[2, j].imshow(diff[j].abs().mean(0).numpy() * 5.0,
                              cmap="inferno", vmin=0, vmax=1)
        row_titles = ["baseline\nlatent ch0", "accel\nlatent ch0", "|diff|lat\n(x5)"]
    for j in range(k):
        for r in range(3):
            axes[r, j].set_xticks([]); axes[r, j].set_yticks([])
        axes[0, j].set_title(f"#{j}", fontsize=8)
    for r in range(3):
        axes[r, 0].set_ylabel(row_titles[r], fontsize=9)

    fig.suptitle(f"class_{class_idx} | steps={args.steps} | latent rel-L2 mean={rel.mean():.4f} "
                 f"| speedup={t_base/max(t_acc,1e-9):.2f}x", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(args.compare_out) or ".", exist_ok=True)
    fig.savefig(args.compare_out, dpi=130)
    print(f"\n  saved comparison figure -> {args.compare_out}")


# ===========================================================================
# 셀프테스트 (클러스터/실모델 불필요, CPU 에서 end-to-end 검증)
# ===========================================================================
class _MockEDM2Net:
    """EDM2 Precond 인터페이스 mock. denoiser = c_skip * x (F_x=0 가정) 로 finite 궤적 보장."""
    def __init__(self, img_channels=4, img_resolution=8, label_dim=10, sigma_data=0.5):
        self.img_channels = img_channels
        self.img_resolution = img_resolution
        self.label_dim = label_dim
        self.sigma_data = sigma_data
        self.use_fp16 = False

    def __call__(self, x, sigma, class_labels=None):
        x = x.to(torch.float32)
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).reshape(-1, 1, 1, 1)
        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        return (c_skip * x).to(torch.float32)

    def eval(self):
        return self

    def to(self, *a, **k):
        return self


def _self_test():
    import tempfile
    from types import SimpleNamespace

    cpu = torch.device("cpu")
    print("=== SELF-TEST (CPU, no cluster / no model) ===")

    # 1) 스트리밍 모멘트 누적 == 직접 계산 (population cov)
    torch.manual_seed(0)
    N, d = 500, 64
    X = torch.randn(N, d, dtype=torch.float64)
    sum_x = torch.zeros(d, dtype=torch.float64)
    sum_xx = torch.zeros(d, d, dtype=torch.float64)
    for i in range(0, N, 37):  # 불균등 배치
        xb = X[i:i + 37]
        sum_x += xb.sum(0)
        sum_xx += xb.t() @ xb
    mean = sum_x / N
    cov = sum_xx / N - torch.outer(mean, mean)
    cov = 0.5 * (cov + cov.t())
    mean_ref = X.mean(0)
    Xc = X - mean_ref
    cov_ref = (Xc.t() @ Xc) / N
    assert torch.allclose(mean, mean_ref, atol=1e-10)
    assert torch.allclose(cov, cov_ref, atol=1e-8), (cov - cov_ref).abs().max().item()
    print("  [1] streaming moments == direct population mean/cov ........ OK")

    # 2) SVD roundtrip: C == U diag(S) Vh
    U, S, Vh = torch.linalg.svd(cov)
    rec = U @ torch.diag(S) @ Vh
    assert torch.allclose(rec, cov, atol=1e-6), (rec - cov).abs().max().item()
    assert (S >= -1e-9).all()
    print("  [2] SVD reconstruction C = U diag(S) Vh .................... OK")

    # 3) sampler plumbing (mock net, deterministic)
    net = _MockEDM2Net(img_channels=4, img_resolution=8, label_dim=10)
    gen = torch.Generator(device="cpu"); gen.manual_seed(0)
    x = edm2_sample_batch(net, 5, 3, cpu, num_steps=8, S_churn=0.0,
                          generator=gen, compute_dtype=torch.float32, use_fp16=False)
    assert x.shape == (5, 4, 8, 8), x.shape
    assert torch.isfinite(x).all()
    print("  [3] edm2_sample_batch shape/finite (deterministic) ........ OK")

    # 3b) churn 경로도 깨지지 않는지 (S_churn>0)
    gen2 = torch.Generator(device="cpu"); gen2.manual_seed(0)
    xc = edm2_sample_batch(net, 3, 1, cpu, num_steps=8, S_churn=40.0, S_min=0.0,
                           S_max=float("inf"), generator=gen2, use_fp16=False)
    assert xc.shape == (3, 4, 8, 8) and torch.isfinite(xc).all()
    print("  [3b] stochastic churn path finite ......................... OK")

    # 4) 재현성: 동일 seed -> 동일 출력 (deterministic)
    gA = torch.Generator(device="cpu"); gA.manual_seed(7)
    gB = torch.Generator(device="cpu"); gB.manual_seed(7)
    xa = edm2_sample_batch(net, 4, 2, cpu, num_steps=6, S_churn=0.0, generator=gA, use_fp16=False)
    xb = edm2_sample_batch(net, 4, 2, cpu, num_steps=6, S_churn=0.0, generator=gB, use_fp16=False)
    assert torch.equal(xa, xb)
    print("  [4] deterministic reproducibility (same seed) ............. OK")

    # 5) compute_one_class end-to-end: 파일 생성 / 포맷 / 재로딩 / PSD / 대칭
    tmp = tempfile.mkdtemp()
    args = SimpleNamespace(
        out_root=tmp, num_images=64, batch=32, steps=6,
        sigma_min=0.002, sigma_max=80.0, rho=7.0,
        s_churn=0.0, s_min=0.0, s_max=float("inf"), s_noise=1.0,
        seed=0, precision="float32", fp16=False, svd_cpu=True,
    )
    compute_one_class(net, 3, args, cpu)
    mp = os.path.join(tmp, "class_3", "mean.pt")
    cp = os.path.join(tmp, "class_3", "covariance.pt")
    assert os.path.exists(mp) and os.path.exists(cp)
    mean_l = torch.load(mp)
    U2, S2, Vh2 = torch.load(cp)
    dd = 4 * 8 * 8
    assert mean_l.shape == (dd,) and mean_l.dtype == torch.float32 and mean_l.device.type == "cpu"
    assert U2.shape == (dd, dd) and S2.shape == (dd,) and Vh2.shape == (dd, dd)
    assert U2.dtype == torch.float32 and S2.dtype == torch.float32 and Vh2.dtype == torch.float32
    assert (S2 >= -1e-3).all(), S2.min().item()  # PSD (수치 허용오차)
    cov_rec = (U2.double() @ torch.diag(S2.double()) @ Vh2.double())
    assert torch.allclose(cov_rec, cov_rec.t(), atol=1e-3)
    print("  [5] compute_one_class file/format/PSD/symmetry ............ OK")

    # 6) skip: 이미 있으면 재계산 안 함 (에러 없이 통과)
    compute_one_class(net, 3, args, cpu)
    print("  [6] skip-existing branch .................................. OK")

    print("=== ALL SELF-TESTS PASSED ===")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", type=str,
                    default="pretrained/edm2-img512-s-2147483-0.070.pkl")
    # 픽셀 캐시와 충돌하지 않도록 latent 전용 경로 (기존 포맷 동일, class_{idx}/ 무패딩)
    ap.add_argument("--out-root", type=str,
                    default="/path/to/outputs/Covariance_ImageNet512Latent")

    # 실행 클래스 제어
    ap.add_argument("--classes", type=int, nargs="*", default=None,
                    help="직접 지정한 클래스만 계산 (예: --classes 207 947 504 817). "
                         "지정 시 후보 선택/EXCLUDE 무시.")
    ap.add_argument("--num-candidates", type=int, default=90,
                    help="--classes 미지정 시 후보 클래스 개수")
    ap.add_argument("--candidate-seed", type=int, default=0)
    ap.add_argument("--num-classes", type=int, default=1,
                    help="--classes 미지정 시 후보 중 앞에서부터 실행할 개수")

    # 생성 하이퍼파라미터 (EDM2 표준)
    ap.add_argument("--num-images", type=int, default=50000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--steps", type=int, default=32, help="EDM2 표준 32")
    ap.add_argument("--seed", type=int, default=0)

    # EDM2 sampler 설정 (기본 deterministic)
    ap.add_argument("--sigma-min", type=float, default=0.002)
    ap.add_argument("--sigma-max", type=float, default=80.0)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--s-churn", type=float, default=0.0, help="0=deterministic (EDM2 기본)")
    ap.add_argument("--s-min", type=float, default=0.0)
    ap.add_argument("--s-max", type=float, default=float("inf"))
    ap.add_argument("--s-noise", type=float, default=1.0)
    ap.add_argument("--deterministic", action="store_true", help="S_churn=0 강제 (기본도 0)")
    ap.add_argument("--benchmark", action="store_true",
                    help="1배치만 생성해 50k 시간 추정 후 종료 (저장 안 함)")

    # 가속 / 정밀도
    ap.add_argument("--precision", type=str, default="float32",
                    choices=["float64", "float32", "bf16"],
                    help="sampling state dtype. float32 권장")
    ap.add_argument("--fp16", dest="fp16", action="store_true", default=True,
                    help="net.use_fp16 경로 사용 (cuda, 기본 켜짐)")
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--tf32", action="store_true", default=True)
    ap.add_argument("--no-tf32", dest="tf32", action="store_false")
    ap.add_argument("--svd-cpu", action="store_true",
                    help="SVD 를 CPU 에서 (GPU VRAM OOM 회피용; d=16384 cov SVD)")

    # 비교 / 셀프테스트
    ap.add_argument("--compare-test", action="store_true",
                    help="baseline(fp64) vs accel latent 비교 그림 저장")
    ap.add_argument("--compare-out", type=str, default="/path/to/outputs/accel_compare_edm2.png")
    ap.add_argument("--compare-n", type=int, default=32)
    ap.add_argument("--decode-vis", action="store_true",
                    help="비교 시각화에서 동봉 VAE 로 디코딩 (huggingface VAE 다운로드 필요)")
    ap.add_argument("--self-test", action="store_true",
                    help="CPU 셀프테스트만 실행 (모델/클러스터 불필요)")

    ap.add_argument("--uncond", action="store_true",
                help="unconditional 모델: 클래스 루프 없이 단일 pool 로 "
                     "mean/cov 계산, out_root/uncond/ 에 저장")

    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return

    if args.deterministic:
        args.s_churn = 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("torch:", torch.__version__, "| device:", device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = args.tf32
        torch.backends.cudnn.allow_tf32 = args.tf32
        print(f"  TF32={args.tf32} | cudnn.benchmark=True | "
              f"precision={args.precision} | fp16_path={args.fp16}")

    # 실행 클래스 결정
    if args.classes:
        run_list = list(args.classes)
        print(f">>> running explicit classes: {run_list}")
    else:
        candidates = select_candidates(
            num_select=args.num_candidates, exclude=EXCLUDE, seed=args.candidate_seed)
        run_list = candidates[:args.num_classes]
        print(f"selected {len(candidates)} candidates (EXCLUDE={sorted(EXCLUDE)})")
        print(f">>> running {len(run_list)} class(es): {run_list}")
        print("  [note] EXCLUDE 는 픽셀 캐시 기준. 핵심 분석 클래스(207/947/504/817)가 필요하면 "
              "--classes 로 직접 지정하세요.")

    # 모델 로드 (EDM2: data['ema'], data.get('encoder'))
    if dnnlib is None:
        raise RuntimeError("dnnlib import 실패. EDM2 레포 루트(PYTHONPATH 에 dnnlib/torch_utils/training)에서 실행하세요.")
    print(f"\nloading network: {args.network}")
    with dnnlib.util.open_url(args.network) as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        net = data["ema"].to(device)
        encoder = data.get("encoder", None)
    else:
        net = data.to(device)
        encoder = None
    net.eval()
    print(f"  img={net.img_channels}x{net.img_resolution}x{net.img_resolution} "
          f"| label_dim={net.label_dim} | sigma_data={getattr(net,'sigma_data',None)} "
          f"| encoder={'yes' if encoder is not None else 'no'}")
    print(f"  d (latent dim) = {net.img_channels*net.img_resolution*net.img_resolution}")

    if args.compare_test:
        compare_accel(net, run_list[0], args, device, encoder=encoder)
        return


    is_uncond = args.uncond or getattr(net, "label_dim", 0) == 0
    if is_uncond:
        if getattr(net, "label_dim", 0) != 0:
            print("[warn] --uncond 인데 label_dim>0. 정말 uncond 체크포인트인지 확인.")

        if args.benchmark:
            benchmark_class(net, 0, args, device)
        else:
            compute_one_class(net, None, args, device, subdir="uncond", seed_tag=0)
        return

    if args.benchmark:
        benchmark_class(net, run_list[0], args, device)
        return

    for ci in run_list:
        compute_one_class(net, ci, args, device)
            


if __name__ == "__main__":
    main()
