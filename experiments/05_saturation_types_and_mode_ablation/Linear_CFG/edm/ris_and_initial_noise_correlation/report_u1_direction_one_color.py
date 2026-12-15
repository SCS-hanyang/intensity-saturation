"""Render the full Korean report from paired direction analysis tables."""
from pathlib import Path
import pandas as pd
ROOT=Path('/path/to/workspace/Linear_CFG/edm/ris_and_initial_noise_correlation/report_u1_direction_one_color.py').parent/'results/u1_direction_one_color_50classes'
s=pd.read_csv(ROOT/'summary.csv'); contrast=pd.read_csv(ROOT/'direction_contrasts.csv')
lines=['# Initial-noise top eigenmode 방향별 단색 우세 intensity saturation 변화', '',
'50개 클래스(기존 47개 + 534, 535, 555), 클래스·weight별 10,000개, weight별 총 500,000개 이미지. w1과 w2/2.5/3/3.5를 동일 class·seed로 비교했다. 추가 3개 클래스의 샘플은 이미 생성되어 있어 재생성하지 않았다.', '',
'## 핵심 결과', '',
'z=0 분할에서 w1→w3.5 평균 면적은 mean shift 방향 2.912%→6.056%(+3.144 pp), 반대 방향 1.987%→2.988%(+1.001 pp)였다. 두 방향의 변화량 차이는 +2.143 pp, 클래스 bootstrap 95% CI [0.500, 4.102] pp다. 전체 반공간에서는 mean shift 방향의 증가가 더 크다.', '',
'그림의 정규화 좌표에서 |z|>2를 보면 mean shift 방향은 w1→w3.5에서 20.432%→17.272%(-3.159 pp, 95% CI [-6.120, 0.023])다. 따라서 전체 반공간 결과를 극단 꼬리까지 일반화할 수 없다. 아래 표는 모든 요청 구간과 weight 쌍을 포함한다.', '',
'## 정의와 해석', '',
'- 사용 좌표는 normalized z = u1ᵀ(x_T−μ_c)/σ_T, x_T=σ_T ε, σ_T=80이다. μ_c와 u1은 기존 w1 기준 조건부 mean·covariance의 값을 사용하며 weight별로 다시 맞추지 않는다.',
'- s=sign[u1ᵀ(μ_c−μ_uncond)]. mean shift 방향(toward)은 s z > a, 반대(opposite)는 s z < −a. a=0,1,1.5,2이며 경계는 제외한다. s<0인 클래스에서는 toward가 음의 z 꼬리다.',
'- 픽셀 saturation A: RGB 세 채널 모두 |x|>0.95. White W: 세 채널 모두 x>0.95. Black B: 세 채널 모두 x<−0.95. 부호가 섞인 saturated RGB 픽셀도 기존 분석과 동일하게 A에 포함한다.',
'- 단색 우세 D: max(W,B)>0 이면서 min(W,B)/max(W,B)<0.05. W=B=0은 제외하고 정확히 5%인 경우도 제외한다. 이미지 전체가 단색일 필요는 없으며, 포화된 흑·백 영역의 우세 여부를 판정한다.',
'- 주 면적 Y=D·A/4096. weight마다 D를 독립 판정하여 단색 우세가 아닌 이미지의 Y는 0. 표의 면적은 고정 initial-noise 그룹 전체에 대한 Y 평균이다. 두 weight 모두 D인 이미지로만 제한하지 않아 발생과 소멸을 포함한다.',
'- 초과 샘플 수는 Y>0.05, Y>0.10, Y>0.20. 면적 지표에는 별도 5% 최소 면적 필터를 적용하지 않는다. 총 면적은 Y 합(이미지 면적 단위), 또는 그 값×4096(픽셀 수)이다. summary.csv의 area 행 before_sum/after_sum/delta_sum에 총 면적이 저장되어 있다.',
'- 부호 혼합 RGB 픽셀의 영향을 확인할 수 있도록 D·(W+B)/4096인 pure_bw_area도 CSV에 별도 제공한다.',
'- 동일 class·seed에서 after−before를 계산했다. 신뢰구간은 50개 클래스를 통째로 복원추출하는 5,000회 bootstrap percentile CI이며 각 반복에서 샘플 수로 가중한 평균을 다시 계산한다. 방향 차이에도 동일 bootstrap 추출을 사용했다. 공유된 seed 집합에 조건부인 클래스 변동성 CI이며, 새로운 seed 모집단의 불확실성까지 추정하지 않는다.',
'- CI는 개별 비교의 95% 구간이며 다중 비교 보정은 하지 않았다. 구간은 서로 중첩되고 이 50개 클래스가 ImageNet 전체의 무작위 표본이라는 보장은 없다. 이 분석은 CFG 변화와 방향별 saturation의 관계를 측정하며 mean shift와 variance scaling의 개별 인과 기여를 분리하지 않는다.', '',
'## 검증과 재현', '',
'기존 47개 클래스의 initial-noise projection을 CPU seed 재현으로 재계산하여 기존 캐시와 오차 3e−5 이내로 일치함을 확인했다. 모든 250개 final.npy의 shape를 확인하고, 각 파일의 고르게 떨어진 19개 이미지(총 4,750개)에서 A/W/B를 직접 재계산해 캐시와 정확히 대조했다. 추가 3개 클래스는 `_old/generate_cfg_final_next3.py`가 사용하는 class_523 설정과 seed 순서를 적용했다. 해당 추가 샘플 폴더에는 별도 config가 없으므로 이 생성 코드가 provenance 근거다.', '',
'재현: 프로젝트 루트에서 `.venv/bin/python Linear_CFG/edm/ris_and_initial_noise_correlation/analyze_u1_direction_one_color.py` 실행 후 같은 폴더의 `report_u1_direction_one_color.py` 실행.', '']
for coord,label in [('normalized','Normalized 좌표: z = u1ᵀ(x_T−μ_c)/σ_T')]:
 lines += [f'## {label}', '', f'![변화량 그래프](changes_{coord}.png)', '', '샘플 수 셀: w1→대상 weight (순변화). 면적 셀: 그룹 평균 면적 %의 w1→대상 weight. Δ와 CI의 단위는 percentage point(pp).', '']
 for cut in (0.,1.,1.5,2.):
  lines += [f'### |z| > {cut:g}', '', '| 방향 | 쌍 | 그룹 N | >5% 샘플 | >10% 샘플 | >20% 샘플 | 평균 면적 % | 면적 Δ pp [95% CI] |', '|---|---|---:|---:|---:|---:|---:|---:|']
  for side in ('toward','opposite'):
   for w in (2.,2.5,3.,3.5):
    g=s[(s.coordinate==coord)&(s.cutoff==cut)&(s.side==side)&(s.weight==w)].set_index('metric'); a=g.loc['area']
    counts=[]
    for t in (5,10,20):
     r=g.loc[f'count_gt_{t}pct']; counts.append(f'{int(r.before_sum):,}→{int(r.after_sum):,} ({int(r.delta_sum):+,})')
    lines.append(f"| {'mean shift 방향' if side=='toward' else '반대 방향'} | w1→w{w:g} | {int(a.n):,} | "+' | '.join(counts)+f' | {a.before_percent:.3f}→{a.after_percent:.3f} | {a.delta_pp:+.3f} [{a.ci_low_pp:.3f}, {a.ci_high_pp:.3f}] |')
  lines += ['', '두 방향의 면적 변화량 차이 (toward Δ − opposite Δ):', '', '| 쌍 | 차이 pp | 95% CI |', '|---|---:|---:|']
  for _,r in contrast[(contrast.coordinate==coord)&(contrast.cutoff==cut)&(contrast.metric=='area')].iterrows():
   lines.append(f'| w1→w{r.weight:g} | {r.toward_minus_opposite_delta_pp:+.3f} | [{r.ci_low_pp:.3f}, {r.ci_high_pp:.3f}] |')
  lines.append('')
lines += ['## 샘플 개수 그래프', '', '![단색 우세 saturation 초과 샘플 개수](sample_counts_normalized.png)', '', '실선은 mean shift 방향, 점선은 반대 방향이다. 각 점은 해당 weight의 실제 샘플 개수이며 w1을 함께 표시했다.', '', '## 상세 파일', '', '- [summary.csv](summary.csv): Normalized 좌표의 모든 구간·weight·지표의 전후 값, 변화, CI, 증가/감소/동일 샘플 수.', '- [per_class.csv](per_class.csv): 50개 클래스별 같은 통계의 합계. count 지표의 increased/decreased는 발생/소멸 건수.', '- [direction_contrasts.csv](direction_contrasts.csv): 두 방향의 변화량 차이와 CI; 샘플 초과율 차이도 포함.', '- [directions.csv](directions.csv): 클래스별 mean shift 부호, mean projection, σ_T, λ1.', '- [manifest.json](manifest.json): 클래스 목록과 재현 설정.', '']
(ROOT/'REPORT_KO.md').write_text('\n'.join(lines))
print(ROOT/'REPORT_KO.md')
