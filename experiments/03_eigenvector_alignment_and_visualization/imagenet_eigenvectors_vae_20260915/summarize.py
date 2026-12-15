from pathlib import Path
import json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/path/to/workspace/imagenet_eigenvectors_vae_20260915/summarize.py').parent
MODELS=[('edm2-s','EDM2-S'),('edm2-xxl','EDM2-XXL'),('dit-xl2','DiT-XL/2')]
HASHES=['89bf895454aaba36bcc3819b001d79e28b9ee08b28ef71251f1071f4de5ea485',
        'c7a709ef1a2a6693dedb253300db7b0e1e92d790594a48f7a8034ce9357cf3d9',
        '61653bab9827a9206545ac1a65cfa64616de7a1f73f24ad3faa3eb40f92e966c']

def main():
    manifests=[]
    for (slug,title),h in zip(MODELS,HASHES):
        out=ROOT/slug
        m=json.loads((out/'manifest.json').read_text())
        assert m['basis_sha256']==h
        assert len(list((out/'images').glob('*.png')))==51
        for p in (out/'images').glob('*.png'):
            with Image.open(p) as im:assert im.size==(512,512) and im.mode=='RGB'
        means=[np.asarray(Image.open(out/'images'/f'mean_centered_traversal_pc{k}_a+0.png')) for k in range(1,6)]
        assert all(np.array_equal(means[0],x) for x in means[1:])
        manifests.append(m)
    for name in ['isolated_components','mean_centered_traversal']:
        fig,axs=plt.subplots(3,10,figsize=(21,7.6))
        for i,(slug,title) in enumerate(MODELS):
            for k in range(5):
                for j,a in enumerate([-2,2]):
                    ax=axs[i,k*2+j]
                    p=ROOT/slug/'images'/f'{name}_pc{k+1}_a{a:+d}.png'
                    ax.imshow(np.asarray(Image.open(p)),interpolation='none');ax.set(xticks=[],yticks=[])
                    for s in ax.spines.values():s.set_visible(False)
                    if i==0:ax.set_title(f'PC{k+1} / {a:+d} SD',fontsize=12,pad=9)
                    if k==0 and j==0:ax.set_ylabel(title,fontsize=15,labelpad=17)
        fig.suptitle('Five actual cubic damping directions: VAE-decoded '+('components' if name=='isolated_components' else 'mean-centered traversals'),fontsize=19,y=.98)
        fig.text(.5,.035,('z = ±2√λₖuₖ' if name=='isolated_components' else 'z = μ ±2√λₖuₖ')+'; each model uses its original latent unnormalization and VAE output mapping.\nEigenvector signs are arbitrary across models. No per-image contrast normalization.',ha='center',fontsize=11)
        fig.subplots_adjust(left=.055,right=.995,top=.87,bottom=.12,wspace=.04,hspace=.09)
        for ext in ['png','pdf']:fig.savefig(ROOT/f'overview_{name}.{ext}',dpi=180,facecolor='white')
        plt.close(fig)
    lines=['# EDM2-S · EDM2-XXL · DiT eigenvector VAE 시각화','',
           '앞서 SD2.1에 사용한 동일한 표시 방식이다. 실제 cubic CFG/APG의 상위 5개 방향을 각 생성 모델의 VAE로 디코딩했다. latent는 모두 4×64×64, 출력은 512×512 RGB다.', '',
           '## 비교 figure','', '![성분 자체 비교](overview_isolated_components.png)','',
           '각 PC의 왼쪽은 −2 SD, 오른쪽은 +2 SD다. 입력은 `z = ±2√λₖuₖ`. eigenvector의 부호는 저장된 그대로이며, 모델 사이에서 부호가 정렬되어 있지는 않다.', '',
           '![평균 기준 비교](overview_mean_centered_traversal.png)','',
           '평균 기준 입력은 `z = μ ±2√λₖuₖ`다. 다른 PC 성분은 0으로 고정했다. 각 모델의 λ로 표준화하므로 동일 SD라도 latent의 절대 크기는 다르다.', '',
           '## 모델별 전체 sweep','',
           '| 모델 | 성분 자체 (−2, −1, +1, +2 SD) | 평균 기준 (−2, −1, 0, +1, +2 SD) |',
           '|---|---|---|']
    for slug,title in MODELS:
        lines.append(f'| {title} | [PNG]({slug}/isolated_components.png) · [PDF]({slug}/isolated_components.pdf) | [PNG]({slug}/mean_centered_traversal.png) · [PDF]({slug}/mean_centered_traversal.pdf) |')
    lines+=['', '## 모델별 원래 디코딩 방식','',
            '- EDM2-S / EDM2-XXL: `training.encoders.StabilityVAEEncoder.decode`를 직접 사용했다. `raw = (z − bias)/scale`, `scale = 0.5/[4.17,4.62,3.71,3.28]`, `bias = −[5.81,3.25,0.12,−2.15]×scale`. `stabilityai/sd-vae-ft-mse` 출력에 원래 코드대로 `clip(output,0,1)×255` 후 uint8 변환을 적용했다.',
            '- DiT-XL/2: 모델 폴더의 VAE(`sd-vae-ft-ema`)를 사용했다. `raw = z/0.18215`, 출력은 `round(255×clip(output/2+0.5,0,1))`로 변환했다.',
            '- 모든 VAE는 float32이며 이미지별 min/max 또는 contrast 정규화를 하지 않았다. 모델별 원래 출력 변환이 다르므로, 모델 사이 절대 RGB의 차이는 이 차이까지 포함한다.',
            '- 이 결과는 latent 방향의 단독 디코딩이며 RGB 공간 eigenvector가 아니다. 비선형 VAE 때문에 실제 생성 이미지 위에서의 변화와 동일하지 않을 수 있다.',
            '- EDM2-XXL의 basis는 해당 실험이 실제 사용한 XS unconditional branch의 basis다. 조건부 XXL 모델의 covariance로 대체하지 않았다.', '',
            '## 검증 및 재현','',
            '- 각 모델의 CFG/APG cubic 설정에 기록된 eigenvalue와 basis 값이 일치함을 확인했다(기존 EDM2 JSON의 소수점 반올림 오차 허용 1e-6).',
            '- node2의 basis 파일 3개와 시각화 입력의 SHA-256이 모두 일치했다. basis 직교성도 확인했다.',
            '- 모델별 51개 원본 PNG의 RGB/512×512 형식과 평균 기준 0 SD 이미지의 행간 일치를 검증했다.',
            '- 개별 PNG는 각 모델의 `images/`, 단위 eigenvector 자체는 `unit_eigenvector_pc*.png`, zero latent는 `zero_latent.png`다.',
            '- [분석 코드](visualize.py), [요약 그림 코드](summarize.py), [통합 입력/설정 기록](manifest.json).']
    (ROOT/'README_KO.md').write_text('\n'.join(lines)+'\n')
    (ROOT/'manifest.json').write_text(json.dumps(dict(models=manifests,node2_basis_hashes_verified=HASHES),indent=2))
    print('Verified all 153 PNGs and wrote overview figures.')

if __name__=='__main__':main()
