"""Per-image SSIM/LPIPS distributions and worst-case contact sheets."""
import argparse
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import common as c
import numpy as np
import torch
from PIL import Image,ImageDraw
from skimage.metrics import structural_similarity
from pyiqa.archs.lpips_arch import LPIPS

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    weights=HERE/'assets/lpips_alex_v01.pth'
    model=LPIPS(net='alex',version='0.1',pretrained_model_path=str(weights)).cuda().eval()
    state=torch.load(weights,map_location='cpu',weights_only=True)
    for k,v in state.items():assert torch.equal(model.state_dict()[k].cpu(),v)
    limits=dict(ssim_mean_min=.99,ssim_min_min=.95,lpips_mean_max=.005,lpips_p95_max=.01,lpips_max_max=.03)
    results=[]
    for method in c.METHODS:
        info=json.loads((HERE/f'b{a.batch}/{method}.json').read_text())
        if info.get('status')=='OOM':results.append(dict(method=method,batch=a.batch,passed=False,reason='OOM'));continue
        ref=torch.load(c.ROOT/'benchmark'/f'b32_{method}_reference.pt',map_location='cpu',weights_only=True)
        other=torch.load(info['pixels_file'],map_location='cpu',weights_only=True)
        assert ref['rows']==other['rows']
        x=ref['pixels'].numpy();y=other['pixels'].numpy();n=len(x)
        lp=[];ss=[]
        for i in range(0,n,8):
            xx=ref['pixels'][i:i+8].permute(0,3,1,2).cuda().float()/255
            yy=other['pixels'][i:i+8].permute(0,3,1,2).cuda().float()/255
            lp.extend(model(yy,xx).flatten().cpu().tolist())
        for xx,yy in zip(x,y):ss.append(structural_similarity(xx,yy,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
        lp=np.asarray(lp);ss=np.asarray(ss);mae=np.abs(x.astype(np.int16)-y.astype(np.int16)).mean((1,2,3))
        summary=dict(ssim_mean=float(ss.mean()),ssim_min=float(ss.min()),lpips_mean=float(lp.mean()),
                     lpips_p95=float(np.quantile(lp,.95)),lpips_max=float(lp.max()),pixel_mae_mean=float(mae.mean()),pixel_mae_max=float(mae.max()))
        passed=summary['ssim_mean']>=limits['ssim_mean_min'] and summary['ssim_min']>=limits['ssim_min_min'] and summary['lpips_mean']<=limits['lpips_mean_max'] and summary['lpips_p95']<=limits['lpips_p95_max'] and summary['lpips_max']<=limits['lpips_max_max']
        order=np.argsort(lp)[::-1][:8]
        panel=Image.new('RGB',(512*2,8*540),'white');draw=ImageDraw.Draw(panel)
        for j,i in enumerate(order):
            panel.paste(Image.fromarray(x[i]),(0,j*540+28));panel.paste(Image.fromarray(y[i]),(512,j*540+28))
            draw.text((4,j*540+4),f"b32 | b{a.batch}  class={ref['rows'][i]['class_idx']} seed={ref['rows'][i]['noise_seed']} LPIPS={lp[i]:.5f} SSIM={ss[i]:.5f}",fill='black')
        panel_path=HERE/f'b{a.batch}/{method}_worst.png';panel.save(panel_path)
        values=[dict(**row,lpips=float(lp[i]),ssim=float(ss[i]),pixel_mae=float(mae[i])) for i,row in enumerate(ref['rows'])]
        result=dict(method=method,batch=a.batch,n_pairs=n,passed=bool(passed),summary=summary,limits=limits,
                    measurement=info['measurement'],worst_panel=str(panel_path),per_image=values)
        c.atomic_json(HERE/f'b{a.batch}/{method}_visual.json',result);results.append(result)
        print(method,a.batch,passed,summary,flush=True)
    c.atomic_json(HERE/f'b{a.batch}/visual_summary.json',dict(results=results,limits=limits,
         interpretation='Project-specific conservative visual-change screening, not a universal perceptual threshold or a distribution-quality test.',
         lpips_weights_sha256=c.sha(weights)))

if __name__=='__main__':main()
