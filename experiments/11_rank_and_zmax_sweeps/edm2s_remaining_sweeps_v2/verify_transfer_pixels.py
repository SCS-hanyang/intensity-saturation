"""Reject a GPU move if paired outputs have a substantial perceptual change."""
import argparse
import numpy as np
import torch
from skimage.metrics import structural_similarity
from pyiqa.archs.lpips_arch import LPIPS
import common as c
from visual_policy import assess

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('--reference');p.add_argument('--candidate');p.add_argument('--output');a=p.parse_args()
    torch.set_num_threads(4)
    ref=torch.load(a.reference,map_location='cpu',weights_only=True);other=torch.load(a.candidate,map_location='cpu',weights_only=True)
    assert ref['rows']==other['rows']
    x,y=ref['pixels'],other['pixels'];assert x.shape==y.shape
    model=LPIPS(net='alex',version='0.1',pretrained_model_path=str(c.ROOT/'assets/lpips_alex_v01.pth')).cuda().eval()
    lp=[];ss=[]
    for i in range(0,len(x),8):
        xx=x[i:i+8].permute(0,3,1,2).cuda().float()/255
        yy=y[i:i+8].permute(0,3,1,2).cuda().float()/255
        lp.extend(model(yy,xx).flatten().cpu().tolist())
    for xx,yy in zip(x.numpy(),y.numpy()):ss.append(structural_similarity(xx,yy,channel_axis=-1,data_range=255,gaussian_weights=True,sigma=1.5,use_sample_covariance=False))
    summary=dict(lpips_mean=float(np.mean(lp)),lpips_max=float(np.max(lp)),lpips_p95=float(np.quantile(lp,.95)),ssim_mean=float(np.mean(ss)),ssim_min=float(np.min(ss)))
    frequency=assess([dict(**row,lpips=l,ssim=s) for row,l,s in zip(ref['rows'],lp,ss)],summary)
    passed=frequency['accepted']
    c.atomic_json(a.output,dict(passed=passed,summary=summary,frequency_screen=frequency,reference_sha256=c.sha(a.reference)))
    assert passed,'Destination GPU requires visual review before continuation'

if __name__=='__main__':main()
