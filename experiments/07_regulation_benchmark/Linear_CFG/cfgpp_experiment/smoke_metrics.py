"""Exercise both metric stacks on completed smoke images using existing assets."""
import os
import sys
import json
from common import HERE, WORK, LINEAR, atomic_json, disable_triton, assert_no_triton_kernels
os.environ["HF_HOME"]=str(WORK/".cache/huggingface")
disable_triton()
import torch
import numpy as np
from PIL import Image
from torchvision.models import ResNet50_Weights
sys.path.insert(0,str(LINEAR/"edm2"))
import metrics_common as mc
from evaluate_hps_clipiqa import load_hps
from metric_ops import frechet_distance

assert_no_triton_kernels()
paths=sorted((HERE/"smoke/edm2-s").glob("*/*.png"))
assert len(paths)==8
det=mc.InceptionV3Detector()
with torch.inference_mode():
    imgs=torch.stack([torch.from_numpy(np.array(Image.open(p))) for p in paths]).permute(0,3,1,2).cuda()
    f=det(imgs).float()
    assert f.shape==(8,2048) and torch.isfinite(f).all()
    acc=mc.FeatureAccumulator(2048,torch.device("cuda")); acc.add(f)
    mu,cov=acc.finalize()
    ref=mc.load_reference_stats(mc.IMG512_REF_URL)
    fid=frechet_distance(mu,cov,ref["fid"]["mu"],ref["fid"]["sigma"])
    pr=mc.precision_recall(f,f,k=3,chunk=4)
    assert pr==(1.,1.)
del det,acc,f,imgs
torch.cuda.empty_cache()
names=ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
model,transform,text=load_hps("v2.1",[f"a photo of a {n}" for n in names],torch.device("cuda"))
with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
    x=torch.stack([transform(Image.open(p).convert("RGB")) for p in paths]).cuda()
    cls=torch.tensor([int(p.stem)//50 for p in paths],device="cuda")
    scores=(model.encode_image(x,normalize=True).float()*text[cls]).sum(1)
assert torch.isfinite(scores).all()
atomic_json(HERE/"smoke/metrics.json",{"fid_smoke_only":fid,"precision_recall_self":pr,"hpsv2_1_scores":scores.cpu().tolist(),"torch":torch.__version__,"triton":False})
print("Metric smoke passed",flush=True)
