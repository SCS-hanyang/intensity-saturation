"""FID, improved precision/recall and paired HPSv2.1 only."""
import argparse
import json
import os
import sys
import time
from common import (WORK, LINEAR, MODELS, METHODS, disable_triton, assert_no_triton_kernels,
                    atomic_json, sha, indices, read_config, write_manifest, digest)
os.environ["HF_HOME"]=str(WORK/".cache/huggingface")
disable_triton()
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights
sys.path.insert(0,str(LINEAR/"edm2"))
import metrics_common as mc
from evaluate_hps_clipiqa import load_hps
from metric_ops import frechet_distance

class HPSImages(Dataset):
    def __init__(self,paths,classes,transform):
        self.paths=paths; self.classes=classes; self.transform=transform
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im: x=self.transform(im.convert("RGB"))
        return x,self.classes[i]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="/path/to/outputs")
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--method",choices=METHODS,required=True)
    p.add_argument("--stage",choices=["8k","50k"],default="8k")
    a=p.parse_args(); assert_no_triton_kernels()
    # Match the original evaluation's default full-precision matrix products.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    run,cfg=read_config(a.root,a.model,a.method)
    selected=indices(a.stage)
    rows=write_manifest(run,selected,cfg["config_hash"],a.stage)
    paths=[str(run/r["image"]) for r in rows]
    classes=[r["class_idx"] for r in rows]
    source=cfg["identity"]["source"]
    assert sha(source["real_features"])==source["real_features_sha256"]
    rp=torch.load(source["real_features"],map_location="cpu")
    assert (rp["n_images"],rp["num_classes"],rp["per_class"],rp["feature_dim"])==(50000,1000,50,2048)
    assert rp["detector_url"]==mc.INCEPTION_URL
    device=torch.device("cuda"); start=time.time()
    detector=mc.InceptionV3Detector()
    feats=[]
    with torch.inference_mode():
        for b,imgs in enumerate(mc.make_loader(paths,64,4)):
            feats.append(detector(imgs.permute(0,3,1,2).to(device)).float().cpu())
            if b%20==0: print(f"inception {min((b+1)*64,len(paths))}/{len(paths)}",flush=True)
    fake=torch.cat(feats).to(device)
    del detector
    torch.cuda.empty_cache()
    acc=mc.FeatureAccumulator(2048,device); acc.add(fake); mu,cov=acc.finalize()
    ref=mc.load_reference_stats(mc.IMG512_REF_URL)
    fid=frechet_distance(mu,cov,ref["fid"]["mu"],ref["fid"]["sigma"])
    real=rp["features"].to(device,torch.float32)
    precision,recall=mc.precision_recall(real,fake,k=3,chunk=512)
    feature_file=run/f"inception_{a.stage}.npz"
    np.savez(feature_file,indices=np.asarray(selected),features=fake.cpu().numpy(),mu=mu,sigma=cov)
    del fake,real,acc,rp
    torch.cuda.empty_cache()
    names=ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    prompts=[f"a photo of a {name}" for name in names]
    hps,transform,text_features=load_hps("v2.1",prompts,device)
    values=[]
    loader=DataLoader(HPSImages(paths,classes,transform),batch_size=32,num_workers=4,shuffle=False)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        for b,(imgs,cls) in enumerate(loader):
            image_features=hps.encode_image(imgs.to(device),normalize=True).float()
            values.append((image_features*text_features[cls.to(device)]).sum(1).cpu().numpy())
            if b%40==0: print(f"HPSv2.1 {min((b+1)*32,len(paths))}/{len(paths)}",flush=True)
    values=np.concatenate(values)
    np.savez(run/f"hpsv2_1_{a.stage}.npz",indices=np.asarray(selected),scores=values)
    from huggingface_hub import hf_hub_download
    from hpsv2.utils import hps_version_map
    hps_checkpoint=hf_hub_download("xswu/HPSv2",hps_version_map["v2.1"],local_files_only=True)
    result={"model":a.model,"method":a.method,"stage":a.stage,"n_generated":len(selected),
        "fid":fid,"precision":precision,"recall":recall,"hpsv2_1":float(values.mean()),
        "hpsv2_1_std":float(values.std(ddof=1)),"config_hash":cfg["config_hash"],
        "manifest_sha256":sha(run/f"manifest_{a.stage}.csv"),
        "evaluation":{"real_n":50000,"real_features_sha256":source["real_features_sha256"],
            "fid_reference":mc.IMG512_REF_URL,"detector":mc.INCEPTION_URL,"pr_k":3,
            "hps_version":"v2.1","hps_checkpoint_sha256":sha(hps_checkpoint),
            "prompt_template":"a photo of a {class_name}","prompts_sha256":digest(prompts),
            "torch":torch.__version__,"triton":False,"elapsed_seconds":time.time()-start}}
    if not all(np.isfinite(result[k]) for k in ("fid","precision","recall","hpsv2_1")):
        raise RuntimeError("Non-finite metric")
    atomic_json(run/f"metrics_{a.stage}.json",result)
    print(json.dumps(result),flush=True)

if __name__=="__main__": main()
