"""Full-schedule GPU validation before any 8k job is submitted."""
import argparse
import json
import time
import torch
from PIL import Image
from common import HERE, MODELS, METHODS, atomic_json, assert_no_triton_kernels, subset
from generate import Runtime, noise_cpu

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model",choices=MODELS,required=True); a=p.parse_args()
    assert_no_triton_kernels()
    selected=[subset()[0],subset()[-1]]
    runtime=Runtime(a.model,None)
    report={"model":a.model,"torch":torch.__version__,"device":torch.cuda.get_device_name(),"methods":{}}
    for method,z in METHODS.items():
        runtime.set_z(z); start=time.time()
        x,h=runtime.sample(selected)
        imgs=runtime.decode(x)
        assert imgs.shape==(2,512,512,3)
        dest=HERE/"smoke"/a.model/method; dest.mkdir(parents=True,exist_ok=True)
        for i,img in zip(selected,imgs): Image.fromarray(img).save(dest/f"{i}.png")
        report["methods"][method]={"seconds":time.time()-start,"noise_hashes":h,"pixel_std":float(imgs.std()),"finite":bool(torch.isfinite(x).all())}
        if z is not None:
            c=runtime.cubic
            torch.testing.assert_close((c.weights*c.reference_scale_sq/c.scale_sq).sum(0),torch.ones(5,device="cuda",dtype=torch.float64))
            n=noise_cpu(selected).cuda().double()
            assert torch.equal(c(n,0),n)
            report["methods"][method]["cubic_stats"]=c.stats()
        print(json.dumps(report["methods"][method]),flush=True)
    atomic_json(HERE/"smoke"/f"{a.model}.json",report)

if __name__=="__main__": main()
