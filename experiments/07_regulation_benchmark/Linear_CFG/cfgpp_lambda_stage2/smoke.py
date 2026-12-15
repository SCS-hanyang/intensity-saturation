"""GPU smoke for stage 2: 2 images per method through the full schedule."""
import json, time, torch
from PIL import Image
from common import HERE, METHODS, atomic_json, assert_no_triton_kernels, subset
from generate import Runtime, noise_cpu
assert_no_triton_kernels(); selected=[subset()[0],subset()[-1]]
report={"torch":torch.__version__,"device":torch.cuda.get_device_name(),"methods":{}}; runtimes={}
for method,m in METHODS.items():
    if m["model"] not in runtimes: runtimes[m["model"]]=Runtime(m["model"],None)
    rt=runtimes[m["model"]]; rt.guidance=m["lambda"]; rt.set_z(m["z"]); start=time.time()
    x,h=rt.sample(selected); imgs=rt.decode(x); assert imgs.shape==(2,512,512,3)
    dest=HERE/"smoke"/method; dest.mkdir(parents=True,exist_ok=True)
    for i,img in zip(selected,imgs): Image.fromarray(img).save(dest/f"{i}.png")
    rep={**m,"seconds":time.time()-start,"noise_hashes":h,"pixel_std":float(imgs.std()),"finite":bool(torch.isfinite(x).all())}
    if m["z"] is not None:
        c=rt.cubic
        torch.testing.assert_close((c.weights*c.reference_scale_sq/c.scale_sq).sum(0),torch.ones(5,device="cuda",dtype=torch.float64))
        n=noise_cpu(selected).cuda().double(); assert torch.equal(c(n,0),n); rep["cubic_stats"]=c.stats()
    report["methods"][method]=rep; print(json.dumps(rep),flush=True)
atomic_json(HERE/"smoke/stage2.json",report)
