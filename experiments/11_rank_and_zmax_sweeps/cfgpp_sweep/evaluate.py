"""Same real reference, Inception/DINO preprocessing, KID draws as CFG sweep."""
import argparse
import gc
import json
import os
import socket
import time
os.environ['XFORMERS_DISABLED'] = '1'
import common as c
import numpy as np
import torch
import evaluate_10k as core
import evaluate_kid as kid
mc = core.mc

@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', type=int, required=True)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    task = c.tasks()[a.task]
    run = c.OUT/task['run']
    config = json.loads((run/'config.json').read_text())
    manifest = c.rows()
    if a.smoke:
        manifest = [r for r in manifest if (run/r['image']).is_file()][:512]
        assert len(manifest) >= 32
    else:
        assert config['status'] == 'complete'
        assert len(list((run/'images').glob('*/*.png'))) == 20000
    paths = [run/r['image'] for r in manifest]
    assert all(p.is_file() for p in paths)
    work = c.HERE/('_smoke' if a.smoke else 'results')/task['run']
    work.mkdir(parents=True, exist_ok=True)
    provenance = dict(protocol_sha256=c.sha(c.HERE/'protocol.json'), config_sha256=c.sha(run/'config.json'),
                      manifest_sha256=c.sha(run/'manifest.csv'), evaluator_sha256=c.sha(__file__),
                      real_inception_sha256=c.sha(c.REAL), real_dino_sha256=c.sha(c.DINO_REAL),
                      images_sha256=__import__('hashlib').sha256(json.dumps([
                          (r['image'],p.stat().st_size,p.stat().st_mtime_ns) for r,p in zip(manifest,paths)]).encode()).hexdigest())
    dest = work/'metrics.json'
    if dest.exists():
        assert json.loads(dest.read_text())['provenance'] == provenance
        print('Evaluation already complete', task['run'], flush=True)
        return
    started = time.time()
    detector = mc.InceptionV3Detector()
    fake, pixels = core.extract(paths, detector)
    assert fake.shape == (len(paths),2048) and torch.isfinite(fake).all()
    torch.save(fake.cpu(), work/'inception_features.pt')
    del detector
    real = torch.load(c.REAL, map_location='cpu', weights_only=False)['features'].cuda()
    assert real.shape == (20000,2048)
    fa = mc.FeatureAccumulator(2048,torch.device('cuda')); fa.add(fake)
    ra = mc.FeatureAccumulator(2048,torch.device('cuda')); ra.add(real)
    fs = fa.finalize(); rs = ra.finalize()
    official = np.load(c.OLD/'evaluation_balanced20k/official_fid_stats.npz')
    fid = mc.frechet_distance(*fs,*rs)
    fid_official = mc.frechet_distance(*fs,official['mu'],official['sigma'])
    real_radii = mc.kth_nn_radii(real,k=3)
    fake_radii = mc.kth_nn_radii(fake,k=3)
    precision = mc.fraction_covered(fake,real,real_radii)
    recall = mc.fraction_covered(real,fake,fake_radii)
    rng = np.random.default_rng(kid.SEED)
    subset_size = min(1000,len(paths))
    indices = [(rng.choice(len(paths),subset_size,replace=False),rng.choice(20000,subset_size,replace=False)) for _ in range(100)]
    indices_sha = __import__('hashlib').sha256(np.asarray(indices).tobytes()).hexdigest()
    if not a.smoke:
        old = json.loads((c.OLD/'results/cfg_cubic_pcs0-0_z1.json').read_text())
        assert indices_sha == old['provenance']['subset_indices_sha256']
    real_kernel = kid.kernel(real.double(),real.double())
    full, values = kid.scores(fake,real,real_kernel,indices)
    np.savez_compressed(work/'pixels.npz', pixel_metrics=pixels,
        columns=np.array(['f_white','f_black','saturation','contrast']),
        index=np.array([int(r['index']) for r in manifest]),
        noise_seed=np.array([int(r['noise_seed']) for r in manifest]),
        class_idx=np.array([int(r['class_idx']) for r in manifest]))
    np.savez_compressed(work/'kid_subsets.npz',kid=values)
    fext = pixels[:,0]+pixels[:,1]
    metrics = dict(**task, n_images=len(paths), cfgpp_lambda=1.22, fid=fid, fid_official=fid_official,
        precision=precision, recall=recall, kid=float(values.mean()), kid_std=float(values.std()),
        kid_x1000=float(values.mean()*1000), kid_std_x1000=float(values.std()*1000), kid_full=full,
        eca10=float(np.maximum(fext-.1,0).mean()), saturation=float(pixels[:,2].mean()),
        contrast=float(pixels[:,3].mean()), cr10=float((fext>.1).mean()), mean_f_ext=float(fext.mean()))
    del fake,real,fa,ra,real_kernel,fake_radii,real_radii
    gc.collect(); torch.cuda.empty_cache()
    detector = mc.DINOv2Detector.__new__(mc.DINOv2Detector)
    detector.resize_mode = 'torch'
    detector.model = torch.hub.load(str(c.DINO_CACHE/'facebookresearch_dinov2_main'),
                                   'dinov2_vitl14',source='local',pretrained=False)
    checkpoint = c.DINO_CACHE/'checkpoints/dinov2_vitl14_pretrain.pth'
    detector.model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    detector.model.eval().requires_grad_(False).cuda()
    acc = mc.FeatureAccumulator(1024,torch.device('cuda'))
    parts = []
    for i,im in enumerate(mc.make_loader([str(p) for p in paths],64,4)):
        feat = detector(im.cuda().permute(0,3,1,2).contiguous()).float()
        assert feat.shape[1] == 1024 and torch.isfinite(feat).all()
        acc.add(feat); parts.append(feat.cpu())
        if i%40 == 0:
            print('DINO',min((i+1)*64,len(paths)),flush=True)
    torch.save(torch.cat(parts),work/'dinov2_features.pt')
    mu,sigma = acc.finalize()
    np.savez(work/'dinov2_stats.npz',mu=mu,sigma=sigma,n=acc.n)
    reference = np.load(c.DINO_REAL)
    metrics['fd_dinov2'] = mc.frechet_distance(mu,sigma,reference['mu'],reference['sigma'])
    assert all(np.isfinite(v) for k,v in metrics.items() if isinstance(v,(int,float)))
    c.atomic_json(dest, dict(metrics=metrics, provenance=provenance,
        protocol={'smoke_only':a.smoke,'reference':'same balanced real20k as CFG',
                  'kid_subsets':100,'kid_subset_size':subset_size,'kid_seed':kid.SEED,
                  'kid_indices_sha256':indices_sha,'kid_std':'subset SD, not CI',
                  'precision_recall_k':3,'dino':'ViT-L/14 1024-d CLS, float32, torch bicubic antialias',
                  'dino_checkpoint_sha256':c.sha(checkpoint),
                  'eca10':'mean(max(f_white+f_black-.1,0)); all RGB>=249 or all RGB<=6',
                  'pairing':'all CFG++ methods and historical CFG cubic share class/seed pairs'},
        env=dict(seconds=time.time()-started,host=socket.gethostname(),gpu=torch.cuda.get_device_name(),torch=torch.__version__)))
    print('EVALUATED',json.dumps(metrics),flush=True)

if __name__ == '__main__':
    main()
