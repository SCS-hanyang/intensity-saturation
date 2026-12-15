"""Freeze new experiment and check the exact shared seeds, bases and references."""
import json
import shutil
import tarfile
import common as c
import torch
import generate_50k_variants as gen

def main():
    manifest=c.ROOT/'shared_manifest.csv';source=c.ROOT.parent/'apg_sweep/shared_manifest.csv'
    if manifest.exists():assert manifest.read_bytes()==source.read_bytes()
    else:shutil.copyfile(source,manifest)
    rows=c.rows();schedule=gen.base.build_sigma_schedule(32,.002,80.,7.,device='cpu')
    assert abs(float(schedule[13])-4.999111350343298)<1e-10
    assert abs(float(schedule[20])-.5977004233529077)<1e-10
    seeds=[int(rows[i]['noise_seed']) for i in [0,10,20,1000,19999]]
    noise=gen.make_initial_noise(seeds,(4,64,64),torch.device('cpu'))
    expected=torch.stack([torch.randn((4,64,64),generator=torch.Generator().manual_seed(s),dtype=torch.float32) for s in seeds]).double()
    assert torch.equal(noise,expected)
    for rank in range(1,6):
        path=c.EDM/f'edm2-img512-s-uncond/basis_0-{rank-1}.pt'
        data=torch.load(path,map_location='cpu',weights_only=False)
        assert data['selected']==list(range(rank))
        u=data['U'].double();assert torch.allclose(u.T@u,torch.eye(rank,dtype=torch.float64),atol=1e-5)
        for active in [list(range(1,32)),list(range(13,20))]:
            damp=gen.CubicPCDamping(str(path),1.,torch.device('cpu'),16384,schedule,active)
            assert torch.equal(damp(noise,0),noise)
            before=(noise.flatten(1)-damp.mean)@damp.U
            after=(damp(noise,active[0]).flatten(1)-damp.mean)@damp.U
            assert (after.abs()<=before.abs()+1e-6).all() and (after*before>=-1e-6).all()
    deps=[c.COND,c.UNCOND,c.REAL,c.DINO_REAL,c.OLD/'evaluation_balanced20k/official_fid_stats.npz',
          c.DINO_CACHE/'checkpoints/dinov2_vitl14_pretrain.pth']
    deps += [c.EDM/f'edm2-img512-s-uncond/basis_0-{r}.pt' for r in range(5)]
    deps += [c.EDM/x for x in ['generate_50k_variants.py','analyze_black_bg_real_edm2.py','metrics_common.py',
                              'training/encoders.py','evaluate_hps_clipiqa.py']]
    deps += [c.OLD/x for x in ['evaluate_10k.py','evaluate_kid.py']]
    deps += [c.BENCHMARK/'FDG/fdg_guidance.py',c.BENCHMARK/'FDG/fdg_common.py',
             c.BENCHMARK/'CFG_rescale_EP_CFG/guidance.py',c.BENCHMARK/'CFG_rescale_EP_CFG/selection.json']
    deps += list(c.ROOT.glob('*.py'))+list(c.ROOT.glob('*.sh'))+[c.ROOT/'visual_review.json',c.ROOT/'assets/lpips_alex_v01.pth']
    protocol=dict(model='EDM2-S ImageNet-512',methods=c.METHODS,settings={m:c.settings(m) for m in c.METHODS},
        tasks={m:c.tasks(m) for m in c.METHODS},images_per_setting=20000,total_images=2880000,
        manifest_sha256=c.sha(manifest),output_root=str(c.IMAGE_ROOT),
        sampler=dict(kind='Heun',steps=32,sigma_min=.002,sigma_max=80.,rho=7.,state_dtype='float64',network_input_dtype='float32',tf32=True),
        tuning=dict(hardware='A40',concurrency=4,batches=[32,64,128,256,512],same_batch_reference_exact=True,
                    selection='User-authorized speed priority with infrequent large paired-image changes; fastest eligible batch per method',
                    review_file=str(c.ROOT/'visual_review.json')),
        migration='Frozen batch/seeds/settings; validate destination against A40 paired reference before resume',
        cleanup='Only new method PNGs after all 36 complete metrics/HPS, artifact validation and examples retained',
        dependencies={str(p):c.sha(p) for p in deps})
    dest=c.ROOT/'protocol.json'
    if dest.exists():assert json.loads(dest.read_text())==protocol, 'Protocol already frozen'
    else:c.atomic_json(dest,protocol)
    for method in c.METHODS:
        here=c.ROOT/method;here.mkdir(exist_ok=True)
        shutil.copyfile(dest,here/'protocol.json')
    (c.ROOT/'logs').mkdir(exist_ok=True);(c.ROOT/'benchmark').mkdir(exist_ok=True)
    c.atomic_json(c.ROOT/'preflight.json',dict(status='passed',noise_exact=True,bases_and_damping=True,
        manifest_sha256=c.sha(manifest),protocol_sha256=c.sha(dest),initial_free_bytes=shutil.disk_usage('/path/to/outputs').free))
    archive=c.ROOT/'source_snapshot.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(c.ROOT.glob('*.py'))+sorted(c.ROOT.glob('*.sh'))+[dest,manifest]:tar.add(p,arcname=p.name)
    print('PREFLIGHT PASSED: A40 x4, four methods, 144 settings, paired 20k.',flush=True)

if __name__=='__main__':main()
