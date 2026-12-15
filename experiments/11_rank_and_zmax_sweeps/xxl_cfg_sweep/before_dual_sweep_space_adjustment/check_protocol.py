"""Preflight invariants before any production generation."""
import json
import shutil
import common as c
import torch
import generate_50k_variants as gen

def main():
    protocol = json.loads((c.HERE/'protocol.json').read_text())
    for path,digest in protocol['dependencies'].items():
        assert c.sha(path) == digest, path
    assert c.sha(c.HERE/'shared_manifest.csv') == protocol['manifest_sha256']
    rows = c.rows()
    seeds = [int(rows[i]['noise_seed']) for i in [0,10,20,1000,19999]]
    got = gen.make_initial_noise(seeds,(4,64,64),torch.device('cpu'))
    expected = torch.stack([torch.randn((4,64,64),generator=torch.Generator(device='cpu').manual_seed(s),dtype=torch.float32) for s in seeds]).double()
    assert torch.equal(got,expected)
    guidance = gen.build_guidance('cfg',weight=2.,eta=0.,radius=2.5,beta=-.75,momentum_per='eval')
    dc,du = got[:2],got[2:4]
    first = guidance(dc,du)
    assert torch.allclose(first, du+2*(dc-du))
    original = torch.load(c.XXL/'uncond_stats/basis_0-4.pt',map_location='cpu',weights_only=False)
    guidance(dc,du)
    guidance.reset()
    assert torch.equal(first,guidance(dc,du)), 'CFG momentum reset'
    schedule = gen.base.build_sigma_schedule(32,.002,80.,7.,device='cpu')
    for rank in range(1,6):
        basis = c.HERE/f'assets/basis_0-{rank-1}.pt'
        payload = torch.load(basis,map_location='cpu',weights_only=False)
        assert payload['selected'] == list(range(rank))
        assert torch.equal(payload['U'],original['U'][:,:rank])
        assert torch.equal(payload['mean'],original['mean'])
        u = payload['U'].double()
        assert torch.allclose(u.T@u,torch.eye(rank,dtype=torch.float64),atol=1e-5)
        damp = gen.CubicPCDamping(str(basis),1.,torch.device('cpu'),16384,schedule,list(range(1,32)))
        x = got[:2].clone()
        assert torch.equal(damp(x,0),x)
        before = (x.flatten(1)-damp.mean)@damp.U
        after_x = damp(x,1)
        after = (after_x.flatten(1)-damp.mean)@damp.U
        assert (after.abs() <= before.abs()+1e-6).all()
        assert (after*before >= -1e-6).all()
        delta = (after_x-x).flatten(1)
        assert (delta-(delta@damp.U)@damp.U.T).abs().max() < 1e-5
    assert len(c.tasks()) == 36 and len({t['run'] for t in c.tasks()}) == 36
    free = shutil.disk_usage('/path/to/outputs').free
    assert free > 400_000_000_000, f'Insufficient reserve: {free}'
    c.atomic_json(c.HERE/'preflight.json',dict(status='passed',noise_exact=True,cfg_reset=True,
        basis_and_damping=True,shared_manifest_sha256=protocol['manifest_sha256'],free_bytes=free))
    print('PREFLIGHT PASSED',flush=True)

if __name__ == '__main__':
    main()
