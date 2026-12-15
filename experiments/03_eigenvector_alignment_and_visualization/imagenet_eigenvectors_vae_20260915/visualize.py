"""Model-faithful VAE decoding of the five actual ImageNet cubic directions."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKL
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/path/to/workspace/imagenet_eigenvectors_vae_20260915/visualize.py').parent
PROJECT=ROOT.parent/'Linear_CFG'
MODELS=[('edm2-s','EDM2-S','EDM2',PROJECT/'edm2/edm2-img512-s-uncond/basis_0-4.pt'),
        ('edm2-xxl','EDM2-XXL','EDM2-XXL',PROJECT/'edm2-xxl/uncond_stats/basis_0-4.pt'),
        ('dit-xl2','DiT-XL/2','DiT-XL/2',PROJECT/'dit-xl2/uncond_stats/basis_0-4.pt')]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def plot(grid,coeffs,values,title,formula,out,name,centered):
    fig,axs=plt.subplots(5,len(coeffs),figsize=(2.7*len(coeffs)+1.4,14.3))
    for k in range(5):
        for j,a in enumerate(coeffs):
            ax=axs[k,j];ax.imshow(grid[k,j],interpolation='none');ax.set(xticks=[],yticks=[])
            for s in ax.spines.values():s.set_visible(False)
            if k==0:ax.set_title('Mean latent' if a==0 else f'{a:+g} SD',fontsize=16,pad=12)
            if j==0:ax.set_ylabel(f'PC{k+1} (index {k})\nλ = {values[k]:.2f}',fontsize=13,labelpad=14)
    fig.suptitle(title+': five damping eigenvectors\n'+('Mean-centered traversal' if centered else 'Isolated latent components'),fontsize=21,y=.985)
    fig.text(.5,.032,formula+'\nStored eigenvector signs; original generation decoder mapping; no per-image normalization.',ha='center',fontsize=11)
    fig.subplots_adjust(left=.13,right=.99,bottom=.085,top=.90,wspace=.025,hspace=.045)
    for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=160,facecolor='white')
    plt.close(fig)

def main():
    slug,title,source_model,basis=MODELS[int(sys.argv[1])]
    out=ROOT/slug;(out/'images').mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(0)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    d=torch.load(basis,map_location='cpu',weights_only=False)
    u,mu,values=d['U'].float(),d['mean'].float().reshape(-1),d['eigenvalues'].float()
    assert u.shape==(16384,5) and mu.shape==(16384,) and d['selected']==list(range(5))
    assert torch.allclose(u.T@u,torch.eye(5),atol=1e-5)
    provenance=json.loads((ROOT.parent/'ris_only_to_cubic_20260915/provenance.json').read_text())
    for r in provenance:
        if r['model']==source_model and 'cubic' in r['method']:
            t=r['config']['treatment']
            np.testing.assert_allclose(values.numpy(),t.get('eigenvalues',t.get('basis_eigenvalues')),rtol=0,atol=1e-6)
            if 'basis_path' in t:assert str(basis)==t['basis_path']
    is_edm=slug.startswith('edm')
    if is_edm:
        sys.path.insert(0,str(PROJECT/'edm2'))
        from training.encoders import StabilityVAEEncoder
        import dnnlib
        encoder=StabilityVAEEncoder();encoder.init(torch.device(device))
        vae=encoder._vae
        snap=Path(dnnlib.make_cache_dir_path('diffusers'))/'models--stabilityai--sd-vae-ft-mse/snapshots/31f26fdeee1355a5c34592e401dd41e45d25a493'
        decode_settings=dict(vae='stabilityai/sd-vae-ft-mse',scale=encoder.scale.tolist(),bias=encoder.bias.tolist(),
                             raw_latent='(z - bias) / scale',display='uint8(255 * clip(VAE output, 0, 1))',
                             implementation=str(PROJECT/'edm2/training/encoders.py'))
    else:
        snap=PROJECT/'dit-xl2/pretrained/DiT-XL-2-512/vae'
        vae=AutoencoderKL.from_pretrained(str(snap),torch_dtype=torch.float32,local_files_only=True).eval().to(device)
        scale=float(vae.config.scaling_factor)
        decode_settings=dict(vae=str(snap),scaling_factor=scale,raw_latent='z / scaling_factor',
                             display='round(255 * clip(VAE output / 2 + 0.5, 0, 1))')
    assert next(vae.parameters()).dtype==torch.float32
    print(title,'decoder ready',device,flush=True)
    @torch.inference_mode()
    def decode(z):
        z=z.reshape(1,4,64,64).to(device)
        if is_edm:
            image=encoder.decode(z)[0].permute(1,2,0).cpu().numpy()
        else:
            y=vae.decode(z/scale,return_dict=False)[0]
            assert torch.isfinite(y).all()
            image=((y[0]/2+.5).clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()
        assert image.shape==(512,512,3) and image.dtype==np.uint8
        return image
    mean_image=None
    for centered,coeffs,name in [(False,[-2,-1,1,2],'isolated_components'),(True,[-2,-1,0,1,2],'mean_centered_traversal')]:
        grid=[]
        for k in range(5):
            row=[]
            for a in coeffs:
                dest=out/'images'/f'{name}_pc{k+1}_a{a:+d}.png'
                if dest.exists():im=np.asarray(Image.open(dest)).copy()
                elif a==0 and mean_image is not None:im=mean_image
                else:im=decode((mu if centered else torch.zeros_like(mu))+a*values[k].sqrt()*u[:,k])
                if a==0:mean_image=im
                Image.fromarray(im).save(dest);row.append(im)
            grid.append(row);print(title,name,k+1,'done',flush=True)
        latent='μ + a √λₖ uₖ' if centered else 'a √λₖ uₖ'
        formula=f'z = {latent}; raw VAE latent = '+('(z − bias) / scale' if is_edm else f'z / {scale}')
        plot(np.asarray(grid),coeffs,values.tolist(),title,formula,out,name,centered)
    for name,z in [('zero_latent',torch.zeros_like(mu))]+[(f'unit_eigenvector_pc{k+1}',u[:,k]) for k in range(5)]:
        dest=out/'images'/f'{name}.png'
        if not dest.exists():Image.fromarray(decode(z)).save(dest)
    weights=sorted(list(snap.glob('*.safetensors'))+list(snap.glob('*.bin')))
    metadata=dict(model=title,basis=str(basis),basis_sha256=sha(basis),eigenvalues=values.tolist(),selected=d['selected'],
                  latent_shape=[4,64,64],decoder_dtype='float32',device=device,decode_settings=decode_settings,
                  vae_weights=[dict(path=str(p),sha256=sha(p)) for p in weights],coefficient_sd=[-2,-1,0,1,2],
                  sign='stored sign; eigenvector signs are arbitrary')
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2))
    print('DONE',title,flush=True)

if __name__=='__main__':main()
