import argparse,json,shutil
import numpy as np
import torch
import experiment as e

def compare(a,b):
    u=a['vectors'][:,:5];v=b['vectors'][:,:5]
    cross=u.T@v
    pc=np.clip(np.linalg.svd(cross,compute_uv=False),0,1)
    coeff=u.T@a['mean'];diff=u.T@(b['mean']-a['mean'])
    return dict(same_rank_abs_cosines=np.abs(cross.diagonal()).tolist(),
                min_same_rank_cosine=float(np.abs(cross.diagonal()).min()),
                overlap=float(np.mean(pc**2)),maximum_principal_angle_degrees=float(np.degrees(np.arccos(pc[-1]))),
                max_eigenvalue_relative_change=float(np.max(np.abs(b['eigenvalues'][:5]/a['eigenvalues'][:5]-1))),
                fixed_top5_mean_projection_relative_change=float(np.linalg.norm(diff)/max(np.linalg.norm(coeff),1e-30)))

def passes(m,rule):
    return m['min_same_rank_cosine']>=rule['threshold'] if rule['metric']=='individual_cosine' else m['overlap']>=rule['threshold']

def main():
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,required=True);a=p.parse_args();sig=e.check()
    rule=e.protocol()['stopping_rule'];out=e.ROOT/'statistics'/f'n{a.n}'
    full=np.load(out/'full/basis_top6.npz');even=np.load(out/'even/basis_top6.npz');odd=np.load(out/'odd/basis_top6.npz')
    split=compare(even,odd);prev=None
    position=e.STAGES.index(a.n)
    if position:
        previous=np.load(e.ROOT/'statistics'/f'n{e.STAGES[position-1]}'/'full/basis_top6.npz')
        prev=compare(previous,full)
    accepted=prev is not None and passes(prev,rule) and passes(split,rule)
    result=dict(n=a.n,signature=sig,rule=rule,independent_halves=split,previous_nested_stage=prev,passed=accepted,
                interpretation='Empirical stability, not an error bound against unknown population eigenvectors.')
    e.atomic(out/'convergence.json',result)
    if accepted:
        torch.save(dict(U=torch.from_numpy(full['vectors'][:,:5].copy()),mean=torch.from_numpy(full['mean']),
                        eigenvalues=torch.from_numpy(full['eigenvalues'][:5].copy()),selected=list(range(5)),
                        shrink_pcs='0-4',n=a.n,source_mean=str(out/'full/basis_top6.npz'),
                        source_covariance=str(out/'full/covariance.npy')),e.BASIS)
        e.atomic(e.ROOT/'statistics/selection.json',dict(**result,basis_sha256=e.sha(e.BASIS),basis_path=str(e.BASIS)))
        original=torch.load(e.PAPER/'assets/bases/edm2-s.pt',map_location='cpu',weights_only=False)
        baseline=dict(mean=original['mean'].double().numpy(),vectors=original['U'].double().numpy(),eigenvalues=original['eigenvalues'].double().numpy())
        e.atomic(e.ROOT/'statistics/generated_vs_real.json',compare(baseline,full))
    elif a.n==max(e.STAGES):
        e.atomic(e.ROOT/'statistics/selection.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
