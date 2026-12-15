"""Reanalyse stored samples and project ImageNet references into their fixed basis."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import sys, json, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('/path/to/workspace/Linear_CFG/edm')
LIN = ROOT / 'eigenvectors_linearity/results'
DATA = Path('/path/to/outputs/Covariance_ImageNetGenerated')
IMAGENET = Path('/path/to/datasets/imagenet/ILSVRC/Data/CLS-LOC/train')
sys.path.insert(0, str(ROOT / 'top_eigenvectors_correlation'))
from top_eigenvectors_correlation.preprocessing import load_real_image


def corr(x, y):
    x, y = np.asarray(x), np.asarray(y)
    good = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[good], y[good])[0, 1]) if good.sum() > 2 else np.nan


def distance(x, lo, hi):
    return np.maximum(np.maximum(lo-x, x-hi), 0)


def intervals(a, g, lo, hi):
    dg, da = distance(g, lo, hi), distance(a, lo, hi)
    out = dg > 0
    return dict(n_pred_out=int(out.sum()), pred_out_rate=float(out.mean()),
                actual_out_rate=float((da > 0).mean()),
                return_rate=float((da[out] == 0).mean()) if out.any() else np.nan,
                contraction=float((dg[out]-da[out]).mean()) if out.any() else np.nan,
                new_escape_rate=float(((dg == 0) & (da > 0)).mean()),
                net_out_reduction=float(out.mean()-(da > 0).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-classes', type=int)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / 'reference_projections').mkdir(exist_ok=True)
    torch.set_num_threads(2)
    files = sorted((LIN / 'per_class').glob('class_*_coeffs.npz'))
    if args.max_classes: files = files[:args.max_classes]
    else: assert len(files) == 57
    synsets = sorted(p for p in IMAGENET.iterdir() if p.is_dir() and p.name.startswith('n'))
    permutation = np.random.default_rng(20260909).permutation(10000)
    train, test = permutation[:5000], permutation[5000:]
    rows, bounds_rows, audit = [], [], []
    for count, path in enumerate(files, 1):
        c = int(path.name.split('_')[1])
        with np.load(path) as z:
            q_all = z['alignment'].astype(float)
            a_all = z['coeff_gen'][:, :20].astype(float)
            heun = z['coeff_pred'][:, :20].astype(float)
        with np.load(LIN / f'basis_cache/class_{c:03d}.npz') as z:
            u = z['u_top'][:, :20].astype(np.float32)
            lam = z['lam_top'][:20].astype(float)
        mu = torch.load(DATA/f'class_{c}/mean.pt', map_location='cpu', weights_only=True).numpy().reshape(-1)
        cfg = json.loads((DATA/f'class_{c}/cfg_samples/config.json').read_text())
        summary = json.loads((LIN/f'per_class/class_{c:03d}_summary.json').read_text())
        sigma = float(summary['sigma_t'])
        assert len(a_all) == 10000 and sigma == 80
        q = q_all[:, :20]
        mu_proj = mu @ u
        g = (sigma*q-mu_proj)*np.sqrt(lam/(lam+sigma*sigma))
        raw = np.load(DATA/f'class_{c}/cfg_samples/cfg/w1/final.npy', mmap_mode='r')
        check = (raw[:8].astype(np.float32).reshape(8, -1)-mu) @ u
        error = float(np.max(np.abs(check-a_all[:8])))
        assert error < 0.001, (c, error)
        real_file = out/f'reference_projections/class_{c:03d}.npz'
        if real_file.exists():
            with np.load(real_file) as z: real = z['coefficients'].astype(float)
        else:
            real_paths = sorted(p for p in synsets[c].iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'})
            pieces = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start in range(0, len(real_paths), 128):
                    images = np.stack(list(pool.map(load_real_image, real_paths[start:start+128])))
                    pieces.append((images.reshape(len(images), -1)-mu) @ u)
            real = np.concatenate(pieces).astype(float)
            np.savez_compressed(real_file, coefficients=real, eigenvalues=lam, mu_projection=mu_proj,
                                basis_source=str(LIN/f'basis_cache/class_{c:03d}.npz'),
                                synset=synsets[c].name, filenames=np.array([p.name for p in real_paths]))
        assert np.isfinite(real).all() and np.isfinite(a_all).all() and np.isfinite(q_all).all()
        z50 = np.column_stack([np.ones(10000), q_all])
        multicoef = np.linalg.lstsq(z50[train], a_all[train]/np.sqrt(lam), rcond=None)[0]
        multihat = z50[test] @ multicoef
        for i in range(20):
            s = np.sqrt(lam[i])
            x, y, gp = q[:,i], a_all[:,i]/s, g[:,i]/s
            xp = np.column_stack([np.ones(len(x)), x, x*x-1, x*x*x-3*x])
            cf = np.linalg.lstsq(xp[train], y[train], rcond=None)[0]
            lf = np.linalg.lstsq(xp[train,:2], y[train], rcond=None)[0]
            yp, yl = xp[test]@cf, xp[test,:2]@lf
            yt, gt, xt = y[test], gp[test], x[test]
            sst = np.mean((yt-yt.mean())**2)
            full_r2 = corr(x,y)**2
            beta = np.cov(gp,y,ddof=0)[0,1]/np.var(gp)
            identity_error = abs(np.var(y)/np.var(gp)-beta*beta/full_r2)
            tail = np.abs(xt) >= np.quantile(np.abs(xt), .99)
            gtail = np.abs(gt) >= np.quantile(np.abs(gt), .99)
            sign = np.sign(xt)
            resid = yt-yl
            null_gap = []
            rng = np.random.default_rng(42000+i)
            for repeat in range(100):
                null = yl + resid[rng.permutation(len(resid))]
                null_gap.append(np.mean(np.abs(null[tail])-np.abs(yl[tail])))
            row = dict(class_idx=c,rank=i+1,n_real=len(real),lambda_value=lam[i],
                       r2=full_r2,r2_train=corr(x[train],y[train])**2,
                       beta_ode=beta,variance_ratio=np.var(y)/np.var(gp),identity_error=identity_error,
                       init_ratio=1+lam[i]/sigma**2,variance_over_lambda=np.var(y),
                       quadratic=cf[2],cubic=cf[3],cubic_over_linear=cf[3]/cf[1],
                       r2_linear_test=1-np.mean((yt-yl)**2)/sst,
                       delta_r2_cubic_test=(np.mean((yt-yl)**2)-np.mean((yt-yp)**2))/sst,
                       delta_r2_multilinear_test=(np.mean((yt-yl)**2)-np.mean((yt-multihat[:,i])**2))/sst,
                       tail_gap_gaussian=np.mean(np.abs(yt[gtail])-np.abs(gt[gtail])),
                       tail_inward_fraction=np.mean(np.abs(yt[gtail])<=np.abs(gt[gtail])),
                       tail_signed_residual_affine=np.mean(sign[tail]*resid[tail]),
                       tail_cubic_correction=np.mean(sign[tail]*(yp[tail]-yl[tail])),
                       tail_gap_affine=np.mean(np.abs(yt[tail])-np.abs(yl[tail])),
                       tail_gap_affine_shuffle=np.mean(null_gap),
                       tail_extra_inward=np.mean(null_gap)-np.mean(np.abs(yt[tail])-np.abs(yl[tail])))
            rows.append(row)
            for name, quantiles in [('minmax',(0,1)),('q005_q995',(.005,.995))]:
                lo,hi=np.quantile(real[:,i]/s,quantiles)
                for baseline,pred in [('gaussian',gt),('affine',yl)]:
                    metrics=intervals(yt,pred,lo,hi)
                    null_return=[];null_contract=[];null_out=[]
                    rng=np.random.default_rng(123400+i)
                    for repeat in range(50):
                        null=yl+resid[rng.permutation(len(resid))]
                        nm=intervals(null,pred,lo,hi)
                        null_return.append(nm['return_rate']);null_contract.append(nm['contraction']);null_out.append(nm['actual_out_rate'])
                    bounds_rows.append(dict(class_idx=c,rank=i+1,interval=name,baseline=baseline,lower=lo,upper=hi,
                                            **metrics,shuffle_return=np.mean(null_return),shuffle_contraction=np.mean(null_contract),
                                            shuffle_actual_out=np.mean(null_out)))
        audit.append(dict(class_idx=c,n_generated=len(a_all),n_reference=len(real),raw_projection_max_error=error,
                          basis_orthogonality_max_error=float(np.max(np.abs(u.T@u-np.eye(20)))),
                          sigma_t=sigma,synset=synsets[c].name))
        pd.DataFrame(rows).to_csv(out/'per_class_mode.csv',index=False)
        pd.DataFrame(bounds_rows).to_csv(out/'per_class_range.csv',index=False)
        print(f'Finished {count}/{len(files)} class {c}; real={len(real)}',flush=True)
    frame=pd.DataFrame(rows); ranges=pd.DataFrame(bounds_rows)
    rank=frame.groupby('rank').mean(numeric_only=True).drop(columns=['class_idx'])
    rank['negative_cubic_classes']=frame.assign(negative=frame.cubic<0).groupby('rank').negative.sum()
    rank.to_csv(out/'rank_summary.csv')
    ranges.groupby(['interval','baseline','rank']).mean(numeric_only=True).to_csv(out/'range_summary.csv')
    associations=[]
    for label,response in [('cubic','cubic_over_linear'),('extra_inward','tail_extra_inward')]:
        for r,sub in frame.groupby('rank'):
            associations.append(dict(outcome=label,rank=r,n=len(sub),spearman=spearmanr(1-sub.r2_train,sub[response]).statistic))
    for (interval,baseline,r),sub in ranges.groupby(['interval','baseline','rank']):
        joined=sub.merge(frame[['class_idx','rank','r2_train']],on=['class_idx','rank'])
        for response in ['return_rate','net_out_reduction']:
            valid=joined[['r2_train',response]].dropna()
            varying=len(valid)>2 and valid.r2_train.nunique()>1 and valid[response].nunique()>1
            rho=spearmanr(1-valid.r2_train,valid[response]).statistic if varying else np.nan
            associations.append(dict(outcome=f'{interval}_{baseline}_{response}',rank=r,n=len(valid),spearman=rho))
    pd.DataFrame(associations).to_csv(out/'within_rank_associations.csv',index=False)
    manifest=dict(classes=[int(p.name.split('_')[1]) for p in files],n_classes=len(files),modes=20,
                  train_seeds=train.tolist(),test_seeds=test.tolist(),seed=20260909,
                  basis='stored generated-data covariance basis; real references projected into identical basis',
                  reference='all available ImageNet training images per selected class; empirical intervals',
                  source=str(LIN),audits=audit,identity_max_error=float(frame.identity_error.max()),
                  uncertainty='Descriptive class-macro statistics; shared seed dependence and finite reference uncertainty remain.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
    axes[0,0].plot(rank.index,rank.r2,'o-');axes[0,0].set(ylabel='Squared correlation',title='Initial-noise alignment')
    axes[0,1].plot(rank.index,rank.cubic_over_linear,'o-');axes[0,1].axhline(0,color='k',lw=.6);axes[0,1].set(ylabel='Cubic / linear coefficient',title='Signed curvature')
    axes[1,0].plot(rank.index,rank.tail_gap_gaussian,'o-',label='Actual minus Gaussian');axes[1,0].plot(rank.index,rank.tail_extra_inward,'o-',label='Extra inward effect vs shuffled residual');axes[1,0].axhline(0,color='k',lw=.6);axes[1,0].legend(fontsize=8);axes[1,0].set(ylabel='Coefficient / sqrt(eigenvalue)',title='Top 1% held-out tail')
    rs=ranges[(ranges.interval=='q005_q995')&(ranges.baseline=='gaussian')].groupby('rank').mean(numeric_only=True)
    axes[1,1].plot(rs.index,rs.pred_out_rate*100,'o-',label='Gaussian');axes[1,1].plot(rs.index,rs.actual_out_rate*100,'o-',label='Actual');axes[1,1].plot(rs.index,rs.shuffle_actual_out*100,'o-',label='Affine + shuffled residual');axes[1,1].legend(fontsize=8);axes[1,1].set(ylabel='Outside reference interval (%)',title='Training 0.5%-99.5% interval')
    for ax in axes.flat: ax.set_xlabel('Mode rank');ax.grid(alpha=.2)
    fig.savefig(out/'summary.png',dpi=180);plt.close(fig)
    print(rank[['r2','variance_ratio','cubic_over_linear','negative_cubic_classes','delta_r2_cubic_test','tail_gap_gaussian','tail_extra_inward']].to_string(),flush=True)


if __name__=='__main__': main()
