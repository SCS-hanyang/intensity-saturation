"""Summarize paired, held-out effects with class-conditional uncertainty."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd


def demean(a):
    return a-a.mean(axis=0,keepdims=True)-a.mean(axis=1,keepdims=True)+a.mean()


def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);args=p.parse_args();out=args.results
    f=pd.read_csv(out/'per_class_mode.csv');r=pd.read_csv(out/'per_class_range.csv')
    assert len(f)==57*20 and f.groupby('class_idx').size().eq(20).all()
    r['extra_return']=r.return_rate-r.shuffle_return
    r['extra_contraction']=r.contraction-r.shuffle_contraction
    r['excess_out_vs_shuffle']=r.actual_out_rate-r.shuffle_actual_out
    classes=sorted(f.class_idx.unique());rng=np.random.default_rng(81209)
    draws=rng.integers(0,57,size=(2000,57));summary=[]
    def aggregate(frame,label,columns):
        for rank,sub in frame.groupby('rank'):
            sub=sub.set_index('class_idx').reindex(classes)
            for metric in columns:
                v=sub[metric].to_numpy();sampled=v[draws]
                counts=np.isfinite(sampled).sum(axis=1)
                boot=np.divide(np.nansum(sampled,axis=1),counts,
                               out=np.full(len(draws),np.nan),where=counts>0)
                finite=boot[np.isfinite(boot)]
                summary.append(dict(group=label,rank=rank,metric=metric,mean=np.nanmean(v) if np.isfinite(v).any() else np.nan,
                                    ci_low=np.quantile(finite,.025) if len(finite) else np.nan,
                                    ci_high=np.quantile(finite,.975) if len(finite) else np.nan,
                                    n_valid=int(np.isfinite(v).sum())))
    aggregate(f,'mode',['r2','variance_ratio','cubic_over_linear','delta_r2_cubic_test',
                        'delta_r2_multilinear_test','tail_gap_gaussian','tail_extra_inward'])
    for (interval,baseline),sub in r.groupby(['interval','baseline']):
        aggregate(sub,f'{interval}_{baseline}',['pred_out_rate','actual_out_rate','return_rate',
                   'contraction','net_out_reduction','extra_return','extra_contraction','excess_out_vs_shuffle'])
    pd.DataFrame(summary).to_csv(out/'class_bootstrap_summary.csv',index=False)
    reg=[]
    def fit(frame,response,label):
        frame=frame.sort_values(['class_idx','rank'])
        def mat(col): return frame[col].to_numpy().reshape(57,20)
        x=1-mat('r2_train');z=np.log(mat('lambda_value'));y=mat(response)
        assert np.isfinite(y).all()
        def coef(indices):
            xx=np.column_stack([demean(x[indices]).ravel(),demean(z[indices]).ravel()])
            yy=demean(y[indices]).ravel()
            return np.linalg.lstsq(xx,yy,rcond=None)[0][0]
        point=coef(np.arange(57));bs=np.array([coef(d) for d in draws])
        reg.append(dict(outcome=label,coefficient_per_unit_1_minus_r2=point,
                        change_per_0p1_loss=.1*point,ci_low=.1*np.quantile(bs,.025),
                        ci_high=.1*np.quantile(bs,.975),controls='class effects, mode effects, log eigenvalue'))
    fit(f,'tail_extra_inward','tail_extra_inward')
    fit(f,'cubic_over_linear','cubic_over_linear')
    for interval in ['minmax','q005_q995']:
        sub=r[(r.interval==interval)&(r.baseline=='gaussian')].merge(
            f[['class_idx','rank','r2_train','lambda_value']],on=['class_idx','rank'])
        fit(sub,'net_out_reduction',interval+'_net_out_reduction')
        fit(sub,'excess_out_vs_shuffle',interval+'_excess_out_vs_shuffle')
        if sub.extra_return.notna().all():fit(sub,'extra_return',interval+'_extra_return')
    pd.DataFrame(reg).to_csv(out/'adjusted_associations.csv',index=False)
    audit=json.loads((out/'manifest.json').read_text())
    for metric in ['tail_extra_inward','cubic_over_linear']:
        print(metric,'class-mode average',f[metric].mean())
    print('N reference',sum(a['n_reference'] for a in audit['audits']))
    print(pd.DataFrame(reg).to_string(index=False))
    s=pd.DataFrame(summary)
    print(s[(s['group']=='q005_q995_gaussian')&(s['rank'].isin([1,2,5,10,20]))].to_string(index=False))
    print('Class bootstrap intervals condition on the observed shared seeds and training references.')


if __name__=='__main__':main()
