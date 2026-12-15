"""Projected-mean plug-in MSE, including generated-to-real bias, using full Cg."""
import json
import time
import numpy as np
import torch
from run import ROOT, COV, GEN, CLASSES, save


def main():
    torch.set_num_threads(4)
    rows=[]
    start=time.time()
    for c in CLASSES:
        p=GEN/f'class_{c}'
        z=np.load(COV/'results'/f'class_{c:03d}'/'statistics.npz')
        old=json.loads((COV/'results'/f'class_{c:03d}'/'complete.json').read_text())['generated_inputs']
        for name in ['mean.pt','covariance.pt']:
            st=(p/name).stat()
            assert st.st_size==old[name]['bytes'] and st.st_mtime_ns==old[name]['mtime_ns']
        mu=torch.load(p/'mean.pt',map_location='cpu',weights_only=True).double().numpy()
        np.testing.assert_array_equal(mu,z['generated_mean'])
        u,s,vh=torch.load(p/'covariance.pt',map_location='cpu',weights_only=True,mmap=True)
        np.testing.assert_array_equal(s.double().numpy(),z['generated_values'])
        v=z['real_vectors'][:,:5].copy();v/=np.linalg.norm(v,axis=0)
        rt=torch.tensor(v,dtype=u.dtype)
        left=(u.T@rt).double();right=(vh@rt).double()
        cp=(left.T@(s.double()[:,None]*right)).numpy()
        asym=float(np.max(np.abs(cp-cp.T)))
        cp=(cp+cp.T)/2
        assert np.linalg.eigvalsh(cp).min()>0
        a=v.T@z['real_mean'];b=v.T@mu
        denominator=float(a@a)
        bias2=float(np.sum((b-a)**2)/denominator)
        var=float(np.trace(cp)/denominator)
        row=dict(class_id=c,relative_bias_floor=float(np.sqrt(bias2)),
                 relative_mse_bias_squared=bias2,relative_mse_variance_constant=var,
                 projected_covariance_antisymmetry_max=asym,
                 real_mean_coefficients=a.tolist(),generated_mean_on_real_basis=b.tolist(),
                 generated_variances_on_real_basis=cp.diagonal().tolist(),
                 covariance_source_sha256_prior_audit=old['covariance.pt']['sha256'],
                 original_file_metadata_unchanged=True)
        for eps in [.2,.1,.05]:
            row[f'n_for_rms_{eps}']=var/(eps*eps-bias2) if eps*eps>bias2 else None
        rows.append(row)
        print(json.dumps(dict(c=c,seconds=round(time.time()-start,1),bias_floor=row['relative_bias_floor'])),flush=True)
        del u,s,vh
    save(ROOT/'mean_bias_theory.json',dict(
        definition='E ||U_real^T(mean_n - mean_real)||² / ||U_real^T mean_real||² = bias² + variance_constant/n. Plug-in iid generated population moments from stored 50k estimate. No Gaussian assumption for the mean formula; reference fixed.',
        caveat='Finite estimated moments, not a rigorous population guarantee; original covariance source audited SHA256 reused only after matching exact size and mtime and checking mean and all eigenvalues.',
        classes=rows))


if __name__=='__main__':main()
