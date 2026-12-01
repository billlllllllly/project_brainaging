"""Independent matrix-oracle audit of generated real-cohort outputs.

Run: python -m coupling_dashboard.audit --results outputs/coupling_dashboard
from src (or set PYTHONPATH=src). The main rebuild/load validation is separate.
"""
import argparse
import json
from pathlib import Path
import zipfile
import xml.etree.ElementTree as ET

import nibabel as nib
import numpy as np
from scipy import stats


def manual_bh(p):
    p=np.asarray(p,float)
    good=np.isfinite(p)
    values=np.where(good,p,1.)
    order=np.argsort(values)
    sorted_q=np.minimum(1.,np.minimum.accumulate((values[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    q=np.empty_like(p);q[order]=sorted_q;q[~good]=np.nan
    return q


def oracle(age, y, stored):
    x=np.column_stack([np.ones(len(age)),(age-65)/10])
    coefficients=np.linalg.lstsq(x,y,rcond=None)[0]
    inverse=np.linalg.inv(x.T@x)
    residual=y-x@coefficients
    leverage=np.einsum('ij,jk,ik->i',x,inverse,x)
    covariance=inverse@(x.T@(((residual/(1-leverage))**2)[:,None]*x))@inverse
    np.testing.assert_allclose([stored['intercept65'],stored['slope10']],coefficients,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose([stored['cov00'],stored['cov01'],stored['cov11']],covariance[[0,0,1],[0,1,1]],rtol=1e-10,atol=1e-14)
    if stored['status']=='ok':
        p=2*stats.norm.sf(abs(coefficients[1]/np.sqrt(covariance[1,1])))
        np.testing.assert_allclose(stored['p'],p,rtol=1e-8,atol=1e-300)
        ci=coefficients[1]+np.array([-1,1])*stats.norm.ppf(.975)*np.sqrt(covariance[1,1])
        np.testing.assert_allclose([stored['ci_low'],stored['ci_high']],ci,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(stored['r'],stats.pearsonr(age,y).statistic,rtol=1e-10,atol=1e-12)


def audit_results(root):
    root=Path(root)
    overview=json.loads((root/'overview.json').read_text(encoding='utf-8'))
    age=np.array([s['age'] for s in overview['subjects']])
    labels=np.load(root/'voxel_labels.npy')
    coords=np.load(root/'voxel_coordinates.npy')
    matrix=np.load(root/'coupling_matrix.npy',mmap_mode='r')
    try:
        selected=[]
        for label in np.unique(labels):
            ix=np.flatnonzero(labels==label)
            selected.extend(ix[np.unique([0,len(ix)//2,len(ix)-1])].tolist())
        with np.load(root/'voxel_statistics.npz') as arrays:
            for i in selected:
                oracle(age,np.asarray(matrix[:,i]),{k:arrays[k][i] for k in arrays.files})
            np.testing.assert_allclose(arrays['q'],manual_bh(arrays['p']),rtol=1e-12,atol=1e-300,equal_nan=True)
            mask=np.zeros(overview['meta']['shape'],dtype=bool);mask[tuple(coords.T)]=True
            for filename,key in [('voxel_age_slope_per10y.nii','slope10'),('voxel_age_pearson_r.nii','r'),
                                 ('voxel_age_p_hc3.nii','p'),('voxel_age_q_fdr.nii','q'),
                                 ('voxel_mean_coupling.nii','mean'),('voxel_valid_n.nii','n')]:
                image=nib.load(root/filename,mmap=False)
                np.testing.assert_allclose(image.affine,overview['meta']['affine'],rtol=0,atol=1e-5)
                values=image.get_fdata()
                np.testing.assert_allclose(values[mask],arrays[key],rtol=0,atol=0,equal_nan=True)
                assert np.isnan(values[~mask]).all(),filename
            significant=nib.load(root/'voxel_age_q_lt005_mask.nii',mmap=False).get_fdata()
            np.testing.assert_array_equal(significant[mask],arrays['q'] < .05)
            assert (significant[~mask] == 0).all()
        with np.load(root/'tract_values.npz') as features:
            regional=[]
            for tract in overview['tracts']:
                j=int(np.flatnonzero(features['labels']==tract['label'])[0])
                for metric in ('mean','median'):
                    oracle(age,features[metric][:,j],tract['stats'][metric])
                    regional.append(tract['stats'][metric])
            np.testing.assert_allclose([s['q'] for s in regional],manual_bh([s['p'] for s in regional]),rtol=1e-12,atol=1e-300,equal_nan=True)
        for tract in overview['tracts']:
            data=json.loads((root/'diagnostics'/f"label_{tract['label']:02}.json").read_text(encoding='utf-8'))
            ecdf=data['voxel_ecdf']
            for g in ecdf['groups']:
                if g['variance'] is not None:
                    np.testing.assert_allclose(np.array(g['sd'])**2,g['variance'],rtol=1e-12,atol=1e-16)
                if g['mean'] is not None:
                    assert g['mean'][0] == 0 and g['mean'][-1] == 1
            assert sum(g['n'] for g in data['subject_mean_distribution']['groups'])==len(age)
        plots=root/'plots'
        pngs=list(plots.glob('*.png')); svgs=list(plots.glob('*.svg'))
        if plots.exists():
            from PIL import Image
            assert len(pngs)==4*len(overview['tracts'])
            assert len(svgs)==len(overview['tracts'])
            for path in pngs:
                with Image.open(path) as image: image.verify()
            for path in svgs: ET.parse(path)
            with zipfile.ZipFile(root/'subject_mean_plots.zip') as archive:
                assert archive.testzip() is None
                assert len(archive.namelist())==3*len(overview['tracts'])+2
        return dict(status='passed',subjects=len(age),voxels=len(coords),
                    independent_hc3_voxels=len(selected),independent_hc3_regional_models=len(regional),
                    manual_bh_families=2,nifti_statistics_verified=7,
                    diagnostic_labels=len(overview['tracts']),pngs_verified=len(pngs),svgs_verified=len(svgs),
                    zip_verified=plots.exists())
    finally:
        matrix._mmap.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit_results(args.results)
    text=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output: args.output.write_text(text,encoding='utf-8')
    print(text)


if __name__=='__main__': main()
