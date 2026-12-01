from pathlib import Path
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np
from scipy import stats

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))
from voxel_age_association import association_voxels,run
from voxel_age_association_report import make_metrics, method_summary


class AgeAssociationTests(unittest.TestCase):
    def test_hc3_against_matrix_oracle_with_missing_and_heteroskedasticity(self):
        ages=np.array([50,50,55,60,65,70,75,80,85,90,91,92.])
        values=np.column_stack([.8+.006*(ages-65)+np.array([.01,-.04,.02,.03,-.07,.01,.12,-.1,.14,-.2,.15,-.3]),
                                .9-.004*(ages-65)+np.sin(np.arange(len(ages)))*.07])
        values[0,1]=0;values[3,1]=np.nan;values[6,1]=np.inf
        result=association_voxels(values,ages)
        for j in range(2):
            valid=np.isfinite(values[:,j])&(values[:,j]!=0)
            a,y=ages[valid],values[valid,j]
            x=np.column_stack([np.ones(len(a)),(a-65)/10])
            b=np.linalg.lstsq(x,y,rcond=None)[0]
            inverse=np.linalg.inv(x.T@x);residual=y-x@b
            h=np.einsum('ij,jk,ik->i',x,inverse,x)
            covariance=inverse@x.T@np.diag(residual**2/(1-h)**2)@x@inverse
            se=np.sqrt(covariance[1,1]);p=2*stats.t.sf(abs(b[1]/se),len(a)-2)
            self.assertAlmostEqual(result['slope_decade'][j],b[1],places=12)
            self.assertAlmostEqual(result['intercept_age65'][j],b[0],places=12)
            self.assertAlmostEqual(result['hc3_se_decade'][j],se,places=12)
            self.assertAlmostEqual(result['regression_p'][j],p,places=12)
            self.assertAlmostEqual(result['pearson_r'][j],stats.pearsonr(a,y).statistic,places=12)
            self.assertAlmostEqual(result['r_squared'][j],result['pearson_r'][j]**2,places=12)
            self.assertLess(result['slope_ci95_low'][j],b[1])
            self.assertGreater(result['slope_ci95_high'][j],b[1])
        self.assertEqual(result['n'].tolist(),[12,9])

    def test_spearman_average_ties_and_pairwise_age_reranking(self):
        ages=np.array([50,50,55,60,60,70,80,90.])
        values=np.array([[1.,1.],[2.,0.],[2.,3.],[3.,2.],[4.,np.nan],[2.,4.],[5.,5.],[4.,6.]])
        result=association_voxels(values,ages)
        for j in range(2):
            valid=np.isfinite(values[:,j])&(values[:,j]!=0)
            reference=stats.spearmanr(ages[valid],values[valid,j])
            self.assertAlmostEqual(result['spearman_rho'][j],reference.statistic,places=12)
            self.assertAlmostEqual(result['spearman_p'][j],reference.pvalue,places=12)

    def test_untestable_cases_preserve_nan_and_reason(self):
        ages=np.array([50,50,50,60,70,80.])
        values=np.zeros((6,5));values[:,0]=.1;values[:3,1]=[1,2,3]
        values[:2,2]=[1,2];values[:,3]=ages/50;values[:4,4]=[1,2,3,4]
        result=association_voxels(values,ages)
        self.assertEqual(result['regression_status'][0],'constant_consistency')
        self.assertEqual(result['regression_status'][1],'constant_age')
        self.assertEqual(result['regression_status'][2],'insufficient_n')
        self.assertEqual(result['regression_status'][3],'zero_residual_variance')
        self.assertEqual(result['regression_status'][4],'unit_leverage')
        self.assertTrue(np.isnan(result['regression_p']).all())
        self.assertAlmostEqual(result['spearman_rho'][3],1)

    def test_directional_summary_uses_tested_denominator(self):
        a=dict(regression_q=np.array([.001,.02,.8,np.nan]),slope_decade=np.array([.2,-.1,.3,np.nan]))
        s=method_summary(a,np.arange(4),'regression','slope_decade')
        self.assertEqual(s['significant_positive'],1);self.assertEqual(s['significant_negative'],1)
        self.assertEqual(s['nonsignificant'],1);self.assertEqual(s['untestable_voxels'],1)
        self.assertEqual(s['significant_fraction'],2/3)

    def test_synthetic_two_label_end_to_end(self):
        with tempfile.TemporaryDirectory(dir=PROJECT/'tests') as directory:
            root=Path(directory);data=root/'data';data.mkdir()
            atlas=np.zeros((5,5,5),dtype=np.int16);atlas[1:3,1:3,1:3]=1;atlas[3,3,3]=2
            affine=np.diag([-2.,2.,2.,1.]);affine[0,3]=90
            atlas_path=root/'atlas.nii.gz';nib.save(nib.Nifti1Image(atlas,affine),atlas_path)
            xml=root/'labels.xml';xml.write_text('<atlas><data><label index="1">One</label><label index="2">Two</label></data></atlas>')
            ages=[50,52,55,60,64,68,70,73,79,80,87,91]
            age_csv=root/'ages.csv';age_csv.write_text('subject_id,label\n'+''.join(f'ACN{i:03},{age}\n' for i,age in enumerate(ages)))
            for i,age in enumerate(ages):
                volume=np.zeros(atlas.shape)
                volume[atlas>0]=.3+.003*age+np.sin(i+np.arange(9))*.08
                nib.save(nib.Nifti1Image(volume,affine),data/f'sub-ACN{i:03}.nii.gz')
            output=root/'output';arrays,meta=run(data,age_csv,atlas_path,xml,output,labels=[1,2],dpi=25)
            self.assertEqual(meta['subjects'],12)
            self.assertEqual(meta['correction_family_sizes'],dict(regression=9,spearman=9))
            for prefix in ('regression','spearman'):
                np.testing.assert_allclose(arrays[prefix+'_q'],stats.false_discovery_control(arrays[prefix+'_p'],method='bh'))
            self.assertEqual(len(list((output/'plots').glob('*.jpg'))),2)
            self.assertTrue((output/'overview.jpg').is_file())
            self.assertEqual({p.suffix for p in output.rglob("*") if p.is_file()}, {".jpg"})
            np.testing.assert_array_equal(arrays['coordinates_mm'],nib.affines.apply_affine(affine,arrays['coordinates_ijk0']))
            metrics = make_metrics(arrays)
            self.assertEqual(metrics['pearson_r']['q_field'],'regression_q')
            self.assertEqual(metrics['spearman_rho']['q_field'],'spearman_q')


if __name__=='__main__':
    unittest.main()
