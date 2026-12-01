from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from voxel_top_pca import age_groups,select_top,fit_pca,three_group_welch


class TopPcaTests(unittest.TestCase):
    def test_age_boundaries_and_70_plus_merge(self):
        np.testing.assert_array_equal(age_groups([50,59.9,60,69.9,70,79,80,91]),
                                      ['50-59','50-59','60-69','60-69','70+','70+','70+','70+'])
        for invalid in ([49],[np.nan]):
            with self.assertRaises(ValueError):age_groups(invalid)

    def test_top_fraction_ceiling_and_explicit_tie_order(self):
        q=[.01,.01,.001,.01,.5,np.nan]
        p=[.004,.002,.0001,.002,.4,np.nan]
        chosen,meta=select_top(q,p,.5)
        np.testing.assert_array_equal(chosen,[2,1,3])
        self.assertEqual(meta['eligible_voxels'],5)
        self.assertEqual(meta['selected_voxels'],3)
        self.assertEqual(meta['cutoff_q_total_ties'],3)
        self.assertEqual(meta['cutoff_q_selected_ties'],2)

    def test_mean_imputation_scaling_and_constant_exclusion(self):
        values=np.array([[1,2,.1,0],[2,0,.1,np.nan],[3,6,.1,0],[4,8,.1,np.nan]],dtype=float)
        result=fit_pca(values,components=2)
        np.testing.assert_array_equal(result['feature_keep'],[True,True,False,False])
        self.assertAlmostEqual(result['feature_mean'][1],16/3)
        self.assertEqual(result['feature_missing_n'].tolist(),[0,1,0,4])
        self.assertEqual(result['subject_missing_n'].tolist(),[0,1,0,0])
        filled=np.where(values[:,:2]!=0,values[:,:2],np.array([2.5,16/3]))
        z=(filled-filled.mean(0))/filled.std(0,ddof=1)
        np.testing.assert_allclose(result['scores']@result['weights'],z,atol=1e-12)

    def test_exact_pca_matches_sklearn_and_sample_gram_spectrum(self):
        rng=np.random.default_rng(7)
        values=3+rng.normal(size=(30,8))@np.diag(np.arange(1,9)/10)
        actual=fit_pca(values,components=5)
        z=(values-values.mean(0))/values.std(0,ddof=1)
        oracle=PCA(n_components=5,svd_solver='full').fit(z)
        np.testing.assert_allclose(actual['explained_variance_ratio'][:5],oracle.explained_variance_ratio_,atol=1e-12)
        np.testing.assert_allclose(actual['weights'].T@actual['weights'],oracle.components_.T@oracle.components_,atol=1e-12)
        eigenvalues=np.linalg.eigvalsh(z@z.T/(len(z)-1))[::-1][:8]
        np.testing.assert_allclose(actual['explained_variance'],eigenvalues,atol=1e-12)
        np.testing.assert_allclose(actual['feature_correlations'][0],np.array([np.corrcoef(z[:,i],actual['scores'][:,0])[0,1] for i in range(8)]),atol=1e-12)

    def test_three_group_welch_uses_individuals_and_global_bh(self):
        ages=np.array([50,55,59,60,65,69,70,80,91])
        values=np.array([[.2,.4],[.5,.2],[.7,.6],[.3,.5],[.8,.8],[1.1,.6],[.4,1.2],[1.2,1.5],[1.7,1.3]])
        p,q=three_group_welch(values,ages)
        for j in range(2):
            expected=stats.f_oneway(*[values[age_groups(ages)==g,j] for g in ['50-59','60-69','70+']],equal_var=False).pvalue
            self.assertAlmostEqual(p[j],expected,places=12)
        np.testing.assert_allclose(q,stats.false_discovery_control(p,method='bh'))


if __name__=='__main__':unittest.main()
