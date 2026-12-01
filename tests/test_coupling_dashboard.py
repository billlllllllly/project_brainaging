from pathlib import Path
import csv
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import nibabel as nib
import numpy as np
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT/'src'))
from coupling_dashboard.associations import associations, bh
from coupling_dashboard.group_statistics import age_groups, analyze_groups, build_report, adjust_family
from coupling_dashboard.normal_qq import normal_qq
from coupling_dashboard.voxel_ecdf import summarize_voxel_ecdf
from coupling_dashboard.subject_distributions import summarize_subject_means
from coupling_dashboard.pipeline import build
from coupling_dashboard.validation import sha256, validate_results
from coupling_dashboard.serve_dashboard import AnalysisStore, make_handler


class DashboardStatisticsTests(unittest.TestCase):
    def test_age_bounds_and_invalid(self):
        np.testing.assert_array_equal(age_groups([50,59.9,60,70,80,91]),[0,0,1,2,3,3])
        for bad in ([49],[np.nan],[np.inf],[[60]]):
            with self.assertRaises(ValueError): age_groups(bad)

    def test_hc3_independent_matrix_oracle(self):
        rng=np.random.default_rng(22)
        age=np.linspace(50,91,43)
        y=.4+.008*age[:,None]+rng.normal(size=(len(age),5))*(age[:,None]/100)
        result=associations(y,age,block_size=2)
        x=np.column_stack([np.ones(len(age)),(age-65)/10])
        inverse=np.linalg.inv(x.T@x)
        for j in range(5):
            beta=np.linalg.lstsq(x,y[:,j],rcond=None)[0]
            res=y[:,j]-x@beta
            hat=np.diag(x@inverse@x.T)
            cov=inverse@x.T@np.diag((res/(1-hat))**2)@x@inverse
            np.testing.assert_allclose([result['intercept65'][j],result['slope10'][j]],beta,rtol=1e-12)
            np.testing.assert_allclose([result['cov00'][j],result['cov01'][j],result['cov11'][j]],cov[[0,0,1],[0,1,1]],rtol=1e-12)
            np.testing.assert_allclose(result['p'][j],2*stats.norm.sf(abs(beta[1]/np.sqrt(cov[1,1]))),rtol=1e-12)
            np.testing.assert_allclose(result['r'][j],stats.pearsonr(age,y[:,j]).statistic,atol=1e-12)
            self.assertAlmostEqual(result['ci_high'][j]-beta[1],stats.norm.ppf(.975)*np.sqrt(cov[1,1]))

    def test_constant_and_perfect_fit_and_input_guards(self):
        age=np.arange(50.,70.)
        result=associations(np.column_stack([np.ones(20),age]),age)
        self.assertEqual(result['status'].tolist(),['constant','zero_residual_variance'])
        self.assertEqual(result['p'][0],1)
        self.assertTrue(np.isnan(result['p'][1]))
        self.assertTrue(np.isnan(result['q'][1]))
        with self.assertRaises(ValueError): associations(np.ones((20,1)),np.ones(20)*50)
        with self.assertRaises(ValueError): associations(np.full((20,1),np.nan),age)

    def test_group_tests_independent_formulas(self):
        rng=np.random.default_rng(55)
        samples=[rng.normal(i*.4,1+i*.4,12+i*4) for i in range(4)]
        values=np.concatenate(samples)
        groups=np.repeat(np.arange(4),[len(s) for s in samples])
        r=analyze_groups(values,groups)
        ns=np.array([len(s) for s in samples]); means=np.array([s.mean() for s in samples]); var=np.array([s.var(ddof=1) for s in samples])
        within=sum(np.sum((s-s.mean())**2) for s in samples)
        between=np.sum(ns*(means-values.mean())**2)
        self.assertAlmostEqual(r['omnibus']['anova_F'],(between/3)/(within/(len(values)-4)))
        self.assertAlmostEqual(r['omnibus']['eta_squared'],between/(between+within))
        w=ns/var; correction=np.sum((1-w/w.sum())**2/(ns-1)); df=15/(3*correction)
        F=(np.sum(w*(means-np.sum(w*means)/w.sum())**2)/3)/(1+4/15*correction)
        self.assertAlmostEqual(r['omnibus']['welch_F'],F)
        self.assertAlmostEqual(r['omnibus']['welch_df_within'],df)
        self.assertAlmostEqual(r['omnibus']['welch_p'],stats.f.sf(F,3,df))
        for row,(i,j) in zip(r['pairs'],[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]):
            se2=var[i]/ns[i]+var[j]/ns[j]
            df=se2**2/((var[i]/ns[i])**2/(ns[i]-1)+(var[j]/ns[j])**2/(ns[j]-1))
            t=(means[i]-means[j])/np.sqrt(se2)
            np.testing.assert_allclose([row['t'],row['t_df'],row['t_p']],[t,df,2*stats.t.sf(abs(t),df)])
            self.assertAlmostEqual(row['ci_high'],means[i]-means[j]+stats.t.ppf(.975,df)*np.sqrt(se2))
            thresholds=np.unique(np.r_[samples[i],samples[j]])
            D=np.max(np.abs((samples[i][:,None]<=thresholds).mean(0)-(samples[j][:,None]<=thresholds).mean(0)))
            self.assertAlmostEqual(row['ks_D'],D)

    def test_bh_declared_family_invalid_slot(self):
        rows=[dict(x_p=p) for p in [.01,.04,.03,None]]
        adjust_family(rows,'x')
        np.testing.assert_allclose([r['x_q'] for r in rows[:3]],[.04,.05333333333333334,.05333333333333334])
        self.assertIsNone(rows[-1]['x_q'])
        np.testing.assert_allclose(bh([.01,.04,.03,np.nan])[:3],[.04,.05333333333333334,.05333333333333334])
        rows=[dict(x_p=.05)]; adjust_family(rows,'x')
        self.assertFalse(rows[0]['x_significant_p'])

    def test_missing_constant_groups_and_ks_ties(self):
        a=analyze_groups(np.ones(8),np.repeat(np.arange(4),2))
        self.assertIsNone(a['omnibus']['anova_p'])
        self.assertTrue(all(p['t_p'] is None and p['ks_ties'] for p in a['pairs']))
        b=analyze_groups(np.array([1.,2.]),np.array([0,0]))
        self.assertEqual(b['omnibus']['anova_status'],'insufficient_group_n')
        self.assertTrue(all(p['t_p'] is None for p in b['pairs']))

    def test_ecdf_against_direct_counts(self):
        values=np.arange(24.).reshape(8,3); ages=np.repeat([55,65,75,85],2); grid=np.arange(-1,25)
        result=summarize_voxel_ecdf(values,ages,grid)
        for i,g in enumerate(result['groups']):
            direct=(values[i*2:i*2+2,:,None]<=grid).mean(1)
            np.testing.assert_allclose(g['mean'],direct.mean(0))
            np.testing.assert_allclose(g['variance'],direct.var(0,ddof=1))
            np.testing.assert_allclose(np.array(g['sd'])**2,g['variance'])
        single=summarize_voxel_ecdf([[1,2]],[55],[-1,1,3])
        self.assertIsNone(single['groups'][0]['sd'])
        self.assertIsNone(single['groups'][1]['mean'])

    def test_boxplot_outlier_retention(self):
        values=np.r_[np.arange(9.),100.]
        g=summarize_subject_means(values,np.full(10,55))['groups'][0]
        self.assertEqual(g['outside_whiskers'],1)
        self.assertEqual(g['whisker_high'],8)
        self.assertEqual(len(g['values']),10)
        np.testing.assert_allclose([g['q1'],g['median'],g['q3']],np.quantile(values,[.25,.5,.75]))

    def test_qq_against_scipy_and_invalid(self):
        values=np.array([1,4,2,7,5.])
        r=normal_qq(values); expected=stats.probplot(values,fit=True)[1]
        np.testing.assert_allclose([*r['fit'],r['r']],expected)
        self.assertEqual(normal_qq([1,1,1])['reason'],'constant')
        self.assertEqual(normal_qq([1,2])['reason'],'too_few')
        for bad in ([1,2,np.nan],[[1,2,3]]):
            with self.assertRaises(ValueError): normal_qq(bad)

    def test_subject_order_must_match(self):
        overview=dict(subjects=[dict(id='a',age=50),dict(id='b',age=70)],tracts=[dict(label=1,name='one')])
        arrays=dict(labels=np.array([1]),subject_ids=np.array(['b','a']),mean=np.ones((2,1)),median=np.ones((2,1)))
        with self.assertRaisesRegex(ValueError,'subject IDs/order'): build_report(overview,arrays)

    def test_full_nifti_to_api_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); data=root/'data'; data.mkdir()
            affine=np.diag([2.,2.,2.,1.]); atlas=np.zeros((3,3,3),np.int16)
            atlas[0,0,:2]=1; atlas[0,1,:2]=2
            atlas_path=root/'atlas.nii.gz'; nib.save(nib.Nifti1Image(atlas,affine),atlas_path)
            xml=root/'labels.xml'; xml.write_text('<atlas><data><label index="1">one</label><label index="2">two</label></data></atlas>')
            ages=[51,55,58,61,65,69,71,75,79,81,85,90]
            age_csv=root/'ages.csv'; age_csv.write_text('subject_id,label\n'+''.join(f'ACN{i:04},{a}\n' for i,a in enumerate(ages)))
            for i,a in enumerate(ages):
                v=np.zeros(atlas.shape); v[atlas>0]=.2+.004*a+np.sin(i+np.arange(4))*.03
                nib.save(nib.Nifti1Image(v,affine),data/f'sub-ACN{i:04}.nii.gz')
            output=root/'out'; build(data,age_csv,atlas_path,xml,output,make_plots=False)
            store=AnalysisStore(output)
            self.assertEqual(store.meta['n_voxels'],4)
            self.assertEqual(store.group_report['meta']['fdr_pairwise_family_size'],24)
            for path in output.glob('voxel*.nii'):
                volume=nib.load(path,mmap=False).get_fdata()
                if path.name != 'voxel_age_q_lt005_mask.nii': self.assertTrue(np.isnan(volume[2,2,2]))
            server=ThreadingHTTPServer(('127.0.0.1',0),make_handler(store,PROJECT/'src'/'coupling_dashboard'/'web'))
            thread=threading.Thread(target=server.serve_forever,daemon=True); thread.start()
            try:
                base=f'http://127.0.0.1:{server.server_address[1]}'
                for path in ['/api/overview','/api/tract?label=1&metric=mean','/api/voxel?index=0','/api/spatial','/api/age-groups']:
                    with urlopen(base+path) as response:
                        self.assertEqual(response.status,200); json.loads(response.read())
                with urlopen(base+'/download/age_group_anova.csv') as response:
                    self.assertIn(b'welch_df_within',response.read())
            finally:
                server.shutdown(); server.server_close(); thread.join()
                store.close()
            # Alter numerical features and update their hash: numerical validation must still reject it.
            with np.load(output/'tract_values.npz') as a: arrays={k:a[k] for k in a.files}
            arrays['mean']=arrays['mean'][::-1]
            np.savez_compressed(output/'tract_values.npz',**arrays)
            manifest=json.loads((output/'validation_manifest.json').read_text())
            manifest['files']['tract_values.npz']=sha256(output/'tract_values.npz')
            (output/'validation_manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(AssertionError): validate_results(output)


if __name__ == '__main__':
    unittest.main()
