"""Tiny synthetic checks. Never opens the real project training data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import phase5
from phase5_core import batches,fit_pca,project,metrics,invert,estimator


class RunnerTests(unittest.TestCase):
    def test_pca_tail_and_variance(self):
        x=np.random.default_rng(1).normal(size=(103,6)).astype('float32');x[:,-1]=1
        p=fit_pca(x,.95,20)
        self.assertEqual(len(p['keep']),5)
        self.assertEqual(project(x,p).shape,(103,p['components']))
        self.assertGreaterEqual(sum(p['variance'][:p['components']]),.95)
        self.assertEqual(sum(s.stop-s.start for s in batches(103,20,6)),103)

    def test_metrics_and_overflow(self):
        self.assertEqual(metrics(np.array([10.,20.]),np.array([10.,20.]))['mae_gbp'],0)
        with self.assertRaises(ValueError):invert(np.array([1000.]),'log')

    def test_core_factories(self):
        from phase5_core import GRIDS
        rng=np.random.default_rng(2);x=rng.normal(size=(60,5));y=np.exp(x[:,0]+6)
        for name in ['ols','ridge','tree','forest','adaboost','gradient_boosting']:
            params=dict(GRIDS[name][0])
            if 'n_estimators' in params:params['n_estimators']=2
            model=estimator(name,params,1,1);model.fit(x,y)
            self.assertTrue(np.isfinite(model.predict(x[:5])).all())

    def test_resume_freeze_and_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);data=root/'data';run=root/'run';run.mkdir()
            rng=np.random.default_rng(3)
            for split,n,year in [('train',70,2019),('validation',20,2021),('test',20,2022),('geographic',20,2022)]:
                path=data/split;path.mkdir(parents=True)
                x=rng.normal(size=(n,5)).astype('float32')
                for key,value in {'X':x,'y':np.exp(8+.1*x[:,0]),'transactionid':np.array([f'{split}-{i}' for i in range(n)]),
                  'property_group':np.array([f'g-{i}' for i in range(n)]),'sale_date':np.full(n,np.datetime64(f'{year}-06-01'))}.items():np.save(path/f'{key}.npy',value)
            config={'models':['median','ridge'],'representations':['original','pca'],'targets':['log'],
              'seed':1,'threads':1,'ram_gb':1,'batch_rows':20,'pilot_rows':50,'tune_rows':60,
              'validation_rows_pilot':10,'validation_rows_tune':15,'pca_variance':.95}
            with patch.object(phase5,'DATA',data):
                with self.assertRaises(RuntimeError):phase5.evaluate(run,config)
                phase5.execute('tune',run,config)
                completed=next(run.glob('tune/*/*/complete.json'));stamp=completed.stat().st_mtime_ns
                phase5.execute('tune',run,config)
                self.assertEqual(stamp,completed.stat().st_mtime_ns)
                phase5.execute('train',run,config)
                phase5.freeze(run,'best');phase5.evaluate(run,config)
                self.assertTrue((run/'evaluation/complete.json').exists())
                frozen=json.loads((run/'frozen.json').read_text())
                artifact=run/frozen['job']/'model.joblib'
                artifact.write_bytes(artifact.read_bytes()+b'changed')
                with self.assertRaises(RuntimeError):phase5.evaluate(run,config)

    def test_neighbourhood_excludes_validation_labels(self):
        import duckdb
        with tempfile.TemporaryDirectory() as temporary:
            data=Path(temporary);(data/'validation').mkdir()
            np.save(data/'validation/transactionid.npy',np.array(['v1','v2']))
            np.save(data/'validation/sale_date.npy',np.array(['2021-01-01','2021-01-01'],dtype='datetime64[D]'))
            con=duckdb.connect()
            con.execute("CREATE TABLE f(transactionid VARCHAR,postcode_district VARCHAR,price DOUBLE,sale_date DATE,split VARCHAR)")
            con.executemany('INSERT INTO f VALUES (?,?,?,?,?)',[
              ('t1','A',100,'2020-01-01','train'),('t2','A',300,'2020-02-01','train'),
              ('late','A',9999,'2020-12-01','train'),('v1','A',999999,'2021-01-01','validation'),
              ('v2','UNSEEN',999999,'2021-01-01','validation')])
            con.execute(f"COPY f TO '{data}/features.parquet' (FORMAT PARQUET)");con.close()
            with patch.object(phase5,'DATA',data):
                prediction=phase5.neighbourhood_predictions('validation',np.array([0,1]),{'threads':1,'ram_gb':1})
                np.testing.assert_equal(prediction,[200,200])


if __name__=='__main__':unittest.main()
