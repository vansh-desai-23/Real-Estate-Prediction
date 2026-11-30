import sys,unittest,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ui import backend as b

class PipelineTests(unittest.TestCase):
    def test_encoding_and_prediction_match(self):
        for split in ['test','geographic']:
            ids=np.load(ROOT/f'data/phase4/{split}/transactionid.npy',mmap_mode='r');x=np.load(ROOT/f'data/phase4/{split}/X.npy',mmap_mode='r')
            for i in [0,50,100]:
                row=b.record(str(ids[i]));encoded,_=b.encode(row);np.testing.assert_allclose(encoded[0],x[i],rtol=1e-6,atol=1e-6)
                predicted,_=b.predictions(row,['XGBoost (selected)']);expected=b.predict_bundle(b.load_model('XGBoost (selected)'),x[i:i+1])[0]
                self.assertAlmostEqual(predicted['XGBoost (selected)'],expected,places=3)
    def test_comparable_and_shap(self):
        row=b.search('WEST MIDLANDS',2023,'T','').iloc[0];record=b.record(row['transactionid']);c=b.comparables(record)
        if c is not None and len(c):
            cutoff=np.datetime64(str(record['sale_date'])[:7])-np.timedelta64(3,'M')
            self.assertTrue((c.sale_date.to_numpy()<cutoff).all());self.assertTrue((c.distance_km<=5).all())
        explanation,base=b.local_explanation(record);self.assertEqual(len(explanation),10)
    def test_nearby_predictions(self):
        row=b.record(b.search('WEST MIDLANDS',2023,'F','').iloc[0].transactionid)
        near=b.nearest_flats(row,'XGBoost (selected)')
        self.assertEqual(len(near),1000)
        self.assertNotIn('price',near.columns)
        self.assertTrue(near.distance_km.is_monotonic_increasing)
        self.assertTrue(np.isfinite(near.estimated_price).all())

    def test_search_input(self):
        self.assertTrue(b.search('WEST MIDLANDS',2023,'T','ZZZZ').empty)
        with self.assertRaises(ValueError):b.search('WEST MIDLANDS',2023,'T',"';--")

    def test_holdout_ranges_and_full_results(self):
        rows=b.search('WEST MIDLANDS',None,'F','',(40,80),(2,4))
        self.assertGreater(len(rows),150)
        self.assertTrue(rows.epc_total_floor_area.between(40,80).all())
        self.assertTrue(rows.epc_number_habitable_rooms.between(2,4).all())
        self.assertTrue(rows.sale_date.dt.year.isin([2022,2023]).all())
        self.assertTrue(rows.split.isin(['test','geographic']).all())
        expected=b.query("SELECT count(*) AS n FROM features WHERE county='WEST MIDLANDS' AND propertytype='F' AND split IN ('test','geographic') AND year(sale_date) BETWEEN 2022 AND 2023 AND epc_total_floor_area BETWEEN 40 AND 80 AND epc_number_habitable_rooms BETWEEN 2 AND 4").iloc[0,0]
        self.assertEqual(len(rows),expected)
        exact=b.search('WEST MIDLANDS',None,'F','',(50,50),(2,2))
        self.assertTrue((exact.epc_total_floor_area==50).all())
        with self.assertRaises(ValueError):b.search('WEST MIDLANDS',2021,'F','')
        with self.assertRaises(ValueError):b.search('WEST MIDLANDS',None,'F','',(80,40))

class UIFlowTests(unittest.TestCase):
    def test_app_flows(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        self.assertEqual(len(at.sidebar.selectbox),0)
        self.assertEqual(len(at.metric),0)
        self.assertEqual(sum(x.label in ['Choose property','Selected ✓'] for x in at.button),6)
        next(x for x in at.selectbox if x.label=='Results page').set_value(2).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        at.slider[0].set_range(40,80).run()
        at.slider[1].set_range(2,4).run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        next(x for x in at.button if x.label=='Show estimate').click().run()
        self.assertEqual(len(at.exception),0,str(at.exception));self.assertGreater(len(at.metric),0)
        self.assertEqual(len(at.checkbox),0)
        self.assertEqual(len(at.number_input),0)
        next(x for x in at.selectbox if x.label=='Prediction model').set_value('LightGBM').run()
        self.assertEqual(len(at.metric),0)
        next(x for x in at.button if x.label=='Show estimate').click().run()
        self.assertEqual(len(at.exception),0,str(at.exception))
        next(x for x in at.button if x.label=='Choose property').click().run()
        self.assertEqual(len(at.metric),0)
        self.assertEqual(sum(x.label=='Selected ✓' for x in at.button),1)
        at.text_input[0].set_value('ZZZZ').run();self.assertEqual(len(at.exception),0)
        self.assertTrue(any('No matching' in x.value for x in at.info))
