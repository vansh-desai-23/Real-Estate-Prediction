"""Compare DuckDB/Pandas inference with the actual Phase 4 transform, without its I/O."""
import ast
import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import duckdb
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'website_files'))
import backend as b


def training_transform():
    # Compile the original pure functions only; importing phase4 opens raw datasets.
    tree = ast.parse((ROOT/'scripts/phase4.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('numeric','values','transform')]
    namespace = {'np': np}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'phase4_reference', 'exec'), namespace)
    return namespace['transform']


def reference(sql, params=()):
    with duckdb.connect() as con:
        con.execute('SET threads=2')
        con.read_parquet(str(b.FEATURES)).create_view('features')
        data = con.execute(sql, params).fetchnumpy()
        frame = con.execute(sql, params).fetchdf()
    x, names = training_transform()(data, b.preprocessing()['fields'], method='median')
    assert names == json.loads((b.ROOT/'config/feature_manifest.json').read_text())['features']
    return frame, x


def sample():
    return reference("""SELECT * FROM features WHERE split IN ('test','geographic')
      AND year(sale_date) BETWEEN 2022 AND 2023 AND propertytype IN ('D','S','T','F')
      AND epc_total_floor_area BETWEEN 10 AND 1000 AND epc_number_habitable_rooms BETWEEN 1 AND 30
      QUALIFY row_number() OVER(PARTITION BY split ORDER BY transactionid)<=200
      ORDER BY split,transactionid""")


class EncodingParityTests(unittest.TestCase):
    def test_400_duckdb_records_and_frozen_predictions(self):
        frame, expected = sample()
        self.assertEqual(len(frame), 400)
        actual = np.concatenate([b.encode(row)[0] for row in frame.to_dict('records')])
        np.testing.assert_array_equal(actual, expected)
        model = b.load_model('XGBoost (selected)')
        np.testing.assert_array_equal(b.predict_bundle(model, actual), b.predict_bundle(model, expected))
        row = b.record(frame.iloc[0].transactionid)
        np.testing.assert_array_equal(b.encode(row)[0][0], expected[0])
        p, _ = b.predictions(row, ['XGBoost (selected)'])
        self.assertEqual(p['XGBoost (selected)'], float(b.predict_bundle(model, expected[:1])[0]))

    def test_missing_unknown_normalization_and_numeric_limits(self):
        fields = b.preprocessing()['fields']
        row = sample()[0].iloc[0].to_dict()
        # Exercise both one-hot and frequency-encoded categories.
        for categorical in (True, False):
            name = next(n for n,m in fields.items() if m['kind']=='category' and bool(m['levels'])==categorical and '' in m['frequencies'])
            expected = b.encode(dict(row, **{name:''}))[0]
            for value in (None, np.nan, pd.NA):
                actual,audit = b.encode(dict(row, **{name:value}))
                np.testing.assert_array_equal(actual, expected)
                self.assertNotIn(name, audit['unseen_categories'])
            unknown,audit = b.encode(dict(row, **{name:'__never_seen_category__'}))
            self.assertIn(name, audit['unseen_categories'])
            self.assertFalse(np.array_equal(unknown, expected))
        # Reference numeric imputation/clipping and normal category processing through DuckDB.
        cols = list(fields)
        fixture = {n:row[n] for n in cols}
        num = next(n for n,m in fields.items() if m['kind']=='numeric' and np.isfinite(m['upper']))
        cat = next(n for n,m in fields.items() if m['kind']=='category')
        rows = [dict(fixture, **{num:v,cat:'  RENTED (PRIVATE)  '}) for v in (None, 1e12, -1e12)]
        df = pd.DataFrame(rows)
        with duckdb.connect() as con:
            con.register('fixture',df)
            select = ','.join(f'CAST("{n}" AS VARCHAR) AS "{n}"' if m['kind']=='category' else f'"{n}"' for n,m in fields.items())
            data = con.execute('SELECT '+select+' FROM fixture').fetchnumpy()
        expected,_ = training_transform()(data,fields,method='median')
        np.testing.assert_array_equal(np.concatenate([b.encode(r)[0] for r in rows]),expected)

    def test_nearby_batch_matches_training_reference(self):
        row = b.record(sample()[0].iloc[0].transactionid)
        original_query = b.query
        def checked_query(sql, params=()):
            frame, expected = reference(sql,params)
            np.testing.assert_array_equal(np.concatenate([b.encode(r)[0] for r in frame.to_dict('records')]), expected)
            self.expected_prices = b.predict_bundle(b.load_model('XGBoost (selected)'),expected)
            return frame
        with patch.object(b, 'query', checked_query):
            result = b.nearest_flats(row, 'XGBoost (selected)')
        self.assertEqual(len(result),1000)
        np.testing.assert_array_equal(result.estimated_price.to_numpy(),self.expected_prices)

if __name__ == '__main__': unittest.main()
