import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase6 import conformal_radius,groups
class Phase6Tests(unittest.TestCase):
    def test_quantile(self):
        self.assertEqual(conformal_radius(range(1,20)),18)
        with self.assertRaises(ValueError):conformal_radius([1])
    def test_groups(self):
        names=['prior_log_price','latitude','epc_total_floor_area','epc_main_fuel_frequency','month_sin']
        g=groups(names)
        self.assertEqual(sorted(sum(g.values(),[])),list(range(5)))
        self.assertEqual(g['property'],[2])
