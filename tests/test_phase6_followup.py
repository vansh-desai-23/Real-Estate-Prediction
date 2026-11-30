import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase6_followup import select_columns,mask_numeric,choose
class FollowupTests(unittest.TestCase):
    def test_selection_blocks(self):
        y=np.arange(20,dtype=float);x=np.column_stack([y,y%2,np.ones(20),np.ones(20)])
        cols,blocks=select_columns(x,y,['area','area_missing','type=a','type=b'])
        self.assertEqual(cols,[0,1]);self.assertEqual(blocks,['area'])
    def test_missing_dependencies(self):
        names=['epc_total_floor_area','epc_total_floor_area_missing','area_per_room','area_per_room_missing']
        m={'kind':'numeric','median':10,'lower':0,'upper':20,'scale':5};fields={'epc_total_floor_area':m,'area_per_room':m}
        x=np.array([[3.,0,4,0],[0,1,0,1]])
        z,count=mask_numeric(x,names,fields,1,2026)
        np.testing.assert_equal(z,[[0,1,0,1],[0,1,0,1]]);self.assertEqual(count,1)
        np.testing.assert_equal(x[0],[3,0,4,0])
    def test_zero_mask_and_sampling(self):
        x=np.array([[2.,0]])
        m={'kind':'numeric','median':10,'lower':0,'upper':20,'scale':5}
        z,n=mask_numeric(x,['epc_a','epc_a_missing'],{'epc_a':m},0,1)
        np.testing.assert_equal(z,x);self.assertEqual(n,0)
        pool=np.arange(50,100);s=choose(pool,10,2026)
        self.assertEqual(len(set(s)),10);self.assertTrue(set(s)<=set(pool));np.testing.assert_equal(s,choose(pool,10,2026))
