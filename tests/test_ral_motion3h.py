"""Leakage, control and honest-accounting checks for the empirical three-hour pilot."""
import copy
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from ral_eight_hour import read
from ral_motion3h_math import fit_tree,predict,crossfit,fit_outcomes
from ral_motion3h import CONFIG,aggregate,expected,Queue,nine
from ral_d9_worker import schedule


class MotionPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.plan=read(CONFIG);cls.cfg=cls.plan['selector']

    def sample(self):
        sessions=np.repeat([f's{i}' for i in range(8)],20)
        x=np.tile(np.linspace(-1,1,20),8)[:,None]
        y=np.column_stack([x[:,0]<0,x[:,0]>=0]).astype(float)
        return x,y,y.copy(),sessions

    def test_features_recover_motion_dependent_windows(self):
        x,y,p,s=self.sample();model=fit_tree(x,y,p,s,self.cfg)
        np.testing.assert_array_equal(predict(model,x),y.argmax(1))

    def test_own_session_outcomes_cannot_set_its_training_windows(self):
        x,y,p,s=self.sample();a,folds=crossfit(x,y,p,s,self.cfg)
        y2=y.copy();y2[s=='s0']=1-y2[s=='s0'];p2=y2.copy()
        b,_=crossfit(x,y2,p2,s,self.cfg)
        np.testing.assert_array_equal(a[s=='s0'],b[s=='s0'])
        for fold in folds:self.assertNotIn(fold['held_out'],fold['training_sessions'])

    def test_no_forced_window_diversity(self):
        x,y,p,s=self.sample();y[:]=1;p[:]=1
        m=fit_tree(x,y,p,s,self.cfg)
        self.assertNotIn('feature',m);self.assertEqual(set(predict(m,x)),{0})

    def test_heldout_outcome_changes_do_not_enter_fit_table(self):
        e={(4,'nominal'):{'episodes':[dict(motion_id='fit',complete=1,valid_s=5,planned_s=5),dict(motion_id='heldout',complete=0,valid_s=1,planned_s=5)]}}
        a=fit_outcomes(e,['fit'],[4],['nominal'])
        b=copy.deepcopy(e);b[4,'nominal']['episodes'][1].update(complete=1,valid_s=5)
        for left,right in zip(a,fit_outcomes(b,['fit'],[4],['nominal'])):np.testing.assert_array_equal(left,right)

    def test_matched_sampling_and_per_update_shuffle(self):
        accepted=np.arange(40)%3!=0;h=np.tile([4,8,16,32],10)
        d=schedule(accepted,h,'D_cf',501,150,64);p=schedule(accepted,h,'C_perm_cf',501,150,64)
        np.testing.assert_array_equal(d[0],p[0]);np.testing.assert_array_equal(np.sort(d[1],axis=1),np.sort(p[1],axis=1))
        for v in ['C_fixed4','C_fixed8','C_fixed16','C_fixed32']:
            fixed=schedule(accepted,h,v,501,150,64);np.testing.assert_array_equal(d[0],fixed[0])

    def test_complete_balanced_matrix_required_for_positive_pilot(self):
        state=dict(status='running',evaluations={},selectors={str(s):{'assignment_identifiable':True} for s in self.plan['seeds']})
        self.assertEqual(len(expected(self.plan,'5080')),84);self.assertEqual(len(expected(self.plan,'3090')),24)
        for i,(s,v,sc,r) in enumerate(expected(self.plan,'5080')):
            state['evaluations'][str(i)]=dict(seed=s,variant=v,scenario=sc,evaluation_repeat=r,completion_by_scope={'selector_holdout':{'percent':99 if v=='D_motion' else 90}})
        self.assertTrue(aggregate(self.plan,'5080',state)['positive_primary_pilot'])
        state['evaluations'].pop('0')
        result=aggregate(self.plan,'5080',state);self.assertFalse(result['positive_primary_pilot']);self.assertEqual(len(result['matrix']['missing']),1)

    def test_constant_mapping_does_not_establish_adaptivity(self):
        state=dict(status='completed',evaluations={},selectors={str(s):{'assignment_identifiable':False} for s in self.plan['seeds']})
        for i,(s,v,sc,r) in enumerate(expected(self.plan,'5080')):
            state['evaluations'][str(i)]=dict(seed=s,variant=v,scenario=sc,evaluation_repeat=r,completion_by_scope={'selector_holdout':{'percent':99 if v=='D_motion' else 90}})
        self.assertFalse(aggregate(self.plan,'5080',state)['positive_primary_pilot'])

    def test_three_hour_cumulative_cutoff(self):
        q=object.__new__(Queue);q.previous_used=10500;q.active_start=100.;q.total_seconds=10800;q.reserve=180
        q.cancelled=[False];q.a=SimpleNamespace(out=ROOT);q.plan=dict(min_free_gib=0,max_output_gib=20)
        with patch('time.monotonic',return_value=221.):
            with self.assertRaises(nine.BudgetFinished):q.guard()


if __name__=='__main__':unittest.main()
