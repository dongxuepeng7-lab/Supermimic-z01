"""Verify leakage boundaries, real comparative gating, exact controls, and honest fallback accounting."""
from pathlib import Path
from types import SimpleNamespace
import copy
import sys
import unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from ral_eight_hour import read
from ral_d9_math import crossfit,select,comparative_reasons,audit
from ral_d9_worker import schedule,fit_direction_ids
from ral_d9 import CONFIG,Queue,nine,matrix,report


class D9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=read(CONFIG);cls.cfg=cls.plan['selector']

    def data(self,prefix):
        sessions=np.repeat([prefix+str(i) for i in range(6)],20)
        x=np.tile(np.linspace(-1,1,20),6)[:,None]
        risk=np.column_stack([.4+.3*x[:,0],np.full(120,.9),np.full(120,.8),.4-.3*x[:,0]])
        return dict(features=x,risk=risk,session_id=sessions,eligible=np.ones(120,dtype=bool),direction_agreement=np.ones((120,4)))

    def test_crossfit_excludes_own_session_targets(self):
        fit=self.data('fit');cfg=dict(self.cfg,ridges=[.1])
        a,folds=crossfit(fit,.1,cfg);changed=copy.deepcopy(fit)
        mask=fit['session_id']=='fit0';changed['risk'][mask]=np.tile([100,0,0,100],(mask.sum(),1))
        b,_=crossfit(changed,.1,cfg)
        np.testing.assert_array_equal(a[mask],b[mask])
        for fold in folds:self.assertNotIn(fold['held_out'],fold['train_sessions'])

    def test_real_state_dependent_signal_passes_and_has_two_bins(self):
        r,a=select(self.data('fit'),self.data('cal'),self.cfg,[4,8,16,32])
        self.assertEqual(r['status'],'ready',r['reasons'])
        self.assertGreaterEqual(len(set(a['horizons'])),2)
        self.assertFalse(r['cal_used_for_hyperparameters'])

    def test_cal_does_not_select_ridge_and_wrong_cal_forces_fallback(self):
        fit,cal=self.data('fit'),self.data('cal')
        a,_=select(fit,cal,self.cfg,[4,8,16,32]);bad=copy.deepcopy(cal)
        bad['risk'][:,[0,3]]=bad['risk'][:,[3,0]]
        b,_=select(fit,bad,self.cfg,[4,8,16,32])
        self.assertEqual(a['chosen_ridge'],b['chosen_ridge'])
        self.assertEqual(a['model'],b['model'])
        self.assertEqual(b['status'],'fallback_fixed')
        self.assertIn('cal_no_gain_over_fixed',b['reasons'])

    def test_absolute_error_pass_alone_is_not_superiority(self):
        fake=dict(supported_sessions=5,coverage=.5,selected_risk=.8,best_fixed_risk=.6,
                  expected_permutation_risk=.7,sign_agreement=.9)
        reasons=comparative_reasons(fake,self.cfg,'cal')
        self.assertNotIn('cal_absolute_error',reasons)
        self.assertIn('cal_no_gain_over_fixed',reasons)
        self.assertIn('cal_no_gain_over_permutation',reasons)

    def test_quality_failures_count_in_coverage(self):
        d=self.data('cal');d['eligible'][:]=False;d['eligible'][:3]=True
        r=audit(d,np.zeros(120,dtype=int),d['eligible'],self.cfg)
        self.assertAlmostEqual(r['coverage'],3/120)
        self.assertIn('cal_insufficient_coverage',comparative_reasons(r,self.cfg,'cal'))

    def test_fit_cal_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError,'leakage'):
            select(self.data('same'),self.data('same'),self.cfg,[4,8,16,32])

    def test_directions_use_only_fit_sessions(self):
        jobs=[dict(split='fit',session_id='f1'),dict(split='cal',session_id='c'),dict(split='fit',session_id='f2')]
        ids=fit_direction_ids(jobs,501,64)
        self.assertEqual(set(ids),{0,2});self.assertEqual(ids.count(0),32)

    def test_six_branches_share_starts_and_d_perm_histograms(self):
        accept=np.arange(60)%3!=0;h=np.tile([4,8,16,32],15)
        s={v:schedule(accept,h,v,501,5,64) for v in self.plan['variants']}
        for ids,_ in s.values():
            np.testing.assert_array_equal(ids,s['D_cf'][0]);self.assertTrue(accept[ids].all())
        np.testing.assert_array_equal(np.sort(s['D_cf'][1],axis=1),np.sort(s['C_perm_cf'][1],axis=1))

    def test_fallback_alias_is_not_an_adaptive_seed_or_independent_measurement(self):
        state=dict(status='completed_with_fallbacks',selector_reports={'501':{'status':'fallback_fixed'}},evaluations={})
        for v in ['C_fixed16','D_cf','C_perm_cf']:
            state['evaluations'][v]=dict(seed=501,variant=v,scenario='nominal',completion_percent=90,
                                         **({'alias_of':'C_fixed16'} if v!='C_fixed16' else {}))
        r=report(self.plan,'3090',state)
        self.assertEqual(r['matrix']['measured'],1);self.assertEqual(r['matrix']['aliased'],2)
        self.assertEqual(r['adaptive_seed_ids'],[])
        self.assertIsNone(r['adaptive_only_paired_effects']['C_fixed16']['mean_pp'])
        self.assertFalse(r['all_adaptive_primary_contrasts_positive'])

    def test_matrix_and_cumulative_nine_hour_budget(self):
        self.assertEqual(len(matrix(self.plan,'3090')),84)
        self.assertEqual(len(matrix(self.plan,'5080')),210)
        q=object.__new__(Queue);q.previous_used=32000.;q.active_start=100.;q.total_seconds=32400.;q.reserve=180.
        q.cancelled=[False];q.a=SimpleNamespace(out=ROOT);q.plan=dict(min_free_gib=0,max_output_gib=30)
        with patch('time.monotonic',return_value=320.):
            self.assertEqual(q.used(),32220.)
            with self.assertRaises(nine.BudgetFinished):q.guard()


if __name__=='__main__':unittest.main()
