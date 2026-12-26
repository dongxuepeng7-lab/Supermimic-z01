"""Numerical quality, no forced promotion, fair masking, and protocol safety."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from ral_dv2_math import derivative_labels,fit_ridge,predict_risk,assign_horizons,calibrate_selector,permute_eligible
import ral_dv2 as queue


class DV2Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.plan=json.loads((ROOT/'configs/ral/dv2_task_gradient_v1.json').read_text())

    def measurements(self):
        eps=self.plan['labels']['epsilons_rad'];r=np.zeros((3,3,3,2))
        for i,e in enumerate([eps[0],eps[0],eps[1]]):r[:,:,i,0]=2*e;r[:,:,i,1]=-2*e
        model=np.full((3,3,4),2.)
        return r,model

    def test_linear_derivatives_are_recovered_and_noise_is_not_zero_target(self):
        r,m=self.measurements();q=derivative_labels(r,self.plan['labels']['epsilons_rad'],m,[False]*3,self.plan['quality'])
        np.testing.assert_allclose(q['reference_derivative'],2)
        np.testing.assert_allclose(q['risk'],0)
        self.assertTrue(q['eligible'].all())
        r[0,:,1,0]+=.1
        q=derivative_labels(r,self.plan['labels']['epsilons_rad'],m,[False]*3,self.plan['quality'])
        self.assertFalse(q['eligible'][0]);self.assertTrue(q['eligible'][1:].all())

    def test_zero_signal_scale_instability_and_initial_failure_are_rejected(self):
        r,m=self.measurements();r[0]=0;r[1,:,2]*=4
        q=derivative_labels(r,self.plan['labels']['epsilons_rad'],m,[False,False,True],self.plan['quality'])
        self.assertFalse(q['eligible'].any())

    def test_wrong_model_direction_is_visible_despite_reliable_physics(self):
        r,m=self.measurements();m[:]=-2
        q=derivative_labels(r,self.plan['labels']['epsilons_rad'],m,[False]*3,self.plan['quality'])
        self.assertTrue(q['eligible'].all());np.testing.assert_allclose(q['risk'],2);np.testing.assert_allclose(q['direction_agreement'],0)

    def test_no_forced_long_fraction_and_ties_choose_shorter(self):
        cfg=dict(self.plan['selector'],horizons=self.plan['horizons'])
        model={'mean':[0.],'scale':[1.],'coef':np.array([[.1,.1,.8,.9],[0,0,0,0],[0,0,0,0]]).tolist()}
        h,accepted,_=assign_horizons(model,np.zeros((20,1)),cfg)
        self.assertTrue((h==4).all());self.assertTrue(accepted.all())
        model['coef'][0]=[2]*4
        h,accepted,_=assign_horizons(model,np.zeros((20,1)),cfg)
        self.assertFalse(accepted.any())

    def test_permutation_preserves_mask_and_exact_histogram(self):
        h=np.array([4,8,16,32,4,8,16,32]);mask=np.array([1,1,0,1,0,1,1,1],dtype=bool)
        out=permute_eligible(h,mask,np.random.default_rng(31))
        np.testing.assert_array_equal(out[~mask],h[~mask])
        np.testing.assert_array_equal(np.sort(out[mask]),np.sort(h[mask]))

    def test_calibration_counts_invalid_samples_in_coverage(self):
        cfg=dict(self.plan['selector'],horizons=self.plan['horizons']);n=100
        model={'mean':[0.],'scale':[1.],'coef':[[.1,.2,.3,.4],[0]*4,[0]*4]}
        d={'features':np.zeros((n,1)),'eligible':np.zeros(n,dtype=bool),'risk':np.zeros((n,4)),'direction_agreement':np.ones((n,4)),'session_id':np.repeat(['a','b','c','d','e'],20)}
        d['eligible'][:10]=True
        out=calibrate_selector(model,d,cfg)
        self.assertFalse(out['passed']);self.assertAlmostEqual(out['coverage'],.1)
        self.assertIn('insufficient_cal_coverage',out['reasons'])

    def test_ridge_session_weighting_does_not_reward_repeated_one_session(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(60,2));y=np.exp(x[:,0:1]*.2+1)*np.ones((60,4));sessions=np.repeat(['a','b','c'],20)
        original=fit_ridge(x,y,np.ones(60,dtype=bool),sessions,.1)
        ids=np.concatenate([np.arange(60),np.tile(np.arange(20),4)])
        duplicate=fit_ridge(x[ids],y[ids],np.ones(len(ids),dtype=bool),sessions[ids],.1)
        np.testing.assert_allclose(predict_risk(original,x),predict_risk(duplicate,x),rtol=1e-10,atol=1e-10)

    def test_missing_seed_pairs_are_not_zero_filled(self):
        sc=self.plan['evaluation']['primary_scenarios'];cells={'501':{'D_v2':dict.fromkeys(sc,94.),'C_fixed16':dict.fromkeys(sc,93.)},'505':{'D_v2':dict.fromkeys(sc,99.)}}
        r=queue.paired_summary(cells,'D_v2','C_fixed16',sc,self.plan['seeds'])
        self.assertEqual(r['n'],1);self.assertEqual(r['mean_pp'],1.)

    def test_protocol_gate_cannot_accept_zero_gradient_as_better(self):
        queue.validate_plan(self.plan);bad=copy.deepcopy(self.plan);bad['selector']['max_cal_relative_error']=1.1
        with self.assertRaises(ValueError):queue.validate_plan(bad)
        self.assertEqual(self.plan['labels']['reference_horizon'],64)
        self.assertFalse(self.plan['formal_results']);self.assertFalse(self.plan['response_test_accessed'])

    def test_machine_matrices_and_handoff_scope(self):
        q=SimpleNamespace(a=SimpleNamespace(machine='3090',evaluate_handoff=None),plan=self.plan)
        self.assertEqual(queue.active_variants(q),['C_fixed16','D_v2','C_perm_v2'])
        self.assertEqual(len(queue.active_scenarios(q)),5)
        self.assertEqual((1+len(queue.active_variants(q)))*5*len(queue.active_scenarios(q)),100)
        q.a.machine='5080'
        self.assertEqual((1+len(queue.active_variants(q)))*5*len(queue.active_scenarios(q)),210)
        q.a.machine='3090';q.a.evaluate_handoff=Path('/incoming')
        self.assertEqual(len(queue.active_variants(q)),6)
        self.assertEqual(len(queue.active_scenarios(q)),6)

    def test_handoff_roundtrip_and_modified_weights_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir()
            run=source/'model';run.mkdir()
            (run/'last.pt').write_bytes(b'test-only-weight-fixture')
            for name in ['args.json','run.json']:(run/name).write_text('{}')
            state=dict(models={'501':{'D_v2':'model'}},selectors={},blocked={},seeds={},handoffs={},contract={'version':'frozen'})
            src=SimpleNamespace(a=SimpleNamespace(out=source,machine='5080'),state=state,save=lambda:None)
            queue.export_handoff(src,501)
            dest=root/'dest';dest.mkdir()
            dst=SimpleNamespace(a=SimpleNamespace(out=dest),state={'contract':{'version':'frozen'},'models':{},'blocked':{}},plan=self.plan,save=lambda:None)
            archive=source/'handoff/dv2_5080_s501.tar.gz'
            self.assertEqual(queue.unpack_handoff(dst,archive),501)
            imported=dest/dst.state['models']['501']['D_v2']/'last.pt'
            self.assertEqual(imported.read_bytes(),b'test-only-weight-fixture')
            imported.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Imported file changed'):queue.unpack_handoff(dst,archive)

    def test_handoff_contract_and_checksum_are_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'model';run.mkdir()
            (run/'last.pt').write_bytes(b'test-only')
            state=dict(models={'501':{'D_v2':'model'}},selectors={},blocked={},seeds={},handoffs={},contract={'version':'original'})
            src=SimpleNamespace(a=SimpleNamespace(out=root,machine='5080'),state=state,save=lambda:None)
            queue.export_handoff(src,501)
            dst=SimpleNamespace(a=SimpleNamespace(out=root/'dest'),state={'contract':{'version':'changed'}},plan=self.plan,save=lambda:None)
            archive=root/'handoff/dv2_5080_s501.tar.gz'
            with self.assertRaisesRegex(ValueError,'Handoff contract differs'):queue.unpack_handoff(dst,archive)
            Path(str(archive)+'.sha256').unlink()
            with self.assertRaisesRegex(ValueError,'Handoff checksum differs'):queue.unpack_handoff(dst,archive)

    def test_only_prespecified_drift_stop_can_continue_other_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);log=root/'worker.log'
            q=SimpleNamespace(a=SimpleNamespace(out=root),state={'jobs':{'arm':{'log':'worker.log'}},'current':'arm','independent_failures':{}},save=lambda:None)
            def failed():raise RuntimeError('arm: failed，see worker.log')
            log.write_text('Common trust-region guard exceeded; incomplete branch retained')
            self.assertIsNone(queue.Queue.independent(q,'arm',failed))
            self.assertIn('arm',q.state['independent_failures'])
            log.write_text('ValueError: Label/parent mismatch')
            with self.assertRaises(RuntimeError):queue.Queue.independent(q,'arm',failed)


if __name__=='__main__':unittest.main()
