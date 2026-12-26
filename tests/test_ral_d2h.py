"""Meaningful fairness and reporting checks for the bounded continuation experiment."""
import copy
import sys
from pathlib import Path

import numpy as np
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def raises_match(kind, pattern):
    with unittest.TestCase().assertRaisesRegex(kind, pattern):
        yield

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from ral_d2h import CONFIG, Queue, evaluation_order, result_report, nine
from ral_d2h_worker import schedule, verified_fit
from ral_eight_hour import ROOT, read


def test_real_inputs_and_common_coverage():
    cfg = read(CONFIG)
    arrays, h, accepted = verified_fit(ROOT / cfg['inputs'], cfg)
    assert len(arrays['f']) == 400
    assert accepted.sum() == 76
    result = {v: schedule(accepted, h, v, 513, 150, 64) for v in cfg['variants']}
    for starts, _ in result.values():
        assert accepted[starts].all()
        assert np.array_equal(starts, result['D_v2'][0])
    assert np.array_equal(np.sort(result['D_v2'][1], axis=1), np.sort(result['C_perm_v2'][1], axis=1))
    assert not np.array_equal(result['D_v2'][1], result['C_perm_v2'][1])
    assert (result['C_fixed16'][1] == 16).all()
    assert np.array_equal(schedule(accepted, h, 'D_v2', 513, 50, 64)[0], result['D_v2'][0][:50])


def test_changed_manifest_rejected():
    cfg = read(CONFIG)
    cfg['input_manifest_sha256'] = '0' * 64
    with raises_match(ValueError, 'Input manifest'):
        verified_fit(ROOT / cfg['inputs'], cfg)


def test_complete_primary_before_auxiliary_and_reference():
    cfg = read(CONFIG)
    a, b = evaluation_order(cfg, '3090'), evaluation_order(cfg, '5080')
    assert len(a) == len(set(a)) == 24
    assert len(b) == len(set(b)) == 42
    assert all(sc != 'identified' and not v.endswith('_u50') for v, sc in b[:20])
    assert all(v.endswith('_u50') and sc != 'identified' for v, sc in b[20:35])
    assert all(sc == 'identified' for v, sc in b[35:])


def test_missing_never_zero_and_no_single_seed_proof():
    cfg = read(CONFIG)
    blank = result_report(cfg, '3090', {})
    assert blank['primary_interpretation'] == 'incomplete'
    assert blank['paired_effects']['50']['C_fixed16_u50']['mean_pp'] is None
    ev = {str(i): dict(variant=v, scenario=sc, completion_percent=91 if v.startswith('D_') else 90)
          for i, (v, sc) in enumerate(evaluation_order(cfg, '3090'))}
    complete = result_report(cfg, '3090', ev)
    assert complete['primary_interpretation'] == 'positive_in_this_case'
    assert not complete['superiority_proven']
    assert complete['paired_effects']['50']['C_fixed16_u50']['n'] == 1
    assert complete['paired_effects']['50']['C_fixed16_u50']['sample_sd_pp'] is None
    partial = copy.deepcopy(ev)
    del partial['2']
    assert result_report(cfg, '3090', partial)['primary_interpretation'] == 'incomplete'


def test_auxiliary_win_cannot_replace_primary_failure():
    cfg = read(CONFIG)
    ev = {str(i): dict(variant=v, scenario=sc, completion_percent=99 if v == 'D_v2_u50' else 80 if v == 'D_v2_u150' else 90)
          for i, (v, sc) in enumerate(evaluation_order(cfg, '5080'))}
    r = result_report(cfg, '5080', ev)
    assert r['primary_updates'] == 150
    assert r['primary_interpretation'] == 'superiority_not_demonstrated'


def test_resumed_budget_is_cumulative_and_reserves_shutdown():
    q = object.__new__(Queue)
    q.previous_used, q.active_start = 7000., 100.
    q.total_seconds, q.reserve = 7200., 120.
    q.cancelled = [False]
    q.plan = dict(min_free_gib=0, max_output_gib=12)
    q.a = SimpleNamespace(out=ROOT)
    with patch('time.monotonic', return_value=180.):
        assert q.used() == 7080.
        with raises_match(nine.BudgetFinished, '两小时'):
            q.guard()


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.FunctionTestCase(f) for n, f in sorted(globals().copy().items()) if n.startswith("test_") and callable(f))
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
