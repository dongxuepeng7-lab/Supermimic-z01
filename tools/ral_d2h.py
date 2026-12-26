"""Two-hour paired D_v2 repair experiment; frozen inputs, fair controls, no best-checkpoint picking."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import ral_cd as base
import ral_cd_nine_hour as nine
from ral_cd_full_night import paired_summary, validate_evaluation
from ral_eight_hour import ROOT, atomic_json, digest, read, output_size

CONFIG = ROOT / 'configs/ral/d_two_hour_v1.json'
ADDITIONS = ('tools/ral_d2h.py', 'tools/ral_d2h_worker.py', 'configs/ral/d_two_hour_v1.json',
             'scripts/ral_3090_d2h.sh', 'scripts/ral_5080_d2h.sh')
BASE_CONTRACT = base.contract


def frozen_contract(params, motions):
    cfg = read(CONFIG)
    inputs = ROOT / cfg['inputs']
    return dict(BASE_CONTRACT(params, motions), d2h_files={n: digest(ROOT / n) for n in ADDITIONS},
                d2h_inputs=base.tree_hashes(inputs),
                reused_dv2_files={n: digest(ROOT / n) for n in
                                 ('tools/ral_dv2_worker.py', 'tools/ral_dv2_math.py',
                                  'tools/ral_cd_nine_hour.py', 'tools/ral_cd_full_night.py')})


def check_inputs(a, p):
    from ral_d2h_worker import verified_fit
    if (p['hours'], p['seed'], p['horizons'], p['formal_results'], p['response_test_accessed']) != (2, 513, [4, 8, 16, 32], False, False):
        raise ValueError('Prespecified two-hour design changed')
    verified_fit(a.inbox, p)
    current = frozen_contract(a.params, a.motions)
    source = read(a.inbox / 'manifest.json')['source_contract']
    for k in ('code_sha256', 'asset_sha256', 'params_sha256', 'motions', 'files', 'versions'):
        if source[k] != current[k]:
            raise ValueError('Original source contract differs: ' + k)
    for name, h in p['required_existing_files_sha256'].items():
        if digest(ROOT / name) != h:
            raise ValueError('Old dependency changed: ' + name)
    for name in ('tools/ral_dv2_worker.py', 'tools/ral_dv2_math.py'):
        if digest(ROOT / name) != source['dv2_files'][name]:
            raise ValueError('Frozen D_v2 implementation changed: ' + name)
    import torch
    if not torch.cuda.is_available() or a.machine not in torch.cuda.get_device_name():
        raise ValueError('GPU does not match machine role')
    return current


class Queue(nine.Queue):
    def guard(self, _pid=None):
        base.Queue.guard(self, _pid)
        if self.used() >= self.total_seconds - self.reserve:
            raise nine.BudgetFinished('两小时预算收尾；已完成结果保留，缺失项不记零')
        if time.monotonic() - self.last_size_check >= 30:
            self.last_size_check = time.monotonic()
            self.state['output_gib'] = output_size(self.a.out) / 2**30
            if self.state['output_gib'] >= self.plan['max_output_gib']:
                raise RuntimeError('Output cap reached')
            self.save()

    def job(self, *args, **kwargs):
        try:
            return super().job(*args, **kwargs)
        except nine.BudgetFinished:
            raise nine.BudgetFinished('两小时预算截止；保留完整检查点，未完成评估不记零') from None

    def worker(self, kind, result, variant=None):
        cmd = [sys.executable, '-u', ROOT / 'tools/ral_d2h_worker.py', kind,
               '--inputs', self.a.inbox, '--config', CONFIG, '--params', self.a.params,
               '--motions', self.a.motions, '--machine', self.a.machine, '--out', result]
        if variant:
            cmd += ['--variant', variant]
        return cmd, result


def evaluation_order(p, machine):
    profile = p['machines'][machine]
    primary = profile['primary_updates']
    budgets = [primary] + [n for n in profile['checkpoints'] if n != primary]
    order = []
    # Whole five-condition primary comparison before auxiliary/reference cells.
    for n in budgets:
        for sc in p['evaluation']['primary_scenarios']:
            if n == primary:
                order.append(('C_parent_live', sc))
            order.extend((f'{v}_u{n}', sc) for v in ('D_v2', 'C_fixed16', 'C_perm_v2'))
    for sc in p['evaluation']['scenarios']:
        if sc not in p['evaluation']['primary_scenarios']:
            order.append(('C_parent_live', sc))
            for n in budgets:
                order.extend((f'{v}_u{n}', sc) for v in ('D_v2', 'C_fixed16', 'C_perm_v2'))
    return order


def result_report(p, machine, evaluations):
    cells = {str(p['seed']): {}}
    c = cells[str(p['seed'])]
    for e in evaluations.values():
        c.setdefault(e['variant'], {})[e['scenario']] = e['completion_percent']
    missing = [dict(variant=v, scenario=sc) for v, sc in evaluation_order(p, machine) if sc not in c.get(v, {})]
    effects = {}
    for n in p['machines'][machine]['checkpoints']:
        effects[str(n)] = {v: paired_summary(cells, f'D_v2_u{n}', v, p['evaluation']['primary_scenarios'], [p['seed']])
                           for v in (f'C_fixed16_u{n}', f'C_perm_v2_u{n}', 'C_parent_live')}
    primary = effects[str(p['machines'][machine]['primary_updates'])]
    means = [v['mean_pp'] for v in primary.values()]
    complete = all(v is not None for v in means)
    direction = 'incomplete' if not complete else ('positive_in_this_case' if all(v > 0 for v in means) else 'superiority_not_demonstrated')
    return dict(completion_percent=cells, paired_effects=effects,
                primary_updates=p['machines'][machine]['primary_updates'], primary_interpretation=direction,
                matrix=dict(expected=len(evaluation_order(p, machine)), completed=len(evaluations), missing=missing),
                independent_seed_count=1, formal_results=False, superiority_proven=False,
                source_calibration_device='3090', response_test_accessed=False,
                interpretation='Single pre-existing calibration-eligible case; paired controls; no cross-GPU pooling or best-checkpoint selection. All five primary scenarios required per contrast. Seen motions/actuator endpoints; no new hardware or unseen-task evidence.')


def summarize(q):
    r = result_report(q.plan, q.a.machine, q.state['evaluations'])
    r.update(status=q.state['status'], machine=q.a.machine, active_seconds=q.used(), budget_hours=2,
             failures=q.state.get('failed_training', {}), pairing_verified=q.state.get('pairing_verified', False))
    atomic_json(q.a.out / 'summary.json', r)
    return r


def check_pairing(q):
    import numpy as np
    runs = {v: q.a.out / path for v, path in q.state.get('training_runs', {}).items()}
    if set(runs) != set(q.plan['variants']):
        q.state['pairing_verified'] = False
        return
    for n in q.plan['machines'][q.a.machine]['checkpoints']:
        records = [read(path / f'u{n:03d}/run.json') for path in runs.values()]
        for k in ('init_sha256', 'start_schedule_sha256', 'input_manifest_sha256', 'completed_updates',
                  'computed_steps', 'anchor_ids_sha256', 'anchor_rows', 'training'):
            if any(r[k] != records[0][k] for r in records[1:]):
                raise ValueError('Paired training differs: ' + k)
    with np.load(runs['D_v2'] / 'schedule.npz') as d, np.load(runs['C_perm_v2'] / 'schedule.npz') as c:
        if not np.array_equal(np.sort(d['horizons'], axis=1), np.sort(c['horizons'], axis=1)):
            raise ValueError('D/permutation per-update horizon budgets differ')
    q.state['pairing_verified'] = True
    q.save()


def evaluate(q, variant, scenario):
    run = q.a.out / q.state['models'][variant]
    checkpoint = run / 'last.pt'
    h = digest(checkpoint)
    def check(path):
        r = read(path)
        validate_evaluation(r, scenario, h, q.state['contract']['motions'])
        initial = r['scenario_readback']['initial_state_sha256']
        params = r['scenario_readback']['effective_parameters']
        if q.state.setdefault('common_eval_initial_state', initial) != initial:
            raise ValueError('Initial state mismatch')
        if q.state.setdefault('scenario_readbacks', {}).setdefault(scenario, params) != params:
            raise ValueError('Scenario parameters mismatch')
        r.update(checkpoint_weights='live FP32', variant=variant, training_seed=q.plan['seed'],
                 stage=q.plan['stage'], original_certified_D=False)
        atomic_json(path, r)
    name = f'eval_{scenario}_{variant}'
    path = q.job(name, lambda folder: ([sys.executable, '-u', ROOT / 'tools/ral_stress_eval.py',
                  '--run', run, '--checkpoint', checkpoint, '--params', q.a.params, '--motions', q.a.motions,
                  '--scenario', scenario, '--out', folder / 'evaluation.json'], folder / 'evaluation.json'), check=check)
    r = read(path)
    q.state['evaluations'][name] = dict(seed=q.plan['seed'], variant=variant, scenario=scenario,
               checkpoint_sha256=h, result=str(path.relative_to(q.a.out)), sha256=digest(path),
               completion_percent=100 * sum(bool(x['complete']) for x in r['episodes']) / len(r['episodes']))
    q.save()
    summarize(q)


def work(q):
    q.state.setdefault('training_runs', {})
    q.state.setdefault('failed_training', {})
    parent = q.job('parent_live', lambda folder: q.worker('live', folder / 'run'))
    q.state['models']['C_parent_live'] = str(parent.relative_to(q.a.out))
    q.save()
    for v in q.plan['variants']:
        def check(path):
            r = read(path / 'run.json')
            if r['status'] != 'completed' or r['smoke_only']:
                raise ValueError('Incomplete/smoke training')
            for n in q.plan['machines'][q.a.machine]['checkpoints']:
                snap = read(path / f'u{n:03d}/run.json')
                if snap['checkpoint_sha256'] != digest(path / f'u{n:03d}/last.pt') or snap['completed_updates'] != n:
                    raise ValueError('Checkpoint differs')
        try:
            path = q.job('train_' + v, lambda folder, v=v: q.worker('train', folder / 'run', v), check=check)
        except RuntimeError as e:
            entry = q.state['jobs'][q.state['current']]
            tail = (q.a.out / entry['log']).read_text(errors='replace')[-5000:]
            if 'Common all-fit action-drift guard exceeded' not in tail:
                raise
            q.state['failed_training'][v] = str(e)
            q.save()
            continue
        q.state['failed_training'].pop(v, None)
        q.state['training_runs'][v] = str(path.relative_to(q.a.out))
        for n in q.plan['machines'][q.a.machine]['checkpoints']:
            q.state['models'][f'{v}_u{n}'] = str((path / f'u{n:03d}').relative_to(q.a.out))
        q.save()
    check_pairing(q)
    for v, sc in evaluation_order(q.plan, q.a.machine):
        if v in q.state['models']:
            evaluate(q, v, sc)
    r = summarize(q)
    q.state['status'] = 'completed_with_failed_branches' if r['matrix']['missing'] else 'completed'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--machine', choices=['3090', '5080'], required=True)
    p.add_argument('--session', default='d2h_01')
    for flag in ('check-inputs', 'status', 'continue-session'):
        p.add_argument('--' + flag, action='store_true')
    a = p.parse_args()
    os.chdir(ROOT)
    if not re.fullmatch(r'[A-Za-z0-9_-]+', a.session):
        p.error('Unsafe session')
    plan = read(CONFIG)
    a.out = ROOT / 'logs/ral_d2h' / f'{a.session}_{a.machine}'
    a.params = ROOT / 'release/ral/params.csv'
    a.motions = ROOT / 'data/motions/z01_lafan_v2_clean'
    a.inbox = ROOT / plan['inputs']
    a.after = None
    if a.status:
        if not (a.out / 'status.json').exists():
            p.error('任务尚未启动：' + str(a.out))
        s = read(a.out / 'status.json')
        print(json.dumps({k: s.get(k) for k in ('status', 'current', 'budget_used_seconds', 'reason', 'failed_training')}, ensure_ascii=False, indent=2))
        return
    check_inputs(a, plan)
    if a.check_inputs:
        print(json.dumps(dict(ready=True, machine=a.machine, hours=2, seed=513,
                             source='shared verified3090parent and calibration',
                             checkpoints=plan['machines'][a.machine]['checkpoints'],
                             evaluation_cells=len(evaluation_order(plan, a.machine)), gpu_training_started=False), ensure_ascii=False, indent=2))
        return
    launch = ROOT / 'logs/ral_d2h/launchers'
    launch.mkdir(parents=True, exist_ok=True)
    with (launch / f'{a.session}_{a.machine}.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
        gpulock = ROOT / 'logs/ral_8h' / ('.gpu_' + hashlib.sha256(visible.encode()).hexdigest()[:12] + '.lock')
        with base.gpu_lock(gpulock) as fd:
            base.contract = frozen_contract
            q = Queue(a, plan, fd, time.monotonic())
            launcher = launch / f'{a.session}_{a.machine}.json'
            atomic_json(launcher, dict(status='running', pid=os.getpid(), machine=a.machine, started_unix=time.time()))
            try:
                work(q)
            except nine.BudgetFinished as e:
                q.state.update(status='budget_exhausted', reason=str(e))
            except BaseException as e:
                q.state.update(status='stopped', reason=str(e))
                raise
            finally:
                q.state['finished_unix'] = time.time()
                q.save()
                try:
                    summarize(q)
                    base.review_package(q)
                except Exception as e:
                    q.state['review_package_error'] = str(e)
                    q.save()
                atomic_json(launcher, dict(status=q.state['status'], pid=os.getpid(), machine=a.machine,
                                          finished_unix=time.time(), queue_status=str(a.out / 'status.json')))
    print('Final status: ' + q.state['status'], flush=True)


if __name__ == '__main__':
    main()
