"""R27 tabulation. Seed, never clip or backend block, is the unit of inference."""
import csv,math,statistics as st
from pathlib import Path
from launch import R,BASE,cfg,read,write,sha
seeds=cfg['seeds']
methods=['Full','SuperMimic','B']
names={'Full':'ER-Mimic (Full)','B':'ER-Mimic w/o Response','SuperMimic':'SuperMimic (aligned)'}
measures=dict(completion_pct='完成率 (%)',wall_min='至最终检查点 (min)',exit_min='至进程退出 (min)',
              rmse32_rad='RMSE₃₂ (rad)',E_R4='E_R(4)',E_R8='E_R(8)',E_R32='E_R(32)')
headers=['method','seed','completed','clips',*measures,'norm_return','iterations','wm_updates','transitions','peak_allocated_MiB','peak_reserved_MiB','peak_device_used_MiB','timing_clean','finite','gpu','gpu_uuid','git','checkpoint_sha256','attempt','timing_attempt','original_wall_min','original_exit_min','original_timing_clean']
distcols=['method','seed','condition','completed','denom','completion_pct','delta_control_pp','delta_inertia_only_pp','ankle_pitch_sat_pct','scheduled','all_start_pct','common_completed','common_reached','common_pct','common_ankle_pitch_sat_pct','delta_SuperMimic_pp','delta_SuperMimic_sat_pp','nominal_disagreements','source']
def save(p,rows,fields=None):
    t=p.with_suffix('.csv.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader();w.writerows(rows)
    t.replace(p)
def endpoint(a):
    tr=read(a/'trial.json');d=read(a.parent/'completed.json')
    assert Path(d['attempt'])==a and tr['seed'] in seeds and tr['method'] in methods
    assert tr['protocol_sha256']==sha(R/'config/protocol.json')
    if tr['method']=='SuperMimic':
        assert tr['implementation']=='official_raw_wm_next_frame' and tr['aligned_sources_verified']
    l=read(a/'local/run.json');audit=read(a/'audit.json')
    assert l['policy_updates']==5000 and l['wm_updates']==25000 and l['env_steps']==12865536
    c=read(a/'calibration.json'); assert len(c)==11 and c[-1]['blocks']==116
    scores=read(a/'evaluation_10.json');ep=scores['episodes']
    assert len(ep)==163 and sum(x['complete'] for x in ep)==163-scores['n_failed']
    k=163-scores['n_failed'];h=read(a/'complete.json')['policy_10.pt']
    assert h==sha(a/'policy_10.pt')
    row=dict(method=tr['method'],seed=tr['seed'],completed=k,clips=163,completion_pct=100*k/163,
             wall_min=d['elapsed_s']/60,exit_min=d['through_process_exit_s']/60,norm_return=scores['norm_return'],
             iterations=l['policy_updates'],wm_updates=l['wm_updates'],transitions=l['env_steps'],
             peak_device_used_MiB=d['peak_device_used_MiB'],timing_clean=d['timing_clean'],
             finite=audit['finite'] and all(u['finite'] and u['weights_finite'] for u in c) and not any(x['nonfinite_steps'] for x in ep),
             gpu=tr['gpu'][0],gpu_uuid=tr['gpu'][1],git=tr['commit'],checkpoint_sha256=h,attempt=str(a.relative_to(R)))
    for key in ['peak_allocated_MiB','peak_reserved_MiB']:row[key]=audit.get(key)
    for key in list(measures)[3:]:row[key]=c[-1].get(key)
    row.update(timing_attempt=row['attempt'],original_wall_min=row['wall_min'],
               original_exit_min=row['exit_min'],original_timing_clean=row['timing_clean'])
    mark=R/'timing_repeat/accepted.json'
    if tr['method']=='SuperMimic' and tr['seed']==23005 and mark.exists():
        meta=read(mark)
        b=R/meta['repeat']
        assert not d['timing_clean'] and R/meta['original']==a and meta['policy_sha256']==h
        assert meta['original_sha256']==sha(a.parent/'completed.json')
        assert meta['repeat_sha256']==sha(b.parent/'completed.json')
        measured=read(b.parent/'completed.json')
        assert measured['timing_clean'] and not measured['other_compute'] and Path(measured['attempt'])==b
        assert read(b/'trial.json')['gpu'][:3]==tr['gpu'][:3]
        assert read(b/'training_summary.json')==read(a/'training_summary.json')
        row.update(wall_min=measured['elapsed_s']/60,exit_min=measured['through_process_exit_s']/60,
                   timing_attempt=meta['repeat'],timing_clean=True)
    return row
def collect():
    rows=[];curves=[]
    for s in seeds:
        for m in methods:
            p=R/'train'/f's{s}_{m}'/'completed.json'
            if not p.exists():continue
            a=Path(read(p)['attempt'])
            if not (a/'audit.json').exists() or not (a/'evaluation_10.json').exists():continue
            r=endpoint(a);assert (r['method'],r['seed'])==(m,s)
            rows.append(r)
            times=read(R/r['timing_attempt']/'checkpoints.json')['points']
            for i,x in enumerate(read(a/'calibration.json')):
                sc=a/f'evaluation_{i:02d}.json'
                val=read(sc) if sc.exists() else {}
                assert times[i]['sim_steps']==x['sim_steps']
                curves.append(dict(method=m,seed=s,iteration=x.get('policy_updates',x['iteration']),steps=x['sim_steps'],minutes=times[i]['elapsed_s']/60,
                                   original_minutes=x['elapsed_s']/60,timing_attempt=r['timing_attempt'],
                                   completed=163-val['n_failed'] if val else None,norm_return=val.get('norm_return'),
                                   **{key:x.get(key) for key in list(measures)[3:]}))
    return rows,curves
def stats(vals):
    return (st.median(vals),st.mean(vals),st.stdev(vals))
def paired(a,b,key):
    assert len(a)==len(b)==5 and [t['seed'] for t in a]==[t['seed'] for t in b]==seeds
    x=[z[key] for z in a];y=[z[key] for z in b]
    delta=[p-q for p,q in zip(x,y)]
    md,avg,sd=stats(delta); t=2.7764451051977987*sd/math.sqrt(5)
    sign=1 if key in ['completion_pct','common_pct','delta_control_pp','all_start_pct'] else -1
    w=sum(v*sign>1e-10 for v in delta);l=sum(v*sign< -1e-10 for v in delta)
    return dict(metric=key,reference=b[0]['method'],n=5,full_median=st.median(x),full_mean=st.mean(x),full_sd=st.stdev(x),
        ref_median=st.median(y),ref_mean=st.mean(y),ref_sd=st.stdev(y),delta_median=md,delta_mean=avg,delta_sd=sd,ci95_lo=avg-t,ci95_hi=avg+t,
        lower=sign==-1,wins=w,ties=5-w-l,losses=l)
def complete(g):
    return [x['seed'] for x in g]==seeds and all(x.get('finite',True) for x in g)
def paired_stats(rows,dist):
    result=[]
    for b in methods[1:]:
        left,right=([r for r in rows if r['method']==m] for m in ['Full',b])
        if not complete(left) or not complete(right):continue
        for key in measures:
            if key in ['wall_min','exit_min'] and (not all(x['timing_clean'] for x in left+right) or len({x['gpu_uuid'] for x in left+right})!=1):continue
            if all(x.get(key) is not None for x in left+right):
                result.append(dict(condition='primary',**paired(left,right,key)))
        for cond in sorted({r['condition'] for r in dist}):
            left,right=([r for r in dist if r['method']==m and r['condition']==cond] for m in ['Full',b])
            assert complete(left) and complete(right)
            for key in ('completion_pct','delta_control_pp','ankle_pitch_sat_pct','common_pct','common_ankle_pitch_sat_pct','all_start_pct'):
                if all(x.get(key) is not None for x in left+right):result.append(dict(condition=cond,**paired(left,right,key)))
    return result
