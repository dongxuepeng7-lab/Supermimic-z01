"""Use the original continuation endpoints. Never combine repeated sham trials."""
from records import *
import sys
sys.path.insert(0,str(R/'tools/ivg27'))
import ivg_continue_report as vr
out=R/'disturbance'
def tabulate(rows):
    assert len(rows)==15
    table=[]
    for seed in seeds:
        allpush={m:vr.verify(out,m,seed) for m in methods}
        common=set.intersection(*(vr.yes(gs[0],'reached') for gs in allpush.values()))
        assert common
        for m in methods:
            p=out/m/f'payload_{seed}.csv'
            meta=read(p.with_suffix('.json'))
            h=next(r['checkpoint_sha256'] for r in rows if r['method']==m and r['seed']==seed)
            assert meta['actor']==h and meta['csv']==sha(p) and meta['method']==m and meta['seed']==seed
            assert meta['params']==cfg['inputs']['params_sha256'] and meta['config']==cfg['base_sha256']
            assert meta['script']==sha(R/'tools/ivg27/robustness.py')
            assert read(out/m/f'continue_{seed}.json')['actor']==h
            with p.open() as f:payload=list(csv.DictReader(f))
            assert len(payload)==652
            with (R/'config/ivg27'/f'link_factors_{seed}.csv').open() as f:motions=[r['motion'] for r in csv.DictReader(f)]
            assert len(set(motions))==163
            count=[]
            for level in range(4):
                sub=payload[163*level:163*(level+1)]
                assert [r['motion'] for r in sub]==motions
                assert all(r['method']==m and int(r['seed'])==seed and int(r['level'])==level and int(r['payload_pct'])==[0,0,15,30][level] and int(r['inertia'])==int(level!=0) and int(r['complete']) in (0,1) for r in sub)
                count.append(sum(int(r['complete']) for r in sub))
            for i,cond in [(0,'nominal'),(1,'inertia'),(3,'payload30')]:
                table.append(dict(method=m,seed=seed,condition=cond,completed=count[i],denom=163,completion_pct=100*count[i]/163,
                    delta_control_pp=100*(count[i]-count[0])/163,delta_inertia_only_pp=100*(count[i]-count[1])/163 if i else None,
                    scheduled=163,nominal_disagreements=len(meta['nominal_differences']) if 'nominal_differences' in meta else None,source=str(p.relative_to(R))))
            gs=allpush[m];details=vr.describe(m,seed,gs)
            for j,cond in [(0,'sham0'),(3,'push140'),(7,'sham_repeat')]:
                d=details[j];g=gs[j]
                common_done=sum(int(g[k]['complete']) for k in common)
                common_sat=100*st.mean(int(g[k][g[k]['support']+'_ankle_pitch_sat'])/int(g[k]['substeps']) for k in common)
                table.append(dict(method=m,seed=seed,condition=cond,completed=d['complete'],denom=d['reached'],completion_pct=d['continuation_pct'],
                    delta_control_pp=d['delta_pp'],ankle_pitch_sat_pct=d['support_ankle_pct'],scheduled=77,all_start_pct=d['all_start_pct'],
                    common_completed=common_done,common_reached=len(common),common_pct=100*common_done/len(common),common_ankle_pitch_sat_pct=common_sat,
                    source=str((out/m/f'continue_{seed}.csv').relative_to(R))))
    for x in table:
        ref=next(z for z in table if z['method']=='SuperMimic' and z['seed']==x['seed'] and z['condition']==x['condition'])
        x['delta_SuperMimic_pp']=x['completion_pct']-ref['completion_pct']
        if 'ankle_pitch_sat_pct' in x:x['delta_SuperMimic_sat_pp']=x['ankle_pitch_sat_pct']-ref['ankle_pitch_sat_pct']
    assert len(table)==90
    return table
