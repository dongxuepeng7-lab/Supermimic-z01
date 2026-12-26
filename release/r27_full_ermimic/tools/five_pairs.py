"""Independent verification of the ten local endpoints and their paired CIs."""
from records import *
import json
from scipy.stats import t
from launch import inputs
inputs()
assert read(R/'phase1_gate.json')['passed']
rows,curves=collect()
with (R/'paired_statistics.csv').open() as f:paired_output={z['metric']:z for z in csv.DictReader(f) if z['condition']=='primary' and z['reference']=='B'}
assert set(paired_output)==set(measures)
left,right=([x for x in rows if x['method']==m] for m in ['Full','B'])
assert complete(left) and complete(right)
assert len({x['gpu_uuid'] for x in left+right})==1 and all(z['timing_clean'] for z in left+right)
for k,z in paired_output.items():
    vec=[u[k]-v[k] for u,v in zip(left,right)]
    m=st.mean(vec);low,high=t.interval(.95,len(vec)-1,loc=m,scale=st.stdev(vec)/len(vec)**.5)
    for field,val in [('delta_mean',m),('ci95_lo',low),('ci95_hi',high)]:assert abs(float(z[field])-val)<1e-10
pairedclips=[];posterior=[];counts=[]
for a,b in zip(left,right):
    seed=a['seed']
    pp,qq=(R/x['attempt'] for x in [a,b])
    u,v=(read(k/'local/run.json') for k in [pp,qq])
    assert u['initial_module_sha256']==v['initial_module_sha256']
    assert {k for k,z in u['args'].items() if z!=v['args'][k] and 'dir' not in k}=={'response_weight','experiment_group'}
    for p in [pp,qq]:
        sha_map=read(p/'complete.json');assert len(sha_map)==11 and all(sha(p/k)==h for k,h in sha_map.items())
        assert [x['sim_steps'] for x in read(p/'checkpoints.json')['points']]==cfg['targets']
        assert all(read(p/'local/run.json')[field]==cfg['inputs'][key] for field,key in [('asset_sha256','asset_tree_sha256'),('params_sha256','params_sha256'),('motion_sha256','motion_sha256'),('response_sha256','response_manifest_sha256')])
        assert all(g['weights_finite'] and g['finite'] and g['blocks']==116 for g in read(p/'calibration.json'))
        with (p/'local/fixed_response_metrics.csv').open() as f:vs=list(csv.DictReader(f))
        assert len(vs)==5000
        for i,z in enumerate(vs,1):
            n=float(z['forward_grad_norm']);d=float(z['response_grad_norm'])
            weight=min(.05*min(i/250,1),.1*n/max(d,1.e-12)/8) if p==pp else 0.
            assert math.isclose(weight,float(z['effective_weight']),rel_tol=5e-6)
    first,second=({r['motion_id']:r for r in read(j/'evaluation_10.json')['episodes']} for j in [pp,qq])
    assert len(first)==163 and first.keys()==second.keys()
    for name,r in first.items():
        x=second[name]
        assert r['planned_s']==x['planned_s'] and r['nonfinite_steps']==x['nonfinite_steps']==0
        pairedclips.append(dict(seed=seed,motion_id=name,Full=r['complete'],B=x['complete'],difference=r['complete']-x['complete'],planned_s=r['planned_s'],Full_valid_s=r['valid_s'],B_valid_s=x['valid_s']))
    win,eq,loss=(sum(z['seed']==seed and z['difference']==k for z in pairedclips) for k in [1,0,-1])
    assert win-loss==a['completed']-b['completed']
    n=read(pp/'audit.json')
    counts.append(dict(seed=seed,Full=a['completed'],B=b['completed'],Full_only=win,same=eq,B_only=loss,delta_pp=a['completion_pct']-b['completion_pct'],additional_minutes=a['wall_min']-b['wall_min'],Full_weight_median_after_ramp=n['median_effective'],Full_capped_pct=100*n['clipped_fraction']))
assert len(pairedclips)==815
save(R/'ablation_per_clip.csv',pairedclips);save(R/'ablation_seed_pairs.csv',counts)
print(counts)
print('verified all t intervals, 110 snapshots, 50,000 weights and 815 seed-clips')
