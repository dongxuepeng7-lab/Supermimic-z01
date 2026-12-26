"""Recompute failures with the original thresholds, retaining individual reasons."""
import sys
from launch import R,read,write,sha
from ral_online_night import compare_backend_processes
from pathlib import Path
import csv
base=Path(sys.argv[1])
tables=[base/f'backend_full_r{r}' for r in range(2)]
stats=[];failed=[]
for k,d in enumerate(tables):
    data=read(d/'summary.json')
    assert data['status']=='completed' and len(data['blocks'])==516 and not data['response_test_accessed']
    c=data['config']
    assert c==read(R/'config/backend_516.json')
    labels=set()
    for x in data['blocks']:
        causes=[]
        if max(x['initial_reconstruction_max_abs'],x['saved_pair_max_abs'])>c['cpu_reconstruction_max_abs']:causes.append('reconstruction')
        if x['cpu_repeat_max_abs']>c['cpu_repeat_max_abs']:causes.append('cpu_repeat')
        if x['initial_state_transfer_max_abs']>c['initial_state_transfer_max_abs']:causes.append('state_transfer')
        for test in ['backend','archived_to_training']:
            for r in x[test]:
                flags=[]
                if r['cross_response_rmse']>r['response_limit']:flags.append('response')
                if r['forward_scaled_rmse']>c['forward_scaled_rmse_max']:flags.append('forward')
                if r['gpu_repeat_response_rmse']>r['repeat_limit']:flags.append('repeat')
                if flags: failed.append(dict(run=k,split=x['split'],block=x['block_id'],test=test,reason='|'.join(flags),**r))
                causes.extend(flags)
        assert (not causes)==x['passed']
        stats.append(dict(run=k,split=x['split'],block=x['block_id'],passed=int(not causes),**{t:int(t in causes) for t in ['response','forward','repeat','cpu_repeat','reconstruction','state_transfer']}))
        assert x['block_id'] not in labels
        labels.add(x['block_id'])
cross=compare_backend_processes(*tables)
write(base/'cross_process.json',cross)
def csvfile(target,items):
    with target.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader();w.writerows(items)
if failed: csvfile(base/'violations.csv',failed)
csvfile(base/'block_status.csv',stats)
summary=dict(cross_process_repeat_failures=sum(not r['passed'] for r in cross['blocks']),total=516,independent_runs=[])
for k in range(2):
    x=[s for s in stats if s['run']==k]
    summary['independent_runs'].append(dict(run=k,failed=sum(not v['passed'] for v in x),
        fit_failures=sum(not v['passed'] and v['split']=='fit' for v in x),
        cal_failures=sum(not v['passed'] and v['split']=='cal' for v in x),
        **{t:sum(v[t] for v in x) for t in ['response','forward','repeat','cpu_repeat','reconstruction','state_transfer']}))
write(base/'summary.json',summary)
print(summary)
from diagnosis import analyze
analyze([read(d/'summary.json') for d in tables],base)
