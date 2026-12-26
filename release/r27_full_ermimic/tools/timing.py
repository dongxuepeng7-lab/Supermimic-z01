"""Audit the cold clock independently of calibration and return values."""
from records import R,read,csv,st,save
def audittime(rows):
    data=[]
    for r in rows:
        a=R/r['timing_attempt'];clock=read(a/'checkpoints.json');trial=read(a/'trial.json')
        with (a/'gpu.csv').open() as f:monitor=list(csv.DictReader(f))
        assert monitor and trial['gpu'][1]==r['gpu_uuid']
        first=clock['points'][0]['elapsed_s'];last=clock['points'][-1]['elapsed_s']
        first_policy=clock['events'].get('first_policy_update_completed')
        data.append(dict(method=r['method'],seed=r['seed'],gpu_uuid=r['gpu_uuid'],timing_attempt=r['timing_attempt'],
           original_timing_clean=r['original_timing_clean'],original_wall_min=r['original_wall_min'],
           driver=trial['gpu'][2],start_utilization_pct=trial['gpu'][3],start_device_MiB=trial['gpu'][4],
           total_samples=len(monitor),other_compute_samples=sum(x['other_compute']!='[]' for x in monitor),
           startup_60s_total_utilization_pct=st.mean(float(x['gpu_pct']) for x in monitor if float(x['elapsed_s'])<60),
           peak_device_MiB=max(int(x['used_MiB']) for x in monitor),peak_temp_C=max(int(x['temperature_C']) for x in monitor),
           initial_export_min=first/60,first_policy_min=first_policy/60 if first_policy else None,final_min=last/60,
           process_exit_min=r['exit_min'],torch=clock.get('torch'),cuda=clock.get('cuda')))
    if data:save(R/'timing_audit.csv',data)
    return data
