"""Identify where the CPU/Warp checks disagree. Never use failures for fit filtering."""
import statistics as st,csv
from launch import R,read,write,sha
def analyze(reps,out):
    summary=[]
    messages=[]
    for k,rep in enumerate(reps):
        c=rep['config'];blocks=rep['blocks']
        assert len(blocks)==516 and not rep['response_test_accessed']
        assert c==read(R/'config/backend_516.json')
        issue=lambda r:r['cross_response_rmse']>r['response_limit'] or r['forward_scaled_rmse']>c['forward_scaled_rmse_max'] or r['gpu_repeat_response_rmse']>r['repeat_limit']
        for scope in ['backend','archived_to_training']:
            for h in [4,8]:
                for f in [0.5,1.,2.]:
                    pairs=[(b,r) for b in blocks for r in b[scope] if r['horizon']==h and r['factor']==f]
                    assert len(pairs)==516
                    bad=[b for b,r in pairs if issue(r)]
                    summary.append(dict(run=k,scope=scope,horizon=h,factor=f,failed=len(bad),fit_failed=sum(b['split']=='fit' for b in bad),cal_failed=sum(b['split']=='cal' for b in bad),
                        forward=sum(r['forward_scaled_rmse']>c['forward_scaled_rmse_max'] for b,r in pairs),
                        response=sum(r['cross_response_rmse']>r['response_limit'] for b,r in pairs),
                        repeat=sum(r['gpu_repeat_response_rmse']>r['repeat_limit'] for b,r in pairs),
                        max_response_ratio=max(r['cross_response_rmse']/r['response_limit'] for b,r in pairs)))
        failures=[b for b in blocks if not b['passed']]
        causes=[any(b['initial_reconstruction_max_abs']>1e-8 or b['saved_pair_max_abs']>1e-8 or b['initial_state_transfer_max_abs']>1e-5 or b['cpu_repeat_max_abs']>1e-10 for b in blocks)]
        n_same=sum(any(issue(r) for r in b['backend']) for b in blocks)
        n_archive=sum(any(issue(r) for r in b['archived_to_training']) for b in blocks)
        messages.append(f"进程 {k} 共有 {len(failures)} 块超限。限定在同一训练场景进行 CPU 与 Warp 比较时有 {n_same} 块超限，归档场景与 Warp 比较时有 {n_archive} 块超限。"+('初态、CPU 重放或传输存在超限。' if causes[0] else '初态、CPU 重放和传输均未超限。'))
        x,y=(next(t for t in summary if t['run']==k and t['scope']=='archived_to_training' and t['factor']==1 and t['horizon']==h) for h in [4,8])
        messages.append(f"按原扰动幅度，四步有 {x['failed']}/516 块超限（fit {x['fit_failed']}/400、cal {x['cal_failed']}/116），八步有 {y['failed']}/516 块超限。")
    if all(any(t['failed'] for t in summary if t['scope']=='backend' and t['run']==k) for k in [0,1]):
        messages.append('固定训练场景后仍出现超限，场景配置差异无法单独解释该现象。正负分支差分再除以两倍扰动幅度会放大轨迹差异。检查未隔离出具体的接触求解或舍入机制，也未验证 32 步后端等价性。')
    with (out/'by_horizon.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    (out/'diagnosis.md').write_text('\n\n'.join(messages)+'\n')
if __name__=='__main__':
    ps=read(R/'phase0/prior_tolerance.json')
    assert all(sha(t['path'])==t['sha256'] for t in ps)
    analyze([read(t['path']) for t in ps],R/'phase0')
