from launch import R,cfg,read
import csv,time,subprocess
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
print(time.strftime('%F %T %Z'))
for unit in ['r27-aligned-first','r27-aligned-queue','r27-finalize','r27-curve-backfill']:
    print(unit,subprocess.run(['systemctl','--user','is-active',unit],capture_output=True,text=True).stdout.strip())
if (R/'timing_repeat/accepted.json').exists():
    print('23005 独立计时复核已通过，耗时 %.2f min'%read(R/'timing_repeat/accepted.json')['repeat_wall_min'])
else:
    for cur in sorted((R/'timing_repeat').glob('run*/s*/current.json')):
        path=R/read(cur)['attempt']
        hist=(path/'training.jsonl').read_text().splitlines() if (path/'training.jsonl').exists() else []
        n=__import__('json').loads(hist[-1])['updates'] if hist else 0
        print('SuperMimic 23005 独立计时复测',cur.parent.parent.name,n,'/5000','启动后' if (path/'pid.json').exists() else '等待空闲')
for s in cfg['seeds']:
    for m in ['Full','B','SuperMimic']:
        p=R/'train'/f's{s}_{m}'
        if not (p/'current.json').exists():continue
        a=R/read(p/'current.json')['attempt']
        print(m,s,end='  ')
        if (p/'completed.json').exists():
            x=read(p/'completed.json')
            print('训练耗时 %.2f min'%(x['elapsed_s']/60),end='  ')
            if (a/'evaluation_10.json').exists():
                print('完成 %d/163'%(163-read(a/'evaluation_10.json')['n_failed']),end='  ')
            print('已评分 %d/11'%len(list(a.glob('evaluation_*.json'))))
        elif (a/'process.json').exists():print('请查进程返回码和训练日志',read(a/'process.json')['returncode'])
        elif m=='SuperMimic' and (a/'gpu.csv').exists():
            import json
            g=rows(a/'gpu.csv')
            lines=(a/'training.jsonl').read_text().splitlines() if (a/'training.jsonl').exists() else []
            if g:
                it=json.loads(lines[-1])['updates'] if lines else 0
                print('训练',it,'/5000','世界模型',it*5,'/25000','已耗时 %.2f min'%(float(g[-1]['elapsed_s'])/60),'整卡显存峰值',max(int(q['used_MiB']) for q in g),'MiB','其他计算进程采样',sum(q['other_compute']!='[]' for q in g))
            else: print('初始化中')
        elif (a/'local/train_metrics.csv').exists():
            t=rows(a/'local/train_metrics.csv')
            g=rows(a/'gpu.csv')
            if t and g:
                print('训练',t[-1]['iteration'],'/5000','世界模型',t[-1]['wm_updates'],'/25000','已耗时 %.2f min'%(float(g[-1]['elapsed_s'])/60),'整卡显存峰值',max(int(q['used_MiB']) for q in g),'MiB','其他计算进程采样',sum(q['other_compute']!='[]' for q in g))
            else:print('初始化中')
        elif (R/'backfill_hold.json').exists():
            print('等待同卡空闲，正在补评一个不计时的早期检查点')
        else:
            from launch import query,apps
            print('等待空闲或启动中。整卡负载',query('gpu','utilization.gpu')[0][0],'% ，其他计算进程数',len(apps()))
for p in sorted((R/'tolerance').glob('backend_full_r*/summary.json')):
    print(p.parent.name,len(read(p)['blocks']),'/516')
if (R/'phase1_gate.json').exists():
    g=read(R/'phase1_gate.json')
    print('Phase 1',g['passed'],g['checks'])
else:print('Phase 1 尚未判定')

for mode in ['payload','continue']:
    if (R/'disturbance').is_dir():
        print(mode,len(list((R/'disturbance').glob('*/'+mode+'_*.json'))),'/15')
for name in ['R27_endpoints','R27_complete']:
    if (R/(name+'.json')).exists():print('已校验归档',R/read(R/(name+'.json'))['file'])
