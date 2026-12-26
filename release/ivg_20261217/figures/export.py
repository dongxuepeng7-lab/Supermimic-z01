"""Rebuild the Z01 figure set from verified, matched seed-level results (no GPU needed)."""
from pathlib import Path
import csv
import statistics as st
import os
import math
from collections import defaultdict
import hashlib

HOME=Path(__file__).resolve().parent
DATA=HOME/'data'
def read(name):
    with (DATA/(name+'.csv')).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (DATA/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def check_inputs():
    for line in (DATA/'input_sha256.txt').read_text().splitlines():
        h,f=line.split('  ',1)
        if hashlib.sha256((DATA/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f'Input changed: {f}')

check_inputs()
loads=read('paired_load_by_seed')
push=read('paired_endpoints')
detail=read('paired_detail')
interval=read('seed_intervals')
effects=read('paired_effects')
family=read('by_family')
seeds=set(map(str,range(23001,23006)))
conds=['Reference','Inertia','15%','30%']
force=[0,60,100,140,200,300,400,0]
def mean(rows,k): return st.mean(float(r[k]) for r in rows)
def total(rows,k):return sum(int(r[k]) for r in rows)
def match(rows,**kv):
    return [row for row in rows if all(row[k]==str(v) for k,v in kv.items())]
def only(rows,**kv):
    r,=match(rows,**kv)
    return r
def close(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-8),(a,b)

def ci(rows,metric,prior):
    arr=[float(r[metric]) for r in rows]
    mid=st.mean(arr)
    d=2.7764451051977987*st.stdev(arr)/math.sqrt(len(arr))
    for k,x in zip(('mean','lo','hi'),[mid,mid-d,mid+d]):
        close(x,prior[k])
    return [mid,mid-d,mid+d]

payload=[]
for c in conds:
    part=match(loads,condition=c)
    assert len(part)==5 and {r['seed'] for r in part}==seeds
    for v in part:
        f=match(family,condition=c,seed=v['seed'])
        assert len(f)==8 and total(f,'n')==163
        for k in ('B_n','aligned_n'): assert total(f,k)==int(v[k])
        close(100*(int(v['B_n'])-int(v['aligned_n']))/163,v['gap_pp'])
    vals={k:total(part,k) for k in ('B_n','aligned_n','B_only','aligned_only','both','neither')}
    assert sum(vals[k] for k in ('B_only','aligned_only','both','neither'))==815
    gap,lo,hi=ci(part,'gap_pp',only(effects,block='payload',level=c,metric='gap_pp'))
    delta,dlo,dhi=ci(part,'gap_change_pp',only(effects,block='payload',level=c,metric='gap_change_pp'))
    payload.append(dict(condition=c,scheduled=815,**vals,B_pct=100*vals['B_n']/815,
                        aligned_pct=100*vals['aligned_n']/815,gap_pp=gap,lo=lo,hi=hi,
                        change_vs_control_pp=delta,change_lo=dlo,change_hi=dhi,
                        seeds_B_higher=sum(float(r['gap_pp'])>0 for r in part)))
save('load_plot',payload)
names={'fallAndGetUp':('摔倒与起身','Fall and get up'),'walk':('行走','Walk'),'jumps':('跳跃','Jump'),
       'run':('跑步','Run'),'sprint':('冲刺','Sprint'),'dance':('舞蹈','Dance'),
       'fight':('格斗','Fight'),'fightAndSports':('格斗与运动','Fight and sports')}
families=[]
for key,pair in names.items():
    f=match(family,condition='30%',family=key)
    n,b,a=[total(f,k) for k in ('n','B_n','aligned_n')]
    families.append(dict(family=key,zh=pair[0],en=pair[1],trials=n,B=b,aligned=a,net=b-a))
assert sum(r['net'] for r in families)==47
save('motion_30pct_plot',families)
heavy=match(loads,condition='30%')
save('seed_30pct_plot',[dict(seed=r['seed'],trials=163,B=int(r['B_n']),aligned=int(r['aligned_n']),
       net=int(r['B_n'])-int(r['aligned_n'])) for r in heavy])

assert [int(r['force_N']) for r in push]==force
pplot=[]
for j,r in enumerate(push):
    part=match(detail,branch=j)
    assert len(part)==5 and {row['seed'] for row in part}==seeds
    assert int(r['branch'])==j and int(r['common_reached'])==353 and int(r['both_zero_complete'])==336 and int(r['both_zero_twice'])==334
    for k in ['common_reached','both_zero_complete','both_zero_twice']+[m+'_'+v for m in ('B','aligned') for v in ('complete','kept','kept_stable')]:
        close(total(part,k),r[k])
    for k in ['gap_pp','change_vs_control_pp']+[m+'_'+v for m in ('B','aligned') for v in ('pct','knee_pitch','ankle_pitch')]:
        close(mean(part,k),r[k])
    for row in part:
        for m in ('B','aligned'):
            close(row[m+'_pct'],100*int(row[m+'_complete'])/int(row['common_reached']))
        close(float(row['B_pct'])-float(row['aligned_pct']),row['gap_pp'])
        close(float(row['gap_pp'])-float(only(detail,branch=0,seed=row['seed'])['gap_pp']),row['change_vs_control_pp'])
    mu,lo,hi=ci(part,'change_vs_control_pp',only(interval,branch=j,metric='change_vs_control_pp'))
    result={k:r[k] for k in ('branch','force_N','role','common_reached','B_complete','aligned_complete','B_pct','aligned_pct',
       'gap_pp','both_zero_complete','B_kept','aligned_kept','both_zero_twice','B_kept_stable','aligned_kept_stable',
       'B_knee_pitch','aligned_knee_pitch','B_ankle_pitch','aligned_ankle_pitch')}
    result.update(change_vs_control_pp=mu,change_lo=lo,change_hi=hi)
    pplot.append(result)
save('push_plot',pplot)
active=pplot[:7]
if __name__=='__main__':
    print('Verified 20 load rows, 160 motion-family rows and 40 push rows. Plotted gap totals and seed intervals match the verified summaries.')
