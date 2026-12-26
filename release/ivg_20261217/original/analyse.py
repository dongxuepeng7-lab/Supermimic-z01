"""Recalculate paired IV-G endpoints from the two immutable CSV sets, without running actors."""
from pathlib import Path
import csv
import json
import hashlib
import re
import math
import statistics as st

from scipy.stats import t, binomtest

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'
TAB=ROOT/'tables'
SEEDS=range(23001,23006)
METHODS=('B','aligned')
LABELS=['Reference','Inertia','15%','30%']
BLOCKS={'ivg01':[0,60,100,140],'ivg_high':[0,200,300,400]}


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (TAB/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def contrast(values):
    assert len(values)==5
    mu=st.mean(values)
    sd=st.stdev(values)
    margin=sd*t.ppf(.975,4)/math.sqrt(5)
    pos=sum(x>1e-9 for x in values)
    neg=sum(x< -1e-9 for x in values)
    p=binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.
    return dict(mean=mu,sd=sd,lo=mu-margin,hi=mu+margin,positive=pos,zero=5-pos-neg,negative=neg,sign_p=p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def episodes(block,kind,method,seed):
    p=RAW/block/method/f'{kind}_{seed}.csv'
    m=json.loads(p.with_suffix('.json').read_text())
    assert sha(p)==m['csv'] and sha(ROOT/'audit/robustness.py')==m['script']
    assert m['method']==method and m['seed']==seed
    rows=read(p)
    assert all(r['method']==method and int(r['seed'])==seed for r in rows)
    assert len(rows)==(652 if kind=='payload' else 308)
    return [{r["motion"]:r for r in rows if int(r["level"])==i} for i in range(4)],m


def rmse(group, names):
    return math.sqrt(sum(float(group[n]['sse_rad2']) for n in names)/sum(int(group[n]['n_angles']) for n in names))


def sat(group, names, joint):
    return 100*st.mean(int(r[r['support']+'_'+joint+'_sat'])/int(r['substeps']) for n in sorted(names) for r in [group[n]])


def analyse():
    retention=[]
    orig={k:{(int(r['seed']),r['motion']):r for r in read(ROOT/'audit'/f'{k}_original.csv')} for k in METHODS}
    assert len(orig["B"])==len(orig["aligned"])==815
    results, family, pushes, audits, stats = [],[],[],[],[]
    for seed in SEEDS:
        assert sha(RAW/'ivg01/B'/f'link_factors_{seed}.csv')==sha(RAW/'ivg01/aligned'/f'link_factors_{seed}.csv')
        load,actor={},{}
        for method in METHODS:
            group,m=episodes('ivg01','payload',method,seed)
            load[method]=group
            actor[method]=m['actor']
            assert all(len(a)==163 and set(a)==set(group[0]) for a in group)
            assert {orig[method][seed,n]['checkpoint_sha256'] for n in group[0]}=={actor[method]}
            diffs=[n for n,r in group[0].items() if r['complete']!=orig[method][seed,n]['complete']]
            assert sorted(m['nominal_differences'])==sorted(diffs)
            audits.append(dict(method=method,seed=seed,archive=m['archive'],repeat=sum(int(x['complete']) for x in group[0].values()),changed=len(diffs),gpu=m['gpu']))
        b,a=load["B"],load["aligned"]
        names=sorted(b[0])
        assert set(names)==set(a[0])
        bothref={n for n in names if b[0][n]['complete']==a[0][n]['complete']=='1'}
        for base_i in (0,1):
            mask={n for n in names if b[base_i][n]['complete']==a[base_i][n]['complete']=='1'}
            for loaded in (2,3):
                losses=[sum(g[loaded][n]["complete"]=="0" for n in mask) for g in (b,a)]
                retention.append(dict(seed=seed,control=LABELS[base_i],condition=LABELS[loaded],
                    joint_controls=len(mask),B_lost=losses[0],aligned_lost=losses[1],
                    advantage_pp=100*(losses[1]-losses[0])/len(mask)))
        for l in range(4):
            bn,an=[{n for n in names if g[n]['complete']=='1'} for g in [b[l],a[l]]]
            both=sorted(bn&an)
            assert all(b[l][n]['n_angles']==a[l][n]['n_angles'] for n in both)
            gap=100*(len(bn)-len(an))/163
            if l==0:
                nominal=gap
            if l==1:
                inertia=gap
            results.append(dict(seed=seed,condition=LABELS[l],B_n=len(bn),aligned_n=len(an),gap_pp=gap,
                gap_change_pp=gap-nominal,load_only_gap_change_pp=gap-inertia if l>1 else '',
                B_only=len(bn-an),aligned_only=len(an-bn),both=len(both),neither=163-len(bn|an),
                B_rmse=rmse(b[l],names),aligned_rmse=rmse(a[l],names),
                B_common_rmse=rmse(b[l],both),aligned_common_rmse=rmse(a[l],both),
                baseline_common=len(bothref),B_loss_common=len(bothref-bn),aligned_loss_common=len(bothref-an)))
            for fam in sorted({re.split(r'[0-9_]',n)[0] for n in names}):
                subset={n for n in names if re.split(r'[0-9_]',n)[0]==fam}
                family.append(dict(seed=seed,condition=LABELS[l],family=fam,n=len(subset),B_n=len(bn&subset),aligned_n=len(an&subset)))
        for block,levels in BLOCKS.items():
            assert sha(RAW/block/'B/events.csv')==sha(RAW/block/'aligned/events.csv')
            groups={}
            for k in METHODS:
                groups[k],m=episodes(block,'push',k,seed)
                assert m['actor']==actor[k]
            for l,f in enumerate(levels):
                b1,a1=[groups[k][l] for k in METHODS]
                assert len(b1)==len(a1)==77 and set(b1)==set(a1)
                for n in b1:
                    assert (b1[n]['onset'],b1[n]['support'])==(a1[n]['onset'],a1[n]['support'])
                    for k,d in zip(METHODS,(b1,a1)):
                        assert int(d[n]['force_N'])==f and d[n]['reached']==groups[k][0][n]['reached']
                br,ar=[{n for n,r in g.items() if r['reached']=='1'} for g in (b1,a1)]
                joint=br&ar
                row=dict(seed=seed,block=block,force_N=f,B_reached=len(br),aligned_reached=len(ar),common_n=len(joint))
                for k,g in zip(METHODS,(b1,a1)):
                    row[k+'_survived']=sum(int(g[n]['survived']) for n in joint)
                    for j in ['knee_pitch','ankle_pitch','ankle_roll']:
                        row[k+'_'+j]=sat(g,joint,j)
                pushes.append(row)
    for level in LABELS:
        part=[x for x in results if x['condition']==level]
        for metric in ['gap_pp','gap_change_pp','load_only_gap_change_pp']:
            if part[0][metric]!='':
                stats.append(dict(block='payload',level=level,metric=metric,**contrast([x[metric] for x in part])))
        for measure in ['rmse','common_rmse']:
            vals=[x['B_'+measure]-x['aligned_'+measure] for x in part]
            stats.append(dict(block='payload',level=level,metric='B_minus_aligned_'+measure,**contrast(vals)))
        print(level,*(sum(x[k] for x in part) for k in ('B_n','aligned_n','B_only','aligned_only','both','neither','baseline_common','B_loss_common','aligned_loss_common')),*(round(st.mean(x[k] for x in part),5) for k in ('B_common_rmse','aligned_common_rmse')))
    for block,forces in BLOCKS.items():
        for force in forces:
            part=[x for x in pushes if x['block']==block and x['force_N']==force]
            for metric in ['knee_pitch','ankle_pitch','ankle_roll']:
                vals=[x['B_'+metric]-x['aligned_'+metric] for x in part]
                stats.append(dict(block=block,level=force,metric='B_minus_aligned_'+metric,**contrast(vals)))
            print(block,force,sum(x['common_n'] for x in part),*[round(st.mean(x[k+'_'+j] for x in part),4) for j in ['knee_pitch','ankle_pitch'] for k in METHODS])
    for control in LABELS[:2]:
        for load in LABELS[2:]:
            row=[r['advantage_pp'] for r in retention if r['control']==control and r['condition']==load]
            stats.append(dict(block='retention',level=load,metric='advantage_vs_joint_'+control,**contrast(row)))
    save('posthoc_retention',retention)
    save('nominal_check',audits)
    save('paired_load_by_seed',results)
    save('by_family',family)
    save('common_push_by_seed',pushes)
    save('paired_effects',stats)


if __name__=='__main__':
    analyse()
