"""Verify both continuation records, compute shared denominators and paired seed contrasts."""
import math
import json
import os
import statistics as st
from pathlib import Path
from scipy.stats import t, binomtest
from tools.z01_compare import ivg_continue_report as report

ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
TAB=ROOT/'tables'
RAW=ROOT/'raw'
METHODS=('B','aligned')
SEEDS=report.SEEDS
F=report.FORCES

def stats(xs):
    assert len(xs)==5
    mu=st.mean(xs)
    sd=st.stdev(xs)
    margin=sd*t.ppf(.975,4)/math.sqrt(5)
    pos=sum(x>1e-9 for x in xs)
    neg=sum(x< -1e-9 for x in xs)
    return dict(mean=mu,sd=sd,lo=mu-margin,hi=mu+margin,positive=pos,zero=5-pos-neg,negative=neg,
                sign_p=binomtest(pos,pos+neg,.5).pvalue if pos+neg else 1.)

def run():
    detail,events,checks=[],[],[]
    for seed in SEEDS:
        groups={k:report.verify(RAW,k,seed) for k in METHODS}
        for k in METHODS:
            raw=json.loads((RAW/k/f'continue_{seed}.json').read_text())
            old=json.loads((ROOT/'payload/raw/ivg01'/k/f'payload_{seed}.json').read_text())
            assert raw['actor']==old['actor'] and not raw['eager']
            checks.append({field:raw[field] for field in ('seed','method','gpu','actor','script','events','adapter','core','params','config','csv','runtime_s')})
        b,a=[groups[k] for k in METHODS]
        common=report.yes(b[0],'reached')&report.yes(a[0],'reached')
        both=report.yes(b[0])&report.yes(a[0])
        stable=both&report.yes(b[7])&report.yes(a[7])
        assert stable<=both<=common
        for j,row in enumerate(report.paired(b,a,seed)):
            assert row['common_reached']==len(common) and row['both_zero_complete']==len(both)
            row['both_zero_twice']=len(stable)
            row['B_kept_stable']=len(report.yes(b[j])&stable)
            row['aligned_kept_stable']=len(report.yes(a[j])&stable)
            row['stable_gap_pp']=100*(row['B_kept_stable']-row['aligned_kept_stable'])/len(stable)
            mb,ma=[report.yes(g[j])&common for g in [b,a]]
            row.update(B_only=len(mb-ma),aligned_only=len(ma-mb),both=len(ma&mb),neither=len(common-(ma|mb)))
            for name in sorted(common):
                parts=[g[j][name] for g in [b,a]]
                assert parts[0]['substeps']==parts[1]['substeps'] and int(parts[0]['substeps'])>0
                record=dict(seed=seed,branch=j,force_N=F[j],motion=name,support=parts[0]['support'],
                            both_zero=int(name in both),both_zero_twice=int(name in stable),planned_after_pulse_s=parts[0]['planned_after_pulse_s'])
                for k,r in zip(METHODS,parts):
                    z=groups[k][0][name]
                    record[k+'_zero']=int(z['complete'])
                    record[k+'_changed']=int(r['complete'])-int(z['complete'])
                    for key in ('complete','survived_1s','reached_end','after_pulse_s','cause','rmse_rad','hold_rmse_rad'):
                        record[k+'_'+key]=r[key]
                events.append(record)
            for k,g in groups.items():
                cur=report.yes(g[j])&common
                zero=report.yes(g[0])&common
                row[k+'_lost']=len(zero-cur)
                row[k+'_gained']=len(cur-zero)
                row[k+'_pct']=100*len(cur)/len(common)
                row[k+'_retention_pct']=100*len(cur&both)/len(both)
                row[k+'_change_pp']=100*(len(cur)-len(zero))/len(common)
                for flag in ('survived_1s','reached_end'):
                    row[k+'_'+flag]=len(report.yes(g[j],flag)&common)
                for joint in ('knee_pitch','ankle_pitch','ankle_roll'):
                    row[k+'_'+joint]=100*st.mean(int(r[r['support']+'_'+joint+'_sat'])/int(r['substeps'])
                         for n in sorted(common) for r in [g[j][n]])
            for joint in ('knee_pitch','ankle_pitch','ankle_roll'):
                row[joint+'_gap_pp']=row['B_'+joint]-row['aligned_'+joint]
            detail.append(row)
    sums=[]
    effects=[]
    for j,force in enumerate(F):
        part=[x for x in detail if x['branch']==j]
        vals=dict(branch=j,force_N=force,role='repeat' if j==7 else 'exploratory' if j>=4 else 'primary')
        for field in part[0]:
            if field in ['seed','branch','force_N']:continue
            arr=[r[field] for r in part]
            if isinstance(arr[0],int):
                vals[field]=sum(arr)
            else:
                calc=stats(arr)
                vals[field]=calc['mean']
                effects.append(dict(branch=j,force_N=force,metric=field,**calc))
        for k in METHODS:
            vals[k+'_pooled_pct']=100*vals[k+'_complete']/vals['common_reached']
            vals[k+'_pooled_retention_pct']=100*vals[k+'_kept']/vals['both_zero_complete']
        print(j,' '.join(str(round(vals[c],4)) for c in ('B_complete','aligned_complete','B_survived_1s','aligned_survived_1s','B_reached_end','aligned_reached_end','B_only','aligned_only','B_knee_pitch','aligned_knee_pitch','B_ankle_pitch','aligned_ankle_pitch','B_lost','B_gained','aligned_lost','aligned_gained')))
        sums.append(vals)
    for old,now in zip(report.table(TAB/'paired_summary.csv'),sums,strict=True):
        assert all(math.isclose(float(old[k]),now[k],abs_tol=1e-10) for k in old)
    for name,rows in [('paired_detail',detail),('paired_endpoints',sums),('seed_intervals',effects),
                      ('common_events',events),('changed_events',[r for r in events if r['B_changed'] or r['aligned_changed']]),
                      ('verify_hashes',checks)]:
        report.write(TAB/(name+'.csv'),rows)
    for r in effects:
        if r['metric'] in ('gap_pp','change_vs_control_pp','retention_gap_pp'):
            print(r['branch'],r['metric'],*(round(r[x],3) for x in ['mean','lo','hi','positive','zero','negative','sign_p']))

if __name__=='__main__':
    run()
