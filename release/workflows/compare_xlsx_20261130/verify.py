import csv
import json
from pathlib import Path
from collections import defaultdict
from zipfile import ZipFile
import numpy as np
import openpyxl

root = Path('logs/z01_compare/received/5663d34e657a391a')
src = json.loads((root/'summary.json').read_text())
methods = ['official','B']
seeds = src['seeds']
xlsx = next(Path('outputs/z01_compare').glob('*绘图数据.xlsx'))
with ZipFile(xlsx) as z:
    assert z.testzip() is None
book = openpyxl.load_workbook(xlsx,read_only=True,data_only=True)
assert book.sheetnames == ['图表摘要','按时间绘图','按交互量绘图','逐检查点','达标明细','逐动作评估']
def rows(sheet):
    return list(book[sheet].values)
def equal(actual, expected):
    np.testing.assert_allclose(np.asarray(actual,dtype=float),np.asarray(expected,dtype=float),atol=3e-12,rtol=3e-14)
with (root/'curves.csv').open() as f:
    data = list(csv.DictReader(f))
seqs = defaultdict(list)
for r in data:
    seqs[r['method'],int(r['seed'])].append(r)
raw = rows('逐检查点')[4:]
assert len(raw) == 110
clips = iter(book['逐动作评估'].iter_rows(min_row=5,values_only=True))
clipcount=0
for m,seed,i,tm,steps,million,complete,total,pc,ret,iteration,sec in raw:
    q = seqs[m,seed][i]
    equal([tm,steps,million,complete,total,pc,ret],[q['minutes'],q['sim_steps'],float(q['sim_steps'])/1e6,q['completed'],163,q['completion_pct'],q['norm_return']])
    d = root/'train'/f's{seed}_{m}'
    cp = json.loads((d/'checkpoints.json').read_text())['points'][i]
    equal([iteration,sec],[cp['iteration'],cp['elapsed_s']])
    ev = json.loads((d/f'evaluation_{i:02d}.json').read_text())
    for e in ev['episodes']:
        a = next(clips)
        assert tuple(a[:5])==(m,seed,i,e['motion_id'],e['complete'])
        equal(a[5:8],[ev['per_clip'][e['motion_id']],e['valid_s'],e['planned_s']])
        assert a[8]==e['termination_reason']
        clipcount+=1
assert clipcount==17930 and next(clips,None) is None

for sheet_name, xfield, time_axis in [('按时间绘图','minutes',True),('按交互量绘图','sim_steps',False)]:
    lines = rows(sheet_name)[4:]
    assert len(lines)==(94 if time_axis else 22)
    for m in methods:
        out = [r for r in lines if r[0]==m]
        groups = [seqs[m,s] for s in seeds]
        xs = np.array([[float(r[xfield]) for r in g] for g in groups])
        if time_axis:
            start=max(xs[:,0]);end=min(xs[:,-1])
            grid=np.unique(np.concatenate(([start,end],*[v[(v>=start)&(v<=end)] for v in xs])))
            medidx=2; valstart=4
        else:
            grid=xs[0]; medidx=3; valstart=5
            equal([r[2] for r in out],grid/1e6)
        equal([r[1] for r in out],grid)
        for k,name in enumerate(['completion_pct','norm_return']):
            ys=np.array([[float(r[name]) for r in g] for g in groups])
            vals=np.array([np.interp(grid,x,y) for x,y in zip(xs,ys)]) if time_axis else ys
            equal([r[medidx+k] for r in out],np.median(vals,axis=0))
            idx=valstart+5*k
            equal([r[idx:idx+5] for r in out],vals.T)

th=rows('达标明细')[4:]
assert len(th)==len(src['thresholds'])==20
for row,t in zip(th,src['thresholds']):
    assert row[:4]==(t['method'],t['seed'],t['min_clips'],int(t['confirmed']))
    if t['confirmed']:equal(row[4:6],[t['minutes'],t['sim_steps']])
    else:assert row[4:6]==(None,None)
    equal(row[6],t['last_observed_minutes'])
    g=seqs[t['method'],t['seed']]
    pair=next((b for a,b in zip(g,g[1:]) if min(int(a['completed']),int(b['completed']))>=t['min_clips']),None)
    assert bool(pair)==t['confirmed']
    if pair:equal(row[4:6],[pair['minutes'],pair['sim_steps']])
summ=rows('图表摘要')
for j,m in enumerate(methods):
    v=src['methods'][m]
    equal(summ[4+j][1:7],[12865536,v['minutes'],v['completion_pct'],v['norm_return'],v['confirmed_seeds_by_min_clips']['139'],v['confirmed_seeds_by_min_clips']['147']])
    h=[r[4] for r in th if r[0]==m and r[2]==139 and r[3]]
    if h:equal(summ[9+j][2],np.median(h))
    else:assert summ[9+j][2] is None
    equal(summ[9+j][3:5],[5,len(h)])
print('All plot points, raw rows, annotations and thresholds verified.',xlsx.stat().st_size)
