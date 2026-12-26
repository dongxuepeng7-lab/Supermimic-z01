from pathlib import Path
import csv
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

source = Path(__file__).resolve().parent
dst = Path('output/pdf/Z01_SuperMimic_B_20261130_ZH')
dst.parent.mkdir(exist_ok=True, parents=True)
rows = list(csv.DictReader((source/'curves.csv').open()))
summary = json.loads((source/'summary.json').read_text())
seeds = summary['seeds']
methods = ('official','B')
colors = {'official':'#AD5427', 'B':'#006A83'}
styles = {'official':(0,(3.4,1.8)), 'B':'-'}
series = {(m,s):[r for r in rows if r['method']==m and int(r['seed'])==s]
          for m in methods for s in seeds}
def xy(seq,field,scale=1):
    return np.array([float(r[field])/scale for r in seq])
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'pdf.fonttype':42,
                     'axes.unicode_minus':False, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.linewidth':.55, 'axes.edgecolor':'#9DADB3', 'xtick.color':'#42555C',
                     'ytick.color':'#42555C', 'text.color':'#192E37', 'axes.labelcolor':'#253B44'})
fig, axes = plt.subplots(2,2,figsize=(9.5,6.9))
fig.subplots_adjust(left=.095,right=.98,top=.79,bottom=.225,wspace=.22,hspace=.24)
fig.text(.055,.967,'Z01 动作跟踪的训练耗时与收敛表现',fontsize=18,va='top',weight='bold')
fig.text(.055,.914,'RTX 5080 训练   /   RTX 3090 统一评估   /   5 对种子，每个检查点 163 段动作',
         fontsize=10,va='top',color='#455B64')
handles=[Line2D([],[],color=colors[m],ls=styles[m],lw=2.3,label=lab)
         for m,lab in zip(methods,['SuperMimic（Z01 移植版）','B 组'])]
fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.985,.978),frameon=False,
           fontsize=9,handlelength=2.5)
for col,(x,scale,title,xlab) in enumerate([
        ('minutes',1,'按训练实耗时间比较','训练时间（分钟）'),
        ('sim_steps',1e6,'按仿真交互量比较','仿真转移数（百万次）')]):
    box=axes[0,col].get_position()
    fig.text(box.x0,.849,title,ha='left',fontsize=12,weight='bold')
    fig.add_artist(Line2D([box.x0,box.x1],[.832,.832],transform=fig.transFigure,lw=.7,color='#8EA0A8'))
    for row,(y,ylab) in enumerate([('completion_pct','动作完成率（%）'),('norm_return','归一化评估回报')]):
        ax=axes[row,col]
        ax.set_axisbelow(True);ax.grid(axis='y',color='#DAE2E5',linewidth=.55)
        ax.tick_params(length=2.5,width=.55,labelsize=9)
        if x=='minutes':
            ax.set_xlim(0,13.45); ax.set_xticks([0,2,4,6,8,10,12])
        else:
            ax.set_xlim(-.23,13.15); ax.set_xticks([0,2,4,6,8,10,12])
        if row==0: ax.set_ylim(-3,103);ax.set_yticks([0,25,50,75,100]);ax.tick_params(labelbottom=False)
        else: ax.set_ylim(-.025,.82);ax.set_yticks([0,.2,.4,.6,.8]);ax.set_xlabel(xlab,labelpad=4)
        if col==0: ax.set_ylabel(ylab)
        for method in methods:
            seqs=[series[method,s] for s in seeds]
            xs=[xy(seq,x,scale) for seq in seqs]; ys=[xy(seq,y) for seq in seqs]
            color=colors[method]
            for xp,yp in zip(xs,ys):
                ax.plot(xp,yp,color=color,alpha=.25,lw=.68,marker='.',ms=2.0,zorder=2)
            if x=='sim_steps':
                grid=xs[0]; median=np.median(ys,axis=0); assert all(np.array_equal(z,grid) for z in xs)
            else:
                start=max(v[0] for v in xs);end=min(v[-1] for v in xs)
                grid=np.unique(np.concatenate(([start,end],*[v[(v>=start)&(v<=end)] for v in xs])))
                median=np.median([np.interp(grid,xp,yp) for xp,yp in zip(xs,ys)],axis=0)
            ax.plot(grid,median,color=color,ls=styles[method],lw=2.1,zorder=3)
            if x=='sim_steps':
                value=median[-1]
                ax.plot(grid[-1],value,marker='D' if method=='official' else 'o',ms=4.7,
                        color=color,mec='white',mew=.55,zorder=4)
                label=f'{value:.2f}%' if row==0 else f'{value:.3f}'
                ax.annotate(label,(grid[-1],value),xytext=(-4,6),textcoords='offset points',
                            ha='right',fontsize=9,color=color,weight='bold',
                            bbox=dict(facecolor='white',edgecolor='none',alpha=.82,pad=.4))
fig.add_artist(Line2D([.055,.98],[.152,.152],transform=fig.transFigure,lw=.65,color='#B3C0C6'))
hits=[t['minutes'] for t in summary['thresholds'] if t['method']=='B' and t['min_clips']==139 and t['confirmed']]
b=summary['methods']['B'];official=summary['methods']['official']
fig.text(.055,.130,f"到预算终点的中位用时：B 组 {b['minutes']:.2f} 分钟，移植版 {official['minutes']:.2f} 分钟。",fontsize=10)
fig.text(.055,.095,f"连续两次完成 ≥139/163 段：B 组 {len(hits)}/5 个种子达标，达标者的中位用时 {np.median(hits):.2f} 分钟；移植版 0/5。",fontsize=9.2)
fig.text(.055,.045,"细线为单个种子，粗线为中位数。时间轴仅在本方法五个种子均有观测的区间内插值。",fontsize=8.3,color='#435960')
for suffix in ('.pdf','.png'):
    fig.savefig(dst.with_suffix(suffix),dpi=170,facecolor='white')
plt.close(fig)
