"""Plot the five-seed comparisons without using any historical endpoints."""
from analyse import ROOT,TAB,report,METHODS,st
(ROOT/'manuscript/figures').mkdir(parents=True, exist_ok=True)
read=report.table
LABELS=['Reference','Inertia','15%','30%']
DATA=ROOT/'payload/tables'
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#9aa8b3','axes.linewidth':.55,'xtick.color':'#324958',
    'ytick.color':'#324958','axes.labelcolor':'#324958','xtick.major.size':2.5,'ytick.major.size':2.5,
    'text.color':'#172f42','axes.titlecolor':'#172f42'})
styles=[dict(c='#006d77',marker='o',lw=1.7,ms=5,markeredgecolor='white',markeredgewidth=.6,zorder=4),
        dict(c='#b34e17',marker='s',lw=1.6,ms=5,ls='--',markeredgecolor='white',markeredgewidth=.6,zorder=3)]
loads=read(DATA/'paired_load_by_seed.csv')
cis=read(DATA/'paired_effects.csv')
push=read(TAB/'paired_endpoints.csv')[:7]
forces=[int(r['force_N']) for r in push]
series=read(TAB/'seed_intervals.csv')
def canvas(ax,title):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6eb',lw=.65)
    ax.set_title(title,loc='left',fontsize=9.1,fontweight='bold',pad=7)
    ax.tick_params(pad=2)
def paper():
    fig=plt.figure(figsize=(8.45,4.74))
    grid=fig.add_gridspec(2,6,left=.061,right=.985,bottom=.108,top=.857,wspace=.92,hspace=.72)
    a=fig.add_subplot(grid[0,:3])
    canvas(a,'(a)  Whole-clip completion (%)')
    for k,method in enumerate(METHODS):
        v=[100*st.mean(int(r[method+'_n']) for r in loads if r['condition']==cond)/163 for cond in LABELS]
        a.plot(range(4),v,**styles[k])
        for j,p in enumerate(v):
            a.annotate(f'{p:.2f}',(j,p),xytext=(0,6 if k==0 else -11),textcoords='offset points',
                       ha='center',color=styles[k]['c'],fontsize=8.1,fontweight='normal')
    a.set(xticks=range(4),xticklabels=['Reference','Inertia only','+15%','+30%'],xlim=(-.30,3.30),ylim=(79.8,92.6),yticks=[81,84,87,90])
    a.set_xlabel('Plant condition',labelpad=2)
    b=fig.add_subplot(grid[0,3:])
    canvas(b,'(b)  B advantage in completion (pp)')
    b.axvline(0,ls=':',color='#60778b',lw=1)
    b.set(yticks=[3,2,1,0],yticklabels=['+15%','+30%','+15%','+30%'],ylim=(-.56,3.58),xlim=(-3.1,11.4),xticks=[-2,0,2,4,6,8,10])
    b.set_xlabel('Paired mean and 95% interval',labelpad=2)
    b.grid(axis='y',visible=False)
    b.grid(axis='x',lw=.55,color='#dfe6eb')
    b.axhline(1.5,color='#afbec8',lw=.5)
    for k,metric in enumerate(('gap_pp','gap_change_pp')):
        for i,cond in enumerate(('15%','30%')):
            row=next(r for r in cis if r['block']=='payload' and r['level']==cond and r['metric']==metric)
            mean,low,high=[float(row[u]) for u in ('mean','lo','hi')]
            color=['#233f5a','#6e5691'][k]
            y=3-i-2*k
            b.errorbar(mean,y,xerr=[[mean-low],[high-mean]],color=color,lw=1.25,capsize=3,fmt='o' if not k else 'D',ms=4.2)
            b.text(9.18 if not k else 3.32,y,f'{mean:+.2f}',va='center',ha='left',fontsize=8.1,color=color,fontweight='bold')
        b.text(-2.95 if k==0 else 5.45,2.50-2*k,['Overall gap','Change from\nreference'][k],
                ha='left',va='center',color=['#233f5a','#6e5691'][k],fontsize=8.4)
    for i,(key,title) in enumerate([('pct','Completion (%)'),('knee_pitch','Knee saturation (%)'),('ankle_pitch','Ankle pitch saturation (%)')]):
        ax=fig.add_subplot(grid[1,2*i:2*i+2])
        canvas(ax,f'({chr(99+i)})  {title}')
        ax.axvspan(3.5,6.33,facecolor='#edf2f6',zorder=-2)
        ax.set_xticks(range(7),forces,fontsize=7.7)
        ax.set_xlim(-.33,6.33)
        ax.set_xlabel('Force level (N)',labelpad=2)
        for k,method in enumerate(METHODS):
            ax.plot(range(7),[float(r[method+'_'+key]) for r in push],**styles[k])
        if i==0:ax.set(ylim=(94,99),yticks=[94,95,96,97,98,99])
        if i==1:ax.set(ylim=(0,.14),yticks=[0,.04,.08,.12])
        if i==2:ax.set(ylim=(20,26),yticks=[20,22,24,26])
    fig.legend([Line2D([],[],**s) for s in styles],['ER-Mimic B','Aligned SuperMimic'],ncol=2,loc='upper center',
               columnspacing=2.4,handlelength=3.3,fontsize=9.2,frameon=False,bbox_to_anchor=(.5,1.005))
    fig.savefig(OUT/'robustness.png',dpi=210)
    fig.savefig(ROOT/'manuscript/figures/robustness.pdf')
    plt.close(fig)

def comparison():
    mpl.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK SC'],'font.size':10.5,'svg.fonttype':'path'})
    teal,orange,ink,muted='#006d77','#b34e17','#193c54','#466478'
    fig=plt.figure(figsize=(12.1,5.2))
    fig.text(.035,.91,'Z01   |   受推后，机器人能否继续完成原动作？',size=17,weight='bold',color=ink)
    fig.text(.036,.843,'5 个配对种子  /  77 条步态  /  双方共同到达施力时刻的 353 次试验  /  水平推力持续 0.10 秒',size=11,color=muted)
    ax=fig.add_axes([.069,.227,.41,.414])
    bx=fig.add_axes([.57,.227,.366,.414])
    for p in (ax,bx):
        p.tick_params(length=0,pad=6)
        p.set_axisbelow(True)
        p.grid(axis='y' if p is ax else 'x',color='#dce6eb',lw=.7)
    fig.text(.036,.747,'A   原动作完成率（%）',weight='bold',fontsize=12)
    fig.text(.524,.747,'B   扣除 0 N 原有差距后的优势变化（百分点）',weight='bold',fontsize=12)
    ax.axvspan(3.5,6.37,color='#edf3f6',zorder=-2)
    for k,method in enumerate(METHODS):
        ys=[float(r[method+'_pct']) for r in push]
        ax.plot(range(7),ys,**(styles[k]|dict(ms=7.3,lw=2)),label=['ER-Mimic B','对齐版 SuperMimic'][k])
        for i,v in enumerate(ys):
            ax.annotate(f'{v:.2f}',(i,v),xytext=(0,8 if k==0 else -15),textcoords='offset points',ha='center',color=styles[k]['c'],size=9.2)
    ax.set(xlim=(-.39,6.37),ylim=(93.65,98.93),yticks=range(94,100),xlabel='水平推力（N）')
    ax.set_xticks(range(7),forces)
    ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.03,1),fontsize=9.4,ncol=2,handlelength=3,borderaxespad=0)
    bx.text(.0,1.052,'点为五种子均值，横线为配对 95% t 区间',transform=bx.transAxes,color=muted,size=9.7)
    bx.axhspan(-.5,2.5,color='#edf3f6',zorder=-2)
    bx.axvline(0,lw=1,ls='--',color=muted)
    bx.set(xlim=(-1.37,2.88),ylim=(-.5,5.5),xticks=[-1,0,1,2],xlabel='相对 0 N，正值表示 B 的领先幅度增加')
    bx.set_yticks(range(5,-1,-1),[str(f)+' N' for f in forces[1:]])
    for i,f in enumerate(forces[1:]):
        r=next(r for r in series if int(r['force_N'])==f and r['metric']=='change_vs_control_pp')
        v,lo,hi=[float(r[k]) for k in ('mean','lo','hi')]
        bx.errorbar(v,5-i,xerr=[[v-lo],[hi-v]],color=ink,fmt='o',ms=6,lw=1.5,capsize=3)
        bx.text(1.025,5-i,f'{v:+.2f}' if v else '0.00',transform=bx.get_yaxis_transform(),va='center',fontsize=9.5)
    fig.text(.036,.065,'浅色区为探索性推力。两图按种子等权计算。140 N 下，双方在两次 0 N 都完成的 334 次试验中，各自仍完成 333 次。',color=muted,fontsize=10)
    fig.savefig(OUT/'continuation_zh.png',dpi=160)
    fig.savefig(OUT/'continuation_zh.svg')
    plt.close(fig)
if __name__=='__main__':
    paper()
    comparison()
