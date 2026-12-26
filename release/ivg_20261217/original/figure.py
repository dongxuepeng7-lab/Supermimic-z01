"""Plot the five-seed comparisons without using any historical endpoints."""
from analyse import ROOT,TAB,read,st,LABELS,METHODS,SEEDS,BLOCKS
(ROOT/'manuscript/figures').mkdir(parents=True, exist_ok=True)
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
loads=read(TAB/'paired_load_by_seed.csv')
cis=read(TAB/'paired_effects.csv')
push=read(TAB/'common_push_by_seed.csv')
def canvas(ax,title):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6eb',lw=.65)
    ax.set_title(title,loc='left',fontsize=9.1,fontweight='bold',pad=7)
    ax.tick_params(pad=2)
def groups(block='ivg01'):
    main=block=='ivg01'
    fig=plt.figure(figsize=(8.45,4.66 if main else 2.49))
    grid=fig.add_gridspec(2 if main else 1,6,left=.061,right=.988,bottom=.108 if main else .185,
            top=.857 if main else .737,wspace=.86,hspace=.72)
    if main:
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
    forces=BLOCKS[block]
    sub=[r for r in push if r['block']==block]
    for i,(metric,title) in enumerate([('survived','Survival (%)'),('knee_pitch','Knee saturation (%)'),('ankle_pitch','Ankle pitch saturation (%)')]):
        ax=fig.add_subplot(grid[-1,i*2:i*2+2])
        canvas(ax,'('+chr((99 if main else 97)+i)+')  '+title)
        ax.set_xticks(forces)
        ax.set_xlim(-.07*forces[-1],1.07*forces[-1])
        ax.set_xlabel('Horizontal force (N)',labelpad=2)
        for k,method in enumerate(METHODS):
            v=[]
            for f in forces:
                part=[r for r in sub if int(r['force_N'])==f]
                if i==0:
                    v.append(100*st.mean(int(r[method+'_survived'])/int(r['common_n']) for r in part))
                else:
                    v.append(st.mean(float(r[method+'_'+metric]) for r in part))
            style=styles[k].copy()
            if i==0 and k==1:
                style.update(ms=6.9,markerfacecolor='none',markeredgecolor=style['c'],markeredgewidth=1.1,zorder=6)
            ax.plot(forces,v,**style)
        if i==0:
            n=sum(int(r['common_n']) for r in sub if int(r['force_N'])==0)
            ax.set(ylim=(0,110),yticks=[0,25,50,75,100])
            ax.text(.5,.5,'Both policies\n'+f'{n}/{n} at each force',ha='center',va='center',transform=ax.transAxes,fontsize=8.3,bbox=dict(facecolor='white',edgecolor='none',pad=2))
        elif i==1:
            ax.set(ylim=(0,.16),yticks=[0,.04,.08,.12,.16])
        else:
            ax.set(ylim=(20,26),yticks=[20,22,24,26])
    fig.legend([Line2D([],[],**s) for s in styles],['ER-Mimic B','Aligned SuperMimic'],ncol=2,loc='upper center',
               columnspacing=2.4,handlelength=3.3,fontsize=9.2,frameon=False,bbox_to_anchor=(.5,1.005))
    name='robustness' if main else 'push_high'
    fig.savefig(TAB/(name+'.png'),dpi=220)
    fig.savefig(TAB/(name+'.pdf'))
    if main:fig.savefig(ROOT/'manuscript/figures/robustness.pdf')
    plt.close(fig)
for block in BLOCKS:groups(block)
