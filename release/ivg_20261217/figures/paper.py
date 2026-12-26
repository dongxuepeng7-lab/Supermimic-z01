"""A compact two-column manuscript figure. Shaded levels are exploratory."""
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figures import HOME, payload, active, plt, ink, muted, grid, rule, pale, marker1, marker2, orange, teal, slate
fig,axs=plt.subplots(2,2,figsize=(7.16,4.33),gridspec_kw={'width_ratios':[.93,1.23]})
fig.subplots_adjust(left=.065,right=.991,top=.833,bottom=.098,hspace=.575,wspace=.195)
def setup(a,heading,inds,labels,force):
    a.spines[['top','right']].set_visible(False)
    for spine in a.spines.values():
        spine.set_color('#9CB0BE')
        spine.set_linewidth(.5)
    a.tick_params(axis='both',labelsize=7.6,length=0,pad=3,colors=ink)
    a.grid(axis='y',lw=.6,c=grid,zorder=1)
    a.set_axisbelow(True)
    a.set_title(heading,loc='left',fontsize=8.7,weight='bold',pad=6,color=ink)
    a.set_xticks(inds,labels)
    a.set_xlim(-.44,inds[-1]+.44)
    if force: a.axvspan(3.5,6.45,facecolor='#EAF1F4',zorder=-10)
styles=[dict(color=marker1,marker='o',lw=1.35,ms=5.2,mec='white',mew=.65),
        dict(color=marker2,marker='s',lw=1.25,ms=4.6,mec='white',mew=.6,ls=(0,(4,2)))]
for j,rows in enumerate([payload,active]):
    a,b=axs[:,j]
    x=np.arange(len(rows))
    labels=['Reference','Inertia only','+15%','+30%'] if not j else [r['force_N'] for r in rows]
    setup(a,['(a)  Completion under load (%)','(b)  Completion after a lateral push (%)'][j],x,labels,j)
    setup(b,['(c)  Gap change vs. reference (pp)','(d)  Gap change vs. 0 N (pp)'][j],x,labels,j)
    a.set(ylim=[(80.6,91.75),(93.7,99)][j],yticks=[[81,83,85,87,89,91],[94,95,96,97,98,99]][j])
    b.set(ylim=[(-3.2,4),(-1.85,3.5)][j],yticks=[[-3,-2,-1,0,1,2,3,4],[-1,0,1,2,3]][j])
    for idx,m in enumerate(['B','aligned']):
        y=[float(r[m+'_pct']) for r in rows]
        a.plot(x,y,**styles[idx])
        for i,v in enumerate(y):
            a.annotate(f'{v:.2f}',(i,v),xytext=(0,5 if idx==0 else -10),textcoords='offset points',ha='center',
                       color=[teal,orange][idx],weight='bold',fontsize=7.1)
    b.axhline(0,color='#627986',lw=.8,ls=(0,(4,2)))
    for i,r in enumerate(rows):
        v=r['change_vs_control_pp']
        lo,hi=r['change_lo'],r['change_hi']
        if i==0:
            b.plot(i,0,ls='none',marker='D',mew=1,ms=4.1,mec=slate,mfc='white')
            b.annotate('Ref.',(i,0),xytext=(0,6),textcoords='offset points',fontsize=7.4,color=muted,ha='center')
        else:
            b.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='D',mfc=slate,mec=slate,color=slate,elinewidth=1.1,ms=4.2,capsize=3.7)
            b.annotate(f'{v:+.2f}' if v else '0.00',(i,hi),xytext=(0,4),textcoords='offset points',fontsize=7.35,color=slate,ha='center',weight='bold')
    b.set_xlabel('Plant condition' if not j else 'Horizontal force level (N)',labelpad=3,fontsize=8,color=ink)
    a.tick_params(labelbottom=True)
for panel in axs.flat:
    for label in panel.texts:
        shade=panel in axs[:,1] and label.xy[0]>=4
        label.set_path_effects([pe.withStroke(linewidth=1.55,foreground='#EAF1F4' if shade else 'white')])
fig.legend([Line2D([],[],**s) for s in styles]+[Line2D([],[],marker='D',lw=0,ms=4.2,color=slate),Patch(facecolor='#EAF1F4',ec='#C3D3DB',lw=.5)],
           ['ER-Mimic B','Aligned SuperMimic','Mean change and paired 95% CI','Exploratory levels'],
           frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.52,1.0),fontsize=8.1,columnspacing=1.55,handletextpad=.55,handlelength=2.15,labelcolor=ink)
dest=HOME/'paper'
dest.mkdir(exist_ok=True)
fig.savefig(dest/'IVG_results.png',dpi=600)
fig.savefig(dest/'IVG_results.svg',metadata={'Date':None})
if __name__=='__main__':
    import os
    if os.environ.get('PREVIEW'):fig.savefig(os.path.join(os.environ['PREVIEW'],'paper.png'),dpi=173)
plt.close(fig)
