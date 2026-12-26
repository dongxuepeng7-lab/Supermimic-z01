"""Draw observed values only. Show paired seeds and interquartile bands, no extrapolation."""
from records import *
import os
os.environ['MPLCONFIGDIR']=str(R/'cache/matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,
    'axes.spines.top':False,'axes.edgecolor':'#9eabb5','axes.labelcolor':'#20394b',
    'text.color':'#153449','xtick.color':'#385264','ytick.color':'#385264','axes.titleweight':'bold',
    'axes.titlelocation':'left','axes.labelsize':9,'legend.frameon':False,'svg.fonttype':'none','svg.hashsalt':'R27'})
palette={'Full':'#00837d','SuperMimic':'#bc5a22','B':'#5364a4'}
ls={'Full':'-','SuperMimic':'--','B':':'}
labels={'Full':'ER-Mimic (Full)','SuperMimic':'Aligned SuperMimic','B':'w/o Response'}
def style(ax,title,unit):
    ax.set_title(title,fontsize=10,pad=10)
    ax.set_ylabel(unit)
    ax.set_axisbelow(True);ax.grid(axis='y',lw=.6,color='#dfe6ea')
    ax.tick_params(length=3)
def savefig(fig,filename):
    for suffix in ['svg','png']:
        p=R/'figures'/(filename+'.'+suffix)
        temp=p.with_suffix('.tmp')
        fig.savefig(temp,format=suffix,bbox_inches='tight',pad_inches=.09,dpi=300,facecolor='white')
        temp.replace(p)
    plt.close(fig)
def pairs(ax,groups,labels_,cols):
    xs=[]
    for j,v in enumerate(groups):
        coord=[]
        for i,w in enumerate(v):
            close=[k for k,z in enumerate(v) if abs(w-z)<.055*(max(v)-min(v)) or w==z]
            coord.append(j+.055*(close.index(i)-(len(close)-1)/2))
        xs.append(coord)
    for idx in range(5):
        ax.plot([a[idx] for a in xs],[x[idx] for x in groups],color='#becad2',lw=.8,alpha=.9,zorder=1)
    for j,v in enumerate(groups):
        ax.scatter(xs[j],v,edgecolors='white',color=cols[j],s=25,lw=.6,zorder=2)
        avg=st.mean(v)
        ax.plot([j-.17,j+.17],[avg,avg],color=cols[j],lw=2.8,zorder=1.5)
    ax.set_xticks(range(len(groups)),labels_,fontsize=8)
    ax.set_xlim(-.35,len(groups)-.65)
def draw(rows,curves,dist):
    one=[r for r in curves if r['method']=='Full' and r['seed']==23001]
    if len(one)==11:
        fig,axes=plt.subplots(1,2,figsize=(7.24,2.6),layout='constrained')
        for j,(ax,key,title,unit) in enumerate(zip(axes,['E_R4','rmse32_rad'],['a   Response at 80 ms','b   Angle error over 640 ms'],['Scaled response RMSE','Joint angle RMSE (rad)'])):
            style(ax,title,unit)
            vals=[r[key] for r in one]
            xx=[r['iteration']/1000 for r in one]
            if all(x and x>0 for x in vals) and max(vals)>4*min(vals):ax.set_yscale('log')
            ax.plot(xx,vals,'o-',lw=1.85,ms=4.3,mec='white',mew=.6,color=palette['Full'])
            ax.set_xlabel('Policy updates (thousands)');ax.set_xticks(range(6))
            if vals[-1] is not None:
                ax.text(.97,.92,f'Final   {vals[-1]:.5g}',transform=ax.transAxes,ha='right',va='top',color=palette['Full'],fontsize=8.3,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))
        fig.suptitle('Full   /   Seed 23001     ·     116 fixed calibration blocks',fontsize=10)
        savefig(fig,'phase1_calibration')
    groups={m:[r for r in rows if r['method']==m] for m in methods}
    selected=[m for m in methods if complete(groups[m])]
    if 'Full' not in selected or len(selected)<2:return
    keys=['Full','SuperMimic','B'] if len(selected)==3 else ['Full','B']
    if selected!=keys:return
    clean=all(r['timing_clean'] for r in rows) and len({r['gpu_uuid'] for r in rows})==1
    full='SuperMimic' in selected
    if full:
        fig,axes=plt.subplots(2,2,figsize=(7.3,5.5),layout='constrained')
        for ax,key,title in zip(axes.flat,('rmse32_rad','E_R4','E_R8','E_R32'),
            ('a   Angle error over 32 steps','b   Response over 4 steps','c   Response over 8 steps','d   Response over 32 steps')):
            style(ax,title,'Angle RMSE (rad)' if key=='rmse32_rad' else 'Scaled response RMSE')
            for m in selected:
                g=[[r for r in curves if r['method']==m and r['seed']==s] for s in seeds]
                assert all([r['iteration'] for r in run]==list(range(0,5001,500)) for run in g)
                x=np.arange(11)*.5
                q=np.quantile([[r[key] for r in run] for run in g],[.25,.5,.75],axis=0)
                ax.fill_between(x,q[0],q[2],color=palette[m],alpha=.13,linewidth=0)
                ax.plot(x,q[1],ls=ls[m],color=palette[m],label=labels[m],lw=1.6,marker='o',ms=3)
            if key=='rmse32_rad':ax.set_yscale('log')
            else:ax.ticklabel_format(style='plain',useOffset=False,axis='y')
            ax.set_xlabel('Policy updates (thousands)')
            ax.set_xticks(range(6))
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncols=3)
        savefig(fig,'calibration_convergence')
    if clean:
        fig,axes=plt.subplots(1,3,figsize=(8.25,2.68),layout='constrained')
        for j,(ax,k,ttl,u) in enumerate(zip(axes,['completion_pct','wall_min','E_R4'],['a   Tracking','b   Training time','c   Response at 80 ms'],['Completed clips (%)','Cold start to policy (min)','Scaled response RMSE'])):
            style(ax,ttl,u)
            pairs(ax,[[x[k] for x in groups[m]] for m in selected],[{'Full':'Full','B':'w/o R','SuperMimic':'SuperMimic'}[m] for m in selected],[palette[m] for m in selected])
        fig.suptitle('Five paired seeds    ·    12,865,536 online transitions    ·    RTX 3090',fontsize=10)
        savefig(fig,'Fig4_endpoints' if full else 'ablation_endpoints')
        if all(r['completed'] is not None for r in curves):
            fig,axes=plt.subplots(1,2,figsize=(7.35,3.15),layout='constrained')
            for j,(ax,key,ttl,u) in enumerate(zip(axes,['minutes','steps'],['a   End-to-end time','b   Simulation budget'],['Wall time (min)','Online transitions (millions)'])):
                style(ax,ttl,'Completion (%)');ax.set_xlabel(u)
                for m in selected:
                    g=[[r for r in curves if r['method']==m and r['seed']==s] for s in seeds]
                    xx=np.array([[r[key] for r in t] for t in g])/(1 if not j else 1e6)
                    yy=np.array([[r['completed']*100/163 for r in t] for t in g])
                    v=np.median(xx,0);q=np.quantile(yy,[.25,.5,.75],axis=0)
                    ax.plot(v,q[1],ls=ls[m],color=palette[m],label=labels[m],lw=1.8,marker='o',ms=3)
                    ax.fill_between(v,q[0],q[2],color=palette[m],alpha=.12,linewidth=0)
                ax.set_ylim(-1,101)
            fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=len(selected))
            savefig(fig,'Fig4_convergence' if full else 'ablation_convergence')
    if not (full and dist):return
    fig,axes=plt.subplots(1,3,figsize=(8.4,3.05),layout='constrained')
    for ax,cond,key,title,unit,ticks in zip(axes,[['nominal','inertia','payload30'],['sham0','push140'],['sham0','push140']],['completion_pct','completion_pct','ankle_pitch_sat_pct'],['a   Payload and inertia','b   Continue original motion','c   Support ankle pitch'],['Completion (%)','Completion after onset (%)','Time saturated (%)'],[['Nominal','Inertia','+30% load'],['0 N','140 N'],['0 N','140 N']]):
        style(ax,title,unit)
        for m,offset in zip(selected,[-.07,0,.07]):
            vals=[[r[key] for r in dist if r['method']==m and r['condition']==c] for c in cond]
            y=np.mean(vals,1);sd=np.std(vals,axis=1,ddof=1)
            ax.errorbar(np.arange(len(cond))+offset,y,yerr=sd,label=labels[m],color=palette[m],ls=ls[m],marker='o',ms=4,capsize=2.5,lw=1.6,elinewidth=1)
        ax.set_xticks(range(len(cond)),ticks,fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=3)
    savefig(fig,'Fig5_disturbance')
