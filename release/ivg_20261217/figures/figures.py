"""Draw bilingual research charts from the verified Z01 export, in PNG and SVG."""
from export import HOME,payload,heavy,families,active,os,pplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
import numpy as np
import math

ink='#132F42'
graphite='#334F61'
muted='#506A78'
teal='#006F73'
orange='#BB4D1D'
slate='#264A76'
rule='#CAD8E0'
pale='#F0F5F7'
grid='#DCE6EC'
marker1='#007F80'
marker2='#D56531'
fscale=12.8*72/1600
plt.rcParams.update({'font.family':['Liberation Sans','Noto Sans CJK SC'],'svg.fonttype':'path',
                    'svg.hashsalt':'ER-Mimic IVG 20261217','text.color':ink,
                    'axes.unicode_minus':True,'lines.solid_capstyle':'round','savefig.facecolor':'white'})
def local(c,e): return c if lang=='zh' else e
def txt(x,y,s,size=20,c=ink,b=False,ha='left',**kw):
    if ha=='center' and c in (teal,orange) and isinstance(s,str) and s.replace('.','').isdigit() and '.' in s:
        kw.setdefault('path_effects',[pe.withStroke(linewidth=3.6*fscale,foreground=pale if x>=1220 and y>370 else 'white')])
    return ax.text(x,y,str(s),va='center',ha=ha,fontsize=size*fscale,color=c,
                   weight='bold' if b else 'normal',zorder=9,**kw)
def box(x,y,w,h,c=rule,z=0):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',linewidth=0,zorder=z))
def line(x,y,u,v,c=rule,lw=1.3,ls='-',z=2):
    ax.plot([x,u],[y,v],color=c,lw=lw*fscale,ls=ls,zorder=z,solid_capstyle='butt')
def point(x,y,k=0,sz=16):
    ax.plot(x,y,marker=['o','s'][k],color=[marker1,marker2][k],mec='white',mew=fscale*2.2,
            ms=fscale*sz,ls='none',zorder=7)
def legend():
    point(1040,51,0,17)
    txt(1058,51,'ER-Mimic B',21,teal,True)
    point(1235,51,1,16)
    txt(1253,51,local('对齐版 SuperMimic','Aligned SuperMimic'),21,orange,True)
def header(num,section,title,sub,lg=True):
    global fig,ax
    fig=plt.figure(figsize=(12.8,7.2),dpi=125)
    ax=fig.add_axes([0,0,1,1],xlim=(0,1600),ylim=(900,0))
    ax.axis('off')
    box(55,39,9,24,teal)
    txt(78,50,f'Z01    /    {section}',19,teal,True)
    if lg:legend()
    txt(1543,51,f'{num:02d}',22,muted,True,'right')
    line(55,84,1545,84)
    txt(53,137,title,42 if lang=='zh' else 41,ink,True)
    txt(56,196,sub,23,muted)
def section(x,k,t,subtitle):
    txt(x,274,k,24,teal,True)
    txt(x+40,274,t,26,ink,True)
    txt(x,319,subtitle,19.6,muted)
def footer(a,b):
    line(55,780,1545,780)
    txt(56,816,a,21,ink,True)
    txt(56,857,b,19.8,muted)
def save(name):
    path=HOME/lang
    path.mkdir(exist_ok=True)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for t in ax.texts:
        bounds=t.get_window_extent(renderer)
        if bounds.x0 < 8 or bounds.x1>1592 or bounds.y0<5 or bounds.y1>895:
            raise ValueError((name,t.get_text(),bounds))
    if os.environ.get('PREVIEW'):
        fig.savefig(os.path.join(os.environ['PREVIEW'],name+'_'+lang+'.png'),dpi=90)
    if not os.environ.get('DRAFT'):
        fig.savefig(path/(name+'.png'),dpi=300)
        fig.savefig(path/(name+'.svg'),metadata={'Date':None})
    plt.close(fig)
def shade(X,top,bottom,last):
    cut=(X[3]+X[4])/2
    box(cut,top,last-cut,bottom-top,pale)
    line(cut,top,cut,bottom,'#A0B6C1',1.35,(0,(4,4)))
    txt((cut+last)/2,top-17,local('探索档','Exploratory'),17,muted,True,'center')
def series(X,Y,k):
    ax.plot(X,Y,color=[marker1,marker2][k],lw=3.4*fscale,zorder=4,
            ls=['-',(0,(4,2.5))][k],dash_capstyle='round')
    for x,y in zip(X,Y):point(x,y,k,17 if k==0 else 15)
def vertical(x0,x1,y0,y1,lo,hi,ticks,fmt=lambda x:f'{x:g}'):
    fy=lambda v:y1-(v-lo)*(y1-y0)/(hi-lo)
    for v in ticks:
        y=fy(v)
        line(x0,y,x1,y,grid,1.45)
        txt(x0-16,y,fmt(v),18.4,muted,False,'right')
    line(x0,y1,x1,y1,'#9FB4BF',1.45)
    return fy
def overview():
    header(1,local('冻结策略评估','FROZEN POLICY EVALUATION'),
           local('负载与推扰下，ER-Mimic B 的动作完成率更高','ER-Mimic B completed more motions under load and after pushes'),
           local('使用 5 对冻结策略。每项仿真中，两种方法评估相同的动作，完成率按种子等权平均。','Five pairs of frozen policies in simulation. Both methods use the same trials within each test. Each seed has equal weight.'))
    line(760,262,760,730)
    section(55,'A',local('负载与惯量变化','Payload and inertia mismatch'),
            local('每个工况 815 次试验，覆盖 163 条动作','815 trials per condition across 163 motions'))
    section(799,'B',local('受推后继续完成原动作','Completion after a lateral push'),
            local('双方均到达施力时刻的 353 次试验，推力持续 0.10 秒','353 trials where both reached push onset. Pulse duration 0.10 s.'))
    left=117
    right=715
    X=np.linspace(185,649,4)
    Y=vertical(left,right,390,665,81,92,[82,84,86,88,90,92],lambda t:f'{t}%')
    for j,r in enumerate(payload):
        x=X[j]
        b,a=r['B_pct'],r['aligned_pct']
        line(x,Y(a),x,Y(b),'#A2B9C4',4.5)
        for k,p in enumerate([b,a]):
            point(x,Y(p),k,20 if k==0 else 17)
            txt(x,Y(p)+[-26,26][k],f'{p:.2f}',21.8,[teal,orange][k],True,'center')
        txt(x,701,local(['无扰动','仅惯量扰动','增重 15%','增重 30%'],['Reference','Inertia only','+15% mass','+30% mass'])[j],19.7,graphite,False,'center')
    X=np.linspace(893,1510,7)
    shade(X,390,665,1544)
    Y=vertical(860,1544,390,665,93.7,99,[94,95,96,97,98,99],lambda t:f'{t}%')
    for k,m in enumerate(('B','aligned')):
        vals=[float(r[m+'_pct']) for r in active]
        series(X,[Y(v) for v in vals],k)
        for x,p in zip(X,vals):
            txt(x,Y(p)+[-26,26][k],f'{p:.2f}',20,[teal,orange][k],True,'center')
    for x,r in zip(X,active):
        txt(x,701,r['force_N']+' N',19.7,graphite,False,'center')
    footer(local('躯干增重 30% 时，B 的完成率领先 5.77 个百分点。140 N 推扰下，B 领先 3.11 个百分点。',
                 'B led by 5.77 percentage points at +30% torso mass and by 3.11 points after a 140 N push.'),
           local('增重工况均含下肢连杆惯量 ±20% 随机扰动。两图纵轴范围不同，推力按档位等距排列，0 N 为无外力对照。',
                 'Both added loads include ±20% leg inertia variation. The panels use different vertical scales. Force levels are equally spaced.'))
    save('01_overview')

def load_result():
    header(2,local('躯干增重 30%','TORSO MASS  +30%'),
           local('五个种子均领先，ER-Mimic B 共多完成 47 次动作','ER-Mimic B gained 47 completions across five paired seeds'),
           local('躯干增加 4.16 kg，下肢连杆惯量随机变化 ±20%。每个种子评估 163 条动作，两种策略使用相同扰动。','The torso carried an extra 4.16 kg. Both policies faced identical ±20% leg inertia variations on 163 motions per seed.'))
    section(55,'A',local('逐种子完成次数','Completions by seed'),
            local('每行比较同一个种子，右列为 B 多完成的次数','Each row pairs one seed. The last column gives the net gain.'))
    section(798,'B',local('哪些动作贡献了差距？','Where did the gap come from?'),
            local('各类动作的完成次数差，正值表示 B 完成更多','Difference in completed trials by motion family. Positive favors B.'))
    line(756,256,756,739)
    p=lambda z:195+(z-130)*20
    for v in [130,135,140,145,150]:
        x=p(v)
        txt(x,380,v,18,muted,False,'center')
        line(x,402,x,733,grid,1.4)
    txt(56,380,local('种子','Seed'),18,muted,True)
    txt(686,380,local('差值','Gain'),18,muted,True,'center')
    for j,r in enumerate(heavy):
        y=435+66*j
        b,a=int(r['B_n']),int(r['aligned_n'])
        txt(56,y,r['seed'],22,ink,True)
        line(p(a),y,p(b),y,'#98AFBD',4)
        point(p(a),y,1,17)
        point(p(b),y,0,19)
        txt(p(a)-17,y,a,21.4,orange,True,'right')
        txt(p(b)+17,y,b,21.4,teal,True)
        txt(686,y,f'+{b-a}',23,teal,True,'center')
    for x,s,h in [(798,local('动作类别','Family'),'left'),(1021,local('试验数','Trials'),'center'),
                  (1123,local('净差','Net'),'center'),(1356,'B','center'),(1488,'SuperMimic','center')]:
        txt(x,380,s,17.8,muted,True,h)
    line(1123,402,1123,738,'#859BA9',1.4)
    for i,r in enumerate(families):
        y=422+42*i
        diff=r['net']
        txt(798,y,r[lang],20,ink)
        txt(1021,y,r['trials'],19.7,muted,False,'center')
        col=teal if diff>0 else orange if diff<0 else muted
        u=1123+diff*8.1
        if diff:
            box(min(1123,u),y-8,abs(diff)*8.1,16,marker1 if diff>0 else marker2,3)
        txt(u+(9 if diff>=0 else -8),y,f'{diff:+d}' if diff else '0',19.8,col,True,'left' if diff>=0 else 'right')
        txt(1356,y,r['B'],20,teal,True,'center')
        txt(1488,y,r['aligned'],20,orange,True,'center')
    footer(local('815 次配对试验中，双方均完成 659 次，仅 B 完成 61 次，仅对照完成 14 次，双方均未完成 81 次。',
                 'Of 815 paired trials, both completed 659, only B completed 61, only SuperMimic completed 14, and neither completed 81.'),
           local('摔倒与起身、行走两类合计贡献 30 次净增。分组为事后分析，比较的是完成次数，各类试验数量不同。',
                 'Fall-and-get-up and walking account for 30 of the 47 extra completions. Family sizes differ. This breakdown is post hoc.'))
    save('02_payload')

def retention():
    header(3,local('原动作保持情况','MOTION RETENTION'),
           local('140 N 下，B 继续完成 335 次，对照完成 334 次','At 140 N, B retained one more previously successful trial'),
           local('在两种策略无推力时均完成的 336 次试验中，检查受推后机器人能否继续跟踪原动作直至末帧。',
                 'Both policies completed 336 trials at 0 N. To retain a trial after a push, the robot had to follow the same motion to its final frame.'))
    line(763,260,763,740)
    section(55,'A',local('受推后仍完成的次数','Trials still completed after a push'),
                local('若要求两次 0 N 对照都成功，可比较的试验减至 334 次','Requiring success in both 0 N runs leaves 334 of 336 trials.'))
    section(800,'B',local('完成率差比 0 N 时扩大了多少？','How much did the gap widen?'),
                local('按双方均到达施力时刻的 353 次试验计算，单位为百分点','All 353 common exposures. Differences in percentage points.'))
    cols=[109,259,390,535,663]
    txt(109,404,local('推力','Force'),20,muted,True,'center')
    for mid,s in [(324,local('主对照成功 · 336 次','First control  /  336')),(600,local('两次均成功 · 334 次','Both controls  /  334'))]:
        txt(mid,375,s,20,ink,True,'center')
        line(mid-123,400,mid+123,400,rule)
    for i in [1,2,3,4]:
        txt(cols[i],422,'B' if i%2 else 'SuperMimic',18,teal if i%2 else orange,True,'center')
    for x0,x1 in [(55,737),(800,1544)]:
        box(x0,595,x1-x0,150,pale)
        line(x0,445,x1,445)
        line(x0,595,x1,595,'#A0B6C1',1.4,(0,(4,4)))
    fx=lambda v:843+123*(v+1.4)
    txt(1124,375,local('五个种子的平均差值变化与 95% 配对 t 区间','Mean change and paired 95% t interval across five seeds'),19,ink,True,'center')
    for v in [-1,0,1,2]:
        txt(fx(v),422,str(v).replace('-','−'),18.3,muted,False,'center')
        line(fx(v),445,fx(v),745,'#8D9EAD' if v==0 else grid,1.8 if v==0 else 1.1)
    txt(1468,422,local('差距变化','Change'),18,muted,True,'center')
    for i,v in enumerate(active[1:]):
        y=470+i*50
        txt(cols[0],y,v['force_N']+' N',20,ink,True,'center')
        for idx,key in enumerate(('B_kept','aligned_kept','B_kept_stable','aligned_kept_stable')):
            txt(cols[idx+1],y,v[key],22,teal if idx%2==0 else orange,True,'center')
        for left,right in [(55,737),(800,1544)]:
            if i not in (2,5):line(left,y+25,right,y+25,grid,.9)
        lo,hi,m=v['change_lo'],v['change_hi'],v['change_vs_control_pp']
        line(fx(lo),y,fx(hi),y,slate,2.7)
        for val in [lo,hi]:line(fx(val),y-7,fx(val),y+7,slate,2.1)
        ax.plot(fx(m),y,'D',mec='white',mew=1.7*fscale,ms=14*fscale,color=slate,zorder=7)
        txt(1468,y,f'{m:+.2f}' if m else '0.00',21,slate,True,'center')
    footer(local('在两次 0 N 都成功的子集中，140 N 下双方各完成 333 次。所有推力档的基线校正区间都包含零。',
                 'At 140 N both retained 333 trials in the stricter subset. Every interval for the change in the completion gap includes zero.'),
           local('浅色区为探索档。右图先计算 B 减对照的完成率差，再扣除 0 N 原有差距。100 N 下五个种子的净变化均为零。',
                 'Shading marks exploratory levels. We subtract the 0 N gap from the B minus SuperMimic gap. At 100 N all five changes were zero.'))
    save('03_retention')

def torque():
    header(4,local('执行器力矩','ACTUATOR TORQUE'),
           local('支撑步内，踝俯仰轴比膝关节更常达到力矩上限','The ankle reached its torque limit more often than the knee'),
           local('从参考支撑脚着地到对侧脚着地，每 5 毫秒记录一次力矩。先计算单步饱和时间占比，再按动作和种子分层平均。',
                 'We sampled torque every 5 ms between opposite foot contacts. Step fractions were averaged within seeds and then across seeds.'))
    line(799,260,799,740)
    section(55,'A',local('支撑腿膝关节','Support knee'),
            local('力矩限幅 ±330 N·m，纵轴上限为 0.15%','Torque limit ±330 N·m. Axis maximum 0.15%.'))
    section(837,'B',local('支撑腿踝关节俯仰轴','Support ankle pitch'),
            local('力矩限幅 ±75 N·m，纵轴从 19% 开始','Torque limit ±75 N·m. Axis starts at 19%.'))
    for j,key in enumerate(['knee_pitch','ankle_pitch']):
        offset=781*j
        right=offset+763
        X=np.linspace(166+offset,right-41,7)
        shade(X,390,667,right)
        y=vertical(135+offset,right,390,667,[0,19][j],[.15,27][j],
                   [[0,.03,.06,.09,.12,.15],[19,21,23,25,27]][j],
                   lambda t:f'{t:g}%')
        for k,m in enumerate(('B','aligned')):
            vals=[float(r[m+'_'+key]) for r in active]
            series(X,[y(v) for v in vals],k)
            for x,p in zip(X,vals):
                n=3 if j==0 else 2
                txt(x,y(p)+(-24 if k==j else 25),f'{p:.{n}f}',19.8,[teal,orange][k],True,'center')
        for x,r in zip(X,active):
            txt(x,702,r['force_N']+' N',19.3,graphite,False,'center')
    footer(local('140 N 下，B 的踝俯仰饱和占比为 22.34%，对照为 25.19%。两种策略的膝关节饱和占比均低于 0.12%。',
                 'At 140 N, ankle pitch saturated for 22.34% of the step with B and 25.19% with SuperMimic. Knee saturation stayed below 0.12%.'),
           local('两图使用不同纵轴。浅色区为探索档。0 N 时踝关节已存在差距，仅凭饱和占比无法判断完成率差异的成因。',
                 'Axes differ. Shading marks exploratory levels. An ankle gap existed at 0 N, so these fractions alone cannot explain the completion gap.'))
    save('04_torque')

if __name__=='__main__':
    for lang in ['zh','en']:
        overview()
        load_result()
        retention()
        torque()
