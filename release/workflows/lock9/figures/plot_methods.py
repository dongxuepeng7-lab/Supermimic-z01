"""Render the two bilingual method figures from their archived calibration excerpt."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "method_inputs.json").read_text())
ink, gray, rule = "#1f3641", "#62737c", "#c6d1d4"
teal, amber = "#08766f", "#a54922"
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "pdf.fonttype": 42,
                     "axes.unicode_minus": False, "axes.labelcolor": ink, "text.color": ink,
                     "xtick.color": gray, "ytick.color": gray, "mathtext.fontset":"stix"})


def create_panels():
    fig, axes = plt.subplots(1, 2, figsize=(3.54, 1.91))
    fig.subplots_adjust(left=.12, right=.975, bottom=.29, top=.77, wspace=.61)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("left","bottom"):
            ax.spines[side].set_color(rule)
        ax.tick_params(labelsize=6.4, width=.5, length=2, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5eaea", lw=.55)
        ax.axhline(0, lw=.55, color=gray)
    return fig, axes


def make_figures(language):
    zh = language == "zh"
    def t(en, cn): return cn if zh else en
    face = FontProperties(family="Microsoft YaHei" if zh else "DejaVu Sans")
    def title(ax, label): ax.set_title(label, loc="left", pad=5, fontproperties=face, fontsize=8.0, color=ink)
    def label(ax, x, y):
        ax.set_xlabel(x, fontproperties=face, fontsize=7.0, labelpad=2)
        ax.set_ylabel(y, fontproperties=face, fontsize=7.0,labelpad=1)
    def legend(fig, lines, labels):
        fig.legend(lines,labels,loc="lower center",ncol=2,frameon=False, columnspacing=1.4,
                   handlelength=1.7,handletextpad=.45,prop=FontProperties(family=face.get_family(),size=6.8),
                   bbox_to_anchor=(.52,-.005))
    fig, (a,b) = create_panels()
    u = data["actuator"]
    error = np.linspace(-.52,.52,401)
    pd = u["kp"]*error
    a.axhspan(u["effort_limit"],530, color="#edf3f2",zorder=0)
    a.axhspan(-530,-u["effort_limit"], color="#edf3f2",zorder=0)
    before, = a.plot(error,pd,"--",color=gray,lw=1.0,zorder=4)
    after, = a.plot(error,np.clip(pd,-u["effort_limit"],u["effort_limit"]),color=teal,lw=1.7)
    a.set(xlim=(-.52,.52),ylim=(-530,530),xticks=[-.5,0,.5],yticks=[-330,0,330])
    title(a,t("(a) Drive saturation","(a) 驱动力矩限幅"))
    label(a,t("Target error (rad)","目标角误差 (rad)"),t("Effort (N m)","力矩 (N m)"))
    velocity=np.linspace(-3,3,1001)
    viscous=-u["damping"]*velocity
    b.plot(velocity,viscous,"--",color=gray,lw=1.0)
    b.plot(velocity,viscous-u["frictionloss"]*np.tanh(velocity/u["smoothing_speed"]),color=teal,lw=1.7)
    b.set(xlim=(-3,3),ylim=(-4.05,4.05),xticks=[-3,0,3],yticks=[-4,0,4])
    title(b,t("(b) Passive torque","(b) 被动力矩"))
    label(b,t("Joint speed (rad/s)","关节速度 (rad/s)"),t("Effort (N m)","力矩 (N m)"))
    legend(fig,[before,after],[t("Linear component","线性分量"),t("With saturation or friction","计入限幅或摩擦")])
    fig.savefig(ROOT/f"effort_{language}.pdf");plt.close(fig)

    fig,(a,b)=create_panels()
    src=data["response"]
    steps=np.arange(1,len(src["q_plus_rad"])+1)
    half_input=.5e3*np.array(src["target_difference_rad"])
    half_output=.5e3*(np.array(src["q_plus_rad"])-src["q_minus_rad"])
    for ax,series,include_shared_state in ((a,half_input,False),(b,half_output,True)):
        ax.axvspan(0,4,facecolor="#e3efed",lw=0)
        xx=np.r_[0,steps] if include_shared_state else steps
        yy=np.r_[0.,series] if include_shared_state else series
        plus,=ax.plot(xx,yy,color=teal,lw=1.0)
        minus,=ax.plot(xx,-yy,color=amber,lw=.95,ls=(0,(3,1.4)))
        ax.set(xlim=(0,32),xticks=[0,8,16,24,32])
        if include_shared_state: ax.plot(0,0,"o",ms=2.4,color=ink,clip_on=False)
    title(a,t("(a) Target perturbation","(a) 目标角扰动"))
    title(b,t("(b) Paired knee response","(b) 膝关节角响应"))
    for ax in (a,b):
        label(ax,t("Control step","控制步"),t("Offset (mrad)","偏差 (mrad)"))
    legend(fig,[plus,minus],[t("Positive branch","正向扰动分支"),t("Negative branch","负向扰动分支")])
    fig.savefig(ROOT/f"response_{language}.pdf");plt.close(fig)


if __name__ == "__main__":
    for language in ("en","zh"):
        make_figures(language)
