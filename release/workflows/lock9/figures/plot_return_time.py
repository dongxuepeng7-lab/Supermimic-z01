"""Plot Z01 training returns over measured time and compare online arms at five minutes."""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
STYLES = {
    "A0": ("#715684", (0, (1.4, 1.4)), "A0"),
    "Aplus": ("#AA4F21", (0, (4, 2)), "A+"),
    "B": ("#086981", "-", "B"),
}
INK = "#202B33"
MUTED = "#455763"
GRID = "#DBE2E5"


def load_runs():
    records = defaultdict(list)
    with (HERE.parent / "evidence" / "reward_time_traces.csv").open() as source:
        for row in csv.DictReader(source):
            key = (row["cohort"], row["gpu"], row["arm"], int(row["seed"]))
            records[key].append((float(row["wall_minutes"]), float(row["ep_ret_norm"])))
    groups = defaultdict(list)
    for (stage, gpu, arm, _seed), samples in records.items():
        values = np.array(samples)
        if not np.isfinite(values).all() or np.any(np.diff(values[:, 0]) <= 0):
            raise ValueError(f"Invalid clock or return in {stage}/{gpu}/{arm}/{_seed}")
        groups[stage, gpu, arm].append(values)
    return groups


def return_quantiles(runs, times):
    # Restrict every comparison to timestamps observed by all the included seeds.
    if times[0] < max(r[0, 0] for r in runs) or times[-1] > min(r[-1, 0] for r in runs):
        raise ValueError("Requested time is outside the common observation interval")
    values = [np.interp(times, r[:, 0], r[:, 1]) for r in runs]
    return np.percentile(values, [25, 50, 75], axis=0)


def chinese_font():
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "WenQuanYi Micro Hei"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError("Install Microsoft YaHei or Noto Sans CJK SC to render the Chinese plot.")


def draw(groups, language):
    zh = language == "zh"
    mpl.rcParams.update({
        "font.family": chinese_font() if zh else "DejaVu Sans",
        "font.size": 7.5, "pdf.fonttype": 42, "axes.unicode_minus": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#99A8B0",
        "axes.linewidth": 0.55, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0, "axes.labelsize": 8.0,
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.45),
                             gridspec_kw={"width_ratios": [1.45, 1.45, 1.02]})
    fig.subplots_adjust(left=.094, right=.983, bottom=.17, top=.776, wspace=.24, hspace=.42)
    titles = (["早期训练", "在线训练", "第 5 分钟的回报"] if zh else
              ["Early training", "Online training", "Return at 5 min"])
    subtitles = (["1,000 次更新", "5,000 次更新"] if zh else
                 ["1,000 updates", "5,000 updates"])
    for col, ax in enumerate(axes[0]):
        box = ax.get_position()
        fig.text(box.x0, .963, titles[col], fontsize=10.2, weight="bold", va="top")
        fig.add_artist(Line2D([box.x0, box.x1], [.852, .852], transform=fig.transFigure,
                              lw=.7, color="#788994"))
        if col == 2:
            fig.text(box.x0, .887, "在线训练" if zh else "Online training",
                     fontsize=7.5, color=MUTED)
            continue
        fig.text(box.x0, .887, subtitles[col], fontsize=7.5, color=MUTED)
        arms = ("A0", "B") if col == 0 else ("Aplus", "B")
        handles = [Line2D([], [], color=STYLES[a][0], ls=STYLES[a][1], lw=1.6,
                          label=STYLES[a][2]) for a in arms]
        fig.legend(handles=handles, loc="center right", bbox_to_anchor=(box.x1, .90),
                   bbox_transform=fig.transFigure, ncol=2, frameon=False, borderaxespad=0,
                   borderpad=0, handlelength=1.85, handletextpad=.3, columnspacing=.75,
                   fontsize=7.2)

    for row, gpu in enumerate(("4090", "5080")):
        box = axes[row, 0].get_position()
        fig.text(.017, (box.y0 + box.y1) / 2, f"RTX {gpu}", rotation=90, weight="bold",
                 ha="center", va="center", fontsize=8.7)
        for col, stage in enumerate(("initial", "online")):
            ax = axes[row, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=.55)
            ax.set_ylim(-12.5, 0)
            ax.set_yticks([-12, -8, -4, 0])
            ax.set_xlim(0, 12 if col == 0 else 7)
            ax.set_xticks([0, 3, 6, 9, 12] if col == 0 else [0, 2, 4, 6])
            ax.tick_params(length=2.1, width=.5, pad=2, labelleft=col == 0)
            if stage == "online":
                ax.axvline(5, color="#667883", lw=.8, ls=(0, (1.4, 1.8)), zorder=1)
            for arm in (("A0", "B") if stage == "initial" else ("Aplus", "B")):
                runs = groups[stage, gpu, arm]
                times = np.linspace(max(r[0, 0] for r in runs), min(r[-1, 0] for r in runs), 220)
                low, mid, high = return_quantiles(runs, times)
                color, line, _ = STYLES[arm]
                ax.fill_between(times, low, high, color=color, alpha=.16, lw=0)
                ax.plot(times, mid, color=color, ls=line, lw=1.3)
            if row == 1:
                ax.set_xlabel("训练时间（分钟）" if zh else "Training time (min)", labelpad=4)

        ax = axes[row, 2]
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.spines["left"].set_visible(False)
        ax.set(ylim=(-.42, 1.56), xlim=(-4.85, -3.0), yticks=[1, 0],
               yticklabels=["A+", "B"], xticks=[-4.5, -4, -3.5, -3])
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", length=2.1, width=.5, pad=2)
        for y, arm, marker in [(1, "Aplus", "D"), (0, "B", "o")]:
            low, mid, high = return_quantiles(groups["online", gpu, arm], [5])[:, 0]
            color = STYLES[arm][0]
            ax.hlines(y, low, high, color=color, lw=1.5)
            ax.vlines([low, high], y-.075, y+.075, color=color, lw=.9)
            ax.scatter(mid, y, s=22, marker=marker, facecolor=color,
                       edgecolor="white", linewidth=.55, zorder=3)
            ax.annotate(f"{mid:.2f}".replace("-", "−"), (mid, y), xytext=(0, 5),
                        textcoords="offset points", ha="center", va="bottom",
                        color=INK, fontsize=8, weight="bold")
        if row == 1:
            ax.set_xlabel("归一化回报" if zh else "Normalized return", labelpad=4)
    fig.text(.057, .814, "归一化回报" if zh else "Normalized return",
             color=MUTED, va="center", ha="left", fontsize=7.2)
    fig.savefig(HERE / f"return_time_{language}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    data = load_runs()
    for lang in ("en", "zh"):
        draw(data, lang)
