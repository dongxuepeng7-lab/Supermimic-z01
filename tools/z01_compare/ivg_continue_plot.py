"""Show conditional completion and transitions versus the matching 0 N branch."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(summary, dest):
    with summary.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["branch"]) for r in rows] == list(range(8))
    reference, repeat = rows[0], rows[-1]
    x = [int(r["force_N"]) for r in rows[:-1]]
    assert x == [0, 60, 100, 140, 200, 300, 400]
    assert len({r["reached"] for r in rows}) == 1
    n = int(reference["reached"])
    total = int(reference["scheduled"])
    method = "ER-Mimic B" if reference["method"] == "B" else "SuperMimic"
    full = [100 * int(r["complete"]) / n for r in rows[:-1]]
    short = [100 * int(r["survived_1s"]) / n for r in rows[:-1]]
    start = int(reference["complete"])
    lost = [int(r["lost"]) for r in rows[1:-1]]
    gained = [int(r["gained"]) for r in rows[1:-1]]
    color, navy, accent = "#00766f", "#1d3750", "#b65324"
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", "Noto Sans CJK SC"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#c6d3db",
            "xtick.color": "#344d60",
            "ytick.color": "#344d60",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.labelcolor": "#30495d",
            "text.color": navy,
            "axes.titlecolor": navy,
            "svg.fonttype": "path",
        }
    )
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12.2, 4.95), gridspec_kw=dict(width_ratios=[1.2, 1])
    )
    fig.subplots_adjust(left=0.06, right=0.975, wspace=0.19, top=0.645, bottom=0.219)
    fig.text(
        0.039,
        0.918,
        method + "    受推后能否完成原动作？",
        color=navy,
        size=16,
        weight="bold",
    )
    fig.text(
        0.04,
        0.846,
        f"Z01  /  计划起跑 {total} 次，{n} 次到达施力时刻。每次推力持续 0.1 秒，沿用同一参考动作直至末帧。",
        size=10.5,
        color="#485f70",
    )
    ax.set_title(
        "A    到达施力时刻后的成功比例（%）",
        loc="left",
        size=11.4,
        weight="bold",
        pad=37,
    )
    bx.set_title(
        "B    同一试次相对 0 N 的完成状态变化（次）",
        loc="left",
        size=11.4,
        weight="bold",
        pad=37,
    )
    for panel in (ax, bx):
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#e2ebed", linewidth=0.8)
        panel.set_xlabel("水平推力（N）", labelpad=8)
        panel.tick_params(axis="both", pad=5)
    ax.plot(
        x,
        short,
        c="#788a9c",
        marker="s",
        ls="--",
        markersize=5.5,
        lw=1.5,
        label="脉冲结束后存活 1 秒",
    )
    ax.plot(
        x,
        full,
        c=color,
        marker="o",
        markeredgecolor="white",
        lw=2.1,
        markersize=7,
        label="继续原动作并完成",
    )
    for force, v in zip(x, full):
        ax.annotate(
            f"{v:.2f}",
            (force, v),
            xytext=(0, -15),
            textcoords="offset points",
            ha="center",
            fontsize=8.3,
            color=color,
            weight="bold",
        )
    low = min(full)
    ax.set_ylim(low - max(1.5, (100 - low) * 0.3), 100.6)
    ax.set_xticks(x)
    ax.set_xlim(-20, 420)
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.axvline(170, color="#b0c0c9", lw=0.9, ls=":")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.01),
        frameon=False,
        ncol=2,
        fontsize=9.4,
        borderaxespad=0,
    )
    xx = list(range(6))
    for data, c, delta, name in [
        (lost, accent, -0.178, "完成 → 未完成"),
        (gained, color, 0.178, "未完成 → 完成"),
    ]:
        bars = bx.bar([v + delta for v in xx], data, width=0.314, color=c, label=name)
        bx.bar_label(bars, padding=3, fontsize=9, color=c)
    bx.set_xticks(xx, [str(y) for y in x[1:]])
    bx.set_ylim(0, max(3, max(lost + gained) * 1.27))
    bx.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    bx.axvline(2.5, color="#b0c0c9", lw=0.9, ls=":")
    bx.legend(
        loc="lower left",
        bbox_to_anchor=(-0.015, 1.01),
        frameon=False,
        ncol=2,
        fontsize=9.4,
        borderaxespad=0,
    )
    fig.text(
        0.04,
        0.049,
        f"竖虚线右侧为探索性推力。0 N 对照完成 {start} 次。同起点的 0 N 重复分支中，{repeat['lost']} 次由完成转为未完成，{repeat['gained']} 次由未完成转为完成。",
        size=9.5,
        color="#485f70",
    )
    fig.savefig(dest.with_suffix(".png"), dpi=160)
    fig.savefig(dest.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("summary", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    plot(a.summary, a.dest)
