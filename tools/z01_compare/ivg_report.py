"""Create the IV-G tables and figures from the audited episodes. No archived scores are spliced in."""

import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import t as student_t

from ivg_verify import check, require

LOAD = ["Reference", "Inertia", "15%", "30%"]
LABEL = {"B": "ER-Mimic B", "aligned": "Aligned SuperMimic"}
COLOR = {"B": "#006c78", "aligned": "#ab4f0b"}
JOINTS = ("knee_pitch", "ankle_pitch", "ankle_roll")


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(values):
    sd = st.stdev(values)
    mean = st.mean(values)
    delta = student_t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))
    return {"mean": mean, "sd": sd, "lo": mean - delta, "hi": mean + delta}


def push_metrics(events):
    reached = [r for r in events if int(r["reached"])]
    survivors = sum(int(r["survived"]) for r in reached)
    if not reached:
        raise ValueError("No exposed trials: conditional measures undefined")
    record = {
        "eligible": len(events),
        "reached": len(reached),
        "survived": survivors,
        "survival_pct": 100 * survivors / len(reached),
        "all_start_pct": 100 * survivors / len(events),
        "short_pulse": sum(int(r["pulse_frames"]) < 5 for r in reached),
        "partial_step": sum(r["substeps"] != r["planned_substeps"] for r in reached),
    }
    for joint in JOINTS:
        readings = [int(r[r["support"] + "_" + joint + "_sat"]) for r in reached]
        denom = [int(r["substeps"]) for r in reached]
        record[joint + "_pct"] = 100 * st.mean(a / b for a, b in zip(readings, denom))
        record[joint + "_hits"] = sum(n > 0 for n in readings)
        record[joint + "_ticks"] = sum(readings)
        record[joint + "_pooled_pct"] = 100 * sum(readings) / sum(denom)
    return record


def analyse(base, schedule, method, seeds):
    load, push, audit, raw = [], [], [], {}
    for block in ["ivg01", "ivg_high"]:
        records = check(base / block, schedule, method, seeds, high=block == "ivg_high")
        for mode, seed, rows, meta in records:
            ident = {"method": method, "seed": seed}
            audit.append(
                {
                    **ident,
                    "block": block,
                    "test": mode,
                    "actor": meta["actor"],
                    "adapter": meta["adapter"],
                    "gpu": meta["gpu"],
                    "script": meta["script"],
                    "seconds": meta["seconds"],
                    "archive": meta.get("archive"),
                    "repeat": sum(int(r["complete"]) for r in rows[:163])
                    if mode == "payload"
                    else "",
                    "changed_flags": len(meta["nominal_differences"])
                    if "nominal_differences" in meta
                    else "",
                }
            )
            for level in range(4):
                data = [r for r in rows if int(r["level"]) == level]
                if mode == "payload":
                    values = [int(r["complete"]) for r in data]
                    if level == 0:
                        ref = values
                    if level == 1:
                        inertia = values
                    load.append(
                        {
                            **ident,
                            "level": level,
                            "condition": LOAD[level],
                            "complete": sum(values),
                            "completion_pct": 100 * st.mean(values),
                            "loss_pp": 100 * (sum(ref) - sum(values)) / 163,
                            "loss_vs_inertia_pp": 100
                            * (sum(inertia) - sum(values))
                            / 163
                            if level > 0
                            else "",
                            "lost": sum(x > y for x, y in zip(ref, values)),
                            "gained": sum(x < y for x, y in zip(ref, values)),
                            "q_rmse_rad": math.sqrt(
                                sum(float(r["sse_rad2"]) for r in data)
                                / sum(int(r["n_angles"]) for r in data)
                            ),
                        }
                    )
                else:
                    force = int(data[0]["force_N"])
                    raw[block, seed, force] = data
                    push.append(
                        {
                            **ident,
                            "block": block,
                            "force_N": force,
                            **push_metrics(data),
                        }
                    )
    for seed in seeds:
        require(
            len({(r["actor"], r["adapter"]) for r in audit if r["seed"] == seed}) == 1,
            "actor mismatch",
        )
    require(len(set(r["actor"] for r in audit)) == len(seeds), "reused checkpoint")
    return load, push, audit, raw


def describe(load, push):
    info = {}
    for level in range(4):
        part = [r for r in load if r["level"] == level]
        info[LOAD[level]] = {
            "count": sum(r["complete"] for r in part),
            "n": len(part) * 163,
            "counts": [r["complete"] for r in part],
            **{
                k: summary([r[k] for r in part])
                for k in ["completion_pct", "loss_pp", "q_rmse_rad"]
            },
        }
        if level > 0:
            info[LOAD[level]]["loss_vs_inertia_pp"] = summary(
                [r["loss_vs_inertia_pp"] for r in part]
            )
    for block in ("ivg01", "ivg_high"):
        info[block] = {}
        for force in sorted(set(r["force_N"] for r in push if r["block"] == block)):
            part = [r for r in push if r["block"] == block and r["force_N"] == force]
            info[block][str(force)] = {
                **{
                    k: sum(r[k] for r in part)
                    for k in (
                        "eligible",
                        "reached",
                        "survived",
                        "short_pulse",
                        "partial_step",
                        "knee_pitch_hits",
                        "ankle_pitch_hits",
                    )
                },
                **{
                    k: summary([r[k] for r in part])
                    for k in (
                        "survival_pct",
                        "all_start_pct",
                        "knee_pitch_pct",
                        "ankle_pitch_pct",
                        "ankle_roll_pct",
                    )
                },
            }
    return info


def paired(out, results, seeds):
    b, p, _, raw = results["B"]
    a, _, _, other = results["aligned"]
    contrasts, exposures = [], []
    for first, second in zip(b, a, strict=True):
        require(
            first["seed"] == second["seed"] and first["level"] == second["level"],
            "seed alignment",
        )
        contrasts.append(
            {
                "seed": first["seed"],
                "condition": first["condition"],
                "B_minus_aligned_pp": first["completion_pct"]
                - second["completion_pct"],
                "loss_aligned_minus_B_pp": second["loss_pp"] - first["loss_pp"],
            }
        )
    for r in p:
        key = (r["block"], r["seed"], r["force_N"])
        joint = [
            (x, y)
            for x, y in zip(raw[key], other[key], strict=True)
            if x["reached"] == y["reached"] == "1"
        ]
        require(
            bool(joint) and all(x["motion"] == y["motion"] for x, y in joint),
            "no common exposure",
        )
        x, y = map(push_metrics, zip(*joint))
        exposures.append(
            {
                "seed": key[1],
                "block": key[0],
                "force_N": key[2],
                "paired_n": len(joint),
                **{
                    "B_minus_aligned_" + k: x[k] - y[k]
                    for k in ("survival_pct", "knee_pitch_pct", "ankle_pitch_pct")
                },
            }
        )
    save_csv(out / "matched_payload.csv", contrasts)
    save_csv(out / "matched_push.csv", exposures)
    save_csv(
        out / "matched_loss_summary.csv",
        [
            {
                "condition": cond,
                **summary(
                    [
                        r["loss_aligned_minus_B_pp"]
                        for r in contrasts
                        if r["condition"] == cond
                    ]
                ),
            }
            for cond in LOAD
        ],
    )


def figure(out, results, block):
    primary = block == "ivg01"
    forces = [0, 60, 100, 140] if primary else [0, 200, 300, 400]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "axes.labelcolor": "#243847",
            "xtick.color": "#354c5d",
            "ytick.color": "#354c5d",
            "axes.edgecolor": "#8698a5",
        }
    )
    fig, axes = plt.subplots(
        1, 4 if primary else 3, figsize=(8.25 if primary else 6.65, 2.20)
    )
    fig.subplots_adjust(left=0.055, right=0.985, wspace=0.33, bottom=0.30, top=0.82)
    parts = [
        ("Survival (%)", "survival_pct"),
        ("Knee limit (%)", "knee_pitch_pct"),
        ("Ankle pitch limit (%)", "ankle_pitch_pct"),
    ]
    if primary:
        parts.insert(0, ("Completion (%)", "completion_pct"))
    for k, (ax, (name, col)) in enumerate(zip(axes, parts)):
        load = col == "completion_pct"
        ax.set_title(
            f"({chr(97 + k)})  {name}",
            loc="left",
            fontsize=8.4,
            fontweight="bold",
            pad=7,
            color="#122c3b",
        )
        ax.grid(axis="y", color="#e1e7eb", lw=0.6)
        ax.set_axisbelow(True)
        x = list(range(4)) if load else forces
        for method, (ls, ps, _, _) in results.items():
            rows = ls if load else [r for r in ps if r["block"] == block]
            series = [
                [r[col] for r in rows if r["seed"] == seed]
                for seed in sorted({r["seed"] for r in rows})
            ]
            color = COLOR[method]
            for line in series:
                ax.plot(x, line, lw=0.68, alpha=0.32, color=color, marker=".", ms=2.4)
            mean = [st.mean(v) for v in zip(*series)]
            ax.plot(
                x,
                mean,
                lw=1.6,
                marker="o" if method == "B" else "s",
                ms=4.6,
                markeredgewidth=0.7,
                markeredgecolor="white",
                color=color,
                linestyle="-" if method == "B" else "--",
                label=LABEL[method] + " mean",
                zorder=5,
            )
            if col == "survival_pct" and len(results) == 1:
                all_start = [
                    st.mean(r["all_start_pct"] for r in rows if r["force_N"] == f)
                    for f in forces
                ]
                ax.plot(
                    x,
                    all_start,
                    color="#a95320",
                    lw=1.2,
                    ls="--",
                    marker="s",
                    ms=3.0,
                    label="All starts",
                )
                if min(mean) == 100:
                    ax.text(
                        0.50,
                        0.74,
                        f"{sum(r['survived'] for r in rows if r['force_N'] == 0)} / {sum(r['reached'] for r in rows if r['force_N'] == 0)} at each level",
                        ha="center",
                        va="top",
                        transform=ax.transAxes,
                        fontsize=7,
                        color=color,
                    )
        ax.set_xticks(
            x,
            ["Ref.", "I", "15%", "30%"] if load else [str(z) for z in forces],
            fontsize=7.6,
        )
        ax.set_xlabel(
            "Test condition" if load else "Force (N)", fontsize=7.8, labelpad=2.6
        )
        ax.tick_params(axis="y", labelsize=7.5, pad=2)
        ax.margins(x=0.08, y=0.16)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        if col == "survival_pct":
            low = ax.get_ylim()[0]
            ax.set_ylim(min(89, low), 101.6)
            if low >= 89:
                ax.set_yticks([90, 95, 100])
        if col == "knee_pitch_pct":
            ax.set_ylim(bottom=0)
    handles, labels = axes[int(primary)].get_legend_handles_labels()
    if len(results) == 1:
        handles[0].set_label("Exposed trials")
        labels[0] = "ER-Mimic B mean"
        labels[1] = "Survival from clip start"
    handles.append(plt.Line2D([], [], color="#729a9c", lw=0.8, alpha=0.8))
    labels.append("Individual seeds")
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        loc="lower center",
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, -0.006),
        columnspacing=2,
        handlelength=2.5,
    )
    name = "robustness" if primary else "push_high"
    fig.savefig(out / (name + ".pdf"))
    fig.savefig(out / (name + ".png"), dpi=320)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("logs/z01_robustness"))
    p.add_argument("--aligned-base", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(23001, 23006)))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    schedule = a.base / "ivg01/B"
    results = {"B": analyse(a.base, schedule, "B", a.seeds)}
    if a.aligned_base:
        results["aligned"] = analyse(a.aligned_base, schedule, "aligned", a.seeds)
        paired(a.out, results, a.seeds)
    for method, (loads, pushes, audit, _) in results.items():
        for name, rows in (("payload", loads), ("push", pushes), ("audit", audit)):
            save_csv(a.out / (method + "_" + name + ".csv"), rows)
        (a.out / (method + "_summary.json")).write_text(
            json.dumps(describe(loads, pushes), indent=2, allow_nan=False)
        )
    for block in ["ivg01", "ivg_high"]:
        figure(a.out, results, block)


if __name__ == "__main__":
    main()
