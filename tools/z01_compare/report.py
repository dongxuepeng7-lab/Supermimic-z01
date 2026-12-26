"""Unsmoothed paired-seed curves on common time support and confirmed time-to-threshold."""

import csv
import json
import numpy as np


def make_report(base, mode, pairs, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, runs, thresholds = [], {}, []
    for seed, method in pairs:
        root = base / mode / f"s{seed}_{method}"
        points = json.loads((root / "checkpoints.json").read_text())["points"]
        seq = []
        for i, p in enumerate(points):
            ev = json.loads((root / f"evaluation_{i:02d}.json").read_text())
            if (
                len(ev["episodes"]) != 163
                or len({r["motion_id"] for r in ev["episodes"]}) != 163
            ):
                raise ValueError("Expected one evaluation of each reference clip")
            completed = sum(r["complete"] for r in ev["episodes"])
            row = dict(
                seed=seed,
                method=method,
                minutes=p["elapsed_s"] / 60,
                sim_steps=p["sim_steps"],
                completed=completed,
                completion_pct=100 * completed / 163,
                norm_return=ev["norm_return"],
            )
            seq.append(row)
            rows.append(row)
        runs[seed, method] = seq
        for cutoff in [139, 147]:
            hit = next(
                (
                    b
                    for a, b in zip(seq, seq[1:])
                    if min(a["completed"], b["completed"]) >= cutoff
                ),
                None,
            )
            thresholds.append(
                dict(
                    seed=seed,
                    method=method,
                    min_clips=cutoff,
                    confirmed=hit is not None,
                    minutes=hit["minutes"] if hit else None,
                    sim_steps=hit["sim_steps"] if hit else None,
                    last_observed_minutes=seq[-1]["minutes"],
                )
            )
    with (base / "curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        mode=mode, seeds=sorted({r["seed"] for r in rows}), thresholds=thresholds
    )
    if mode == "train":
        diff = []
        for seed in summary["seeds"]:
            b, official = runs[seed, "B"][-1], runs[seed, "official"][-1]
            diff.append(
                dict(
                    seed=seed,
                    B_minus_official_completion_pp=b["completion_pct"]
                    - official["completion_pct"],
                    B_minus_official_norm_return=b["norm_return"]
                    - official["norm_return"],
                    B_minus_official_minutes=b["minutes"] - official["minutes"],
                )
            )
        summary["paired_endpoint_differences"] = diff
        summary["methods"] = {}
        for method in ("official", "B"):
            group = [seq[-1] for (s, m), seq in runs.items() if m == method]
            summary["methods"][method] = {
                key: float(np.median([r[key] for r in group]))
                for key in ("minutes", "completion_pct", "norm_return")
            }
            summary["methods"][method]["confirmed_seeds_by_min_clips"] = {
                str(n): sum(
                    r["confirmed"]
                    for r in thresholds
                    if r["method"] == method and r["min_clips"] == n
                )
                for n in (139, 147)
            }
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
        for column, (x, xlab) in enumerate(
            [
                ("minutes", "Training wall time (min)"),
                ("sim_steps", "Simulator transitions"),
            ]
        ):
            for row, (y, ylab) in enumerate(
                [
                    ("norm_return", "Normalized tracking return"),
                    ("completion_pct", "Completed clips (%)"),
                ]
            ):
                ax = axes[row, column]
                grid_start = max(s[0][x] for s in runs.values())
                grid_end = min(s[-1][x] for s in runs.values())
                for method, color in (("official", "#98562e"), ("B", "#176c87")):
                    series = [seq for (_, m), seq in runs.items() if m == method]
                    for seq in series:
                        ax.plot(
                            [r[x] for r in seq],
                            [r[y] for r in seq],
                            color=color,
                            lw=0.8,
                            alpha=0.28,
                        )
                    if grid_end >= grid_start:
                        grid = np.linspace(grid_start, grid_end, 151)
                        curves = [
                            np.interp(grid, [r[x] for r in seq], [r[y] for r in seq])
                            for seq in series
                        ]
                        ax.plot(
                            grid,
                            np.median(curves, axis=0),
                            label=method,
                            color=color,
                            lw=2.2,
                        )
                ax.set(xlabel=xlab, ylabel=ylab)
                ax.grid(alpha=0.2)
        if axes[0, 0].get_legend_handles_labels()[0]:
            axes[0, 0].legend()
        fig.savefig(base / "convergence.pdf")
        fig.savefig(base / "convergence.png", dpi=180)
        plt.close(fig)
    (base / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
