"""Independent validation and summaries of the original-action continuation protocol."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st

SEEDS = tuple(range(23001, 23006))
FORCES = (0, 60, 100, 140, 200, 300, 400, 0)
PLAN = Path("configs/ral/ivg_continue")
HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def table(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", newline="") as f:
        f = csv.DictWriter(f, fieldnames=list(rows[0]))
        f.writeheader()
        f.writerows(rows)


def check(cond, description):
    if not cond:
        raise ValueError(description)


def verify(base, method, seed):
    p = base / method / f"continue_{seed}.csv"
    meta = load(p.with_suffix(".json"))
    check(
        meta["schema"] == "push_to_end_v1" and meta["continuous_reference_checked"],
        "protocol",
    )
    check((meta["method"], meta["seed"]) == (method, seed), "identity")
    check(
        meta["actor"] == load(PLAN / "actors.json")[method][str(seed)], "weight digest"
    )
    adapter = (
        "6ee4a592b8cfc65983db024adb567134c097fc4f3bf56b05435ad7c1b85db2d6"
        if method == "aligned"
        else None
    )
    check(meta["adapter"] == adapter, "adapter")
    check(
        meta["csv"] == digest(p) and meta["forces"] == list(FORCES), "csv or branches"
    )
    check(
        meta["script"] == digest(HERE / "ivg_continue.py")
        and meta["core"] == digest(HERE / "robustness.py"),
        "runner version",
    )
    check(
        meta["params"]
        == "c9c808a17b24fe5f47a2fa6ed4b4f22a71a9ce1808885c71e817c1ce60998c43",
        "identified plant",
    )
    check(
        meta["config"]
        == "88cb00edbf190a0111bf7e8e18cf7c758f850e05da0429dbfb28ffd923f5fbca",
        "configuration",
    )
    check(meta["events"] == digest(PLAN / "events.csv"), "events")
    events = table(PLAN / "events.csv")
    lengths = load(PLAN / "lengths.json")
    rows = table(p)
    check(
        len(events) == len(lengths) == 77 and len(rows) == 77 * len(FORCES),
        "incomplete seed",
    )
    branches = [{} for _ in FORCES]
    for i, r in enumerate(rows):
        level, index = divmod(i, 77)
        e = events[index]
        n = r["motion"]
        check(
            n == e["motion"]
            and n not in branches[level]
            and r["support"] == e["support"],
            "event identity",
        )
        check(r["method"] == method and int(r["seed"]) == seed, "row identity")
        check(
            int(r["branch"]) == level and int(r["force_N"]) == FORCES[level],
            "force level",
        )
        onset = int(e["onset"])
        total = lengths[n]
        steps = int(r["steps"])
        check(
            total == int(r["total_steps"])
            and int(r["onset"]) == onset
            and 0 < steps <= total,
            "clip length",
        )
        exp = max(0, min(steps - onset, 5))
        post = max(0, steps - onset - 5)
        check(
            int(r["pulse_frames"]) == exp and int(r["post_steps"]) == post,
            "exposure length",
        )
        check(
            abs(float(r["impulse_Ns"]) - FORCES[level] * exp * 0.02) < 1e-4,
            "impulse integral",
        )
        check(
            abs(float(r["after_pulse_s"]) - 0.02 * post) < 1e-5
            and abs(float(r["planned_after_pulse_s"]) - 0.02 * (total - onset - 5))
            < 1e-5,
            "follow-up",
        )
        check(
            r["cause"] in ("height", "tilt", "height_and_tilt", "hold_guard", "end"),
            "reason",
        )
        term = r["cause"] not in ("end", "hold_guard")
        check(term or steps == total, "truncated follow-up")
        alive1 = steps > onset + 55 or (steps == onset + 55 and not term)
        end = steps == total and not term and exp == 5
        ss, hold = float(r["post_sse"]), float(r["hold_sse"])
        check(0 <= ss < math.inf and 0 <= hold < math.inf, "SSE")
        for key, s in [("rmse_rad", ss), ("hold_rmse_rad", hold)]:
            check(
                (
                    post > 0
                    and math.isclose(
                        float(r[key]), math.sqrt(s / (26 * post)), abs_tol=1e-9
                    )
                )
                or (post == 0 and s == 0 and not r[key]),
                "post-pulse error",
            )
        for flag, value in [
            ("survived_1s", alive1),
            ("reached", exp > 0),
            ("reached_end", end),
            ("beats_hold", post > 0 and ss < hold),
            ("complete", end and post > 0 and ss < hold),
        ]:
            check(int(r[flag]) == int(value), f"{p} {n} branch {level} {flag}")
        check((r["cause"] == "end") == bool(int(r["complete"])), "cause consistency")
        check(r["reached"] == rows[index]["reached"], "before-pulse divergence")
        count = 4 * max(0, min(steps, int(e["next_td"])) - int(e["td"]))
        check(
            int(r["substeps"]) == count
            and all(0 <= int(v) <= count for k, v in r.items() if k.endswith("_sat")),
            "torque timing",
        )
        branches[level][n] = r
    return branches


def yes(g, key="complete"):
    return {n for n, r in g.items() if int(r[key])}


def pct(a, b):
    return 100 * a / b if b else None


def describe(method, seed, groups):
    control = yes(groups[0])
    active = yes(groups[0], "reached")
    out = []
    for index, (f, g) in enumerate(zip(FORCES, groups)):
        complete = yes(g)
        end = yes(g, "reached_end")
        alive1 = yes(g, "survived_1s")
        retained = len(complete & control)
        check(complete <= end <= alive1 <= active, "nested endpoints")
        out.append(
            dict(
                method=method,
                seed=seed,
                branch=index,
                force_N=f,
                role="replay_check"
                if index == 7
                else ("exploratory" if index >= 4 else "primary"),
                scheduled=len(g),
                reached=len(active),
                survived_1s=len(alive1),
                reached_end=len(end),
                complete=len(complete),
                control_complete=len(control),
                retained=retained,
                lost=len(control - complete),
                gained=len(complete - control),
                continuation_pct=pct(len(complete), len(active)),
                all_start_pct=pct(len(complete), len(g)),
                retention_pct=pct(retained, len(control)),
                delta_pp=pct(len(complete) - len(control), len(active)),
                support_knee_pct=100
                * st.mean(
                    int(g[n][g[n]["support"] + "_knee_pitch_sat"])
                    / int(g[n]["substeps"])
                    for n in active
                ),
                support_ankle_pct=100
                * st.mean(
                    int(g[n][g[n]["support"] + "_ankle_pitch_sat"])
                    / int(g[n]["substeps"])
                    for n in active
                ),
            )
        )
    return out


def summarize(method, rows):
    result = []
    for level, force in enumerate(FORCES):
        part = [r for r in rows if r["branch"] == level]
        row = dict(method=method, branch=level, role=part[0]["role"], force_N=force)
        for k in [
            "scheduled",
            "reached",
            "survived_1s",
            "reached_end",
            "complete",
            "control_complete",
            "retained",
            "lost",
            "gained",
        ]:
            row[k] = sum(v[k] for v in part)
        for k in [
            "continuation_pct",
            "all_start_pct",
            "retention_pct",
            "delta_pp",
            "support_knee_pct",
            "support_ankle_pct",
        ]:
            row[k] = st.mean(v[k] for v in part)
        row["pooled_pct"] = pct(row["complete"], row["reached"])
        row["pooled_retention_pct"] = pct(row["retained"], row["control_complete"])
        row["sd_pct"] = (
            st.stdev(v["continuation_pct"] for v in part) if len(part) > 1 else ""
        )
        result.append(row)
        print(
            method,
            level,
            force,
            "N",
            row["complete"],
            "/",
            row["reached"],
            "kept",
            row["retained"],
            "/",
            row["control_complete"],
            "lost/gained",
            row["lost"],
            row["gained"],
        )
    return result


def paired(b, a, seed):
    common = yes(b[0], "reached") & yes(a[0], "reached")
    both_zero = yes(b[0]) & yes(a[0])
    check(bool(common) and bool(both_zero), "no paired observations")
    rows = []
    for j, f in enumerate(FORCES):
        left, right = yes(b[j]) & common, yes(a[j]) & common
        gap = pct(len(left) - len(right), len(common))
        if j == 0:
            control_gap = gap
        rows.append(
            dict(
                seed=seed,
                branch=j,
                force_N=f,
                common_reached=len(common),
                B_complete=len(left),
                aligned_complete=len(right),
                gap_pp=gap,
                change_vs_control_pp=gap - control_gap,
                both_zero_complete=len(both_zero),
                B_kept=len(left & both_zero),
                aligned_kept=len(right & both_zero),
                retention_gap_pp=pct(
                    len(left & both_zero) - len(right & both_zero), len(both_zero)
                ),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base", type=Path, default=Path("logs/z01_robustness/continue01")
    )
    parser.add_argument("--method", choices=("B", "aligned", "both"), default="B")
    parser.add_argument("--other-base", type=Path)
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    check(len(args.seeds) == len(set(args.seeds)), "duplicate seed")
    out = args.out or (args.base / "report" / args.method)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for method in ["B", "aligned"] if args.method == "both" else [args.method]:
        source = (
            args.other_base if method == "aligned" and args.other_base else args.base
        )
        results[method] = {s: verify(source, method, s) for s in args.seeds}
        rows = [r for s, g in results[method].items() for r in describe(method, s, g)]
        write(out / f"{method}_seeds.csv", rows)
        write(out / f"{method}_summary.csv", summarize(method, rows))
    if args.method == "both":
        pair = [
            r
            for s in args.seeds
            for r in paired(results["B"][s], results["aligned"][s], s)
        ]
        write(out / "paired_seeds.csv", pair)
        summary = []
        for j, f in enumerate(FORCES):
            part = [r for r in pair if r["branch"] == j]
            row = dict(branch=j, force_N=f)
            for k in (
                "common_reached",
                "B_complete",
                "aligned_complete",
                "both_zero_complete",
                "B_kept",
                "aligned_kept",
            ):
                row[k] = sum(r[k] for r in part)
            for k in ("gap_pp", "change_vs_control_pp", "retention_gap_pp"):
                row[k] = st.mean(r[k] for r in part)
            summary.append(row)
        write(out / "paired_summary.csv", summary)


if __name__ == "__main__":
    main()
