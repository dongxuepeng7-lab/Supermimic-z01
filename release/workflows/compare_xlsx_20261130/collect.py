import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path

root = Path("logs/z01_compare/received/5663d34e657a391a")
summary = json.loads((root / "summary.json").read_text())
series = defaultdict(list)
with (root / "curves.csv").open() as stream:
    for row in csv.DictReader(stream):
        series[row["method"], int(row["seed"])].append(row)
methods = ["official", "B"]
seeds = summary["seeds"]
assert set(series) == {(m, s) for m in methods for s in seeds}
points, episodes = [], []
for method in methods:
    for seed in seeds:
        directory = root / "train" / f"s{seed}_{method}"
        checkpoints = json.loads((directory / "checkpoints.json").read_text())["points"]
        group = series[method, seed]
        assert len(checkpoints) == len(group) == 11
        for idx, (row, cp) in enumerate(zip(group, checkpoints)):
            ev = json.loads((directory / f"evaluation_{idx:02d}.json").read_text())
            clips = ev["episodes"]
            assert len(clips) == len({e["motion_id"] for e in clips}) == 163
            complete = sum(int(e["complete"]) for e in clips)
            minutes, pct, ret = map(float, (row["minutes"], row["completion_pct"], row["norm_return"]))
            assert cp["sim_steps"] == int(row["sim_steps"])
            assert isclose(cp["elapsed_s"] / 60, minutes, rel_tol=1e-12)
            assert complete == int(row["completed"]) and isclose(100 * complete / len(clips), pct, abs_tol=1e-12)
            assert ret == ev["norm_return"]
            points.append([method, seed, idx, minutes, cp["sim_steps"], cp["sim_steps"]/1e6, complete, len(clips), pct, ret, cp["iteration"], cp["elapsed_s"]])
            for e in clips:
                episodes.append([method, seed, idx, e["motion_id"], int(e["complete"]), ev["per_clip"][e["motion_id"]], e["valid_s"], e["planned_s"], e["termination_reason"]])
thresholds = [[t["method"], t["seed"], t["min_clips"], int(t["confirmed"]), t["minutes"], t["sim_steps"], t["last_observed_minutes"]] for t in summary["thresholds"]]
Path(__file__).with_name("data.json").write_text(json.dumps(dict(points=points, episodes=episodes, thresholds=thresholds, methods=methods, seeds=seeds), allow_nan=False))
print(len(points), len(episodes), len(thresholds))
