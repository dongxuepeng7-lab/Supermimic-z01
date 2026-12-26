"""Recompute paired completion from the two returned campaigns, separately by device."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import tarfile

from ral_cd_full_night import validate_evaluation
from ral_eight_hour import ROOT, atomic_json, digest, read
from ral_motion3h import CONFIG, expected

SESSIONS = {"motion3h01": [501, 505], "weekend01": [509, 513, 517]}


def records(archive, prefix):
    if digest(archive) != Path(str(archive) + ".sha256").read_text().split()[0]:
        raise ValueError(f"回传包校验失败 {archive}")
    files = {}
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name.startswith(prefix + "/") and member.isfile():
                name = member.name[len(prefix) + 1:]
                if name in ("status.json", "plan.json") or name.endswith("/evaluation.json"):
                    if name in files:
                        raise ValueError(f"重复记录 {name}")
                    files[name] = stream.extractfile(member).read()
    return files


def audit(archive, session, machine, pilot):
    files = records(archive, f"{session}_{machine}")
    state = json.loads(files["status.json"])
    plan = json.loads(files["plan.json"])
    if state["status"] != "completed" or state["machine"] != machine or plan["seeds"] != SESSIONS[session]:
        raise ValueError(f"{session} {machine} 缺少完整配对结果，不能锁定五种子汇总")
    for key in ("training", "selector", "pairs", "horizons", "scout_scenarios", "training_overrides",
                "C_response_weight", "machines", "input_manifest_sha256"):
        if plan[key] != pilot[key]:
            raise ValueError(f"两个阶段的 {key} 不一致")
    profile = plan["machines"][machine]
    metrics = {}
    available = set()
    for seed in plan["seeds"]:
        split = ROOT / plan["inputs"] / f"s{seed}/split.json"
        manifest = read(ROOT / plan["inputs"] / "manifest.json")
        if digest(split) != manifest["parents"][str(seed)]["split_sha256"]:
            raise ValueError("动作划分已改变")
        groups = read(split)["splits"]
        holdout = set(groups["cal"]["session_ids"]) | set(groups["test"]["session_ids"])
        values = {v: [] for v in profile["variants"]}
        for key, entry in state["evaluations"].items():
            if entry["seed"] != seed:
                continue
            variant, scenario, repeat = (entry[k] for k in ("variant", "scenario", "evaluation_repeat"))
            cell = (seed, variant, scenario, repeat)
            if cell in available:
                raise ValueError(f"重复评估 {cell}")
            available.add(cell)
            raw = files[entry["result"]]
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"逐动作评估已改变 {key}")
            result = json.loads(raw)
            if (result["training_seed"], result["variant"], result["evaluation_repeat"]) != (seed, variant, repeat):
                raise ValueError(f"模型归属不一致 {key}")
            validate_evaluation(result, scenario, state["models"][str(seed)][variant]["checkpoint_sha256"],
                                state["contract"]["motions"])
            episodes = [e for e in result["episodes"]
                        if machine == "3090" or e["motion_id"].split("__seg")[0] in holdout]
            score = entry["completion_by_scope"][profile["primary_scope"]]
            successes = sum(int(e["complete"]) for e in episodes)
            if (len(episodes), successes) != (score["clips"], score["complete"]):
                raise ValueError(f"分子或分母不一致 {key}")
            values[variant].append(100 * successes / len(episodes))
        metrics[seed] = {v: statistics.mean(vals) for v, vals in values.items()}
    if available != set(expected(plan, machine)):
        raise ValueError("有缺失或额外的评估组合")
    return metrics


def aggregate(rows, target):
    def stats(values):
        return {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    variants = list(next(iter(rows.values())))
    return {"seeds": list(rows), "completion_per_seed_percent": rows,
            "completion_percent": {v: stats([r[v] for r in rows.values()]) for v in variants},
            "target_minus_control_pp": {v: stats([r[target] - r[v] for r in rows.values()])
                                        for v in variants if v != target}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--out", type=Path, default=ROOT / "release/ral/weekend01_five_seed_results.json")
    args = parser.parse_args()
    pilot = read(CONFIG)
    output = {}
    for machine in ("3090", "5080"):
        blocks = {}
        for session in SESSIONS:
            folder = ROOT / "logs/ral_motion3h" if machine == "3090" else args.downloads
            archive = folder / f"{session}_{machine}_review.tar.gz"
            if not archive.is_file() or not Path(str(archive) + ".sha256").is_file():
                raise SystemExit(f"等待回传包及校验文件 {archive}")
            blocks[session] = audit(archive, session, machine, pilot)
        target = "C_response_h4" if machine == "3090" else "D_motion"
        combined = blocks["motion3h01"] | blocks["weekend01"]
        output[machine] = {k: aggregate(rows, target) for k, rows in (blocks | {"all_five": combined}).items()}
    atomic_json(args.out, output)
    print(args.out)


if __name__ == "__main__":
    main()
