"""Audit C calibration outputs, D selector assignments, and paired completion on returned records."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics as st
import tarfile

import ral_weekend_results as scores
from ral_eight_hour import atomic_json, digest, read, ROOT


def archive_details(path, session, machine, plan):
    # Verify both the sidecar and every primary episode via the shared scoring implementation.
    rows = scores.audit(path, session, machine, plan)
    prefix = f"{session}_{machine}/"
    targets = {}
    with tarfile.open(path, "r|gz") as tar:
        for item in tar:
            if item.name.startswith(prefix) and item.isfile():
                name = item.name[len(prefix):]
                if name == "status.json" or name.endswith(("/responses.json", "/selector.json", "/evaluation.json")):
                    targets[name] = tar.extractfile(item).read()
    state = json.loads(targets["status.json"])

    def job_json(key, filename=None):
        job = state["jobs"][key]
        name = job["result"] + ("/" + filename if filename else "")
        raw = targets[name]
        if hashlib.sha256(raw).hexdigest() != job["hashes"][Path(name).name]:
            raise ValueError("结果文件哈希不匹配 " + name)
        return json.loads(raw)

    details = {}
    for s, metrics in rows.items():
        seed = str(s)
        split = read(ROOT / plan["inputs"] / f"s{s}/split.json")["splits"]
        hold = set(split["cal"]["session_ids"]) | set(split["test"]["session_ids"])
        controls = plan["machines"][machine]
        totals = defaultdict(Counter)
        outcomes = {}
        for e in state["evaluations"].values():
            if e["seed"] != s:
                continue
            rr = json.loads(targets[e["result"]])
            selected = {ep["motion_id"]: int(ep["complete"]) for ep in rr["episodes"]
                        if machine == "3090" or ep["motion_id"].split("__seg")[0] in hold}
            if len(selected) != (163 if machine == "3090" else 63):
                raise ValueError("评估片段数量有误")
            v, sc, repeat = e["variant"], e["scenario"], e["evaluation_repeat"]
            totals[v][sc] += sum(selected.values())
            outcomes[v,sc,repeat] = selected
        d = {"completion_percent": metrics, "counts_per_variant_scenario": dict(totals)}
        if machine == "3090":
            values = {}
            for v in ("C_no_response", "C_response_h4"):
                entry = job_json(f"s{s}_{v}_cal_response")
                if entry != state["response_results"][f"{s}_{v}"] or entry["split"] != "cal":
                    raise ValueError("校准响应记录与原文件不一致")
                if entry["checkpoint_sha256"] != state["models"][seed][v]["checkpoint_sha256"]:
                    raise ValueError("响应模型来源不同")
                values[v] = entry["means"]
            d["response_relative_reduction_percent"] = {
                f"h{h}": 100*(1-values["C_response_h4"][f"response_rmse{h}"]/values["C_no_response"][f"response_rmse{h}"])
                for h in (4,8,32)}
        else:
            selector = job_json(f"s{s}_selector", "selector.json")
            if selector != state["selectors"][seed] or not state["pairing"][seed]["per_update_shuffle_histogram_identical"]:
                raise ValueError("窗口分配或打乱配对有误")
            d["actor_fit_histogram"] = selector["actor_fit_histogram"]
            d["fit_clip_horizons"] = dict(Counter(selector["fit_motion_choices"].values()))
            best = routed = 0
            for motion in next(iter(outcomes.values())):
                counts = {h: sum(outcomes[f"C_fixed{h}",sc,r][motion] for sc in controls["scenarios"] for r in controls["repeats"])
                          for h in plan["horizons"]}
                best += max(counts.values())
                routed += counts[selector["reference_feature_choices"][motion]]
            d.update(retrospective_best_fixed_by_motion=best, selectable_frozen_policy_routing=routed)
        details[seed] = d
    return details, {"archive_sha256": digest(path), "ledger_sha256": hashlib.sha256(targets["status.json"]).hexdigest(),
                     "jobs": len(state["jobs"]), "evaluations": len(state["evaluations"]),
                     "active_seconds": state["budget_used_seconds"], "status": state["status"]}


def main():
    plan = read(scores.CONFIG)
    output = {}
    for machine in ("5080", "3090"):
        seeds, files = {}, {}
        for session in scores.SESSIONS:
            directory = Path.home() / "Downloads" if machine == "5080" else ROOT / "logs/ral_motion3h"
            data, files[session] = archive_details(directory / f"{session}_{machine}_review.tar.gz", session, machine, plan)
            seeds.update(data)
        totals = defaultdict(Counter)
        for d in seeds.values():
            for v, sc in d["counts_per_variant_scenario"].items():
                totals[v].update(sc)
        target = "D_motion" if machine == "5080" else "C_response_h4"
        effects = {}
        for control in totals.keys() - {target}:
            dif = [d["completion_percent"][target] - d["completion_percent"][control] for d in seeds.values()]
            mean, sd = st.mean(dif), st.stdev(dif)
            half = 2.776445105 * sd / len(dif)**0.5
            effects[control] = dict(mean_pp=mean, paired_sd_pp=sd, exploratory_t95_pp=[mean-half, mean+half],
                                    wins=sum(x>1e-10 for x in dif), ties=sum(abs(x)<=1e-10 for x in dif),
                                    losses=sum(x < -1e-10 for x in dif))
        output[machine] = dict(seeds=seeds, archives=files, successes_per_variant_scenario=dict(totals), effects=effects)
    target = ROOT / "release/ral/weekend01_five_seed_diagnostics.json"
    atomic_json(target, output)
    print(target)


if __name__ == "__main__":
    main()
