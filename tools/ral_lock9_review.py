"""Audit the frozen-policy supplement against its predeclared cells and prior checkpoints."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics
import tarfile

from ral_cd_full_night import validate_evaluation
from ral_eight_hour import ROOT, atomic_json, digest, read
from ral_lock9 import SCENARIOS, SEEDS, SESSION, STATUS_HASHES
from ral_motion3h import CONFIG, expected
from ral_stress_eval import stress_values
from ral_weekend_results import records


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tar_json(path, member):
    with tarfile.open(path, "r:gz") as archive:
        raw = archive.extractfile(member).read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def review(machine, downloads):
    local = ROOT / "logs"
    prefix = f"{SESSION}_{machine}"
    directory = local / "ral_lock9" if machine == "3090" else downloads
    archive = directory / f"{prefix}_review.tar.gz"
    files = records(archive, prefix)
    plan, state = (json.loads(files[f"{name}.json"]) for name in ("plan", "status"))
    summary, _ = tar_json(archive, f"{prefix}/summary.json")
    base = read(CONFIG)
    profile = plan["machines"][machine]
    require(state["status"] == "completed" and state["machine"] == machine and
            state["finished_unix"] <= state["deadline_unix"], "Incomplete or late run")
    require(plan["seeds"] == SEEDS and profile["scenarios"] == SCENARIOS and
            profile == dict(base["machines"][machine], scenarios=SCENARIOS) and
            plan["new_training_runs"] == 0, "Supplement protocol differs")
    contract = state["contract"]
    inputs = ROOT / base["inputs"]
    require(digest(inputs / "manifest.json") == base["input_manifest_sha256"] ==
            contract["input_manifest_sha256"], "Input manifest differs")
    manifest = read(inputs / "manifest.json")
    motions = {p.name: digest(p) for p in (ROOT / "data/motions/z01_lafan_v2_clean").glob("*.npz")}
    require(motions == contract["motions"] and len(motions) == 163, "Motion library differs")
    source_models = {}
    for name, signature in STATUS_HASHES[machine].items():
        origin = local / "ral_motion3h" if machine == "3090" else downloads
        old, h = tar_json(origin / f"{name}_{machine}_review.tar.gz", f"{name}_{machine}/status.json")
        require(h == signature == contract["source_status_sha256"][name], "Frozen source differs")
        source_models.update(old["models"])
    parameters = ROOT / "release/ral/params.csv"
    require(digest(parameters) == contract["params_sha256"] and
            digest(ROOT / "tools/ral_lock9.py") == contract["script_sha256"], "Parameters or launcher differ")
    with parameters.open() as f:
        param_rows = list(csv.DictReader(f))
    predictions = {}
    denominators = {}
    for seed in SEEDS:
        split = inputs / f"s{seed}/split.json"
        require(digest(split) == manifest["parents"][str(seed)]["split_sha256"], "Split differs")
        groups = read(split)["splits"]
        held = set(groups["cal"]["session_ids"]) | set(groups["test"]["session_ids"])
        predictions[seed] = {Path(n).stem for n in motions if machine == "3090" or Path(n).stem.split("__seg")[0] in held}
        denominators[seed] = len(predictions[seed])
    clips = 163 if machine == "3090" else 63
    require(set(denominators.values()) == {clips}, "Unexpected scope")
    cells = {}
    episode_sets = {}
    initial = {}
    expected_settings = {s: {p: int(s != p + "_nominal") for p in ("armature", "damping", "frictionloss")} for s in SCENARIOS}
    for name, entry in state["evaluations"].items():
        seed, v, sc, repeat = (entry[k] for k in ("seed", "variant", "scenario", "evaluation_repeat"))
        key = (seed, v, sc, repeat)
        require(key not in cells and name == f"s{seed}_eval_{sc}_{v}_r{repeat}", "Duplicate or inconsistent cell")
        raw = files[entry["result"]]
        job = state["jobs"][name]
        require(job["status"] == "completed" and hashlib.sha256(raw).hexdigest() == entry["sha256"] ==
                job["hashes"]["evaluation.json"], "Changed episode file")
        e = json.loads(raw)
        model = source_models[str(seed)][v]
        h = model["checkpoint_sha256"]
        require(h == entry["checkpoint_sha256"] == state["models"][str(seed)][v]["checkpoint_sha256"] and
                model["weights"] == e["checkpoint_weights"] and (e["training_seed"], e["variant"], e["evaluation_repeat"]) ==
                (seed, v, repeat), "Checkpoint, seed or weight selection differs")
        validate_evaluation(e, sc, h, motions)
        rb = e["scenario_readback"]
        actual = rb["effective_parameters"]
        wanted = stress_values(param_rows, expected_settings[sc])
        require(expected_settings[sc] == e["scenario"]["identified_fraction"] and actual.keys() == wanted.keys() and
                all(math.isclose(actual[k], x, abs_tol=1e-8) for k, x in wanted.items()), "Plant readback differs")
        require(initial.setdefault(seed, rb["initial_state_sha256"]) == rb["initial_state_sha256"], "Unpaired start")
        eps = {ep["motion_id"] for ep in e["episodes"] if ep["complete"] and ep["motion_id"] in predictions[seed]}
        episode_sets[key] = eps
        cells[key] = len(eps)
        scope = entry["completion_by_scope"][profile["primary_scope"]]
        require((scope["complete"], scope["clips"]) == (len(eps), clips), "Scope count mismatch")
    require(set(cells) == set(expected(plan, machine)) and set(state["jobs"]) == set(state["evaluations"]), "Unbalanced design")
    variants = profile["variants"]
    target = "D_motion" if machine == "5080" else "C_response_h4"
    totals, diffs = {}, {}
    for v in variants:
        counts = {sc: sum(cells[s, v, sc, r] for s in SEEDS for r in (0, 1)) for sc in SCENARIOS}
        n = clips * len(SEEDS) * 2
        rates = [100 * sum(cells[s, v, sc, r] for sc in SCENARIOS for r in (0, 1)) / (6*clips) for s in SEEDS]
        avg, sd = statistics.mean(rates), statistics.stdev(rates)
        recorded = summary["completion_primary"][v]
        require(math.isclose(avg, recorded["mean_percent"]) and math.isclose(sd, recorded["sample_sd"]), "Summary differs")
        totals[v] = dict(success=sum(counts.values()), n=3*n, percent=avg, seed_sd_pp=sd,
                         condition_success=counts, n_per_condition=n)
        if v != target:
            differences = {s: sum(cells[s,target,sc,r]-cells[s,v,sc,r] for sc in SCENARIOS for r in (0,1)) for s in SEEDS}
            vals = [100*x/(6*clips) for x in differences.values()]
            mean, paired_sd = statistics.mean(vals), statistics.stdev(vals)
            require(abs(mean-summary["paired_effects"][v]["mean_pp"]) < 1e-9, "Paired contrast differs")
            wins = sum(len(episode_sets[s,target,sc,r] - episode_sets[s,v,sc,r]) for s in SEEDS for sc in SCENARIOS for r in (0,1))
            losses = sum(len(episode_sets[s,v,sc,r] - episode_sets[s,target,sc,r]) for s in SEEDS for sc in SCENARIOS for r in (0,1))
            interval = 2.776445105 * paired_sd / math.sqrt(len(SEEDS))
            diffs[v] = dict(mean_pp=mean, paired_sd_pp=paired_sd, exploratory_t95_pp=[mean-interval,mean+interval],
                            seed_net_success=differences, seed_effects_pp=dict(zip(SEEDS, vals)), paired_gains=wins, paired_losses=losses,
                            condition_net_success={sc:sum(cells[s,target,sc,r]-cells[s,v,sc,r] for s in SEEDS for r in (0,1)) for sc in SCENARIOS})
    zone = timezone(timedelta(hours=8))
    return dict(status=state["status"], source_sha256=digest(archive), seeds=SEEDS, completed_cells=len(cells),
                stage=plan["stage"], scope=profile["primary_scope"], scored_clips=clips, raw_episodes=len(cells)*163,
                finished_beijing=datetime.fromtimestamp(state["finished_unix"],zone).isoformat(timespec="seconds"),
                active_seconds=state["budget_used_seconds"], point_estimates=totals, target=target, paired=diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--out", type=Path, default=ROOT / "release/ral/lock9_01_frozen_policy_review_20261129.json")
    args = parser.parse_args()
    result = {m: review(m, args.downloads) for m in ("3090", "5080")}
    atomic_json(args.out, result)
    print(args.out)
