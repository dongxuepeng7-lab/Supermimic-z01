"""Evaluate the locked five-seed C/D policies under three one-parameter plant changes."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SESSION = "lock9_01"
SEEDS = [501, 505, 509, 513, 517]
SCENARIOS = ["armature_nominal", "damping_nominal", "frictionloss_nominal"]
LOCK_TIME = datetime(2026, 11, 29, 10, tzinfo=timezone(timedelta(hours=8))).timestamp()
STATUS_HASHES = {
    "3090": {"motion3h01": "3fda8ef0d9d9a5a345b5efefabc9d86a95364c2aebfa85c3b714d4a58d5284ab",
             "weekend01": "4b4dad7cb3e17720390e686b614cea74f2a43cd37b5c0a21b22c4e047bff5ebb"},
    "5080": {"motion3h01": "dcc7adda4340c7dc3534a53c99e2569fc856abdfbad15d4aa11e5d49fbb5d4a6",
             "weekend01": "28200fc49caf317ed837cbbddc04603da8fe56fb1736c99e3a6eeb615e719070"},
}


def find_root(explicit):
    choices = [explicit.expanduser()] if explicit else [
        Path.cwd(), Path(__file__).resolve().parents[1],
        *(Path.home() / n / "Supermimic-z01" for n in ("Projects", "project", "projects")),
        Path.home() / "Supermimic-z01",
    ]
    for root in choices:
        if (root / "tools/ral_motion3h.py").is_file() and (root / "pyproject.toml").is_file():
            return root.resolve()
    raise SystemExit("请用 --repo 指定完成 motion3h01 和 weekend01 的仓库")


def verified_models(pilot, root, args, plan):
    from ral_eight_hour import read, digest

    current = pilot.BASE_CONTRACT(args.params, args.motions)
    current["motion3h_files"] = {n: digest(root / n) for n in pilot.ADDITIONS}
    current["input_manifest_sha256"] = digest(args.inbox / "manifest.json")
    if current["input_manifest_sha256"] != plan["input_manifest_sha256"]:
        raise ValueError("动作会话划分清单已变")
    manifest = read(args.inbox / "manifest.json")
    models, ledger_hashes = {}, {}
    sessions = {}
    if args.machine == "5080":
        if digest(args.d9 / "status.json") != plan["source_5080"]["status_sha256"]:
            raise ValueError("原始 d9_01_5080 目录不匹配。可加 --d9 指定其实际位置")
        sessions[args.d9] = read(args.d9 / "status.json")
    for session, expected_hash in STATUS_HASHES[args.machine].items():
        directory = root / "logs/ral_motion3h" / f"{session}_{args.machine}"
        if digest(directory / "status.json") != expected_hash:
            raise ValueError("原始运行记录与已审核包不符 " + str(directory))
        state = read(directory / "status.json")
        sessions[directory] = state
        if any(state["contract"][k] != v for k, v in current.items()):
            raise ValueError("动作、代码、仿真资产、划分或运行版本有变化")
        for seed, group in state["models"].items():
            if seed in models or set(group) != set(plan["machines"][args.machine]["variants"]):
                raise ValueError("模型清单不匹配 " + seed)
            if digest(args.inbox / f"s{seed}/split.json") != manifest["parents"][seed]["split_sha256"]:
                raise ValueError("种子划分已变 " + seed)
            models[seed] = {}
            for variant, model in group.items():
                origin = directory if model["origin"] == "campaign" else args.d9
                run = origin / model["run"]
                models[seed][variant] = dict(model, origin="source", run=str(run))
    for directory, state in sessions.items():
        for job in state["jobs"].values():
            if job["status"] != "completed":
                continue
            base = directory / job["result"]
            for name, signature in job["hashes"].items():
                if Path(name).name == "args.json":
                    ledger_hashes[base / name] = signature
    if {int(s) for s in models} != set(SEEDS):
        raise ValueError("训练种子不完整")
    for group in models.values():
        for model in group.values():
            run = Path(model["run"])
            if digest(run / model["checkpoint"]) != model["checkpoint_sha256"]:
                raise ValueError("原始权重校验失败 " + str(run))
            if digest(run / "args.json") != ledger_hashes[run / "args.json"]:
                raise ValueError("策略参数校验失败 " + str(run))
            model["args_sha256"] = ledger_hashes[run / "args.json"]
    return models


def summarize(queue):
    import ral_motion3h as pilot
    from ral_eight_hour import atomic_json

    result = pilot.aggregate(queue.plan, queue.a.machine, queue.state)
    result = {k: result[k] for k in ("status", "machine", "primary_scope", "matrix",
                                     "completion_primary", "completion_per_seed", "paired_effects")}
    result.update(budget_hours=9, separate_supplement=True, new_training_runs=0,
                  scenarios=SCENARIOS, response_test_accessed=False,
                  deadline_unix=queue.state.get("deadline_unix"))
    atomic_json(queue.a.out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", choices=["3090", "5080"], required=True)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--d9", type=Path)
    parser.add_argument("--resume", dest="continue_session", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("launch", "status", "check-inputs"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    root = find_root(args.repo)
    args.out = root / "logs/ral_lock9" / f"{SESSION}_{args.machine}"
    status = args.out / "status.json"
    state = json.loads(status.read_text()) if status.is_file() else {}
    if args.status:
        print(json.dumps(dict(status=state.get("status", "尚未启动"), current=state.get("current"),
                              evaluations=len(state.get("evaluations", {})),
                              expected=90 if args.machine == "3090" else 210,
                              reason=state.get("reason"), package_error=state.get("review_package_error")),
                         ensure_ascii=False, indent=2))
        return
    script = Path(__file__).resolve()
    python = root / ".venv/bin/python"
    if Path(sys.prefix).resolve() != python.parent.parent.resolve():
        os.execv(str(python), [str(python), "-u", str(script), *sys.argv[1:]])
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.chdir(root)
    sys.path.insert(0, str(root / "tools"))
    import torch
    import ral_motion3h as pilot
    from ral_eight_hour import read, digest
    if not torch.cuda.is_available() or args.machine not in torch.cuda.get_device_name():
        parser.error("实际 GPU 与指定机器不符")
    plan = read(pilot.CONFIG)
    plan.update(stage="lock9_frozen_parameter_sensitivity", hours=9, seeds=SEEDS,
                decision_rules={"contrast": "Five paired seeds. Equal-weight mean across the three single-parameter changes and both repeats. Report all controls; separate from prior primary results."},
                new_training_runs=0, data_lock_beijing="2026-11-29 10:00")
    for profile in plan["machines"].values():
        profile["scenarios"] = SCENARIOS
    args.params = root / "release/ral/params.csv"
    args.motions = root / "data/motions/z01_lafan_v2_clean"
    args.inbox = root / plan["inputs"]
    args.d9 = (args.d9 or root / plan["source_5080"]["default"]).resolve()
    args.source = root
    args.session = SESSION
    args.after = None
    models = verified_models(pilot, root, args, plan)
    if args.check_inputs:
        print(f"{args.machine} 输入验证通过，{len(models)} 个种子")
        return
    if time.time() >= LOCK_TIME - plan["shutdown_reserve_seconds"]:
        parser.error("已到本轮锁数收尾时间，请使用 --status 查看本轮记录")
    if state and (not args.continue_session or state["status"] == "completed"):
        parser.error("已有本轮记录。用 --status 查看，中断时可在截止前用 --resume 续跑")
    if args.launch:
        console = root / "logs" / f"{SESSION}_{args.machine}_console.log"
        command = [str(python), "-u", str(script), "--machine", args.machine, "--repo", str(root),
                   "--d9", str(args.d9)]
        if args.continue_session:
            command.append("--resume")
        with console.open("ab" if args.continue_session else "xb") as log:
            child = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        print(f"进程 {child.pid}，日志 {console}")
        return

    def contract(params, motions):
        return dict(pilot.BASE_CONTRACT(params, motions), script_sha256=digest(script),
                    pilot_files={n: digest(root / n) for n in pilot.ADDITIONS},
                    input_manifest_sha256=digest(args.inbox / "manifest.json"),
                    source_status_sha256=STATUS_HASHES[args.machine])

    pilot.base.contract = contract
    pilot.summarize = summarize
    lock = hashlib.sha256(os.environ["CUDA_VISIBLE_DEVICES"].encode()).hexdigest()[:12]
    with pilot.base.gpu_lock(root / "logs/ral_8h" / f".gpu_{lock}.lock") as fd:
        q = pilot.nine.Queue(args, plan, fd, time.monotonic())
        deadline = min(LOCK_TIME, q.state["started_unix"] + 9 * 3600)
        q.total_seconds = min(q.total_seconds, q.used() + deadline - time.time())
        q.state.update(models=models, deadline_unix=deadline)
        q.save()
        variants = plan["machines"][args.machine]["variants"]
        try:
            for i, seed in enumerate(SEEDS):
                for repeat in (0, 1):
                    for scenario in SCENARIOS:
                        shift = (i + repeat) % len(variants)
                        for variant in variants[shift:] + variants[:shift]:
                            model = models[str(seed)][variant]
                            if digest(Path(model["run"]) / "args.json") != model["args_sha256"]:
                                raise ValueError("运行中策略参数发生变化")
                            pilot.evaluate(q, seed, variant, scenario, repeat)
            if summarize(q)["matrix"]["missing"]:
                raise ValueError("评估矩阵不完整")
            q.state.update(status="completed", current=None)
        except pilot.nine.BudgetFinished:
            q.state.update(status="budget_exhausted", reason="已到收尾时间，按实际配对数量报告")
        except BaseException as exc:
            q.state.update(status="stopped", reason=str(exc))
            raise
        finally:
            q.state["finished_unix"] = time.time()
            q.save()
            summarize(q)
            try:
                pilot.base.review_package(q)
            except Exception as exc:
                q.state["review_package_error"] = str(exc)
                q.save()
                raise


if __name__ == "__main__":
    main()
