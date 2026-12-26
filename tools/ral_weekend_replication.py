"""Run the three remaining motion3h seed blocks on the machine's existing checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SESSION = "weekend01"
SEEDS = [509, 513, 517]
HOURS = 5
FROZEN_PILOT = "13f2dc67ef57e62a8a07316e73f6380900ea60daab4d314dedea3d19959be4d2"


def find_root(explicit):
    candidates = [explicit] if explicit else [
        Path.cwd(), Path(__file__).resolve().parents[1],
        *(Path.home() / name / "Supermimic-z01" for name in ("Projects", "project", "projects")),
        Path.home() / "Supermimic-z01",
    ]
    for path in candidates:
        if (path / "pyproject.toml").is_file() and (path / "tools/ral_motion3h.py").is_file():
            return path.resolve()
    raise SystemExit("找不到上一轮已运行的仓库，请加 --repo /实际仓库路径/Supermimic-z01")


def remote_files(source_state, cfg):
    """Resolve exactly the same reviewed job families as in the first two seeds."""
    pins = {}
    for seed in SEEDS:
        labels = f"s{seed}_labels"
        names = [f"s{seed}_parent", labels]
        for horizon in cfg["horizons"]:
            names.append(f"s{seed}_train_C_fixed{horizon}")
            names.extend(f"s{seed}_eval_{scenario}_C_fixed{horizon}" for scenario in cfg["scout_scenarios"])
        for name in names:
            job = source_state["jobs"][name]
            if job["status"] != "completed" or not job["hashes"]:
                raise ValueError("原始任务未完成 " + name)
            directory = Path(job["result"])
            if directory.suffix == ".json":
                directory = directory.parent
            for filename, signature in job["hashes"].items():
                if name != labels or filename in ("manifest.json", "fit.npz"):
                    pins[str(directory / filename)] = signature
    return pins


def preflight(pilot, args, plan):
    from ral_eight_hour import ROOT, digest, read

    hashes = {name: digest(ROOT / name) for name in pilot.ADDITIONS}
    if hashlib.sha256("".join(hashes.values()).encode()).hexdigest() != FROZEN_PILOT:
        raise ValueError("三小时实验已冻结的代码或配置发生改变")
    for name, signature in plan["required_existing_files_sha256"].items():
        if digest(ROOT / name) != signature:
            raise ValueError("基础文件发生改变 " + name)
    manifest = read(args.inbox / "manifest.json")
    if digest(args.inbox / "manifest.json") != plan["input_manifest_sha256"]:
        raise ValueError("父模型清单与原实验不同")
    for seed in SEEDS:
        entry = manifest["parents"][str(seed)]
        for field in ("parent", "split"):
            if digest(args.inbox / entry[field]) != entry[field + "_sha256"]:
                raise ValueError(f"种子 {seed} 输入与原实验不同 {field}")
    contract = pilot.BASE_CONTRACT(args.params, args.motions)
    if any(manifest["source_contract"][key] != value for key, value in contract.items()):
        raise ValueError("代码、动作、参数或软件版本与训练父模型时不同")
    if args.machine == "5080":
        status = args.source / "status.json"
        if not status.is_file() or digest(status) != plan["source_5080"]["status_sha256"]:
            raise ValueError("请保留原始 d9_01_5080 的完整目录，可用 --source 指定实际路径")
        state = read(status)
        if any(state["contract"][key] != value for key, value in contract.items()):
            raise ValueError("原 5080 实验与当前运行环境不同")
        pins = remote_files(state, plan)
        for name, signature in pins.items():
            if not (args.source / name).is_file() or digest(args.source / name) != signature:
                raise ValueError("原始 5080 模型、评估或 fit 数据缺失或已更改 " + str(args.source / name))
        plan["source_5080"]["files"] = pins
    else:
        plan["source_5080"]["files"] = {}
    import torch
    if not torch.cuda.is_available() or args.machine not in torch.cuda.get_device_name():
        raise ValueError("GPU 与指定的机器不符")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", required=True, choices=("5080", "3090"))
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--continue-session", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("launch", "status", "check-inputs"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    root = find_root(args.repo)
    args.out = root / "logs/ral_motion3h" / f"{SESSION}_{args.machine}"
    status = args.out / "status.json"
    state = json.loads(status.read_text()) if status.is_file() else {}
    if args.status:
        print(json.dumps({"status": state.get("status", "尚未产生状态文件"), "current": state.get("current"),
                          "active_minutes": round(state.get("budget_used_seconds", 0) / 60, 1),
                          "evaluations": len(state.get("evaluations", {})),
                          "expected": 36 if args.machine == "3090" else 126,
                          "reason": state.get("reason"), "review_package_error": state.get("review_package_error")},
                         ensure_ascii=False, indent=2))
        return
    script = Path(__file__).resolve()
    python = root / ".venv/bin/python"
    if not python.is_file():
        parser.error("仓库缺少上一轮使用的 .venv")
    if Path(sys.prefix).resolve() != python.parent.parent.resolve():
        os.execv(str(python), [str(python), "-u", str(script), *sys.argv[1:]])
    os.chdir(root)
    sys.path.insert(0, str(root / "tools"))
    import ral_motion3h as pilot
    from ral_eight_hour import atomic_json, digest, read
    started = time.monotonic()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    plan = read(pilot.CONFIG)
    plan.update(stage="motion_conditioned_windows_remaining_three", hours=HOURS, seeds=SEEDS)
    plan["decision_rules"].update(
        budget="Five hours cumulative including evaluation and shutdown reserve, stop at complete matrix.",
        D="Report all four fixed policies, shuffled windows and parent. Use the pilot's same contrast and mixed-window criterion. Report original two, new three and combined five seeds separately.",
    )
    args.params = root / "release/ral/params.csv"
    args.motions = root / "data/motions/z01_lafan_v2_clean"
    args.inbox = root / plan["inputs"]
    args.source = (args.source or root / plan["source_5080"]["default"]).resolve()
    args.after = None
    args.session = SESSION
    preflight(pilot, args, plan)
    if args.check_inputs:
        print(f"输入验证通过，种子 {SEEDS}，预计 {len(pilot.expected(plan, args.machine))} 项评估")
        return
    if state and (not args.continue_session or state["status"] == "completed"):
        parser.error("会话已有记录。请查看 --status，中断后可加 --continue-session 续跑剩余预算")
    if args.launch:
        console = root / "logs" / f"{SESSION}_{args.machine}_console.log"
        console.parent.mkdir(parents=True, exist_ok=True)
        cmd = [str(python), "-u", str(script), "--machine", args.machine, "--repo", str(root),
               "--source", str(args.source)]
        if args.continue_session:
            cmd.append("--continue-session")
        with console.open("ab" if args.continue_session else "xb") as stream:
            proc = subprocess.Popen(cmd, cwd=root, stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        print(f"后台进程 {proc.pid}，日志 {console}", flush=True)
        return

    def contract(params, motions):
        return dict(pilot.BASE_CONTRACT(params, motions),
                    motion3h_files={n: digest(root / n) for n in pilot.ADDITIONS},
                    extension_sha256=digest(script), input_manifest_sha256=digest(args.inbox / "manifest.json"),
                    source_status_sha256=digest(args.source / "status.json") if args.machine == "5080" else None)

    def summarize(queue):
        result = pilot.aggregate(plan, args.machine, queue.state)
        result["budget_hours"] = HOURS
        atomic_json(args.out / "summary.json", result)
        return result

    lock_id = hashlib.sha256(os.environ["CUDA_VISIBLE_DEVICES"].encode()).hexdigest()[:12]
    # Reuse the archived training and evaluation functions, including all pairing assertions.
    # Their workers continue reading the exact same scientific configuration as the pilot.
    pilot.base.contract = contract
    pilot.summarize = summarize
    with pilot.base.gpu_lock(root / "logs/ral_8h" / f".gpu_{lock_id}.lock") as fd:
        queue = pilot.Queue(args, plan, fd, started)
        try:
            pilot.work(queue)
        except pilot.nine.BudgetFinished:
            queue.state.update(status="budget_exhausted", reason="五小时预算进入收尾，未完成项记为缺失")
        except BaseException as exc:
            queue.state.update(status="stopped", reason=str(exc))
            raise
        finally:
            queue.state["finished_unix"] = time.time()
            queue.save()
            summarize(queue)
            try:
                pilot.base.review_package(queue)
            except Exception as exc:
                queue.state["review_package_error"] = str(exc)
                queue.save()
                raise
    print("队列结束", queue.state["status"], flush=True)


if __name__ == "__main__":
    main()
