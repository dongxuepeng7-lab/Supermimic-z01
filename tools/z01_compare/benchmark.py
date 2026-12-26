"""5080 sequential timing and compact transfer; 3090 common scoring."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[2]
CFG_PATH = ROOT / "configs/ral/z01_supermimic_comparison_v1.json"
CFG = json.loads(CFG_PATH.read_text())
RESULTS = Path(os.environ.get("Z01_RESULTS", ROOT / "logs/z01_compare")).resolve()
METHODS = ("official", "B")


def digest(p):
    with p.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pairs(mode):
    seeds = [23000] if mode == "check" else CFG["training_seeds"]
    return [
        (seed, method)
        for i, seed in enumerate(seeds)
        for method in (METHODS if i % 2 == 0 else METHODS[::-1])
    ]


def trial_name(seed, method):
    return f"s{seed}_{method}"


def git_info(repo):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True
        ).stdout

    return dict(
        head=git("rev-parse", "HEAD").decode().strip(),
        tracked_diff_sha256=hashlib.sha256(
            git("diff", "HEAD", "--", "src", "pyproject.toml", "uv.lock")
        ).hexdigest(),
        lock_sha256=digest(repo / "uv.lock") if (repo / "uv.lock").exists() else None,
        source_sha256={
            str(p.relative_to(repo)): digest(p)
            for p in sorted((repo / "src").rglob("*.py"))
        },
    )


def run_trial(mode, seed, method, official, versions):
    root = RESULTS / mode / trial_name(seed, method)
    smoke = mode == "check"
    local_py = os.environ.get("Z01_B_PYTHON", str(ROOT / ".venv/bin/python"))
    official_py = os.environ.get(
        "Z01_OFFICIAL_PYTHON", str(official / ".venv/bin/python")
    )
    settings = dict(CFG["training"])
    n = 8 if smoke else settings["num_envs"]
    targets = list(CFG["comparison"]["checkpoint_transition_targets"])
    if smoke:
        targets = [0, 128] if method == "official" else [0, n * (64 + 5)]
        settings.update(
            iterations=2,
            num_envs=n,
            wm_batches=1,
            wm_batch=16,
            pi_batch=16,
            v_gcons_n=16,
            buffer_steps=80,
            log_every=1,
        )
    trial = dict(
        method=method,
        mode=mode,
        seed=seed,
        num_envs=n,
        targets=targets,
        config_sha256=digest(CFG_PATH),
        code=versions,
        requested_task=os.environ.get("Z01_TASK_ID"),
        registration_module=os.environ.get("Z01_REGISTER_MODULE"),
    )
    if (root / "complete.json").exists():
        if json.loads((root / "trial.json").read_text()) != trial:
            raise ValueError(f"Completed run has different inputs: {root}")
        print(f"Already completed {root.name}", flush=True)
        return
    if root.exists():
        root.rename(root.with_name(root.name + f".previous_{time.time_ns()}"))
    root.mkdir(parents=True)
    (root / "trial.json").write_text(json.dumps(trial, indent=2))
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(
            filter(
                None,
                [
                    str(ROOT / "src"),
                    str(official / "src"),
                    str(official),
                    env.get("PYTHONPATH", ""),
                ],
            )
        ),
        WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1",
    )
    if smoke:
        env["TORCH_COMPILE_DISABLE"] = "1"
    else:
        if env.get("TORCH_COMPILE_DISABLE") not in (None, "0"):
            raise ValueError("Formal comparison requires torch.compile enabled")
        for var in (
            "TORCHINDUCTOR_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "WARP_CACHE_PATH",
            "CUDA_CACHE_PATH",
        ):
            path = root / "cache" / var
            path.mkdir(parents=True)
            env[var] = str(path)
    if method == "official":
        cmd = [official_py, str(ROOT / "tools/z01_compare/official.py"), str(root)]
    else:
        i = CFG["inputs"]
        cmd = [
            local_py,
            "-m",
            "partymimic.train",
            "--experiment_group",
            "B",
            "--seed",
            str(seed),
            "--parameter_manifest",
            i["params"],
            "--response_manifest",
            i["response_manifest_for_local_B"],
            "--motion_dir",
            i["motion_dir"],
            "--log_dir",
            str(root / "local"),
            "--comparison_dir",
            str(root),
        ]
        for k, v in settings.items():
            if isinstance(v, bool):
                cmd.append(("--" if v else "--no-") + k)
            else:
                cmd.extend(["--" + k, str(v)])
        if smoke:
            cmd.append("--eager")
    print(f"Starting {mode} {root.name}; log: {root / 'console.log'}", flush=True)
    with (root / "console.log").open("w") as log:
        env["Z01_TRAIN_START"] = str(time.monotonic())
        result = subprocess.run(
            cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode:
        print((root / "console.log").read_text(errors="replace")[-3500:], flush=True)
        raise RuntimeError(f"Failed {root.name} ({result.returncode}); see console.log")
    points = json.loads((root / "checkpoints.json").read_text())["points"]
    if [p["target"] for p in points] != targets or any(
        p["sim_steps"] != t for p, t in zip(points, targets)
    ):
        raise ValueError("Checkpoint count/transition schedule mismatch")
    hashes = {p["file"]: digest(root / p["file"]) for p in points}
    (root / "complete.tmp").write_text(json.dumps(hashes, indent=2))
    (root / "complete.tmp").replace(root / "complete.json")
    if not smoke:
        shutil.rmtree(root / "cache")


def transfer(mode):
    base = RESULTS / mode
    out = RESULTS / f"z01_{mode}_5080.tar.gz"
    tmp = out.with_suffix(".partial")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tar:
        for seed, method in pairs(mode):
            run = base / trial_name(seed, method)
            if not run.exists():
                continue
            for p in sorted(run.rglob("*")):
                rel = p.relative_to(run)
                if (
                    p.is_file()
                    and ("cache" not in rel.parts)
                    and (
                        p.suffix in {".json", ".jsonl", ".csv", ".log"}
                        or (len(rel.parts) == 1 and p.match("policy_*.pt"))
                    )
                ):
                    tar.add(p, arcname=str(p.relative_to(RESULTS)), recursive=False)
    os.replace(tmp, out)
    out.with_suffix(".gz.sha256").write_text(f"{digest(out)}  {out.name}\n")
    print(f"Transfer: {out} and {out.name}.sha256", flush=True)


def evaluate(archive, mode):
    if not archive.is_file():
        raise FileNotFoundError(
            f"Copy the 5080 result archive to this path first: {archive}"
        )
    expected = archive.with_suffix(".gz.sha256").read_text().split()[0]
    if digest(archive) != expected:
        raise ValueError("Transfer digest mismatch")
    base = RESULTS / "received" / expected[:16]
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name)
            if (
                not member.isfile()
                or name.is_absolute()
                or ".." in name.parts
                or name.parts[0] != mode
            ):
                raise ValueError(f"Unexpected transfer entry: {name}")
            tar.extract(member, base, filter="data")
    jobs = []
    for seed, method in pairs(mode):
        root = base / mode / trial_name(seed, method)
        spec = json.loads((root / "trial.json").read_text())
        if not (root / "complete.json").exists():
            raise ValueError(
                f"The returned {mode} run {root.name} did not complete; inspect its 5080 console.log"
            )
        hashes = json.loads((root / "complete.json").read_text())
        if (spec["seed"], spec["method"], spec["mode"], spec["config_sha256"]) != (
            seed,
            method,
            mode,
            digest(CFG_PATH),
        ):
            raise ValueError(f"Inconsistent trial: {root}")
        points = json.loads((root / "checkpoints.json").read_text())["points"]
        targets = (
            CFG["comparison"]["checkpoint_transition_targets"]
            if mode == "train"
            else spec["targets"]
        )
        if [p["target"] for p in points] != targets or any(
            p["sim_steps"] != t for p, t in zip(points, targets)
        ):
            raise ValueError(f"Incomplete/mismatched evidence: {root}")
        for j, p in enumerate(points):
            ck = root / f"policy_{j:02d}.pt"
            if p["file"] != ck.name or digest(ck) != hashes[ck.name]:
                raise ValueError(f"Policy digest mismatch: {ck}")
            out = root / f"evaluation_{j:02d}.json"
            if not out.exists():
                jobs.append(dict(ckpt=str(ck), out=str(out)))
    jobfile = base / "score_queue.json"
    jobfile.write_text(json.dumps(jobs))
    opts = CFG["inputs"]
    if jobs:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "partymimic.evaluate",
                "--comparison_list",
                str(jobfile),
                "--run_dir",
                str(base),
                "--plant",
                "identified",
                "--motion_dir",
                opts["motion_dir"],
                "--parameter_manifest",
                opts["params"],
            ],
            check=True,
            cwd=ROOT,
        )
    from report import make_report

    make_report(base, mode, pairs(mode), CFG)
    print(f"Results: {base / 'summary.json'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "train", "pack", "eval"])
    p.add_argument("path", nargs="?")
    p.add_argument("--mode", choices=["check", "train"], default="train")
    a = p.parse_args()
    os.chdir(ROOT)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.action == "pack":
        with (RESULTS / a.mode / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            transfer(a.mode)
        return
    if a.action == "eval":
        evaluate(Path(a.path).resolve(), a.mode)
        return
    official = Path(a.path).resolve()
    if not (official / "src/supermimic/scripts/train.py").is_file():
        raise ValueError(f"Expected the official SuperMimic repository: {official}")
    (RESULTS / a.action).mkdir(exist_ok=True)
    with (RESULTS / a.action / "queue.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        versions = dict(
            official=git_info(official), local_src=git_info(ROOT)["source_sha256"]
        )
        versions["benchmark_scripts"] = {
            p.name: digest(p) for p in sorted((ROOT / "tools/z01_compare").glob("*.py"))
        }
        versions["gpu_inventory"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=uuid,name,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        if (official.parent / "mjlab_research/src/mjlab").exists():
            versions["mjlab"] = git_info(official.parent / "mjlab_research")
        try:
            for seed, method in pairs(a.action):
                run_trial(a.action, seed, method, official, versions)
        finally:
            transfer(a.action)


if __name__ == "__main__":
    main()
