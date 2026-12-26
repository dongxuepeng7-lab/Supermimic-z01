"""Synchronized, atomic policy snapshots for the cross-framework timing experiment."""

import json
import os
import time
from pathlib import Path

import torch


class ComparisonClock:
    def __init__(self, run_dir):
        self.root = Path(run_dir)
        self.spec = json.loads((self.root / "trial.json").read_text())
        self.start = float(os.environ["Z01_TRAIN_START"])
        self.next = 0
        self.events = {}
        self.points = []

    def elapsed(self):
        return time.monotonic() - self.start

    def mark(self, name):
        torch.cuda.synchronize()
        self.events[name] = self.elapsed()

    def checkpoint(self, steps, iteration, writer):
        targets = self.spec["targets"]
        if self.next >= len(targets) or steps < targets[self.next]:
            return
        torch.cuda.synchronize()
        path = self.root / f"policy_{self.next:02d}.pt"
        tmp = path.with_suffix(".tmp")
        writer(tmp)
        os.replace(tmp, path)
        self.points.append(
            dict(
                target=targets[self.next],
                sim_steps=steps,
                iteration=iteration,
                elapsed_s=self.elapsed(),
                file=path.name,
            )
        )
        self.next += 1
        evidence = dict(
            points=self.points,
            events=self.events,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        )
        tmp = self.root / "checkpoints.tmp"
        tmp.write_text(json.dumps(evidence, indent=2))
        os.replace(tmp, self.root / "checkpoints.json")
        print(
            f"Checkpoint {self.next}/{len(targets)} at {steps} transitions", flush=True
        )
