"""Run several experiment configs (cross-validation on the development folds), a few at a time, then
print the comparison table of their run group.

    python scripts/run_sweep.py configs/sweep_tcga/r1_*.yaml --parallel 3

Each config runs scripts/train_cv.py in its own process (the GPU has room for several of these small
models). Output of each run: logs/sweep/<config name>.log; a failed run does not stop the others.
Afterwards: scripts/compare_runs.py <run_group of the configs>.
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--parallel", type=int, default=3)
    args = ap.parse_args()
    configs = sorted({Path(p) for pattern in args.configs for p in glob.glob(pattern)})
    if not configs:
        sys.exit("no config matched")
    logdir = ROOT / "logs" / "sweep"
    logdir.mkdir(parents=True, exist_ok=True)
    groups = {yaml.safe_load(c.read_text(encoding="utf-8")).get("run_group", "") for c in configs}

    waiting, running, failed = list(configs), [], []
    while waiting or running:
        while waiting and len(running) < args.parallel:
            cfg = waiting.pop(0)
            log = open(logdir / f"{cfg.stem}.log", "w", encoding="utf-8")
            proc = subprocess.Popen([sys.executable, "scripts/train_cv.py", "--config", str(cfg), "--no-window"],
                                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            running.append((cfg, proc, log, time.time()))
            print(f"{datetime.now():%H:%M:%S}  start {cfg.stem}", flush=True)
        time.sleep(10)
        for item in list(running):
            cfg, proc, log, start = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
                if proc.returncode:
                    failed.append(cfg.stem)
                print(f"{datetime.now():%H:%M:%S}  {status} {cfg.stem} ({(time.time() - start) / 60:.0f} min)",
                      flush=True)
    for group in sorted(groups):
        subprocess.call([sys.executable, "scripts/compare_runs.py", group], cwd=ROOT)
    if failed:
        sys.exit(f"failed: {', '.join(failed)} (see logs/sweep/)")


if __name__ == "__main__":
    main()
