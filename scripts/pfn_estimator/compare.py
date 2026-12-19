"""Run one synchronous GPU worker. On a shared local disk, workers claim disjoint fits."""

import argparse
import fcntl
import subprocess
import sys
import time
from pathlib import Path

from .run import SEEDS, VARIANTS


def ordered_jobs(seeds, variants):
    # Hold the training order fixed within each variant. A second GPU can
    # take the next free job without waiting on a different worker.
    for j, seed in enumerate(seeds):
        for name in variants if j % 2 == 0 else tuple(reversed(variants)):
            yield seed, name


def worker(checkpoint, out, *, seeds=SEEDS, variants=VARIANTS):
    out = Path(out)
    for seed, name in ordered_jobs(seeds, variants):
        folder = out / str(seed) / name
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (folder / "evaluation.jsonl").exists():
                continue
            for stage in ("run", "evaluate"):
                argv = [sys.executable, "-u", "-m", "scripts.pfn_estimator." + stage]
                if stage == "run":
                    argv.append(str(checkpoint))
                argv.extend([str(out), str(seed), name])
                print(time.strftime("%F %T"), stage, seed, name, flush=True)
                with (folder / (stage + ".log")).open("a") as f:
                    subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, check=True)
            print(time.strftime("%F %T"), "done", seed, name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = cli.parse_args()
    worker(args.checkpoint, args.folder, seeds=args.seeds, variants=args.variants)
