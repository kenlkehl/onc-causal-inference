"""Independent synthetic studies with observed outcomes for calibrating learners.

Each worker produces just the four prediction components for each requested
model. It records the sample identities by digest and discards all responses.
A separate pass can recreate the randomized observations for fitting.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import adaptive, network
from oci.learned_study import levels

from .confirm_models import digest
from .history_episodes import Source

# No overlap with other samples. The first fifth by index uses a reserved
# population and never contributes to fitting the mixing weights.
START = 35295102
N = 960


def batch(source, index):
    held = index % 5 == 0
    ex = source.draw(START + index, held=held)
    if ex is None:
        raise ValueError("too few context observations in one arm")
    obs = ex.context
    ident = hashlib.sha256(str((obs.outcome, obs.horizon)).encode())
    for data in [obs.x, obs.a, obs.y, obs.event, obs.query]:
        if data is not None:
            ident.update(data.tobytes())
    return ex, ident.hexdigest(), held


def setup(a, source):
    family = Path(levels.__file__).parent
    code = [Path(__file__), Path(levels.__file__)]
    if a.neural:
        hashes = {v: digest(a.models / v / "best.pt") for v in a.neural}
        for name in ["network", "coupling", "mixture", "evidence", "search", "rescreen"]:
            code.append(family / (name + ".py"))
    else:
        hashes = {"ensemble": digest(a.regression)}
    return {
        "weights": hashes,
        "version": 1,
        "count": N,
        "start": START,
        "cohorts": source.meta,
        "code": {
            str(p.relative_to(family.parents[1])): digest(p)
            for p in code + sorted(Path(adaptive.__file__).parent.glob("*.py"))
        },
    }


def generate(a):
    t = time.monotonic()
    if not 0 <= a.part < a.parts:
        raise ValueError("invalid part")
    source = Source(a.histories, a.root)
    base = a.out / ("neural" if a.neural else "ensemble")
    base.mkdir(exist_ok=True, parents=True)
    spec = setup(a, source)
    config = json.dumps(spec, sort_keys=True)
    key = hashlib.sha256(config.encode()).hexdigest()
    path = base / "setup.json"
    if path.is_file():
        if json.loads(path.read_text()) != spec:
            raise ValueError("calibration setup changed")
    else:
        tmp = base / f"setup_{a.part}.tmp"
        tmp.write_text(config + "\n")
        tmp.replace(path)
    if a.neural:
        import torch

        from oci.learned_study import evidence
        from oci.learned_study import network as net

        torch.set_num_threads(1)
        if torch.device(a.device).type == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.16)
        models = [net.load(a.models / v / "best.pt", device=a.device) for v in a.neural]
        if not all(x.config.refine for x in models):
            raise ValueError("expected the two-pass interaction search")
    else:
        regression = network.load(a.regression)
    for j, i in enumerate(range(a.part, N, a.parts)):
        file = base / f"{i}.npz"
        if file.is_file():
            with np.load(file) as f:
                if str(f["setup"]) != key:
                    raise ValueError("configuration mismatch")
            continue
        ex, ident, held = batch(source, i)
        # Factual study in. No randomized observations or labels enter.
        s = ex.context
        support = True
        out = {}
        if a.neural:
            try:
                data = evidence.prepare(s, device=a.device, refine=True)
            except evidence.Unsupported:
                support = False
            if support:
                for name, learner in zip(a.neural, models, strict=True):
                    out[name] = levels.neural(data, learner)
        else:
            bank = adaptive.candidates(s)
            support = all(bank.support)
            if support:
                out["ensemble"] = levels.ensemble(bank, regression)
        if not all(np.isfinite(v).all() for v in out.values()):
            raise ValueError("nonfinite predictor")
        tmp = file.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                setup=key,
                identity=ident,
                held=held,
                endpoint=s.outcome,
                n=s.n,
                support=support,
                **out,
            )
        tmp.replace(file)
        if j % 8 == 0:
            print(a.part, i, s.n, s.outcome, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--histories", type=Path, default=Path("lab/histories/contexts"))
    p.add_argument("--regression", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument("--neural", nargs="+")
    p.add_argument("--device", default="cuda")
    generate(p.parse_args())
