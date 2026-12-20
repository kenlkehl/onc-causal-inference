"""Correct observed outcome errors using prescribing decisions in development data."""

import copy
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab import network
from oci.representation_lab import prescription_update as algo
from oci.representation_lab import residual_projection
from oci.representation_lab import treatment_cells as cells

from . import assignment_cells as prior
from . import clinical_check as base
from . import device_subgroups, extra_panel, metrics, reader_eval, reader_panel
from .development import Example

PREVIOUS = "06063482f5f748b52ca58d4bd52c45e0b4276e8539fafde6666d6678092741b9"


def earlier(a):
    b = copy.copy(a)
    b.frozen = PREVIOUS
    b.out = a.work / "assignment_cells"
    return b


def protocol(a):
    bench = earlier(a)
    inputs = {
        "previous": prior.protocol(bench),
        "dependencies": reader_eval.file_sha(
            [
                Path(source.__file__)
                for source in (
                    algo,
                    residual_projection,
                    prior,
                    cells,
                    base,
                    device_subgroups,
                    metrics,
                )
            ]
            + [Path(__file__)]
        ),
        "device": a.device,
        "torch": str(torch.__version__),
        "methods": list(algo.METHODS),
        "seed": algo.FOLD_SEED,
        "folds": algo.FOLDS,
        "activation": "winner",
    }
    key = extra_panel.checksum(inputs)
    path = a.out / "protocol.json"
    if not a.frozen and not path.exists():
        reader_eval.write(path, inputs)
    if (a.frozen and a.frozen != key) or json.loads(path.read_text()) != inputs:
        raise ValueError("different study design")
    return key


def path(a, idx):
    i, j, law, policy = idx
    return a.out / "cases" / base.DEVELOP[i] / f"{j}_{law}_{policy}.json"


def load_earlier(a, i):
    b = earlier(a)
    prior_run = json.loads(prior.result(b, i).read_text())
    return {
        tuple(row["index"]): row
        for row in prior.validate(prior_run, prior.metadata(b, i))
    }


def references(a, u, idx, cell):
    p, spec, study = base.scenario(prior.prior(earlier(a)), idx, u)
    old = json.loads(p.read_text())
    base.verify(old, spec)
    key = extra_panel.checksum(spec)
    if cell["version"] != key or tuple(cell["index"]) != idx:
        raise ValueError("prior study mismatch")
    return study, old["arm"], {"source": key, "protocol": a.frozen, "case": list(idx)}


def checked(record, meta, study, ref, cell):
    if record["meta"] != meta or set(record["scores"]) != set(base.VIEWS):
        raise ValueError("different study")
    for name, block in record["scores"].items():
        order = cell["out"][name]["check"]["degree"]
        if set(block) != set(ref[name]) or set(block) != {
            k for k, v in study.items() if reader_eval.supported(v)
        }:
            raise ValueError("different study support")
        for ot, run in block.items():
            info = run["info"]
            if (
                info["order"] != order
                or info["active"] != int(order > 0)
                or not np.isfinite(list(info.values())).all()
                or (order and not 0.0 <= info["slope"] <= 1.0)
            ):
                raise ValueError("inconsistent assignment design")
            expected = ref[name][ot]["fits"]["reference"]
            scores = run["scores"]
            if set(scores) != set(algo.METHODS):
                raise ValueError("missing method")
            if (
                max(abs(v - scores["reference"][k]) for k, v in expected.items())
                > 1.0e-7
            ):
                raise ValueError("baseline replication failed")
            for row in scores.values():
                if (
                    set(row) != set(expected)
                    or not np.isfinite(list(row.values())).all()
                ):
                    raise ValueError("missing estimates")
                if not order and row != expected:
                    raise ValueError("modified inactive estimate")
                for z in "ctd":
                    if (
                        abs(row[z + "mse"] - row[z + "ave"] - row[z + "cmse"]) > 1.0e-9
                        or abs(row[z + "var"] - expected[z + "var"]) > 1.0e-9
                    ):
                        raise ValueError("different targets")
    return record["scores"]


def run(a):
    t = monotonic()
    model = network.load(a.model)
    for i in a.indices:
        old = load_earlier(a, i)
        u, views = base.patients(prior.prior(earlier(a)), i)
        scans = {
            name: cells.Assignment(cells.encode(x[: base.N]).cells, device=a.device)
            for name, x in views.items()
        }
        cache = {}
        for idx in base.cases(i):
            cases, ref, meta = references(a, u, idx, old[idx])
            dest = path(a, idx)
            if dest.exists():
                checked(json.loads(dest.read_text()), meta, cases, ref, old[idx])
                continue
            record = {"meta": meta, "scores": {}}
            A = cases["binary"].treatment
            code = sha256(A.tobytes()).digest()
            for name, x in views.items():
                tag = (name, code)
                if tag not in cache:
                    cache[tag] = scans[name].find(A)
                choice = cache[tag]
                results = {}
                for ot, case in cases.items():
                    if not reader_eval.supported(case):
                        continue
                    if choice.winner:
                        study = reader_eval.observed(x, case, ot)
                        forecasts, info = algo.with_selection(study, model, choice)
                        example = Example(study, case.target, case.unit, {})
                        scores = {
                            k: metrics.score(v, example) for k, v in forecasts.items()
                        }
                    else:
                        # This branch returns the original hybrid unchanged. The
                        # reference metrics already exist for this precise study.
                        scores = {
                            k: ref[name][ot]["fits"]["reference"] for k in algo.METHODS
                        }
                        info = {"active": 0, "order": 0}
                    results[ot] = {"scores": scores, "info": info}
                record["scores"][name] = results
            checked(record, meta, cases, ref, old[idx])
            reader_panel.atomic(dest, record)
            print(*idx, round(monotonic() - t, 2), flush=True)
        del scans


if __name__ == "__main__":
    p = prior.parser()
    p.description = __doc__
    p.add_argument("--indices", type=int, nargs="+", choices=range(len(base.DEVELOP)))
    a = p.parse_args()
    if bool(a.frozen) != bool(a.indices):
        p.error("specify the frozen key and cohort indices together")
    key = protocol(a)
    if not a.indices:
        print(key)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.05)
        with device_subgroups.isolated_solver(a.device):
            run(a)
