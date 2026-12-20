"""Treatment-only design and comparison on six unsealed synthetic development cohorts."""

import argparse
import copy
import json
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.estimator_lab import pseudo
from oci.representation_lab import treatment_cells as cells

from . import clinical_check as parent
from . import extra_panel, reader_eval

ORIGINAL = "79198eef6bbdb83ef8af19ed21d5ce178ce3c0eb8428c578fb806b8f0fb5e06d"
METHODS = (*cells.METHODS, "reference", "shift")


def prior(a):
    b = copy.copy(a)
    b.out = a.work / "clinical_adjust"
    b.frozen = ORIGINAL
    return b


def protocol(a):
    state = {
        "reference": parent.protocol(prior(a)),
        "code": reader_eval.file_sha([Path(__file__), Path(cells.__file__)]),
        "groups": cells.LEVELS,
        "strength": cells.STRENGTH,
        "keep": cells.TOP,
        "methods": list(METHODS),
        "n": parent.N,
        "device": a.device,
    }
    key = extra_panel.checksum(state)
    path = a.out / "protocol.json"
    if not a.frozen and not path.exists():
        reader_eval.write(path, state)
    if (a.frozen and key != a.frozen) or json.loads(path.read_text()) != state:
        raise ValueError("study inputs or methods changed")
    return key


def diagnose(choice, w):
    out = {
        "degree": len(choice.winner),
        "pooled": choice.order[0],
        "leading": choice.proposals[0].probability,
        "kept": sum(g.probability for g in choice.proposals),
        "odds": choice.proposals[0].log_odds,
    }
    for k, v in w.items():
        out[k + "_fraction"] = float(
            min(
                1.0 / np.sum(row**2) / max(1, np.count_nonzero(w["unadjusted"][a]))
                for a, row in enumerate(v)
            )
        )
        out[k + "_neg"] = float(max(np.maximum(0.0, -v).sum(axis=1)))
    return out


def estimate(w, observed):
    y, ok = pseudo.working_response(observed)
    if not all(ok):
        raise ValueError("insufficient survival support")
    return cells.means(w, y, observed.outcome != "continuous")


def score(estimates, old, case):
    # Scores only. Both arm estimates were formed using the observed study.
    # The mean over query patients is used for scoring alone.
    target = case.target.mean(0)
    unit = case.unit
    output = {}
    if not unit > 0:
        raise ValueError("missing response scale")
    for key, z in estimates.items():
        value = z * case.horizon if case.event is not None else z
        output[key] = ((value - target) / unit).tolist()
    for key in ["reference", "shift"]:
        stats = old["fits"][key]
        output[key] = [stats["cbias"], stats["tbias"]]
        if abs(output[key][1] - output[key][0] - stats["dbias"]) > 1.0e-8:
            raise ValueError("reference signs differ")
    return output


def result(a, i):
    return a.out / "trials" / (parent.DEVELOP[i] + ".json")


def metadata(a, i):
    return {"key": a.frozen, "site": i}


def validate(data, meta):
    if data["meta"] != meta:
        raise ValueError("unexpected protocol")
    rows = data["rows"]
    keys = [list(idx) for idx in parent.cases(meta["site"])]
    if [row["index"] for row in rows] != keys:
        raise ValueError("missing question")
    for row in rows:
        if set(row["out"]) != set(parent.VIEWS):
            raise ValueError("missing inputs")
        for block in row["out"].values():
            if not np.all(np.isfinite(list(block["check"].values()))) or not {
                "binary",
                "continuous",
            }.issubset(block["arms"]):
                raise ValueError("missing measurements")
            for scores in block["arms"].values():
                if set(scores) != set(METHODS) or any(
                    len(v) != 2 or not np.isfinite(v).all() for v in scores.values()
                ):
                    raise ValueError("incomplete methods")
    return rows


def run(a):
    start = monotonic()
    b = prior(a)
    for i in a.indices:
        file = result(a, i)
        if file.exists():
            validate(json.loads(file.read_text()), metadata(a, i))
            continue
        truth, views = parent.patients(b, i)
        data = {k: cells.encode(x[: parent.N]) for k, x in views.items()}
        scans = {k: cells.Assignment(d.cells, device=a.device) for k, d in data.items()}
        cache = {}
        results = []
        for idx in parent.cases(i):
            path, spec, study = parent.scenario(b, idx, truth)
            ref = json.loads(path.read_text())
            parent.verify(ref, spec)
            arm = study["binary"].treatment
            code = sha256(arm.tobytes()).hexdigest()
            row = {"index": list(idx), "version": extra_panel.checksum(spec), "out": {}}
            for label, x in views.items():
                tag = (label, code)
                if tag not in cache:
                    choice = scans[label].find(arm)
                    w = cells.weights(data[label], arm, choice)
                    cache[tag] = w, diagnose(choice, w)
                w, aux = cache[tag]
                summaries = {}
                for ot, case in study.items():
                    if not reader_eval.supported(case):
                        continue
                    observed = reader_eval.observed(x, case, ot)
                    pred = estimate(w, observed)
                    summaries[ot] = score(pred, ref["arm"][label][ot], case)
                row["out"][label] = {"check": aux, "arms": summaries}
            results.append(row)
        saved = {"meta": metadata(a, i), "rows": results}
        validate(saved, metadata(a, i))
        reader_eval.write(file, saved)
        del scans
        print(i, len(results), len(cache), round(monotonic() - start, 1), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--work", type=Path, default=Path("lab/reader_work"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--frozen")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--indices", type=int, nargs="+", choices=range(len(parent.DEVELOP)))
    a = p.parse_args()
    if bool(a.frozen) != bool(a.indices):
        p.error("need the frozen key and cohort indices to run")
    k = protocol(a)
    if not a.indices:
        print(k)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.06)
        run(a)
