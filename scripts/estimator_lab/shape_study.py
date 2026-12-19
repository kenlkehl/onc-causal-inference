"""Compare geometry choices on identical dense, unsealed development cases."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import geometry, patient_axes

from . import banks, dense500, metrics
from .confirm_models import digest
from .extra_panel import predict
from .reader_panel import atomic
from .transport_eval import PROJECTION

ARMS = ("measured", "rotated", "principal", "partial", "union", "fraction")


def fixed(a):
    original = digest(a.model)
    if original != PROJECTION:
        raise ValueError("unexpected treatment model")
    files = [
        Path(__file__),
        Path(geometry.__file__),
        Path(patient_axes.__file__),
        Path(dense500.__file__),
        Path(metrics.__file__),
        Path(network.__file__),
    ]
    return {
        "code": {f.name: digest(f) for f in files},
        "model": original,
        "estimators": banks.strategy(True)[2],
        "methods": list(ARMS),
    }


def anchored(reference, study, model, shape):
    """Only the factual study, frozen forecast and fitted input map enter here."""
    guesses = {"rotated": reference}
    for key in ("principal", "partial", "union"):
        if key == "partial" and not shape.accepted.any():
            guesses[key] = guesses["principal"]
            continue
        view = shape.study(study, key)
        guesses[key] = predict(view, model)
    guesses["fraction"] = geometry.average(
        reference, guesses["principal"], shape.fraction
    )
    return guesses


def validated(block, spec, i):
    if block["design"] != i or block["protocol"] != spec:
        raise ValueError("different experiment")
    matches = {(ot, k) for k in dense500.LAWS for ot in ENDPOINTS}
    trials = block["trials"]
    if len(trials) != len(matches) or {(j["ot"], j["law"]) for j in trials} != matches:
        raise ValueError("incomplete block")
    for trial in trials:
        if set(trial["scores"]) != set(ARMS):
            raise ValueError("incomplete prediction bank")
        for k in ("dvar", "cvar", "tvar"):
            values = [score[k] for score in trial["scores"].values()]
            np.testing.assert_allclose(values, values[0], atol=1e-10, rtol=1e-8)
    return block


def archived(ex, folder, spec, model):
    key = metrics.fingerprint(ex)
    if not (folder / (key + ".npz")).is_file():
        raise FileNotFoundError("complete the original dense challenge first")
    bank = banks.predictions(ex, folder, 84, spec["estimators"])
    if not all(bank.support):
        raise ValueError("no support for horizon")
    return network.combine(
        ex.study, bank, network.channel_weights(bank.features, model)
    )


def run(a):
    start = time.monotonic()
    model = network.load(a.model)
    spec = fixed(a)
    for i in a.indices:
        file = a.out / f"block_{i}.json"
        if file.exists():
            validated(json.loads(file.read_text()), spec, i)
            continue
        folder = a.banks / str(i)
        shape = None
        trials = []
        original = None
        for ex in dense500.studies(i):
            label = ex.labels
            current = ex.study
            ref = archived(ex, folder, spec, model)
            if label["view"] == "measured":
                original = ex
                scored = metrics.score(ref, ex)
                continue
            if label["view"] != "rotated" or original is None:
                raise ValueError("wrong condition order")
            if shape is None:
                x = current.x
                shape = geometry.fit(x)
                print(
                    i,
                    "selected",
                    int(shape.accepted.sum()),
                    len(shape.accepted),
                    flush=True,
                )
            np.testing.assert_array_equal(x, current.x)
            predictions = anchored(ref, current, model, shape)
            np.testing.assert_array_equal(ex.target, original.target)
            np.testing.assert_array_equal(current.a, original.study.a)
            np.testing.assert_array_equal(current.y, original.study.y)
            scores = {k: metrics.score(y, ex) for k, y in predictions.items()}
            scores["measured"] = scored
            trials.append({**label, "sha": metrics.fingerprint(ex), "scores": scores})
            original = None
            print(i, len(trials), round(time.monotonic() - start, 1), flush=True)
        block = {
            "design": i,
            "protocol": spec,
            "trials": trials,
            "held_log_score": shape.evidence.tolist(),
            "accepted": shape.accepted.tolist(),
        }
        atomic(file, validated(block, spec, i))


def report(a):
    import pandas as pd

    spec = fixed(a)
    records = []
    info = []
    for i in range(len(dense500.DESIGN)):
        block = validated(json.loads((a.out / f"block_{i}.json").read_text()), spec, i)
        first = block["trials"][0]
        info.append(
            {
                "block": i,
                "n": first["n"],
                "kind": first["kind"],
                "width": first["retained"],
                "accepted": sum(block["accepted"]),
                "minimum": min(block["held_log_score"]),
                "maximum": max(block["held_log_score"]),
            }
        )
        for trial in block["trials"]:
            common = {
                k: v
                for k, v in trial.items()
                if k not in ("scores", "view", "p", "sha")
            }
            for key, value in trial["scores"].items():
                records.append({**common, "method": key, **value})
    data = pd.DataFrame(records)
    here = a.out / "summary"
    here.mkdir(exist_ok=True)
    pd.DataFrame(info).to_csv(here / "shapes.csv", index=False)
    data.to_csv(here / "cases.csv", index=False)
    for key, by in [
        ("overall", []),
        ("family", ["kind"]),
        ("geometry", ["kind", "law"]),
        ("allocation", ["kind", "obs"]),
        ("size", ["kind", "n"]),
        ("blocks", ["block"]),
        ("triples", ["kind", "concentrated", "n"]),
    ]:
        frame = data.loc[data.law == "triple"] if key == "triples" else data
        metrics.summary(frame, ["ot", "method", *by]).to_csv(
            here / f"{key}.csv", index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="*", choices=range(len(dense500.DESIGN)))
    p.add_argument("--banks", type=Path, default=Path("lab/banks2/dense500"))
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        if args.indices:
            p.error("a report uses all populations")
        report(args)
    elif args.indices:
        run(args)
    else:
        p.error("need indices")
