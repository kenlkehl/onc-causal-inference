"""New draws for the effect of stabilizing the last portion of RMST."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import torch

from oci.estimator_lab import censor, pseudo
from oci.representation_lab import followup, product_spaces, space_fit, weight_tail

from . import censoring_cases as bank
from . import followup_transfer, metrics
from .confirm_models import digest
from .extra_panel import checksum, put
from .reader_panel import atomic

REPS = tuple(range(200, 224))
SIZES = (1250, 5000)
REGRESSIONS = ("curved", "narrow")


def protocol():
    scripts = [
        Path(__file__),
        Path(bank.__file__),
        Path(followup_transfer.__file__),
        Path(metrics.__file__),
        Path(weight_tail.__file__),
        Path(product_spaces.__file__),
        Path(space_fit.__file__),
        Path(followup.__file__),
        *sorted(Path(censor.__file__).parent.glob("*.py")),
    ]
    return {
        "repetitions": list(REPS),
        "sizes": list(SIZES),
        "scenarios": list(bank.SCENARIOS),
        "policies": list(bank.POLICIES),
        "regressions": list(REGRESSIONS),
        "scores": list(weight_tail.METHODS),
        "code": {p.name: digest(p) for p in scripts},
    }


def fit(study):
    _, support = pseudo.working_response(study)
    if not all(support):
        return None
    return weight_tail.fits(study, lambda s, y: followup_transfer.fit_once(s, y, "cpu"))


def evaluate(item, *, predict=fit):
    sample = item.query
    result = predict(sample.study)
    if result is None:
        return []
    forecasts, info = result
    rows = []
    for method, kind in product(weight_tail.METHODS, REGRESSIONS):
        rows.append(
            {
                **sample.labels,
                "ot": "rmst",
                "method": method,
                "regression": kind,
                **metrics.score(forecasts[method][kind], sample),
                **{
                    side + "_" + field: v
                    for side, d in info.items()
                    for field, v in d.items()
                },
            }
        )
    return rows


def fetch(path, key, lock):
    d = json.loads(path.read_text())
    record = d["payload"]
    if (
        d["sha"] != checksum(record)
        or record["key"] != list(key)
        or record["lock"] != lock
    ):
        raise ValueError("inconsistent archive")
    rows = record["rows"]
    if not rows:
        # Require actual inadequate follow-up before including any abstention.
        _, support = pseudo.working_response(bank.generate(*key).query.study)
        if all(support):
            raise ValueError("omitted a supported study")
        return []
    if sorted((r["method"], r["regression"]) for r in rows) != sorted(
        product(weight_tail.METHODS, REGRESSIONS)
    ):
        raise ValueError("incomplete comparison")
    if any((r["rep"], r["n"], r["policy"], r["scenario"]) != key for r in rows):
        raise ValueError("unpaired setting")
    return rows


def report(folder, records, complete):
    import pandas as pd

    df = pd.DataFrame(records)
    if len(df) != sum(r["supported"] for r in complete) * len(
        weight_tail.METHODS
    ) * len(REGRESSIONS):
        raise ValueError("unmatched comparisons")
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(complete).to_csv(folder / "coverage.csv", index=False)
    df.to_csv(folder / "cases.csv.gz", index=False)
    keys = ["regression", "scenario", "method"]
    for tag, extra in [
        ("overall", []),
        ("assignment", ["policy"]),
        ("law", ["law"]),
        ("size", ["n"]),
    ]:
        metrics.summary(df, keys + extra).to_csv(folder / (tag + ".csv"), index=False)
    # The same parameters and people occur under multiple policies/scenarios.
    # Omit one entire parameter draw as a sensitivity analysis.
    omit = pd.concat(
        [metrics.summary(df[df.rep != r], keys).assign(omit=r) for r in REPS]
    )
    omit.to_csv(folder / "omit.csv", index=False)


def run(a):
    start = time.monotonic()
    torch.set_num_threads(1)
    spec = protocol()
    manifest = a.out / "protocol.json"
    if not a.frozen:
        if a.reps or a.report:
            raise ValueError("freeze before scoring")
        a.out.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            put(manifest, spec)
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("changed protocol")
        print(checksum(spec))
        return
    if checksum(spec) != a.frozen or json.loads(manifest.read_text()) != spec:
        raise ValueError("wrong protocol")
    if bool(a.reps) == bool(a.report) or a.reps and len(a.reps) != len(set(a.reps)):
        raise ValueError("choose disjoint repetitions or the complete report")
    rows = []
    coverage = []
    for key in product(a.reps or REPS, SIZES, bank.POLICIES, bank.SCENARIOS):
        path = a.out / ("_".join(map(str, key)) + ".json")
        if not a.report and not path.exists():
            result = evaluate(bank.generate(*key))
            payload = {"key": list(key), "lock": a.frozen, "rows": result}
            atomic(path, {"payload": payload, "sha": checksum(payload)})
        block = fetch(path, key, a.frozen)
        rows.extend(block)
        coverage.append(
            dict(
                zip(
                    ("rep", "n", "policy", "scenario", "supported"),
                    (*key, bool(block)),
                    strict=True,
                )
            )
        )
        if not a.report:
            print(*key, round(time.monotonic() - start, 1), flush=True)
    if a.report:
        report(a.report, rows, coverage)
        print(len(coverage), len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--frozen")
    p.add_argument("--reps", nargs="+", type=int, choices=REPS)
    p.add_argument("--report", type=Path)
    run(p.parse_args())
