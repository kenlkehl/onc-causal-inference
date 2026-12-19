"""Offline controlled intervention in the historical RMST hybrid.

Use one OS process for each independent shard. A temporary change to the
working response is scoped to the fit. Neither the prediction implementation
nor the historical model file is modified. Never import into a serving process.
"""

import argparse
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from oci.estimator_lab import adaptive, censor, network, pseudo
from oci.representation_lab import followup

from . import censoring_cases as bank
from . import metrics, transport_records
from . import transport_eval as base
from . import transport_trial as trial
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, predict, put
from .reader_panel import atomic
from .transport_replay import HISTORICAL

REPS = tuple(range(400, 424))
SIZES = (1250, 5000)
METHODS = ("original", "calibrated", "limited", "mean")


def responses(study):
    if study.outcome != "rmst":
        raise ValueError("need restricted survival outcome")
    time, loss = followup._follow(study)
    _, support = pseudo.working_response(study)
    if not all(support):
        return None
    if not loss.any():
        v = censor.FollowUp(time.copy(), time.copy(), tuple(support), 0.0, 1.0)
        return {key: v for key in METHODS[:-1]}
    hazards = followup.estimate(study)
    result = {}
    for key, rate, lower in (
        ("original", hazards.conditional, 0.05),
        ("calibrated", hazards.calibrated, 0.05),
        ("limited", hazards.calibrated, 0.2),
    ):
        y, u, w = censor.adjusted(time, study.event, hazards.event, rate, minimum=lower)
        bad = np.mean(np.exp(-rate.mean(1)) < lower)
        result[key] = censor.FollowUp(y, u, tuple(support), float(bad), float(w.max()))
    return result


def intervene(study, model, response):
    """Hold all estimation steps other than the response and its diagnostics fixed."""
    if (
        study.outcome != "rmst"
        or response.signal.shape != (study.n,)
        or not np.isfinite(response.signal).all()
        or not all(response.support)
        or not 0 <= response.low_followup <= 1
        or not 1 <= response.max_weight <= 20.0001
    ):
        raise ValueError("incompatible intervention")
    with patch.object(adaptive, "conditional", return_value=response) as call:
        mu = predict(study, model)
        call.assert_called_once()
        (observed,) = call.call_args.args
        # The treatment model prepends its anchor rows to the query.
        for key in ("x", "a", "y", "event", "horizon"):
            np.testing.assert_array_equal(getattr(study, key), getattr(observed, key))
        np.testing.assert_array_equal(study.query, observed.query[-len(study.query) :])
    return mu


def forecast(study, model):
    size = len(study.query)
    perm = np.random.default_rng([201015, study.n, size]).permutation(size)
    shuffled = replace(study, query=study.query[perm])
    working = responses(shuffled)
    if working is None:
        return None
    values = {}
    diag = {}
    # Original must be the production path. Cross-check the experimental
    # reconstruction of its response and both support features.
    original = censor.conditional(shuffled)
    np.testing.assert_allclose(
        original.signal, working["original"].signal, atol=1.0e-10, rtol=1.0e-9
    )
    np.testing.assert_allclose(
        [original.low_followup, original.max_weight],
        [working["original"].low_followup, working["original"].max_weight],
        atol=1.0e-10,
        rtol=1.0e-9,
    )
    values["original"] = predict(shuffled, model)
    for key, response in working.items():
        diag[key] = {"low": response.low_followup, "weight": response.max_weight}
        if key == "original":
            continue
        same = next(
            (
                k
                for k in values
                if diag[k] == diag[key]
                and np.array_equal(working[k].signal, response.signal)
            ),
            None,
        )
        values[key] = values[same] if same else intervene(shuffled, model, response)
    change = working["calibrated"].signal - working["limited"].signal
    add = np.array([change[study.a == a].mean() for a in (0, 1)])
    values["mean"] = np.clip(values["limited"] + study.unit * add, 0.0, study.unit)
    diag["mean"] = diag["limited"]
    inv = np.argsort(perm)
    if any(
        mu.shape != (size, 2) or not np.isfinite(mu).all() for mu in values.values()
    ):
        raise ValueError("missing forecasts")
    return {k: v[inv] for k, v in values.items()}, diag


def protocol(a):
    groups = transport_records.populations(a.root)
    spec = base.protocol(a, groups)
    if (
        checksum(spec) != HISTORICAL
        or json.loads((a.home / "protocol.json").read_text()) != spec
    ):
        raise ValueError("different clinical benchmark")
    files = [
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (bank, followup, censor, network, pseudo, adaptive)
        ),
    ]
    meta = {
        "protocol": "hybrid-followup-1",
        "archive": HISTORICAL,
        "code": {p.name: digest(p) for p in files},
        "clinical": "both",
        "parameters": list(REPS),
        "size": list(SIZES),
        "scenarios": list(bank.SCENARIOS),
        "policies": list(bank.POLICIES),
        "methods": list(METHODS),
    }
    return groups, spec, meta


def score(ex, results, labels, *, original=None):
    values, diagnostics = results
    out = []
    for k in METHODS:
        stats = metrics.score(values[k], ex)
        if k == "original" and original is not None:
            np.testing.assert_allclose(
                list(stats.values()),
                [original[j] for j in stats],
                atol=2.0e-7,
                rtol=1.0e-5,
            )
        out.append({**labels, "ot": "rmst", "method": k, **stats, **diagnostics[k]})
    return out


def check(a, key, make, *, origins):
    file = a.out / "scores" / ("_".join(map(str, key)) + ".json")
    if not a.report and not file.exists():
        result = make()
        payload = {"key": list(key), "lock": a.frozen, "rows": result}
        atomic(file, {"payload": payload, "sha": checksum(payload)})
    archive = json.loads(file.read_text())
    data = archive["payload"]
    if (
        data["lock"] != a.frozen
        or data["key"] != list(key)
        or checksum(data) != archive["sha"]
    ):
        raise ValueError("unmatched fit")
    rows = data["rows"]
    if rows and (
        len(rows) != len(METHODS) * len(origins)
        or {(x["method"], x["origin"]) for x in rows} != set(product(METHODS, origins))
    ):
        raise ValueError("unmatched pairs")
    if not rows and (
        key[0] != "stress"
        or all(pseudo.working_response(bank.generate(*key[1:]).query.study)[1])
    ):
        raise ValueError("omitted supported study")
    return rows


def stress(key, model):
    ex = bank.generate(*key[1:]).query
    result = forecast(ex.study, model)
    if result is None:
        return []
    return score(ex, result, {**ex.labels, "origin": "stress"})


def clinical(a, i, r, s, spec, model):
    prior = base.validated(
        json.loads((a.home / f"block_{i}_{r}.json").read_text()), HISTORICAL, i, r
    )
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    cols = json.loads((a.root / "manifest.json").read_text())["documented_columns"][:70]
    inputs, identity = base.read(a, i, s, spec["representation"])
    if checksum(identity) != spec["features"][i]:
        raise ValueError("changed features")
    raw = matrix[s.rows, :70]
    view = base.views(raw, cols, inputs, i)["both"]
    seed = r * 6 + i
    for case in prior["cases"]:
        if case["sample"]["ot"] != "rmst":
            continue
        law = case["design"]["law"]
        policy = case["sample"]["assignment"]
        key = ("clinical", i, r, law, policy)

        def current(case=case, law=law, policy=policy):
            mechanism = trial.make(raw, s.n, seed, law)
            obs = trial.observe(mechanism, s.n, seed, "rmst", policy == "selected")
            if checksum(mechanism.labels) != checksum(case["design"]) or checksum(
                obs.labels
            ) != checksum(case["sample"]):
                raise ValueError("unpaired study")
            study = base.factual(view, s.n, obs, "rmst")
            result = forecast(study, model)
            if result is None:
                raise ValueError("missing original follow-up support")
            predictions, diagnostics = result
            records = []
            for origin, idx in zip(
                base.SPLITS,
                (slice(None, s.internal), slice(s.internal, None)),
                strict=True,
            ):
                sample = Example(
                    replace(study, query=study.query[idx]),
                    obs.target[idx],
                    obs.unit,
                    {},
                )
                labels = {
                    "family": s.family,
                    "rep": r,
                    "policy": policy,
                    "law": law,
                    "origin": origin,
                    "n": s.n,
                    "horizon": obs.unit,
                }
                (saved,) = [
                    p
                    for p in case["values"]
                    if p["origin"] == origin and p["method"] == "both"
                ]
                records.extend(
                    score(
                        sample,
                        ({k: v[idx] for k, v in predictions.items()}, diagnostics),
                        labels,
                        original=saved,
                    )
                )
            return records

        yield key, check(a, key, current, origins=base.SPLITS)


def report(a, coverage, stress_rows, chart_rows):
    import pandas as pd

    if len(coverage) != len(REPS) * len(SIZES) * len(bank.POLICIES) * len(
        bank.SCENARIOS
    ):
        raise ValueError("missing stress studies")
    if len(chart_rows) != len(METHODS) * 2 * 192:
        raise ValueError("missing clinical studies")
    a.report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coverage).to_csv(a.report / "support.csv", index=False)
    for name, data, groups, extras, drop in [
        ("stress", stress_rows, ["scenario"], ["policy", "law", "n"], "rep"),
        ("clinical", chart_rows, ["origin"], ["policy", "law", "family"], "family"),
    ]:
        df = pd.DataFrame(data)
        df.to_csv(a.report / f"{name}.csv.gz", index=False)
        main = ["ot", "method", *groups]
        for extra in (None, *extras):
            tag = extra or "overall"
            metrics.summary(df, main + ([extra] if extra else [])).to_csv(
                a.report / f"{name}_{tag}.csv", index=False
            )
        pd.concat(
            [
                metrics.summary(df[df[drop] != k], main).assign(omit=k)
                for k in df[drop].unique()
            ]
        ).to_csv(a.report / f"{name}_omit.csv", index=False)


def run(a):
    torch.set_num_threads(1)
    start = time.monotonic()
    groups, spec, meta = protocol(a)
    lock = a.out / "protocol.json"
    if not a.frozen:
        if a.report or a.parts != 1 or a.part != 0:
            raise ValueError("freeze first")
        a.out.mkdir(exist_ok=True, parents=True)
        if not lock.exists():
            put(lock, meta)
        if json.loads(lock.read_text()) != meta:
            raise ValueError("changed experiment")
        print(checksum(meta))
        return
    if a.frozen != checksum(meta) or json.loads(lock.read_text()) != meta:
        raise ValueError("mismatched study protocol")
    if not 0 <= a.part < a.parts or a.report and a.parts != 1:
        raise ValueError("incomplete report")
    model = network.load(base.projection(a.models))
    coverage = []
    stress_rows = []
    chart_rows = []
    for j, params in enumerate(product(REPS, SIZES, bank.POLICIES, bank.SCENARIOS)):
        if j % a.parts != a.part:
            continue
        key = ("stress", *params)
        records = check(a, key, lambda key=key: stress(key, model), origins=("stress",))
        coverage.append(
            {
                **dict(zip(("rep", "n", "policy", "scenario"), params, strict=True)),
                "ok": bool(records),
            }
        )
        stress_rows.extend(records)
        if not a.report:
            print(*key, round(time.monotonic() - start, 1), flush=True)
    for j, (i, r) in enumerate(product(range(6), range(2))):
        if j % a.parts != a.part:
            continue
        for key, rows in clinical(a, i, r, groups[i], spec, model):
            chart_rows.extend(rows)
            if not a.report:
                print(*key, round(time.monotonic() - start, 1), flush=True)
    if a.report:
        report(a, coverage, stress_rows, chart_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    run(p.parse_args())
