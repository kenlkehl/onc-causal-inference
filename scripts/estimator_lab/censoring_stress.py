"""Follow-up sensitivity design. Fit on the factual Study only."""

import argparse
import json
import time
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import censor, pseudo
from oci.representation_lab import followup, product_spaces, space_fit

from . import censoring_cases as bank
from . import followup_transfer, metrics
from .confirm_models import digest
from .extra_panel import checksum, put
from .reader_panel import atomic

REPEATS = 24
SIZES = (1250, 5000)
APPROACHES = followup.MODES + ("unadjusted",)
FITS = ("curved", "narrow")


def spec():
    files = [Path(__file__)] + [
        Path(m.__file__)
        for m in (
            bank,
            censor,
            pseudo,
            product_spaces,
            followup,
            space_fit,
            metrics,
            followup_transfer,
        )
    ]
    return {
        "reps": REPEATS,
        "sizes": list(SIZES),
        "scenarios": list(bank.SCENARIOS),
        "studies": list(bank.POLICIES),
        "approaches": list(APPROACHES),
        "fits": list(FITS),
        "code": {p.name: digest(p) for p in files},
    }


@dataclass(frozen=True)
class Forecast:
    output: dict
    observed: np.ndarray
    fraction: float


def fit(study):
    """Same queries and context for all methods. Reuse fits of identical signals."""
    values, slopes = followup.signals(study)
    signals = {k: v.signal for k, v in values.items()}
    signals["unadjusted"] = pseudo.working_response(study)[0]
    rng = np.random.default_rng(166748)
    order = rng.permutation(len(study.query))
    mixed = replace(study, query=study.query[order])
    undo = order.argsort()
    answers = {}
    cache = {}
    for name, y in signals.items():
        raw = y.tobytes()
        if raw not in cache:
            result = followup_transfer.fit_once(mixed, y, "cpu")
            cache[raw] = {k: v[undo] for k, v in result.items()}
        answers[name] = Forecast(
            cache[raw],
            y,
            float(slopes.mean())
            if name == "calibrated"
            else float(name in {"original", "limited"}),
        )
    return answers


def score_responses(study, mean, complete, signal):
    # Accuracy of factual pseudo-observations is a diagnostic. A shrunken
    # outcome can have low MSE and still bias a conditional mean.
    errors = signal - mean
    by = []
    for a in (0, 1):
        m = study.a == a
        z = mean[m]
        direction = (z - z.mean()) / max(1e-8, z.std())
        by.append(
            (
                np.mean(errors[m]),
                np.mean(errors[m] * direction),
                np.mean((signal - complete)[m] * direction),
            )
        )
    level, trend, change = np.array(by).T
    return {
        "arm_bias_sq": float(np.mean(level**2)),
        "direction_sq": float(np.mean(trend**2)),
        "direction_shift_sq": float(np.mean(change**2)),
        "squared": float(np.mean(errors**2)),
        "max_abs": float(np.max(np.abs(errors))),
        "factual_shift": float(trend.mean()),
    }


def evaluate(item, *, predictor=fit):
    ex = item.query
    answers = predictor(ex.study)
    if set(answers) != set(APPROACHES):
        raise ValueError("missing signal")
    rows = []
    for name, f in answers.items():
        facts = score_responses(ex.study, item.factual_mean, item.complete, f.observed)
        if set(f.output) != set(FITS):
            raise ValueError("missing regression")
        for fit_name in FITS:
            scores = metrics.score(f.output[fit_name], ex)
            rows.append(
                {
                    **ex.labels,
                    "ot": "rmst",
                    "method": name,
                    "regression": fit_name,
                    "slope_used": f.fraction,
                    **scores,
                    **facts,
                }
            )
    return rows


def result_path(folder, identity):
    rep, n, policy, scenario = identity
    return folder / f"{rep}_{n}_{policy}_{scenario}.json"


def fetch(path, key, lock):
    item = json.loads(path.read_text())
    data = item["payload"]
    if (
        data["spec"] != lock
        or data["identity"] != list(key)
        or checksum(data) != item["sha"]
    ):
        raise ValueError("corrupt or changed result")
    rows = data["results"]
    if len(rows) != len(APPROACHES) * len(FITS) or {
        (r["method"], r["regression"]) for r in rows
    } != set(product(APPROACHES, FITS)):
        raise ValueError("incomplete estimators")
    if any((r["rep"], r["n"], r["policy"], r["scenario"]) != key for r in rows):
        raise ValueError("wrong results")
    return rows


def summarize(folder, records):
    import pandas as pd

    d = pd.DataFrame(records)
    keys = ["regression", "scenario", "method"]
    if len(d) != REPEATS * len(SIZES) * len(bank.POLICIES) * len(bank.SCENARIOS) * len(
        APPROACHES
    ) * len(FITS):
        raise ValueError("incomplete design")
    folder.mkdir(parents=True, exist_ok=True)
    d.to_csv(folder / "cases.csv.gz", index=False)
    for file, extra in [
        ("overall", []),
        ("size", ["n"]),
        ("assignment", ["policy"]),
        ("law", ["law"]),
    ]:
        metrics.summary(d, keys + extra).to_csv(folder / (file + ".csv"), index=False)
    diag = d[d.regression == "curved"]
    fields = ["scenario", "method", "n"]
    obs = diag.groupby(fields).agg(
        cases=("law", "size"),
        weight=("slope_used", "mean"),
        min_followup=("gmin", "min"),
        lost=("lost", "mean"),
        level=("arm_bias_sq", "mean"),
        trend=("direction_sq", "mean"),
        shift=("direction_shift_sq", "mean"),
        noise=("squared", "mean"),
        extreme=("max_abs", "max"),
        signed=("factual_shift", "mean"),
    )
    for col in ("level", "trend", "shift", "noise"):
        obs[col] = 100 * np.sqrt(obs[col])
    obs.to_csv(folder / "responses.csv")
    # Drop a whole independent mechanism at a time, including its repeated
    # treatment policies and sample sizes.
    entries = []
    for i in range(REPEATS):
        pooled = (
            d[d.rep != i]
            .groupby(keys)[["dmse", "dave", "cmse", "tmse", "dcmse"]]
            .mean()
        )
        entries.append((100 * np.sqrt(pooled)).assign(omit=i))
    pd.concat(entries).to_csv(folder / "omit.csv")


def run(a):
    protocol = spec()
    path = a.out / "protocol.json"
    if not a.frozen:
        if a.reps or a.report:
            raise ValueError("lock before fitting")
        a.out.mkdir(parents=True, exist_ok=True)
        put(path, protocol)
        print(checksum(protocol), flush=True)
        return
    if checksum(protocol) != a.frozen or json.loads(path.read_text()) != protocol:
        raise ValueError("changed experiment")
    if bool(a.reps) == bool(a.report):
        raise ValueError("specify reps or a report folder")
    torch.set_num_threads(1)
    start = time.perf_counter()
    records = []
    for key in product(a.reps or range(REPEATS), SIZES, bank.POLICIES, bank.SCENARIOS):
        p = result_path(a.out, key)
        if not a.report and not p.exists():
            res = evaluate(bank.generate(*key))
            payload = {"identity": list(key), "spec": a.frozen, "results": res}
            atomic(p, {"payload": payload, "sha": checksum(payload)})
        records.extend(fetch(p, key, a.frozen))
        if not a.report:
            print(*key, round(time.perf_counter() - start, 2), flush=True)
    if a.report:
        summarize(a.report, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--frozen")
    parser.add_argument("--reps", nargs="+", type=int, choices=range(REPEATS))
    parser.add_argument("--report", type=Path)
    run(parser.parse_args())
