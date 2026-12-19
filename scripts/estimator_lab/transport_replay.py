"""Paired extension of the six-cohort experiment to numeric text channels.

This is an exploratory replay. Keep the old fits, source cohorts and simulated
trials identical. The reader and novel treatment predictions are fixed before
the diagnostic oracle is consulted. The named references are checked against
the old frozen block in each study.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS

from . import metrics, transport_records
from . import transport_eval as original
from . import transport_numbers as numbers
from . import transport_trial as trial
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, predict, put

HISTORICAL = "b6f90f2baf7287ec3b41711c3cc896381c621c573e8d4e54aac4efa63070aeb2"
CONTRASTS = (
    ("amounts", "large"),
    ("series_amounts", "both"),
    ("matched", "masked"),
    ("matched", "large"),
    ("masked", "large"),
)
METHODS = ("amounts", "series_amounts", "matched", "masked")
REFERENCES = ("large", "both", "structured", "numeric", "means")


def matrices(old, new):
    words = old["large"]
    series = old["numeric"]
    if set(new) != {"amounts", "matched", "masked"}:
        raise ValueError("unanticipated features")
    return {
        "amounts": np.column_stack((words, new["amounts"])),
        "series_amounts": np.column_stack((words, series, new["amounts"])),
        "matched": np.column_stack((words, new["matched"])),
        "masked": np.column_stack((words, new["masked"])),
    }


def forecast(x, n, obs, ot, model, *, estimator=predict):
    # Preserve the original query shuffle without conditioning on oracle values,
    # site membership, internal/external split, or other methods' predictions.
    s = original.factual(x, n, obs, ot)
    rng = np.random.default_rng([201015, n, len(s.query)])
    order = rng.permutation(len(s.query))
    return estimator(replace(s, query=s.query[order]), model)[np.argsort(order)]


def paired(obs, ot, x, s, estimates, references):
    if set(estimates) != set(METHODS):
        raise ValueError("missing method")
    output = []
    for origin, idx in zip(
        original.SPLITS, (slice(None, s.internal), slice(s.internal, None)), strict=True
    ):
        reference = original.factual(x, s.n, obs, ot)
        example = Example(
            replace(reference, query=reference.query[idx]),
            obs.target[idx],
            obs.unit,
            {},
        )
        rows = [
            r for r in references if r["origin"] == origin and r["method"] in REFERENCES
        ]
        if {r["method"] for r in rows} != set(REFERENCES) or len(rows) != len(
            REFERENCES
        ):
            raise ValueError("unexpected reference")
        output.extend(rows)
        for k, y in estimates.items():
            result = metrics.score(y[idx], example)
            for key in ("cvar", "tvar", "dvar"):
                np.testing.assert_allclose(
                    [r[key] for r in rows], result[key], rtol=1e-10, atol=1e-12
                )
            if ot == "rmst":
                for key in ("dave", "dmse", "cmse", "tmse", "ccalsq", "tcalsq"):
                    result[key + "_days2"] = result[key] * obs.unit**2
            output.append({"origin": origin, "method": k, **result})
    return output


def verify(path, profile):
    doc = json.loads(path.with_suffix(".json").read_text())
    if doc["profile"] != profile or doc["data"] != digest(path):
        raise ValueError("number features changed")
    return doc


def protocol(a, groups):
    old = original.protocol(a, groups)
    if (
        checksum(old) != HISTORICAL
        or json.loads((a.home / "protocol.json").read_text()) != old
    ):
        raise ValueError("different base experiment")
    inputs = [verify(a.numbers / f"{i}.npz", s.profile()) for i, s in enumerate(groups)]
    if len({checksum(doc["models"]) for doc in inputs}) != 1:
        raise ValueError("different reader per population")
    for i, s in enumerate(groups):
        numbers.arrays(a.numbers / f"{i}.npz", s.rows)
        for key, file in (("notes", "records.npz"), ("tokens", "tokens.bin")):
            if inputs[i]["input"][key] != digest(a.home / "data" / str(i) / file):
                raise ValueError("different notes")
    return {
        "version": "transport-numbers-1",
        "source": HISTORICAL,
        "methods": list(METHODS),
        "contrasts": [list(t) for t in CONTRASTS],
        "readers": inputs,
        "baseline": {
            f"{i}_{r}": digest(a.home / f"block_{i}_{r}.json")
            for i in range(len(groups))
            for r in range(original.REPEATS)
        },
        "code": {p.name: digest(p) for p in (Path(__file__), Path(numbers.__file__))},
    }, old


def validated(data, frozen, i, rep):
    if (data["id"], data["index"], data["rep"]) != (frozen, i, rep):
        raise ValueError("changed protocol")
    rows = data["rows"]
    keys = {
        (law, ot, policy, origin, method)
        for law in trial.LAWS
        for ot in ENDPOINTS
        for policy in ("selected", "randomized")
        for origin in original.SPLITS
        for method in METHODS + REFERENCES
    }
    found = {
        (r["law"], r["ot"], r["assignment"], r["origin"], r["method"]) for r in rows
    }
    if keys != found or len(rows) != len(keys):
        raise ValueError("unexpected trials")
    for r in rows:
        if abs(r["dmse"] - r["dave"] - r["dcmse"]) > 1e-9:
            raise ValueError("contrast decomposition")
    return data


def summarize(a, groups):
    import pandas as pd

    data = []
    for i, s in enumerate(groups):
        for r in range(original.REPEATS):
            name = f"block_{i}_{r}.json"
            block = validated(json.loads((a.out / name).read_text()), a.frozen, i, r)
            for value in block["rows"]:
                data.append(
                    {"index_family": i, "family": s.family, "rep": r, "n": s.n, **value}
                )
    df = pd.DataFrame(data)
    a.report.mkdir(exist_ok=True, parents=True)
    df.to_csv(a.report / "cases.csv", index=False)
    for key in ("overall", "assignment", "order", "law", "family"):
        columns = [] if key == "overall" else [key]
        metrics.summary(df, ["origin", "ot", "method", *columns]).to_csv(
            a.report / f"{key}.csv", index=False
        )
    results = []
    for (origin, ot), subset in df.groupby(["origin", "ot"]):
        for i in range(len(groups)):
            for sample, mask in [
                ("only", subset.index_family == i),
                ("omit", subset.index_family != i),
            ]:
                estimates = metrics.summary(subset[mask]).set_index("method")
                for left, right in CONTRASTS:
                    dif = estimates.loc[left, "cate":] - estimates.loc[right, "cate":]
                    results.append(
                        {
                            "origin": origin,
                            "ot": ot,
                            "sample": sample,
                            "index": i,
                            "new": left,
                            "old": right,
                            **dif.to_dict(),
                        }
                    )
    pd.DataFrame(results).to_csv(a.report / "changes.csv", index=False)
    print("paired", len(df), "rows", flush=True)


def simulate(a, s, i, r, base, methods, weights, raw):
    path = a.out / f"block_{i}_{r}.json"
    if path.exists():
        validated(json.loads(path.read_text()), a.frozen, i, r)
        return
    start = time.perf_counter()
    seed = r * 6 + i
    ref = original.validated(
        json.loads((a.home / path.name).read_text()), HISTORICAL, i, r
    )
    rows = []
    for law in trial.LAWS:
        mechanism = trial.make(raw, s.n, seed, law)
        for selected in (False, True):
            for ot in ENDPOINTS:
                obs = trial.observe(mechanism, s.n, seed, ot, selected)
                y = {k: forecast(x, s.n, obs, ot, weights) for k, x in methods.items()}
                archived = next(
                    c
                    for c in ref["cases"]
                    if c["design"]["law"] == law
                    and c["sample"]["ot"] == ot
                    and c["sample"]["assignment"] == obs.labels["assignment"]
                )
                if checksum(archived["design"]) != checksum(
                    mechanism.labels
                ) or checksum(archived["sample"]) != checksum(obs.labels):
                    raise ValueError("mismatched simulated study")
                paired_rows = paired(obs, ot, base["large"], s, y, archived["values"])
                rows.extend(
                    {**obs.labels, **mechanism.labels, **result}
                    for result in paired_rows
                )
        print(i, r, len(rows), round(time.perf_counter() - start, 1), flush=True)
    block = {"id": a.frozen, "index": i, "rep": r, "rows": rows}
    tmp = path.with_suffix(".partial")
    put(tmp, validated(block, a.frozen, i, r))
    tmp.replace(path)


def run(a):
    groups = transport_records.populations(a.root)
    protocol_data, old = protocol(a, groups)
    lock = a.out / "protocol.json"
    if not a.frozen:
        if a.report or a.indices:
            raise ValueError("freeze first")
        a.out.mkdir(parents=True, exist_ok=True)
        put(lock, protocol_data)
        print(checksum(protocol_data), flush=True)
        return
    if (
        checksum(protocol_data) != a.frozen
        or json.loads(lock.read_text()) != protocol_data
    ):
        raise ValueError("changed replay inputs")
    if a.report:
        if a.indices:
            raise ValueError("use complete panels")
        return summarize(a, groups)
    if not a.indices:
        raise ValueError("missing indices")
    weights = network.load(original.projection(a.models))
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    for i in a.indices:
        s = groups[i]
        base, meta = original.read(a, i, s, old["representation"])
        if checksum(meta) != old["features"][i]:
            raise ValueError("changed base inputs")
        expanded = matrices(base, numbers.arrays(a.numbers / f"{i}.npz", s.rows))
        for r in a.repeats:
            simulate(a, s, i, r, base, expanded, weights, matrix[s.rows, :70])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("numbers", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--repeats", nargs="+", type=int, default=[0, 1], choices=range(2))
    p.add_argument("--report", type=Path)
    run(p.parse_args())
