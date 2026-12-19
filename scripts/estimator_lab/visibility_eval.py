"""Evaluate changing documentation using unlabeled pairs of prior histories."""

import argparse
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import partial_history as bridge

from . import clean_panel, extra_panel, metrics, visibility
from .confirm_models import digest
from .extra_panel import checksum
from .history import DEVELOP
from .reader_panel import atomic
from .transport_eval import PROJECTION

REGRESSION = 3072
LAWS = ("null", "new", "labs", "timing", "mixed")
METHODS = ("complete", "reduced", "means", *bridge.METHODS)


def identity(a, i):
    name = DEVELOP[i] + ".npz"
    return {
        "archive": digest(a.features / name),
        "cohort": i,
        "treatment_data": digest(a.clean / name),
        "table": digest(a.root / "train" / "documented.fp64.npy"),
        "model": digest(a.history / "regression.npz"),
        "slots": REGRESSION,
        "methods": list(METHODS),
        "code": {
            p.name: digest(p)
            for p in [
                Path(__file__),
                Path(visibility.__file__),
                Path(bridge.__file__),
                Path(clean_panel.__file__),
                Path(metrics.__file__),
                Path(extra_panel.__file__),
                *sorted(Path(network.__file__).parent.glob("*.py")),
            ]
        },
    }


def training(study, k):
    """Omit all outcomes and treatments for the pairing patients."""
    return replace(
        study,
        x=study.x[:k],
        a=study.a[:k],
        y=study.y[:k],
        event=study.event[:k] if study.event is not None else None,
        query=study.x[k:],
    )


def forecast(study, reduced, model, *, predict=extra_panel.predict):
    """Query = pairing sample in full. Only reduced records exist for new patients."""
    if set(reduced) != set(visibility.SCENARIOS) or min(len(study.query), study.n) < 5:
        raise ValueError("incomplete visibility experiment")
    n = study.n
    m = len(study.query)
    modes = visibility.SCENARIOS
    q = len(reduced[modes[0]]) - (n + m)
    if q < 1 or any(x.shape != (n + m + q, study.x.shape[1]) for x in reduced.values()):
        raise ValueError("unaligned reduced matrices")
    # Frozen study forecasts have no dependence on query composition.
    # New patients do not enter the calibration step, even without labels.
    all_rows = np.vstack([study.query, *[reduced[k][n : n + m] for k in modes]])
    all_queries = np.vstack([reduced[k][n + m :] for k in modes])
    rich = predict(replace(study, query=np.vstack([all_rows, all_queries])), model)
    full, partial = rich[:m], rich[m : len(all_rows)]
    direct = rich[len(all_rows) :]
    results = {}
    info = {}
    for j, mode in enumerate(modes):
        x = reduced[mode]
        observed = direct[j * q : (j + 1) * q]
        mapping = bridge.Bridge.fit(x[n : n + m], full, partial[j * m : (j + 1) * m])
        upper = None if study.outcome == "continuous" else study.unit
        estimates = mapping.apply(x[n + m :], observed, upper=upper)
        estimates["reduced"] = predict(replace(study, x=x[:n], query=x[n + m :]), model)
        results[mode] = estimates
        info[mode] = {
            "effect_slope": mapping.effect.response_slope,
            "level_slope": mapping.level.response_slope,
            "effect_df": mapping.effect.complexity,
            "level_df": mapping.level.complexity,
        }
    return results, info


def work(item, reduced, model, *, k=REGRESSION):
    old = training(item.study, k)
    results, diagnostic = forecast(old, reduced, model)
    # Only the complete reference gets new patients' unredacted notes.
    baseline = replace(old, query=item.study.query)
    complete = extra_panel.predict(baseline, model)
    means = extra_panel.means(baseline)
    values = {}
    for key, d in results.items():
        d.update(complete=complete, means=means)
        for method, x in d.items():
            values[key + "_" + method] = x
    if any(
        v.shape != (len(item.study.query), 2) or not np.isfinite(v).all()
        for v in values.values()
    ):
        raise ValueError("incomplete forecast")
    return values, diagnostic


def scores(path, key, identity, item, reduced, model, *, summarize):
    binary = path.with_suffix(".npz")
    observed = metrics.fingerprint(item)
    if not path.exists() and not summarize:
        values, info = work(item, reduced, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        with binary.open("wb") as f:
            np.savez(f, **values)
        payload = {
            "identity": identity,
            "key": list(key),
            "diagnostic": info,
            "forecast": digest(binary),
            "example": observed,
        }
        atomic(path, {"payload": payload, "check": checksum(payload)})
    record = json.loads(path.read_text())
    data = record["payload"]
    if (
        checksum(data) != record["check"]
        or data["key"] != list(key)
        or data["identity"] != identity
        or data["example"] != observed
        or data["forecast"] != digest(binary)
    ):
        raise ValueError("different inputs or archive")
    if not summarize:
        return []
    rows = []
    with np.load(binary, allow_pickle=False) as f:
        for mode in visibility.SCENARIOS:
            for method in METHODS:
                score = metrics.score(f[mode + "_" + method], item)
                rows.append(
                    {
                        **item.labels,
                        "visibility": mode,
                        "method": method,
                        **data["diagnostic"][mode],
                        "n": REGRESSION,
                        "pairing": clean_panel.N - REGRESSION,
                        **score,
                    }
                )
    return rows


def report(path, case):
    import pandas as pd

    data = pd.DataFrame(case)
    expected = set(product(DEVELOP, LAWS, ENDPOINTS, visibility.SCENARIOS, METHODS))
    keys = ["cohort", "law", "ot", "visibility", "method"]
    if (
        len(data) != len(expected)
        or set(data[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("missing contrasts")
    path.mkdir(parents=True, exist_ok=True)
    data.to_csv(path / "cases.csv.gz", index=False)
    primary = ["ot", "visibility", "method"]
    for k, extra in (("overall", []), ("law", ["law"]), ("cohort", ["cohort"])):
        metrics.summary(data, primary + extra).to_csv(path / (k + ".csv"), index=False)
    omit = [
        metrics.summary(data[data.cohort != j], primary).assign(omit=j) for j in DEVELOP
    ]
    pd.concat(omit).to_csv(path / "omit.csv", index=False)


def run(a):
    if bool(a.indices) == bool(a.report):
        raise ValueError("fit some populations or summarize all")
    if digest(a.history / "regression.npz") != PROJECTION:
        raise ValueError("treatment model changed")
    model = network.load(a.history / "regression.npz")
    start = time.perf_counter()
    results = []
    for i in a.indices or range(len(DEVELOP)):
        spec = identity(a, i)
        filename = DEVELOP[i] + ".npz"
        with np.load(a.clean / filename, allow_pickle=False) as f:
            rows = f["rows"]
        raw, columns, _ = clean_panel.inputs(i, folder=a.clean, root=a.root)
        z, _ = visibility.read(a.features / filename, visibility.files(a, i), rows)
        full = z.pop("full")

        def design(j, i=i, raw=raw, columns=columns, full=full):
            if i != j:
                raise ValueError("wrong population")
            return raw, columns, {"rich": full}

        for item in clean_panel.studies(i, views=("rich",), reader=design):
            key = (i, item.labels["law"], item.labels["ot"])
            path = a.out / DEVELOP[i] / (key[1] + "_" + key[2] + ".json")
            results.extend(
                scores(path, key, spec, item, z, model, summarize=a.report is not None)
            )
            print(*key, round(time.perf_counter() - start, 2), flush=True)
    if a.report:
        report(a.report, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    visibility.paths(p)
    p.add_argument("out", type=Path)
    p.add_argument("--features", type=Path, default=Path("lab/reader_work/visible"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--indices", type=int, nargs="+", choices=range(6))
    p.add_argument("--report", type=Path)
    run(p.parse_args())
