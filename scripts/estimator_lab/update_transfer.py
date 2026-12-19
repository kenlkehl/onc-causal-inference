"""Paired exploratory transfer of factual treatment updates, independent of representation fitting."""

import argparse
import io
import json
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import (
    balancing,
    common_product,
    contrast,
    directional,
    guided,
    joint_balance,
)

from . import align_means, metrics, study_updates, transport_records
from . import transport_eval as base
from . import transport_trial as trial
from .confirm_models import digest
from .development import Example
from .extra_panel import checksum, put
from .reader_panel import atomic
from .transport_replay import HISTORICAL

READERS = ("both", "structured")
METHODS = study_updates.METHODS
CONTRASTS = (
    ("direction", "reference"),
    ("joint_half", "reference"),
    ("combined", "reference"),
    ("joint_half", "pair_half"),
    ("higher", "reference"),
    ("joint", "reference"),
)
POLICIES = ("randomized", "selected")


def protocol(a, groups):
    old = base.protocol(a, groups)
    if (
        checksum(old) != HISTORICAL
        or json.loads((a.home / "protocol.json").read_text()) != old
    ):
        raise ValueError("different base experiment")
    files = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (
                align_means,
                study_updates,
                balancing,
                common_product,
                contrast,
                directional,
                guided,
                joint_balance,
            )
        ],
    ]
    return {
        "name": "update-transfer-v1",
        "device": a.device,
        "source": HISTORICAL,
        "code": {p.name: digest(p) for p in files},
        "methods": list(METHODS),
        "readers": list(READERS),
        "contrasts": [list(c) for c in CONTRASTS],
        "baseline": {
            f"{i}_{r}": digest(a.home / f"block_{i}_{r}.json")
            for i in range(len(groups))
            for r in range(base.REPEATS)
        },
    }, old


def forecast(study, weights, device, *, estimate=study_updates.estimate):
    n = len(study.query)
    order = np.random.default_rng([201015, study.n, n]).permutation(n)
    forecasts, meta = estimate(
        replace(study, query=study.query[order]), weights, device=device
    )
    if set(forecasts) != set(METHODS) or any(
        p.shape != (n, 2) or not np.isfinite(p).all() for p in forecasts.values()
    ):
        raise ValueError("incomplete forecasts")
    undo = np.argsort(order)
    return {k: v[undo] for k, v in forecasts.items()}, meta


def paired(study, obs, internal, view, forecasts, original):
    rows = []
    if not 0 < internal < len(study.query):
        raise ValueError("invalid split")
    for origin, idx in zip(
        base.SPLITS, (slice(None, internal), slice(internal, None)), strict=True
    ):
        ex = Example(
            replace(study, query=study.query[idx]), obs.target[idx], obs.unit, {}
        )
        (archived,) = [
            r for r in original if r["method"] == view and r["origin"] == origin
        ]
        for method in METHODS:
            result = metrics.score(forecasts[method][idx], ex)
            if method == "reference":
                np.testing.assert_allclose(
                    list(result.values()),
                    [archived[k] for k in result],
                    atol=2e-7,
                    rtol=1e-5,
                    err_msg="did not reproduce original scores",
                )
            if study.outcome == "rmst":
                for key in ("dave", "dmse", "cmse", "tmse", "ccalsq", "tcalsq"):
                    result[key + "_days2"] = result[key] * obs.unit**2
            rows.append({"method": method, "origin": origin, **result})
    return rows


def validate(path, frozen, key):
    result = json.loads(path.read_text())
    if (
        result["id"] != frozen
        or result["key"] != list(key)
        or digest(path.with_suffix(".npz")) != result["predictions"]
    ):
        raise ValueError("inputs, identity or outputs changed")
    observed = result["results"]
    if len(observed) != len(METHODS) * len(base.SPLITS) or {
        (row["origin"], row["method"]) for row in observed
    } != set(product(base.SPLITS, METHODS)):
        raise ValueError("missing method")
    for row in observed:
        if abs(row["dmse"] - row["dave"] - row["dcmse"]) > 1e-9:
            raise ValueError("decomposition")
    return result


def target(a, key):
    i, r, view, law, policy, ot = key
    return a.out / f"block_{i}_{r}" / f"{view}_{law}_{policy}_{ot}.json"


def simulate(a, i, r, s, raw, views, weights):
    parent = base.validated(
        json.loads((a.home / f"block_{i}_{r}.json").read_text()), HISTORICAL, i, r
    )
    archive = {
        (
            case["design"]["law"],
            case["sample"]["assignment"],
            case["sample"]["ot"],
        ): case
        for case in parent["cases"]
    }
    seed = r * 6 + i
    done = 0
    start = time.monotonic()
    for law in trial.LAWS:
        mechanism = trial.make(raw, s.n, seed, law)
        for policy, ot in product(POLICIES, ENDPOINTS):
            obs = trial.observe(mechanism, s.n, seed, ot, policy == "selected")
            original = archive[law, policy, ot]
            if checksum(original["design"]) != checksum(mechanism.labels) or checksum(
                original["sample"]
            ) != checksum(obs.labels):
                raise ValueError("different study")
            for view in READERS:
                key = (i, r, view, law, policy, ot)
                path = target(a, key)
                done += 1
                if path.exists():
                    validate(path, a.frozen, key)
                    continue
                study = base.factual(views[view], s.n, obs, ot)
                predictions, metadata = forecast(study, weights, a.device)
                path.parent.mkdir(parents=True, exist_ok=True)
                buf = io.BytesIO()
                np.savez(buf, **predictions)
                binary = path.with_suffix(".npz")
                binary.write_bytes(buf.getvalue())
                scores = paired(
                    study, obs, s.internal, view, predictions, original["values"]
                )
                record = {
                    "id": a.frozen,
                    "key": list(key),
                    "predictions": digest(binary),
                    "info": metadata,
                    "results": scores,
                    "labels": {
                        **mechanism.labels,
                        **obs.labels,
                        "n_common": len(mechanism.labels["common"]),
                    },
                }
                atomic(path, record)
                validate(path, a.frozen, key)
                print(
                    i,
                    r,
                    done,
                    view,
                    law,
                    policy,
                    ot,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )


def summarize(a, groups):
    import pandas as pd

    rows = []
    diagnostics = []
    for i, s in enumerate(groups):
        for r, view, law, policy, ot in product(
            range(base.REPEATS), READERS, trial.LAWS, POLICIES, ENDPOINTS
        ):
            key = (i, r, view, law, policy, ot)
            cell = validate(target(a, key), a.frozen, key)
            shared = {
                "index_family": i,
                "family": s.family,
                "rep": r,
                "n": s.n,
                "view": view,
                **cell["labels"],
            }
            rows.extend({**shared, **v} for v in cell["results"])
            diagnostics.append({**shared, **cell["info"]})
    df = pd.DataFrame(rows)
    a.report.mkdir(exist_ok=True, parents=True)
    df.to_csv(a.report / "cases.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(a.report / "evidence.csv", index=False)
    for name, keys in [
        ("overall", []),
        ("assignment", ["assignment"]),
        ("law", ["law"]),
        ("order", ["order"]),
        ("common", ["assignment", "n_common"]),
        ("family", ["family"]),
        ("censor", ["censor"]),
    ]:
        metrics.summary(df, ["origin", "ot", "view", "method", *keys]).to_csv(
            a.report / f"{name}.csv", index=False
        )
    changes = []
    for (origin, ot, view), sub in df.groupby(["origin", "ot", "view"]):
        for i in range(len(groups)):
            for sample, mask in [
                ("only", sub.index_family == i),
                ("omit", sub.index_family != i),
            ]:
                means = metrics.summary(sub[mask]).set_index("method")
                for left, right in CONTRASTS:
                    diff = means.loc[left, "cate":] - means.loc[right, "cate":]
                    changes.append(
                        dict(
                            origin=origin,
                            ot=ot,
                            view=view,
                            sample=sample,
                            index=i,
                            new=left,
                            old=right,
                            **diff.to_dict(),
                        )
                    )
    pd.DataFrame(changes).to_csv(a.report / "changes.csv", index=False)
    print("paired", len(df), "rows", flush=True)


def run(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    groups = transport_records.populations(a.root)
    current, old = protocol(a, groups)
    lock = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report:
            raise ValueError("freeze first")
        a.out.mkdir(exist_ok=True, parents=True)
        put(lock, current)
        print(checksum(current), flush=True)
        return
    if checksum(current) != a.frozen or json.loads(lock.read_text()) != current:
        raise ValueError("inputs changed")
    if a.report:
        if a.indices:
            raise ValueError("summarize all populations")
        return summarize(a, groups)
    if not a.indices:
        raise ValueError("missing indices")
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.23)
    matrix = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    columns = json.loads((a.root / "manifest.json").read_text())["documented_columns"][
        :70
    ]
    weights = network.load(base.projection(a.models))
    for i in a.indices:
        s = groups[i]
        inputs, meta = base.read(a, i, s, old["representation"])
        if checksum(meta) != old["features"][i]:
            raise ValueError("different inputs")
        raw = matrix[s.rows, :70]
        views = base.views(raw, columns, inputs, i)
        for r in a.repeats:
            simulate(a, i, r, s, raw, views, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--repeats", nargs="+", type=int, default=[0, 1], choices=range(2))
    p.add_argument("--report", type=Path)
    run(p.parse_args())
