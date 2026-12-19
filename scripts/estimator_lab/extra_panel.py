"""Freeze readers before generating outcomes for the extra text comparison.

Features are materialized and hashed first. Within each condition the only
object sent to the estimator is a Study. Simulated truth and study identities
are used separately by the scoring code. This is a reproducibility check,
not a secure enclave.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.pseudo import working_response

from .confirm_models import digest
from .extra_histories import FRESH, N, Q, locate
from .extra_studies import cases
from .metrics import score, summary


def put(path, obj):
    with path.open("x") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n")


def checksum(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def record(a, i, model):
    key, rows = locate(a.root)[i]
    ref = a.histories / key / "records.npz"
    with np.load(ref, allow_pickle=False) as f:
        if str(f["reader"]) != model or int(f["n"]) != N or str(f["split"]) != "extra":
            raise ValueError("changed comparator")
        np.testing.assert_array_equal(f["patients"], rows)
        x = f["comparator"]
        tokenizer = str(f["sha"])
    features = a.features / (key + ".npz")
    allow = {"primary", "alternative"}
    with np.load(features, allow_pickle=False) as f:
        if set(f.files) != (allow | {"patients", "n", "tokenizer", "reader"}):
            raise ValueError("incorrect reader file")
        if int(f["n"]) != N or str(f["tokenizer"]) != tokenizer:
            raise ValueError("changed text")
        np.testing.assert_array_equal(rows, f["patients"])
        custom = str(f["reader"])
        views = {k: f[k] for k in sorted(allow)}
    views["reference"] = x
    if not all(
        t.ndim == 2 and t.shape[0] == N + Q and t.shape[1] >= 1 and np.isfinite(t).all()
        for t in views.values()
    ):
        raise ValueError("invalid views")
    meta = {
        "cohort": key,
        "standard": digest(ref),
        "learned": digest(features),
        "version": custom,
        "tokenizer": tokenizer,
        "dims": {k: b.shape[1] for k, b in views.items()},
    }
    return rows, views, meta


def protocol(a):
    from oci.estimator_lab import study

    from . import extra_histories, extra_studies, metrics

    code = [
        Path(__file__),
        Path(extra_histories.__file__),
        Path(extra_studies.__file__),
        Path(metrics.__file__),
    ]
    code.extend(sorted(Path(study.__file__).parent.glob("*.py")))
    files = {p.name: digest(p) for p in code}
    standard = digest(a.bundle / "model.json")
    groups = [record(a, i, standard)[2] for i in range(len(FRESH))]
    for field in ("version", "tokenizer"):
        if len({g[field] for g in groups}) != 1:
            raise ValueError("reader changes between evaluations")
    return {
        "reader": standard,
        "model": digest(a.bundle / "regression.npz"),
        "n": N,
        "q": Q,
        "groups": groups,
        "code": files,
    }


def freeze(a):
    obj = protocol(a)
    a.out.mkdir(parents=True, exist_ok=False)
    put(a.out / "protocol.json", obj)
    print(checksum(obj), flush=True)


def load(a):
    obj = json.loads((a.out / "protocol.json").read_text())
    if checksum(obj) != a.frozen or obj != protocol(a):
        raise ValueError("changed evaluation input")
    return obj


def means(study):
    y, support = working_response(study)
    if not all(support):
        raise ValueError("insufficient follow-up")
    return np.tile([y[study.a == arm].mean() * study.unit for arm in (0, 1)], (len(study.query), 1))


def predict(study, model):
    out = network.predict(study, model)
    return np.column_stack([out["mu0"], out["mu1"]])


def run(a):
    start = time.monotonic()
    info = load(a)
    weights = network.load(a.bundle / "regression.npz")
    table = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    for i in a.indices:
        dest = a.out / (FRESH[i] + ".json")
        if dest.exists():
            if json.loads(dest.read_text())["protocol"] != a.frozen:
                raise ValueError("changed predictions")
            continue
        rows, views, meta = record(a, i, info["reader"])
        if meta != info["groups"][i]:
            raise ValueError("changed reader")
        raw = table[rows]
        # A separate, explicitly labeled structured-input comparison.
        views["structured"] = raw[:, np.random.default_rng(3908 + i).permutation(raw.shape[1])]
        results = []
        for ex in cases(i, raw, views):
            values = predict(ex.study, weights)
            results.append({**ex.labels, **score(values, ex)})
            if ex.labels["method"] == "reference":
                results.append({**ex.labels, "method": "arm_means", **score(means(ex.study), ex)})
            if len(results) % 30 == 0:
                print(i, len(results), round(time.monotonic() - start, 1), flush=True)
        tmp = dest.with_suffix(".partial")
        put(tmp, {"protocol": a.frozen, "cohort": FRESH[i], "cases": results})
        tmp.replace(dest)


def report(a):
    import pandas as pd

    load(a)
    values = []
    for i, key in enumerate(FRESH):
        data = json.loads((a.out / (key + ".json")).read_text())
        if data["cohort"] != key or data["protocol"] != a.frozen or len(data["cases"]) != 150:
            raise ValueError("missing responses")
        if any(d["index"] != i for d in data["cases"]):
            raise ValueError("patient mismatch")
        values.extend(data["cases"])
    t = pd.DataFrame(values)
    keys = ["index", "law", "ot", "confounded"]
    if t.duplicated(keys + ["method"]).any() or t.groupby(keys).size().ne(5).any():
        raise ValueError("incomplete or paired incorrectly")
    if t.groupby(keys[:-1])[["dvar", "cvar", "tvar"]].std().max().max() > 1.0e-10:
        raise ValueError("different potential means")
    a.report.mkdir(parents=True, exist_ok=False)
    t.to_csv(a.report / "cases.csv", index=False)
    for label, cols in [
        ("overall", []),
        ("assignment", ["confounded"]),
        ("order", ["law"]),
        ("cohort", ["index"]),
        ("both", ["law", "confounded"]),
    ]:
        summary(t, ["ot", "method", *cols]).to_csv(a.report / (label + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--bundle", type=Path, default=Path("research_models/study_effects"))
    p.add_argument("--histories", type=Path, default=Path("lab/extra"))
    p.add_argument("--features", type=Path, default=Path("lab/extra_views"))
    p.add_argument("--indices", type=int, choices=range(8), nargs="+", default=list(range(8)))
    p.add_argument("--frozen")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if not a.frozen:
        if a.report:
            p.error("need a frozen evaluation")
        freeze(a)
    elif a.report:
        report(a)
    else:
        run(a)
