"""Evaluate point estimates on a separately authored, visible development suite.

Only the four public Tier 1 source files in SOURCES are needed. No locked
studies are imported. No patient record, response or vector is exported here.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.api import Estimator

from .development import Example
from .metrics import score, summary

SOURCES = {
    "schema": "51138842b0c8e2221c07e2345872a408f6880fb26a3cf367e8633d4633a4ca67",
    "dgp_core": "2db6f564934cf450621593e4d691706c005505ff2d138649c959b02a21b4fbac",
    "oracles": "42ff2c82a8e829cb46d52030c07fec1ad38b7d811a7ed0a6b30badbe636d0eff",
    "tier1_dev": "44377da1426ccda04586499eec3c94642669053b54b452dd18cc9b036f2d85a5",
}


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def source(root):
    import importlib
    import sys

    directory = root.resolve() / "swarm_bench_v1"
    if {p.name for p in directory.glob("*.py")} != {name + ".py" for name in SOURCES}:
        raise ValueError("provide an isolated directory with only the four development files")
    for name, expected in SOURCES.items():
        if digest(directory / (name + ".py")) != expected:
            raise ValueError("different development suite")
    # Define a private namespace to prevent installed packages shadowing it.
    from types import ModuleType

    parent = "_open_studies_swarm_v1"
    if parent in sys.modules:
        raise RuntimeError("development suite already imported")
    module = ModuleType(parent)
    module.__path__ = [str(directory)]
    sys.modules[parent] = module
    return importlib.import_module(parent + ".tier1_dev")


def _series(patient):
    return {
        str(j) + "." + name: values
        for j, table in enumerate([patient.labs, patient.vitals, patient.pros])
        for name, values in table.items()
        if len(values)
    }


def _notes(patient):
    return [{"day_from_index": n.day, "text": n.text} for n in patient.notes]


def inputs(s):
    """Strip names, IDs and metadata using an allowlist of factual inputs."""
    base = {"treatment": s.A_ctx, "y": s.Y_ctx, "endpoint": s.outcome_type}
    data = {}
    if s.X_manual_ctx is not None and s.X_manual_ctx.shape[1]:
        data["x"] = (s.X_manual_ctx, s.X_manual_q)
    if s.histories_ctx is not None:
        for key, transform in (("notes", _notes), ("series", _series)):
            context = [transform(p) for p in s.histories_ctx]
            if any(context):
                data[key] = (context, [transform(p) for p in s.histories_q])
    return base, data


def options(base, data):
    def case(keys):
        return {
            **base,
            **{key: v for k in keys for key, v in zip([k, "query_" + k], data[k], strict=True)},
        }

    yield "all", case(data)
    if len(data) > 1:
        for name in data:
            yield name, case([name])
    if "notes" in data:
        yield "expanded", case(data)


def infer(model, study):
    # Never route on a benchmark label or a variable name.
    base, data = inputs(study)
    outputs = {}
    for name, kwargs in options(base, data):
        active = model.with_local_vocabulary().with_quantities() if name == "expanded" else model
        result = active.predict(**kwargs)
        p = np.column_stack([result["mu0"], result["mu1"]])
        np.testing.assert_allclose(result["cate"], p[:, 1] - p[:, 0])
        np.testing.assert_allclose(result["ate"], np.mean(p[:, 1] - p[:, 0]))
        p.setflags(write=False)
        outputs[name] = p
    # Supply a factual-only schema for the scorer.
    schema, _ = model.study(
        **base, x=np.zeros((len(base["y"]), 1)), query_x=np.zeros((len(outputs["all"]), 1))
    )
    means = [schema.y[schema.a == j].mean() for j in (0, 1)]
    outputs["unadjusted"] = np.broadcast_to(means, outputs["all"].shape)
    outputs["pooled"] = np.full_like(outputs["all"], schema.y.mean())
    return schema, outputs, sorted(data)


def evaluate(suite, model, index):
    spec = suite.get_tier1_specs("full_dev")[index]
    # Recreate the response means only after all predictions for the
    # study have been frozen. No adapter ever receives a StudySpec.
    study = suite.build_tier1_study(spec)[0]
    study.validate()
    before = study.input_digest()
    schema, outputs, views = infer(model, study)
    hashes = {
        k: hashlib.sha256(np.asarray(v, dtype="<f8").tobytes()).hexdigest()
        for k, v in outputs.items()
    }
    observed, truth = suite.build_tier1_study(spec)
    if before != study.input_digest() or before != observed.input_digest():
        raise ValueError("study inputs changed")
    target = np.column_stack([truth.mu0_q, truth.mu1_q])
    np.testing.assert_allclose(truth.cate_q, target[:, 1] - target[:, 0], atol=1e-6, rtol=1e-6)
    scale = 1.0 if schema.outcome == "binary" else float(schema.y.std())
    ex = Example(schema, target, scale, {})
    labels = {
        "index": index,
        "ot": schema.outcome,
        "study": truth.study_id,
        "regime": truth.regime,
        "modality": truth.modality,
        "measures": "+".join(views),
        "n": schema.n,
        "q": len(target),
        "unit": scale,
    }
    return [{**labels, "method": k, "sha": hashes[k], **score(v, ex)} for k, v in outputs.items()]


def run(a):
    suite = source(a.source)
    if digest(a.bundle / "model.json") != a.frozen:
        raise ValueError("incorrect bundle")
    start = time.monotonic()
    count = len(suite.get_tier1_specs("full_dev"))
    if count != 37:
        raise ValueError("unexpected study count")
    if a.part is not None:
        if not 0 <= a.part < a.parts:
            raise ValueError("invalid worker index")
        a.out.mkdir(exist_ok=True, parents=True)
        model = Estimator.load(a.bundle)
        for i in range(a.part, count, a.parts):
            path = a.out / f"case_{i}.json"
            if path.exists():
                raise FileExistsError(path)
            vals = evaluate(suite, model, i)
            path.write_text(
                json.dumps({"results": vals, "bundle": a.frozen}, allow_nan=False) + "\n"
            )
            print(i, len(vals), round(time.monotonic() - start, 1), flush=True)
        return
    rows = []
    for i in range(count):
        val = json.loads((a.out / f"case_{i}.json").read_text())
        if val["bundle"] != a.frozen or any(r["index"] != i for r in val["results"]):
            raise ValueError("inconsistent results")
        rows.extend(val["results"])
    f = pd.DataFrame(rows)
    if f.duplicated(["study", "method"]).any() or (f.method == "all").sum() != count:
        raise ValueError("incomplete results")
    for label, group in (
        ("broad", []),
        ("source", ["modality"]),
        ("detail", ["index", "study", "measures"]),
    ):
        summary(f, ["ot", "method", *group]).to_csv(a.out / (label + ".csv"), index=False)
    f.to_csv(a.out / "moments.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", nargs="?", type=int)
    p.add_argument("--bundle", type=Path, default=Path("lab/release"))
    p.add_argument("--frozen", required=True)
    p.add_argument("--source", type=Path, default=Path("lab/other/benchmarks"))
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("lab/other/results"))
    run(p.parse_args())
