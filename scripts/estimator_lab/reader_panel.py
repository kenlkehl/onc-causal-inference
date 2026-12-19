"""Paired development scoring of new representations, keeping predictions blind.

Representations are complete feature matrices before any outcomes are generated.
Decoder diagnostics are strictly post-hoc measurements on synthetic data.
"""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import numpy as np

from oci.estimator_lab import adaptive, network

from . import clean_panel, measurement_probe, metrics
from .confirm_models import digest
from .extra_panel import means
from .history import DEVELOP
from .transport_eval import PROJECTION

N = clean_panel.N


def estimate(study, model):
    """Every component and combination sees only the same factual study."""
    bank = adaptive.candidates(study)
    if not all(bank.support):
        raise ValueError("insufficient support")
    w = network.channel_weights(bank.features, model)
    flat = np.ones_like(w) / w.shape[1]
    pred = {
        "selected": network.combine(study, bank, w),
        "flat": network.combine(study, bank, flat),
        "means": means(study),
    }
    for col, name in enumerate(adaptive.NAMES):
        pred[name] = bank.output[:, :, col]
    return pred, w


def canonical(x, n):
    """Imputation and missingness indicators for measurement probes only."""
    valid = np.isfinite(x)
    center = np.nansum(x[:n], 0) / np.maximum(1, valid[:n].sum(0))
    missing = ~valid[:n].all(0)
    return np.column_stack([np.where(valid, x, center), valid[:, missing]])


def probe(i, raw, names, values):
    terms = measurement_probe.factors(i, raw, names)
    for tag, x in values.items():
        dense = canonical(x, N)
        yield (
            tag,
            list(clean_panel.probes(i, raw, names, {tag: dense}, [tag])),
            list(measurement_probe.visit(dense, terms, N)),
        )


def load(i, paths):
    key = DEVELOP[i]
    with np.load(Path("lab/clean") / (key + ".npz"), allow_pickle=False) as f:
        ids = f["rows"]
    measurements = {}
    version = {}
    for p in paths:
        path = p / (key + ".npz")
        with np.load(path, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], ids)
            if "group" in f.files and str(f["group"]) != "develop":
                raise ValueError("not the development group")
            suffix = digest(path)
            for name in f.files:
                if not (name.startswith(("learned_", "view_")) or name == "numkm"):
                    continue
                x = f[name]
                if name in measurements:
                    raise ValueError("ambiguous channel " + name)
                if (
                    x.ndim != 2
                    or len(x) != len(ids)
                    or np.isinf(x).any()
                    or not np.isfinite(x[:N]).any()
                ):
                    raise ValueError("invalid patient representation")
                measurements[name] = x
                version[name] = suffix
    if "numkm" in measurements:
        x = measurements["numkm"]
        measurements["present"] = np.isfinite(x).astype(float)
        version["present"] = version["numkm"]
    return measurements, version


def payload(i, paths, models):
    matrices, version = load(i, paths)
    loaded = {}
    tags = {}
    for view in models:
        parts = view.split("+")
        loaded[view] = np.column_stack([matrices[k] for k in parts])
        tags[view] = [version[k] for k in parts]
    return loaded, tags


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(obj, allow_nan=False, default=lambda a: a.item()))
    temp.replace(path)


def run(a):
    start = time.monotonic()
    if digest(a.model) != PROJECTION:
        raise ValueError("study estimator changed")
    model = network.load(a.model)
    for i in a.indices:
        views, versions = payload(i, a.paths, a.views)
        raw, names, _ = clean_panel.inputs(i)
        folder = a.output / DEVELOP[i]
        for tag, x in views.items():
            identifier = sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
            spec = {
                "name": tag,
                "inputs": versions[tag],
                "matrix": identifier,
                "predictor": PROJECTION,
            }

            def reader(j, values=x, i=i, raw=raw, names=names):
                if i != j:
                    raise ValueError("mismatched cohort")
                return raw, names, {"prepared": values}

            target = folder / (tag + ".json")
            diag = folder / (tag + ".probes.json")
            for existing in (target, diag):
                if (
                    existing.exists()
                    and json.loads(existing.read_text())["spec"] != spec
                ):
                    raise ValueError("different inputs in cache")
            if not a.probes and not target.exists():
                scores = []
                for ex in clean_panel.studies(i, ("prepared",), reader=reader):
                    pred, w = estimate(ex.study, model)
                    labels = {**ex.labels, "view": tag}
                    scores.append(
                        {
                            "labels": labels,
                            "sha": metrics.fingerprint(ex),
                            "weights": w.tolist(),
                            "responses": sha256(
                                ex.target.tobytes()
                                + ex.study.y.tobytes()
                                + ex.study.a.tobytes()
                            ).hexdigest(),
                            "scores": {
                                k: metrics.score(y, ex) for k, y in pred.items()
                            },
                        }
                    )
                    print(
                        i,
                        tag,
                        len(scores),
                        round(time.monotonic() - start, 1),
                        flush=True,
                    )
                atomic(target, {"spec": spec, "cases": scores, "order": adaptive.NAMES})
            # In a probe-only pilot no treatment observations or queries are fitted.
            if diag.exists():
                continue
            _, features, interactions = next(probe(i, raw, names, {"prepared": x}))
            if any(x["cohort"] != DEVELOP[i] for x in features):
                raise ValueError("mismatched diagnostic")
            atomic(
                folder / (tag + ".probes.json"),
                {"spec": spec, "features": features, "terms": interactions},
            )


def analyze(a):
    import pandas as pd

    keys = ["cohort", "law", "ot"]
    rows, channels, features, terms = [], [], [], []
    for i in a.indices:
        folder = a.output / DEVELOP[i]
        for tag in a.views:
            p = json.loads((folder / (tag + ".probes.json")).read_text())
            if p["spec"]["name"] != tag:
                raise ValueError("unexpected reader")
            features.extend({**r, "view": tag} for r in p["features"])
            terms.extend({**r, "view": tag, "cohort": DEVELOP[i]} for r in p["terms"])
            if a.probes:
                continue
            result = json.loads((folder / (tag + ".json")).read_text())
            if (
                len(result["cases"]) != 15
                or result["spec"] != p["spec"]
                or result["spec"]["predictor"] != PROJECTION
                or tuple(result["order"]) != adaptive.NAMES
            ):
                raise ValueError("incomplete cohort")
            for r in result["cases"]:
                w = np.asarray(r["weights"])
                if w.shape != (4, len(adaptive.NAMES)) or not np.allclose(
                    w.sum(1), 1.0
                ):
                    raise ValueError("invalid mixing weights")
                for m, v in r["scores"].items():
                    rows.append(
                        {**r["labels"], "method": m, "responses": r["responses"], **v}
                    )
                for j, name in enumerate(
                    ("level", "prognosis", "effect", "heterogeneity")
                ):
                    channels.append(
                        {
                            **r["labels"],
                            "channel": name,
                            **dict(zip(adaptive.NAMES, w[j], strict=True)),
                        }
                    )
    a.report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(features).to_csv(a.report / "features.csv", index=False)
    pd.DataFrame(terms).to_csv(a.report / "terms.csv", index=False)
    if a.probes:
        return
    df = pd.DataFrame(rows)
    if (
        df.duplicated(keys + ["method", "view"]).any()
        or df.groupby(keys)["responses"].nunique().max() != 1
        or df.groupby(keys).size().min() != len(a.views) * (3 + len(adaptive.NAMES))
    ):
        raise ValueError("unequal outcomes or missing comparisons")
    df.to_csv(a.report / "cases.csv", index=False)
    pd.DataFrame(channels).to_csv(a.report / "channels.csv", index=False)
    for name, extra in (("overall", []), ("cohort", ["cohort"]), ("law", ["law"])):
        cols = ["ot", "view", "method"] + extra
        metrics.summary(df, cols).to_csv(a.report / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=range(6))
    p.add_argument("--paths", type=Path, nargs="+", default=[])
    p.add_argument("--views", nargs="+", required=True)
    p.add_argument("--probes", action="store_true")
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        analyze(args)
    else:
        run(args)
