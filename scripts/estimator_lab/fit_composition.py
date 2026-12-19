"""Choose and evaluate a study mixture with one randomized response per query."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oci.learned_study import composition, levels

from . import observed_components as base
from .confirm_models import digest
from .history_episodes import Source

NAMES = ("ensemble", "paired", "onNotes")


def read_blocks(a):
    source = Source(a.histories, a.root)
    paths = []
    manifest = {}
    for family, names in [("neural", NAMES[1:]), ("ensemble", NAMES[:1])]:
        key = a.directory / family
        c = argparse.Namespace(
            regression=a.regression, models=a.models, neural=None if family == "ensemble" else names
        )
        expected = base.setup(c, source)
        if json.loads((key / "setup.json").read_text()) != expected:
            raise ValueError("invalid learner or source")
        manifest[family] = hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()
        paths.append((family, key, names))
    meta = []
    grams, targets = [], []
    for i in range(base.N):
        episode, sha, held = base.batch(source, i)
        s = episode.context
        vals = {}
        ok = True
        for family, key, names in paths:
            with np.load(key / f"{i}.npz", allow_pickle=False) as data:
                if (
                    str(data["setup"]) != manifest[family]
                    or str(data["identity"]) != sha
                    or bool(data["held"]) != held
                    or str(data["endpoint"]) != s.outcome
                    or int(data["n"]) != s.n
                ):
                    raise ValueError("learner inputs changed")
                if bool(data["support"]):
                    for name in names:
                        vals[name] = data[name]
                else:
                    ok = False
                    if s.outcome != "rmst":
                        raise ValueError("unexpected loss of support")
        meta.append({"index": i, "held": held, "endpoint": s.outcome, "n": s.n, "support": ok})
        if ok:
            m = np.stack([vals[name] for name in NAMES], -1)
            g, h = composition.statistics(m, s, episode.assigned, episode.response)
            grams.append(g)
            targets.append(h)
    return pd.DataFrame(meta), np.stack(grams), np.stack(targets), manifest


def analyze(meta, grams, targets):
    context = meta.loc[meta.support].reset_index(drop=True)
    if len(grams) != len(context) or len(targets) != len(context):
        raise ValueError("inconsistent trial and feature counts")
    scores = []
    params = {}
    fixed = {v: levels.one(len(NAMES), i) for i, v in enumerate(NAMES)}
    for endpoint in ("binary", "continuous", "rmst"):
        rows = context.endpoint == endpoint
        train = np.asarray(rows & ~context.held)
        if not train.any() or not (rows & context.held).any():
            raise ValueError("missing cohort")
        w = composition.fit(grams[train], targets[train])
        params[endpoint] = w.tolist()
        for label, coeff in {**fixed, "swap": composition.swap(len(NAMES)), "mixed": w}.items():
            # No reuse of the tuning outcomes to update the candidate learners.
            losses = composition.loss(
                grams[rows], targets[rows], coeff, reference=fixed["ensemble"]
            )
            for k, row in enumerate(context[rows].itertuples()):
                midpoint, contrast = losses[k]
                scores.append(
                    {
                        "index": row.index,
                        "held": row.held,
                        "endpoint": endpoint,
                        "method": label,
                        "patient": contrast[0],
                        "population": contrast[1],
                        "arm": midpoint[0] + 0.25 * contrast[0],
                        "arm_average": midpoint[1] + 0.25 * contrast[1],
                    }
                )
    return params, pd.DataFrame(scores)


def write(a):
    meta, grams, targets, config = read_blocks(a)
    weights, score = analyze(meta, grams, targets)
    cfg = {
        "version": 1,
        "hashes": config,
        "weights": weights,
        "names": list(NAMES),
        "inputs": {v: digest(a.models / v / "best.pt") for v in NAMES[1:]},
        "estimator": digest(a.regression),
        "ridge": composition.RIDGE,
    }
    cfg["code"] = {
        f.name: digest(f)
        for f in [Path(__file__), Path(levels.__file__), Path(composition.__file__)]
    }
    keys = ["patient", "population", "arm", "arm_average"]
    s = score.groupby(["held", "endpoint", "method"])
    report = pd.concat(
        [s.size().rename("cases"), s[keys].mean(), s[keys].sem().add_suffix("_se")], axis=1
    )
    print(meta.groupby(["endpoint", "held"]).support.agg(["count", "sum"]))
    print(report.round(6).to_string())
    a.out.mkdir(parents=True, exist_ok=False)
    meta.to_csv(a.out / "studies.csv", index=False)
    score.to_csv(a.out / "loss.csv", index=False)
    report.to_csv(a.out / "summary.csv")
    (a.out / "settings.json").write_text(
        json.dumps(cfg, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--models", type=Path, default=Path("lab/learners"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--histories", type=Path, default=Path("lab/histories/contexts"))
    p.add_argument("--regression", type=Path, default=Path("lab/release/regression.npz"))
    write(p.parse_args())
