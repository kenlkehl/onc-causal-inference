"""Post hoc decomposition of the treatment intercept in binary zero-effect studies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import KFold

from . import group_studies, metrics
from . import projection_population as population
from . import projection_studies as trial

PLAN = "a4028f954246121411786936eef2335731edfa9e5207de15ee382f54252d8091"


def terms(x, a, y):
    """Replay only the two factual nuisance regressions, without the hybrid."""
    p = np.empty(len(a))
    m = np.empty(len(a))
    opts = {
        "max_iter": 80,
        "max_leaf_nodes": 7,
        "learning_rate": 0.08,
        "min_samples_leaf": 25,
        "l2_regularization": 4.0,
        "early_stopping": False,
        "random_state": 21,
    }
    for train, held in KFold(3, shuffle=True, random_state=918261).split(x):
        p[held] = (
            HistGradientBoostingClassifier(**opts)
            .fit(x[train], a[train])
            .predict_proba(x[held])[:, 1]
        )
        m[held] = (
            HistGradientBoostingRegressor(**opts)
            .fit(x[train], y[train])
            .predict(x[held])
        )
    p = p.clip(0.035, 0.965)
    r = a - p
    w = 1 / (p * (1 - p))
    return p, m, float((w * r) @ (y - m) / ((w * r) @ r))


def decompose(a, y, p, m, level, propensity, risk):
    """Use simulated probabilities only here, after fitting and computing the shift."""
    d = propensity - p
    g = risk - m
    r = a - p
    h = 1 / (p * (1 - p))
    scale = h / ((h * r) @ r)
    shared = scale @ (d * g)
    assignment = scale @ ((a - propensity) * g)
    response = scale @ (r * (y - risk))
    np.testing.assert_allclose(shared + assignment + response, level, atol=1e-10)
    return {
        "shared": shared,
        "assignment": assignment,
        "response": response,
        "noise": assignment + response,
        "propensity_mse": np.mean(d**2),
        "risk_mse": np.mean(g**2),
    }


def examples(root, index):
    pop = population.generate(index)
    for q in trial.identities("new", index, ("binary",)):
        if q["law"] != "zero":
            continue
        record = json.loads(trial.path(root, q).read_text())
        trial.validate(record, q, PLAN)
        observations = population.observe(pop, "binary", "zero", q["policy"])
        if group_studies.case_hash(observations) != record["result"]["condition"]:
            raise ValueError("changed outcomes")
        for view, x in pop.covariates.items():
            s = group_studies.fit_inputs(x, pop.n, observations, "binary")
            p, m, level = terms(s.x, s.a, s.y)
            evidence = record["result"]["estimates"][view]
            if (
                metrics.fingerprint(
                    trial.Example(s, observations.target, observations.unit, {})
                )
                != evidence["features"]
            ):
                raise ValueError("changed inputs")
            truth, _ = population.targets(pop, "binary", "zero")
            np.testing.assert_array_equal(truth[:, 0], truth[:, 1])
            e = pop.chance if q["policy"] == "observed" else np.full(pop.n, pop.rate)
            stats = decompose(s.a, s.y, p, m, level, e, truth[: pop.n, 0])
            scores = evidence["scores"]
            yield dict(
                site=index,
                view=view,
                policy=q["policy"],
                family=pop.family,
                n=pop.n,
                hybrid=scores["reference"]["dbias"],
                project=scores["project"]["dbias"],
                fixed=scores["fixed"]["dbias"],
                raw=level,
                **stats,
            )


def summarize(df):
    keys = ["site", "view", "policy"]
    expected = {
        (i, v, p)
        for i in range(population.SITES)
        for v in trial.VIEWS["new"]
        for p in trial.POLICIES
    }
    if (
        len(df) != len(expected)
        or set(df[keys].itertuples(index=False, name=None)) != expected
        or df.isna().any().any()
        or not np.isfinite(df.select_dtypes(include=np.number)).all().all()
    ):
        raise ValueError("incomplete nuisance replay")
    for row in df.itertuples():
        q = next(trial.identities("new", row.site, ("binary",)))
        if (
            row.family != q["family"]
            or row.n != population.CONTEXT[(row.site // 4) % 2]
        ):
            raise ValueError("inconsistent source population")
    np.testing.assert_allclose(df.raw, df.shared + df.noise, atol=1e-10)
    np.testing.assert_allclose(df.noise, df.assignment + df.response, atol=1e-10)
    loss = df[
        [
            "hybrid",
            "project",
            "fixed",
            "raw",
            "shared",
            "assignment",
            "response",
            "noise",
        ]
    ].pow(2)
    for source in ["propensity", "risk"]:
        loss[source] = df[source + "_mse"]
    group = ["family", "view", "policy"]
    return 100 * loss.groupby([df[k] for k in group]).mean().pow(0.5)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("out", type=Path)
    choice = arg.add_mutually_exclusive_group(required=True)
    choice.add_argument(
        "--indices", type=int, choices=range(population.SITES), nargs="+"
    )
    choice.add_argument("--report", action="store_true")
    a = arg.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.report:
        df = pd.concat(
            [pd.read_csv(a.out / f"site{i}.csv") for i in range(population.SITES)],
            ignore_index=True,
        )
        summary = summarize(df)
        summary.to_csv(a.out / "diagnostic.csv")
        print(
            "largest discrepancy from bounded constant",
            100 * (df.raw - df.fixed).abs().max(),
        )
    else:
        for i in a.indices:
            rows = pd.DataFrame(examples(a.root, i))
            rows.to_csv(a.out / f"site{i}.csv", index=False)
            print(i, len(rows), flush=True)
