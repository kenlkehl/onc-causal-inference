"""Reconstruct a richer forecast with limited pairs or unknown chart coverage."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import softmax

from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import history_mixture as mix
from oci.representation_lab import partial_history as bridge

from . import (
    calibration_bank,
    clean_panel,
    partial_compare,
    partial_export,
    visibility,
    visit_archive,
)
from .history import DEVELOP
from .metrics import score, summary
from .partial_export import MODES
from .visibility_eval import LAWS, REGRESSION

N = clean_panel.N
KNOWN = visibility.MODES
STUDIES = (*MODES, "uniform", "selected")
BUDGETS = (32, 128, 512, 1024)
REPEATS = 4


def assignments(counts, i):
    """For scoring only. No function fitting a prediction sees these choices."""
    n = len(counts) - N
    if n <= 0 or n % len(KNOWN) or np.min(counts) < 1:
        raise ValueError("need complete study and query profiles")
    rng = np.random.default_rng([738782, i])
    uniform = rng.permutation(n) % len(KNOWN)
    size = np.log1p(counts)
    z = (size[N:] - size[:N].mean()) / max(size[:N].std(), 0.05)
    probs = softmax(z[:, None] * np.array([-1.15, 0.4, -0.25, 1.0]), axis=1)
    dependent = np.sum(rng.random((n, 1)) > probs.cumsum(1)[:, :-1], axis=1)
    return {"uniform": uniform, "selected": dependent}


def choose(values, index):
    y = np.stack([values[k] for k in KNOWN], axis=1)
    if (
        index.shape != (len(y),)
        or index.dtype.kind not in "iu"
        or index.min() < 0
        or index.max() >= len(KNOWN)
    ):
        raise ValueError("missing score assignment")
    return y[np.arange(len(y)), index]


def gating(a, i, rows, counts):
    key = DEVELOP[i]
    z = visit_archive.read(
        a.cache / "develop" / (key + ".npz"),
        visit_archive.version(a, "develop", key),
        rows,
    )
    obs = {}
    for k in MODES:
        sub = z.select(partial_export.keep_mask(z, rows, k))
        np.testing.assert_array_equal(np.diff(sub.patients), counts[k])
        obs[k] = mix.summaries(sub)
    gate = mix.Gate.fit([obs[k][REGRESSION:N] for k in KNOWN])
    return {k: gate.probabilities(v[N:]) for k, v in obs.items()}


def projections(pairs, teacher, xq, yq, p, *, upper=None):
    # Fit on a set that omits the short-document mechanism entirely.
    mapping = mix.Mixture.fit(
        teacher["full"], [pairs[k] for k in KNOWN[1:]], [teacher[k] for k in KNOWN[1:]]
    )
    return {k: mapping.apply(xq[k], yq[k], p[k], upper=upper) for k in MODES}


def budgets(pairs, teacher, xq, yq, subset, *, upper=None):
    values = {k: {"full": yq["full"]} for k in ("affine", "projected")}
    for k in MODES[1:]:
        fit = bridge.Bridge.fit(
            pairs[k][subset], teacher["full"][subset], teacher[k][subset]
        )
        pred = fit.apply(xq[k], yq[k], upper=upper)
        for j, v in values.items():
            v[k] = pred[j]
    return values


def forecasts(a, i, item, meta, matrices, p, teacher):
    """Use only archived arm forecasts, calibration pairs and visible histories."""
    key = (i, item.labels["law"], item.labels["ot"])
    partial_compare.archive(a, i, key, meta, item, matrices, None)
    file = Path(DEVELOP[i]) / (key[1] + "_" + key[2] + ".npz")
    with np.load(a.scores / file, allow_pickle=False) as f:
        yq = {k: f[k + "_identity"] for k in MODES}
        hist = {k: f[k + "_notes"] for k in MODES}
    pairs = {k: matrices[k]["identity"][REGRESSION:N] for k in MODES}
    xq = {k: matrices[k]["identity"][N:] for k in MODES}
    s = item.study
    upper = None if s.outcome == "continuous" else s.unit
    yield "direct", 0, 0, yq
    yield "historical", 0, 0, hist
    yield "mixture", 1024, 0, projections(pairs, teacher, xq, yq, p, upper=upper)
    for j in range(REPEATS):
        rng = np.random.default_rng([8301, i, j])
        order = rng.permutation(N - REGRESSION)
        for n in BUDGETS:
            if n == 1024 and j:
                continue
            use = order[:n] if n != 1024 else np.arange(1024)
            predicted = budgets(pairs, teacher, xq, yq, use, upper=upper)
            if n == 1024:
                with np.load(a.baseline / file, allow_pickle=False) as prev:
                    for k in KNOWN[1:]:
                        for m, values in predicted.items():
                            np.testing.assert_allclose(
                                values[k],
                                prev[k + "_" + m],
                                atol=item.unit * 3.0e-6,
                                rtol=3.0e-6,
                            )
            for m, values in predicted.items():
                yield m, n, j, values


def summarize(out, results, weights):
    import pandas as pd

    d = pd.DataFrame(results)
    methods = [("direct", 0, 0), ("historical", 0, 0), ("mixture", 1024, 0)]
    for b, m in product(BUDGETS, ("affine", "projected")):
        methods.extend((m, b, i) for i in range(REPEATS if b != 1024 else 1))
    conditions = ["cohort", "law", "ot", "visibility"]
    expected = set(product(DEVELOP, LAWS, ENDPOINTS, STUDIES))
    observed = sorted(map(tuple, d[conditions].drop_duplicates().to_numpy()))
    if sorted(expected) != observed or len(d) != len(expected) * len(methods):
        raise ValueError("incomplete coverage study")
    for _, items in d.groupby(conditions):
        if sorted(map(tuple, items[["method", "budget", "draw"]].to_numpy())) != sorted(
            methods
        ):
            raise ValueError("missing or duplicated budget")
    fields = ["cohort", "law", "ot", "visibility", "method", "budget"]
    # Each original study gets one vote. Average squared losses over budgets'
    # resampled fits without averaging the forecasts themselves.
    averaged = d.groupby(fields, as_index=False).mean(numeric_only=True)
    primary = ["ot", "visibility", "method", "budget"]
    out.mkdir(exist_ok=True, parents=True)
    d.to_csv(out / "details.csv.gz", index=False)
    pd.DataFrame(weights).to_csv(out / "gates.csv", index=False)
    for tag, other in [
        ("overall", []),
        ("population", ["cohort"]),
        ("mechanism", ["law"]),
    ]:
        summary(averaged, primary + other).to_csv(out / (tag + ".csv"), index=False)
    reduced = [
        summary(averaged[averaged.cohort != k], primary).assign(omit=k) for k in DEVELOP
    ]
    pd.concat(reduced).to_csv(out / "omit.csv", index=False)


def run(a):
    weights = []
    results = []
    for i, name in enumerate(DEVELOP):
        rows, matrices, counts, meta, items = calibration_bank.cases(a, i)
        probabilities = gating(a, i, rows, counts)
        patterns = assignments(counts["full"], i)
        for k, w in probabilities.items():
            weights.append(
                {
                    "cohort": name,
                    "visibility": k,
                    **dict(zip(KNOWN, w.mean(0), strict=True)),
                }
            )
        for item in items:
            teacher = calibration_bank.record(a, i, meta, item, matrices)
            for method, n, j, by_format in forecasts(
                a, i, item, meta, matrices, probabilities, teacher
            ):
                all_pred = {
                    **by_format,
                    **{k: choose(by_format, index) for k, index in patterns.items()},
                }
                for k, v in all_pred.items():
                    results.append(
                        {
                            **item.labels,
                            "method": method,
                            "budget": n,
                            "draw": j,
                            "visibility": k,
                            **score(v, item),
                        }
                    )
        print(name, len(results), flush=True)
    summarize(a.report, results, weights)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    calibration_bank.paths(p)
    p.add_argument("report", type=Path)
    p.add_argument(
        "--scores", type=Path, default=Path("lab/reader_work/coverage_cases")
    )
    p.add_argument("--baseline", type=Path, default=Path("lab/reader_work/support"))
    run(p.parse_args())
