"""Test whether historical reader training complements local calibration.

All maps use the original forecast at full observation as their target.
The same query record can be read both ways without seeing its longer version.
"""

import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab.partial_history import Bridge

from . import calibration_bank as bank
from . import history_sensitivity as check
from . import partial_compare as comparison
from .confirm_models import digest
from .history import DEVELOP
from .metrics import score, summary
from .partial_export import MODES
from .transport_eval import PROJECTION
from .visibility_eval import LAWS, REGRESSION

TECHNIQUES = ("shift", "affine", "projected")


def blind(direct, reconstructed, features, maps, probabilities, upper):
    """Marginalize recording rule with visible data alone."""
    n = len(direct)
    if (
        direct.shape != (n, 2)
        or reconstructed.shape != (n, 2)
        or not np.isfinite(direct).all()
        or not np.isfinite(reconstructed).all()
        or probabilities.shape != (n, 1 + len(maps))
        or not maps
        or not np.isfinite(probabilities).all()
        or np.min(probabilities) < 0
        or not np.allclose(probabilities.sum(1), 1.0, rtol=1.0e-9, atol=1.0e-9)
    ):
        raise ValueError("incomplete forecasts or recording probabilities")
    out = {k: probabilities[:, 0, None] * direct for k in TECHNIQUES}
    for j, model in enumerate(maps, 1):
        partial = model.apply(features, reconstructed, upper=upper)
        for k in TECHNIQUES:
            out[k] += probabilities[:, j, None] * partial[k]
    return out


def infer(matrices, pairs, archived, gates, *, upper):
    predictions = {k: {} for k in TECHNIQUES}
    learned = {k + "_mixed": {} for k in TECHNIQUES}
    mapping = {}
    for visibility in MODES:
        forecast = archived[visibility + "_identity"]
        if visibility == "full":
            for result in predictions.values():
                result[visibility] = forecast
        else:
            x = matrices[visibility]["notes"]
            m = Bridge.fit(x[REGRESSION : check.N], pairs["full"], pairs[visibility])
            mapping[visibility] = m
            r = m.apply(x[check.N :], archived[visibility + "_notes"], upper=upper)
            for t, result in predictions.items():
                result[visibility] = r[t]
    candidates = tuple(mapping[k] for k in check.KNOWN[1:])
    for visibility, w in gates.items():
        r = blind(
            archived[visibility + "_identity"],
            archived[visibility + "_notes"],
            matrices[visibility]["notes"][check.N :],
            candidates,
            w,
            upper,
        )
        for t in predictions:
            learned[t + "_mixed"][visibility] = r[t]
    return {**predictions, **learned}


def run(a):
    if bool(a.report) == bool(a.indices):
        raise ValueError("choose indices or report")
    if digest(a.bundle / "regression.npz") != PROJECTION:
        raise ValueError("wrong baseline model")
    model = None if a.report else network.load(a.bundle / "regression.npz")
    start = time.monotonic()
    results = []
    for i in a.indices or range(len(DEVELOP)):
        rows, matrices, counts, meta, items = bank.cases(a, i)
        prepared = {
            k: {"identity": v["identity" if k == "full" else "notes"]}
            for k, v in matrices.items()
        }
        version = {
            "input": meta,
            "implementation": digest(Path(__file__)),
            "view": "notes",
        }
        if a.report:
            prob = check.gating(a, i, rows, counts)
            choices = check.assignments(counts["full"], i)
        for item in items:
            pairs = bank.record(a, i, version, item, prepared, model=model)
            print(
                i,
                item.labels["law"],
                item.labels["ot"],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            if not a.report:
                continue
            orig = argparse.Namespace(**vars(a))
            orig.bank = a.raw_bank
            truth = bank.record(orig, i, meta, item, matrices)
            np.testing.assert_allclose(
                pairs["full"], truth["full"], rtol=3.0e-6, atol=3.0e-6 * item.unit
            )
            keys = (i, item.labels["law"], item.labels["ot"])
            comparison.archive(a, i, keys, meta, item, matrices, None)
            path = a.scores / DEVELOP[i] / (keys[1] + "_" + keys[2] + ".npz")
            with np.load(path, allow_pickle=False) as f:
                estimates = {k: f[k] for k in f.files}
            upper = None if item.study.outcome == "continuous" else item.study.unit
            for method, data in infer(
                matrices, pairs, estimates, prob, upper=upper
            ).items():
                mixed = {k: check.choose(data, v) for k, v in choices.items()}
                for k, v in {**data, **mixed}.items():
                    results.append(
                        {
                            **item.labels,
                            "method": method,
                            "visibility": k,
                            **score(v, item),
                        }
                    )
    if a.report:
        import pandas as pd

        df = pd.DataFrame(results)
        keys = ["cohort", "law", "ot", "visibility", "method"]
        methods = (*TECHNIQUES, *(k + "_mixed" for k in TECHNIQUES))
        expected = set(product(DEVELOP, LAWS, ENDPOINTS, check.STUDIES, methods))
        if (
            len(df) != len(expected)
            or set(df[keys].itertuples(index=False, name=None)) != expected
        ):
            raise ValueError("incomplete paired test")
        a.report.mkdir(exist_ok=True, parents=True)
        df.to_csv(a.report / "cases.csv.gz", index=False)
        groups = ["ot", "visibility", "method"]
        for label, extra in (
            ("overall", []),
            ("population", ["cohort"]),
            ("law", ["law"]),
        ):
            summary(df, groups + extra).to_csv(a.report / (label + ".csv"), index=False)
        pd.concat(
            [summary(df[df.cohort != j], groups).assign(omit=j) for j in DEVELOP]
        ).to_csv(a.report / "omit.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    bank.paths(p)
    p.add_argument(
        "--raw-bank", type=Path, default=Path("lab/reader_work/calibration_bank")
    )
    p.add_argument(
        "--scores", type=Path, default=Path("lab/reader_work/coverage_cases")
    )
    p.add_argument("--baseline", type=Path, default=Path("lab/reader_work/support"))
    p.add_argument("--indices", nargs="+", type=int, choices=range(len(DEVELOP)))
    p.add_argument("--report", type=Path)
    run(p.parse_args())
