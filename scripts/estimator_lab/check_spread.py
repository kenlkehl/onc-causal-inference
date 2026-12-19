"""Score forecast calibrations fit on cross-fitted historical study predictions.

Keep fitting and generating new errors strictly separate. Baseline rows must
agree with the archived unmodified predictions before any comparisons.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab import network
from oci.representation_lab import spread

from . import banks, metrics, projection_check
from .confirm_models import digest
from .transport_eval import PROJECTION

METHODS = ("reference", "constant", "effect", "both")


def train(path, base):
    with np.load(path / "held.npz", allow_pickle=False) as f:
        x, w, g, b = [f[k] for k in ("features", "weights", "gram", "rhs")]
        fold = f["fold"]
        if (
            str(f["code"]) != (path / "folds.txt").read_text().strip()
            or set(fold) != {0, 1, 2, 3}
            or len(x) != 22519
            or len(fold) != len(x)
            or g.shape != (len(x), 2, 14, 14)
            or b.shape != (len(x), 2, 14)
        ):
            raise ValueError("wrong held-out application data")
    w = spread.damp(x, w, base)
    scales = {}
    for name in ("constant", "both"):
        m = spread.Scale.fit(x, w, g, b, constant=name == "constant")
        scales[name] = m
        path_out = path / (name + ".npz")
        params = {
            **asdict(m),
            "data": digest(path / "held.npz"),
            "scale": digest(Path(spread.__file__)),
            "code": digest(Path(__file__)),
        }
        if path_out.exists():
            with np.load(path_out, allow_pickle=False) as f:
                for k, v in params.items():
                    np.testing.assert_array_equal(v, f[k])
        else:
            tmp = path_out.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, **params)
            tmp.replace(path_out)
    return scales


def estimate(study, bank, base, scales):
    """Produce all predictions before any evaluation data are consulted."""
    x = bank.features
    w = network.channel_weights(x, base)
    sizes = np.stack([spread.inputs(x[None], w[None], j)[1] for j in (0, 1)]).ravel()
    values = {k: m.predict(x[None], w[None])[0] for k, m in scales.items()}
    values.update(reference=np.ones(2), effect=np.array([1.0, values["both"][1]]))
    predictions = {k: spread.rescale(study, bank, w, values[k]) for k in METHODS}
    return predictions, values, sizes


def rows(a, base, scales, panel):
    _, _, version = banks.strategy(True)
    if version != base["digest"].item():
        raise ValueError("version differs")
    blocks, n = projection_check.PANELS[panel]
    prior = pd.read_csv(a.prior / (panel + ".csv"), float_precision="round_trip")
    prior = prior[prior.method == "reference"].set_index("case", verify_integrity=True)
    found = set()
    seen = 0
    for j in range(blocks):
        folder = a.cache / panel / str(j)
        for ex in banks.studies(panel, j):
            code = metrics.fingerprint(ex)
            if not (folder / (code + ".npz")).exists():
                raise ValueError("expected original archived fits")
            seen += 1
            bank = banks.predictions(ex, folder, 84, version)
            if not all(bank.support):
                continue
            if code in found or code not in prior.index:
                raise ValueError("unmatched study")
            found.add(code)
            estimates, scales_here, proxy = estimate(ex.study, bank, base, scales)
            for name, pred in estimates.items():
                value = metrics.score(pred, ex)
                if name == "reference":
                    r = prior.loc[code]
                    np.testing.assert_allclose(
                        list(value.values()),
                        [r[k] for k in value],
                        atol=2e-7,
                        rtol=3e-6,
                    )
                yield {
                    "case": code,
                    "block": j,
                    "panel": panel,
                    "ot": ex.study.outcome,
                    "method": name,
                    "constant": value["dvar"] < 1e-14,
                    "n": ex.study.n,
                    "midpoint_scale": scales_here[name][0],
                    "contrast_scale": scales_here[name][1],
                    "midpoint_proxy": proxy[0],
                    "contrast_proxy": proxy[1],
                    **value,
                }
    if seen != n or found != set(prior.index):
        raise ValueError("incomplete development comparison")


def report(a):
    if digest(a.model) != PROJECTION:
        raise ValueError("unmatched model")
    base = network.load(a.model)
    models = train(a.path, base)
    if a.fit_only:
        return
    records = []
    for panel in projection_check.PANELS:
        block = list(rows(a, base, models, panel))
        records.extend(block)
        print(panel, len(block), flush=True)
    data = pd.DataFrame(records)
    dest = a.path / "summary"
    dest.mkdir(exist_ok=True)
    projection_check.tables(data, dest)
    data.to_csv(dest / "cases.csv.gz", index=False)
    # This stratification is observable in a future study. Fix its thresholds
    # in training units. Report pooled squared improvement for each stratum.
    g = ["ot", "method", "stratum"]
    data["gain_abs"] = data["dvar"] - data["dcmse"]
    data["stratum"] = pd.cut(
        data.contrast_proxy,
        [0, 0.04, 0.12, 0.30, np.inf],
        include_lowest=True,
        labels=["tiny", "low", "medium", "high"],
        right=False,
    ).astype(str)
    s = metrics.summary(data, g)
    choices = data.groupby(g, as_index=False)[
        ["midpoint_scale", "contrast_scale", "gain_abs"]
    ].mean()
    out = s.merge(choices, on=g, validate="1:1")
    out.to_csv(dest / "sizes.csv", index=False)
    metrics.summary(data, ["ot", "method", "constant"]).to_csv(
        dest / "constants.csv", index=False
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--model", type=Path, default=Path("lab/release/regression.npz"))
    p.add_argument("--cache", type=Path, default=Path("lab/banks2"))
    p.add_argument(
        "--prior", type=Path, default=Path("lab/reader_work/calibration/development")
    )
    p.add_argument("--fit-only", action="store_true")
    report(p.parse_args())
