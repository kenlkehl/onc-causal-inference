"""Apply frozen patient adjustments to all seven earlier development panels.

Fit the new predictor separately. This program can read the synthetic target
to verify identities and evaluate completed forecasts, never to fit weights.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.representation_lab import patient_update as update

from . import banks, metrics, projection_check, update_data, update_fit
from .confirm_models import digest
from .transport_eval import PROJECTION

METHODS = ("reference", *update_fit.FITS, "half")


def forecasts(study, bank, model, estimators):
    """All estimates use identical inputs. The study carries no query labels."""
    if set(estimators) != set(update_fit.FITS):
        raise ValueError("incomplete adjustments")
    z = update.encode(study, bank, model)
    out = {"reference": z.center + z.unit * z.base}
    for kind in update_fit.FITS:
        seq = estimators[kind]
        if len(seq) != len(update_fit.SEEDS) or any(net.kind != kind for net in seq):
            raise ValueError("expected all three runs and matching architecture")
        out[kind] = update.predict(z, seq)
    out["half"] = 0.5 * (out["reference"] + out["individual"])
    return out


def frozen(model, fit, version):
    if digest(model) != PROJECTION:
        raise ValueError("unknown comparison model")
    if update_fit.config(fit) != update_fit.description(version, update_data.COUNT):
        raise ValueError("wrong adjustment model")
    return network.load(model), update_fit.load(fit)


def assess(ex, predictions, source=None):
    if set(predictions) != set(METHODS):
        raise ValueError("missing predictions")
    reports = {k: metrics.score(predictions[k], ex) for k in METHODS}
    if source is not None:
        out = reports["reference"]
        np.testing.assert_allclose(
            list(out.values()), [source[k] for k in out], atol=2.0e-7, rtol=3.0e-6
        )
    return reports


def rows(a, model, nets, panel):
    _, _, strategy = banks.strategy(True)
    if str(model["digest"]) != strategy:
        raise ValueError("different study methods")
    blocks, n = projection_check.PANELS[panel]
    prior = pd.read_csv(a.prior / (panel + ".csv"), float_precision="round_trip")
    old = prior[prior.method == "reference"].set_index("case", verify_integrity=True)
    seen = set()
    for j in range(blocks):
        cache = a.cache / panel / str(j)
        for ex in banks.studies(panel, j):
            code = metrics.fingerprint(ex)
            if (
                code in seen
                or code not in old.index
                or not (cache / (code + ".npz")).is_file()
            ):
                raise ValueError("missing or incompatible archived predictions")
            seen.add(code)
            bank = banks.predictions(ex, cache, 84, strategy)
            if not all(bank.support):
                raise ValueError("unsupported archived result")
            pred = forecasts(ex.study, bank, model, nets)
            for name, stats in assess(ex, pred, old.loc[code]).items():
                yield {
                    "case": code,
                    "block": j,
                    "panel": panel,
                    "ot": ex.study.outcome,
                    "method": name,
                    "constant": stats["dvar"] < 1.0e-14,
                    "n": ex.study.n,
                    **stats,
                }
    if len(seen) != n or seen != set(old.index):
        raise ValueError("incomplete panel")


def grouped(rows, by):
    keys = ["ot", "method", *by]
    # Equal weight to each source panel, regardless of the number of
    # evaluations on the same observations, within each summary cell.
    cell = rows.groupby(["panel", *keys], as_index=False).mean(numeric_only=True)
    return metrics.summary(cell, keys).rename(columns={"cases": "panels"})


def comparisons(data):
    key = ["panel", "case"]
    if data.duplicated([*key, "method"]).any() or set(data.method) != set(METHODS):
        raise ValueError("duplicate or missing method")
    if not data.groupby(key).size().eq(len(METHODS)).all():
        raise ValueError("unmatched forecasts")
    if (
        not data.groupby(key)[["n", "constant", "ot", "block"]]
        .nunique()
        .eq(1)
        .all()
        .all()
    ):
        raise ValueError("mismatched scenario")
    size = data.copy()
    size["context"] = pd.cut(
        size.n,
        [0, 2048, 8192, np.inf],
        labels=["up_to_2048", "2049_to_8192", "above_8192"],
    ).astype(str)
    omit = []
    for panel in sorted(set(data.panel)):
        reduced = data.loc[data.panel != panel]
        if not len(reduced):
            continue
        z = grouped(reduced, [])
        z.insert(0, "omit", panel)
        omit.append(z)
    return {
        "sample": grouped(size, ["context"]),
        "constant": grouped(data, ["constant"]),
        "omit": pd.concat(omit, ignore_index=True) if omit else pd.DataFrame(),
    }


def report(a):
    base, nets = frozen(a.model, a.fit, a.frozen)
    out = []
    for panel in projection_check.PANELS:
        block = list(rows(a, base, nets, panel))
        print(panel, len(block), flush=True)
        out.extend(block)
    data = pd.DataFrame(out)
    extra = comparisons(data)
    dest = a.output
    dest.mkdir(exist_ok=True, parents=True)
    projection_check.tables(data, dest)
    for name, frame in extra.items():
        frame.to_csv(dest / (name + ".csv"), index=False)
    data.to_csv(dest / "cases.csv.gz", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--cache", type=Path, default=Path("lab/banks2"))
    p.add_argument(
        "--prior", type=Path, default=Path("lab/reader_work/calibration/development")
    )
    torch.set_num_threads(1)
    report(p.parse_args())
