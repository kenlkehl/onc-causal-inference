"""Prospective matched evaluation of weak, randomly oriented covariates."""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import residual_block as model

from . import metrics
from . import mixed_vectors as design
from .confirm_models import digest
from .reader_panel import atomic
from .transport_eval import PROJECTION


def settings(a):
    files = [
        Path(__file__),
        Path(design.__file__),
        Path(metrics.__file__),
        *sorted(Path(network.__file__).parent.glob("*.py")),
        *(
            Path(x.__file__)
            for x in (model, model.axes, model.geometry, model.axes.guided)
        ),
    ]
    if digest(a.model) != PROJECTION:
        raise ValueError("unexpected forecast model")
    return {
        "model": PROJECTION,
        "version": "weak-directions-v1",
        "features": design.DIM,
        "patient_count": design.QUERY,
        "sizes": list(design.SIZES),
        "algorithms": list(model.METHODS),
        "laws": list(design.LAWS),
        "policy": list(design.POLICIES),
        "endpoints": list(ENDPOINTS),
        "populations": [list(x) for x in design.PROFILES],
        "device": a.device,
        "sources": {"/".join(p.parts[-2:]): digest(p) for p in files},
    }


def path_for(a, i, n, law, policy, ot):
    return a.out / f"block_{i}" / str(n) / (law + "_" + policy + "_" + ot + ".json")


def validate(data, stamp, key):
    meta = data["labels"]
    if (
        data["stamp"] != stamp
        or tuple(meta[k] for k in ("block", "n", "law", "policy", "ot")) != key
    ):
        raise ValueError("reused a different run")
    if (
        tuple(data["scores"]) != model.METHODS
        or not np.isfinite(list(data["diagnostics"].values())).all()
    ):
        raise ValueError("incomplete fit")
    for score in data["scores"].values():
        if not np.isfinite(list(score.values())).all():
            raise ValueError("missing forecast error")
        if not np.isclose(score["dvar"], meta["effect_sd"] ** 2, atol=1.0e-10):
            raise ValueError("inconsistent treatment variation")
        for p in ("c", "t", "d"):
            if not np.isclose(
                score[p + "mse"], score[p + "ave"] + score[p + "cmse"], atol=1.0e-10
            ):
                raise ValueError("inconsistent decomposition")
    return data


def run(a, stamp):
    torch.set_num_threads(1)
    if torch.device(a.device).type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.14)
    start = time.monotonic()
    weights = network.load(a.model)
    for i in a.indices:
        source = design.patients(i)
        for n in a.sizes:
            context = model.Context.fit(
                source.observed[:n], source.observed[source.n :]
            )
            print(
                "starting",
                i,
                n,
                "axes",
                context.pc.shape[1],
                context.design.axes.fixed,
                round(time.monotonic() - start, 1),
                flush=True,
            )
            for law in design.LAWS:
                case = design.surface(source, law)
                for policy in design.POLICIES:
                    fits = None
                    for ot in ENDPOINTS:
                        key = (i, n, law, policy, ot)
                        path = path_for(a, *key)
                        ex = design.observe(source, case, law, ot, policy, n)
                        # Estimation depends on the observed treatment, outcome
                        # and patient measurements only. No target or generator.
                        if path.is_file():
                            prev = validate(json.loads(path.read_text()), stamp, key)
                            if prev["check"] != metrics.fingerprint(ex):
                                raise ValueError("changed study")
                            continue
                        if fits is None:
                            fits = context.fit_arms(ex.study.a)
                        y, checks = context.estimate(
                            ex.study, weights, device=a.device, tail=fits
                        )
                        data = {
                            "labels": ex.labels,
                            "stamp": stamp,
                            "check": metrics.fingerprint(ex),
                            "scores": {k: metrics.score(v, ex) for k, v in y.items()},
                            "diagnostics": checks,
                        }
                        atomic(path, validate(data, stamp, key))
                        print(*key, round(time.monotonic() - start, 2), flush=True)


def alignment(data):
    """Paired difference of ATE errors projected onto expected allocation bias."""
    import pandas as pd

    fields = ["block", "n", "law", "ot", "method"]
    z = data.set_index([*fields, "policy"])
    random = z.xs("randomized", level="policy").sort_index()
    chosen = z.xs("selected", level="policy").sort_index()
    if not random.index.equals(chosen.index) or not random.index.is_unique:
        raise ValueError("unmatched policies")
    for k in ("effect_mean", "effect_sd", "bias_expected", "dvar", "tvar", "cvar"):
        np.testing.assert_allclose(random[k], chosen[k], atol=1.0e-8)
    both = chosen.assign(change=chosen.dbias - random.dbias).reset_index()
    out = []
    for keys in (
        ["ot", "method"],
        ["ot", "method", "law"],
        ["ot", "method", "n", "law"],
    ):
        for key, d in both.groupby(keys):
            expected = d.bias_expected.to_numpy()
            amount = d.change.to_numpy()
            unit = 1.0 if key[0] == "continuous" else 100.0
            rms = unit * np.sqrt((expected**2).mean())
            slope = (
                (amount @ expected) / (expected @ expected) if rms > 1.0e-8 else np.nan
            )
            out.append(
                {
                    **dict(zip(keys, key, strict=True)),
                    "pairs": len(d),
                    "slope": slope,
                    "allocation": rms,
                    "observed": unit * np.sqrt((amount**2).mean()),
                }
            )
    return pd.DataFrame(out)


def report(a, stamp):
    import pandas as pd

    rows = []
    diagnostics = []
    for key in product(
        range(len(design.PROFILES)),
        design.SIZES,
        design.LAWS,
        design.POLICIES,
        ENDPOINTS,
    ):
        data = validate(json.loads(path_for(a, *key).read_text()), stamp, key)
        meta = data["labels"]
        rows.extend({**meta, "method": k, **r} for k, r in data["scores"].items())
        diagnostics.append({**meta, **data["diagnostics"]})
    df = pd.DataFrame(rows)
    diag = pd.DataFrame(diagnostics)
    group = df.groupby(["block", "ot", "law", "method", "policy"])
    if not np.all(group.size().to_numpy() == len(design.SIZES)):
        raise ValueError("unpaired study sizes")
    cols = ["effect_mean", "effect_sd", "bias_expected", "dvar", "cvar", "tvar"]
    if group[[k for k in cols if k != "bias_expected"]].std().max().max() > 1.0e-8:
        raise ValueError("different targets across studies")
    audit = alignment(df)
    a.report.mkdir(parents=True, exist_ok=True)
    atomic(a.report / "settings.json", stamp)
    df.to_csv(a.report / "cases.csv.gz", index=False)
    diag.to_csv(a.report / "diagnostics.csv", index=False)
    audit.to_csv(a.report / "alignment.csv", index=False)
    for name, terms in (
        ("overall", []),
        ("policy", ["policy"]),
        ("law", ["law"]),
        ("n_law", ["n", "law"]),
        ("stratum", ["kind", "law"]),
        ("size", ["n"]),
        ("kind", ["kind"]),
        ("conditional", ["policy", "law"]),
    ):
        metrics.summary(df, ["ot", "method", *terms]).to_csv(
            a.report / (name + ".csv"), index=False
        )
    omit = []
    for i in range(len(design.PROFILES)):
        omit.append(metrics.summary(df[df.block != i]).assign(exclude=i))
    pd.concat(omit).to_csv(a.report / "omit.csv", index=False)
    print(len(diag), "matched cases", len(df), "method evaluations")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("indices", nargs="*", type=int, choices=range(len(design.PROFILES)))
    p.add_argument(
        "--sizes", nargs="+", type=int, choices=design.SIZES, default=list(design.SIZES)
    )
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.report:
        if a.indices:
            p.error("report requires all populations")
        report(a, settings(a))
    elif a.indices:
        run(a, settings(a))
    else:
        p.error("specify one or more populations to run")
