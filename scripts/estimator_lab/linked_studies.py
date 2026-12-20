"""Run prespecified comparisons of cross-fitted mean correction on a linked subset."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import linked_calibration as fit
from oci.representation_lab import trial_products

from . import (
    extra_panel,
    metrics,
    product_population,
    product_records,
    product_trials,
    reader_eval,
)
from . import linked_conditions as sim

METHODS = ("means", "notes", "measured", "augmented", "half", "transfer", "subset")
DENOM = (8, 4, 1)
N = product_records.CONTEXT[-1]
DRAWS = 200


def freeze(a):
    meta = product_records.verify(a.views / "inputs")
    files = [
        Path(__file__),
        *[
            Path(mod.__file__)
            for mod in (
                fit,
                trial_products,
                metrics,
                sim,
                product_records,
                product_population,
                product_trials,
                reader_eval,
                extra_panel,
            )
        ],
    ]
    recipe = {
        "inputs": extra_panel.checksum(meta),
        "implementation": reader_eval.file_sha(files),
        "device": a.device,
        "context": N,
        "draws": DRAWS,
        "used": ["record", "soft"],
        "confounding": list(sim.BASE + sim.OTHER),
        "effects": list(sim.EFFECTS),
        "denominator": list(DENOM),
        "method": list(METHODS),
        "policies": list(sim.POLICIES),
    }
    key = extra_panel.checksum(recipe)
    out = a.out / "design.json"
    if not a.frozen and not out.exists():
        reader_eval.write(out, recipe)
    if (a.frozen and a.frozen != key) or json.loads(out.read_text()) != recipe:
        raise ValueError("different linked study protocol")
    return key


def identify(x):
    return hashlib.sha256(np.asarray(x, dtype="<f8").tobytes()).hexdigest()


def estimate(x, a, y, query, blocks, panels, device):
    """The treatment estimator gets only observations and paired records.

    The note fit does not use the linked sample. Every linked fit is from
    scratch and sees no measurement in any other panel.
    """
    note = fit.fit(x, a, y, query, blocks, device=device)
    means = np.array([y[a == j].mean() for j in (0.0, 1.0)])
    pooled = fit.Forecast(np.tile(means, (len(query), 1)), means)
    for denom, sample in panels:
        linked = fit.fit(x, a, y, query, blocks, sample=sample, device=device)
        yield (
            denom,
            note,
            linked,
            sample,
            {"means": pooled, **fit.compare(note, linked, sample)},
        )


def assess(forecast, truth, n):
    target = forecast.target
    means = truth[:n].mean(0)
    delta = target - means
    stats = {
        "context": float((delta[1] - delta[0]) ** 2),
        "baseline": float(delta[0] ** 2),
        "treated": float(delta[1] ** 2),
        "signed": float(delta[1] - delta[0]),
    }
    pred = forecast.predictions
    if (
        pred.shape != truth[n:].shape
        or not ((pred >= 0.0) & (pred <= 1.0)).all()
        or not ((target >= 0.0) & (target <= 1.0)).all()
    ):
        raise ValueError("invalid predictions")
    for k, u, v in zip(
        "ctd",
        (*pred.T, pred[:, 1] - pred[:, 0]),
        (*truth[n:].T, truth[n:, 1] - truth[n:, 0]),
        strict=True,
    ):
        stats.update(
            {k + key: value for key, value in metrics.calibration(u, v).items()}
        )
    return stats


def design_effect(scores, measured, rows):
    s = scores[rows]
    d = measured[:, 1] - measured[:, 0]
    g = s[:, 1] - s[:, 0]
    a = d - d.mean()
    b = g - g.mean()
    return {
        "var_measured": float(a @ a / len(a)),
        "var_notes": float(b @ b / len(b)),
        "var_difference": float(np.var(a - b)),
        "covariance": float(a @ b / len(a)),
    }


def collect(trial, estimates):
    n = len(trial.a)
    true = trial.risks[:n]
    contrast = true[:, 1] - true[:, 0]
    unadjusted = np.average(true[:, 1], weights=trial.prob) - np.average(
        true[:, 0], weights=1.0 - trial.prob
    )
    result = {
        "effect": trial.effect,
        "risks": identify(trial.risks),
        "mean": list(true.mean(0)),
        "selection": float(unadjusted - contrast.mean()),
        "levels": {},
    }
    for denom, note, linked, sample, output in estimates:
        panel = {
            "n": len(sample.values),
            "indices": identify(sample.indices),
            "terms": float(np.mean(linked.n_terms)),
            "proxy_terms": float(np.mean(note.n_terms)),
            "diagnostic": design_effect(note.scores, linked.scores, sample.indices),
            "scores": {k: assess(v, trial.risks, n) for k, v in output.items()},
        }
        result["levels"][str(denom)] = panel
    return result


def validate(record, frozen, i, law):
    if record["setup"] != [frozen, i, law] or set(record["panels"]) != set(
        sim.POLICIES
    ):
        raise ValueError("different record")
    digests = set()
    links = set()
    for value in record["panels"].values():
        digests.add(value["risks"])
        if (
            set(value["levels"]) != {str(j) for j in DENOM}
            or value["effect"] != sim.EFFECTS[i % len(sim.EFFECTS)]
        ):
            raise ValueError("wrong linked sample")
        links.add(tuple(value["levels"][str(d)]["indices"] for d in DENOM))
        for j, p in value["levels"].items():
            scores = p["scores"]
            if (
                int(j) * p["n"] != N
                or set(scores) != set(METHODS)
                or scores["notes"] != value["levels"]["1"]["scores"]["notes"]
            ):
                raise ValueError("different controls across sampling rates")
            for methods in scores.values():
                if (
                    not np.isfinite(list(methods.values())).all()
                    or abs(methods["dmse"] - methods["dave"] - methods["dcmse"])
                    > 1.0e-8
                ):
                    raise ValueError("invalid estimates")
            if (
                j == "1"
                and abs(scores["measured"]["context"] - scores["augmented"]["context"])
                > 1.0e-12
            ):
                raise ValueError("complete-record identity failed")
    if len(digests) != 1 or len(links) != 1:
        raise ValueError("policy comparisons must be paired")


def path(out, i, law):
    return out / "studies" / law / f"{i:03d}.json"


def run(a):
    start = monotonic()
    world = product_population.load(a.views / "inputs/generation.npz")
    x, query = product_trials.load(a.views, "soft", N)
    with np.load(a.views / "inputs/record.npz", allow_pickle=False) as f:
        w = f["values"][:N].copy()
    for i in a.indices:
        blocks = fit.folds(N, [82464315, i])
        for law in sim.BASE + sim.OTHER:
            f = path(a.out, i, law)
            if f.exists():
                validate(json.loads(f.read_text()), a.frozen, i, law)
                continue
            pair = {}
            for policy in sim.POLICIES:
                trial = sim.draw(world, i, law, policy)
                panels = ((d, fit.draw(w, blocks, d)) for d in DENOM)
                forecasts = estimate(
                    x, trial.a, trial.y, query, blocks, panels, a.device
                )
                pair[policy] = collect(trial, forecasts)
            result = {"setup": [a.frozen, i, law], "panels": pair}
            validate(result, a.frozen, i, law)
            reader_eval.write(f, result)
            print(i, law, round(monotonic() - start, 2), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--views", type=Path, default=Path("lab/reader_work/product_trials"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--indices", type=int, nargs="+")
    args = p.parse_args()
    if bool(args.indices) != bool(args.frozen) or (
        args.indices and any(i < 0 or i >= DRAWS for i in args.indices)
    ):
        p.error("supply valid draw indices alongside the digest")
    digest = freeze(args)
    if not args.frozen:
        print(digest)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.06)
        run(args)
