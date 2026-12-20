"""Check whether differential recording leaves differences in response errors."""

import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from oci.representation_lab import conditional_linkage as alg
from oci.representation_lab import linked_calibration as base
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
from . import linked_studies as prior

N = prior.N
DRAWS = 100
START = 500
MASKS = ("standard", "partial")
DENOM = 4
SHAPES = sim.BASE + sim.OTHER


def freeze(a):
    meta = product_records.verify(a.views / "inputs")
    names = (
        alg,
        base,
        trial_products,
        metrics,
        sim,
        prior,
        product_records,
        product_population,
        product_trials,
        reader_eval,
        extra_panel,
    )
    recipe = {
        "inputs": extra_panel.checksum(meta),
        "code": reader_eval.file_sha(
            [Path(__file__), *[Path(mod.__file__) for mod in names]]
        ),
        "device": a.device,
        "draws": DRAWS,
        "start": START,
        "n": N,
        "families": list(SHAPES),
        "policies": list(sim.POLICIES),
        "recording": list(MASKS),
        "denominator": DENOM,
        "methods": list(alg.METHODS),
    }
    key = extra_panel.checksum(recipe)
    path = a.out / "protocol.json"
    if not a.frozen and not path.exists():
        reader_eval.write(path, recipe)
    if (a.frozen and key != a.frozen) or json.loads(path.read_text()) != recipe:
        raise ValueError("unexpected study protocol")
    return key


def masked(x, query, order, width, seed):
    """Mask channels together. Do not pass channel labels or mask to the estimator."""
    n = len(x)
    k = x.shape[1]
    if (
        k % width
        or not np.array_equal(np.sort(order), np.arange(k))
        or n % 2
        or len(query) % 2
    ):
        raise ValueError("invalid study size or channel assignment")
    rng = np.random.default_rng([803813, seed])
    sparse = np.r_[
        rng.permutation(n) < n // 2, rng.permutation(len(query)) < len(query) // 2
    ]
    indicators = rng.random((len(sparse), k // width)) < 0.25
    keep = indicators[:, order // width] | ~sparse[:, None]
    return np.where(keep[:n], x, 0.0), np.where(keep[n:], query, 0.0), sparse[n:]


def assess(estimates, weights, trial, partial):
    scores = {}
    n = len(trial.a)
    for name, forecast in estimates.items():
        row = prior.assess(forecast, trial.risks, n)
        err = forecast.predictions - trial.risks[n:]
        change = err[:, 1] - err[:, 0]
        gap = change[partial].mean() - change[~partial].mean()
        row["gap"] = float(gap**2)
        row["sparse"] = float(np.mean(change[partial] ** 2))
        row["regular"] = float(np.mean(change[~partial] ** 2))
        scores[name] = row
    return {"weights": weights.tolist(), "scores": scores}


def describe(trial):
    return {
        "effect": trial.effect,
        "observed": prior.identify(np.column_stack([trial.a, trial.y])),
        "risk": prior.identify(trial.risks),
    }


def validate(record, version, index, law, facts):
    if record["labels"] != [version, index, law] or set(record["study"]) != set(
        sim.POLICIES
    ):
        raise ValueError("wrong study keys")
    if len({v["risk"] for v in facts.values()}) != 1:
        raise ValueError("not a shared population")
    for policy, part in record["study"].items():
        if set(part["variants"]) != set(MASKS) or part["data"] != facts[policy]:
            raise ValueError("unpaired outcomes or measurements")
        for block in part["variants"].values():
            w = np.asarray(block["weights"])
            if w.shape != (2, 3) or not (
                (w >= 0).all() and (w.sum(1) <= 1.0 + 1.0e-10).all()
            ):
                raise ValueError("inadmissible blend")
            scores = block["scores"]
            if set(scores) != set(alg.METHODS):
                raise ValueError("missing estimates")
            for name, stats in scores.items():
                if (
                    not all(np.isfinite(list(stats.values())))
                    or abs(stats["dmse"] - stats["dave"] - stats["dcmse"]) > 1.0e-10
                    or abs(stats["dmse"] - 0.5 * (stats["sparse"] + stats["regular"]))
                    > 1.0e-10
                    or stats["dvar"] != scores["notes"]["dvar"]
                ):
                    raise ValueError("unmatched patient effects")
                if name != "notes" and stats["signed"] != scores["augmented"]["signed"]:
                    raise ValueError("different study-level calibration")
    return record["study"]


def run(a):
    t = monotonic()
    world = product_population.load(a.views / "inputs/generation.npz")
    x, q = product_trials.load(a.views, "soft", N)
    with np.load(a.views / "inputs/record.npz", allow_pickle=False) as f:
        w = f["values"][:N].copy()
    for i in a.indices:
        index = START + i
        blocks = base.folds(N, [867339, index])
        sample = base.draw(w, blocks, DENOM)
        other, z, partial = masked(x, q, world.order, world.grade.shape[-1], index)
        for law in SHAPES:
            dest = prior.path(a.out, index, law)
            trials = {
                policy: sim.draw(world, index, law, policy) for policy in sim.POLICIES
            }
            facts = {k: describe(v) for k, v in trials.items()}
            if dest.exists():
                validate(json.loads(dest.read_text()), a.frozen, index, law, facts)
                continue
            out = {}
            for policy, d in trials.items():
                scores = {}
                for mask, val, test in [("standard", x, q), ("partial", other, z)]:
                    # Only realized observations, random folds and the linked
                    # fraction of extra measurements are visible to the estimator.
                    estimates, weights = alg.estimate(
                        val, d.a, d.y, test, blocks, sample, device=a.device
                    )
                    scores[mask] = assess(estimates, weights, d, partial)
                out[policy] = {"data": facts[policy], "variants": scores}
            row = {"labels": [a.frozen, index, law], "study": out}
            validate(row, a.frozen, index, law, facts)
            reader_eval.write(dest, row)
            print(i, law, round(monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    p = prior.parser()
    p.description = __doc__
    p.add_argument("--indices", type=int, nargs="+", choices=range(DRAWS))
    a = p.parse_args()
    if bool(a.frozen) != bool(a.indices):
        p.error("supply both protocol key and draw indices")
    key = freeze(a)
    if not a.indices:
        print(key)
    else:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        if a.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.04)
        run(a)
