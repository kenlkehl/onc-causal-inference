"""Recover axes of a mixed representation with no treatment or outcome data.

All output transformations are fitted on context patients. Alignment
diagnostics use pre-mixing inputs only AFTER the rotations have been saved.
"""

import argparse
import json
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from oci.estimator_lab import basis
from oci.representation_lab import level_axes

from . import extra_panel, group_design, product_records, product_trials, reader_eval
from .confirm_models import digest
from .history import DEVELOP

MIXES = ("soft", "hard", "noisy")
METHODS = ("mixed", "start", "rotate", "check")
N = 4096
LOC = ("recorded/develop", "whole/pfn/values/develop")
BLOCK = 224


def keys():
    yield from product(("artificial",), range(group_design.SITES), group_design.SIZES)
    yield from product(MIXES, (0,), product_records.CONTEXT)
    yield from product(("neural",), range(len(DEVELOP)), (N,))


def protocol(a):
    records = a.root / "product_trials"
    inputs = product_records.verify(records / "inputs")
    trials = json.loads((records / "protocol.json").read_text())
    if trials["reader"] != extra_panel.checksum(inputs):
        raise ValueError("different notes")
    code = [
        Path(__file__),
        *(
            Path(k.__file__)
            for k in (
                basis,
                level_axes,
                group_design,
                extra_panel,
                product_records,
                product_trials,
                reader_eval,
            )
        ),
    ]
    plan = {
        "matrices": [list(k) for k in keys()],
        "methods": list(METHODS),
        "coordinates": BLOCK,
        "software": reader_eval.file_sha(code),
        "inputs": {
            f"{tag}/{site}": digest(a.root / tag / f"{site}.npz")
            for tag, site in product(LOC, DEVELOP)
        },
        "trials": extra_panel.checksum(trials),
    }
    dest = a.out / "axes.json"
    k = extra_panel.checksum(plan)
    if a.frozen is None and not dest.exists():
        reader_eval.write(dest, plan)
    if (a.frozen and a.frozen != k) or json.loads(dest.read_text()) != plan:
        raise ValueError("stale comparison")
    return k


def rotate(values, seed):
    q = np.linalg.qr(np.random.default_rng(seed).normal(size=(values.shape[1],) * 2))[0]
    return values @ q


def pair(root, key):
    source, i, n = key
    if key not in set(keys()):
        raise ValueError("unknown inputs")
    if source == "artificial":
        original, x = group_design.synthetic(i)
        split = group_design.SIZES[-1]
    elif source == "neural":
        f, g = [root / tag / f"{DEVELOP[i]}.npz" for tag in LOC]
        with np.load(f, allow_pickle=False) as a, np.load(g, allow_pickle=False) as b:
            np.testing.assert_array_equal(a["rows"], b["rows"])
            original = np.column_stack([a["view_large"], b["view_pfn"]]).astype(float)
        if original.shape != (N + 512, BLOCK):
            raise ValueError("unmatched neural reader")
        split = N
        original = (original - original[:n].mean(0)) / original[:n].std(0)
        x = rotate(original, [32628, i])
    else:
        d = root / "product_trials"
        split = n
        if source == "hard":
            full = np.vstack(
                product_trials.load(d, "hard", product_records.CONTEXT[-1])
            )
            original = np.vstack([full[:n], full[product_records.CONTEXT[-1] :]])
            x = rotate(original, 272824)
        else:
            original = np.vstack(product_trials.load(d, "soft", n))
            x = np.vstack(product_trials.load(d, "rotate", n))
            if source == "noisy":
                noise = np.random.default_rng(510351).normal(
                    size=(product_records.CONTEXT[-1] + len(x) - n, x.shape[1])
                )
                eps = np.vstack([noise[:n], noise[product_records.CONTEXT[-1] :]])
                x = x + 0.25 * np.sqrt(np.mean(x[:n].astype(float) ** 2)) * eps
    if x.shape != original.shape or not 0 < n <= split < len(x):
        raise ValueError("different geometry or query sample")
    return x[:n], x[split:], original[:n], original[split:]


def learn(context):
    # This is the only fitting call and sees no pre-mixing reference.
    rigid = level_axes.fit(context)
    accepted = level_axes.checked(context, initial=rigid.initial)
    checked = accepted.axes
    cuts = checked.cuts
    return {
        "center": rigid.center,
        "start": rigid.initial,
        "rotate": rigid.rotation,
        "check": checked.rotation,
        "low": cuts.low,
        "high": cuts.high,
        "relative": cuts.relative,
        "chosen": accepted.n_selected,
        "exact": accepted.n_exact,
        "initial_loss": rigid.history[0],
        "final_loss": rigid.history[-1],
    }


def apply(x, state, method, merge=False):
    if method not in METHODS or (merge and method != "check"):
        raise ValueError("unknown transformation")
    if method == "mixed":
        return x
    rotation = state[method]
    p = x.shape[1]
    if rotation.shape != (p, p) or not np.allclose(
        rotation.T @ rotation, np.eye(p), atol=1.0e-9
    ):
        raise ValueError("invalid orientation")
    z = (x - state["center"]) @ rotation
    if merge:
        high, low = state["high"], state["low"]
        use = (state["relative"] < 1.0e-9) & (high - low > 1.0e-9)
        z[:, use] = np.where(
            z[:, use] > (high[use] + low[use]) / 2, high[use], low[use]
        )
    return z


def paths(out, key):
    prefix = out / "axes" / "-".join(map(str, key))
    return prefix.with_suffix(".npz"), prefix.with_suffix(".json")


def restore(out, key, frozen):
    values, stamp = paths(out, key)
    data = json.loads(stamp.read_text())
    if (
        data["key"] != list(key)
        or data["protocol"] != frozen
        or digest(values) != data["fit"]
    ):
        raise ValueError("unexpected measurement rotation")
    with np.load(values, allow_pickle=False) as file:
        return dict(file), data["rows"]


def diagnostic(check):
    """Find names for evaluation only. Never provide this mapping to the study."""
    x, q, t, u = check

    def scaled(w):
        return level_axes.standardize_columns(w - w.mean(0))

    a = abs(scaled(t).T @ scaled(x))
    i, j = linear_sum_assignment(a, maximize=True)
    np.testing.assert_array_equal(i, np.arange(x.shape[1]))
    similarity = abs((scaled(u) * scaled(q[:, j])).sum(0))
    return similarity


def measure(key, fit, rows):
    x, q, t, u = rows
    src, i, n = key
    output = []
    which = {"all": slice(None)}
    if src == "artificial":
        which = {"binary": slice(40), "continuous": slice(40, None)}
    if src == "neural":
        which = {"words": slice(144), "numbers": slice(144, None)}
    for method in METHODS:
        match = diagnostic((apply(x, fit, method), apply(q, fit, method), t, u))
        for section, sl in which.items():
            r = match[sl]
            output.append(
                dict(
                    source=src,
                    site=i,
                    n=n,
                    section=section,
                    method=method,
                    size=len(r),
                    average=float(r.mean()),
                    median=float(np.median(r)),
                    high=int(sum(r > 0.9)),
                    perfect=int(sum(r > 1.0 - 1.0e-7)),
                    **{
                        k: np.asarray(fit[k]).item()
                        for k in ("chosen", "exact", "initial_loss", "final_loss")
                    },
                )
            )
    return output


def make(a):
    start = monotonic()
    for index in a.indices:
        key = list(keys())[index]
        values, stamp = paths(a.out, key)
        if stamp.exists():
            restore(a.out, key, a.frozen)
            continue
        data = pair(a.root, key)
        state = learn(data[0])
        values.parent.mkdir(exist_ok=True, parents=True)
        temp = values.with_suffix(".partial.npz")
        np.savez(temp, **state)
        temp.replace(values)
        # Store orientation before evaluating held-out agreement.
        sha = digest(values)
        rows = measure(key, state, data)
        reader_eval.write(
            stamp, {"protocol": a.frozen, "key": key, "fit": sha, "rows": rows}
        )
        print(index, *key, round(monotonic() - start, 1), flush=True)


def summarize(a):
    rows = []
    for key in keys():
        _, data = restore(a.out, key, a.frozen)
        block = pd.DataFrame(data)
        if (
            not block.average.between(0.0, 1.000001).all()
            or block.duplicated(["section", "method"]).any()
            or any(
                set(group.method) != set(METHODS)
                for _, group in block.groupby("section")
            )
        ):
            raise ValueError("unpaired scores")
        rows += data
    folder = a.out / "summary"
    folder.mkdir(exist_ok=True)
    rows = pd.DataFrame(rows)
    rows.to_csv(folder / "measurements.csv", index=False)
    rows.groupby(["source", "n", "section", "method"], as_index=False).agg(
        cohorts=("site", "size"),
        size=("size", "sum"),
        average=("average", "mean"),
        median=("median", "mean"),
        high=("high", "sum"),
        perfect=("perfect", "sum"),
        chosen=("chosen", "mean"),
        exact=("exact", "mean"),
    ).to_csv(folder / "recovery.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/reader_work"))
    p.add_argument("--frozen")
    p.add_argument("--indices", nargs="+", type=int, choices=range(len(list(keys()))))
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    k = protocol(a)
    if not a.frozen:
        if a.indices or a.report:
            p.error("need a plan first")
        print(k)
    elif bool(a.indices) == a.report:
        p.error("supply indices or request a report")
    elif a.report:
        summarize(a)
    else:
        make(a)
