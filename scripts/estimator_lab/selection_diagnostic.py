"""Check directional treatment adjustment on older anonymous-vector simulations.

This is a diagnostic of additive shifts in the estimated mean *before* bounding
individual outcomes. All corrections are computed before opening the prior
scores. The separate comparison refits the complete estimator on fresh studies.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

from oci.representation_lab import residual_block as base
from oci.representation_lab import selection_product as sel

from . import metrics
from . import mixed_vector_check as previous
from . import mixed_vectors as simulate
from .confirm_models import digest
from .reader_panel import atomic

GROUPS = (0, 4, 8)
LAWS = ("selected_cross", "confounded", "empty")


def compute(a, block):
    path = a.out / ("block_" + str(block) + ".json")
    key = previous.settings(a)
    start = monotonic()
    ref = {
        "model": digest(Path(sel.__file__)),
        "diagnostic": digest(Path(__file__)),
        "original": key,
        "block": block,
    }
    if path.exists():
        return checked(path, ref)
    source = simulate.patients(block)
    pending = []
    for size in simulate.SIZES:
        labels = []
        ctx = base.Context.fit(source.observed[:size], source.observed[source.n :])
        for law in LAWS:
            truth = simulate.surface(source, law)
            for policy in simulate.POLICIES:
                ex = simulate.observe(source, truth, law, "binary", policy, size)
                case = ex.study
                projection = sel.Projection.fit(ctx.exposed, ctx.whitened, case.a)
                change = projection.adjust(case.y)
                item = {
                    "block": block,
                    "law": law,
                    "n": size,
                    "policy": policy,
                    "basis": projection.choice.source,
                    "criterion": projection.choice.tail,
                    "score": projection.choice.score,
                    "raw": change.crude,
                    "adjusted": change.regular
                    if projection.choice.tail <= sel.DEFAULT_LIMIT
                    else 0.0,
                    "scale": change.standard,
                    "r2": change.association,
                }
                labels.append((ex, item))
                print(
                    block,
                    size,
                    law,
                    policy,
                    projection.choice.source,
                    round(item["criterion"], 4),
                    round(monotonic() - start, 2),
                    flush=True,
                )
                del projection
        for ex, item in labels:
            index = block, size, item["law"], item["policy"], "binary"
            original = json.loads(
                previous.path_for(
                    argparse.Namespace(out=a.reference), *index
                ).read_text()
            )
            prev = previous.validate(original, key, index)
            if metrics.fingerprint(ex) != prev["check"]:
                raise ValueError("original study changed")
            item["start"] = prev["scores"]["joint"]["dbias"]
            item["finish"] = item["start"] + item["adjusted"]
            pending.append(item)
    atomic(path, {"setup": ref, "results": pending})
    return checked(path, ref)


def checked(path, ref):
    data = json.loads(path.read_text())
    if data["setup"] != ref:
        raise ValueError("changed pilot")
    rows = data["results"]
    expected = {
        (n, law, policy)
        for n in simulate.SIZES
        for law in LAWS
        for policy in simulate.POLICIES
    }
    if (
        len(rows) != len(expected)
        or {(r["n"], r["law"], r["policy"]) for r in rows} != expected
        or any(
            r["block"] != ref["block"]
            or not np.isclose(r["start"] + r["adjusted"], r["finish"])
            for r in rows
        )
    ):
        raise ValueError("unpaired or inconsistent pilot")
    return rows


def main(a):
    if a.reference.resolve() == a.out.resolve():
        raise ValueError("keep the diagnostic separate from the earlier fits")
    if not a.report:
        for k in a.indices:
            compute(a, k)
        return
    import pandas as pd

    rows = []
    for k in GROUPS:
        if not (a.out / ("block_" + str(k) + ".json")).is_file():
            raise ValueError("incomplete diagnostic")
        rows.extend(compute(a, k))
    frame = pd.DataFrame(rows)
    frame.to_csv(a.out / "details.csv", index=False)
    data = frame.assign(admitted=frame.criterion <= sel.DEFAULT_LIMIT)

    def rms(s):
        return np.sqrt(np.mean(s.to_numpy() ** 2)) * 100.0

    agg = data.groupby(["n", "law", "policy"]).agg(
        start=("start", rms), finish=("finish", rms), admitted=("admitted", "sum")
    )
    agg.to_csv(a.out / "mean.csv")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--reference", type=Path, default=Path("lab/reader_work/mixed_vectors")
    )
    p.add_argument("--indices", type=int, choices=GROUPS, nargs="+")
    p.add_argument("--report", action="store_true")
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda",
        help="Which earlier scores to verify",
    )
    args = p.parse_args()
    if bool(args.report) == bool(args.indices):
        p.error("specify either report or indices")
    main(args)
