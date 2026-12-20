"""Post hoc check on the resolution of competing treatment imbalance scores.

Only the common shift in the *unbounded* mean contrast is recalculated.
This reuses a saved aggregate bias. It cannot estimate a change in CATE,
arm calibration, or the effect of clipping patient-level predictions.
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from oci.representation_lab import residual_block
from oci.representation_lab import selection_product as product

from . import metrics
from . import selection_experiment as prior
from . import selection_population as design

PROTOCOL = "0f33e5c120c5c6594d5167f3a41642c0094887f92965ee6927116da8cd3e2845"
FLOOR = 1 / 512


def resolution(candidates):
    """Resolve indistinguishable extreme tails by the unpenalized alignment."""
    options = [c for c in candidates if c is not None]
    if not options:
        raise ValueError("empty collection")
    old = min(options, key=lambda c: c.tail)
    if old.tail > FLOOR:
        return old, old
    best = max((c for c in options if c.tail <= FLOOR), key=lambda c: c.score)
    return old, best


def directions(context, treatment):
    """Repeat the four searches with the exact same patients and treatment."""
    n = len(treatment)
    x = product.columns(context.exposed, n)
    z = context.whitened
    if len(z) <= n or context.n != n:
        raise ValueError("wrong patient count")
    major = product.span(np.column_stack([np.ones(len(x)), x]), n)
    total = n - major.shape[1]
    r = treatment - major[:n] @ (major[:n].T @ treatment)
    q = np.column_stack([major[:n], r / np.linalg.norm(r)])
    choices = []
    for name, features in (("linear", x), ("sign", np.sign(x))):
        choices.extend(
            (
                product.dense(features, q, z, r, total, "dense_" + name),
                product.fixed(features, q, z, r, total, "coordinate_" + name),
            )
        )
    old, best = resolution(choices)
    return old, best, major


def projection(best, major, z, a):
    """Apply the existing incremental projection with a supplied direction."""
    n = len(a)
    h = product.columns(best.modulation[:, None], n)
    if h.shape[1] != 1:
        raise ValueError("constant selected direction")
    choice = replace(best, modulation=h[:, 0], tail=min(1.0, 4 * best.tail))
    design_matrix = np.column_stack([major, z / np.sqrt(n)])
    raw = z * h
    orthogonal = raw - design_matrix @ (design_matrix[:n].T @ raw[:n])
    block = product.span(orthogonal, n)
    r = a - design_matrix[:n] @ (design_matrix[:n].T @ a)
    coordinate = block[:n].T @ r
    if (
        not block.shape[1]
        or n - design_matrix.shape[1] - block.shape[1] < 3
        or r @ r - coordinate @ coordinate <= max(0.01 * (r @ r), 1.0e-6)
    ):
        raise ValueError("insufficient residual support")
    return product.Projection(design_matrix, block, a.copy(), r, coordinate, choice)


def original(root, i, n, law, policy, ot):
    key = i, n, law, policy, ot
    return prior.verify(json.loads(prior.file(root, key).read_text()), key, PROTOCOL)


def compare(folder, i, populations, n, law, policy, cached):
    # Above the floor the comparison is identical by construction. The
    # stored criterion depends only on assignment, never the response.
    rows = {ot: original(folder, i, n, law, policy, ot) for ot in prior.ENDPOINTS}
    info = rows["binary"]["info"]
    affected = info["criterion"] <= 4 * FLOOR
    updated = info["basis"]
    strength = info["strength"]
    if affected:
        surface = design.surface(populations, law)
        studies = {
            ot: design.study(populations, surface, policy, ot, n)
            for ot in prior.ENDPOINTS
        }
        if n not in cached:
            cached[n] = residual_block.Context.fit(
                populations.features[:n], populations.features[populations.limit :]
            )
        c = cached[n]
        a = studies["binary"].study.a
        old, best, major = directions(c, a)
        if old.source != info["basis"] or old.degree != info["degree"]:
            raise ValueError("different initial choice")
        np.testing.assert_allclose(
            [old.score, 4 * old.tail],
            [info["strength"], info["criterion"]],
            atol=1e-9,
            rtol=1e-7,
        )
        updated, strength = best.source, best.score
        proj = projection(best, major, c.whitened, a)
        if proj.choice.tail > product.DEFAULT_LIMIT or not info["selected"]:
            raise ValueError("decision changed")
    for ot, row in rows.items():
        details = row["info"]
        if any(info[k] != details[k] for k in ("basis", "criterion", "strength")):
            raise ValueError("outcome-specific selection")
        scale = 1 if ot == "continuous" else 100
        baseline = row["scores"]["joint"]["dbias"]
        revised = baseline
        if affected:
            case = studies[ot]
            if row["sample"] != metrics.fingerprint(case):
                raise ValueError("different trial")
            study = case.study
            np.testing.assert_array_equal(a, study.a)
            compact = replace(study, x=c.exposed[:n], query=c.exposed[n:], embedded=0)
            y, ok, _ = product.base.adaptive._signal(compact)
            if not all(ok):
                raise ValueError("failed follow-up support")
            delta = proj.adjust(y).regular * study.unit
            if old.source == best.source:
                np.testing.assert_allclose(delta, details["shift_after"], atol=1e-8)
            revised += delta / case.unit
        else:
            unit = row["labels"]["horizon"] if ot == "rmst" else 1.0
            if ot == "continuous":
                # The original unbounded contrast is exactly the bounded one.
                revised = row["scores"]["shift"]["dbias"]
            else:
                revised += details["shift_after"] / unit
        old_error = row["scores"]["shift"]["dbias"]
        if ot != "continuous":
            unit = row["labels"]["horizon"] if ot == "rmst" else 1.0
            old_error = baseline + details["shift_after"] / unit
        if info["basis"] == updated:
            np.testing.assert_allclose(revised, old_error, atol=1e-8)
        yield {
            "block": i,
            "n": n,
            "law": law,
            "policy": policy,
            "ot": ot,
            "before": info["basis"],
            "after": updated,
            "minimum": int(affected),
            "raw_old": info["strength"],
            "raw_new": strength,
            "joint": baseline * scale,
            "old": old_error * scale,
            "new": revised * scale,
            "clipped_old": row["scores"]["shift"]["dbias"] * scale,
        }


def run(root, folder, i):
    populations = design.patients(i)
    result = []
    for n in design.SIZES:
        cache = {}
        for law in design.LAWS:
            for policy in design.POLICIES:
                result.extend(compare(root, i, populations, n, law, policy, cache))
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / f"population_{i}.csv"
    with path.with_suffix(".part").open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=result[0])
        w.writeheader()
        w.writerows(result)
    path.with_suffix(".part").replace(path)
    print(i, len(result), flush=True)


def summarize(rows):
    """Check paired coverage and reproduce the completed average-effect comparison."""
    from itertools import product as grid

    keys = ["block", "n", "law", "policy", "ot"]
    expected = set(
        grid(
            range(len(design.BLOCKS)),
            design.SIZES,
            design.LAWS,
            design.POLICIES,
            prior.ENDPOINTS,
        )
    )
    if (
        len(rows) != len(expected)
        or set(rows[keys].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("incomplete or repeated conditions")
    measures = ["joint", "old", "new", "clipped_old"]
    selection = ["before", "after", "minimum", "raw_old", "raw_new"]
    conditions = rows.groupby(keys[:-1])
    if (conditions[selection].nunique(dropna=False) != 1).any().any():
        raise ValueError("decision depends on endpoint")
    if (
        rows.isna().any().any()
        or not np.isfinite(rows[measures + selection[2:]]).all().all()
    ):
        raise ValueError("missing measurement")
    changed = rows.before != rows.after
    if not rows.minimum.isin([0, 1]).all() or (changed & (rows.minimum != 1)).any():
        raise ValueError("changed beyond the common floor")
    if (changed & (rows.raw_new < rows.raw_old)).any():
        raise ValueError("lost alignment in tie")
    np.testing.assert_allclose(
        rows.loc[~changed, "new"], rows.loc[~changed, "old"], atol=1e-7
    )
    by = keys[1:]
    table = rows.assign(changed=changed).groupby(by)
    stats = table[measures].agg(lambda col: np.sqrt((col**2).mean()))
    counts = table[["minimum", "changed"]].sum()
    counts["cases"] = table.size()
    return counts.join(stats).reset_index()


def report(root, folder):
    import pandas as pd

    rows = pd.concat(
        [
            pd.read_csv(folder / f"population_{i}.csv")
            for i in range(len(design.BLOCKS))
        ],
        ignore_index=True,
    )
    summary = summarize(rows)
    baseline = pd.read_csv(root / "summary" / "count.csv")
    for method, key in (("shift", "clipped_old"), ("joint", "joint")):
        ref = summary.merge(
            baseline[baseline.method == method],
            how="left",
            on=["n", "law", "policy", "ot", "cases"],
            validate="one_to_one",
        )
        np.testing.assert_allclose(ref[key], ref.avg, atol=1e-7)
    summary.to_csv(folder / "averages.csv", index=False)
    print(
        len(rows),
        len(summary),
        "largest clipping difference",
        float((rows.old - rows.clipped_old).abs().max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=Path("lab/reader_work/selection"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", action="store_true")
    mode.add_argument(
        "--indices",
        nargs="+",
        type=int,
        choices=range(len(design.BLOCKS)),
    )
    args = parser.parse_args()
    if args.report:
        report(args.root, args.out)
    else:
        for site in args.indices:
            run(args.root, args.out, site)
