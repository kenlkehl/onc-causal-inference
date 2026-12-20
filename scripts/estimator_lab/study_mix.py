"""Reweight mechanism families using only completed study-level loss tables."""

import argparse
import csv
import gzip
import json
from itertools import product
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

SITES = ("kidney_q04", "melanoma_q03")
OUTCOMES = ("binary", "continuous", "rmst")
POLICIES = ("observed", "random")
LAWS = (
    "zero",
    "common",
    "link",
    "single",
    "rare",
    "pair",
    "triple",
    "boundary",
    "hierarchy",
    "many",
)
CHANNELS = {
    "cate": ("d", "mse", "mse"),
    "ate": ("d", "ave", "mean_mse"),
    "centered": ("d", "cmse", "within_mse"),
    "arm0": ("c", "mse", "mse"),
    "arm1": ("t", "mse", "mse"),
}
LEVELS = (0.0, 0.10, 0.25, 0.50, 1.0)


def dot(weights, loss):
    return fsum(w * x for w, x in zip(weights, loss, strict=True))


def shift(fractions, difference, radius):
    """Return minimizing proportions and the radius needed to eliminate a gain.

    The radius for a tie is evaluated over all mixtures, even if the requested
    perturbation is smaller. None indicates an improvement in every family.
    """
    p = tuple(fractions)
    d = tuple(difference)
    if (
        not p
        or len(p) != len(d)
        or any(x < 0.0 or not isfinite(x) for x in p)
        or not all(map(isfinite, d))
        or not isclose(fsum(p), 1.0, rel_tol=0.0, abs_tol=1.0e-12)
        or not 0.0 <= radius <= 1.0
    ):
        raise ValueError("invalid mixture or cost")
    order = sorted(range(len(p)), key=lambda i: (d[i], i))
    target = order[0]
    out = list(p)
    used = 0.0
    value = dot(p, d)
    first = 0.0 if value <= 0.0 else None
    # Track the full path to the most adverse family, while storing the
    # probability vector only up to the requested budget.
    for i in reversed(order):
        cost = d[i] - d[target]
        if cost <= 0.0:
            break
        if first is None and d[target] <= 0.0 and value <= p[i] * cost:
            first = used + max(0.0, value) / cost
        transfer = min(p[i], max(0.0, radius - used))
        out[i] -= transfer
        out[target] += transfer
        used += p[i]
        value -= p[i] * cost
    if first is None and d[target] == 0.0:
        first = used
    return tuple(out), first


def contrast(fractions, base, candidate, budget):
    """Optimize on draw one and transport the same weights to draw two."""
    a, b = base
    c, d = candidate
    if any(v < 0 or not isfinite(v) for z in (a, b, c, d) for v in z):
        raise ValueError("invalid error")
    changes = [x - y for x, y in zip(a, c, strict=True)]
    moved, tie = shift(fractions, changes, budget)
    return {
        "first_base": sqrt(dot(moved, a)),
        "first_candidate": sqrt(dot(moved, c)),
        "second_base": sqrt(dot(moved, b)),
        "second_candidate": sqrt(dot(moved, d)),
        "moved": 0.5 * fsum(abs(u - v) for u, v in zip(moved, fractions, strict=True)),
        "tie": tie,
        "smallest": min(changes),
        "first_mse_change": dot(moved, changes),
        "second_mse_change": dot(moved, b) - dot(moved, d),
    }


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def identity(r):
    return r["ot"], r["cohort"], r["policy"], r["law"], int(r["repeat"])


def observed(value):
    value = str(value)
    if value not in ("True", "1", "False", "0"):
        raise ValueError("invalid support")
    return value in ("True", "1")


def supported(records):
    wanted = set(product(OUTCOMES, SITES, POLICIES, LAWS, range(4)))
    support = set()
    for r in records:
        key = identity(r)
        if key not in wanted or observed(r["paired"]) != (
            observed(r["first"]) and observed(r["second"])
        ):
            raise ValueError("invalid or duplicate clinical study")
        wanted.remove(key)
        if observed(r["paired"]):
            support.add(key)
    if wanted:
        raise ValueError("missing support record")
    return support


def second(first, both):
    x, y = float(first), float(both)
    result = 2.0 * y - x
    if (
        not all(map(isfinite, (x, y, result)))
        or x < 0
        or y < 0
        or result < -1.0e-10 * max(1.0, abs(x), abs(y))
    ):
        raise ValueError("invalid matched loss")
    return x, max(result, 0.0)


def losses(a, b):
    """Reconstruct independent draw losses from the two-repetition moments."""
    result = {}
    for tag, (target, src, dest) in CHANNELS.items():
        result[tag] = second(a[target + src], b[target][dest])
    for j in (0, 1):
        if not isclose(
            result["cate"][j],
            result["ate"][j] + result["centered"][j],
            rel_tol=1.0e-8,
            abs_tol=1.0e-10,
        ):
            raise ValueError("errors do not decompose")
    for t in "ctd":
        if not isclose(
            float(a[t + "var"]),
            float(b[t]["variation"]),
            rel_tol=1.0e-8,
            abs_tol=1.0e-10,
        ):
            raise ValueError("mismatched patient variation")
    return result


def matched(root):
    folder = root / "evaluation"
    plan = json.loads((folder / "plan.json").read_text())
    text, paired = plan["text"], plan["combined"]
    comparisons = (
        ("large", text),
        ("both", paired),
        (text, paired),
        ("documented", paired),
    )
    names = {k for pair in comparisons for k in pair}
    if len(names) != 5:
        raise ValueError("expected full primary readers")
    points = supported(rows(folder / "replicate/summary/eligible/support.csv"))
    main = folder / "summary/scores.csv.gz"
    again = folder / "replicate/summary/study_moments.csv.gz"
    if not main.is_file():
        main = folder / "study_scores.csv"
        again = folder / "replicate/study_moments.csv"
    first = {}
    repeat = {}
    for row in rows(main):
        key = identity(row)
        label = row["method"]
        if key in points and label in names:
            if (key, label) in first:
                raise ValueError("duplicate first run")
            first[key, label] = row
    for row in rows(again):
        key = identity(row)
        label = row["method"]
        if key in points and label in names:
            block = repeat.setdefault((key, label), {})
            channel = row["channel"]
            if channel in block or channel not in ("c", "t", "d"):
                raise ValueError("duplicate or unknown arm")
            block[channel] = row
    if (
        set(first) != set(product(points, names))
        or set(first) != set(repeat)
        or not all(len(r) == 3 for r in repeat.values())
    ):
        raise ValueError("incomplete paired results")
    return comparisons, {k: losses(first[k], repeat[k]) for k in first}


def family_means(values):
    rows = []
    for ot, policy in product(OUTCOMES, ("both", *POLICIES)):
        for metric in CHANNELS:
            totals = {}
            for (index, method), diff in values.items():
                endpoint, _, rule, law, _ = index
                if endpoint != ot or policy not in ("both", rule):
                    continue
                totals.setdefault((method, law), []).append(diff[metric])
            for (method, law), cells in sorted(totals.items()):
                left, right = zip(*cells, strict=True)
                scale = 1.0 if ot == "continuous" else 100.0
                count = len(cells)
                rows.append(
                    {
                        "ot": ot,
                        "policy": policy,
                        "metric": metric,
                        "method": method,
                        "law": law,
                        "cases": count,
                        "first": fsum(left) * scale**2 / count,
                        "second": fsum(right) * scale**2 / count,
                    }
                )
    return rows


def compare(methods, table):
    data = {}
    for row in table:
        group = row["ot"], row["policy"], row["metric"]
        d = data.setdefault(group, {})
        key = row["method"], row["law"]
        if key in d:
            raise ValueError("duplicate family")
        d[key] = row
    for (ot, policy, metric), d in sorted(data.items()):
        for a, b in methods:
            if any((m, law) not in d for m, law in product((a, b), LAWS)):
                raise ValueError("missing mechanism family")
            counts = [d[a, k]["cases"] for k in LAWS]
            if not min(counts) > 0 or counts != [d[b, k]["cases"] for k in LAWS]:
                raise ValueError("different patients across methods")
            p = [n / sum(counts) for n in counts]
            for draw, other in (("first", "second"), ("second", "first")):
                u, v = (
                    [[d[m, k][trial] for k in LAWS] for trial in (draw, other)]
                    for m in (a, b)
                )
                worst = min(range(len(LAWS)), key=lambda i: u[0][i] - v[0][i])
                for cap in LEVELS:
                    vals = contrast(p, u, v, cap)
                    item = {
                        "ot": ot,
                        "policy": policy,
                        "metric": metric,
                        "baseline": a,
                        "candidate": b,
                        "learn_on": draw,
                        "cases": sum(counts),
                        "budget": cap,
                        "worst": LAWS[worst],
                    }
                    # "opt" is the draw that chose the weights. Each draw uses
                    # exactly the same people and the same treatment comparison.
                    item.update(
                        {
                            key.replace("first_", "opt_").replace(
                                "second_", "check_"
                            ): x
                            for key, x in vals.items()
                        }
                    )
                    yield item


def write(file, data):
    if not data:
        raise ValueError("empty summary")
    with file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def main(root, dest):
    groups, values = matched(root)
    table = family_means(values)
    shifts = list(compare(groups, table))
    if len(shifts) != len(groups) * len(OUTCOMES) * 3 * len(CHANNELS) * 2 * len(LEVELS):
        raise ValueError("unexpected number of comparisons")
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "families.csv", table)
    write(dest / "changes.csv", shifts)
    print(len(values), len(table), len(shifts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    main(a.root, a.destination)
