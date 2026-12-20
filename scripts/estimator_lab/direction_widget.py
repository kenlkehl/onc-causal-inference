"""Build an offline calculator from aggregate quadrature results, using the standard library."""

import argparse
import csv
import json
import math
from pathlib import Path

TEMPLATE = Path(__file__).with_suffix(".html.in")
FIELDS = (
    "spread",
    "retained",
    "incidence",
    "observed",
    "available",
    "linear",
    "info",
    "variance",
    "excess",
)


def keys():
    for retained in (1.0, 0.8, 0.6, 0.3, 0.1):
        for value in (0.025, 0.05, 0.10, 0.15, 0.20):
            for endpoint, incidence, observed in (
                ("binary", 0.5, 1.0),
                ("binary", 0.2, 1.0),
                ("continuous", 0.0, 1.0),
                ("rmst", 0.5, 1.0),
                ("rmst", 0.5, 0.7),
                ("rmst", 0.5, 0.4),
            ):
                yield (
                    endpoint,
                    round(value * (3 if endpoint == "continuous" else 1), 6),
                    retained,
                    incidence,
                    observed,
                )


def table(path):
    data = []
    found = set()
    expected = set(keys())
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            code = row["ot"]
            x = {k: float(row[k]) for k in FIELDS}
            key = (
                code,
                round(x["spread"], 6),
                x["retained"],
                x["incidence"],
                x["observed"],
            )
            if (
                key in found
                or key not in expected
                or not all(math.isfinite(v) for v in x.values())
                or x["info"] <= 0
                or x["variance"] <= 0
                or x["linear"] ** 2 > x["available"] + 1.0e-10
                or x["available"] > x["spread"] ** 2 + 1.0e-10
            ):
                raise ValueError("unrecognized direction or invalid moment")
            found.add(key)
            data.append({"ot": code, **x})
    if found != expected:
        raise ValueError("incomplete calculation")
    return data


def render(path):
    text = TEMPLATE.read_text(encoding="utf-8")
    if text.count("__LAWS__") != 1:
        raise ValueError("missing data placeholder")
    return text.replace(
        "__LAWS__", json.dumps(table(path), separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(render(a.input), encoding="utf-8")
