"""Compare the two sets of exposed development and probe records without fitting.

First verify each public archive from its own source. Here the questions are
different. Did the post-trial code see the same inputs? Which estimates,
warnings, diagnostics, test outcomes and reported numbers changed?
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

METHODS = ("reference", "candidate")
HERE = Path(__file__).resolve().parent


def require(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def table(path, *cols):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(row[key] for key in cols): row for row in rows}
    require(rows and len(rows) == len(result), f"Missing or duplicate rows in {path}")
    return result


def data(base):
    with tarfile.open(base / "development.tar.xz", "r:xz") as archive:
        for member in archive:
            if member.name.endswith("/p.npz"):
                f = archive.extractfile(member)
                require(f and member.isreg(), "Missing prediction")
                with np.load(io.BytesIO(f.read()), allow_pickle=False) as z:
                    arrays = {k: z[k] for k in z.files}
                meta = json.loads(str(arrays.pop("meta")))
                yield member.name, (meta, arrays)


def masks(extra, n):
    def mask(d, name, default=False):
        a = d.get(name)
        v = np.full(n, default, dtype=bool) if a is None else np.asarray(a)
        require(v.shape == (n,) and v.dtype == bool, "Unexpected mask")
        return v

    screen = extra.get("support_screen") or {}
    possible = np.zeros(n, dtype=bool)
    for source in (
        screen.get("factors"),
        screen.get("lexical"),
        extra.get("followup_support"),
    ):
        possible |= mask(source or {}, "query_ambiguous")
    t = ~mask(extra, "query_positivity_supported", True)
    f = mask(extra, "followup_unsupported_query_mask")
    return {"assignment": t, "followup": f, "any_warning": t | f, "ambiguous": possible}


def different(a, b):
    return sorted(
        k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k]
    )


def paths(a, b, path=""):
    """Locate diagnostic additions and edits. Count lists as a single field."""
    for k in sorted(a.keys() | b.keys()):
        at = f"{path}/{k}"
        if k not in a:
            yield "added", at
        elif k not in b:
            yield "removed", at
        elif type(a[k]) is not type(b[k]):
            yield "type_changed", at
        elif isinstance(a[k], dict):
            yield from paths(a[k], b[k], at)
        elif a[k] != b[k]:
            yield "edited", at


def changes(a, b):
    out = {}
    for k in a.keys() | b.keys():
        if k not in a or k not in b or a[k].shape != b[k].shape:
            out[k] = "availability"
        elif not np.array_equal(a[k], b[k], equal_nan=True):
            out[k] = int(
                np.count_nonzero((a[k] != b[k]) & ~(np.isnan(a[k]) & np.isnan(b[k])))
            )
    return out


def compare(before, after):
    meta, rows, jobs, pairs, probes = [], [], [], [], []
    for root in (before, after):
        md = read(root / "development.json")
        meta.append(md)
        rows.append(table(root / "development.csv", "key", "method"))
        pairs.append(table(root / "development_pairs.csv", "key"))
        items = list(data(root))
        jobs.append(dict(items))
        require(len(items) == len(jobs[-1]), "Duplicated public job")
        pr = read(root / "probes.json")
        probe = {
            r["job"]: {k: v for k, v in r.items() if k != "source"}
            for r in pr["results"]
        }
        require(
            len(probe) == len(pr["results"]) == 26
            and pr["settings"] == md["settings"]
            and all(
                r["source"] == pr["source"]
                and r["settings"] == md["settings"][r["job"].split(".")[0]]
                for r in pr["results"]
            ),
            "Wrong probe settings or jobs",
        )
        probes.append(probe)
    require(
        set(different(*meta)) <= {"source"} and meta[0]["panel"] == "development",
        "Changed development roster or settings",
    )
    require(
        len(rows[0]) == len(rows[1]) == len(jobs[0]) == len(jobs[1]) == 36
        and len(pairs[0]) == len(pairs[1]) == len(meta[0]["roster"]) == 18,
        "Wrong panel size",
    )
    require(probes[0].keys() == probes[1].keys(), "Wrong probe roster")
    diff = {}
    diag = Counter()
    leaves = {}
    seen = set()
    total = Counter()
    for i, spec in enumerate(meta[0]["roster"]):
        key = spec["key"]
        require(key not in seen, "Duplicate public study")
        seen.add(key)
        label = f"{spec['law']} draw {spec['draw']}"
        for method in METHODS:
            tables = [d[key, method] for d in rows]
            name = f"jobs/{i:02}_{method}/p.npz"
            m, a = zip(*(d[name] for d in jobs), strict=True)
            masks_list = []
            total[method] += int(tables[0]["q"])
            for md, r, x in zip(m, tables, a, strict=True):
                require(
                    md["input"] == key
                    and md["method"] == method
                    and md["prediction"] == r["prediction"],
                    "Swapped public prediction",
                )
                require(
                    md["settings"] == meta[0]["settings"][method] and md["seed"] == 0,
                    "Wrong worker settings",
                )
                require(x["cate"].shape == (int(r["q"]),), "Wrong number of queries")
                masks_list.append(masks(md["extra"], int(r["q"])))
            diag.update(different(m[0]["extra"], m[1]["extra"]))
            for verb, path in paths(m[0]["extra"], m[1]["extra"]):
                leaves.setdefault(verb, Counter()).update([path])
            item = {
                "table_columns": different(*tables),
                "array_elements": changes(*a),
                "warning_patients": changes(*masks_list),
            }
            if any(item.values()):
                diff[f"{label} {method}"] = item
        p = different(*(d[(key,)] for d in pairs))
        if p:
            diff[f"{label} paired"] = p
    return {
        "studies": len(seen),
        "jobs": len(rows[0]),
        "query_rows": dict(total),
        "development_changes": diff,
        "diagnostic_keys_with_changes": dict(diag),
        "diagnostic_paths": {k: dict(v) for k, v in leaves.items()},
        "probe_jobs": len(probes[0]),
        "probe_changes": {
            k: changed
            for k in probes[0]
            if (changed := different(probes[0][k], probes[1][k]))
        },
        "failed_probes": [[k for k, r in p.items() if not r["passed"]] for p in probes],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=HERE.parent / "public")
    parser.add_argument("--after", type=Path, default=HERE)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.before, args.after), sort_keys=True, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
