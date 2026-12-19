"""Which interactions belong in adjustment for a study mean?

Replay the unsealed 22-cohort study with the exact assignments, outcomes and
folds used for the earlier balancing study. Reproduce the reference metrics
inside every run before scoring changes. Never pass a population mechanism,
the common factors or the query population to a variable search.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from oci.representation_lab import common_product, joint_balance

from . import balance_study as pair
from . import transport_eval, transport_records, transport_trial
from .confirm_models import digest
from .extra_panel import checksum


def comparisons(raw, n, inputs, seed, law, endpoint, selected, *, device):
    designed = transport_trial.make(raw, n, seed, law)
    obs = transport_trial.observe(designed, n, seed, endpoint, selected)
    results = {}
    for reader in pair.READERS:
        study = transport_eval.factual(inputs[reader], n, obs, endpoint)
        results[reader] = joint_balance.estimate(study, device=device)
    target = pair.context_target(designed, n, seed, endpoint, selected, obs)
    labels = designed.labels
    rows = []
    for reader, fits in results.items():
        for name in joint_balance.VARIANTS:
            for row in pair.score(fits[name], obs.a, target, obs.unit, labels["sign"]):
                rows.append(
                    {
                        "fit": name,
                        "reader": reader,
                        "endpoint": endpoint,
                        "law": law,
                        "policy": obs.labels["assignment"],
                        "common": len(labels["common"]),
                        "censor": obs.labels["censor"],
                        **row,
                    }
                )
    return rows


def spec(a, groups):
    existing = pair.specification(a, groups)
    if existing != json.loads((a.ref / "protocol.json").read_text()):
        raise ValueError("incorrect reference comparison")
    return {
        "basis": digest(Path(common_product.__file__)),
        "fit": digest(Path(joint_balance.__file__)),
        "study": digest(Path(__file__)),
        "original": checksum(existing),
        "device": a.device,
        "conditions": list(joint_balance.VARIANTS),
        "families": [g.family for g in groups],
    }


def validate(rows, anchor):
    def key(x):
        return tuple(
            x[field] for field in ("law", "endpoint", "policy", "reader", "method")
        )

    expected = {key(r): r for r in anchor}
    seen = set()
    for r in rows:
        k = key(r)
        if k not in expected or set(r) != (set(expected[k]) | {"fit"}):
            raise ValueError("wrong condition")
        record = (r["fit"], k)
        if record in seen:
            raise ValueError("repeated condition")
        seen.add(record)
        for t, v in expected[k].items():
            if isinstance(v, str) or t == "common":
                if r[t] != v:
                    raise ValueError("changed patient setting")
            elif not np.isfinite(r[t]):
                raise ValueError("nonfinite score")
            elif r["fit"] == "pair" and not np.isclose(r[t], v, rtol=1e-7, atol=1.0e-9):
                raise ValueError(f"mismatched baseline {t}")
    if seen != {(name, k) for name in joint_balance.VARIANTS for k in expected}:
        raise ValueError("incomplete comparison")
    return rows


def observed(a, specification, i, r, j, *, data=None):
    block = json.loads((a.ref / f"part_{i}_{r}.json").read_text())
    pair.validate(block, specification["original"], i, r)
    law, endpoint, selected = list(pair.tasks())[j]
    policy = "selected" if selected else "randomized"
    targets = [
        t
        for t in block["cases"]
        if (t["law"], t["endpoint"], t["policy"]) == (law, endpoint, policy)
    ]
    filename = a.out / f"site_{i}_{r}" / f"condition_{j:02}.json"
    key = [a.frozen, i, r, j]
    if not filename.exists() and data is not None:
        raw, n, inputs, count = data
        rows = comparisons(
            raw, n, inputs, count * r + i, law, endpoint, selected, device=a.device
        )
        validate(rows, targets)
        filename.parent.mkdir(parents=True, exist_ok=True)
        part = filename.with_suffix(".partial")
        part.write_text(json.dumps({"key": key, "results": rows}, allow_nan=False))
        part.replace(filename)
    part = json.loads(filename.read_text())
    if part["key"] != key:
        raise ValueError("wrong inputs or design")
    return validate(part["results"], targets)


def report(a, studies, groups):
    import pandas as pd

    records = []
    for i, group in enumerate(groups):
        for r in range(transport_eval.REPEATS):
            for j, _ in enumerate(pair.tasks()):
                records.extend(
                    {"population": group.family, "repeat": r, **x}
                    for x in observed(a, studies, i, r, j)
                )
    x = pd.DataFrame(records)
    a.report.mkdir(parents=True, exist_ok=True)
    x.to_csv(a.report / "cases.csv", index=False)
    pooled = ["endpoint", "reader", "policy", "fit", "method"]
    for category in (None, "common", "population", "censor"):
        by = pooled + ([category] if category else [])
        pair.summary(x, by).to_csv(
            a.report / ((category or "overall") + ".csv"), index=False
        )
    keep = x[x.method == "balance"]
    without = [
        pair.summary(keep[keep.population != g.family], pooled).assign(omitted=g.family)
        for g in groups
    ]
    pd.concat(without).to_csv(a.report / "omit.csv", index=False)


def run(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    groups = transport_records.populations(a.root)
    meta = spec(a, groups)
    file = a.out / "protocol.json"
    if not a.frozen:
        if a.indices or a.report:
            raise ValueError("freeze protocol before evaluation")
        a.out.mkdir(parents=True, exist_ok=True)
        if file.exists() and json.loads(file.read_text()) != meta:
            raise ValueError("different comparison")
        file.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        print(checksum(meta))
        return
    if checksum(meta) != a.frozen or json.loads(file.read_text()) != meta:
        raise ValueError("different inputs")
    if a.report:
        return report(a, meta, groups)
    if not a.indices:
        raise ValueError("expected one or more population indices")
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    matrix = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    schema = json.loads((a.root / "manifest.json").read_text())["documented_columns"][
        :70
    ]
    identity = json.loads((a.home / "protocol.json").read_text())["representation"]
    start = time.monotonic()
    for i in a.indices:
        group = groups[i]
        inputs, _ = transport_eval.read(a, i, group, identity)
        raw = matrix[group.rows, :70]
        values = transport_eval.views(raw, schema, inputs, i)
        data = raw, group.n, values, len(groups)
        for r in a.repeats:
            for j in a.conditions:
                observed(a, meta, i, r, j, data=data)
                print(i, r, j, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--ref", type=Path, default=Path("lab/reader_work/balance"))
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--indices", nargs="+", type=int, choices=range(6))
    p.add_argument(
        "--repeats",
        nargs="+",
        type=int,
        choices=range(transport_eval.REPEATS),
        default=list(range(transport_eval.REPEATS)),
    )
    p.add_argument(
        "--conditions",
        nargs="+",
        type=int,
        choices=range(len(list(pair.tasks()))),
        default=list(range(len(list(pair.tasks())))),
    )
    p.add_argument("--report", type=Path)
    p.add_argument("--frozen")
    run(p.parse_args())
