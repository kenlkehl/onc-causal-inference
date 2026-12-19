"""Post-prediction information diagnostics for the binary transfer studies.

Nothing here is used by any reader, predictive model, or gate. Expose
aggregate scores, never the identities of directions selected with truth.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab.basis import standard
from oci.representation_lab.guided import transformations

from . import binary_information as info
from . import metrics, transport_eval, transport_records, transport_trial
from .extra_panel import checksum
from .transport_replay import HISTORICAL

VIEWS = ("large", "numeric", "both", "structured")
DRAWS = 3


def design(x, n):
    z = standard(x, n, clip=4.0, allow_missing=True)
    missing = standard(np.isnan(x).astype(float), n, clip=6.0)
    return dict(transformations(np.column_stack((z, missing)), n))


def describe(mechanism, seed, n, selected, observation):
    code = transport_trial.LAWS.index(mechanism.labels["law"])
    gen = np.random.default_rng([821269, seed, code])
    rate = gen.uniform(0.22, 0.78)
    prop = mechanism.probability if selected else np.full(len(mechanism.means), rate)
    np.testing.assert_array_equal(gen.random(n) < prop[:n], observation.a)
    np.testing.assert_array_equal(mechanism.means[n:], observation.target)
    val, c = info.distance(mechanism.means[:n], prop[:n])
    balanced, _ = info.distance(mechanism.means[:n], 0.5)
    weights, direction = info.local(mechanism.means, prop)
    d = info.center(direction[:n], weights[:n])
    sq = float(weights[:n] @ (d * d))
    meta = {
        "nats": val,
        "balanced": balanced,
        "best_common": c,
        "sigma": sq**0.5,
        "sd": float(direction[:n].std()),
        "nats_per_patient": val / n,
    }
    noise_gen = np.random.default_rng([3894610, seed, code])
    z = noise_gen.normal(size=(n, DRAWS)) / np.sqrt(weights[:n, None])
    return meta, weights, direction, np.column_stack([d, z])


def diagnostics(arrays, s, weights, direction, signals, device):
    n = s.n
    winners = info.scan(arrays, n, weights[:n], signals, device=device)
    row = {}
    for k in (1, 2, 3):
        row[f"k{k}"] = winners[k, 0].normalized
    top = max(range(1, 4), key=lambda k: row[f"k{k}"])
    row["k"] = top
    row["best"] = row[f"k{top}"]
    z = winners[top, 0].apply(arrays)
    for tag, idx in [
        ("context", slice(None, n)),
        ("external", slice(n + s.internal, None)),
        ("internal", slice(n, n + s.internal)),
    ]:
        row[tag] = info.cosine(z[idx], direction[idx], weights[idx])
    row["noise"] = float(
        np.median(
            [
                max(winners[k, j].normalized for k in (1, 2, 3))
                for j in range(1, DRAWS + 1)
            ]
        )
    )
    return row


def run(a):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.12)
    groups = transport_records.populations(a.root)
    old = transport_eval.protocol(a, groups)
    if checksum(old) != HISTORICAL:
        raise ValueError("different transfer study")
    records = []
    begin = time.monotonic()
    full = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    columns = json.loads((a.root / "manifest.json").read_text())["documented_columns"][
        :70
    ]
    for i, s in enumerate(groups):
        base, meta = transport_eval.read(a, i, s, old["representation"])
        if checksum(meta) != old["features"][i]:
            raise ValueError("different reader")
        table = full[s.rows, :70]
        views = transport_eval.views(table, columns, base, i)
        banks = {key: design(views[key], s.n) for key in VIEWS}
        for rep in range(transport_eval.REPEATS):
            parent = transport_eval.validated(
                json.loads((a.home / f"block_{i}_{rep}.json").read_text()),
                HISTORICAL,
                i,
                rep,
            )
            seed = rep * len(groups) + i
            for case in parent["cases"]:
                if case["sample"]["ot"] != "binary":
                    continue
                law = case["design"]["law"]
                assignment = case["sample"]["assignment"]
                selected = assignment == "selected"
                mech = transport_trial.make(table, s.n, seed, law)
                obs = transport_trial.observe(mech, s.n, seed, "binary", selected)
                if checksum(obs.labels) != checksum(case["sample"]) or checksum(
                    mech.labels
                ) != checksum(case["design"]):
                    raise ValueError("different simulation")
                data, w, t, signals = describe(mech, seed, s.n, selected, obs)
                for view, bank in banks.items():
                    (score,) = [
                        row
                        for row in case["values"]
                        if row["method"] == view and row["origin"] == "external"
                    ]
                    evidence = {}
                    if data["sigma"] > 1.0e-6:
                        evidence = diagnostics(bank, s, w, t, signals, a.device)
                        if (
                            evidence["best"] > data["sigma"] * 1.0002
                            or abs(
                                evidence["context"] * data["sigma"] - evidence["best"]
                            )
                            > 2e-4 * data["sigma"]
                        ):
                            raise ArithmeticError("inconsistent angle")
                    records.append(
                        {
                            "population": i,
                            "family": s.family,
                            "rep": rep,
                            "law": law,
                            "assignment": assignment,
                            "order": mech.labels["order"],
                            "width": next(iter(bank.values())).shape[1],
                            "n": s.n,
                            **data,
                            **evidence,
                            **score,
                        }
                    )
                print(
                    i, rep, len(records), round(time.monotonic() - begin, 1), flush=True
                )
    report(pd.DataFrame(records), a.out)


def report(df, out):
    if (
        len(df) != 6 * 2 * 8 * 2 * len(VIEWS)
        or df.duplicated(["population", "rep", "law", "assignment", "method"]).any()
    ):
        raise ValueError("incomplete design")
    out.mkdir(exist_ok=True, parents=True)
    df["ot"] = "binary"
    df.to_csv(out / "cases.csv", index=False)
    z = df[df.order > 0].copy()
    z["context2"] = z.context**2
    z["above"] = z.best > z.noise
    z["enough"] = z.sigma > z.noise
    z["observable"] = np.where(
        z.above, "above", np.where(z.enough, "attenuated", "weak")
    )

    def stats(x):
        point = metrics.metrics(x.mean(numeric_only=True))
        other = {
            k: float(x[k].median())
            for k in (
                "nats",
                "balanced",
                "sigma",
                "context2",
                "external",
                "best",
                "noise",
            )
        }
        other.update({k: int(x[k].sum()) for k in ("above", "enough")})
        return {"cases": len(x), **other, **point}

    for name, columns in [
        ("overall", []),
        ("orders", ["order"]),
        ("functions", ["law"]),
        ("assignment", ["assignment"]),
        ("groups", ["observable"]),
        ("omitted", ["omit"]),
    ]:
        data = (
            z
            if name != "omitted"
            else pd.concat([z[z.population != i].assign(omit=i) for i in range(6)])
        )
        keys = ["method", *columns]
        records = []
        for idx, sub in data.groupby(keys):
            records.append({**dict(zip(keys, idx, strict=True)), **stats(sub)})
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(p.parse_args())
