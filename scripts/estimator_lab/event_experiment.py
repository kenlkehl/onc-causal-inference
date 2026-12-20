"""Rare versus common binary outcomes, with no change to the hybrid fitter."""

import argparse
import json
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import torch

from oci.estimator_lab import network
from oci.estimator_lab.study import Study
from oci.representation_lab import incidence, tensor_arms

from . import device_subgroups, extra_panel, metrics
from . import event_population as design
from .confirm_models import digest
from .reader_panel import atomic
from .transport_eval import PROJECTION

FIELDS = ("block", "n", "rate", "law", "policy")
EVAL = ("cate", "avg", "arm", "cal", "ccal", "tcal")
B = 4000
BOOT = 94435219
REF = "baseline"


def protocol(a):
    if digest(a.model) != PROJECTION:
        raise ValueError("unexpected forecast model")
    sources = [
        Path(__file__),
        *(
            Path(mod.__file__)
            for mod in (incidence, design, device_subgroups, metrics, tensor_arms)
        ),
        *sorted(Path(network.__file__).parent.glob("*.py")),
    ]
    obj = {
        "sources": {"/".join(p.parts[-2:]): digest(p) for p in sources},
        "model": PROJECTION,
        "methods": list(incidence.METHODS),
        "device": a.device,
        "rates": list(design.RATES),
        "sizes": list(design.SIZES),
        "laws": list(design.LAWS),
        "policies": list(design.POLICIES),
        "populations": design.COUNT,
        "seed": design.SEED,
        "query": design.QUERY,
        "width": design.WIDTH,
        "bootstrap": [B, BOOT],
    }
    token = extra_panel.checksum(obj)
    path = a.out / "protocol.json"
    if not path.exists() and not a.frozen:
        a.out.mkdir(parents=True, exist_ok=True)
        extra_panel.put(path, obj)
    if (a.frozen and token != a.frozen) or json.loads(path.read_text()) != obj:
        raise ValueError("unmatched protocol")
    return token


def path_for(folder, key):
    block, n, rate, law, policy = key
    return folder / "cases" / str(block) / str(n) / f"{rate}_{law}_{policy}.json"


def checked(d, key, token):
    label = d["labels"]
    if d["version"] != token or tuple(label[k] for k in FIELDS) != key:
        raise ValueError("wrong experiment")
    s = d["scores"]
    diag = d["info"]
    count = label["count"]
    n = label["n"]
    if (
        sorted(s) != sorted(incidence.METHODS)
        or not isinstance(d["sample"], str)
        or len(d["sample"]) != 64
        or count != diag["events"]
        or diag["tail_count"] != min(count, n - count)
        or not np.isfinite(list(diag.values())).all()
        or not 0 <= diag["reported"] <= n
        or abs(diag["center"] - n * incidence.smooth(n, count)) > 1.0e-9
        or diag["shifted"]
        != int(abs(diag["center"] - diag["reported"]) > diag["bandwidth"])
    ):
        raise ValueError("unmatched margin")
    if (
        s["boundary"] != s["pooled" if count in (0, n) else REF]
        or s["band"] != s["log_odds" if diag["shifted"] else REF]
    ):
        raise ValueError("violated switch")
    for z in s.values():
        if (
            not np.isfinite(list(z.values())).all()
            or abs(z["dvar"] - label["effect_sd"] ** 2) > 1.0e-12
        ):
            raise ValueError("inconsistent effect truth")
        for kind in "ctd":
            if (
                abs(z[kind + "mse"] - z[kind + "ave"] - z[kind + "cmse"]) > 1.0e-12
                or z[kind + "mse"] < 0
            ):
                raise ValueError("invalid error decomposition")
    return d


def run(a):
    w = network.load(a.model)
    start = monotonic()
    for i in a.indices:
        p = design.people(i)
        for rate in design.RATES:
            control = design.risks(p, rate)
            for law, policy, n in product(design.LAWS, design.POLICIES, design.SIZES):
                key = (i, n, rate, law, policy)
                path = path_for(a.out, key)
                ex = design.example(p, control, rate, law, policy, n)
                if path.exists():
                    data = checked(json.loads(path.read_text()), key, a.frozen)
                    if data["sample"] != metrics.fingerprint(ex):
                        raise ValueError("different example")
                    continue
                arms, info = incidence.predict(ex.study, w)
                data = {
                    "version": a.frozen,
                    "sample": metrics.fingerprint(ex),
                    "labels": ex.labels,
                    "info": info,
                    "scores": {name: metrics.score(x, ex) for name, x in arms.items()},
                }
                atomic(path, checked(data, key, a.frozen))
                print(*key, round(monotonic() - start, 2), flush=True)


def collect(folder, token):
    rows = []
    for key in product(
        range(design.COUNT), design.SIZES, design.RATES, design.LAWS, design.POLICIES
    ):
        entry = checked(json.loads(path_for(folder, key).read_text()), key, token)
        for name, row in entry["scores"].items():
            rows.append({**entry["labels"], **entry["info"], "method": name, **row})
    df = pd.DataFrame(rows)
    same = df.groupby(["block", "rate", "law"])
    if (same[["control", "treated", "effect_sd"]].nunique() > 1).any().any():
        raise ValueError("different subjects across sample sizes and policies")
    g = df.groupby(["block", "n", "policy"])
    if (g.exposed.nunique() != 1).any():
        raise ValueError("different treatment groups")
    df["empty"] = (df.tail_count == 0).astype(int)
    df["bucket"] = pd.cut(
        df.tail_count,
        [-1, 0, 2, 15, 100, design.SIZES[-1]],
        labels=["0", "1-2", "3-15", "16-100", "101+"],
        ordered=True,
    ).astype(str)
    return df


def summary(df, terms):
    rows = []
    for key, trial in df.groupby(["method", *terms], sort=True):
        val = metrics.metrics(trial.mean(numeric_only=True), 10000.0)
        rows.append(
            {
                **dict(zip(["method", *terms], key, strict=True)),
                "cases": len(trial),
                "blocks": trial.block.nunique(),
                "changes": int(trial.shifted.sum()),
                "empty": int(trial["empty"].sum()),
                "control": 10000.0 * trial.control.mean(),
                "treated": 10000.0 * trial.treated.mean(),
                **val,
            }
        )
    return pd.DataFrame(rows)


def weights(seed, n_draws):
    """Resample whole populations within prognosis and direction strata."""
    rng = np.random.default_rng(seed)
    blocks = np.arange(design.COUNT)
    groups = [blocks[blocks % 6 == k] for k in range(6)]
    table = np.zeros((n_draws, design.COUNT), dtype=float)
    for group in groups:
        for _ in group:
            idx = rng.choice(group, n_draws, replace=True)
            table[np.arange(n_draws), idx] += 1.0
    return table / design.COUNT


def paired(df):
    rows = []
    boot = weights(BOOT, B)
    for (n, rate), part in df.groupby(["n", "rate"]):
        z = part.assign(
            cate=part.dmse,
            avg=part.dave,
            arm=0.5 * (part.cmse + part.tmse),
            cal=0.5 * (part.ccalsq + part.tcalsq),
            ccal=part.ccalsq,
            tcal=part.tcalsq,
        )
        g = z.groupby(["method", "block"])
        if not (g.size() == len(design.LAWS) * len(design.POLICIES)).all():
            raise ValueError("incomplete cluster")
        values = g[list(EVAL)].mean()
        base = values.loc[REF].to_numpy()
        if not np.array_equal(values.loc[REF].index, np.arange(design.COUNT)):
            raise ValueError("population order")
        for name in incidence.METHODS:
            if name == REF:
                continue
            cur = values.loc[name].to_numpy()
            change = 10000.0 * (np.sqrt(cur.mean(0)) - np.sqrt(base.mean(0)))
            draw = 10000.0 * (np.sqrt(boot @ cur) - np.sqrt(boot @ base))
            lo, hi = np.quantile(draw, [0.025, 0.975], axis=0)
            for j, k in enumerate(EVAL):
                rows.append(
                    {
                        "n": n,
                        "rate": rate,
                        "method": name,
                        "metric": k,
                        "change": change[j],
                        "lo": lo[j],
                        "hi": hi[j],
                        "lower": int((cur[:, j] < base[:, j]).sum()),
                        "equal": int((cur[:, j] == base[:, j]).sum()),
                        "blocks": len(base),
                    }
                )
    return pd.DataFrame(rows)


def deterministic(model):
    """Reproduce the development example for illustration. No inference about risks."""
    w = network.load(model)
    rng = np.random.default_rng(970024)
    x = rng.normal(size=(20512, 6))
    rows = []
    for n in (64, 256, 1024, 4096, 16384, 20480):
        a = (np.arange(n) % 4 == 1).astype(float)
        s = Study(x[:n], a, np.zeros(n), x[-32:], "binary")
        new, info = incidence.predict(s, w)
        for name, arm in new.items():
            avg = arm.mean(0)
            rows.append(
                {
                    "n": n,
                    "method": name,
                    "control": 1.0e4 * avg[0],
                    "treated": 1.0e4 * avg[1],
                    "implied": float(n * (avg @ [0.75, 0.25])),
                    "original": info["reported"],
                }
            )
    return pd.DataFrame(rows)


def report(a):
    frame = collect(a.out, a.frozen)
    dest = a.out / "summary"
    dest.mkdir(exist_ok=True)
    for title, terms in (
        ("overall", ["n", "rate"]),
        ("exposure", ["policy", "n", "rate"]),
        ("law", ["law", "n", "rate"]),
        ("realized", ["n", "rate", "bucket"]),
        ("population", ["block", "n", "rate"]),
    ):
        summary(frame, terms).to_csv(dest / (title + ".csv"), index=False)
    paired(frame).to_csv(dest / "paired.csv", index=False)
    deterministic(a.model).to_csv(dest / "zero.csv", index=False)
    print(len(frame), len(frame) // len(incidence.METHODS), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path("research_models/learned_history_large/regression.npz"),
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--indices", nargs="+", type=int, choices=range(design.COUNT))
    p.add_argument("--report", action="store_true")
    p.add_argument("--frozen")
    args = p.parse_args()
    token = protocol(args)
    if not args.frozen:
        if args.report or args.indices:
            p.error("freeze the protocol before fitting")
        print(token)
    elif bool(args.indices) == args.report:
        p.error("select either studies or a report")
    elif args.report:
        report(args)
    else:
        torch.set_num_threads(1)
        if args.device == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.07)
        with device_subgroups.isolated_solver(args.device):
            run(args)
