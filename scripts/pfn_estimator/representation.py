"""Matched change of basis at the input to a multimodal effect estimator."""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import hadamard, helmert
from sklearn.model_selection import KFold, StratifiedKFold

from oci.evaluation.reference_features import reference_matrices

from . import classical
from .analyze import read, write
from .evaluate import fingerprint
from .run import SEEDS

BLOCKS = 24
SIZES = (1280, 5000, 20000)
ENCODINGS = ("aligned", "distributed")
FACTORS = ("concept", "structured_x_concept", "two_concepts")
LAWS = ("null",) + tuple(
    prefix + "_" + v for prefix in ("effect", "confounded") for v in FACTORS
)
CANDIDATES = ("constant", "structured", "linear", "cross", "quadratic")
METHODS = ("explicit", "effect_only", "joint", "joint_constant")
ALIGNED = helmert(32)[::-1, ::-1].copy()
DENSE = hadamard(32)[1:] / np.sqrt(32.0)


def populations(block, sizes=SIZES):
    rng = np.random.default_rng([842610, block])
    count = max(SIZES) + 128
    w, c, d = rng.choice([-1.0, 1.0], (3, count))
    rest = rng.standard_normal((count, 29))
    rest *= np.sqrt(29.0) / np.linalg.norm(rest, axis=1, keepdims=True)
    latent = np.column_stack([c, d, rest]) * np.sqrt(32.0 / 31.0)
    aligned, dense = (latent @ a for a in (ALIGNED, DENSE))
    np.testing.assert_allclose(
        aligned[:128] @ aligned[:128].T, dense[:128] @ dense[:128].T, atol=1.0e-10
    )
    for z, basis in zip((aligned, dense), (ALIGNED, DENSE), strict=True):
        np.testing.assert_allclose(z @ basis[:2].T, latent[:, :2], atol=1.0e-10)
    u, v = rng.random((2, count))
    for n in sizes:
        patients = np.r_[0:n, count - 128 : count]
        for law in LAWS:
            index = LAWS.index(law)
            signal = (c, w * c, c * d)[(index - 1) % 3]
            effect = (
                0.12 * (-1.0) ** block * signal
                if law.startswith("effect")
                else np.zeros(count)
            )
            h = signal if law.startswith("confounded") else np.zeros(count)
            t = (u < 0.5 + 0.30 * h).astype(float)
            control = 0.5 + 0.135 * h - 0.5 * effect
            y = (v < control + t * effect).astype(float)
            for coding, z in zip(ENCODINGS, (aligned, dense), strict=True):
                x = np.column_stack([w[patients], z[patients]])
                meta = {
                    "panel": "representation",
                    "ot": "binary",
                    "seed": block,
                    "n": n,
                    "law": law,
                    "coding": coding,
                }
                yield meta, (x, t[:n], y[:n], None, control[-128:], effect[-128:], 1.0)


def candidate_predictions(raw, r, s, query):
    """Fit s ~ r*(a + h), with the same ridge penalty in all directions."""
    w = r * r
    common = (r @ s) / w.sum()
    b = r * (s - r * common)
    z = raw[:, 1:]
    q = query[:, 1:]
    moment = z.T @ (z * b[:, None])
    vals, directions = np.linalg.eigh((moment + moment.T) * 0.5)
    v = directions[:, np.argsort(abs(vals))[-2:]]

    def one(x, y):
        center = (w @ x) / w.sum()
        design = (x - center) * r[:, None]
        slope = np.linalg.solve(
            design.T @ design + np.eye(x.shape[1]), design.T @ (s - r * common)
        )
        return common + (y - center) @ slope

    return np.column_stack(
        [
            np.full(len(query), common),
            one(raw[:, :1], query[:, :1]),
            one(z, q),
            one(z * raw[:, :1], q * query[:, :1]),
            one((z @ v) ** 2, (q @ v) ** 2),
        ]
    )


def chosen(raw, r, s, query):
    loss = np.zeros(len(CANDIDATES))
    for train, held in KFold(3, shuffle=True, random_state=7139).split(raw):
        y = candidate_predictions(raw[train], r[train], s[train], raw[held])
        loss += ((s[held, None] - r[held, None] * y) ** 2).sum(0)
    idx = loss.argmin()
    return candidate_predictions(raw, r, s, query)[:, idx], CANDIDATES[idx]


def joint_residuals(raw, t, y, query):
    result = np.zeros((len(t), 2))
    arms = []
    choices = []
    for train, held in StratifiedKFold(3, shuffle=True, random_state=41).split(raw, t):
        both = np.vstack([raw[held], query])
        fitted = [
            chosen(raw[train], np.ones(len(train)), s[train], both) for s in (t, y)
        ]
        pred = np.column_stack([v for v, _ in fitted])
        result[held] = pred[: len(held)]
        arms.append(pred[len(held) :])
        choices.append([name for _, name in fitted])
    avg = np.mean(arms, axis=0)
    avg[:, 0] = np.clip(avg[:, 0], 0.05, 0.95)
    return t - np.clip(result[:, 0], 0.05, 0.95), y - result[:, 1], avg, choices


def predict(x, t, y):
    n = len(t)
    raw, query = x[:n], x[n:]
    tr, yr, marginal = classical.residuals(raw, t, y, None, query)
    a, q = reference_matrices(raw, query, 10.0)
    _, old = classical.soft_effect(raw, query, a, q, tr[1], yr[1])
    change, change_rule = chosen(raw, tr[1], yr[1], query)
    r, s, arms, first = joint_residuals(raw, t, y, query)
    tau, rule = chosen(raw, r, s, query)
    common = np.full(len(query), r @ s / (r @ r))
    fits = {
        "explicit": classical.reconstruct("binary", marginal[1], old),
        "effect_only": classical.reconstruct("binary", marginal[1], change),
        "joint": classical.reconstruct("binary", arms, tau),
        "joint_constant": classical.reconstruct("binary", arms, common, True),
    }
    return fits, {
        "assignment_and_outcome": first,
        "effect": rule,
        "alternative_effect": change_rule,
    }


def run(root, part, parts):
    folder = root / "representation"
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    for block in range(part, BLOCKS, parts):
        out = folder / f"score_{block}.jsonl"
        if out.exists():
            continue
        tmp = out.with_suffix(".tmp")
        with tmp.open("w") as f:
            for meta, data in populations(block):
                x, t, y, _, mu, tau, unit = data
                with warnings.catch_warnings(record=True) as msgs:
                    warnings.simplefilter("always")
                    fits, choices = predict(x, t, y)
                results = {
                    name: classical.measures(pred, mu, tau, unit)
                    for name, pred in fits.items()
                }
                deltas = {name: pred[:, 1] - pred[:, 0] for name, pred in fits.items()}
                if meta["coding"] == "aligned":
                    ref = deltas
                else:
                    for key, delta in deltas.items():
                        results[key]["rotation_mse"] = float(
                            np.mean((ref[key] - delta) ** 2)
                        )
                row = dict(
                    **meta,
                    sha=fingerprint(data),
                    choices=choices,
                    results=results,
                    warnings=[str(w.message) for w in msgs],
                )
                f.write(json.dumps(row, allow_nan=False) + "\n")
                if meta["law"] == LAWS[-1] and meta["coding"] == "distributed":
                    print(
                        block, meta["n"], round(time.monotonic() - start, 1), flush=True
                    )
        tmp.replace(out)


def summary(root, pfn=False):
    import pandas as pd

    folder = root / "representation"
    collection = []
    for i in range(BLOCKS):
        for row in read(folder / f"score_{i}.jsonl"):
            for name, values in row["results"].items():
                collection.append(
                    dict(
                        block=i,
                        n=row["n"],
                        law=row["law"],
                        coding=row["coding"],
                        sha=row["sha"],
                        name=name,
                        warnings=len(row["warnings"]),
                        **values,
                    )
                )
    keys = ["block", "n", "law", "coding"]
    frame = pd.DataFrame(collection)
    if (
        len(frame) != BLOCKS * len(SIZES) * len(LAWS) * 2 * len(METHODS)
        or frame.duplicated(keys + ["name"]).any()
    ):
        raise ValueError("incomplete scores")
    print("warnings", frame[frame.name == "explicit"].warnings.sum())
    if pfn:
        records = []
        for seed in SEEDS:
            model = root / str(seed) / "base"
            rh = json.loads((model / "evaluation.json").read_text())["weights"]
            for row in read(model / "representation.jsonl"):
                if row["weights"] != rh:
                    raise ValueError("mismatched model hash")
                records.append(dict(block=row["seed"], **row))
        visits = pd.DataFrame(records)
        ref = (
            frame[(frame.name == "explicit") & (frame.n < 20000)]
            .set_index(keys)
            .sort_index()
        )
        for seed in SEEDS:
            by = visits[visits.train == seed].set_index(keys).sort_index()
            if not ref.sha.equals(by.sha):
                raise ValueError("different cases")
            np.testing.assert_allclose(by[["var", "ate"]], ref[["var", "ate"]])
        # Average squared losses before roots. Keep bias on its signed scale.
        vals = visits.groupby(keys, as_index=False)[
            ["mse", "cmse", "pate", "ate", "var", "pvar", "cov", "rotation_mse"]
        ].mean()
        vals["name"] = "hybrid"
        frame = pd.concat([frame, vals], ignore_index=True)
    weights = (
        np.random.default_rng(73278).multinomial(
            BLOCKS, np.full(BLOCKS, 1 / BLOCKS), size=5000
        )
        / BLOCKS
    )
    rows = []
    for (n, law, name), f in frame.groupby(["n", "law", "name"]):
        a, b = (f[f.coding == k].sort_values("block") for k in ENCODINGS)
        if not (len(a) == len(b) == BLOCKS):
            raise ValueError("bad pairing")
        before, after = [100 * np.sqrt(g.mse.mean()) for g in (a, b)]
        lo, hi = np.quantile(
            100 * (np.sqrt(weights @ b.mse.values) - np.sqrt(weights @ a.mse.values)),
            [0.025, 0.975],
        )
        signal = a["var"].mean()
        rows.append(
            {
                "n": n,
                "law": law,
                "method": name,
                "blocks": BLOCKS,
                "aligned": before,
                "distributed": after,
                "change": after - before,
                "lower": lo,
                "upper": hi,
                "rotation_rms": 100 * np.sqrt(b.rotation_mse.mean()),
                "aligned_bias": 100 * (a.pate - a.ate).mean(),
                "distributed_bias": 100 * (b.pate - b.ate).mean(),
                "aligned_gain": 100 * (1 - a.cmse.mean() / signal) if signal else None,
                "distributed_gain": 100 * (1 - b.cmse.mean() / signal)
                if signal
                else None,
            }
        )
    write(folder / "comparison.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int, nargs="?", default=0)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--summary", action="store_true")
    p.add_argument("--pfn", action="store_true")
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error("part out of range")
    torch.set_num_threads(1)
    if args.summary:
        summary(args.root, args.pfn)
    else:
        run(args.root, args.part, args.parts)
