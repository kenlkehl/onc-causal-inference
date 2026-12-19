"""Matched binary study interventions, after seeing the original scores."""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logsumexp

from oci.evaluation.reference_features import reference_matrices
from oci.tabular_pfn.unified_challenge import clinical_studies

from . import arm_evidence as ae
from . import classical
from .analyze import read, write
from .evaluate import fingerprint
from .mask_bound import latent
from .prescreen import arm_contrasts

RULES = ("original", "arms", "symmetric_mix", "hint")
ASSIGN = ("randomized", "observational", "balanced")
FEATURES = ("all", "eight", "complete")


def uniforms(seed, n):
    count = n + 128
    rng = np.random.default_rng([seed, 0xC11])
    x = rng.normal(size=(count, 8))
    for _ in range(3):
        values = np.arange(count) % 2
        rng.shuffle(values[:n])
        rng.shuffle(values[n:])
    rng.poisson(np.exp(0.5 * x[:, 1]))
    return rng.random(count), np.random.default_rng([seed, 0xC15]).random(count)


def patients(j):
    n = 1280
    seed = 745240 + j
    p = 32 if j % 4 in (0, 3) else 500
    u, v = uniforms(seed, n)
    for obs in (0, 1):
        full, idx, t, e = latent(seed, n, p, not obs)
        np.testing.assert_array_equal(u < e, t)
        for d in clinical_studies(
            seed, n, 128, randomized=not obs, sign=(-1.0) ** j, widths=(p,)
        ):
            if d["endpoint"] != "binary":
                continue
            np.testing.assert_array_equal(t, d["t"])
            mask = d["X"][:, idx[:8]]
            truth = full.astype(np.float32)
            keep = np.isfinite(mask)
            np.testing.assert_array_equal(truth[keep], mask[keep])
            y0, delta = d["true_y0"], d["true_ite"]
            np.testing.assert_array_equal(v < y0 + t * delta, d["y"])
            for mode in [ASSIGN[1]] if obs else [ASSIGN[0], ASSIGN[2]]:
                a = (u < 0.5).astype(np.float32) if mode == "balanced" else t
                y = (v < y0 + a * delta).astype(np.float32)
                for feature, x in zip(FEATURES, (d["X"], mask, truth), strict=True):
                    info = {
                        "seed": seed,
                        "assignment": mode,
                        "features": feature,
                        "law": d["law"],
                        "form": d["modifier_form"],
                        "link": d["binary_link"],
                        "p": p,
                    }
                    obsidx = idx[:8] if feature == "all" else np.arange(8)
                    yield info, (x, a[:n], y[:n], None, y0[n:], delta[n:], 1.0), obsidx


def scoring_options(raw, query, t, y, idx, form):
    tr, yr, arm = classical.residuals(raw, t, y, None, query)
    r, s = tr[1], yr[1]
    x, q = reference_matrices(raw, query, 10.0)
    _, ref = classical.soft_effect(raw, query, x, q, r, s)
    z, q_sign = classical.signed(raw, query)
    intercept, center, coef, bf, _, ij = ae.design_quantities(x, z, r, s)
    width = raw.shape[1]
    singles = x.shape[1]
    pair_count = len(ij[0])
    bits = np.where(z == 0, -1, z > 0)
    residual = (s - s.mean()) / s.std()
    (b0, v0, o0), (b1, v1, o1) = [
        arm_contrasts(bits[t == a], residual[t == a], *ij) for a in (0, 1)
    ]
    valid = o0 & o1
    joint = {}
    if valid.any():
        joint, _ = ae.weight_factors(
            b0, np.where(valid, v0, 1.0), b1, np.where(valid, v1, 1.0)
        )

    def evaluate(beta):
        weights = np.zeros((width, width))
        weights[ij] = beta[singles:]
        tau = (
            intercept
            - beta @ center
            + q @ beta[:singles]
            + np.sum((q_sign @ weights) * q_sign, axis=1)
        )
        return tau, classical.reconstruct("binary", arm[1], tau)

    out = {}
    for rule in RULES[:-1]:
        pair = bf[singles:]
        if rule in joint:
            pair = np.where(valid, joint[rule], pair)
        logits = np.r_[
            bf[:singles] + np.log(0.25 / singles), pair + np.log(0.25 / pair_count)
        ]
        weights = np.exp(logits - np.logaddexp(np.log(0.5), logsumexp(logits)))
        effect, arms = evaluate(weights * coef)
        if rule == "original":
            np.testing.assert_allclose(effect, ref, rtol=1e-6, atol=1e-8)
        out[rule] = (arms, weights)
    # Only now use the known identity. No model uses the true risk or effect.
    i = idx[0]
    if form == "main":
        if x.shape[1] < width or not (np.nanstd(raw, axis=0) > 0).all():
            raise ValueError("dropped value column")
        slot = i
        basis = q[:, slot]
        eligible = None
    else:
        j = idx[{"pair": 6, "threshold": 2, "smooth": 3}[form]]
        a, b = sorted((i, j))
        [key] = np.flatnonzero((ij[0] == a) & (ij[1] == b))
        slot = singles + key
        basis = q_sign[:, a] * q_sign[:, b]
        eligible = bool(valid[key])
    weights = np.zeros_like(coef)
    weights[slot] = expit(bf[slot])
    out["hint"] = (evaluate(weights * coef)[1], weights)
    return (
        basis,
        eligible,
        {k: (means, float(w[slot]), float(w.sum())) for k, (means, w) in out.items()},
    )


def score(info, data, idx):
    x, t, y, _, control, truth, unit = data
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        basis, ok, fits = scoring_options(
            x[: len(t)],
            x[len(t) :],
            t.astype(float),
            y.astype(float),
            idx,
            info["form"],
        )
    cov = np.mean((basis - basis.mean()) * (truth - truth.mean()))
    represented = cov**2 / basis.var() if basis.var() > 0 else 0.0
    key = fingerprint(data)
    for name, (means, weight, total) in fits.items():
        yield dict(
            **info,
            rule=name,
            sha=key,
            represented=represented,
            valid=ok,
            weight=weight,
            total_mass=total,
            warnings=[str(m.message) for m in messages],
            **classical.measures(means, control, truth, unit),
        )


def run(root, part, parts):
    folder = root / "binary_diagnosis"
    folder.mkdir(exist_ok=True)
    ref = {
        r["sha"]: r["results"]["sparse_soft"]
        for f in (root / "classical").glob("scores_*.jsonl")
        for r in read(f)
    }
    for j in range(part, 24, parts):
        path = folder / f"study_{j}.jsonl"
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        cache = {}
        with tmp.open("w") as f:
            for info, data, idx in patients(j):
                key = fingerprint(data)
                if key not in cache:
                    cache[key] = list(score(info, data, idx))
                rows = [dict(r, **info) for r in cache[key]]
                if info["assignment"] != "balanced" and info["features"] == "all":
                    for k, v in ref[key].items():
                        np.testing.assert_allclose(
                            rows[0][k], v, rtol=1.0e-6, atol=1.0e-9
                        )
                for row in rows:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(path)
        print(j, len(cache), flush=True)


def summary(root):
    import pandas as pd

    folder = root / "binary_diagnosis"
    df = pd.DataFrame([r for j in range(24) for r in read(folder / f"study_{j}.jsonl")])
    cols = ["assignment", "features", "rule"]
    if len(df) != 24 * 3 * 3 * 4 * 4 or df.duplicated(["seed", "law", *cols]).any():
        raise ValueError("incomplete grid")
    if (df.groupby(["seed", "law"])["var"].std() > 1.0e-10).any():
        raise ValueError("different true effects")
    print("warnings", sum(map(len, df.warnings)))
    w = (
        np.random.default_rng(26076).multinomial(24, np.full(24, 1 / 24), size=5000)
        / 24
    )
    rows = []
    for which, g in [
        ("all", df),
        ("modifiers", df[df.law.isin(["varying", "reversal"])]),
    ]:

        def samples(frame):
            case = frame.groupby("seed")[["cmse", "var"]].mean().sort_index()
            return 100 * (1 - (w @ case.cmse.values) / (w @ case["var"].values))

        original = {
            (a, f): samples(m)
            for (a, f), m in g[g.rule == "original"].groupby(cols[:2])
        }
        for (a, f, rule), m in g.groupby(cols):
            b = samples(m)
            variance = m["var"].mean()
            entry = {
                "group": which,
                "assignment": a,
                "features": f,
                "rule": rule,
                "rmse": 100 * np.sqrt(m.mse.mean()),
                "average": 100 * np.sqrt(np.mean((m.pate - m.ate) ** 2)),
                "true_sd": 100 * np.sqrt(variance),
                "pred_sd": 100 * np.sqrt(m.pvar.mean()),
                "corr": m["cov"].mean() / np.sqrt(variance * m.pvar.mean()),
                "gain": 100 * (1 - m.cmse.mean() / variance),
                "representable": 100 * m.represented.mean() / variance,
                "weight": m.weight.mean(),
                "total": m.total_mass.mean(),
                "supported": m.valid.dropna().mean(),
            }
            for tag, delta in [
                ("gain", b),
                ("vs_original", b - original[a, f]),
                ("vs_random", b - original["randomized", f]),
                ("vs_full", b - original[a, "all"]),
                ("vs_eight", b - original[a, "eight"]),
            ]:
                entry[tag + "_lo"], entry[tag + "_hi"] = np.quantile(
                    delta, [0.025, 0.975]
                )
            rows.append(entry)
    write(folder / "comparison.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int, nargs="?", default=0)
    p.add_argument("--parts", type=int, default=4)
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not 0 <= args.part < args.parts:
        p.error("part out of range")
    if args.summary:
        summary(args.root)
    else:
        run(args.root, args.part, args.parts)
