"""Context-only, non-neural competitors for the tabular comparison.

All regressions and screens see only factual context data. Oracle labels enter
only in the outer scoring function. See docs/pfn_estimator_classical_design_2026-12-18.md.
"""

import argparse
import json
import time
import warnings
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import StratifiedKFold

from oci.evaluation.cate_baselines import build_baselines, load_baseline_spec
from oci.evaluation.continuous import _ALPHAS, ContinuousReference
from oci.evaluation.reference_features import reference_matrices
from oci.evaluation.rmst import RMSTReference, km_area
from scripts.evaluate_pfn_v5_pilot import panels

from .analyze import read
from .evaluate import fingerprint
from .nested import cases as nested_cases
from .panels import new_panels
from .prescreen import augment, select, thresholds
from .run import SEEDS, digest_file

METHODS = ("mean", "separate", "ridge_r", "sparse_constant", "sparse_soft")


def impute(time, event, t, train):
    """Arm-specific Kaplan-Meier conditional area fitted on train rows only."""
    if event is None:
        return time.astype(float)
    imputed = time.astype(float).copy()
    for arm in (0, 1):
        fit = train[t[train] == arm]
        if not len(fit):
            raise ValueError("empty treatment group")
        grid, inv, count = np.unique(time[fit], return_inverse=True, return_counts=True)
        d = np.bincount(inv, weights=event[fit])
        surv = np.r_[1.0, np.cumprod(1 - d / np.cumsum(count[::-1])[::-1])]
        edges = np.r_[0.0, grid, 1.0]
        tail = np.cumsum((surv * np.diff(edges))[::-1])[::-1]
        changed = (t == arm) & (event == 0) & (time < 1)
        j = np.searchsorted(grid, time[changed], side="right")
        target = edges[j] + tail[j] / np.maximum(surv[j], 1.0e-14)
        imputed[changed] = np.clip(target, time[changed], 1.0)
    return imputed


def separate_arms(raw, t, y, event, query, outcome):
    if outcome == "binary":
        model = next(
            m
            for m in build_baselines(load_baseline_spec()[0])
            if m.name == "t_learner_hgb"
        )
        pred = model.fit(raw, t, y, seed=41).predict(query)
        return np.column_stack([pred["mu0"], pred["mu1"]])
    spec = SimpleNamespace(
        horizon_days=1.0,
        query_ids=range(len(query)),
        cohort_id="unsealed",
        cluster_key=None,
        dgp_key=None,
    )
    batch = SimpleNamespace(
        outcome_type=outcome,
        spec=spec,
        t_ctx=t,
        y_ctx=y,
        event_ctx=event,
        X_ctx=raw,
        X_q=query,
    )
    model = (
        ContinuousReference("boost", model="boosting")
        if outcome == "continuous"
        else RMSTReference("cox", model="cox")
    )
    result = model.predict(batch)[0]
    return np.column_stack([result.mu0, result.mu1])


def elastic_net(x, labels, b):
    if np.ptp(labels) == 0 or not x.any():
        return np.full(len(b), labels.mean())
    norm = np.max(abs(x.T @ (labels - labels.mean()))) / (0.85 * len(x))
    if norm < 1.0e-14:
        return np.full(len(b), labels.mean())
    alphas = norm * np.geomspace(1.0, 0.01, 30)
    model = ElasticNetCV(
        l1_ratio=0.85, alphas=alphas, n_jobs=1, cv=3, tol=1.0e-4, max_iter=4000
    )
    return model.fit(x, labels).predict(b)


def residuals(raw, t, y, event, query):
    """Refit the pair searches, missing feature map and working times in every fold."""
    folds = StratifiedKFold(
        n_splits=min(3, int(t.sum()), int(len(t) - t.sum())),
        shuffle=True,
        random_state=41,
    )
    nuisance = np.empty((2, len(t), 2))
    marginals = []
    observed = np.empty(len(t))
    for train, held in folds.split(raw, t):
        holdout = np.concatenate([raw[held], query])
        work = impute(y, event, t, train)
        observed[held] = work[held]
        a, b = reference_matrices(raw[train], holdout, 10.0)
        labels = np.column_stack([t[train], work[train]])
        reg = RidgeCV(alphas=_ALPHAS, alpha_per_target=True).fit(a, labels)
        ridge = reg.predict(b)
        selected = select(
            raw[train], t[train], y[train], event[train] if event is not None else None
        )
        if selected:
            new, _ = augment(
                np.concatenate([raw[train], holdout]), len(train), selected
            )
            a, b = reference_matrices(new[: len(train)], new[len(train) :], 10.0)
        sparse = np.column_stack([elastic_net(a, z, b) for z in labels.T])
        values = np.stack([ridge, sparse])
        nuisance[:, held] = values[:, : len(held)]
        marginals.append(values[:, len(held) :])
    pred = np.mean(marginals, axis=0)
    pred[:, :, 0] = np.clip(pred[:, :, 0], 0.05, 0.95)
    treatment = t[None, :] - np.clip(nuisance[:, :, 0], 0.05, 0.95)
    response = observed[None, :] - nuisance[:, :, 1]
    return treatment, response, pred


def signed(raw, query):
    cut = thresholds(raw)

    def transform(x):
        return np.where(np.isfinite(x) & np.isfinite(cut), 2.0 * (x > cut) - 1.0, 0.0)

    return transform(raw), transform(query)


def bivariate_stats(z, w, b, meat, ij):
    """Cross-products for all interaction columns, without an N x P^2 array."""
    pairs = []
    for x, u in [(z, w), (z * z, w), (z, b), (z, meat), (z * z, meat)]:
        pairs.append((x.T @ (x * u[:, None]))[ij])
    return pairs


def soft_effect(raw, query, x, q, t, y):
    """One possible effect component beyond a common adjustable intercept.

    Each term enters a weighted regression after partialling out the intercept.
    Log marginal likelihoods are computed from approximate sampling variances.
    """
    w = t * t
    a = t @ y / w.sum()
    r = y - a * t
    variance = np.mean(r * r)
    if variance < 1.0e-12:
        return a, np.full(len(query), a)
    score = t * r
    meat = score**2
    z, zq = signed(raw, query)
    ij = np.triu_indices(z.shape[1], 1)
    terms = bivariate_stats(z, w, score, meat, ij)
    wx, wx2, sx, vx, vx2 = [
        np.r_[left, right]
        for left, right in zip(
            [w @ x, w @ (x * x), score @ x, meat @ x, meat @ (x * x)],
            terms,
            strict=True,
        )
    ]
    center = wx / w.sum()
    info = wx2 - wx * center
    numer = sx - score.sum() * center
    valid = info > 1.0e-8 * w.sum()
    denom = np.where(valid, info, 1.0)
    robust = (vx2 - 2 * center * vx + center**2 * meat.sum()) / denom**2
    sampling = np.maximum(robust, variance / denom)
    estimate = np.where(valid, numer / denom, 0.0)
    n_single = x.shape[1]
    n_pair = len(ij[0])
    prob = np.r_[
        np.full(n_single, 0.25 / n_single), np.full(n_pair, 0.25 / max(n_pair, 1))
    ]
    scale2 = variance * np.array([0.1, 0.3, 0.6])[:, None] ** 2
    frac = scale2 / (scale2 + sampling)
    logits = 0.5 * (np.log1p(-frac) + frac * estimate**2 / sampling)
    logits[:, ~valid] = 0.0
    logits += np.log(prob / len(scale2))
    normal = np.logaddexp(np.log(1 - prob.sum()), logsumexp(logits))
    beta = estimate * (np.exp(logits - normal) * frac).sum(0)
    bmat = np.zeros((raw.shape[1], raw.shape[1]))
    bmat[ij] = beta[n_single:]
    tau = a - beta @ center + q @ beta[:n_single] + np.sum((zq @ bmat) * zq, axis=1)
    return a, tau


def reconstruct(ep, marginal, tau, constant=False):
    e, m = marginal.T
    if ep != "continuous" and constant:
        tau = np.clip(tau, -1.0, 1.0)
        arm0 = np.clip(m - e * tau, np.maximum(0, -tau), np.minimum(1.0, 1.0 - tau))
        return np.column_stack([arm0, arm0 + tau])
    arms = np.column_stack([m - e * tau, m + (1 - e) * tau])
    return arms if ep == "continuous" else arms.clip(0.0, 1.0)


def predict(raw, t, y, event, query, endpoint):
    t = t.astype(float)
    y = y.astype(float)
    means = np.array(
        [
            y[t == a].mean()
            if event is None
            else km_area(y[t == a], event[t == a], 1.0)
            for a in (0, 1)
        ]
    )
    out = {"mean": np.tile(means, (len(query), 1))}
    out["separate"] = separate_arms(raw, t, y, event, query, endpoint)
    tr, yr, arms = residuals(raw, t, y, event, query)
    x, q = reference_matrices(raw, query, 10.0)
    reg = RidgeCV(alphas=_ALPHAS)
    tau = reg.fit(x, yr[0] / tr[0], sample_weight=tr[0] ** 2).predict(q)
    out["ridge_r"] = reconstruct(endpoint, arms[0], tau)
    a, tau = soft_effect(raw, query, x, q, tr[1], yr[1])
    out["sparse_constant"] = reconstruct(
        endpoint, arms[1], np.full(len(query), a), True
    )
    out["sparse_soft"] = reconstruct(endpoint, arms[1], tau)
    return out


def study_inputs(root):
    folder = root / str(SEEDS[0]) / "base"
    prior = json.loads((folder / "design.json").read_text())["prior"]
    prior["role_hint_prob"] = 0.0
    main = read(folder / "evaluation.jsonl")
    expected = [
        r["sha"] for r in main if r["panel"] == "exact" or r["split"] != "development"
    ]
    nested = json.loads((root / "nested.json").read_text())

    def stream():
        for meta, data in islice(panels(None, 12), 36):
            yield dict(meta, split="development"), data
        for meta, data in new_panels(prior):
            yield (
                dict(
                    meta,
                    split="structural" if meta["panel"] == "structural" else "fresh",
                ),
                data,
            )
        for meta, data in nested_cases(nested["populations"]):
            yield dict(meta, split="nested"), data

    for (meta, data), expected_sha in zip(
        stream(), expected + nested["sha"], strict=True
    ):
        if fingerprint(data) != expected_sha:
            raise ValueError("case changed")
        yield dict(meta, n=len(data[1]), p=data[0].shape[1], sha=expected_sha), data


def measures(arms, control, effect, unit):
    mu = arms / unit
    target = np.column_stack([control, control + effect]) / unit
    truth = effect.astype(float) / unit
    pred = mu[:, 1] - mu[:, 0]
    errors = pred - truth
    return {
        "mse": np.mean(errors**2),
        "cmse": errors.var(),
        "arm": np.mean((mu - target) ** 2),
        "pate": pred.mean(),
        "ate": truth.mean(),
        "pvar": pred.var(),
        "var": truth.var(),
        "cov": np.mean((pred - pred.mean()) * (truth - truth.mean())),
    }


def fit(root, index, parts):
    start = time.monotonic()
    folder = root / "classical"
    folder.mkdir(exist_ok=True)
    path = folder / f"scores_{index}_{parts}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".tmp")
    old = []
    if tmp.exists():
        old = [json.loads(v) for v in tmp.read_text().split("\n")[:-1]]
        tmp.write_text("".join(json.dumps(v) + "\n" for v in old))
    script = digest_file(__file__)
    count = 0
    with tmp.open("a") as f:
        for i, (meta, data) in enumerate(study_inputs(root)):
            if i % parts != index:
                continue
            count += 1
            if count <= len(old):
                record = old[count - 1]
                if (
                    record["sha"] != meta["sha"]
                    or record["script"] != script
                    or record["case_id"] != i
                ):
                    raise ValueError("different recovery inputs")
                continue
            x, t, y, event, control, effect, unit = data
            print(
                "case",
                i,
                meta["ot"],
                meta["panel"],
                len(t),
                x.shape[1],
                round(time.monotonic() - start, 1),
                flush=True,
            )
            with warnings.catch_warnings(record=True) as issues:
                warnings.simplefilter("always", ConvergenceWarning)
                estimates = predict(x[: len(t)], t, y, event, x[len(t) :], meta["ot"])
            warnings_seen = [str(w.message) for w in issues]
            report = {
                k: measures(v, control, effect, unit) for k, v in estimates.items()
            }
            row = dict(
                meta, case_id=i, script=script, results=report, warnings=warnings_seen
            )
            f.write(json.dumps(row, allow_nan=False, default=lambda z: z.item()) + "\n")
            f.flush()
    if count != len(range(index, 1452, parts)) or len(old) > count:
        raise ValueError("bad case count")
    tmp.replace(path)
    print("done", count, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("part", type=int)
    p.add_argument("--parts", type=int, default=5)
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error("expected part in range")
    fit(args.root, args.part, args.parts)
