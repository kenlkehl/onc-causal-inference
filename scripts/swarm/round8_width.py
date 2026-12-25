"""Public width stresses. Fit the full estimator twice at each input width.

The first four cases reproduce the public Round 7 width generator with fresh
draws. Keep its calculation here to avoid importing any earlier study suite.
The two additional nulls and diffuse binary have separate constructions.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.schema import FactualStudy
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.round8_factual import (
    BASE,
    SEED,
    canonical,
    fingerprint,
    require,
    sha,
    stripped,
    validate_prediction,
)

WIDE = ("sparse", "dense", "product", "zero")
CASES = WIDE + ("correlated_null", "diffuse_binary", "product_null")
DRAWS = tuple(range(8120, 8126))
EXTRAS = (0, 160)
ARMS = ("off", "wide")
JOBS = {
    f"{case}.{draw}.{extra}.{arm}": (case, draw, extra, arm)
    for draw in DRAWS
    for case in CASES
    for extra in EXTRAS
    for arm in ARMS
}


def _width_world(key, draw, extra):
    """Add independent nuisance columns and permute. Keep patient variables fixed."""
    if key not in WIDE or draw < 0 or extra < 0:
        raise ValueError("Bad public stress case")
    n, nq, p = 640, 400, 18
    rng = np.random.default_rng([231286, draw])
    x = rng.normal(size=(n + nq, p))
    w = rng.normal(size=p)
    w /= np.linalg.norm(w)
    log_odds = (
        0.84 * x[:, 3] + 0.63 * x[:, 1] - 0.58 * x[:, 5] + 0.38 * x[:, 1] * x[:, 2]
    )
    propensity = 0.06 + 0.88 * expit(log_odds)
    base = (
        0.8 * x[:, 1]
        + 0.6 * x[:, 3]
        + 0.5 * x[:, 7]
        + 0.42 * np.tanh(x[:, 6])
        + 0.26 * x[:, 1] * x[:, 2]
    )
    interaction = 0.8 * x[:, 8] * x[:, 3] + 0.6 * x[:, 4] * x[:, 2]
    linear = 0.72 * x[:, 9] + 0.6 * x[:, 1] - 0.35 * x[:, 5]
    effect = {
        "sparse": linear,
        "dense": x @ w,
        "product": interaction,
        "zero": np.zeros(len(x)),
    }[key]
    target = 0.0 if key == "zero" else -0.20
    tau = target + 0.84 * effect
    a = rng.binomial(1, propensity[:n])
    y = base[:n] + (a - 0.5) * tau[:n] + rng.normal(size=n)
    z = np.column_stack((x, rng.normal(size=(n + nq, extra))))
    z = z[:, rng.permutation(z.shape[1])]
    s = FactualStudy("study", "continuous", "tabular_only", a, y, nq, z[:n], z[n:])
    return stripped(s), target, tau, propensity, base


def example(case, draw, extra):
    require(
        case in CASES and draw in DRAWS and extra in EXTRAS, "Unknown development case"
    )
    if case in WIDE:
        return _width_world(case, draw, extra)
    n, nq = 640, 400
    rng, noise, order = map(
        np.random.default_rng, np.random.SeedSequence([872512, draw]).spawn(3)
    )
    if case == "product_null":
        # An independent component test found that screening could preserve
        # the parents but fail to adjust for a nonlinear joint confounder.
        x = rng.standard_normal((n + nq, 24))
        u = np.where(np.signbit(x[:, 1]) != np.signbit(x[:, 2]), -1.0, 1.0)
        e = 0.06 + 0.88 * expit(1.1 * u + 0.4 * x[:, 3])
        mid = 1.2 * u - 0.65 * x[:, 4] + 0.5 * x[:, 3]
        target = 0.0
        tau = np.zeros(n + nq)
        a = rng.binomial(1, e[:n])
        y = mid[:n] + rng.normal(size=n)
        outcome = "continuous"
    elif case == "correlated_null":
        # The confounder is observed as a low-variance direction. Weak
        # marginal associations can conceal large confounding. The same
        # direction can be recovered after permutation with a joint fit.
        x = rng.standard_normal((n + nq, 24))
        u = x[:, 1].copy()
        x[:, 1] = 0.98 * x[:, 0] + np.sqrt(1 - 0.98**2) * u
        e = 0.06 + 0.88 * expit(1.1 * u + 0.4 * x[:, 3])
        mid = 1.2 * u - 0.65 * x[:, 2] + 0.5 * x[:, 3]
        target = 0.0
        tau = np.zeros(n + nq)
        a = rng.binomial(1, e[:n])
        y = mid[:n] + rng.normal(size=n)
        outcome = "continuous"
    else:
        # All 128 columns matter. Correlated measurements, different
        # directions for treatment, prognosis and effect modification.
        # Symmetry and bounded risk differences give the exact ATE.
        p = 128
        x = rng.standard_normal((n + nq, p))
        for j in range(1, p):
            x[:, j] = 0.4 * x[:, j - 1] + np.sqrt(0.84) * x[:, j]
        w = rng.normal(size=(p, 3))
        cov = 0.4 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
        w /= np.sqrt(np.diag(w.T @ cov @ w))
        u, v, t = (x @ w).T
        e = 0.06 + 0.88 * expit(1.1 * u)
        mid = 0.5 + 0.24 * np.tanh(0.65 * u + 0.8 * v)
        target = 0.08
        tau = target + 0.24 * np.tanh(t)
        a = rng.binomial(1, e[:n])
        y = rng.binomial(1, mid[:n] + (a - 0.5) * tau[:n])
        outcome = "binary"
    z = np.column_stack((x, noise.standard_normal((n + nq, extra))))
    z = z[:, order.permutation(z.shape[1])]
    s = FactualStudy("study", outcome, "tabular_only", a, y, nq, z[:n], z[n:])
    return stripped(s), target, tau, e, mid


def source_id():
    r = Path(__file__).resolve().parents[2]
    files = sorted((r / "oci").rglob("*.py")) + [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("round8_factual.py"),
        Path(__file__).resolve().with_name("round7_factual.py"),
    ]
    return fingerprint({str(f.relative_to(r)): sha(f) for f in files})


def settings(arm):
    return {**BASE, "encounter_mode": "off", "use_wide_screen": arm == "wide"}


def rmse(err):
    return float(np.sqrt(np.mean(np.square(err))))


def run(job, out):
    case, draw, extra, arm = JOBS[job]
    s, target, tau, e, mid = example(case, draw, extra)
    before = s.input_digest()
    stamp = source_id()
    start = time.monotonic()
    p = UnifiedCausalPipelineV35(**settings(arm)).fit_predict(s, seed=SEED)
    elapsed = time.monotonic() - start
    validate_prediction(s, p)
    require(
        s.input_digest() == before and stamp == source_id(), "Source or input changed"
    )
    row = {
        "job": job,
        "input": before,
        "source": stamp,
        "target": target,
        "outcome": s.outcome_type,
        "prediction": p.digest(s.study_id, "v35"),
        "settings": settings(arm),
        "seconds": elapsed,
        "abstained": p.extra["abstained"],
        "withheld": p.extra["point_estimate_withheld"],
        "screen": p.extra.get("wide_screen"),
        "width": s.d_manual,
        "reason": p.extra.get("abstention_reason"),
        "seed": SEED,
        "fallbacks": len(p.extra.get("fallbacks", [])),
        "n_flags": int(np.sum(~np.array(p.extra["query_positivity_supported"]))),
    }
    if not row["withheld"]:
        n = s.n_ctx
        oof = p.extra["_oof_audit_arrays"]
        alpha = float(p.extra["selected_alpha"])
        sd = float(np.std(p.cate))
        mu0 = mid - 0.5 * tau
        mu1 = mid + 0.5 * tau
        row.update(
            ate=p.ate,
            abs_ate=abs(p.ate - target),
            se=p.ate_se,
            hit=p.ate_ci_low <= target <= p.ate_ci_high,
            pehe=rmse(p.cate - tau[n:]),
            pred_sd=sd,
            alpha=alpha,
            open=alpha > 0 or sd > 1e-10,
            arm_rmse=rmse([p.mu0 - mu0[n:], p.mu1 - mu1[n:]]),
            e_rmse=rmse(p.propensity_q - e[n:]),
            arm_oof=rmse([oof["mu0_oof"] - mu0[:n], oof["mu1_oof"] - mu1[:n]]),
            e_oof=rmse(oof["e_oof"] - e[:n]),
        )
    with (out / (job + ".json")).open("xb") as fp:
        fp.write(canonical(row).encode() + b"\n")


def collect(out):
    require({p.stem for p in out.glob("*.json")} == set(JOBS), "Incomplete width sweep")
    stamp = source_id()
    pairs = {}
    rows = []
    for job, (case, draw, extra, arm) in JOBS.items():
        r = json.loads((out / (job + ".json")).read_bytes())
        require(
            r["job"] == job
            and r["source"] == stamp
            and r["settings"] == settings(arm)
            and r["seed"] == SEED,
            "Wrong job, settings or source",
        )
        key = case, draw, extra
        require(pairs.setdefault(key, r["input"]) == r["input"], "Pair mismatch")
        rows.append(r)
    print(json.dumps(rows, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=(*JOBS, "list", "collect"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.job == "list":
        print(*JOBS, sep="\n")
    elif args.job == "collect":
        collect(args.directory)
    else:
        run(args.job, args.directory)
