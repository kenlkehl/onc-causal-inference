"""Public development only. Paired sparse/dense/product stress and prior development laws."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.schema import FactualStudy
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.round4_dev import ROSTER
from scripts.swarm.round4_factual import CONFIG, clean, stripped
from scripts.swarm.round7_factual import canonical, sha

WIDE = ("sparse", "dense", "product", "zero")
ARMS = {
    "baseline": {},
    "score": {"use_sparse_effect": True},
    "prior": {"use_sparse_prior": True},
    "both": {"use_sparse_effect": True, "use_sparse_prior": True},
    "mid": {"use_residual_midpoint": True},
    "score_mid": {"use_sparse_effect": True, "use_residual_midpoint": True},
    "adjust": {"use_phrase_adjustment": True},
    "support": {"use_joint_support": True},
    "transfer": {"use_phrase_adjustment": True, "use_phrase_transport": True},
    "prior_transfer": {
        "use_sparse_prior": True,
        "use_phrase_adjustment": True,
        "use_phrase_transport": True,
    },
    "prior_balanced": {
        "use_sparse_prior": True,
        "use_phrase_adjustment": True,
        "use_phrase_transport": True,
        "use_phrase_balance": True,
    },
    "prior_adjust": {"use_sparse_prior": True, "use_phrase_adjustment": True},
    "combined": {
        "use_sparse_effect": True,
        "use_phrase_adjustment": True,
        "use_joint_support": True,
    },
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


def width_draw(key, draw, extra):
    s, target, tau, propensity, _ = _width_world(key, draw, extra)
    return s, target, tau[s.n_ctx :], propensity[s.n_ctx :], 1.0, None


def _overlap(order=96):
    # Given X2, the logit before mixing is a scalar zero-mean normal.
    # Integrate over that normal and X2, independently of all study draws.
    x, w = np.polynomial.hermite_e.hermegauss(order)
    prob = w / math.sqrt(2 * np.pi)
    sd = np.sqrt(0.84**2 + 0.58**2 + (0.63 + 0.38 * x) ** 2)
    e = 0.06 + 0.88 * expit(np.outer(sd, x))
    return float(prob @ (1 / (e * (1 - e))) @ prob)


def width_truth(key, draw, extra):
    """Population and conditional targets for paired, selected-model checks."""
    from benchmarks.swarm_bench_v1.schema import OracleTruth

    s, target, tau, propensity, base = _width_world(key, draw, extra)
    n = s.n_ctx
    query = slice(n, None)
    variance = (
        0.84**2
        * {
            "sparse": 0.72**2 + 0.6**2 + 0.35**2,
            "dense": 1.0,
            "product": 0.8**2 + 0.6**2,
            "zero": 0.0,
        }[key]
    )
    overlap = _overlap()
    mu0, mu1 = base - tau / 2, base + tau / 2
    truth = OracleTruth(
        study_id=s.study_id,
        tier="public",
        regime=key,
        outcome_type=s.outcome_type,
        modality=s.modality,
        n_ctx=n,
        n_q=s.n_q,
        mu0_q=mu0[query],
        mu1_q=mu1[query],
        cate_q=tau[query],
        prop_q=propensity[query],
        sigma0_sq_q=np.ones(s.n_q),
        sigma1_sq_q=np.ones(s.n_q),
        ate_pop=target,
        ate_query=float(np.mean(tau[query])),
        eif_var_pop=overlap + variance,
        eif_se_n=math.sqrt((overlap + variance) / n),
        kappa_ess=overlap / 4,
        ess_n=4 * n / overlap,
        is_null_cate=key == "zero",
        is_exact_zero_effect=key == "zero",
        metadata={
            "true_prop_ctx": propensity[:n],
            "true_y0_ctx": mu0[:n],
            "true_y1_ctx": mu1[:n],
            "true_cate_sd_ref": math.sqrt(variance),
            "unsupported_q_mask": np.zeros(s.n_q, bool),
        },
    )
    return s, truth


def _public_draw(key, draw, extra=0):
    if key not in ROSTER or extra or draw not in (0, 1):
        raise ValueError("Outside development roster")
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r4_dgps as r4
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r5_dgps as r5

    make, ids = (
        (r4._get_cached_r4_law, r4.ADVERSARIAL_R4_LAW_IDS)
        if key.startswith("r4_")
        else (r5._get_cached_r5_law, r5.ADVERSARIAL_R5_LAW_IDS)
    )
    law = make(ids[int(key[-2:]) - 1], "dev")
    s, t = law.sample_draw(draw)
    if t.metadata["split"] != "dev" or not law.law_id.startswith(key + "_"):
        raise ValueError("Wrong development instance")
    return stripped(s), t


def get_draw(key, draw, extra=0):
    if key in WIDE:
        return width_draw(key, draw, extra)
    s, t = _public_draw(key, draw, extra)
    return (
        s,
        t.ate_pop,
        t.cate_q,
        t.prop_q,
        t.outcome_scale,
        t.metadata.get("unsupported_q_mask"),
    )


def run(key, draw, extra, method, dest):
    dest.mkdir(parents=True, exist_ok=True)
    name = f"{key}__{draw}__{extra}__{method}"
    out = dest / (name + ".json")
    if out.exists():
        raise FileExistsError(out)
    s, psi, tau, e, scale, unsupported = get_draw(key, draw, extra)
    cfg = {**CONFIG, **ARMS[method]}
    s.validate()
    digest = s.input_digest()
    start = time.monotonic()
    model = UnifiedCausalPipelineV35(**cfg)
    pred = model.fit_predict(s, seed=0)
    seconds = time.monotonic() - start
    pred.validate(s.n_q, s.outcome_type, horizon=s.rmst_horizon)
    if s.input_digest() != digest:
        raise ValueError("Input changed")
    det = pred.extra
    record = {
        "key": key,
        "draw": draw,
        "extra": extra,
        "method": method,
        "config": cfg,
        "input": digest,
        "seconds": seconds,
        "seed": 0,
        "outcome": s.outcome_type,
        "scale": scale,
        "target": psi,
        "prediction": pred.digest(s.study_id, method),
        "true_sd": float(np.std(tau)),
        "abstained": det["abstained"],
        "withheld": det["point_estimate_withheld"],
        "reason": det.get("abstention_reason"),
    }
    for field in (
        "cate_weights",
        "outcome_arm0_weights",
        "outcome_arm1_weights",
        "prop_weights",
        "selected_alpha",
        "neural_text_active",
        "neural_numeric_active",
        "oof_selection",
        "gamma_eb",
        "support_screen",
        "sparse_effect",
        "phrase_adjustment",
    ):
        if field in det:
            record[field] = det[field]
    warned = np.zeros(s.n_q, dtype=bool)
    if det.get("query_positivity_supported") is not None:
        warned |= ~np.asarray(det["query_positivity_supported"], dtype=bool)
    if det.get("followup_unsupported_query_mask") is not None:
        warned |= np.asarray(det["followup_unsupported_query_mask"], dtype=bool)
    forbidden = (
        np.zeros(s.n_q, dtype=bool)
        if unsupported is None
        else np.asarray(unsupported, dtype=bool)
    )
    record.update(
        unsupported=forbidden.sum(),
        missed=(forbidden & ~warned).sum(),
        false_flags=(~forbidden & warned).sum(),
    )
    if not record["withheld"]:
        record.update(
            ate=pred.ate,
            ate_se=pred.ate_se,
            low=pred.ate_ci_low,
            high=pred.ate_ci_high,
            hit=pred.ate_ci_low <= psi <= pred.ate_ci_high,
            mean_error=abs(pred.ate - psi) / scale,
            pred_sd=np.std(pred.cate),
            pehe=math.sqrt(np.mean((pred.cate - tau) ** 2)),
            centered_pehe=np.std(pred.cate - tau),
            flat=math.sqrt(np.mean((pred.ate - tau) ** 2)),
            prop_rmse=math.sqrt(np.mean((pred.propensity_q - e) ** 2)),
        )
    root = Path(__file__).resolve().parents[2]
    sources = sorted((root / "oci/swarm_pipeline").glob("*.py")) + [
        Path(__file__).resolve()
    ]
    h = hashlib.sha256()
    for f in sources:
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    record["source"] = h.hexdigest()
    if key not in WIDE:
        check, t = _public_draw(key, draw, extra)
        if check.input_digest() != digest:
            raise ValueError("Mismatched development repeat")
        if not record["withheld"]:
            record["arm_rmse"] = float(
                np.sqrt(np.mean(np.square([pred.mu0 - t.mu0_q, pred.mu1 - t.mu1_q])))
            )
            oof = det["_oof_audit_arrays"]
            md = t.metadata
            if all(k in md for k in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx")):
                record["ctx_prop_rmse"] = float(
                    np.sqrt(
                        np.mean(
                            np.square(oof["e_oof"] - np.asarray(md["true_prop_ctx"]))
                        )
                    )
                )
                record["ctx_arm_rmse"] = float(
                    np.sqrt(
                        np.mean(
                            np.square(
                                [
                                    oof["mu0_oof"] - np.asarray(md["true_y0_ctx"]),
                                    oof["mu1_oof"] - np.asarray(md["true_y1_ctx"]),
                                ]
                            )
                        )
                    )
                )
    raw = dest / "values" / (name + ".npz")
    raw.parent.mkdir(exist_ok=True)
    with raw.open("xb") as fp:
        arrays = (
            {} if pred.propensity_q is None else {"propensity_q": pred.propensity_q}
        )
        np.savez_compressed(
            fp,
            mu0=pred.mu0,
            mu1=pred.mu1,
            cate=pred.cate,
            scalars=[pred.ate, pred.ate_se, pred.ate_ci_low, pred.ate_ci_high],
            extra=canonical(det),
            record=canonical(record),
            **arrays,
        )
    record["file_sha256"] = sha(raw)
    with out.open("x") as fp:
        fp.write(
            json.dumps(clean(record), sort_keys=True, allow_nan=False, indent=2) + "\n"
        )
    print(
        name,
        round(seconds, 2),
        record.get("ate"),
        record.get("pehe"),
        record["withheld"],
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("key", choices=(*ROSTER, *WIDE))
    ap.add_argument("draw", type=int)
    ap.add_argument("extra", type=int)
    ap.add_argument("method", choices=ARMS)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.key, args.draw, args.extra, args.method, args.dest)
