#!/usr/bin/env python3
"""Four fresh, fixed tabular scenarios for a paired V3.5 development check.

Prepare factual files and a roster first, fit each numbered pair once, then
score the complete panel. The fit stage loads factual arrays only. Each call
to V3.5 receives an anonymous FactualStudy and a constant estimator seed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy

CASES = ("curved_null", "mixed_effect", "oscillatory_null", "binary_effect")
DRAWS = range(5600, 5604)
N, NQ, P = 840, 280, 144
ROSTER = tuple((c, d) for d in DRAWS for c in CASES)
METHODS = ("base", "q")
CONFIG = {
    "n_folds": 5,
    "n_fold_jobs": 1,
    "neural_device": "cpu",
    "use_neural_text": True,
    "use_neural_numeric": True,
    "use_neural_mil": False,
    "use_sparse_effect": False,
    "use_sparse_prior": True,
    "use_residual_midpoint": False,
}
FILES = (
    "unified_v3.py",
    "sparse_propensity.py",
    "sparse_prior.py",
    "sparse_score.py",
    "schema.py",
)


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _source():
    source = Path("oci/swarm_pipeline")
    identities = {f: _digest((source / f).read_bytes()) for f in FILES}
    identities["driver"] = _digest(Path(__file__).read_bytes())
    identities["plan"] = _digest(
        Path(__file__).with_name("tabular_plan.md").read_bytes()
    )
    return _digest(json.dumps(identities, sort_keys=True).encode())


def _inputs(x, v, a, y, binary):
    return FactualStudy(
        study_id="anonymous",
        modality="tabular_only",
        outcome_type="binary" if binary else "continuous",
        X_manual_ctx=x,
        X_manual_q=v,
        A_ctx=a,
        Y_ctx=y,
        n_q=len(v),
    )


def _generate(case, draw):
    """Independent context, query, assignment, noise and feature-order streams."""

    def rng(stream):
        return np.random.default_rng([317709, CASES.index(case) + 1, draw, stream])

    x = np.vstack((rng(0).normal(size=(N, P)), rng(1).normal(size=(NQ, P))))
    z = x.T
    binary = case == "binary_effect"
    t = np.zeros(N + NQ)
    target = 0.0
    if case == "curved_null":
        h = 2 * np.arctan(z[0] * z[1]) / np.pi
        e = 0.08 + 0.84 * expit(3.1 * h - 0.45 * z[2] + 0.25 * z[4])
        b = 0.65 * z[3] + (1.1 - 0.9 * z[5]) * h + 0.5 * np.sin(z[7])
    elif case == "mixed_effect":
        e = 0.09 + 0.82 * expit(
            0.9 * z[0] - 0.65 * z[2] + 1.4 * z[1] * z[3] - 0.5 * z[4]
        )
        b = (
            0.7 * z[0]
            + 0.55 * z[2]
            + 0.7 * z[1] * z[3]
            + 0.5 * np.cos(z[4])
            + 0.35 * z[9]
        )
        target = 0.35
        t = (
            target
            + 0.55 * z[6]
            - 0.45 * z[7]
            + 0.5 * z[8] * z[9]
            + 0.35 * z[10:18].sum(axis=0) / np.sqrt(8)
        )
    elif case == "oscillatory_null":
        h = np.cos(1.9 * z[0]) * np.sin(1.45 * z[1])
        e = 0.5 + 0.38 * h
        b = 0.65 * z[2] + 0.35 * z[3] + (1.0 - 1.25 * z[4]) * h
    elif binary:
        e = 0.12 + 0.76 * expit(
            0.75 * z[0] - 0.50 * z[1] + 0.8 * z[2] * z[3] + 0.55 * z[3] * z[4]
        )
        b = -0.25 + 0.5 * z[0] - 0.6 * z[1] + 0.7 * np.tanh(z[2] * z[3]) + 0.45 * z[5]
        t = 1.35 * z[7] + 0.65 * z[8]
    else:
        raise ValueError(case)
    mu0, mu1 = b - 0.5 * t, b + 0.5 * t
    if binary:
        # Conditional on b, t is independent and symmetric around zero.
        mu0, mu1 = expit(mu0), expit(mu1)
    a = rng(2).binomial(1, e[:N])
    observed = np.where(a, mu1[:N], mu0[:N])
    y = rng(3).binomial(1, observed) if binary else observed + rng(3).normal(size=N)
    x = x[:, rng(4).permutation(P)]
    study = _inputs(x[:N], x[N:], a, y, binary)
    study.validate()
    truth = (e.copy(), mu0[N:].copy(), mu1[N:].copy(), target)
    return study, truth


def _truth_digest(values):
    return _digest(
        np.concatenate([np.atleast_1d(v) for v in values]).astype("<f8").tobytes()
    )


def _write_csv(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _order(slot):
    # Cross the study and draw indices so each scenario sees both orders.
    return METHODS if (slot + slot // len(CASES)) % 2 == 0 else METHODS[::-1]


def prepare(folder):
    folder.mkdir(exist_ok=False)
    source = _source()
    manifest = []
    for idx, (case, draw) in enumerate(ROSTER):
        study, truth = _generate(case, draw)
        np.savez(
            folder / f"{idx:02}.npz",
            x=study.X_manual_ctx,
            v=study.X_manual_q,
            a=study.A_ctx,
            y=study.Y_ctx,
            binary=np.asarray(study.outcome_type == "binary"),
        )
        (folder / f"{idx:02}.sha").write_text(
            source + "\n" + study.input_digest() + "\n"
        )
        manifest.append(
            {
                "slot": idx,
                "case": case,
                "draw": draw,
                "n": N,
                "nq": NQ,
                "width": P,
                "order": " ".join(_order(idx)),
                "source": source,
                "factual": study.input_digest(),
                "truth": _truth_digest(truth),
            }
        )
    if len({r["factual"] for r in manifest}) != len(ROSTER):
        raise ValueError("Duplicate studies")
    _write_csv(folder / "roster.csv", manifest)
    print(
        "Prepared",
        len(manifest),
        "factual inputs for",
        len(manifest) * len(METHODS),
        "fits",
        flush=True,
    )


def _load(folder, idx):
    with np.load(folder / f"{idx:02}.npz", allow_pickle=False) as data:
        if set(data.files) != {"x", "v", "a", "y", "binary"}:
            raise ValueError("Unexpected input keys")
        study = _inputs(
            data["x"], data["v"], data["a"], data["y"], bool(data["binary"])
        )
    study.validate()
    return study


def _json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    return x


def _fit(study, method):
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    learner = UnifiedCausalPipelineV35(**CONFIG, use_sparse_propensity=(method == "q"))
    return learner.fit_predict(study, seed=0)


def fit(folder, slots):
    source = _source()
    for idx in slots:
        if idx not in range(len(ROSTER)):
            raise ValueError("Unknown input slot")
        for method in _order(idx):
            path = folder / f"{idx:02}_{method}.json"
            start = path.with_suffix(".start")
            with start.open("x") as record:
                record.write(source + "\n")
            study = _load(folder, idx)
            before = study.input_digest()
            expected = (folder / f"{idx:02}.sha").read_text().splitlines()
            if [source, before] != expected:
                raise ValueError("Source or input changed since preparation")
            print("Starting slot", idx, method, flush=True)
            tick = perf_counter()
            pred = _fit(study, method)
            elapsed = perf_counter() - tick
            pred.validate(study.n_q, study.outcome_type)
            if before != study.input_digest() or source != _source():
                raise ValueError("Changed factual input or source")
            receipt = {
                "slot": idx,
                "method": method,
                "input": before,
                "source": source,
                "config": {**CONFIG, "use_sparse_propensity": method == "q"},
                "elapsed": elapsed,
                "prediction": _json(asdict(pred)),
            }
            with path.open("x") as f:
                json.dump(
                    receipt, f, sort_keys=True, separators=(",", ":"), default=str
                )
            print(
                "Finished slot",
                idx,
                method,
                "in",
                round(elapsed, 1),
                "seconds",
                flush=True,
            )


def _rmse(x):
    return float(np.mean(x * x) ** 0.5)


def _scores(pred, truth, method):
    e, m0, m1, target = truth
    t = m1 - m0
    extra = pred.extra
    finite = bool(np.isfinite(pred.ate))
    q_weights = extra.get("prop_weights", {})
    cate_weights = extra.get("cate_weights", {})
    abstained = bool(extra.get("abstained", False))
    if not abstained and ("e_sparse_propensity" in q_weights) != (method == "q"):
        raise ValueError("Unexpected propensity branch")
    q_oof = extra.get("_oof_audit_arrays", {}).get("e_oof")
    alpha = extra.get("selected_alpha")
    association = None
    if t.std() > 1e-10 and pred.cate.std() > 1e-10:
        association = float(np.corrcoef(t, pred.cate)[0, 1])
    return {
        "abstained": abstained,
        "finite": finite,
        "reason": extra.get("abstention_reason"),
        "unsupported_queries": extra.get("n_unsupported_queries"),
        "fallback_count": len(extra.get("fallbacks", [])),
        "fallback_reasons": " | ".join(
            sorted({str(v.get("reason")) for v in extra.get("fallbacks", [])})
        ),
        "q_weight": q_weights.get("e_sparse_propensity"),
        "prior_weight": cate_weights.get("sparse_prior_r"),
        "q_oof_rmse": _rmse(np.asarray(q_oof) - e[:N]) if q_oof is not None else None,
        "q_query_rmse": _rmse(pred.propensity_q - e[N:])
        if pred.propensity_q is not None
        else None,
        "clipped": extra.get("propensity_clip_rate"),
        "m0_rmse": _rmse(pred.mu0 - m0) if finite else None,
        "m1_rmse": _rmse(pred.mu1 - m1) if finite else None,
        "target": target,
        "ate": pred.ate if finite else None,
        "bias": pred.ate - target if finite else None,
        "abs_error": abs(pred.ate - target) if finite else None,
        "low": pred.ate_ci_low if finite else None,
        "high": pred.ate_ci_high if finite else None,
        "coverage": int(pred.ate_ci_low <= target <= pred.ate_ci_high)
        if finite
        else None,
        "alpha": alpha,
        "opened": int(alpha > 0) if alpha is not None else None,
        "true_sd": t.std(),
        "pred_sd": pred.cate.std() if finite else None,
        "pehe": _rmse(pred.cate - t) if finite else None,
        "centered": (pred.cate - t).std() if finite else None,
        "flat_pehe": _rmse(pred.ate - t) if finite else None,
        "association": association,
    }


def score(folder, path):
    expected = {f"{i:02}_{m}.json" for i in range(len(ROSTER)) for m in METHODS}
    if {p.name for p in folder.glob("*.json")} != expected:
        raise ValueError("Require the exact complete set of prediction files")
    with (folder / "roster.csv").open(newline="") as f:
        manifest = list(csv.DictReader(f))
    source = _source()
    records = []
    if len(manifest) != len(ROSTER):
        raise ValueError("Unexpected roster length")
    for idx, (case, draw) in enumerate(ROSTER):
        study, truth = _generate(case, draw)
        r = manifest[idx]
        if (
            (int(r["slot"]), r["case"], int(r["draw"])) != (idx, case, draw)
            or r["source"] != source
            or r["factual"] != study.input_digest()
            or r["factual"] != _load(folder, idx).input_digest()
            or r["truth"] != _truth_digest(truth)
            or r["order"] != " ".join(_order(idx))
        ):
            raise ValueError("Mismatched input, source or target")
        for method in METHODS:
            raw = (folder / f"{idx:02}_{method}.json").read_bytes()
            rec = json.loads(raw)
            if (
                rec["source"] != source
                or rec["input"] != r["factual"]
                or rec["slot"] != idx
                or rec["method"] != method
                or rec["config"] != {**CONFIG, "use_sparse_propensity": method == "q"}
            ):
                raise ValueError("Mismatched receipt")
            p = CausalPrediction(**rec["prediction"])
            p.validate(NQ, study.outcome_type)
            records.append(
                {
                    "slot": idx,
                    "case": case,
                    "draw": draw,
                    "method": method,
                    "seconds": rec["elapsed"],
                    "record_sha256": _digest(raw),
                    "prediction_digest": p.digest(study.study_id, method),
                    **_scores(p, truth, method),
                }
            )
    _write_csv(path, records)
    for case in CASES:
        for method in METHODS:
            subset = [r for r in records if r["case"] == case and r["method"] == method]
            released = [r for r in subset if r["finite"] and not r["abstained"]]
            print(case, method, "released", len(released), "of", len(subset))
            for field in (
                "q_oof_rmse",
                "abs_error",
                "coverage",
                "opened",
                "pred_sd",
                "pehe",
                "centered",
                "flat_pehe",
            ):
                vals = [r[field] for r in released if r[field] is not None]
                print(field, np.mean(vals) if vals else None, "n", len(vals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--fit", nargs="+", type=int)
    mode.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.folder)
    elif args.fit:
        fit(args.folder, args.fit)
    else:
        score(args.folder, args.score)


if __name__ == "__main__":
    main()
