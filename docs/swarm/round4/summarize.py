"""Descriptive summaries for the already-opened Round 4 trial and pilot.

Set PYTHONPATH to the trial archive. For example, run
python summarize.py /path/to/round4 /tmp/summary
after independently checking the recorded seal, inventory, and scores.
The input must include the pilot/ and corrected/ directories and the 32 frozen predictions.
No estimator is fitted. All secondary calculations are descriptive.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.swarm import round4_trial as trial

# verify.md runs this file using the old trial archive on PYTHONPATH.
# Its publication commitments must come from the current script directory.
if __name__ == "__main__":
    import integrity
else:
    from docs.swarm.round4 import integrity

B, C = trial.METHODS
TOL = 1e-10


def load(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("x", newline="") as fp:
        w = csv.DictWriter(
            fp,
            lineterminator="\n",
            fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
        )
        w.writeheader()
        w.writerows(rows)


def scaled(r, key):
    return None if r.get(key) is None else r[key] / r["outcome_scale"]


def release(r):
    return not r["abstained"]


def joint(pair):
    return all(release(r) for r in pair)


def open_gate(r):
    return release(r) and r["pred_cate_sd"] > TOL


def partial(r):
    return r["identification_stratum"] == "partial_id_stress"


def describe(r):
    keys = [
        "law_id",
        "draw_idx",
        "method",
        "outcome_type",
        "n_ctx",
        "n_q",
        "identification_stratum",
        "has_notes",
        "neural_text_active",
        "neural_numeric_active",
        "is_null_cate",
        "outcome_scale",
        "abstained",
        "abstention_reason",
        "point_estimate_withheld",
        "advisory_only",
        "ate_true_pop",
        "ate_pred",
        "ate_ci_low",
        "ate_ci_high",
        "ate_cov_pop",
        "ate_true_query",
        "ate_bias_pop",
        "ate_abs_err_pop",
        "ate_eif_se_n",
        "pehe",
        "flat_pehe",
        "centered_pehe",
        "true_cate_sd",
        "pred_cate_sd",
        "prop_r",
        "prop_r2",
        "empirical_remainder",
        "runtime_sec",
        "input_digest",
        "prediction_sha256",
    ]
    row = {k: r.get(k) for k in keys}
    for k in (
        "ate_abs_err_pop",
        "pehe",
        "flat_pehe",
        "centered_pehe",
        "empirical_remainder",
    ):
        row[k + "_scaled"] = scaled(r, k)
    if release(r):
        row["width_scaled"] = (r["ate_ci_high"] - r["ate_ci_low"]) / r["outcome_scale"]
        row["pehe_advantage_scaled"] = scaled(r, "flat_pehe") - scaled(r, "pehe")
        row["nonconstant"] = open_gate(r)
        if open_gate(r) and r["true_cate_sd"] > TOL:
            row.update(ite_r=r["ite_r"], ite_spearman=r["ite_spearman"])
    for k in ("reference_range", "manski_ate_bound", "returned_interval"):
        if r.get(k) is not None:
            row[k + "_low"], row[k + "_high"] = r[k]
    row["contains_range"] = r.get("contains_range")
    return row


def enrich(row, p, x, truth, model_dir_digest):
    # Additional diagnostic calculations after the estimator and plan freeze.
    m = truth.metadata
    row["target_unsupported_mass"] = m["target_unsupported_mass"]
    # Study-level suppression and localization of the unsupported rows
    # are distinct. Missing flags mean no reported evidence for that row.
    truth_mask = np.asarray(m["unsupported_q_mask"], dtype=bool)
    reported = np.zeros(x.n_q, dtype=bool)
    for key, inverse in (
        ("query_positivity_supported", True),
        ("followup_unsupported_query_mask", False),
    ):
        v = p.extra.get(key)
        if v is not None:
            mask = np.asarray(v, dtype=bool)
            if mask.shape != reported.shape:
                raise ValueError("Invalid query support flags")
            reported |= ~mask if inverse else mask
    row.update(
        unsupported_queries=int(truth_mask.sum()),
        flagged_queries=int(reported.sum()),
        true_flags=int((reported & truth_mask).sum()),
        missed_queries=int((~reported & truth_mask).sum()),
        false_flags=int((reported & ~truth_mask).sum()),
    )
    row["naive_bias_pop"] = m["naive_bias_pop"]
    row["z_robinson_oracle"] = m["z_robinson_1d_ref"]
    row["neural_fallback_reason"] = p.extra.get("neural_fallback_reason")
    row["neural_weights_match"] = (
        p.extra.get("neural_weights_sha256") == model_dir_digest
        if p.extra.get("neural_text_active")
        else None
    )
    row["neural_embedder"] = p.extra.get("neural_embedder_class")
    row["neural_device"] = p.extra.get("neural_device_used")
    if not release(row):
        return
    # Independently recompute primary and CATE errors from the raw files.
    tau = truth.cate_q
    err = p.cate - tau
    tests = [
        (abs(p.ate - truth.ate_pop), row["ate_abs_err_pop"]),
        (float(np.mean(err**2)) ** 0.5, row["pehe"]),
        (float(np.mean((p.ate - tau) ** 2)) ** 0.5, row["flat_pehe"]),
        (np.std(err), row["centered_pehe"]),
        (float(p.ate_ci_low <= truth.ate_pop <= p.ate_ci_high), row["ate_cov_pop"]),
    ]
    if not all(np.isclose(a, b, rtol=1e-10, atol=1e-10) for a, b in tests):
        raise ValueError("Raw prediction metrics disagree")
    a = p.extra["_oof_audit_arrays"]
    if "e_oof" not in a:
        return
    e = np.clip(a["e_oof"], 1.0e-12, 1.0 - 1.0e-12)
    obs = x.A_ctx
    row["oof_treatment_log_loss"] = -float(
        np.mean(obs * np.log(e) + (1 - obs) * np.log1p(-e))
    )
    row["oof_propensity_rmse"] = float(np.sqrt(np.mean((e - m["true_prop_ctx"]) ** 2)))
    for arm in (0, 1):
        alpha = a[f"alpha{arm}_oof"][obs == arm]
        row[f"ess_arm{arm}"] = float(alpha.sum() ** 2 / (alpha @ alpha))
        mu = a[f"mu{arm}_oof"]
        row[f"oof_mu{arm}_rmse_scaled"] = (
            float(np.sqrt(np.mean((mu - m[f"true_y{arm}_ctx"]) ** 2)))
            / truth.outcome_scale
        )
    if x.outcome_type != "rmst":
        factual = np.where(obs == 1, a["mu1_oof"], a["mu0_oof"])
        row["oof_factual_rmse_scaled"] = (
            float(np.sqrt(np.mean((factual - x.Y_ctx) ** 2))) / truth.outcome_scale
        )


def pairs(records):
    groups = defaultdict(dict)
    for r in records:
        d = groups[(r["law_id"], r["draw_idx"])]
        if r["method"] in d:
            raise ValueError("Duplicate record")
        d[r["method"]] = r
    result = []
    for _, d in sorted(groups.items()):
        if set(d) != {B, C}:
            raise ValueError("Missing method")
        a, b = d[B], d[C]
        if any(
            a[k] != b[k]
            for k in (
                "input_digest",
                "ate_true_pop",
                "outcome_scale",
                "identification_stratum",
                "is_null_cate",
                "has_notes",
            )
        ):
            raise ValueError("Pair mismatch")
        result.append((a, b))
    return result


def mean(xs):
    return statistics.fmean(xs) if xs else None


def summarize(matched):
    ids = [p for p in matched if not partial(p[0])]
    traps = [p for p in matched if partial(p[0])]
    both = [p for p in ids if joint(p)]
    stats = {}
    for i, name in enumerate((B, C)):
        all_id = [p[i] for p in ids]
        rr = [r for r in all_id if release(r)]
        null = [r for r in rr if r["is_null_cate"]]
        hetero = [r for r in rr if not r["is_null_cate"] and r["true_cate_sd"] > TOL]
        stats[name] = {
            "identifiable": len(ids),
            "releases": len(rr),
            "withheld": sum(r["point_estimate_withheld"] for r in all_id),
            "covered": sum(r["ate_cov_pop"] for r in rr),
            "null_released": len(null),
            "null_open": sum(open_gate(r) for r in null),
            "null_missed": sum(not r["ate_cov_pop"] for r in null),
            "varying_released": len(hetero),
            "varying_open": sum(open_gate(r) for r in hetero),
            "beats_flat_on_varying": sum(
                r["pehe"] < r["flat_pehe"] - TOL for r in hetero
            ),
            "traps": len(traps),
            "trap_withheld": sum(p[i]["point_estimate_withheld"] for p in traps),
            "trap_range_contained": sum(p[i]["contains_range"] is True for p in traps),
            "trap_no_range": sum(p[i]["contains_range"] is None for p in traps),
            "advisory": sum(p[i]["advisory_only"] for p in matched),
            "text_on": sum(bool(p[i]["neural_text_active"]) for p in matched),
            "median_seconds": statistics.median(p[i]["runtime_sec"] for p in matched),
        }
    by_law = defaultdict(list)
    for p in ids:
        by_law[p[0]["law_id"]].append(p)
    laws = []
    for law, pp in by_law.items():
        ppj = [p for p in pp if joint(p)]
        info = {"law_id": law, "n": len(pp), "joint": len(ppj)}
        for metric in ("ate_abs_err_pop", "pehe", "centered_pehe", "flat_pehe"):
            values = [mean([scaled(p[i], metric) for p in ppj]) for i in (0, 1)]
            info[metric + "_scaled"] = values
            info[metric + "_delta"] = values[1] - values[0] if ppj else None
        laws.append(info)
    complete = len(both) == len(ids) and len(ids) > 0
    deltas = [law["ate_abs_err_pop_delta"] for law in laws if law["joint"]]
    changes = [
        scaled(c, "ate_abs_err_pop") - scaled(b, "ate_abs_err_pop") for b, c in both
    ]
    return {
        "study_pairs": len(matched),
        "identifiable_joint_pairs": len(both),
        "definitive_primary_delta": mean(deltas) if complete else None,
        "available_law_mean_delta": mean(deltas),
        "available_law_range": [min(deltas), max(deltas)] if deltas else None,
        "draw_better": sum(x < -TOL for x in changes),
        "draw_worse": sum(x > TOL for x in changes),
        "draw_tied": sum(abs(x) <= TOL for x in changes),
        "methods": stats,
        "identifiable_laws": laws,
    }


@lru_cache(maxsize=9)
def _development_draw(law):
    """Recreate only a public development draw, never fit an estimator."""
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r4_dgps as r4
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r5_dgps as r5
    from scripts.swarm.round4_dev import ROSTER

    if law not in ROSTER:
        raise ValueError("Unexpected public development law")
    if law.startswith("r4_"):
        factory, ids = r4._get_cached_r4_law, r4.ADVERSARIAL_R4_LAW_IDS
    else:
        factory, ids = r5._get_cached_r5_law, r5.ADVERSARIAL_R5_LAW_IDS
    spec = factory(ids[int(law[-2:]) - 1], "dev")
    x, t = spec.sample_draw(0)
    if t.metadata["split"] != "dev" or not spec.law_id.startswith(law + "_"):
        raise ValueError("Unexpected public development draw")
    return x, t


def development(folder, descriptors):
    """Validate every historical byte and recheck reported metrics from raw arrays."""
    from scripts.swarm.run_sealed_eval import _load_prediction_from_npz

    if folder.name not in ("pilot", "corrected"):
        raise ValueError("Expected a pilot or corrected development directory")
    integrity.verify_tree(folder, integrity.TREES[folder.name])
    rows = []
    for d in descriptors:
        method, law = d.split("_", 1)
        if method not in (B, C):
            raise ValueError("Unexpected development method")
        x, t = _development_draw(law)
        r = load(folder / (d + ".json"))
        # Never follow an artifact path supplied by a result file.
        path = folder / f"round4_dev__{x.study_id}__{method}__s0.npz"
        pred, meta = _load_prediction_from_npz(path)
        pred.validate(x.n_q, x.outcome_type, horizon=x.rmst_horizon)
        art = r["artifact"]
        if (
            method != r["method"]
            or not r["law_id"].startswith(law + "_")
            or r["draw_idx"] != 0
            or r["seed"] != 0
            or x.input_digest() != r["input_digest"]
            or x.study_id != r["study_id"]
            or meta["study_id"] != x.study_id
            or meta["method"] != method
            or art["file"] != path.name
            or art["prediction_sha256"] != r["prediction_sha256"]
            or pred.digest(x.study_id, method) != r["prediction_sha256"]
            or pred.extra["abstained"] != r["abstained"]
        ):
            raise ValueError(f"Mismatched development payload {d}")

        # The original published draws all released point estimates. Hashes
        # above also bind the remaining fields, including timing and diagnostics.
        expected = {
            "ate_true_pop": t.ate_pop,
            "ate_pred": pred.ate,
            "ate_ci_low": pred.ate_ci_low,
            "ate_ci_high": pred.ate_ci_high,
            "ate_cov_pop": float(pred.ate_ci_low <= t.ate_pop <= pred.ate_ci_high),
            "pred_cate_sd": np.std(pred.cate),
            "prop_r2": 1.0
            - np.mean((pred.propensity_q - t.prop_q) ** 2) / np.var(t.prop_q),
        }
        if t.is_null_cate and x.outcome_type != "rmst":
            e = t.metadata["true_prop_ctx"]
            with np.load(path, allow_pickle=False) as z:
                residuals = [
                    (1 - prob * z[f"alpha{arm}_oof"])
                    * (z[f"mu{arm}_oof"] - t.metadata[f"true_y{arm}_ctx"])
                    for arm, prob in enumerate((1 - e, e))
                ]
            expected["empirical_remainder"] = np.mean(residuals[1] - residuals[0])
        for k, value in expected.items():
            if not np.isclose(value, r[k], rtol=1e-10, atol=1e-10):
                raise ValueError(f"Mismatched development metric {d} {k}")
        r["point_estimate_withheld"] = bool(pred.extra["point_estimate_withheld"])
        r["advisory_only"] = not release(r) and not r["point_estimate_withheld"]
        rows.append(r)
    return rows


def export_dev(source, dest):
    from scripts.swarm.round4_dev import ROSTER

    pilot = development(source / "pilot", [f"{m}_{k}" for k in ROSTER for m in (B, C)])
    corrected = development(source / "corrected", [f"{B}_{k}" for k in ROSTER])
    matched = pairs(pilot)
    if len(matched) != 9 or sorted(r["input_digest"] for r in corrected) != sorted(
        a["input_digest"] for a, b in matched
    ):
        raise ValueError("Development pairing failure")
    save_csv(dest / "pilot.csv", [describe(r) for pair in matched for r in pair])
    save_csv(dest / "corrected.csv", [describe(r) for r in corrected])


def main(source, dest):
    integrity.verify_evidence(source)
    dest.mkdir(exist_ok=True, parents=True)
    seal = load(source / "seal.json")
    scores = load(source / "scores.json")
    from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH
    from oci.swarm_pipeline.unified_v3 import _compute_model_dir_sha256

    # The legacy per-fit fingerprint includes separators and a different file
    # predicate than the trial's model and tokenizer hashes. Check both.
    model_dir_digest = _compute_model_dir_sha256(DEFAULT_CLINICAL_ENCODER_PATH)
    if not model_dir_digest or trial.model_fingerprint() != seal["model"]:
        raise ValueError("Missing or changed text model")
    if trial.sha(source / "seal.json") != scores["seal"]:
        raise ValueError("Wrong trial seal")
    trial.verify_inventory(source, seal, scores["seal"], scores["frozen"])
    manifest, items = trial.cases()
    if (
        manifest != seal["manifest"]
        or [items[k][0] for k in sorted(items)] != seal["roster"]
    ):
        raise ValueError("Generator drift")
    records = scores["records"]
    if [(r["input_digest"], r["method"]) for r in records] != trial.roster(seal):
        raise ValueError("Incomplete scores")
    matched = pairs(records)
    detailed = []
    parity = []
    for b, c in matched:
        preds = []
        for r in (b, c):
            k = r["input_digest"]
            meta, x, t = items[k]
            if (r["original_id"], r["law_id"], r["draw_idx"]) != (
                x.study_id,
                meta["law"],
                meta["draw"],
            ):
                raise ValueError("Wrong target")
            p, _ = trial.read_prediction(
                source / "predictions" / trial.name(k, r["method"]),
                trial.stripped(x),
                r["method"],
            )
            preds.append(p)
            row = describe(r)
            enrich(row, p, x, t, model_dir_digest)
            detailed.append(row)
        # Same label lets us compare actual reported outputs including bounds.
        parity.append(
            {
                "law_id": b["law_id"],
                "draw_idx": b["draw_idx"],
                "has_notes": b["has_notes"],
                "outputs_equal": preds[0].digest("study", "same")
                == preds[1].digest("study", "same"),
            }
        )
    summary = summarize(matched)
    summary["per_fit_directory_sha256"] = model_dir_digest
    summary["paired_outputs"] = parity
    save_csv(dest / "draws.csv", detailed)
    trial.new_file(dest / "summary.json", summary)
    export_dev(source, dest)
    integrity.verify_files(dest, integrity.SUMMARIES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    main(args.source, args.destination)
