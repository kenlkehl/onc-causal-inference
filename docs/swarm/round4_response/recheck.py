"""Recompute development comparisons and inspect frozen outputs. No estimator fits."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logit

from docs.swarm.round4 import integrity
from docs.swarm.round4.summarize import _development_draw
from scripts.swarm.post_round4_probes import read_jobs
from scripts.swarm.round4_dev import ROSTER, VARIANTS
from scripts.swarm.round4_trial import cases, name, read_prediction, stripped
from scripts.swarm.run_sealed_eval import _load_prediction_from_npz

HERE = Path(__file__).resolve().parent
PUBLICATION = HERE.parent / "round4"


INPUTS = {
    "archived_centered": "c62657ccc154fbabf9d2eeb1b77d2cd30aaba9908cd1d3bc0e3be7ce19906107",
    "factorial": "ec563b4092467a120ef814af6e7afe7ab6b89d2183a8142a986d41265551289f",
    "support": "41263e0e587df3952a66cb7faa6b0eddc1570989d90fff56b1c1d3186062ce9d",
    "probes": "ce5c7e8e25d74889342208df0deeadb41adb21491f5ef120ac2adc80a39fe27d",
}


def aipw(a, y, t, z):
    """Identity for the raw OOF AIPW contrast, before targeting."""
    e = t.metadata["true_prop_ctx"]
    if t.outcome_type == "rmst" or np.any((e <= 0) | (e >= 1)):
        return {}
    terms = np.zeros((5, len(e)))
    for arm, prob in enumerate((1 - e, e)):
        ind = (a == arm).astype(float)
        alpha = z[f"alpha{arm}_oof"]
        mu = t.metadata[f"true_y{arm}_ctx"]
        muhat = z[f"mu{arm}_oof"]
        err = muhat - mu
        terms += (2 * arm - 1) * np.stack(
            (
                muhat + ind * alpha * (y - muhat),
                mu + ind / prob * (y - mu),
                (1 - prob * alpha) * err,
                (prob - ind) * alpha * err,
                ind * (alpha - 1 / prob) * (y - mu),
            )
        )
    np.testing.assert_allclose(terms[0], terms[1:].sum(axis=0), atol=1e-9, rtol=1e-9)
    keys = (
        "raw_aipw",
        "oracle_aipw",
        "remainder",
        "assignment_term",
        "outcome_weight_term",
    )
    return dict(zip(keys, terms.mean(axis=1), strict=True))


def extract(folder, key, method, x, t):
    record = json.loads((folder / f"{method}_{key}.json").read_bytes())
    if (
        record["input_digest"] != x.input_digest()
        or record["study_id"] != x.study_id
        or record["method"] != method
        or record["seed"] != 0
        or record["draw_idx"] != 0
        or t.metadata["split"] != "dev"
    ):
        raise ValueError("Wrong development record")
    artifact = record["artifact"]
    path = folder / f"round4_dev__{x.study_id}__{method}__s0.npz"
    if artifact["file"] != path.name:
        raise ValueError("Wrong artifact")
    if folder.name in ("factorial", "support") and "sha256" not in artifact:
        raise ValueError("Missing development file hash")
    if "sha256" in artifact and integrity.file_hash(path) != artifact["sha256"]:
        raise ValueError("Development file changed")
    p, meta = _load_prediction_from_npz(path)
    p.validate(x.n_q, x.outcome_type, horizon=x.rmst_horizon)
    digest = p.digest(x.study_id, method)
    if (
        digest != artifact["prediction_sha256"]
        or digest != record["prediction_sha256"]
        or meta["study_id"] != x.study_id
        or meta["method"] != method
    ):
        raise ValueError("Prediction digest mismatch")
    center, signed = VARIANTS[method]
    config = record["estimator_config"]
    if (
        config.get("use_centered_tensor", False),
        config.get("use_mkl_signed_interactions", center),
    ) != (center, signed):
        raise ValueError("Wrong intervention")
    withheld = p.extra["point_estimate_withheld"]
    row = {
        "law": key,
        "variant": method,
        "center": center,
        "signed": signed,
        "input": x.input_digest(),
        "identification": record["identification_stratum"],
        "withheld": withheld,
        "ate_true": t.ate_pop,
        "scale": t.outcome_scale,
        "text_active": record["neural_text_active"],
    }
    if (
        p.extra["abstained"] != record["abstained"]
        or artifact["abstained"] != record["abstained"]
    ):
        raise ValueError("Wrong abstention label")
    if "unsupported_q_mask" in t.metadata:
        unsupported = np.asarray(t.metadata["unsupported_q_mask"], dtype=bool)
        with np.load(path, allow_pickle=False) as z:
            diag = json.loads(str(z["audit_diagnostics_json"]))
        flagged = ~np.asarray(diag["query_positivity_supported"], dtype=bool)
        followup = diag.get("followup_unsupported_query_mask")
        if followup is not None:
            flagged |= np.asarray(followup, dtype=bool)
        if unsupported.shape != (x.n_q,) or flagged.shape != (x.n_q,):
            raise ValueError("Invalid query mask")
        row.update(
            unsupported=int(unsupported.sum()),
            missed=int((unsupported & ~flagged).sum()),
            false_flags=int((~unsupported & flagged).sum()),
        )
    if withheld:
        return row
    error = p.cate - t.cate_q
    row.update(
        ate=p.ate,
        ate_ci_low=p.ate_ci_low,
        ate_ci_high=p.ate_ci_high,
        covered=int(p.ate_ci_low <= t.ate_pop <= p.ate_ci_high),
        ate_abs_scaled=abs(p.ate - t.ate_pop) / t.outcome_scale,
        cate_sd=np.std(p.cate),
        pehe=np.sqrt(np.mean(error**2)),
        centered_pehe=np.std(error),
        flat_pehe=np.sqrt(np.mean((p.ate - t.cate_q) ** 2)),
        prop_rmse=np.sqrt(np.mean((p.propensity_q - t.prop_q) ** 2)),
    )
    row["prop_r2"] = 1.0 - row["prop_rmse"] ** 2 / np.var(t.prop_q)
    for original, calc in (
        ("prop_r2", "prop_r2"),
        ("ate_true_pop", "ate_true"),
        ("ate_pred", "ate"),
        ("ate_cov_pop", "covered"),
        ("pehe", "pehe"),
        ("ate_ci_low", "ate_ci_low"),
        ("ate_ci_high", "ate_ci_high"),
        ("pred_cate_sd", "cate_sd"),
    ):
        np.testing.assert_allclose(record[original], row[calc], atol=1e-10, rtol=1e-10)
    with np.load(path, allow_pickle=False) as z:
        row.update(aipw(x.A_ctx, x.Y_ctx, t, z))
    if "empirical_remainder" in record and "remainder" in row:
        np.testing.assert_allclose(
            record["empirical_remainder"], row["remainder"], atol=1e-10
        )
    return row


def save(path, rows):
    with path.open("x", newline="") as fp:
        wr = csv.DictWriter(
            fp,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        wr.writeheader()
        wr.writerows(rows)


def holdout():
    # Check additivity on the generator's linear predictors, not on risks.
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r6_dgps as r6

    result = {}
    for law in r6.get_adversarial_healthcare_r6_sealed_eval_laws():
        pop = law.sampler.keywords["p"]
        if law.modality != "multimodal":
            continue
        nstruct = len(np.unique(pop.rows[:, :5], axis=0))
        ntext = len(np.unique(pop.rows[:, 5:], axis=0))
        order = np.lexsort(pop.rows.T[::-1])
        if nstruct * ntext != len(order):
            raise ValueError("Expected complete grid")

        def residual(values, order=order, nstruct=nstruct, ntext=ntext):
            grid = values[order].reshape(nstruct, ntext)
            return float(
                np.abs(
                    grid
                    - grid.mean(axis=0)
                    - grid.mean(axis=1, keepdims=True)
                    + grid.mean()
                ).max()
            )

        mu = pop.mu
        pred = logit(mu) if law.outcome_type == "binary" else mu
        result[law.law_id] = {
            "assignment_link": residual(logit((pop.e - 0.10) / 0.80)),
            "mu0_link": residual(pred[:, 0]),
            "mu1_link": residual(pred[:, 1]),
            "tau": residual(mu[:, 1] - mu[:, 0]),
        }
    _, items = cases()
    for key, (info, x, t) in items.items():
        if not t.metadata["structural_positivity_violation"]:
            continue
        p, _ = read_prediction(
            PUBLICATION / "predictions" / name(key, "baseline"), stripped(x), "baseline"
        )
        flagged = ~np.array(p.extra["query_positivity_supported"])
        missed = {}
        for arm, missing in enumerate((t.prop_q == 1, t.prop_q == 0)):
            missed[f"missing_arm_{arm}"] = {
                "n": int(missing.sum()),
                "missed": int((missing & ~flagged).sum()),
            }
        result[f"{info['law']}_{info['draw']}"] = missed
    jobs = json.loads((PUBLICATION / "jobs.json").read_bytes())
    from datetime import datetime

    wall = (
        max(datetime.fromisoformat(j["stop"]) for j in jobs)
        - min(datetime.fromisoformat(j["start"]) for j in jobs)
    ).total_seconds()
    result["seconds"] = {
        "wall": wall,
        "summed_workers": sum(j["elapsed"] for j in jobs),
    }
    return result


def signed_changes():
    """How much do paired predictions change with only signed terms toggled?"""
    folder = HERE / "factorial"
    result = {}
    for key in ("r5_02", "r5_08"):
        x, _ = _development_draw(key)
        for left, right in (("baseline", "signed_only"), ("center_only", "centered")):
            paths = [
                folder / f"round4_dev__{x.study_id}__{method}__s0.npz"
                for method in (left, right)
            ]
            with (
                np.load(paths[0], allow_pickle=False) as a,
                np.load(paths[1], allow_pickle=False) as b,
            ):
                result[f"{key}_{left}_to_{right}"] = {
                    name: float(np.max(np.abs(a[name] - b[name])))
                    for name in (
                        "mu0_oof",
                        "mu1_oof",
                        "e_oof",
                        "alpha0_oof",
                        "alpha1_oof",
                        "cate",
                    )
                }
    return result


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    integrity.verify_evidence(PUBLICATION)
    for folder, expected in INPUTS.items():
        integrity.verify_tree(HERE / folder, expected)
    report = holdout()
    report["signed_max_changes"] = signed_changes()
    probes = list(read_jobs(HERE / "probes"))
    report["failed_probes"] = [r["job"] for r in probes if not r["passed"]]
    noise = [
        r["details"]["per_seed"][0] for r in probes if r["job"].startswith("noise_")
    ]
    save(dest / "noise.csv", noise)
    report["median_noise_ratio"] = float(
        np.median([r["pehe_degradation_ratio"] for r in noise])
    )
    (dest / "diagnostics.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    support = []
    historical = []
    factorial = []
    for key in ROSTER:
        x, t = _development_draw(key)
        historical.append(extract(PUBLICATION / "corrected", key, "baseline", x, t))
        historical.append(extract(HERE / "archived_centered", key, "centered", x, t))
        if key in ("r5_03", "r5_05"):
            support.append(extract(HERE / "support", key, "baseline", x, t))
        if key in ("r5_02", "r5_08"):
            factorial.extend(
                extract(HERE / "factorial", key, m, x, t) for m in VARIANTS
            )
    save(dest / "support.csv", support)
    save(dest / "matched.csv", historical)
    save(dest / "factorial.csv", factorial)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("destination", type=Path)
    main(ap.parse_args().destination)
