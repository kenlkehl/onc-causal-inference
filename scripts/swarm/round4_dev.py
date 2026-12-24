"""Matched development runs on prior development splits only, with OOF diagnostics."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r4_dgps as r4
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r5_dgps as r5
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.eval_multimodal_mil_baseline import _extract_record, _sanitize_json
from scripts.swarm.round4_factual import sha
from scripts.swarm.run_sealed_eval import save_prediction_artifact

ROSTER = (
    "r4_01",
    "r5_01",
    "r5_02",
    "r5_03",
    "r5_04",
    "r5_05",
    "r5_06",
    "r5_07",
    "r5_08",
)


# The original names retain their Round 4 meanings. The two other cells
# isolate the changes on development data only.
VARIANTS = {
    "baseline": (False, False),
    "center_only": (True, False),
    "signed_only": (False, True),
    "centered": (True, True),
}


def run(law_key, variant, out):
    if law_key not in ROSTER or variant not in VARIANTS:
        raise ValueError("Unknown Round 4 development law or method")
    record_path = out / f"{variant}_{law_key}.json"
    if record_path.exists() or record_path.is_symlink():
        raise FileExistsError(record_path)
    tag, number = law_key.split("_")
    ids, factory = (
        (r4.ADVERSARIAL_R4_LAW_IDS, r4._get_cached_r4_law)
        if tag == "r4"
        else (r5.ADVERSARIAL_R5_LAW_IDS, r5._get_cached_r5_law)
    )
    law = factory(ids[int(number) - 1], "dev")
    study, truth = law.sample_draw(0)
    if not law.law_id.startswith(law_key + "_") or truth.metadata["split"] != "dev":
        raise ValueError("Unexpected development draw")
    npz_path = out / f"round4_dev__{study.study_id}__{variant}__s0.npz"
    if npz_path.exists() or npz_path.is_symlink():
        raise FileExistsError(npz_path)
    config = {
        "n_folds": 5,
        "n_fold_jobs": 1,
        "neural_device": "cpu",
        "use_neural_mil": False,
        "use_neural_text": True,
        "use_neural_numeric": True,
        "use_centered_tensor": VARIANTS[variant][0],
        "use_mkl_signed_interactions": VARIANTS[variant][1],
    }
    est = UnifiedCausalPipelineV35(**config)
    print("start", law_key, variant, study.input_digest(), flush=True)
    start = time.perf_counter()
    pred = est.fit_predict(study, seed=0)
    elapsed = time.perf_counter() - start
    pred.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
    art = save_prediction_artifact(
        pred, out, suite="round4_dev", study_id=study.study_id, method=variant, seed=0
    )
    art["sha256"] = sha(out / art["file"])
    rec = _extract_record(
        study,
        pred,
        truth,
        method_name=variant,
        runtime_sec=elapsed,
        peak_vram_gib=None,
        identification_stratum=law.identification_stratum,
        estimator_config=config,
        extra_meta={
            "suite": "round4_dev",
            "law_id": law.law_id,
            "draw_idx": 0,
            "artifact": art,
        },
    )
    oof = pred.extra.get("_oof_audit_arrays", {})
    if (
        truth.is_null_cate
        and study.outcome_type != "rmst"
        and all(
            oof.get(k) is not None
            for k in ("alpha1_oof", "alpha0_oof", "mu1_oof", "mu0_oof")
        )
    ):
        prop = truth.metadata["true_prop_ctx"]
        residual = [
            (1 - prob * oof[f"alpha{arm}_oof"])
            * (oof[f"mu{arm}_oof"] - truth.metadata[f"true_y{arm}_ctx"])
            for arm, prob in enumerate((1 - prop, prop))
        ]
        rec["empirical_remainder"] = float(np.mean(residual[1] - residual[0]))
    text = json.dumps(_sanitize_json(rec), sort_keys=True, allow_nan=False, indent=2)
    with record_path.open("x") as f:
        f.write(text + "\n")
    print("complete", variant, law_key, rec["ate_pred"], rec["pehe"], elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("law", choices=ROSTER)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    run(args.law, args.variant, args.out)
