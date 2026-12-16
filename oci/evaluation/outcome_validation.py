"""Generate and score unsealed endpoint-specific validation banks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from causal_programs import continuous, rmst
from oci.rounds.tabular import generate_tabular, load_tabular_truths, TabularCohortReader
from .cate_metrics import ZERO_REFERENCE, summarize
from .heldout_data import HeldoutInputReader, load_truths
from .sealed import (
    EVAL_CODE_FILES,
    METHOD_CODE_FILES,
    REPO_ROOT,
    FrozenRun,
    SealedLog,
    code_sha256,
    predict_methods,
    score_frozen,
)
from .sealed_methods import build_method
from .tiers import assert_not_test_tier


def generate_validation(output_root, *, endpoint, round_number=1, config_path=None, env=None):
    """Use only the round's assigned validation programs. Leave the rounds ledger untouched."""
    import causal_programs as cp
    from oci.rounds import state
    from oci.rounds.config import RoundsEnv, load_program
    from oci.rounds.heldout import _closed

    if round_number < 1:
        raise ValueError("Only numbered validation rounds are supported")
    if env is None:
        env = RoundsEnv.from_environment()
    if not _closed(env, round_number):
        raise ValueError("The validation programs must already be assigned")
    module = {"rmst": rmst, "continuous": continuous}[endpoint]
    design_path = Path(config_path or module.DEFAULT_DESIGN)
    assert_not_test_tier(design_path, allow_sealed=False)
    config = json.loads(design_path.read_text())
    if endpoint == "rmst":
        options = dict(rmst_designs=rmst.designs(config), paired_log_hr=config.get("paired_log_hr"))
    else:
        options = dict(continuous_designs=continuous.designs(config, tabular=True))
    pipeline, _ = load_program(env.program_path)
    records = [
        r
        for r in state.spec_records(env, round_number, "val")
        if r["kind"] == "tabular"
        and cp.schema.link_outcome_type(r["spec"].get("link", "logit")) == "binary"
    ]
    if not records:
        raise ValueError("No assigned tabular validation programs")
    root = Path(output_root)
    assert_not_test_tier(root, allow_sealed=False)
    root.mkdir(parents=True, exist_ok=False)
    (root / "design.json").write_text(json.dumps(config, indent=2) + "\n")
    return generate_tabular(
        records, input_dir=root / "tabular", oracle_dir=root / "tabular_oracle",
        entropy=f"{endpoint}-val-{config['seed']}", round_number=round_number, split="val",
        draws=pipeline["draws_per_spec"], settings=pipeline["tabular"], sealed=False,
        load_plugins=lambda r: state.plugins_loaded(state.plugin_dirs_for(env, round_number, r)),
        include_role_hints=config["include_role_hints"], **options,
    )


def _diagnostics(rows, methods, endpoint):
    """Descriptive, equally weighted cohort summaries of primary draws.

    A small CATE error may come from shrinking every prediction toward zero.
    Disentangle this from learning which patients benefit and by how much.
    Reused queries and context sizes are correlated, so counts here do not
    measure the number of independent tests.
    """
    primary = [r for r in rows if r["estimand"] == "true_ite" and r.get("dgp_cell", "primary") == "primary"]
    zeros = {r["cohort_id"]: r for r in primary if r["method"] == ZERO_REFERENCE}
    if not zeros:
        return {}
    methods = [*methods, ZERO_REFERENCE]

    def describe(group):
        result = {}
        for name in methods:
            selected = [r for r in group if r["method"] == name]
            if not selected:
                continue
            slope = [r["calibration_slope"] for r in selected if r["calibration_slope"] is not None]
            false = [r for r in selected if r["null_cohort"]]
            hetero = [r for r in selected if not r["null_cohort"]]
            delta = [r["cate_nrmse"] - zeros[r["cohort_id"]]["cate_nrmse"] for r in selected]
            def avg(values):
                return float(np.mean(values)) if values else None

            result[name] = dict(
                cohorts=len(selected), draws=len({r["dgp_id"] for r in selected}),
                clusters=len({r["corpus_id"] for r in selected}),
                mean_cate_nrmse=avg([r["cate_nrmse"] for r in selected]),
                mean_nrmse_minus_zero=avg(delta),
                mean_centered_nrmse=avg([r["centered_nrmse"] for r in selected]),
                mean_nrmse_heterogeneous=avg([r["cate_nrmse"] for r in hetero]),
                mean_pearson_heterogeneous=avg([r["pearson"] for r in hetero]),
                calibration_cohorts=len(slope),
                median_calibration_slope=float(np.median(slope)) if slope else None,
                null_heterogeneity_cohorts=len(false),
                mean_false_heterogeneity_sd_normalized=avg([r["pred_sd"] / r["outcome_scale"] for r in false]),
            )
            if endpoint == "rmst":
                result[name].update(
                    mean_cate_rmse_days=avg([r["cate_rmse"] for r in selected]),
                    mean_false_heterogeneity_sd_days=avg([r["pred_sd"] for r in false]),
                    missing_arm_support=sum(min(r["at_risk_0"], r["at_risk_1"]) == 0 for r in selected),
                )
        return result

    out = {"all": describe(primary)}
    strata = ["effect", "noise", "variance"] if endpoint == "continuous" else [
        "horizon_days", "effect_structure", "controlled_log_hr", "censoring", "event_pattern"
    ]
    for key in ["n_ctx", "generator", *strata]:
        levels = sorted({r[key] for r in primary if r.get(key) is not None})
        if len(levels) > 1:
            out[key] = {str(z): describe([r for r in primary if r.get(key) == z]) for z in levels}
    return out


def score_validation(source, input_root, output_root, *, endpoint, references_only=False, methods_path=None,
                     n_boot=1000, arm="validation"):
    """Freeze all method predictions and verify the stored digest before loading oracle labels."""
    module = {"rmst": rmst, "continuous": continuous}[endpoint]
    if arm not in ("pilot", "validation") or source not in ("tabular", "multimodal"):
        raise ValueError("Only unsealed validation is supported")
    root = Path(input_root)
    output = Path(output_root)
    for path in (root, output):
        assert_not_test_tier(path, allow_sealed=False)
    if source == "tabular":
        reader = TabularCohortReader(root / "tabular")
        if reader.split != "val":
            raise ValueError("Expected tabular validation")
        loader, oracle_dir = load_tabular_truths, root / "tabular_oracle"
    else:
        reader = HeldoutInputReader(root, [arm])
        loader, oracle_dir = load_truths, root
    specs = reader.cohorts()
    if not specs or any(s.outcome_type != endpoint for s in specs):
        raise ValueError(f"Expected a {endpoint}-only validation export")
    methods_path = Path(methods_path or module.DEFAULT_DESIGN.with_name(f"{endpoint}_{source}_methods.json"))
    assert_not_test_tier(methods_path, allow_sealed=False)
    config = json.loads(methods_path.read_text())
    entries = [m for m in config["methods"] if not references_only or m.get("role") == "baseline"]
    if not entries or len({e["name"] for e in entries}) != len(entries):
        raise ValueError("Expected distinct validation methods")
    output.mkdir(parents=True, exist_ok=False)
    store = output / "predictions"
    log = SealedLog(sealed=False)
    # Load only one backbone at a time.
    for entry in entries:
        method = build_method(entry, repo_root=REPO_ROOT)
        predict_methods(reader, [method], store, log)
        del method
    support = {}
    for spec in specs:
        inputs = reader.inputs(spec)
        support[spec.cohort_id] = {}
        for a in (0, 1):
            in_arm = inputs.t_ctx == a
            n_arm = int(in_arm.sum())
            if endpoint == "continuous":
                support[spec.cohort_id][f"n_arm_{a}"] = n_arm
                continue
            n_risk = int(np.sum(in_arm & (inputs.y_ctx >= spec.horizon_days)))
            support[spec.cohort_id].update({
                f"n_arm_{a}": n_arm, f"at_risk_{a}": n_risk,
                f"at_risk_fraction_{a}": n_risk / n_arm if n_arm else None,
            })
    reader.freeze()
    names = [m["name"] for m in entries]
    frozen = FrozenRun.load(store, names, specs)
    digest = frozen.digest
    frozen_record = dict(
        methods=entries,
        digest=digest,
        input_hashes=reader.manifest_sha256(),
        eval_code_sha256=code_sha256(EVAL_CODE_FILES),
        method_code_sha256=code_sha256(METHOD_CODE_FILES, REPO_ROOT),
        endpoint=endpoint, primary_comparator=config.get("primary_comparator"),
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        methods_sha256=hashlib.sha256(methods_path.read_bytes()).hexdigest(),
    )
    design_file = root / "design.json"
    if design_file.is_file():
        frozen_record["design_sha256"] = hashlib.sha256(design_file.read_bytes()).hexdigest()
    (output / "frozen.json").write_text(json.dumps(frozen_record, indent=2) + "\n")
    del frozen
    verified = FrozenRun.load(store, names, specs)
    truth = loader(oracle_dir, specs, frozen_digest=digest, verified_digest=verified.digest, reader=reader)
    for spec in specs:
        meta = truth.metadata[spec.dgp_key]
        law = meta[endpoint if source == "tabular" else "outcome_params"]
        if endpoint == "continuous":
            support[spec.cohort_id].update(noise=law["noise"], variance=law["variance"],
                                           effect=law.get("effect", meta.get("regime")))
            continue
        if law["horizon_days"] != spec.horizon_days or law["estimand"] != "rmst":
            raise ValueError("Mismatched RMST observation design")
        support[spec.cohort_id].update(
            event_pattern=law["pattern"], censoring=law["censoring"],
            effect_structure=law.get("effect_structure"), controlled_log_hr=law.get("controlled_log_hr"),
            pair=law.get("pair"),
            ite_sd_days=float(np.std(truth.truths[spec.cohort_id].true_ite)),
        )
    rows = score_frozen(verified, specs, truth)
    with (output / "cohorts.jsonl").open("w") as handle:
        for row in rows:
            row.update(support[row["cohort_id"]])
            # Regress true CATE on the prediction, with an intercept, within each
            # cohort. A constant prediction cannot identify a calibration slope.
            r, sd = row.get("pearson"), row.get("pred_sd")
            slope = float(r * row["true_sd"] / sd) if r is not None and sd and not row["collapsed"] else None
            row["calibration_slope"] = slope
            row["calibration_intercept"] = (row["true_ate"] - slope * row["pred_mean"]
                                            if slope is not None else None)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    diagnostics = _diagnostics(rows, names, endpoint)
    (output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + "\n")
    if endpoint == "continuous":
        primary = [r for r in rows if r["method"] in names and r["estimand"] == "true_ite"
                   and r.get("dgp_cell", "primary") == "primary"]
        result = {"all": summarize(primary, n_boot=n_boot)}
        for noise in sorted({r["noise"] for r in primary}):
            result[noise] = summarize([r for r in primary if r["noise"] == noise], n_boot=n_boot)
        (output / "by_noise.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
    result = {}
    for h in sorted({s.horizon_days for s in specs}):
        primary = [r for r in rows if r["method"] in names and r["horizon_days"] == h
                   and r["estimand"] == "true_ite"
                   and r.get("dgp_cell", "primary") == "primary"]
        if primary:
            result[str(h)] = summarize(primary, n_boot=n_boot)
    (output / "by_horizon_days.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(endpoint):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate-tabular")
    generate.add_argument("--round-number", type=int, default=1)
    generate.add_argument("--output-root", type=Path, required=True)
    generate.add_argument("--config-path", type=Path)
    score = sub.add_parser("score")
    score.add_argument("--source", choices=("tabular", "multimodal"), required=True)
    score.add_argument("--input-root", type=Path, required=True)
    score.add_argument("--output-root", type=Path, required=True)
    score.add_argument("--references-only", action="store_true")
    score.add_argument("--methods-path", type=Path)
    score.add_argument("--arm", choices=("pilot", "validation"), default="validation")
    score.add_argument("--n-boot", type=int, default=1000)
    opts = vars(parser.parse_args())
    if opts.pop("command") == "generate-tabular":
        print(json.dumps(generate_validation(endpoint=endpoint, **opts)))
    else:
        score_validation(endpoint=endpoint, **opts)
