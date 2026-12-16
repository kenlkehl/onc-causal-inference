"""Generate and score unsealed endpoint-specific validation banks."""
from __future__ import annotations

import argparse
import fcntl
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


def _save_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def score_validation(source, input_root, output_root, *, endpoint, references_only=False, methods_path=None,
                     n_boot=1000, arm="validation", jobs=1, resume=False, feature_cache=None):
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
        reader = HeldoutInputReader(root, [arm], cache_one_corpus=True)
        loader, oracle_dir = load_truths, root
    specs = reader.cohorts()
    if not specs or any(s.outcome_type != endpoint for s in specs):
        raise ValueError(f"Expected a {endpoint}-only validation export")
    methods_path = Path(methods_path or module.DEFAULT_DESIGN.with_name(f"{endpoint}_{source}_methods.json"))
    assert_not_test_tier(methods_path, allow_sealed=False)
    methods_bytes = methods_path.read_bytes()
    config = json.loads(methods_bytes)
    entries = [m for m in config["methods"] if not references_only or m.get("role") == "baseline"]
    if not entries or len({e["name"] for e in entries}) != len(entries):
        raise ValueError("Expected distinct validation methods")
    if not isinstance(jobs, int) or jobs < 1:
        raise ValueError("The number of jobs must be positive")
    if not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("The number of bootstrap samples must be positive")
    for entry in entries:
        name = entry["name"]
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Invalid method name")
    design_file = root / "design.json"
    assert_not_test_tier(design_file, allow_sealed=False)

    if feature_cache is not None:
        if source != "multimodal":
            raise ValueError("Reference feature caching requires multimodal inputs")
        feature_cache = Path(feature_cache).resolve()
        assert_not_test_tier(feature_cache, allow_sealed=False)
        if any(p.resolve() == feature_cache or p.resolve() in feature_cache.parents for p in (root, output)):
            raise ValueError("Use a separate feature cache outside the validation inputs and outputs")

    def recipe():
        return dict(
            source=source, arm=arm, endpoint=endpoint, methods=entries, n_boot=n_boot,
            cache_code_sha256=_sha(Path(__file__).with_name("reference_cache.py")) if feature_cache else None,
            input_hashes=reader.manifest_sha256(), eval_code_sha256=code_sha256(EVAL_CODE_FILES),
            method_code_sha256=code_sha256(METHOD_CODE_FILES, REPO_ROOT),
            tabular_reader_sha256=_sha(REPO_ROOT / "oci/rounds/tabular.py") if source == "tabular" else None,
            runner_sha256=_sha(Path(__file__)), primary_comparator=config.get("primary_comparator"),
            methods_sha256=hashlib.sha256(methods_bytes).hexdigest(),
            design_sha256=_sha(design_file) if design_file.is_file() else None,
        )

    expected = recipe()
    manifest = root / ("tabular" if source == "tabular" else arm) / "manifest.json"
    if list(expected["input_hashes"].values()) != [_sha(manifest)]:
        raise ValueError("The input manifest changed while reading")

    output.mkdir(parents=True, exist_ok=resume)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        saved = output / "recipe.json"
        if saved.exists():
            if not resume or json.loads(saved.read_text()) != expected:
                raise ValueError("Resume requires the same validation inputs, design, methods, code and bootstrap size")
        elif any(p.name not in {".lock", "recipe.json.tmp"} for p in output.iterdir()):
            raise ValueError("Cannot resume an output directory without a validation recipe")
        else:
            _save_json(saved, expected)

        def verify_recipe():
            if (recipe() != expected or methods_path.read_bytes() != methods_bytes
                    or list(expected["input_hashes"].values()) != [_sha(manifest)]):
                raise ValueError("Validation recipe changed while predicting")

        return _score(reader, specs, output, entries, endpoint, loader, oracle_dir, source,
                      n_boot, jobs, expected, verify_recipe, feature_cache)


def _score(reader, specs, output, entries, endpoint, loader, oracle_dir, source,
           n_boot, jobs, recipe, verify_recipe, feature_cache):
    store = output / "predictions"
    log = SealedLog(sealed=False)
    # Load only one backbone at a time.
    for entry in entries:
        method = build_method(entry, repo_root=REPO_ROOT)
        method_dir = store / entry["name"]
        if method_dir.exists() and not (method_dir / "identity.json").exists() and any(method_dir.iterdir()):
            raise ValueError(f"Missing identity for {entry['name']}")
        inputs = reader
        if feature_cache is not None and entry.get("role") == "baseline":
            from .continuous import ContinuousReference
            from .reference_cache import ReferenceReader
            from .rmst import RMSTReference

            if ((type(method) is ContinuousReference and method.model != "mean")
                    or (type(method) is RMSTReference and method.adjusted)):
                inputs = ReferenceReader(reader.root, reader.arms, cache=feature_cache,
                                         code=[recipe["eval_code_sha256"], recipe["method_code_sha256"]])
        predict_methods(inputs, [method], store, log, entries={entry["name"]: entry},
                        jobs=jobs if entry.get("role") == "baseline" else 1)
        if inputs is not reader:
            inputs.freeze()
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
    verify_recipe()
    frozen_record = dict(recipe, digest=digest)
    freeze = output / "frozen.json"
    if freeze.is_file():
        if json.loads(freeze.read_text()) != frozen_record:
            raise ValueError("Predictions differ from the saved freeze")
    else:
        _save_json(freeze, frozen_record)
    del frozen
    verified = FrozenRun.load(store, names, specs)
    report_name = "by_noise.json" if endpoint == "continuous" else "by_horizon_days.json"
    complete = output / "complete.json"

    def checksums():
        return {name: _sha(output / name) for name in ("frozen.json", "cohorts.jsonl", "diagnostics.json", report_name)}

    if complete.is_file():
        if verified.digest != digest or checksums() != json.loads(complete.read_text()):
            raise ValueError("Completed validation report changed")
        return json.loads((output / report_name).read_text())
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
    temp = output / "cohorts.jsonl.tmp"
    with temp.open("w") as handle:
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
    temp.replace(output / "cohorts.jsonl")
    _save_json(output / "diagnostics.json", _diagnostics(rows, names, endpoint))
    if endpoint == "continuous":
        primary = [r for r in rows if r["method"] in names and r["estimand"] == "true_ite"
                   and r.get("dgp_cell", "primary") == "primary"]
        result = {"all": summarize(primary, n_boot=n_boot)}
        for noise in sorted({r["noise"] for r in primary}):
            result[noise] = summarize([r for r in primary if r["noise"] == noise], n_boot=n_boot)
    else:
        result = {}
        for h in sorted({s.horizon_days for s in specs}):
            primary = [r for r in rows if r["method"] in names and r["horizon_days"] == h
                       and r["estimand"] == "true_ite"
                       and r.get("dgp_cell", "primary") == "primary"]
            if primary:
                result[str(h)] = summarize(primary, n_boot=n_boot)
    _save_json(output / report_name, result)
    _save_json(complete, checksums())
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
    score.add_argument("--feature-cache", type=Path, help="Shared directory for unsealed multimodal reference features")
    score.add_argument("--jobs", type=int, default=1, help="Workers for CPU reference methods")
    score.add_argument("--resume", action="store_true", help="Verify and reuse completed predictions")
    opts = vars(parser.parse_args())
    if opts.pop("command") == "generate-tabular":
        print(json.dumps(generate_validation(endpoint=endpoint, **opts)))
    else:
        score_validation(endpoint=endpoint, **opts)
