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
from .cate_metrics import ZERO_REFERENCE, paired_difference, summarize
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


def _paired_contrasts(rows, methods):
    """Contrast matched treatment effects in days using the same world and query."""
    pairs = {}
    for r in rows:
        if r.get("controlled_log_hr") is None or r["method"] not in methods:
            continue
        key = (r["method"], r["corpus_id"], r["pair"], r["n_ctx"])
        cells = pairs.setdefault(key, {})
        hr = r["controlled_log_hr"]
        if hr in cells:
            raise ValueError(f"Duplicate controlled RMST cohort for {key}")
        cells[hr] = r
    if not pairs:
        return {}
    contrasts = []
    for (name, corpus, pair, n), cells in sorted(pairs.items()):
        if len(cells) != 2 or 0. not in cells:
            raise ValueError(f"Incomplete controlled RMST pair for {corpus}/{pair}/n{n}")
        null = cells[0.]
        active = next(row for hr, row in cells.items() if hr != 0.)
        if any(active[k] != null[k] for k in ("horizon_days", "event_pattern", "censoring")):
            raise ValueError("Mismatched controlled RMST observation designs")
        truth = active["true_ate"] - null["true_ate"]
        pred = active["pred_mean"] - null["pred_mean"]
        contrasts.append(dict(
            method=name, corpus_id=corpus, pair=pair, n_ctx=n, horizon_days=active["horizon_days"],
            controlled_log_hr=active["controlled_log_hr"], true_delta_ate_days=truth,
            predicted_delta_ate_days=pred, error_days=pred - truth,
        ))

    def describe(group):
        result = {}
        for name in methods:
            selected = [r for r in group if r["method"] == name]
            if not selected:
                continue
            errors = np.array([r["error_days"] for r in selected])
            result[name] = dict(
                matched_cohorts=len(selected), pairs=len({(r["corpus_id"], r["pair"]) for r in selected}),
                clusters=len({r["corpus_id"] for r in selected}),
                mean_true_delta_ate_days=float(np.mean([r["true_delta_ate_days"] for r in selected])),
                mean_predicted_delta_ate_days=float(np.mean([r["predicted_delta_ate_days"] for r in selected])),
                bias_days=float(np.mean(errors)), rmse_days=float(np.sqrt(np.mean(errors ** 2))),
            )
        return result

    return dict(all=describe(contrasts), by_n_ctx={
        str(n): describe([r for r in contrasts if r["n_ctx"] == n]) for n in sorted({r["n_ctx"] for r in contrasts})
    }, contrasts=contrasts)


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
                collapsed_cohorts=sum(bool(r["collapsed"]) for r in hetero),
                heterogeneous_cohorts=len(hetero),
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
    if endpoint == "rmst":
        paired = _paired_contrasts(primary, methods)
        if paired:
            out["paired_contrasts"] = paired
    strata = ["effect", "requested_effect", "noise", "variance"] if endpoint == "continuous" else [
        "horizon_days", "effect_structure", "controlled_log_hr", "censoring", "event_pattern"
    ]
    for key in ["n_ctx", "generator", *strata]:
        levels = sorted({r[key] for r in primary if r.get(key) is not None})
        if len(levels) > 1:
            out[key] = {str(z): describe([r for r in primary if r.get(key) == z]) for z in levels}
    return out


def _continuous_summary(rows, declared, n_boot):
    """Keep the declared comparison and fixed ridge and zero references visible together."""
    aggregate = summarize(rows, n_boot=n_boot)
    first = [declared, "ridge_r", ZERO_REFERENCE]
    return {name: aggregate[name] for name in [*first, *aggregate] if name in aggregate}


def _continuous_comparisons(rows, declared, methods, n_boot):
    """Difference in normalized CATE errors on paired primary cohorts."""
    present = {r["method"] for r in rows}
    references = list(dict.fromkeys(
        m for m in (declared, "ridge_r", ZERO_REFERENCE) if m in present
    ))
    return {
        "primary_comparator": declared,
        "reported_references": references,
        "method_minus_reference": {
            m: {r: paired_difference(rows, m, r, "cate_nrmse", n_boot=n_boot)
                for r in references if r != m}
            for m in methods if m in present
        },
    }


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
        if any(feature_cache.is_relative_to(p.resolve()) or p.resolve().is_relative_to(feature_cache)
               for p in (root, output)):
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


def _file_stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _asset_identities(identity, scope=()):
    """Traverse the actual identity, including wrappers and feature pipelines."""
    if isinstance(identity, dict):
        for kind in ("checkpoint", "backbone", "spec"):
            digest = identity.get(f"{kind}_sha256")
            if digest is not None:
                if not isinstance(digest, str) or len(digest) != 64:
                    raise ValueError(f"Invalid {kind} digest in method identity")
                yield scope, kind, digest, identity
        for key, item in sorted(identity.items()):
            yield from _asset_identities(item, (*scope, key))
    elif isinstance(identity, (list, tuple)):
        for i, item in enumerate(identity):
            yield from _asset_identities(item, (*scope, i))


def _method_assets(method, entry):
    """Resolve paths while the underlying models are available. Store no weights."""
    records = []
    for scope, kind, digest, node in _asset_identities(method.identity()):
        owner = method
        for key in scope:
            if isinstance(owner, dict):
                owner = owner.get(key)
            elif isinstance(key, int):
                owner = owner[key] if isinstance(owner, (list, tuple)) else None
            else:
                owner = getattr(owner, key, None)
        path = node.get(f"{kind}_path") or getattr(owner, f"{kind}_path", None)
        if kind == "checkpoint":
            path = node.get("checkpoint") or path or getattr(owner, "path", None)
        elif kind == "spec":
            path = path or (entry.get("spec") if not scope else None)
        else:
            for child in ("model", "featurizer"):
                path = path or getattr(getattr(owner, child, None), "backbone_path", None)
        if not path:
            raise ValueError(f"{entry['name']}: missing path for {kind} in {scope}")
        assert_not_test_tier(REPO_ROOT / path, allow_sealed=False)
        records.append(dict(scope=list(scope), kind=kind, path=str(path), sha256=digest))
    return records


def _verify_method_assets(frozen, record):
    """Require a path and a current matching hash for every frozen identity."""
    assets = record["method_assets"]
    if set(assets) != set(frozen.identities):
        raise ValueError("Incomplete validation method asset manifest")
    checked = {}
    for name, identity in frozen.identities.items():
        expected = list(_asset_identities(identity))
        if len(assets[name]) != len(expected):
            raise ValueError(f"{name}: incomplete validation assets")
        for (scope, kind, digest, node), asset in zip(expected, assets[name], strict=True):
            if (asset["scope"], asset["kind"], asset["sha256"]) != (list(scope), kind, digest):
                raise ValueError(f"{name}: mismatched validation asset identity")
            path = REPO_ROOT / asset["path"]
            if kind == "checkpoint" and node.get("checkpoint") and path != REPO_ROOT / node["checkpoint"]:
                raise ValueError(f"{name}: mismatched checkpoint path")
            assert_not_test_tier(path, allow_sealed=False)
            if (kind, path) not in checked:
                if kind == "backbone":
                    from .sealed_fm_methods import backbone_sha256

                    if not path.is_dir():
                        raise ValueError(f"{name}: missing backbone")
                    checked[kind, path] = backbone_sha256(path)
                else:
                    checked[kind, path] = _sha(path)
            if checked[kind, path] != digest:
                raise ValueError(f"{name}: {kind} changed after validation")


def _verify_finished_assets(frozen, record, reader, stamps):
    """No model construction or cohort decoding on a completed resume."""
    _verify_method_assets(frozen, record)
    # Rehash inputs whose filesystem identity changed. The manifest itself
    # is checked on every invocation, even when every stamp still matches.
    for rel, sha in record["input_files"].items():
        path = reader.root / rel
        if not path.resolve().is_relative_to(reader.root.resolve()):
            raise ValueError("Validation input escaped the export")
        if _file_stamp(path) != stamps.get(rel):
            assert_not_test_tier(path, allow_sealed=False)
            if _sha(path) != sha:
                raise ValueError(f"Validation input changed after scoring: {rel}")


def _score(reader, specs, output, entries, endpoint, loader, oracle_dir, source,
           n_boot, jobs, recipe, verify_recipe, feature_cache):
    store = output / "predictions"
    names = [m["name"] for m in entries]
    report_name = "by_noise.json" if endpoint == "continuous" else "by_horizon_days.json"
    freeze = output / "frozen.json"
    complete = output / "complete.json"

    def checksums():
        files = ["frozen.json", "cohorts.jsonl", "diagnostics.json", report_name]
        files.extend(f"predictions/{name}/{f}" for name in names for f in ("identity.json", "frozen.json"))
        return {name: _sha(output / name) for name in files}

    if complete.is_file():
        try:
            done = json.loads(complete.read_text())
            if checksums() != done["reports"]:
                raise ValueError("Completed validation report changed")
            record = json.loads(freeze.read_text())
            verified = FrozenRun.load(store, names, specs)
            if any(record.get(k) != v for k, v in recipe.items()) or verified.digest != record["digest"]:
                raise ValueError("Completed validation predictions or recipe changed")
            _verify_finished_assets(verified, record, reader, done["input_stamps"])
            verify_recipe()
            return json.loads((output / report_name).read_text())
        except (FileNotFoundError, KeyError) as exc:
            raise ValueError(f"Completed validation report or dependency missing: {exc}") from exc

    log = SealedLog(sealed=False)
    method_assets = {}
    # Load only one backbone at a time.
    for entry in entries:
        method = build_method(entry, repo_root=REPO_ROOT)
        method_assets[entry["name"]] = _method_assets(method, entry)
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
    input_files = reader.freeze()
    frozen = FrozenRun.load(store, names, specs)
    digest = frozen.digest
    verify_recipe()
    frozen_record = dict(recipe, digest=digest, input_files=input_files, method_assets=method_assets)
    _verify_method_assets(frozen, frozen_record)
    if freeze.is_file():
        if json.loads(freeze.read_text()) != frozen_record:
            raise ValueError("Predictions differ from the saved freeze")
    else:
        _save_json(freeze, frozen_record)
    del frozen
    verified = FrozenRun.load(store, names, specs)
    truth = loader(oracle_dir, specs, frozen_digest=digest, verified_digest=verified.digest, reader=reader)
    for spec in specs:
        meta = truth.metadata[spec.dgp_key]
        law = meta[endpoint if source == "tabular" else "outcome_params"]
        if endpoint == "continuous":
            support[spec.cohort_id].update(noise=law["noise"], variance=law["variance"],
                                           requested_effect=law.get("requested_effect"),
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
    # A baseline suite can emit multiple method labels under one store name.
    labels = list(dict.fromkeys(p.method for p in verified.predictions))
    diagnostics = _diagnostics(rows, labels, endpoint)
    if endpoint == "continuous":
        primary = [r for r in rows if r["method"] in [*labels, ZERO_REFERENCE] and r["estimand"] == "true_ite"
                   and r.get("dgp_cell", "primary") == "primary"]
        declared = recipe.get("primary_comparator")
        result = {"all": _continuous_summary(primary, declared, n_boot)}
        for noise in sorted({r["noise"] for r in primary}):
            result[noise] = _continuous_summary([r for r in primary if r["noise"] == noise], declared, n_boot)
        diagnostics["comparisons"] = _continuous_comparisons(primary, declared, labels, n_boot)
    else:
        result = {}
        for h in sorted({s.horizon_days for s in specs}):
            primary = [r for r in rows if r["method"] in [*labels, ZERO_REFERENCE] and r["horizon_days"] == h
                       and r["estimand"] == "true_ite"
                       and r.get("dgp_cell", "primary") == "primary"]
            if primary:
                levels = {r["controlled_log_hr"] for r in primary if r["controlled_log_hr"] is not None}
                if levels:
                    result[str(h)] = {str(hr): summarize(
                        [r for r in primary if r["controlled_log_hr"] == hr], n_boot=n_boot,
                    ) for hr in sorted(levels)}
                else:
                    result[str(h)] = summarize(primary, n_boot=n_boot)
    _save_json(output / "diagnostics.json", diagnostics)
    _save_json(output / report_name, result)
    verify_recipe()
    _save_json(complete, dict(reports=checksums(),
                             input_stamps={rel: _file_stamp(reader.root / rel) for rel in input_files}))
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
        result = score_validation(endpoint=endpoint, **opts)
        if endpoint == "continuous":
            declared = json.loads((opts["output_root"] / "recipe.json").read_text())["primary_comparator"]
            print("Mean normalized treatment-effect RMSE (lower is better)")
            for label, row in result["all"].items():
                status = " (declared primary)" if label == declared else ""
                print(f"  {label}{status}  {row['cate_nrmse']['mean']:.4f}")
