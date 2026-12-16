"""Generate a separate RMST tabular validation bank or score unsealed RMST validation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from causal_programs.rmst import DEFAULT_DESIGN, designs
from oci.rounds.tabular import generate_tabular, load_tabular_truths, TabularCohortReader
from .cate_metrics import summarize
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


def generate_validation(output_root, *, round_number=1, config_path=DEFAULT_DESIGN, env=None):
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
    config = json.loads(Path(config_path).read_text())
    design = designs(config)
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
        entropy=f"rmst-val-{config['seed']}", round_number=round_number, split="val",
        draws=pipeline["draws_per_spec"], settings=pipeline["tabular"], sealed=False,
        load_plugins=lambda r: state.plugins_loaded(state.plugin_dirs_for(env, round_number, r)),
        rmst_designs=design, include_role_hints=config["include_role_hints"],
    )


def score_validation(source, input_root, output_root, *, references_only=False, methods_path=None,
                     n_boot=1000, arm="validation"):
    """Freeze predictions, verify the stored digest, then summarize day-scale errors at each horizon."""
    if arm not in ("pilot", "validation") or source not in ("tabular", "multimodal"):
        raise ValueError("Only unsealed RMST validation is supported")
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
    if not specs or any(s.outcome_type != "rmst" for s in specs):
        raise ValueError("Expected an RMST-only validation export")
    config = json.loads(Path(methods_path or DEFAULT_DESIGN.with_name(f"rmst_{source}_methods.json")).read_text())
    entries = [m for m in config["methods"] if not references_only or m.get("role") == "baseline"]
    if not entries or len({e["name"] for e in entries}) != len(entries):
        raise ValueError("Expected distinct validation methods")
    output.mkdir(parents=True, exist_ok=False)
    store = output / "predictions"
    log = SealedLog(sealed=False)
    # Load only one backbone at a time.
    for entry in entries:
        method = build_method(entry, repo_root=DEFAULT_DESIGN.parents[1])
        predict_methods(reader, [method], store, log)
        del method
    support = {}
    for spec in specs:
        inputs = reader.inputs(spec)
        support[spec.cohort_id] = {}
        for a in (0, 1):
            arm = inputs.t_ctx == a
            n_arm = int(arm.sum())
            n_risk = int(np.sum(arm & (inputs.y_ctx >= spec.horizon_days)))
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
        rmst_validation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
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
        law = meta["rmst" if source == "tabular" else "outcome_params"]
        if law["horizon_days"] != spec.horizon_days or law["estimand"] != "rmst":
            raise ValueError("Mismatched RMST observation design")
        support[spec.cohort_id].update(
            event_pattern=law["pattern"], censoring=law["censoring"],
            effect_structure=law.get("effect_structure"),
            ite_sd_days=float(np.std(truth.truths[spec.cohort_id].true_ite)),
        )
    rows = score_frozen(verified, specs, truth)
    with (output / "cohorts.jsonl").open("w") as handle:
        for row in rows:
            row.update(support[row["cohort_id"]])
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    result = {}
    for h in sorted({s.horizon_days for s in specs}):
        primary = [r for r in rows if r["method"] in names and r["horizon_days"] == h
                   and r["estimand"] == "true_ite"
                   and r.get("dgp_cell", "primary") == "primary"]
        if primary:
            result[str(h)] = summarize(primary, n_boot=n_boot)
    (output / "by_horizon_days.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate-tabular")
    generate.add_argument("--round-number", type=int, default=1)
    generate.add_argument("--output-root", type=Path, required=True)
    generate.add_argument("--config-path", type=Path, default=DEFAULT_DESIGN)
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
        print(json.dumps(generate_validation(**opts)))
    else:
        score_validation(**opts)
