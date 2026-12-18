"""CLI for training, evaluating, and running zero-shot tabular causal inference
with SparseTabularCausalPFN on high-dimensional (up to P = 3,500+) candidate tables.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .distributed import SINGLE_PROCESS, TrainingGroup, training_session
from .intervals import (
    BootstrapCI,
    add_ci_arguments,
    append_intervals,
    arm_support,
    ci_from_args,
    paired_intervals,
    patient_id_key,
)
from .model import (
    ATTENTION_PRECISION_HELP,
    ATTENTION_PRECISIONS,
    CATE_LOSS_TYPES,
    LOO_MODES,
    RIDGE_PRECISION_HELP,
    RIDGE_PRECISIONS,
    SparseTabularCausalPFN,
    TabularModelConfig,
    format_role_summary,
)
from .outcomes import (
    OUTCOME_TYPES,
    build_role_hints_array,
    format_prediction_columns,
    merge_role_hint_specs,
    normalize_outcome_type,
    normalize_rmst_followup,
    reserved_feature_columns,
    validate_context_outcome,
)
from .preprocessing import TabularPreprocessor, read_tabular_file
from .presets import (
    PRESETS,
    RUN_KEY_DEFAULTS,
    RUN_KEYS,
    cli_defaults,
    get_preset,
    preset_sha256,
)
from .prior import DGP_FAMILIES, ROLE_NAMES, UNIFIED_LIBRARY, PriorConfig
from .teaching import DEFAULT_CONFIG, TeachingConfig
from .training import (
    evaluate_tabular,
    file_sha256,
    load_tabular_run,
    resolve_init_checkpoint,
    run_tabular_training,
    saved_prior_config,
)

OVERLAP_MARGIN = 0.05
#: Column-name prefixes never used as model features (oracle and simulation truth).
ORACLE_COLUMN_PREFIXES = ("true_", "oracle_", "ground_truth")


@torch.inference_mode()
def _score_queries_batched(
    model: SparseTabularCausalPFN,
    X_q: np.ndarray,
    M_q: np.ndarray,
    mem,
    scale,
    *,
    batch_size: int = 512,
):
    device = model.centers.device
    n_q = len(X_q)
    p0s, p1s, s0s, s1s, props = [], [], [], [], []
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        out_logits, prop_logits = model.query(
            torch.from_numpy(X_q[start:end]).to(device),
            mem,
            scale,
            M_q=torch.from_numpy(M_q[start:end]).to(device),
        )
        mean, sd = model.risk_stats(out_logits, scale)
        p0, p1 = mean.float().cpu().unbind(dim=1)
        s0, s1 = sd.float().cpu().unbind(dim=1)
        prop = prop_logits.float().sigmoid().cpu()
        p0s.append(p0.numpy())
        p1s.append(p1.numpy())
        s0s.append(s0.numpy())
        s1s.append(s1.numpy())
        props.append(prop.numpy())
    return (
        np.concatenate(p0s),
        np.concatenate(p1s),
        np.concatenate(s0s),
        np.concatenate(s1s),
        np.concatenate(props),
    )


def _check_split_ids(context, query, id_col):
    """Fail closed if a patient-bootstrap split cannot be checked."""
    seen = set()
    for table in (context, query):
        if id_col not in table.column_names:
            raise ValueError(f"Bootstrap requires patient ID column {id_col!r} in both tables")
        for value in table[id_col].to_pylist():
            key = patient_id_key(value)
            if key in seen:
                raise ValueError("Bootstrap needs unique, nonempty, disjoint context and query IDs")
            seen.add(key)


@torch.inference_mode()
def predict_tabular(
    model: SparseTabularCausalPFN,
    context_file: str | Path,
    query_file: str | Path | None,
    output: str | Path,
    *,
    id_col: str = "patient_id",
    treatment_col: str = "treatment_indicator",
    outcome_col: str = "outcome_indicator",
    outcome_type: str = "binary",
    time_col: str | None = None,
    horizon_days: float | None = None,
    event_col: str | None = None,
    feature_cols: list[str] | None = None,
    confounder_cols: Sequence[str] | None = None,
    modifier_cols: Sequence[str] | None = None,
    features_json: str | Path | None = None,
    context_size: int | None = None,
    cv_folds: int | None = None,
    query_batch_size: int = 512,
    role_report_path: str | Path | None = None,
    print_roles: bool = False,
    role_summary_top_k: int = 15,
    calibrate_roles: bool = True,
    seed: int = 42,
    ci: BootstrapCI | None = None,
):
    """Estimate counterfactual arm outcomes, uncertainty SDs, propensities, CATEs, and roles.

    Supports ``outcome_type`` in ``{"binary", "continuous", "survival", "rmst"}`` (aliases
    ``"time_to_event"``, ``"tte"``, ``"cox"``; for survival, ``time_col`` defaults to
    ``"event_time"`` and ``event_col`` to ``"event_indicator"``) and user-designated
    ``confounder_cols`` / ``modifier_cols`` / ``features_json`` candidate hints.

    Supports three modes:
      1. Explicit ``--context`` + ``--queries`` tables.
      2. Single cohort with ``--context-size K`` (random K context, N-K query split).
      3. Single cohort with ``--cv-folds K`` (K-fold out-of-fold zero-shot predictions for all N rows).

    Pass ``ci=BootstrapCI(...)`` for paired, within-arm context resampling. In CV,
    the original fold assignment stays fixed and only the training fold is resampled.
    Tables are preprocessed with ``TabularPreprocessor.for_model_config(model.cfg)``: a model
    trained with ``small_p_fixes`` keeps presence-only columns and one indicator per two-level
    categorical.
    """
    model.eval()
    device = model.centers.device
    otype = normalize_outcome_type(outcome_type)
    model.check_outcome_type(otype)
    if otype not in ("survival", "rmst") and (time_col is not None or event_col is not None):
        raise ValueError("--time-col and --event-col require a survival or RMST outcome")
    outputs = format_prediction_columns(otype, *[np.zeros(1)] * 5)
    if (id_col in {*outputs, "outside_overlap", "horizon_days", "cv_fold"}
            or id_col.startswith("ci_") or "_ci_" in id_col):
        raise ValueError(f"ID column {id_col!r} conflicts with a prediction or interval column")
    ctx_tbl = read_tabular_file(context_file)
    if otype in ("survival", "rmst"):
        y_col = time_col or (outcome_col if outcome_col != "outcome_indicator" else "event_time")
        ev_col = event_col or "event_indicator"
        if len({treatment_col, y_col, ev_col}) != 3:
            raise ValueError("Treatment, follow-up time and event columns must be distinct")
        if y_col not in ctx_tbl.column_names or ev_col not in ctx_tbl.column_names:
            raise ValueError(
                f"Survival prediction requires time column {y_col!r} and event column {ev_col!r} in context"
            )
    else:
        y_col = outcome_col
        ev_col = None

    hint_spec = merge_role_hint_specs(
        confounder_cols=confounder_cols,
        modifier_cols=modifier_cols,
        features_json=features_json,
    )
    exclude = reserved_feature_columns(id_col, treatment_col, outcome_col, time_col, event_col)
    requested = set(hint_spec.all_cols)
    if feature_cols is not None:
        requested.update(feature_cols)
    if bad := sorted(exclude & requested):
        raise ValueError(f"Features and role hints cannot include ID/label columns: {bad}")
    if feature_cols is None:
        feature_cols = [
            c
            for c in ctx_tbl.column_names
            if c not in exclude and not c.lower().startswith(ORACLE_COLUMN_PREFIXES)
        ]
    else:
        feature_cols = list(feature_cols)
        for c in feature_cols:
            if c.lower().startswith(ORACLE_COLUMN_PREFIXES):
                raise ValueError(f"Oracle-prefixed column {c!r} cannot be used as a feature")
    if not hint_spec.is_empty:
        missing_hints = [c for c in hint_spec.all_cols if c not in ctx_tbl.column_names]
        if missing_hints:
            raise ValueError(
                f"Designated confounder/modifier column(s) not found in context: {', '.join(missing_hints)}"
            )
        for c in hint_spec.all_cols:
            if c not in feature_cols and c not in exclude:
                feature_cols.append(c)

    if otype != "rmst" and horizon_days is not None:
        raise ValueError("--horizon-days requires --outcome-type rmst")
    need_roles = role_report_path is not None or print_roles
    report = None
    if ci is not None and otype == "survival":
        raise ValueError("Use an RMST checkpoint for survival intervals")
    if query_batch_size <= 0:
        raise ValueError("Query batch size must be positive")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    intervals = {}

    def score_split(context, query, fold):
        if ci is not None:
            _check_split_ids(context, query, id_col)
            t = np.asarray(context[treatment_col].to_pylist())
            ci.validate(t, fold)
        options = {}
        if otype == "rmst":
            u, d = normalize_rmst_followup(context[y_col], context[ev_col], horizon_days)
            if ci is not None:
                raw_days = np.asarray(context[y_col].to_pylist(), dtype=np.float64)
                options = dict(days=[horizon_days], followup=raw_days, at_risk=arm_support(t, raw_days, horizon_days))
            for col, values in ((y_col, u), (ev_col, d)):
                context = context.set_column(context.column_names.index(col), col, pa.array(values))
        references = {}

        def score(train, with_roles=False, rows=None):
            # Rare categories, column selection, masks and role hints can all
            # change on a bootstrap draw. Always refit on the sampled context.
            pre = TabularPreprocessor.for_model_config(
                model.cfg, reference_levels=references, bootstrap_rows=rows
            )
            x, m = pre.fit_transform(train, feature_cols)
            q, mq = pre.transform(query)
            hints = build_role_hints_array(
                pre.feature_names, hint_spec, source_columns=pre.source_columns, strict=False
            )

            def tensor(col):
                values = np.asarray(train[col].to_pylist(), dtype=np.float32)
                return torch.from_numpy(values).to(device)

            mem, scale = model.condition(
                torch.from_numpy(x).to(device),
                tensor(treatment_col),
                tensor(y_col),
                M_ctx=torch.from_numpy(m).to(device),
                outcome_type=otype,
                event_ctx=tensor(ev_col) if ev_col is not None else None,
                role_hints=hints,
                bootstrap_rows=rows,
            )
            scores = _score_queries_batched(model, q, mq, mem, scale, batch_size=query_batch_size)
            roles = None
            if with_roles:
                roles = model.column_role_report(mem, pre.feature_names, calibrated=calibrate_roles)
            return scores, roles

        scores, roles = score(context, need_roles)
        if ci is None:
            return scores, roles, {}
        unit = horizon_days if otype == "rmst" else 1.0

        def means(pred):
            return np.column_stack(pred[:2]).astype(float) * unit

        def rescore(rows):
            return means(score(context.take(rows), rows=rows)[0])

        bounds = paired_intervals(
            t, means(scores), rescore, ci, outcome=otype, fold=fold, **options
        )
        return scores, roles, bounds

    if cv_folds is not None:
        if query_file is not None or context_size is not None:
            raise ValueError("Use --cv-folds without --queries or --context-size")
        if cv_folds < 2 or cv_folds > ctx_tbl.num_rows:
            raise ValueError("--cv-folds must be between 2 and N")
        n_total = ctx_tbl.num_rows
        t_all = np.asarray(ctx_tbl[treatment_col].to_pylist(), dtype=np.float32)
        rng = np.random.default_rng(seed)
        # Never use the held-out patient's outcome or follow-up to choose context.
        fold_id = np.empty(n_total, dtype=np.int64)
        strata = (t_all > 0.5).astype(int)
        # Continue the cycle across strata. Restarting it at zero can leave folds empty
        # even when K <= N (e.g. four groups of two observations and K = 4).
        offset = 0
        for s_val in np.unique(strata):
            idx_s = np.flatnonzero(strata == s_val)
            rng.shuffle(idx_s)
            fold_id[idx_s] = (offset + np.arange(len(idx_s))) % cv_folds
            offset += len(idx_s)

        if ci is not None:
            _check_split_ids(ctx_tbl, ctx_tbl.slice(0, 0), id_col)
            for fold in range(cv_folds):
                ci.validate(t_all[fold_id != fold], fold)

        # Every row will be a context observation in at least one fold.
        # Validate labels once, independently of fold assignment and fitting.
        y_all = ctx_tbl[y_col].to_pylist()
        ev_all = ctx_tbl[ev_col].to_pylist() if ev_col is not None else None
        if otype == "rmst":
            y_all, ev_all = normalize_rmst_followup(y_all, ev_all, horizon_days)
        _, _, _, events = validate_context_outcome(t_all, y_all, outcome_type=otype, event=ev_all)
        if otype == "survival" and len(np.unique(fold_id[events.numpy() == 1])) < 2:
            raise ValueError("Every survival training fold must contain at least one observed event")

        p0_arr = np.empty(n_total, dtype=np.float32)
        p1_arr = np.empty(n_total, dtype=np.float32)
        s0_arr = np.empty(n_total, dtype=np.float32)
        s1_arr = np.empty(n_total, dtype=np.float32)
        prop_arr = np.empty(n_total, dtype=np.float32)
        role_acc: dict[str, dict] = {}
        role_counts: dict[str, int] = {}

        for f in range(cv_folds):
            val_mask = fold_id == f
            tr_tbl = ctx_tbl.filter(pa.array(~val_mask))
            va_tbl = ctx_tbl.filter(pa.array(val_mask))
            scores, fold_roles, bounds = score_split(tr_tbl, va_tbl, f)
            for array, values in zip((p0_arr, p1_arr, s0_arr, s1_arr, prop_arr), scores, strict=True):
                array[val_mask] = values
            for name, values in bounds.items():
                if name not in intervals:
                    intervals[name] = np.empty(n_total, dtype=values.dtype)
                intervals[name][val_mask] = values
            if need_roles:
                for row in fold_roles:
                    fn = row["feature"]
                    if fn not in role_acc:
                        role_acc[fn] = {
                            k: v
                            for k, v in row.items()
                            if isinstance(v, (int, float, np.bool_))
                        }
                        role_counts[fn] = 1
                    else:
                        for k, v in row.items():
                            if isinstance(v, (int, float)) and not isinstance(v, bool):
                                role_acc[fn][k] += v
                        role_counts[fn] += 1

        q_tbl = ctx_tbl
        if need_roles:
            report = []
            for fn, sums in role_acc.items():
                cnt = role_counts[fn]
                avg = {k: bool(v) if isinstance(v, (bool, np.bool_)) else float(v / cnt) for k, v in sums.items()}
                p_sig = float(1.0 - avg.get("p_noise", 1.0))
                avg["p_signal"] = p_sig
                avg["p_any_confounder"] = float(
                    avg.get("p_confounder", 0.0) + avg.get("p_dual_role", 0.0)
                )
                avg["p_any_modifier"] = float(
                    avg.get("p_modifier", 0.0) + avg.get("p_dual_role", 0.0)
                )
                best_role = (
                    max(ROLE_NAMES[1:], key=lambda r: avg.get(f"p_{r}", 0.0))
                    if p_sig >= 0.5
                    else "noise"
                )
                report.append({"feature": fn, "predicted_role": best_role, **avg})
            report.sort(
                key=lambda r: (
                    r["p_signal"],
                    max(r.get("gate_outcome", 0.0), r.get("gate_cate", 0.0)),
                ),
                reverse=True,
            )
    else:
        if query_file is None:
            if context_size is None or not 0 < context_size < ctx_tbl.num_rows:
                raise ValueError("For a single cohort, pass --context-size (1..N-1) or --cv-folds")
            chosen = np.zeros(ctx_tbl.num_rows, dtype=bool)
            chosen[np.random.default_rng(seed).choice(ctx_tbl.num_rows, context_size, replace=False)] = True
            q_tbl = ctx_tbl.filter(pa.array(~chosen))
            ctx_tbl = ctx_tbl.filter(pa.array(chosen))
        else:
            q_tbl = read_tabular_file(query_file)
            if context_size is not None:
                raise ValueError("Explicit --context and --queries already define the split")

        scores, report, intervals = score_split(ctx_tbl, q_tbl, 0)
        p0_arr, p1_arr, s0_arr, s1_arr, prop_arr = scores

    outside = (prop_arr < OVERLAP_MARGIN) | (prop_arr > 1.0 - OVERLAP_MARGIN)
    output.parent.mkdir(parents=True, exist_ok=True)
    id_field = q_tbl.schema.field(id_col) if id_col in q_tbl.column_names else pa.field("patient_id", pa.int64())
    q_ids = q_tbl[id_col].to_pylist() if id_col in q_tbl.column_names else list(range(q_tbl.num_rows))
    if otype == "rmst":
        p0_arr, p1_arr = p0_arr * horizon_days, p1_arr * horizon_days
        s0_arr, s1_arr = s0_arr * horizon_days, s1_arr * horizon_days
    pred_cols = format_prediction_columns(otype, p0_arr, p1_arr, s0_arr, s1_arr, prop_arr)
    if otype == "rmst":
        pred_cols["horizon_days"] = np.full_like(p0_arr, horizon_days)
    schema = pa.schema(
        [
            id_field,
            *[(name, pa.float32()) for name in pred_cols],
            ("outside_overlap", pa.bool_()),
        ]
    )
    table = pa.Table.from_arrays(
        [
            q_ids,
            *pred_cols.values(),
            outside,
        ],
        schema=schema,
    )
    if cv_folds is not None:
        table = table.append_column("cv_fold", pa.array(fold_id))
    if ci is not None:
        table = append_intervals(table, ci, intervals)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmpdir:
        tmp_path = Path(tmpdir) / "predictions.parquet"
        pq.write_table(table, tmp_path)
        fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        os.close(fd)
        try:
            os.replace(tmp_path, output)
        except Exception:
            output.unlink(missing_ok=True)
            raise

    if role_report_path is not None and report is not None:
        rpath = Path(role_report_path)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        if rpath.suffix.lower() == ".csv":
            fieldnames = list(report[0].keys()) if report else ["feature", "predicted_role"]
            with rpath.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(report)
        else:
            rpath.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if need_roles and report is not None and role_summary_top_k > 0:
        print(format_role_summary(report, top_k=role_summary_top_k))

    return len(q_ids)


TRAIN_ARGS_FILE = "train_args.json"


def _requested_preset(argv: list[str]) -> dict | None:
    """The resolved preset named by ``--preset`` in ``argv`` (``None`` when absent or unknown)."""

    name = None
    for i, arg in enumerate(argv):
        if arg == "--preset" and i + 1 < len(argv):
            name = argv[i + 1]
        elif arg.startswith("--preset="):
            name = arg.split("=", 1)[1]
    return get_preset(name) if name in PRESETS else None


def _code_provenance() -> dict:
    """SHA-256 of the ``oci/tabular_pfn`` sources and, when available, the git state."""

    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    out = {"tabular_pfn_sources_sha256": digest.hexdigest()}
    try:
        def git(*cmd):
            return subprocess.run(["git", *cmd], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

        out["git_commit"] = git("rev-parse", "HEAD")
        out["git_tabular_pfn_dirty"] = bool(git("status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError):
        pass
    return out


def _run_args(args) -> dict:
    return {key: getattr(args, key) for key in RUN_KEYS}


def _library_record(library_path: str | None) -> dict:
    """``prior_library`` provenance: the given path, the resolved file, and its SHA-256."""

    if library_path is None:
        return {}
    from .program_prior import library_sha256, load_library, resolve_library_path
    from .unified_prior import UnifiedPrior, generator_hashes

    lib = load_library(library_path)
    return {
        **({"unified_generator_sha256": generator_hashes()} if isinstance(lib, UnifiedPrior) else {}),
        "prior_library_sha256": library_sha256(library_path),
        "prior_library": {"path": library_path, "resolved": str(resolve_library_path(library_path)),
                          "round": lib.round, "name": lib.name},
    }


def _write_train_args(args, cfg: TabularModelConfig, prior: PriorConfig, preset: dict | None,
                      *, world_size: int = 1) -> None:
    """Record the resolved recipe in ``RUN_DIR/train_args.json`` (and how it differs from the preset).

    With a program library the record holds ``prior_library_sha256`` (file bytes); with
    ``--init-from`` it holds ``init_from`` (resolved checkpoint path, SHA-256, and step).
    """

    record = {
        "preset": None if preset is None else preset["name"],
        **({"outer_loop": args.outer_loop} if getattr(args, "outer_loop", None) is not None else {}),
        "run": _run_args(args),
        "prior": json.loads(json.dumps(asdict(prior))),
        "model": asdict(cfg),
        "machine": {"device": args.device, "num_workers": args.num_workers, "world_size": world_size},
        **_library_record(prior.library_path),
        **_code_provenance(),
    }
    if "unified_generator_sha256" in record:
        from .presets import effective_unified_fields
        record["prior"] = effective_unified_fields(record["prior"])
    init_from = getattr(args, "init_from", None)
    if init_from is not None:
        init_path = resolve_init_checkpoint(init_from)
        src = torch.load(init_path, map_location="cpu", weights_only=False)
        record["init_from"] = {"path": str(init_path), "sha256": file_sha256(init_path),
                               "step": int(src.get("step", 0))}
    if preset is not None:
        record["preset_sha256"] = preset_sha256(preset)
        defaults = {"run": args.run_defaults, "prior": json.loads(json.dumps(asdict(PriorConfig()))),
                    "model": asdict(TabularModelConfig())}
        record["differences_from_preset"] = {
            f"{part}.{key}": {"preset": preset[part].get(key), "used": value}
            for part in ("run", "prior", "model")
            for key, value in sorted(record[part].items())
            if value != preset[part].get(key, defaults[part].get(key))
        }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / TRAIN_ARGS_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _check_resume_args(args, preset: dict | None) -> None:
    """A run trained from a preset resumes only with that preset and its recorded training settings."""

    path = args.run_dir / TRAIN_ARGS_FILE
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    recorded_library = saved.get("prior_library_sha256")
    if recorded_library is not None:
        from .program_prior import library_sha256

        lib_path = (saved.get("prior") or {}).get("library_path")
        current = library_sha256(lib_path)
        if current != recorded_library:
            raise SystemExit(
                f"{path} records prior library sha256 {recorded_library}; {lib_path!r} now hashes to "
                f"{current}; refusing to resume"
            )
    requested = None if preset is None else preset["name"]
    if saved.get("preset") != requested and (saved or requested is not None):
        raise SystemExit(f"{path} records preset {saved.get('preset')!r}; resume was given {requested!r}")
    if requested is None:
        return
    recorded = {k: saved["run"].get(k, RUN_KEY_DEFAULTS.get(k)) for k in RUN_KEYS}
    changed = {k: (recorded[k], v) for k, v in _run_args(args).items() if recorded[k] != v}
    if changed:
        raise SystemExit(f"resume settings differ from {path} (saved, given): {changed}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="Train SparseTabularCausalPFN on high-P sparse synthetic prior.")
    p_resume = sub.add_parser("resume", help="Resume an existing SparseTabularCausalPFN run.")
    p_eval = sub.add_parser("evaluate", help="Evaluate on held-out sparse high-P synthetic studies.")
    p_pred = sub.add_parser("predict", help="Zero-shot causal predictions + optional column role report.")

    for p in (p_train, p_resume, p_eval, p_pred):
        p.add_argument("--run-dir", type=Path, required=True)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if p is p_eval:
            p.add_argument(
                "--seed",
                type=int,
                default=None,
                help="Development seed base (episodes 2*(seed+i)+1). Omit to use the tier "
                "registry's validation_final seeds (benchmarks/pfn_tiers.json).",
            )
        else:
            p.add_argument("--seed", type=int, default=42)

    for p in (p_train, p_resume):
        p.add_argument(
            "--preset",
            choices=sorted(PRESETS),
            default=None,
            help="Named recipe (oci/tabular_pfn/presets.py) supplying the defaults of the training, "
            "prior, and model flags; explicit flags still override it. Required on resume of a preset run.",
        )
        p.add_argument("--steps", type=int, default=None, help="Total optimizer steps (required without --preset).")
        p.add_argument("--save-every", type=int, default=250)
        p.add_argument(
            "--recovery-every", type=int, default=0,
            help="Also refresh checkpoint.pt every N steps for preemption recovery (0 disables).",
        )
        p.add_argument(
            "--stop-at-step", type=int,
            help="Save and exit after this absolute step while keeping the full LR and evaluation schedule.",
        )
        p.add_argument("--eval-every", type=int, default=250)
        p.add_argument("--eval-studies", type=int, default=48)
        p.add_argument("--eval-context-size", type=int, default=800)
        p.add_argument("--eval-num-features", type=int, default=500)
        p.add_argument("--eval-large-context-size", type=int, default=0,
                       help="Context size of the large-context monitor (0: off; set with --eval-large-studies).")
        p.add_argument("--eval-large-studies", type=int, default=0,
                       help="Studies of the large-context monitor per evaluation (0: off; at most 128).")
        p.add_argument("--grad-probe-studies", type=int, default=0,
                       help="Lightweight gradient-balance probe studies per evaluation (0: off).")
        p.add_argument("--min-context-size", type=int, default=80)
        p.add_argument("--context-size", type=int, default=3000)
        p.add_argument("--query-size", type=int, default=64)
        p.add_argument("--grad-accum-steps", type=int, default=8,
                       help="Total studies per optimizer step across all torchrun ranks.")
        p.add_argument("--lr", type=float, default=5e-4)
        p.add_argument("--weight-decay", type=float, default=1e-2)
        p.add_argument("--warmup-steps", type=int, default=100)
        p.add_argument("--num-workers", type=int, default=0)
        p.add_argument("--outer-loop", nargs="?", const=DEFAULT_CONFIG, metavar="JSON",
                       help="Learn the unified training distribution online. Resume restores the saved policy.")

    # Prior & model config args on train
    replay = p_train.add_argument_group("Historical replay only (family and round-01 controls)")
    replay.add_argument("--min-features", type=int, default=20)
    replay.add_argument("--max-features", type=int, default=2000)
    replay.add_argument("--null-hte-prob", type=float, default=0.25)
    replay.add_argument("--instrument-prob", type=float, default=0.70)
    replay.add_argument("--unmeasured-conf-prob", type=float, default=0.25)
    replay.add_argument("--extraction-noise-prob", type=float, default=0.35)
    replay.add_argument("--fragmented-dup-prob", type=float, default=0.55)
    replay.add_argument("--collider-prob", type=float, default=0.45)
    replay.add_argument("--dense-conf-prob", type=float, default=0.15)
    replay.add_argument("--mnar-prob", type=float, default=0.50)
    replay.add_argument("--rd-scale-prob", type=float, default=0.25)
    replay.add_argument("--rct-prob", type=float, default=0.08)
    replay.add_argument("--max-treatment-logit-std", type=float, default=3.0)
    replay.add_argument(
        "--family-weights",
        type=str,
        default=None,
        help="Optional comma-separated DGP family weights matching DGP_FAMILIES.",
    )
    replay.add_argument("--design-bank", type=str, default=None)
    replay.add_argument(
        "--presence-modality-blocks",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="informative_presence_ehr: the sampled modality blocks decide which columns exist, and "
        "presence/count and absent-block columns are never masked (PriorConfig.presence_modality_blocks).",
    )
    source = p_train.add_mutually_exclusive_group()
    source.add_argument("--historical-families", action="store_const", const=None, dest="library_path",
                        default=argparse.SUPPRESS, help="Replay the historical hand-coded family mixture.")
    source.add_argument(
        "--prior-library",
        dest="library_path",
        type=str,
        default=UNIFIED_LIBRARY,
        help="Unified study distribution JSON. Explicit prior_library_v1 files select historical replay.",
    )
    p_train.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Checkpoint file or run directory (its final checkpoint.pt) whose weights warm-start this run "
        "with a fresh optimizer and schedule. The run keeps its own model config, including numerics flags; "
        "the architecture must be shape-compatible.",
    )
    p_train.add_argument("--continuous-outcome-prob", type=float, default=0.0)
    p_train.add_argument("--survival-estimand", choices=("log_hr", "rmst"), default="rmst")
    p_train.add_argument("--survival-outcome-prob", type=float, default=0.0)
    p_train.add_argument("--role-hint-prob", type=float, default=0.0)
    defaults = TabularModelConfig()
    for key, value in vars(defaults).items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            p_train.add_argument(flag, action=argparse.BooleanOptionalAction, default=value)
        elif key == "loo_mode":
            p_train.add_argument(flag, choices=LOO_MODES, default=value)
        elif key == "attention_precision":
            p_train.add_argument(
                flag, choices=ATTENTION_PRECISIONS, default=value, help=ATTENTION_PRECISION_HELP
            )
        elif key == "ridge_precision":
            p_train.add_argument(
                flag, choices=RIDGE_PRECISIONS, default=value, help=RIDGE_PRECISION_HELP
            )
        elif key == "cate_loss_type":
            p_train.add_argument(flag, choices=CATE_LOSS_TYPES, default=value)
        elif isinstance(value, str):
            p_train.add_argument(flag, type=str, default=value)
        else:
            arg_type = float if isinstance(value, float) else int
            p_train.add_argument(flag, type=arg_type, default=value)

    p_eval.add_argument("--studies", type=int, default=64)
    p_eval.add_argument("--context-size", type=int, default=800)
    p_eval.add_argument("--query-size", type=int, default=128)
    p_eval.add_argument("--num-features", type=int, default=None)
    p_eval.add_argument("--min-features", type=int, default=None, help="Override the run's saved prior.")
    p_eval.add_argument("--max-features", type=int, default=None, help="Override the run's saved prior.")
    p_eval.add_argument("--null-hte-prob", type=float, default=None, help="Override the run's saved prior.")
    for p_load in (p_eval, p_pred):
        p_load.add_argument(
            "--checkpoint",
            choices=("final", "best"),
            default="final",
            help="checkpoint.pt (the default), or best_checkpoint.pt when present (explicit opt-in).",
        )
    p_eval.add_argument("--family", choices=("all", *DGP_FAMILIES), default="all")
    p_eval.add_argument("--design-bank", type=str, default=None)
    p_eval.add_argument("--num-workers", type=int, default=0)
    p_eval.add_argument("--no-baselines", action="store_true")

    add_ci_arguments(p_pred)
    p_pred.add_argument(
        "--ridge-precision", choices=RIDGE_PRECISIONS,
        help=RIDGE_PRECISION_HELP + " Defaults to the checkpoint setting.",
    )
    p_pred.add_argument(
        "--attention-precision", choices=ATTENTION_PRECISIONS,
        help=ATTENTION_PRECISION_HELP + " Defaults to the checkpoint setting.",
    )
    p_pred.add_argument("--context", type=Path, required=True)
    p_pred.add_argument("--queries", type=Path, default=None)
    p_pred.add_argument("--context-size", type=int, default=None)
    p_pred.add_argument("--cv-folds", type=int, default=None)
    p_pred.add_argument("--query-batch-size", type=int, default=512)
    p_pred.add_argument("--output", type=Path, required=True)
    p_pred.add_argument("--role-report", type=Path, default=None, help="Output .json or .csv per-column role report.")
    p_pred.add_argument("--print-roles", action="store_true", help="Print top confounders, modifiers, and instruments to stdout.")
    p_pred.add_argument("--role-summary-top-k", type=int, default=15, help="Rows per section in stdout role summary (0 disables).")
    p_pred.add_argument("--uncalibrated-roles", action="store_true", help="Disable empirical-sparsity EM calibration on role probabilities.")
    p_pred.add_argument("--id-col", default="patient_id")
    p_pred.add_argument("--treatment-col", default="treatment_indicator")
    p_pred.add_argument("--outcome-col", default="outcome_indicator")
    p_pred.add_argument(
        "--outcome-type",
        default="binary",
        help=(
            "Choose binary, continuous or rmst (requires --horizon-days for the mixed preset). "
            "The survival option and aliases time_to_event, tte and cox request log hazard ratios."
        ),
    )
    p_pred.add_argument("--horizon-days", type=float, help="Pre-specified RMST horizon in days")
    p_pred.add_argument("--time-col", default=None, help="Follow-up time column for survival outcomes (default: event_time).")
    p_pred.add_argument("--event-col", default=None, help="Binary absorbing event status column for survival outcomes (default: event_indicator).")
    p_pred.add_argument("--confounder-cols", action="append", default=None, help="Designated candidate confounder column(s) (comma-separated or repeatable).")
    p_pred.add_argument("--modifier-cols", action="append", default=None, help="Designated candidate effect-modifier column(s) (comma-separated or repeatable).")
    p_pred.add_argument("--features-json", type=Path, default=None, help="Optional JSON spec naming confounder and effect-modifier candidates.")

    argv = list(sys.argv[1:] if argv is None else argv)
    p_train.set_defaults(run_defaults={key: p_train.get_default(key) for key in RUN_KEYS})
    preset = _requested_preset(argv)
    if preset is not None and argv[0] in ("train", "resume"):
        (p_train if argv[0] == "train" else p_resume).set_defaults(**cli_defaults(preset, command=argv[0]))
    args = parser.parse_args(argv)
    if args.command == "train" and args.library_path:
        from .program_prior import UnifiedPrior, load_library

        replay_flags = {flag for action in replay._group_actions for flag in action.option_strings}
        given = replay_flags.intersection(arg.split("=", 1)[0] for arg in argv)
        if given and isinstance(load_library(args.library_path), UnifiedPrior):
            parser.error(f"{sorted(given)} only affect historical replay. Configure the unified prior with --prior-library.")
    if args.command in ("train", "resume") and args.steps is None:
        parser.error("--steps is required without --preset")
    if args.command in ("train", "resume"):
        if args.outer_loop is not None:
            args.outer_loop = asdict(TeachingConfig.load(args.outer_loop))
        with training_session(args.device) as group:
            return _dispatch(args, preset, group)
    return _dispatch(args, preset, SINGLE_PROCESS)


def _dispatch(args, preset, group: TrainingGroup):
    if args.command == "resume":
        _check_resume_args(args, preset)
    if args.command in ("train", "resume"):
        cfg = (
            TabularModelConfig(**{k: getattr(args, k) for k in vars(TabularModelConfig())})
            if args.command == "train"
            else TabularModelConfig()
        )
        if args.command == "train":
            fw = (
                tuple(float(x.strip()) for x in args.family_weights.split(","))
                if args.family_weights
                else PriorConfig().family_weights
            )
            prior = PriorConfig(
                min_features=args.min_features,
                max_features=args.max_features,
                null_hte_prob=args.null_hte_prob,
                instrument_prob=args.instrument_prob,
                unmeasured_conf_prob=args.unmeasured_conf_prob,
                extraction_noise_prob=args.extraction_noise_prob,
                fragmented_dup_prob=args.fragmented_dup_prob,
                collider_prob=args.collider_prob,
                dense_conf_prob=args.dense_conf_prob,
                mnar_prob=args.mnar_prob,
                rd_scale_prob=args.rd_scale_prob,
                rct_prob=args.rct_prob,
                max_treatment_logit_std=args.max_treatment_logit_std,
                family_weights=fw,
                design_bank_path=args.design_bank,
                design_split="train",
                presence_modality_blocks=args.presence_modality_blocks,
                library_path=args.library_path,
                continuous_outcome_prob=args.continuous_outcome_prob,
                survival_outcome_prob=args.survival_outcome_prob,
                survival_estimand=args.survival_estimand,
                role_hint_prob=args.role_hint_prob,
            )
            if group.primary:
                _write_train_args(args, cfg, prior, preset, world_size=group.size)
        else:
            prior = PriorConfig()
        run_tabular_training(
            args.run_dir,
            args.steps,
            args.device,
            cfg=cfg,
            prior=prior,
            group=group,
            min_context_size=args.min_context_size,
            context_size=args.context_size,
            query_size=args.query_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            save_every=args.save_every,
            recovery_every=args.recovery_every,
            stop_at_step=args.stop_at_step,
            eval_every=args.eval_every,
            eval_studies=args.eval_studies,
            eval_context_size=args.eval_context_size,
            eval_num_features=args.eval_num_features,
            eval_large_context_size=args.eval_large_context_size,
            eval_large_studies=args.eval_large_studies,
            grad_probe_studies=args.grad_probe_studies,
            num_workers=args.num_workers,
            seed=args.seed,
            resume=(args.command == "resume"),
            init_from=getattr(args, "init_from", None),
            outer_loop=args.outer_loop,
        )
    elif args.command == "evaluate":
        model, saved = load_tabular_run(
            args.run_dir, args.device, prefer_best=args.checkpoint == "best"
        )
        prior = saved_prior_config(saved)
        overrides = {
            key: value
            for key, value in (
                ("min_features", args.min_features),
                ("max_features", args.max_features),
                ("null_hte_prob", args.null_hte_prob),
                ("design_bank_path", args.design_bank),
            )
            if value is not None
        }
        if overrides and prior.library_path:
            from .program_prior import UnifiedPrior, load_library
            if isinstance(load_library(prior.library_path), UnifiedPrior):
                raise ValueError(f"Replay-only flags cannot override unified evaluation: {sorted(overrides)}")
        prior = replace(prior, **overrides, design_split="held_out")
        if args.seed is None:
            from oci.evaluation.tiers import TierRegistry

            episode_seeds = TierRegistry.load().episode_seeds(
                "tabular_prior", "validation_final", args.studies
            )
        else:
            episode_seeds = [2 * (args.seed + i) + 1 for i in range(args.studies)]
        metrics = evaluate_tabular(
            model,
            studies=args.studies,
            context_size=args.context_size,
            query_size=args.query_size,
            num_features=args.num_features,
            prior=prior,
            family=None if args.family == "all" else args.family,
            compute_baselines=not args.no_baselines,
            num_workers=args.num_workers,
            episode_seeds=episode_seeds,
        )
        print(json.dumps(metrics, indent=2))
    else:
        model, _ = load_tabular_run(args.run_dir, args.device, prefer_best=args.checkpoint == "best")
        model.set_inference_precision(
            ridge_precision=args.ridge_precision, attention_precision=args.attention_precision
        )
        n = predict_tabular(
            model,
            args.context,
            args.queries,
            args.output,
            id_col=args.id_col,
            treatment_col=args.treatment_col,
            outcome_col=args.outcome_col,
            outcome_type=args.outcome_type,
            time_col=args.time_col,
            event_col=args.event_col,
            horizon_days=args.horizon_days,
            confounder_cols=args.confounder_cols,
            modifier_cols=args.modifier_cols,
            features_json=args.features_json,
            context_size=args.context_size,
            cv_folds=args.cv_folds,
            query_batch_size=args.query_batch_size,
            role_report_path=args.role_report,
            print_roles=args.print_roles,
            role_summary_top_k=args.role_summary_top_k,
            calibrate_roles=not args.uncalibrated_roles,
            ci=ci_from_args(args),
            seed=args.seed,
        )
        print(f"Wrote tabular causal predictions for {n} patients to {args.output}")


if __name__ == "__main__":
    main()
