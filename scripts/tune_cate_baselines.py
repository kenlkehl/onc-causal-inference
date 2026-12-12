#!/usr/bin/env python
"""Tune the classical CATE baselines on visible validation data.

The grid, the tuning-cohort rule, and the selection rule are pre-declared in a
grid file (``benchmarks/baseline_tuning_v2.json`` for the single sealed run, schema
``oci_baseline_tuning_v2``; ``benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json``
for the prior rounds, schema ``oci_baseline_tuning_v3``; ``oci_baseline_tuning_v1``
for the earlier one-suite grid):

* sources: a suite reads the heldout_bench validation arm (``source: "heldout"``,
  the default; designed draws only) or, in a v3 grid, a prior round's visible val
  split of tabular cohorts (``source: "tabular"``: ``--round N`` or
  ``--tabular-dir``, holding ``tabular/`` and ``tabular_oracle/``). One run tunes
  suites of one source;
* tuning cohorts: heldout, in every validation corpus the ``draws_per_corpus`` DGP
  draws with the smallest SHA-256 of ``salt:corpus_key:dgp`` (among the first
  ``scheduled_draws`` draws when set, so draws appended later never enter);
  tabular, for every val spec the ``tabular_source.draws_per_spec`` draws with the
  smallest SHA-256 of ``tabular_source.salt:spec_sha256:draw``; at every context
  size; the criterion is scored on the tuning cohorts of the grid's ``cells``
  (all cells when unset);
* suites: each featurizer of ``suites`` (v2, v3) is tuned separately on its
  ``baselines`` (all candidates' baselines when unset), and its selected
  baselines are named with the suite's ``name_suffix``; a v3 suite's own
  ``candidates`` replace the grid's for the same baseline;
* candidates: for each baseline, the product of its ``axes`` in the listed
  order (the first candidate is the setting before tuning);
* selection: the lowest equal-weight mean of ``criterion`` over the scored
  tuning cohorts (estimand ``true_ite``); an earlier candidate within
  ``tie_tolerance`` of the best wins. With ``selection_requires_splits`` (v3),
  only candidates whose every tree stage can split at every size of the
  suite's ``feasible_context_sizes`` and of its scored cohorts are eligible
  (``cate_baselines.split_feasibility``, from settings and sizes alone); every
  report lists each candidate's infeasible stages.

``run`` featurizes every tuning cohort once per suite (one task per corpus, so
a GPU featurizer encodes each corpus once), fits every candidate on the cached
matrices (resumable; one file per candidate and cohort; a cohort's causal-forest
candidates share one nuisance fit through ``predict_forest_family``), scores the frozen
predictions against the validation oracle, and writes ``report.json``,
``report.md``, and the selected settings files (``baseline_hparams_selected.json``
for a v1 grid, ``baseline_hparams_selected_<suite>.json`` for v2 and v3, a v3
suite naming the ``settings_file`` it is installed as: the grid's for a heldout suite, round N's
``<stem>_round_NN.json`` beside the grid's for a tabular suite) with ``"status":
"validation_tuned"``. For a suite that names its ``settings_file`` it also writes
``baseline_provenance_<suite>.json`` (:mod:`oci.rounds.provenance`, schema
``oci_baseline_provenance_v1``): the selected file's SHA-256, the suite and its
source, the grid's path and SHA-256, the SHA-256 of ``report.json``, and the
inputs read from the reader before any oracle (a tabular suite: the val split's
round, split, and manifest SHA-256; a heldout suite: the SHA-256 of the
validation arm's designed-draw inputs among the grid's ``scheduled_draws``),
without cohort identifiers, and prints
where to install both files (``python -m oci.rounds prereg`` verifies them). The
one-suite ``benchmarks/baseline_tuning_v1.json`` is archived: its methods file is
gone, so ``run`` refuses it.
``--reuse-from`` copies the predictions of an earlier tuning run for every
candidate whose resolved settings, featurizer entry, and cohort feature
matrices are identical, when the earlier run used the same baseline preprocessing
(``preprocessing`` in its report: ``cate_baselines.PREPROCESSING_VERSION``; reports
without it used ``context_preprocessor_v1``); ``--refit`` names baselines fitted
afresh regardless.
``holdout`` summarizes a sealed validation
``results.json`` (primary cells, true ITE) on the cohorts inside and outside the
tuning subset.

Only the validation arm and a round's val split are read; paths under a ``SEALED``
marker are refused.

Usage:
    python scripts/tune_cate_baselines.py run --out artifacts/heldout_eval/validation/baseline_tuning_two_suites \
        --jobs 14 --feature-jobs 1 --reuse-from artifacts/heldout_eval/validation/baseline_tuning_pool5000
    python scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json \
        --suites text_stream,explicit_multimodal --out artifacts/prior_rounds/baseline_tuning/heldout \
        --jobs 14 --feature-jobs 1
    python scripts/tune_cate_baselines.py run --grid benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json \
        --suites raw_x --round 1 --out artifacts/prior_rounds/baseline_tuning/raw_x --jobs 14
    python scripts/tune_cate_baselines.py holdout --results artifacts/heldout_eval/validation/pool5000_supplemented/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import multiprocessing as mp
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.evaluation.cate_metrics import (
    DEFAULT_N_BOOT,
    CohortPrediction,
    CohortTruth,
    aggregate,
    cohort_metrics,
    paired_difference,
    reference_predictions,
)
from oci.evaluation.heldout_data import CohortSpec, HeldoutInputReader
from oci.evaluation.sealed_report import PRIMARY_CELL, is_primary
from oci.evaluation.tiers import assert_not_test_tier

DEFAULT_GRID = REPO_ROOT / "benchmarks" / "baseline_tuning_v2.json"
GRID_SCHEMAS = ("oci_baseline_tuning_v1", "oci_baseline_tuning_v2", "oci_baseline_tuning_v3")
DEFAULT_INPUT_ROOT = REPO_ROOT / "artifacts" / "heldout_2026-12-09"
DEFAULT_ROUNDS_ROOT = REPO_ROOT / "artifacts" / "prior_rounds"
SOURCES = ("heldout", "tabular")
METRICS = ("cate_rmse", "het_skill", "centered_rmse", "ate_abs", "spearman")
#: ``status`` of the settings files this script selects; the sealed test tier
#: refuses any other (``oci.evaluation.sealed.TUNED_SETTINGS_STATUS``).
TUNED_STATUS = "validation_tuned"
_WORKER: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Grid and tuning subset


def load_grid(path: str | Path) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    grid = json.loads(raw)
    if grid.get("schema_version") not in GRID_SCHEMAS:
        raise SystemExit(f"{path}: unexpected schema {grid.get('schema_version')!r}")
    if grid.get("arm") != "validation":
        raise SystemExit("baseline tuning reads only the validation arm")
    v3 = grid["schema_version"] == "oci_baseline_tuning_v3"
    for name, block in (grid.get("suites") or {}).items():
        source = block.get("source", "heldout")
        if source not in SOURCES or (source != "heldout" and not v3):
            raise SystemExit(f"{path}: suite {name} has source {source!r}")
    if v3 and any(b.get("source") == "tabular" for b in grid["suites"].values()):
        if (grid.get("tabular_source") or {}).get("split") != "val":
            raise SystemExit(f"{path}: tabular suites tune only on a round's visible val split")
    return grid, hashlib.sha256(raw).hexdigest()


def grid_suites(grid: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``suite -> {"featurizer", "name_suffix", "subdir", "baselines", "source", "candidates",
    "feasible_context_sizes", "settings_file"}`` (a v1 grid has one suite at the run root)."""

    if grid["schema_version"] == "oci_baseline_tuning_v1":
        return {"baselines": {"featurizer": _featurizer_entry(grid), "name_suffix": "", "subdir": "",
                              "baselines": None, "source": "heldout", "candidates": None,
                              "feasible_context_sizes": [], "settings_file": None}}
    return {name: {"featurizer": dict(block["featurizer"]), "name_suffix": str(block.get("name_suffix", "")),
                   "subdir": name, "baselines": block.get("baselines"),
                   "source": str(block.get("source", "heldout")), "candidates": block.get("candidates"),
                   "feasible_context_sizes": [int(n) for n in block.get("feasible_context_sizes", [])],
                   "settings_file": block.get("settings_file")}
            for name, block in grid["suites"].items()}


def suite_candidates(grid: dict[str, Any], block: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The expanded candidates of the baselines a suite tunes: the grid's, a suite's own ``candidates``
    replacing the grid's of the same baseline, restricted to the suite's ``baselines`` when listed."""

    merged = dict(grid["candidates"])
    merged.update(block.get("candidates") or {})
    candidates = expand_candidates({"candidates": merged})
    wanted = block.get("baselines")
    if wanted is None:
        return candidates
    unknown = sorted(set(wanted) - set(candidates))
    if unknown:
        raise SystemExit(f"suite lists unknown baselines {unknown}")
    return {name: rows for name, rows in candidates.items() if name in wanted}


def candidate_infeasible(entry: dict[str, Any], blocks: dict[str, Any], sizes: list[int]) -> list[str]:
    """``stage:nN`` of the tree stages of one candidate that cannot split at a context size."""

    from oci.evaluation.cate_baselines import split_feasibility

    checks = split_feasibility({"learners": blocks, "baselines": [entry]}, sizes)
    return [f"{c['stage']}:n{c['n_ctx']}" for c in checks if not c["feasible"]]


def resolved_entry(entry: dict[str, Any], blocks: dict[str, Any]) -> str:
    """Canonical JSON of a candidate with its named blocks inlined (the baseline name excluded)."""

    out = {k: v for k, v in entry.items() if k != "name"}
    for key in ("nuisance_params", "final_params", "forest_params"):
        if isinstance(out.get(key), str):
            out[key] = blocks[out[key]]
    return json.dumps(out, sort_keys=True)


def _same_featurizer(a: dict[str, Any], b: dict[str, Any]) -> bool:
    def norm(entry: dict[str, Any]) -> str:
        return json.dumps({**entry, "kwargs": dict(entry.get("kwargs") or {})}, sort_keys=True)

    return norm(a) == norm(b)


def expand_candidates(grid: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """``baseline -> [{"label", "entry"}]`` in the declared order (first = setting before tuning)."""

    out: dict[str, list[dict[str, Any]]] = {}
    for name, block in grid["candidates"].items():
        base = {k: v for k, v in block.items() if k != "axes"}
        axes = block.get("axes", {})
        keys = list(axes)
        rows = []
        for values in itertools.product(*(axes[k] for k in keys)) if keys else [()]:
            entry = dict(base, name=name)
            parts = []
            for key, value in zip(keys, values):
                entry[key] = value
                if len(axes[key]) > 1:
                    parts.append(f"{key}={value}" if not isinstance(value, list) else f"{key}={value[0]}-{value[1]}")
            rows.append({"label": ",".join(parts) or "default", "entry": entry})
        out[name] = rows
    return out


def tuning_specs(specs: list[CohortSpec], grid: dict[str, Any]) -> list[CohortSpec]:
    salt = grid["salt"]
    per_corpus = int(grid["draws_per_corpus"])
    scheduled = grid.get("scheduled_draws")
    chosen: set[tuple[str, str]] = set()
    corpora = sorted({s.corpus_key for s in specs})
    for corpus in corpora:
        dgps = sorted({s.dgp for s in specs if s.corpus_key == corpus
                       and (scheduled is None or int(s.dgp.lstrip("d")) < int(scheduled))})
        if len(dgps) < per_corpus:
            raise SystemExit(f"{corpus}: {len(dgps)} draws, {per_corpus} needed")
        ranked = sorted(dgps, key=lambda d: hashlib.sha256(f"{salt}:{corpus}:{d}".encode()).hexdigest())
        chosen.update((corpus, d) for d in ranked[:per_corpus])
    return [s for s in specs if (s.corpus_key, s.dgp) in chosen]


def tabular_tuning_specs(specs: list[Any], grid: dict[str, Any]) -> list[Any]:
    """For every tabular spec, the ``tabular_source.draws_per_spec`` draws with the smallest SHA-256 of
    ``salt:spec_sha256:draw``, at every context size."""

    source = grid["tabular_source"]
    salt, per_spec = str(source["salt"]), int(source["draws_per_spec"])
    chosen: set[tuple[str, str]] = set()
    for sha in sorted({s.spec_sha256 for s in specs}):
        draws = sorted({s.draw for s in specs if s.spec_sha256 == sha})
        ranked = sorted(draws, key=lambda d: hashlib.sha256(f"{salt}:{sha}:{d}".encode()).hexdigest())
        chosen.update((sha, d) for d in ranked[:per_spec])
    return [s for s in specs if (s.spec_sha256, s.draw) in chosen]


def _safe(cohort_id: str) -> str:
    return cohort_id.replace("/", "__")


def _validation_specs(input_root: Path) -> tuple[HeldoutInputReader, list[CohortSpec]]:
    reader = HeldoutInputReader(input_root, ["validation"])
    specs = [s for s in reader.cohorts() if s.arm == "validation"]
    if not specs:
        raise SystemExit("no validation cohorts")
    return reader, specs


def _tabular_dir(args: argparse.Namespace) -> Path:
    """A round's visible val split directory (``tabular/`` and ``tabular_oracle/``)."""

    if bool(args.tabular_dir) == bool(args.round):
        raise SystemExit("tabular suites need exactly one of --round N or --tabular-dir PATH")
    if args.tabular_dir:
        return Path(args.tabular_dir)
    return Path(args.rounds_root) / f"round_{int(args.round):02d}" / "val"


def _tabular_specs(split_dir: Path, grid: dict[str, Any]) -> tuple[Any, list[Any]]:
    from oci.rounds.tabular import TabularCohortReader

    split = grid["tabular_source"]["split"]
    reader = TabularCohortReader(split_dir / "tabular")  # refuses paths under a SEALED marker
    if reader.split != split:
        raise SystemExit(f"{split_dir / 'tabular'} holds the {reader.split!r} split; tabular suites tune only on "
                         f"{split!r}")
    specs = reader.cohorts()
    if not specs:
        raise SystemExit("no tabular val cohorts")
    return reader, specs


# ---------------------------------------------------------------------------
# Featurize (once per tuning cohort)


def _featurizer_entry(grid: dict[str, Any]) -> dict[str, Any]:
    path = REPO_ROOT / grid["methods_file"]
    if not path.is_file():
        raise SystemExit(
            f"{grid['methods_file']} (the methods file of this archived one-suite oci_baseline_tuning_v1 grid) "
            f"is no longer in the repository; tune with {DEFAULT_GRID.relative_to(REPO_ROOT)}"
        )
    methods = json.loads(path.read_text(encoding="utf-8"))
    for entry in methods["methods"]:
        if entry["name"] == grid["methods_entry"]:
            return dict(entry["featurizer"])
    raise SystemExit(f"{grid['methods_file']} has no entry {grid['methods_entry']!r}")


def _featurize_init(source: str, root: str, featurizer: dict[str, Any]) -> None:
    from oci.evaluation.sealed_methods import build_featurizer

    if source == "tabular":
        from oci.rounds.tabular import TabularCohortReader

        _WORKER["reader"] = TabularCohortReader(root)
    else:
        _WORKER["reader"] = HeldoutInputReader(root, ["validation"])
    _WORKER["featurizer"] = build_featurizer(featurizer)


def _featurize_task(specs: list[CohortSpec], out_dir: str) -> int:
    """Featurize one corpus's cohorts (in order, so per-corpus encodings are computed once)."""

    for spec in specs:
        path = Path(out_dir) / f"{_safe(spec.cohort_id)}.npz"
        if path.is_file():
            continue
        inputs = _WORKER["reader"].inputs(spec)
        X_ctx, X_q, _, _ = _WORKER["featurizer"].featurize(inputs)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, X_ctx=X_ctx, X_q=X_q, t_ctx=np.asarray(inputs.t_ctx, dtype=np.float64),
                 y_ctx=np.asarray(inputs.y_ctx, dtype=np.float64), seed=np.int64(spec.seed()))
        tmp.replace(path)
    return len(specs)


def _same_features(a: Path, b: Path) -> bool:
    """Whether two cached feature files hold identical arrays (missing values compare equal)."""

    def same(u: np.ndarray, v: np.ndarray) -> bool:
        floats = u.dtype.kind == "f" and v.dtype.kind == "f"
        return u.dtype == v.dtype and np.array_equal(u, v, equal_nan=floats)

    with np.load(a) as x, np.load(b) as y:
        return all(k in y and same(x[k], y[k]) for k in ("X_ctx", "X_q", "t_ctx", "y_ctx", "seed"))


# ---------------------------------------------------------------------------
# Fit candidates on cached features


def _run_task(task: tuple) -> str:
    return _fit_forest_family_task(task) if task[0] == "forest_family" else _fit_task(task)


def _save_tuning_prediction(out: Path, pred: Mapping[str, Any]) -> None:
    arrays = {"cate": np.asarray(pred["cate"], dtype=np.float64)}
    for key in ("mu0", "mu1", "prop"):
        if pred.get(key) is not None:
            arrays[key] = np.asarray(pred[key], dtype=np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)


def _fit_forest_family_task(task: tuple) -> str:
    """All missing forest candidates of one baseline on one cohort (``predict_forest_family``)."""

    from oci.evaluation.cate_baselines import build_baselines, predict_forest_family

    _kind, _baseline, cohort_id, items, blocks, feature_path = task
    items = [item for item in items if not Path(item[2]).is_file()]
    if not items:
        return feature_path
    data = np.load(feature_path)
    forests = build_baselines({"learners": blocks, "baselines": [entry for _, entry, _ in items]})
    preds = predict_forest_family(forests, data["X_ctx"], data["t_ctx"], data["y_ctx"], data["X_q"],
                                  cohort_id=cohort_id, seed=int(data["seed"]))
    for (_, _, out_path), pred in zip(items, preds):
        _save_tuning_prediction(Path(out_path), {"cate": pred.cate, "mu0": pred.mu0, "mu1": pred.mu1,
                                                 "prop": pred.prop})
    return feature_path


def _fit_task(task: tuple[str, str, str, dict[str, Any], dict[str, Any], str, str]) -> str:
    from oci.evaluation.cate_baselines import build_baselines

    _baseline, _label, _cohort_id, entry, blocks, feature_path, out_path = task
    out = Path(out_path)
    if out.is_file():
        return out_path
    data = np.load(feature_path)
    model = build_baselines({"learners": blocks, "baselines": [entry]})[0]
    pred = model.fit(data["X_ctx"], data["t_ctx"], data["y_ctx"], seed=int(data["seed"])).predict(data["X_q"])
    _save_tuning_prediction(out, pred)
    return out_path


# ---------------------------------------------------------------------------
# Truths (validation only, after predictions exist)


def load_validation_truths(
    root: Path, specs: list[CohortSpec]
) -> tuple[dict[str, CohortTruth], dict[str, str], dict[str, str]]:
    """Truths, oracle file hashes, and each cohort's DGP cell (``primary`` when unlabelled)."""

    truths: dict[str, CohortTruth] = {}
    hashes: dict[str, str] = {}
    cells: dict[str, str] = {}
    frames: dict[str, pd.DataFrame] = {}
    dgp_cells: dict[str, str] = {}
    for spec in specs:
        if spec.arm != "validation":
            raise SystemExit(f"baseline tuning reads only the validation arm, not {spec.arm!r}")
        if spec.dgp_key not in frames:
            path = root / spec.arm / spec.generator / spec.corpus / "oracle" / f"{spec.dgp}.parquet"
            assert_not_test_tier(path)
            data = path.read_bytes()
            hashes[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
            frame = pd.read_parquet(io.BytesIO(data))
            frames[spec.dgp_key] = frame.assign(patient_id=frame["patient_id"].astype(str)).set_index("patient_id")
            meta_path = path.with_suffix(".json")
            cell = PRIMARY_CELL
            if meta_path.is_file():
                raw = meta_path.read_bytes()
                hashes[str(meta_path.relative_to(root))] = hashlib.sha256(raw).hexdigest()
                cell = json.loads(raw).get("cell") or PRIMARY_CELL
            dgp_cells[spec.dgp_key] = cell
        frame = frames[spec.dgp_key]
        cells[spec.cohort_id] = dgp_cells[spec.dgp_key]
        query = frame.loc[list(spec.query_ids)]
        context = frame.loc[list(spec.context_ids)]

        def column(name: str, rows: pd.DataFrame = query) -> np.ndarray | None:
            return rows[name].to_numpy(dtype=np.float64) if name in rows.columns else None

        truths[spec.cohort_id] = CohortTruth(
            cohort_id=spec.cohort_id,
            true_ite=query["true_ite"].to_numpy(dtype=np.float64),
            true_y0=column("true_y0"),
            true_y1=column("true_y1"),
            true_prop=column("true_prop"),
            ate_target=float(context["true_ite"].mean()),
        )
    return truths, hashes, cells


def load_tabular_val_truths(
    oracle_root: Path, specs: list[Any], reader: Any, frozen_digest: str, verified_digest: str
) -> tuple[dict[str, CohortTruth], dict[str, str], dict[str, str]]:
    """A round's val tabular truths (after the reader is closed and the predictions are frozen),
    oracle file hashes, and each cohort's cell."""

    from oci.rounds.tabular import load_tabular_truths

    for spec in specs:
        if spec.split != "val":
            raise SystemExit(f"baseline tuning reads only a round's val split, not {spec.split!r}")
    bundle = load_tabular_truths(oracle_root, specs, frozen_digest=frozen_digest, verified_digest=verified_digest,
                                 reader=reader)
    cells = {s.cohort_id: str(bundle.metadata[s.dgp_key].get("cell") or PRIMARY_CELL) for s in specs}
    return bundle.truths, dict(bundle.hashes), cells


def _predictions_digest(root: Path, paths: list[Path]) -> str:
    """SHA-256 over ``relative path:file SHA-256`` of every prediction file, in path order."""

    digest = hashlib.sha256()
    for path in sorted(paths):
        rel = path.relative_to(root).as_posix()
        digest.update(f"{rel}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def _summary(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    return {m: aggregate(records, m, n_boot=n_boot) for m in METRICS}


# ---------------------------------------------------------------------------
# Commands


def _reuse_index(reuse_dir: Path) -> dict[str, Any]:
    """An earlier tuning run's featurizer, feature directory, and ``resolved entry -> prediction dir``."""

    from oci.evaluation.cate_baselines import PREPROCESSING_VERSION

    report = json.loads((reuse_dir / "report.json").read_text(encoding="utf-8"))
    donor = report.get("preprocessing", "context_preprocessor_v1")
    if donor != PREPROCESSING_VERSION:
        raise SystemExit(f"{reuse_dir} was fitted with baseline preprocessing {donor}, not {PREPROCESSING_VERSION}; "
                         "its predictions cannot be reused")
    grid_path = Path(report["grid"])
    grid_path = grid_path if grid_path.is_absolute() else REPO_ROOT / grid_path
    grid, sha = load_grid(grid_path)
    if sha != report["grid_sha256"]:
        raise SystemExit(f"{grid_path} changed since the run in {reuse_dir}")
    suites = grid_suites(grid)
    out = {}
    for suite, block in suites.items():
        base = reuse_dir / block["subdir"] if block["subdir"] else reuse_dir
        entries = {}
        for baseline, rows in suite_candidates(grid, block).items():
            for index, row in enumerate(rows):
                entries.setdefault(resolved_entry(row["entry"], grid["blocks"]),
                                   base / "predictions" / baseline / f"c{index:02d}")
        out[suite] = {"featurizer": block["featurizer"], "features": base / "features", "entries": entries}
    return out


def cmd_run(args: argparse.Namespace) -> int:
    import shutil

    from oci.evaluation import cate_baselines

    grid, grid_sha = load_grid(args.grid)
    suites = grid_suites(grid)
    if args.suites:
        wanted = [n.strip() for n in args.suites.split(",") if n.strip()]
        unknown = sorted(set(wanted) - set(suites))
        if unknown:
            raise SystemExit(f"unknown suites {unknown}")
        suites = {k: v for k, v in suites.items() if k in wanted}
    sources = sorted({block["source"] for block in suites.values()})
    if len(sources) > 1:
        by_source = {s: ",".join(n for n, b in suites.items() if b["source"] == s) for s in sources}
        raise SystemExit("the suites read different sources; tune them in separate runs: "
                         + "; ".join(f"--suites {names} ({source})" for source, names in by_source.items()))
    source = sources[0]
    suite_rows = {suite: suite_candidates(grid, block) for suite, block in suites.items()}
    all_baselines = {name for rows in suite_rows.values() for name in rows}
    if args.only:
        wanted = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = sorted(set(wanted) - all_baselines)
        if unknown:
            raise SystemExit(f"unknown baselines {unknown}")
        suite_rows = {suite: {k: v for k, v in rows.items() if k in wanted} for suite, rows in suite_rows.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    input_root = Path(args.input_root)
    if source == "tabular":
        split_dir = _tabular_dir(args)
        reader, specs = _tabular_specs(split_dir, grid)
        subset = tabular_tuning_specs(specs, grid)
        worker_root = str(split_dir / "tabular")
    else:
        if args.round or args.tabular_dir:
            raise SystemExit("--round and --tabular-dir apply to tabular suites only")
        reader, specs = _validation_specs(input_root)
        subset = tuning_specs(specs, grid)
        worker_root = str(input_root)
    from oci.rounds import provenance
    from oci.rounds.config import RoundsError

    tuning_inputs = provenance.reader_inputs(source, reader, grid.get("scheduled_draws"))  # before it closes
    if args.limit_cohorts:
        subset = subset[: args.limit_cohorts]
    print(f"tuning cohorts: {len(subset)} of {len(specs)} {source} validation cohorts; suites: "
          f"{', '.join(suites)}; candidates per suite: "
          f"{', '.join(f'{k} {sum(len(v) for v in rows.values())}' for k, rows in suite_rows.items())}", flush=True)
    (out / "tuning_cohorts.json").write_text(json.dumps([s.cohort_id for s in subset], indent=1), encoding="utf-8")
    reuse = _reuse_index(Path(args.reuse_from)) if args.reuse_from else {}
    refit = {n.strip() for n in (args.refit or "").split(",") if n.strip()}
    if refit - all_baselines:
        raise SystemExit(f"unknown baselines in --refit: {sorted(refit - all_baselines)}")
    ctx = mp.get_context("spawn")
    blocks = grid["blocks"]
    tasks: list[tuple] = []
    forest_groups: dict[tuple[str, str, str], tuple] = {}
    reused: dict[str, int] = {}
    for suite, block in suites.items():
        base = out / block["subdir"] if block["subdir"] else out
        features = base / "features"
        features.mkdir(parents=True, exist_ok=True)
        groups: dict[str, list[CohortSpec]] = {}
        for spec in subset:
            if not (features / f"{_safe(spec.cohort_id)}.npz").is_file():
                groups.setdefault(spec.corpus_key, []).append(spec)
        if groups:
            t0 = time.time()
            jobs = max(1, min(args.feature_jobs or args.jobs, len(groups)))
            with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx, initializer=_featurize_init,
                                     initargs=(source, worker_root, block["featurizer"])) as pool:
                done = 0
                for n in pool.map(_featurize_task, list(groups.values()), [str(features)] * len(groups)):
                    done += n
                    print(f"{suite}: featurized {done}/{sum(map(len, groups.values()))} ({time.time() - t0:.0f}s)",
                          flush=True)
        donor = next((r for r in reuse.values() if _same_featurizer(r["featurizer"], block["featurizer"])), None)
        same: dict[str, bool] = {}
        reused[suite] = 0
        for baseline, rows in suite_rows[suite].items():
            for index, row in enumerate(rows):
                donor_dir = (donor["entries"].get(resolved_entry(row["entry"], blocks))
                             if donor and baseline not in refit else None)
                for spec in subset:
                    name = f"{_safe(spec.cohort_id)}.npz"
                    path = base / "predictions" / baseline / f"c{index:02d}" / name
                    if path.is_file():
                        continue
                    if donor_dir is not None and (donor_dir / name).is_file():
                        if spec.cohort_id not in same:
                            donor_features = donor["features"] / name
                            same[spec.cohort_id] = donor_features.is_file() and _same_features(
                                features / name, donor_features)
                        if same[spec.cohort_id]:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(donor_dir / name, path)
                            reused[suite] += 1
                            continue
                    if row["entry"].get("type") == "causal_forest":
                        # One task per cohort fits all of a baseline's forest candidates on shared nuisances.
                        key = (suite, baseline, spec.cohort_id)
                        if key not in forest_groups:
                            forest_groups[key] = ("forest_family", baseline, spec.cohort_id, [], blocks,
                                                  str(features / name))
                            tasks.append(forest_groups[key])
                        forest_groups[key][3].append((row["label"], row["entry"], str(path)))
                        continue
                    tasks.append((baseline, row["label"], spec.cohort_id, row["entry"], blocks,
                                  str(features / name), str(path)))
        if donor is not None:
            print(f"{suite}: reused {reused[suite]} predictions from {args.reuse_from} "
                  f"({sum(same.values())} of {len(same)} cohorts with identical features)", flush=True)
    # Interleave so slow learners (elastic-net nuisances, causal forest) spread over the workers.
    tasks.sort(key=lambda t: hashlib.sha256((t[3][0][2] if t[0] == "forest_family" else t[6]).encode()).hexdigest())
    if tasks:
        pairs = sum(len(t[3]) if t[0] == "forest_family" else 1 for t in tasks)
        print(f"fitting {pairs} candidate-cohort pairs in {len(tasks)} tasks with {args.jobs} workers "
              f"(forest candidates of a cohort share one nuisance fit)", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool:
            for done, _ in enumerate(pool.map(_run_task, tasks, chunksize=1), start=1):
                if done % 250 == 0 or done == len(tasks):
                    rate = done / max(time.time() - t0, 1e-9)
                    print(f"fitted {done}/{len(tasks)} ({rate * 60:.1f}/min, "
                          f"{(len(tasks) - done) / max(rate, 1e-9) / 60:.0f} min left)", flush=True)

    predictions_sha256 = None
    if source == "tabular":
        prediction_files = [out / suites[suite]["subdir"] / "predictions" / baseline / f"c{index:02d}"
                            / f"{_safe(spec.cohort_id)}.npz"
                            for suite, rows_by in suite_rows.items() for baseline, rows in rows_by.items()
                            for index in range(len(rows)) for spec in subset]
        predictions_sha256 = _predictions_digest(out, prediction_files)
        reader.freeze()
        truths, oracle_hashes, cells = load_tabular_val_truths(
            split_dir / "tabular_oracle", subset, reader, predictions_sha256,
            _predictions_digest(out, prediction_files))
    else:
        reader.freeze()
        truths, oracle_hashes, cells = load_validation_truths(input_root, subset)
    keep_cells = grid.get("cells")
    scored = [s for s in subset if keep_cells is None or cells[s.cohort_id] in keep_cells]
    require_splits = bool(grid.get("selection_requires_splits"))
    report: dict[str, Any] = {
        "schema_version": "oci_baseline_tuning_report_v2",
        "preprocessing": cate_baselines.PREPROCESSING_VERSION,
        "grid_sha256": grid_sha,
        "grid": str(Path(args.grid).resolve().relative_to(REPO_ROOT)) if Path(args.grid).resolve().is_relative_to(REPO_ROOT) else str(args.grid),
        "source": source,
        "tabular_dir": str(split_dir) if source == "tabular" else None,
        "predictions_sha256": predictions_sha256,
        "selection_requires_splits": require_splits,
        "manifest_sha256": reader.manifest_sha256(),
        "tuning_inputs": tuning_inputs,
        "oracle_sha256": hashlib.sha256(json.dumps(oracle_hashes, sort_keys=True).encode()).hexdigest(),
        "tuning_cohorts": [s.cohort_id for s in subset],
        "scored_cohorts": [s.cohort_id for s in scored],
        "cells": keep_cells,
        "criterion": grid["criterion"],
        "reused_from": args.reuse_from,
        "refit": sorted(refit),
        "reused_predictions": reused,
        "suites": {},
    }
    reference_records = []
    for spec in scored:
        for ref in reference_predictions(truths[spec.cohort_id], corpus_id=spec.cluster_key, dgp_id=spec.dgp_key):
            reference_records.append(cohort_metrics(ref, truths[spec.cohort_id]))
    report["references"] = {
        name: _summary([r for r in reference_records if r["method"] == name], args.n_boot)
        for name in sorted({r["method"] for r in reference_records})
    }
    crit = grid["criterion"]
    selected: dict[str, list[dict[str, Any]]] = {}
    for suite, block in suites.items():
        base = out / block["subdir"] if block["subdir"] else out
        sizes = sorted(set(block["feasible_context_sizes"]) | {int(s.n_ctx) for s in scored})
        suite_report: dict[str, Any] = {"featurizer": block["featurizer"], "name_suffix": block["name_suffix"],
                                        "settings_file": block["settings_file"], "feasibility_sizes": sizes,
                                        "baselines": {}}
        selected[suite] = []
        for baseline, rows in suite_rows[suite].items():
            results = []
            for index, row in enumerate(rows):
                records = []
                for spec in scored:
                    data = np.load(base / "predictions" / baseline / f"c{index:02d}" / f"{_safe(spec.cohort_id)}.npz")
                    pred = CohortPrediction(
                        cohort_id=spec.cohort_id, method=f"{baseline}:{index:02d}", cate=data["cate"],
                        corpus_id=spec.cluster_key, dgp_id=spec.dgp_key,
                        mu0=data.get("mu0"),
                        mu1=data.get("mu1"),
                        prop=data.get("prop"),
                    )
                    records.append(cohort_metrics(pred, truths[spec.cohort_id]))
                infeasible = candidate_infeasible(row["entry"], blocks, sizes)
                results.append({"index": index, "label": row["label"], "entry": row["entry"],
                                "infeasible_splits": infeasible, "eligible": not (require_splits and infeasible),
                                "summary": _summary(records, args.n_boot), "records": records})
            eligible = [r for r in results if r["eligible"]]
            if not eligible:
                raise SystemExit(f"{suite}: no candidate of {baseline} can split at every context size {sizes}")
            best_value = min(r["summary"][crit]["mean"] for r in eligible)
            chosen = next(r for r in eligible
                          if r["summary"][crit]["mean"] <= best_value + float(grid["tie_tolerance"]))
            diff = None
            if chosen["index"] != 0:
                pooled = ([dict(r, method="chosen") for r in chosen["records"]]
                          + [dict(r, method="before") for r in results[0]["records"]])
                diff = paired_difference(pooled, "chosen", "before", crit, n_boot=args.n_boot)
            name = baseline + block["name_suffix"]
            suite_report["baselines"][name] = {
                "selected_index": chosen["index"],
                "selected_label": chosen["label"],
                "selected_entry": dict(chosen["entry"], name=name),
                "selected_minus_before": diff,
                "candidates": [{k: v for k, v in r.items() if k != "records"} for r in results],
            }
            selected[suite].append(dict(chosen["entry"], name=name))
            print(f"{suite:12s} {name:30s} -> c{chosen['index']:02d} {chosen['label']} "
                  f"{crit} {chosen['summary'][crit]['mean']:.4f} (before {results[0]['summary'][crit]['mean']:.4f})",
                  flush=True)
        report["suites"][suite] = suite_report

    report_bytes = json.dumps(report, indent=1, sort_keys=True).encode("utf-8")
    (out / "report.json").write_bytes(report_bytes)
    (out / "report.md").write_text(_report_markdown(report), encoding="utf-8")
    installs: list[tuple[Path, str]] = []
    if not args.only and not args.limit_cohorts:
        for suite, entries in selected.items():
            name = ("baseline_hparams_selected.json" if grid["schema_version"] == "oci_baseline_tuning_v1"
                    else f"baseline_hparams_selected_{suite}.json")
            target = suites[suite].get("settings_file")
            problem = prov_target = None
            if target:
                try:  # a tabular suite installs round N's own file and record
                    target = provenance.suite_settings_file(target, source, tuning_inputs.get("round"))
                    prov_target = provenance.installed_relpath(suite, source, tuning_inputs.get("round"))
                except RoundsError as exc:  # a tabular split whose manifest names no round
                    problem = exc
            data = (json.dumps(_selected_spec(grid, entries, grid_sha, report["grid"], suite,
                                              settings_file=target), indent=2) + "\n").encode("utf-8")
            (out / name).write_bytes(data)
            if not target:
                continue
            record = provenance.build_record(
                suite=suite, source=source, settings_file=target, settings_bytes=data, grid=report["grid"],
                grid_sha256=grid_sha, report_sha256=hashlib.sha256(report_bytes).hexdigest(),
                preprocessing=cate_baselines.PREPROCESSING_VERSION, inputs=tuning_inputs)
            prov = out / provenance.selected_name(suite)
            prov.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
            if problem is not None:
                print(f"note: {problem}; {out / name} and {prov} have no install path", flush=True)
                continue
            installs += [(out / name, target), (prov, prov_target)]
    print(f"wrote {out / 'report.md'}", flush=True)
    if installs:
        print("install (after review; prereg verifies the provenance records):", flush=True)
        for path, target in installs:
            print(f"  cp {path} {target}", flush=True)
    return 0


def _selected_spec(grid: dict[str, Any], entries: list[dict[str, Any]], grid_sha: str, grid_path: str,
                   suite: str, *, settings_file: str | None = None) -> dict[str, Any]:
    """The selected settings file; ``settings_file``: where it is installed (default: the suite's)."""

    used: dict[str, Any] = {}
    baselines = []
    for entry in entries:
        entry = dict(entry)
        for key in ("nuisance_params", "final_params", "forest_params"):
            if isinstance(entry.get(key), str):
                used[entry[key]] = grid["blocks"][entry[key]]
        baselines.append(entry)
    block = grid_suites(grid)[suite]
    featurizer = block["featurizer"]["factory"]
    settings_file = settings_file or block.get("settings_file")
    target = f" Installed as {settings_file}." if settings_file else ""
    return {
        "schema_version": "oci_cate_baselines_v1",
        "status": TUNED_STATUS,
        "rule": "Classical CATE baselines for foundation-model evaluations. Change only on the validation tier; "
                "the SHA-256 of this file is recorded with every validation and sealed result. Selected by "
                f"scripts/tune_cate_baselines.py from {grid_path} (SHA-256 {grid_sha}), suite {suite} "
                f"(featurizer {featurizer}, source {block['source']}).{target}",
        "learners": dict(sorted(used.items())),
        "baselines": baselines,
    }


def _fmt(agg: dict[str, Any] | None) -> str:
    if not agg or agg.get("mean") is None:
        return "-"
    if agg.get("ci_low") is None:
        return f"{agg['mean']:.4f}"
    return f"{agg['mean']:.4f} [{agg['ci_low']:.4f}, {agg['ci_high']:.4f}]"


def _report_markdown(report: dict[str, Any]) -> str:
    scored = report.get("scored_cohorts", report["tuning_cohorts"])
    lines = [f"# Baseline tuning on validation ({len(scored)} scored of {len(report['tuning_cohorts'])} "
             "tuning cohorts)", "",
             f"Grid `{report['grid']}` (SHA-256 `{report['grid_sha256']}`); criterion `{report['criterion']}` "
             f"(lower is better); cells {report.get('cells') or 'all'}.", ""]
    if report.get("reused_from"):
        lines += [f"Predictions reused from `{report['reused_from']}` (identical settings, featurizer, and "
                  f"features): {report['reused_predictions']}.", ""]
    lines += ["## References", "", "| Reference | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
    for name, summ in report["references"].items():
        lines.append(f"| {name} | " + " | ".join(_fmt(summ[m]) for m in METRICS) + " |")
    suites = report.get("suites") or {"baselines": {"baselines": report["baselines"]}}
    for suite, block in suites.items():
        for baseline, entry in block["baselines"].items():
            lines += ["", f"## {baseline} ({suite})", "", "| # | Candidate | " + " | ".join(METRICS) + " |",
                      "|---:|---|" + "---:|" * len(METRICS)]
            for cand in entry["candidates"]:
                mark = " **(selected)**" if cand["index"] == entry["selected_index"] else ""
                if cand.get("infeasible_splits"):
                    mark += f" (cannot split: {', '.join(cand['infeasible_splits'])})"
                lines.append(f"| {cand['index']} | {cand['label']}{mark} | "
                             + " | ".join(_fmt(cand["summary"][m]) for m in METRICS) + " |")
            if entry["selected_minus_before"]:
                lines += ["", f"Selected minus before ({report['criterion']}): {_fmt(entry['selected_minus_before'])}"]
    return "\n".join(lines) + "\n"


def cmd_holdout(args: argparse.Namespace) -> int:
    grid, _ = load_grid(args.grid)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if results.get("tier") != "validation":
        raise SystemExit("holdout summaries are for validation results only")
    _, specs = _validation_specs(Path(args.input_root))
    tuning = {s.cohort_id for s in tuning_specs(specs, grid)}
    records = [r for r in results["records"] if is_primary(r)]
    methods = sorted({r["method"] for r in records})
    lines = []
    for title, keep in (("Primary-cell validation cohorts outside the tuning subset", lambda c: c not in tuning),
                        ("Primary-cell tuning cohorts", lambda c: c in tuning),
                        ("All primary-cell validation cohorts", lambda c: True)):
        subset = [r for r in records if keep(r["cohort_id"])]
        lines += [f"## {title} ({len({r['cohort_id'] for r in subset})} cohorts)", "",
                  "| Method | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
        for method in methods:
            rows = [r for r in subset if r["method"] == method]
            lines.append(f"| {method} | " + " | ".join(_fmt(aggregate(rows, m, n_boot=args.n_boot)) for m in METRICS) + " |")
        lines.append("")
    text = "\n".join(lines)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="featurize, fit every candidate, score, select")
    run.add_argument("--out", required=True)
    run.add_argument("--grid", default=str(DEFAULT_GRID))
    run.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT), help="heldout_bench export (heldout suites)")
    run.add_argument("--round", type=int, default=0,
                     help="tabular suites: the round whose visible val split is read (ROUNDS_ROOT/round_NN/val)")
    run.add_argument("--rounds-root", default=str(DEFAULT_ROUNDS_ROOT))
    run.add_argument("--tabular-dir", default=None,
                     help="tabular suites: a val split directory holding tabular/ and tabular_oracle/")
    run.add_argument("--jobs", type=int, default=4, help="fitting workers")
    run.add_argument("--feature-jobs", type=int, default=0,
                     help="featurizing workers, one corpus each (default --jobs; 1 for a GPU featurizer)")
    run.add_argument("--suites", default=None, help="comma-separated suites (default: all of the grid's)")
    run.add_argument("--reuse-from", default=None,
                     help="earlier tuning run whose identical candidate predictions are copied")
    run.add_argument("--refit", default=None,
                     help="comma-separated baselines fitted afresh even when --reuse-from holds their predictions")
    run.add_argument("--only", default=None, help="comma-separated baselines (no settings file is written)")
    run.add_argument("--limit-cohorts", type=int, default=0, help="timing runs only (no settings file is written)")
    run.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    hold = sub.add_parser("holdout", help="summarize validation results inside and outside the tuning subset")
    hold.add_argument("--results", required=True)
    hold.add_argument("--grid", default=str(DEFAULT_GRID))
    hold.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    hold.add_argument("--out", default=None)
    hold.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args) if args.command == "run" else cmd_holdout(args)


if __name__ == "__main__":
    raise SystemExit(main())
