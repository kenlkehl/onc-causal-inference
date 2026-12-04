#!/usr/bin/env python
"""Tune the classical CATE baselines on the heldout_bench validation arm.

The grid, the tuning-cohort rule, and the selection rule are pre-declared in
``benchmarks/baseline_tuning_v1.json``:

* tuning cohorts: in every validation corpus, the ``draws_per_corpus`` DGP draws
  with the smallest SHA-256 of ``salt:corpus_key:dgp``, at every context size;
* candidates: for each baseline, the product of its ``axes`` in the listed
  order (the first candidate is the setting before tuning);
* selection: the lowest equal-weight mean of ``criterion`` over the tuning
  cohorts (estimand ``true_ite``); an earlier candidate within
  ``tie_tolerance`` of the best wins.

``run`` featurizes every tuning cohort once with the methods file's baseline
featurizer, fits every candidate on the cached matrices (resumable; one file
per candidate and cohort), scores the frozen predictions against the
validation oracle, and writes ``report.json``, ``report.md``, and
``baseline_hparams_selected.json`` (the settings file with the selected
candidates). ``holdout`` summarizes a sealed validation ``results.json`` on the
cohorts inside and outside the tuning subset.

Only the validation arm is read; paths under a ``SEALED`` marker are refused.

Usage:
    python scripts/tune_cate_baselines.py run --out artifacts/heldout_eval/validation/baseline_tuning_v1 --jobs 10
    python scripts/tune_cate_baselines.py holdout --results artifacts/heldout_eval/validation/v2/results.json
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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.evaluation.cate_metrics import (
    CohortPrediction,
    CohortTruth,
    aggregate,
    cohort_metrics,
    paired_difference,
    reference_predictions,
)
from oci.evaluation.heldout_data import CohortSpec, HeldoutInputReader
from oci.evaluation.tiers import assert_not_test_tier

DEFAULT_GRID = REPO_ROOT / "benchmarks" / "baseline_tuning_v1.json"
DEFAULT_INPUT_ROOT = REPO_ROOT / "artifacts" / "heldout_v1"
METRICS = ("cate_rmse", "het_skill", "centered_rmse", "ate_abs", "spearman")
_WORKER: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Grid and tuning subset


def load_grid(path: str | Path) -> tuple[dict[str, Any], str]:
    raw = Path(path).read_bytes()
    grid = json.loads(raw)
    if grid.get("schema_version") != "oci_baseline_tuning_v1":
        raise SystemExit(f"{path}: unexpected schema {grid.get('schema_version')!r}")
    if grid.get("arm") != "validation":
        raise SystemExit("baseline tuning reads only the validation arm")
    return grid, hashlib.sha256(raw).hexdigest()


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
    chosen: set[tuple[str, str]] = set()
    corpora = sorted({s.corpus_key for s in specs})
    for corpus in corpora:
        dgps = sorted({s.dgp for s in specs if s.corpus_key == corpus})
        if len(dgps) < per_corpus:
            raise SystemExit(f"{corpus}: {len(dgps)} draws, {per_corpus} needed")
        ranked = sorted(dgps, key=lambda d: hashlib.sha256(f"{salt}:{corpus}:{d}".encode()).hexdigest())
        chosen.update((corpus, d) for d in ranked[:per_corpus])
    return [s for s in specs if (s.corpus_key, s.dgp) in chosen]


def _safe(cohort_id: str) -> str:
    return cohort_id.replace("/", "__")


def _validation_specs(input_root: Path) -> tuple[HeldoutInputReader, list[CohortSpec]]:
    reader = HeldoutInputReader(input_root, ["validation"])
    specs = [s for s in reader.cohorts() if s.arm == "validation"]
    if not specs:
        raise SystemExit("no validation cohorts")
    return reader, specs


# ---------------------------------------------------------------------------
# Featurize (once per tuning cohort)


def _featurizer_entry(grid: dict[str, Any]) -> dict[str, Any]:
    methods = json.loads((REPO_ROOT / grid["methods_file"]).read_text(encoding="utf-8"))
    for entry in methods["methods"]:
        if entry["name"] == grid["methods_entry"]:
            return dict(entry["featurizer"])
    raise SystemExit(f"{grid['methods_file']} has no entry {grid['methods_entry']!r}")


def _featurize_init(root: str, featurizer: dict[str, Any]) -> None:
    from oci.evaluation.sealed_methods import build_featurizer

    _WORKER["reader"] = HeldoutInputReader(root, ["validation"])
    _WORKER["featurizer"] = build_featurizer(featurizer)


def _featurize_task(spec: CohortSpec, out_dir: str) -> str:
    path = Path(out_dir) / f"{_safe(spec.cohort_id)}.npz"
    if path.is_file():
        return spec.cohort_id
    inputs = _WORKER["reader"].inputs(spec)
    X_ctx, X_q, _, _ = _WORKER["featurizer"].featurize(inputs)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, X_ctx=X_ctx, X_q=X_q, t_ctx=np.asarray(inputs.t_ctx, dtype=np.float64),
             y_ctx=np.asarray(inputs.y_ctx, dtype=np.float64), seed=np.int64(spec.seed()))
    tmp.replace(path)
    return spec.cohort_id


# ---------------------------------------------------------------------------
# Fit candidates on cached features


def _fit_task(task: tuple[str, str, str, dict[str, Any], dict[str, Any], str, str]) -> str:
    from oci.evaluation.cate_baselines import build_baselines

    _baseline, _label, _cohort_id, entry, blocks, feature_path, out_path = task
    out = Path(out_path)
    if out.is_file():
        return out_path
    data = np.load(feature_path)
    model = build_baselines({"learners": blocks, "baselines": [entry]})[0]
    pred = model.fit(data["X_ctx"], data["t_ctx"], data["y_ctx"], seed=int(data["seed"])).predict(data["X_q"])
    arrays = {"cate": np.asarray(pred["cate"], dtype=np.float64)}
    for key in ("mu0", "mu1", "prop"):
        if pred.get(key) is not None:
            arrays[key] = np.asarray(pred[key], dtype=np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    return out_path


# ---------------------------------------------------------------------------
# Truths (validation only, after predictions exist)


def load_validation_truths(root: Path, specs: list[CohortSpec]) -> tuple[dict[str, CohortTruth], dict[str, str]]:
    truths: dict[str, CohortTruth] = {}
    hashes: dict[str, str] = {}
    frames: dict[str, pd.DataFrame] = {}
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
        frame = frames[spec.dgp_key]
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
    return truths, hashes


def _summary(records: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    return {m: aggregate(records, m, n_boot=n_boot) for m in METRICS}


# ---------------------------------------------------------------------------
# Commands


def cmd_run(args: argparse.Namespace) -> int:
    grid, grid_sha = load_grid(args.grid)
    candidates = expand_candidates(grid)
    if args.only:
        wanted = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = sorted(set(wanted) - set(candidates))
        if unknown:
            raise SystemExit(f"unknown baselines {unknown}")
        candidates = {k: v for k, v in candidates.items() if k in wanted}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    input_root = Path(args.input_root)
    reader, specs = _validation_specs(input_root)
    subset = tuning_specs(specs, grid)
    if args.limit_cohorts:
        subset = subset[: args.limit_cohorts]
    print(f"tuning cohorts: {len(subset)} of {len(specs)} validation cohorts; "
          f"candidates: {sum(len(v) for v in candidates.values())}", flush=True)
    (out / "tuning_cohorts.json").write_text(json.dumps([s.cohort_id for s in subset], indent=1), encoding="utf-8")

    features = out / "features"
    features.mkdir(exist_ok=True)
    featurizer = _featurizer_entry(grid)
    ctx = mp.get_context("spawn")
    todo = [s for s in subset if not (features / f"{_safe(s.cohort_id)}.npz").is_file()]
    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx, initializer=_featurize_init,
                                 initargs=(str(input_root), featurizer)) as pool:
            for done, _ in enumerate(pool.map(_featurize_task, todo, [str(features)] * len(todo)), start=1):
                if done % 50 == 0 or done == len(todo):
                    print(f"featurized {done}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)

    blocks = grid["blocks"]
    tasks = []
    for baseline, rows in candidates.items():
        for index, row in enumerate(rows):
            for spec in subset:
                path = out / "predictions" / baseline / f"c{index:02d}" / f"{_safe(spec.cohort_id)}.npz"
                if path.is_file():
                    continue
                tasks.append((baseline, row["label"], spec.cohort_id, row["entry"], blocks,
                              str(features / f"{_safe(spec.cohort_id)}.npz"), str(path)))
    # Interleave so slow learners (causal forest, gradient boosting) spread over the workers.
    tasks.sort(key=lambda t: hashlib.sha256(t[6].encode()).hexdigest())
    if tasks:
        print(f"fitting {len(tasks)} candidate-cohort pairs with {args.jobs} workers", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=ctx) as pool:
            for done, _ in enumerate(pool.map(_fit_task, tasks, chunksize=1), start=1):
                if done % 250 == 0 or done == len(tasks):
                    rate = done / max(time.time() - t0, 1e-9)
                    print(f"fitted {done}/{len(tasks)} ({rate * 60:.1f}/min, "
                          f"{(len(tasks) - done) / max(rate, 1e-9) / 60:.0f} min left)", flush=True)

    reader.freeze()
    truths, oracle_hashes = load_validation_truths(input_root, subset)
    report: dict[str, Any] = {
        "schema_version": "oci_baseline_tuning_report_v1",
        "grid_sha256": grid_sha,
        "grid": str(Path(args.grid).resolve().relative_to(REPO_ROOT)) if Path(args.grid).resolve().is_relative_to(REPO_ROOT) else str(args.grid),
        "manifest_sha256": reader.manifest_sha256(),
        "oracle_sha256": hashlib.sha256(json.dumps(oracle_hashes, sort_keys=True).encode()).hexdigest(),
        "tuning_cohorts": [s.cohort_id for s in subset],
        "criterion": grid["criterion"],
        "baselines": {},
    }
    reference_records = []
    for spec in subset:
        for ref in reference_predictions(truths[spec.cohort_id], corpus_id=spec.corpus_key, dgp_id=spec.dgp_key):
            reference_records.append(cohort_metrics(ref, truths[spec.cohort_id]))
    report["references"] = {
        name: _summary([r for r in reference_records if r["method"] == name], args.n_boot)
        for name in sorted({r["method"] for r in reference_records})
    }
    selected_entries = []
    for baseline, rows in candidates.items():
        results = []
        for index, row in enumerate(rows):
            records = []
            for spec in subset:
                data = np.load(out / "predictions" / baseline / f"c{index:02d}" / f"{_safe(spec.cohort_id)}.npz")
                pred = CohortPrediction(
                    cohort_id=spec.cohort_id, method=f"{baseline}:{index:02d}", cate=data["cate"],
                    corpus_id=spec.corpus_key, dgp_id=spec.dgp_key,
                    mu0=data.get("mu0"),
                    mu1=data.get("mu1"),
                    prop=data.get("prop"),
                )
                records.append(cohort_metrics(pred, truths[spec.cohort_id]))
            summary = _summary(records, args.n_boot)
            results.append({"index": index, "label": row["label"], "entry": row["entry"], "summary": summary,
                            "records": records})
        crit = grid["criterion"]
        best_value = min(r["summary"][crit]["mean"] for r in results)
        chosen = next(r for r in results if r["summary"][crit]["mean"] <= best_value + float(grid["tie_tolerance"]))
        base_records = results[0]["records"]
        diff = None
        if chosen["index"] != 0:
            pooled = [dict(r, method="chosen") for r in chosen["records"]] + [dict(r, method="before") for r in base_records]
            diff = paired_difference(pooled, "chosen", "before", crit, n_boot=args.n_boot)
        report["baselines"][baseline] = {
            "selected_index": chosen["index"],
            "selected_label": chosen["label"],
            "selected_entry": chosen["entry"],
            "selected_minus_before": diff,
            "candidates": [{k: v for k, v in r.items() if k != "records"} for r in results],
        }
        selected_entries.append(chosen["entry"])
        print(f"{baseline:20s} -> c{chosen['index']:02d} {chosen['label']} "
              f"{crit} {chosen['summary'][crit]['mean']:.4f} (before {results[0]['summary'][crit]['mean']:.4f})",
              flush=True)

    (out / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True), encoding="utf-8")
    (out / "report.md").write_text(_report_markdown(report), encoding="utf-8")
    if not args.only and not args.limit_cohorts:
        (out / "baseline_hparams_selected.json").write_text(
            json.dumps(_selected_spec(grid, selected_entries, grid_sha), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / 'report.md'}", flush=True)
    return 0


def _selected_spec(grid: dict[str, Any], entries: list[dict[str, Any]], grid_sha: str) -> dict[str, Any]:
    used: dict[str, Any] = {}
    baselines = []
    for entry in entries:
        entry = dict(entry)
        for key in ("nuisance_params", "final_params", "forest_params"):
            if isinstance(entry.get(key), str):
                used[entry[key]] = grid["blocks"][entry[key]]
        baselines.append(entry)
    return {
        "schema_version": "oci_cate_baselines_v1",
        "rule": "Classical CATE baselines for foundation-model evaluations. Change only on the validation tier; "
                "the SHA-256 of this file is recorded with every validation and sealed result. Selected by "
                f"scripts/tune_cate_baselines.py from benchmarks/baseline_tuning_v1.json (SHA-256 {grid_sha}).",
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
    lines = [f"# Baseline tuning on validation ({len(report['tuning_cohorts'])} tuning cohorts)", "",
             f"Grid SHA-256 `{report['grid_sha256']}`; criterion `{report['criterion']}` (lower is better).", ""]
    lines += ["## References", "", "| Reference | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
    for name, summ in report["references"].items():
        lines.append(f"| {name} | " + " | ".join(_fmt(summ[m]) for m in METRICS) + " |")
    for baseline, block in report["baselines"].items():
        lines += ["", f"## {baseline}", "", "| # | Candidate | " + " | ".join(METRICS) + " |",
                  "|---:|---|" + "---:|" * len(METRICS)]
        for cand in block["candidates"]:
            mark = " **(selected)**" if cand["index"] == block["selected_index"] else ""
            lines.append(f"| {cand['index']} | {cand['label']}{mark} | "
                         + " | ".join(_fmt(cand["summary"][m]) for m in METRICS) + " |")
        if block["selected_minus_before"]:
            d = block["selected_minus_before"]
            lines += ["", f"Selected minus before ({report['criterion']}): {_fmt(d)}"]
    return "\n".join(lines) + "\n"


def cmd_holdout(args: argparse.Namespace) -> int:
    grid, _ = load_grid(args.grid)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if results.get("tier") != "validation":
        raise SystemExit("holdout summaries are for validation results only")
    _, specs = _validation_specs(Path(args.input_root))
    tuning = {s.cohort_id for s in tuning_specs(specs, grid)}
    records = [r for r in results["records"] if r.get("estimand", "true_ite") == "true_ite"]
    methods = sorted({r["method"] for r in records})
    lines = []
    for title, keep in (("Validation cohorts outside the tuning subset", lambda c: c not in tuning),
                        ("Tuning cohorts", lambda c: c in tuning),
                        ("All validation cohorts", lambda c: True)):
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
    run.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    run.add_argument("--jobs", type=int, default=4)
    run.add_argument("--only", default=None, help="comma-separated baselines (no settings file is written)")
    run.add_argument("--limit-cohorts", type=int, default=0, help="timing runs only (no settings file is written)")
    run.add_argument("--n-boot", type=int, default=1000)
    hold = sub.add_parser("holdout", help="summarize validation results inside and outside the tuning subset")
    hold.add_argument("--results", required=True)
    hold.add_argument("--grid", default=str(DEFAULT_GRID))
    hold.add_argument("--input-root", default=str(DEFAULT_INPUT_ROOT))
    hold.add_argument("--out", default=None)
    hold.add_argument("--n-boot", type=int, default=2000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return cmd_run(args) if args.command == "run" else cmd_holdout(args)


if __name__ == "__main__":
    raise SystemExit(main())
