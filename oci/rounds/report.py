"""Endpoints and reports of the prior rounds (on :mod:`oci.evaluation.cate_metrics`).

Records are the sealed evaluator's per-cohort records (true ITE, primary cells). The
bootstrap cluster is the spec hash for tabular cohorts and the parent world for
heldout_bench cohorts (``corpus_id``). Each record is annotated with its ``source``
(``tabular`` or ``heldout``), ``tag``, ``dl_bucket``, and ``p_bucket`` (tabular: from the
oracle metadata; heldout program draws: from the accepted-submission index; designed
heldout draws: ``standard``).

Endpoints of a round, on its test split (Holm-adjusted together within the round):

* ``E1:{model}``: ``pooled_het_skill`` of each round-N model on its source, against 0;
* ``E2:{model}``: paired ``pooled_het_skill`` of the model minus the source's causal
  forest (``causal_forest_raw_x`` for tabular cohorts, ``causal_forest_explicit`` for
  heldout cohorts);
* ``G1:{model_N}-{model_N-1}``: paired ``pooled_het_skill`` difference (progress);
* ``G2:{model_N}-{model_N-1}``: paired per-cohort ``cate_rmse`` difference.

Every endpoint and group aggregate (secondary cells and equity strata included) carries two
intervals. The program-level interval is
primary (:data:`PRIMARY_INTERVAL`, recorded in each summary and in Part B): it resamples
programs, then the patient worlds within each (``program_ci_low``, ``program_ci_high``,
``program_p_value``, and ``program_p_holm``, Holm-adjusted together within the round;
counts ``programs``, the record programs and tabular specs, and ``program_clusters``); a
heldout program draw's cohorts on every
patient world count as one program (:func:`oci.evaluation.cate_metrics._program_cluster_index`,
keyed by ``dgp_program_sha256``), while tabular specs and designed draws keep their
clusters. The two-stage cluster bootstrap (``ci_low``, ``ci_high``, ``p_value``, and
``p_holm``, its own Holm family) is secondary: it is conditional on the split's programs.
An interval or p-value of fewer than two top-level clusters (programs for the program-level
fields) is ``None`` (rendered ``—``) and stays out of the Holm adjustment. On the reserve, the
reserve's record programs and the designed draws share the ``test_shift`` patient worlds; the
nested index treats them as independent top-level clusters, an approximation to the crossed
programs-by-worlds design.

Secondary breakdowns (``groups``) per source by tag, DL bucket, P bucket, and context-size
bucket (exact through 800 and upper-inclusive above it, so
``n:5000`` holds 2,001 through 5,000 rows. Held-out corpora differ in size and their
whole-pool cohorts fall between the grid sizes), and, where a source has more than one value, by generator (``gen:``), heldout_bench
arm (``arm:``), and draw source (``draw:``: ``program`` or ``designed``), plus the designed
draws' mechanism families (``mech:``, as in :mod:`oci.evaluation.sealed_report`).
Secondary cells (``cell:``) and the SES-barrier equity strata (``equity:``) are summarized
on their own, never pooled with primary cells. The in-prior versus held-out gap compares a
model's last training-time binary CATE RMSE (its run's ``metrics.jsonl``) with its
held-out binary CATE RMSE at exactly the evaluation context size
(``eval_context_size`` in its ``train_args.json``). Both sides use the square root of
the mean cohort MSE. The gap requires binary results on both sides.
Designer and challenger feedback (:func:`feedback_markdown`) holds only the
source, tag, DL-bucket, P-bucket, and context-size aggregates, never spec contents, hashes,
or cohort identifiers.

Paired differences (``paired_differences``, val and test splits only, never the reserve;
exploratory, outside the endpoints and their Holm families): in the source group and each
of its tag, DL-bucket, P-bucket, and context-size groups, on the group's shared cohorts,

* ``forest_rmse:{model}-{comparator}``: each round-N model's per-cohort ``cate_rmse`` minus
  the source's comparator forest's (positive favors the forest);
* ``G1:{model_N}-{model_N-1}`` and ``G2:{model_N}-{model_N-1}``: the endpoints' paired
  ``pooled_het_skill`` and ``cate_rmse`` differences (positive G1 and negative G2 favor the
  current model; none in round 1, which has no previous checkpoint).

Each carries the program-level fields (``programs``, ``program_clusters``,
``program_ci_low``, ``program_ci_high``) from the same nested bootstrap as the endpoints,
``independent_programs`` (``program_clusters``: a tabular spec or a record program counts
once, whatever its draws, worlds, and context sizes), and ``too_small`` (fewer than
:data:`MIN_FEEDBACK_PROGRAMS`). The designer's feedback labels the unsealed test section as
the input to the library update rule and the val section as visible validation, excluded
from it. :func:`feedback_json` exports the test section's paired differences alone as typed
JSON (``oci_prior_feedback_v1``, checked by :func:`validate_feedback`), the input of
``library optimize`` (:mod:`oci.rounds.optimizer`).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from oci.evaluation.cate_metrics import (
    DEFAULT_N_BOOT,
    PRIMARY_METRICS,
    PROGRAM_KEY,
    aggregate_pooled_skill,
    holm_adjust,
    paired_difference,
    paired_pooled_skill_difference,
    summarize,
    to_markdown,
)
from oci.evaluation.sealed_report import EQUITY_ESTIMANDS, mechanism_family

SOURCES = ("tabular", "heldout")
#: The interval of every endpoint's primary inference (its interval, p-value, and Holm
#: adjustment): ``program_level`` (the ``program_*`` fields). The cluster-bootstrap fields are
#: secondary, conditional on the split's programs. Part B records it (``primary_interval``).
PRIMARY_INTERVAL = "program_level"
#: Metrics of the breakdown groups (the per-source overall group has every metric).
GROUP_METRICS = ("pooled_het_skill", "het_skill", "centered_rmse", "cate_rmse", "ate_abs", "spearman")
FEEDBACK_METRICS = ("pooled_het_skill", "cate_rmse", "ate_abs", "spearman")
STANDARD = "standard"
#: Breakdown fields of primary-cell records: (record field, group prefix, only with 2+ values).
SLICES = (("tag", "tag", False), ("dl_bucket", "dl", False), ("p_bucket", "p", False), ("n_bucket", "n", False),
          ("generator", "gen", True), ("arm", "arm", True), ("draw", "draw", True),
          ("mechanism_family", "mech", False))
#: Upper edges of the context-size buckets (``n:`` groups): the rounds' tabular grid and the
#: heldout_bench grid, up to the largest corpus pool.
N_CTX_BUCKET_EDGES = (50, 100, 200, 400, 800, 2000, 5000, 10000, 20000)
#: Group prefixes the designer and challenger feedback shows.
FEEDBACK_PREFIXES = ("tag", "dl", "p", "n")
#: Fewer independent programs than this: a paired difference is too small to weigh.
MIN_FEEDBACK_PROGRAMS = 5


def is_primary(record: Mapping[str, Any]) -> bool:
    return (record.get("estimand", "true_ite") == "true_ite"
            and (record.get("dgp_cell") or "primary") == "primary")


def n_ctx_bucket(n_ctx: Any) -> int | None:
    """Exact sizes through 800, then the inclusive upper edge used by the sealed report."""
    if n_ctx is None:
        return None
    n = int(n_ctx)
    return n if n <= 800 else next((edge for edge in N_CTX_BUCKET_EDGES if n <= edge), n)


def annotate(records: Sequence[Mapping[str, Any]], spec_index: Mapping[str, Mapping[str, Any]] | None = None
             ) -> list[dict[str, Any]]:
    index = spec_index or {}
    out = []
    for record in records:
        row = dict(record)
        row["n_bucket"] = n_ctx_bucket(row.get("n_ctx"))
        if row.get("generator") == "tabular":
            row["source"] = "tabular"
            row["tag"] = row.get("dgp_tag")
            row["dl_bucket"] = row.get("dgp_dl_bucket")
            row["p_bucket"] = row.get("dgp_p_bucket")
            row["draw"] = "program"
        else:
            row["source"] = "heldout"
            row["draw"] = "program" if row.get("dgp_draw_source") == "program" else "designed"
            if row["draw"] == "designed":
                row["mechanism_family"] = mechanism_family(row.get("dgp_mechanism"))
            sha = row.get("dgp_program_sha256")
            info = index.get(sha) if sha else None
            if info is not None:
                row.update(tag=info.get("tag"), dl_bucket=info.get("dl_bucket"), p_bucket=info.get("p_bucket"))
            elif row.get("dgp_draw_source") == "program":
                row.update(tag=row.get("dgp_tag"), dl_bucket=None, p_bucket=None)
            else:
                row.update(tag=STANDARD, dl_bucket=STANDARD, p_bucket=STANDARD)
        out.append(row)
    return out


def round_models(methods_spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per source: the round-N models and the (round-N, round-(N-1)) pairs of one FM."""

    current_round = int(methods_spec.get("round", 0))
    out: dict[str, dict[str, Any]] = {s: {"current": [], "pairs": []} for s in SOURCES}
    models = [e for e in methods_spec.get("methods", [])
              if e.get("role", "model") == "model" and e.get("kind") != "baselines"]
    for entry in models:
        if int(entry.get("round", current_round)) == current_round:
            out[entry.get("source", "heldout")]["current"].append(entry["name"])
    for entry in models:
        if int(entry.get("round", current_round)) != current_round:
            continue
        for other in models:
            if (other.get("source") == entry.get("source") and other.get("fm") == entry.get("fm")
                    and int(other.get("round", 0)) == current_round - 1):
                out[entry.get("source", "heldout")]["pairs"].append((entry["name"], other["name"]))
    return out


def _monitor_settings(run_dir: Path) -> tuple[int | None, bool]:
    """Return context size and whether a legacy pooled metric can mean binary RMSE."""
    path = run_dir / "train_args.json"
    if not path.is_file():
        return None, False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None, False
    if not isinstance(record, Mapping):
        return None, False
    size = None
    probabilities = {}
    for part in ("run", "args"):
        cfg = record.get(part) or {}
        if not isinstance(cfg, Mapping):
            return None, False
        value = cfg.get("eval_context_size")
        if size is None and isinstance(value, int) and not isinstance(value, bool):
            size = value
    # Current logs give endpoint-specific values. Earlier pooled monitors
    # are in incompatible units if any non-binary outcomes were enabled.
    for cfg in (record, record.get("prior"), record.get("run"), record.get("args")):
        if isinstance(cfg, Mapping):
            for key in ("continuous_outcome_prob", "survival_outcome_prob", "rmst_outcome_prob"):
                if key in cfg:
                    if cfg[key] != 0 or isinstance(cfg[key], bool):
                        return size, False
                    probabilities[key] = cfg[key]
    # A custom preset name or an absent prior cannot certify that an old
    # monitor never pooled different endpoint units.
    binary_only = {"continuous_outcome_prob", "survival_outcome_prob"} <= probabilities.keys()
    return size, binary_only


def _binary_monitor_rmse(row: Mapping[str, Any], *, allow_pooled: bool = False) -> float | None:
    """Read tabular (flat), multimodal (nested), or binary-only logs."""
    if "eval_by_outcome_type" in row:
        by_type = row["eval_by_outcome_type"] or {}
        value = (by_type.get("binary") or {}).get("cate_rmse")
    elif "eval_norm_cate_rmse" in row or any(k.startswith("eval_by_outcome/") for k in row):
        value = row.get("eval_by_outcome/binary/cate_rmse")
    elif allow_pooled and not any(row.get(k) for k in ("n_continuous", "n_survival", "n_rmst")):
        value = row.get("eval_cate_rmse")
    else:
        return None
    if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
        return float(value)
    return None


def _in_prior(methods_spec: Mapping[str, Any], repo_root: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for entry in methods_spec.get("methods", []):
        run_dir = (entry.get("kwargs") or {}).get("run_dir")
        if not run_dir or repo_root is None:
            continue
        path = Path(run_dir) if Path(run_dir).is_absolute() else Path(repo_root) / run_dir
        metrics = path / "metrics.jsonl"
        if not metrics.is_file():
            continue
        last = None
        for line in metrics.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if any(k in row for k in ("eval_cate_rmse", "eval_by_outcome/binary/cate_rmse", "eval_by_outcome_type")):
                last = row
        if last is not None:
            out[entry["name"]] = {k: v for k, v in last.items()
                                  if k == "step" or (k.startswith("eval_") and isinstance(v, (int, float)))}
            size, pooled = _monitor_settings(path)
            out[entry["name"]]["eval_context_size"] = size
            out[entry["name"]]["binary_eval_cate_rmse"] = _binary_monitor_rmse(last, allow_pooled=pooled)
            out[entry["name"]]["source"] = entry.get("source", "heldout")
    return out


def _difference(value: dict[str, Any], comparison: str) -> dict[str, Any]:
    independent = int(value.get("program_clusters") or 0)
    return {**value, "comparison": comparison, "independent_programs": independent,
            "too_small": independent < MIN_FEEDBACK_PROGRAMS}


def paired_group_differences(rows: Sequence[Mapping[str, Any]], models: Mapping[str, Any], comparator: str | None,
                             *, n_boot: int) -> dict[str, dict[str, Any]]:
    """One group's exploratory paired differences on shared cohorts (module docstring); ``models`` is one
    source's entry of :func:`round_models`. Differences without a shared cohort are left out."""

    out: dict[str, dict[str, Any]] = {}
    if comparator:
        for model in models["current"]:
            out[f"forest_rmse:{model}-{comparator}"] = _difference(
                paired_difference(rows, model, comparator, "cate_rmse", n_boot=n_boot, program_key=PROGRAM_KEY),
                "forest")
    for current, previous in models["pairs"]:
        out[f"G1:{current}-{previous}"] = _difference(
            paired_pooled_skill_difference(rows, current, previous, n_boot=n_boot, program_key=PROGRAM_KEY),
            "progress")
        out[f"G2:{current}-{previous}"] = _difference(
            paired_difference(rows, current, previous, "cate_rmse", n_boot=n_boot, program_key=PROGRAM_KEY),
            "progress")
    return {key: value for key, value in out.items() if value.get("cohorts")}


def summarize_round(
    records: Sequence[Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    spec_index: Mapping[str, Mapping[str, Any]] | None = None,
    repo_root: Path | None = None,
    label: str = "",
    paired_differences: bool = True,
) -> dict[str, Any]:
    annotated = annotate(records, spec_index)
    rows = [r for r in annotated if is_primary(r)]
    comparators = dict(methods_spec.get("comparators") or {})
    models = round_models(methods_spec)
    endpoints: dict[str, dict[str, Any]] = {}
    for source in SOURCES:
        mine = [r for r in rows if r["source"] == source]
        if not mine:
            continue
        tests: dict[str, Any] = {}
        comparator = comparators.get(source)
        for model in models[source]["current"]:
            model_rows = [r for r in mine if r["method"] == model]
            if not model_rows:
                continue
            tests[f"E1:{model}"] = aggregate_pooled_skill(model_rows, n_boot=n_boot, null_value=0.0,
                                                          program_key=PROGRAM_KEY)
            if comparator:
                tests[f"E2:{model}"] = paired_pooled_skill_difference(mine, model, comparator, n_boot=n_boot,
                                                                      program_key=PROGRAM_KEY)
        for current, previous in models[source]["pairs"]:
            tests[f"G1:{current}-{previous}"] = paired_pooled_skill_difference(mine, current, previous, n_boot=n_boot,
                                                                               program_key=PROGRAM_KEY)
            tests[f"G2:{current}-{previous}"] = paired_difference(mine, current, previous, "cate_rmse", n_boot=n_boot,
                                                                  program_key=PROGRAM_KEY)
        endpoints[source] = tests
    # Primary: the program-level p-values, Holm-adjusted together. Secondary: the cluster-bootstrap
    # p-values (conditional on the split's programs), their own Holm family.
    adjusted = holm_adjust({f"{s}|{k}": v.get("p_value") for s, tests in endpoints.items() for k, v in tests.items()})
    adjusted_program = holm_adjust({f"{s}|{k}": v.get("program_p_value")
                                    for s, tests in endpoints.items() for k, v in tests.items()})
    for source, tests in endpoints.items():
        for key, value in tests.items():
            value["p_holm"] = adjusted[f"{source}|{key}"]
            value["program_p_holm"] = adjusted_program[f"{source}|{key}"]
    groups: dict[str, Any] = {}
    for source in SOURCES:
        mine = [r for r in rows if r["source"] == source]
        if not mine:
            continue
        groups[source] = summarize(mine, n_boot=n_boot, program_key=PROGRAM_KEY)
        for field, prefix, needs_two in SLICES:
            values = sorted({str(r.get(field)) for r in mine if r.get(field) is not None})
            if needs_two and len(values) < 2:
                continue
            for value in values:
                subset = [r for r in mine if str(r.get(field)) == value]
                groups[f"{source}:{prefix}:{value}"] = summarize(subset, metrics=GROUP_METRICS, n_boot=n_boot,
                                                                 program_key=PROGRAM_KEY)
    for source in SOURCES:
        mine = [r for r in annotated if r["source"] == source and not is_primary(r)]
        cells = sorted({str(r.get("dgp_cell")) for r in mine
                        if r.get("estimand", "true_ite") == "true_ite" and r.get("dgp_cell")})
        for cell in cells:
            subset = [r for r in mine if r.get("estimand", "true_ite") == "true_ite" and str(r.get("dgp_cell")) == cell]
            groups[f"{source}:cell:{cell}"] = summarize(subset, metrics=GROUP_METRICS, n_boot=n_boot,
                                                        program_key=PROGRAM_KEY)
        for estimand in sorted(EQUITY_ESTIMANDS):
            subset = [r for r in mine if r.get("estimand") == estimand
                      and (r.get("dgp_cell") or "primary") == "primary"]
            if subset:
                groups[f"{source}:equity:{estimand}"] = summarize(subset, metrics=GROUP_METRICS, n_boot=n_boot,
                                                                  program_key=PROGRAM_KEY)
    paired: dict[str, Any] = {}
    for source in SOURCES if paired_differences else ():
        mine = [r for r in rows if r["source"] == source]
        if not mine:
            continue
        subsets = [(source, mine)]
        for field, prefix, _ in SLICES:
            if prefix not in FEEDBACK_PREFIXES:
                continue
            for value in sorted({str(r.get(field)) for r in mine if r.get(field) is not None}):
                subsets.append((f"{source}:{prefix}:{value}", [r for r in mine if str(r.get(field)) == value]))
        for key, subset in subsets:
            diffs = paired_group_differences(subset, models[source], comparators.get(source), n_boot=n_boot)
            if diffs:
                paired[key] = diffs
    in_prior = _in_prior(methods_spec, repo_root)
    gap: dict[str, Any] = {}
    for name, metrics in in_prior.items():
        size = metrics.get("eval_context_size")
        prior_rmse = metrics["binary_eval_cate_rmse"]
        if prior_rmse is None or size is None:
            continue
        binary = [r for r in rows if r["source"] == metrics["source"] and r["method"] == name
                  and r.get("outcome_type", "binary") == "binary" and r.get("cate_rmse") is not None]
        matched = [r for r in binary if r.get("n_ctx") is not None and int(r["n_ctx"]) == int(size)]
        clusters = {r["corpus_id"] for r in matched}
        all_clusters = {r["corpus_id"] for r in binary}
        coverage = {"cohorts": len(matched), "clusters": len(clusters),
                    "clusters_without_matching_size": len(all_clusters - clusters)}
        metrics["heldout_coverage"] = coverage
        if matched:
            # Training monitors have the same number of queries in every study.
            held = math.sqrt(math.fsum(r["cate_rmse"] ** 2 for r in matched) / len(matched))
            gap[name] = {"in_prior_cate_rmse": prior_rmse, "heldout_cate_rmse": held, **coverage,
                         "gap": held - prior_rmse, "n_ctx": int(size), "outcome_type": "binary"}
    out = {"label": label, "round": methods_spec.get("round"), "primary_interval": PRIMARY_INTERVAL,
           "comparators": comparators, "endpoints": endpoints, "groups": groups, "in_prior": in_prior,
           "in_prior_gap": gap}
    if paired_differences:
        out["paired_differences"] = paired
    return out


def _fmt(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


PROGRAM_NOTE = ("Primary inference: the program-level interval, which resamples programs and then the "
                "patient worlds within each (a record program's cohorts on every world count as one program; "
                "tabular specs and designed draws keep their clusters); its p-values are Holm-adjusted together "
                "and decide each endpoint. Secondary: the cluster-bootstrap interval, which resamples clusters "
                "(the spec for tabular cohorts, the patient world for heldout cohorts) and is conditional on "
                "this split's programs, with its own Holm family.")
GROUP_NOTE = ("Breakdown tables (secondary, unadjusted): mean [95% cluster-bootstrap interval, conditional on "
              "this split's programs]; each breakdown's program-level interval is in the summary JSON "
              "(`program_ci_low`, `program_ci_high`).")


def _endpoint_table(tests: Mapping[str, Mapping[str, Any]]) -> str:
    lines = ["| Endpoint | Cohorts | Mean | Programs | Primary: program-level 95% CI | p (program) | "
             "p (program, Holm) | Clusters | Secondary: cluster 95% CI (conditional on the split's programs) | "
             "p (cluster) | p (cluster, Holm) |",
             "|---|---:|---:|---:|---|---:|---:|---:|---|---:|---:|"]
    for key, value in tests.items():
        cluster_ci = f"[{_fmt(value.get('ci_low'))}, {_fmt(value.get('ci_high'))}]"
        program_ci = f"[{_fmt(value.get('program_ci_low'))}, {_fmt(value.get('program_ci_high'))}]"
        lines.append(f"| {key} | {value.get('cohorts', 0)} | {_fmt(value.get('mean'))} | "
                     f"{value.get('program_clusters', '—')} | {program_ci} | {_fmt(value.get('program_p_value'))} | "
                     f"{_fmt(value.get('program_p_holm'))} | {value.get('clusters', 0)} | {cluster_ci} | "
                     f"{_fmt(value.get('p_value'))} | {_fmt(value.get('p_holm'))} |")
    return "\n".join(lines)


GAP_NOTE = ("The gap compares the last training monitor with held-out cohorts at the same context size. "
            "Both sides use binary risk differences and take the square root of the mean cohort MSE, "
            "weighting cohorts equally. The number of features (P) can differ between cohorts.")


def _gap_table(gap: Mapping[str, Mapping[str, Any]], level: str) -> list[str]:
    if not gap:
        return []
    lines = [f"{level} In-prior versus held-out CATE RMSE", "", GAP_NOTE, "",
             "| Model | Context size | Cohorts | Clusters | Clusters without a match | In prior | Held out | Gap |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, value in gap.items():
        lines.append(f"| {name} | {value.get('n_ctx', '—')} | {value.get('cohorts', '—')} | "
                     f"{value.get('clusters', '—')} | {value.get('clusters_without_matching_size', '—')} | "
                     f"{_fmt(value['in_prior_cate_rmse'])} | "
                     f"{_fmt(value['heldout_cate_rmse'])} | {_fmt(value['gap'])} |")
    return lines + [""]


def markdown_round(summary: Mapping[str, Any], *, title: str) -> str:
    lines = [f"# {title}", ""]
    comps = summary.get("comparators") or {}
    if comps:
        lines += ["Comparators: " + ", ".join(f"{s} `{c}`" for s, c in comps.items()) + ".", ""]
    for source, tests in (summary.get("endpoints") or {}).items():
        if tests:
            lines += [f"## Endpoints: {source} cohorts", "", _endpoint_table(tests), "", PROGRAM_NOTE, ""]
    lines += _gap_table(summary.get("in_prior_gap") or {}, "##")
    if summary.get("groups"):
        lines += [GROUP_NOTE, ""]
    for key, table in (summary.get("groups") or {}).items():
        metrics = PRIMARY_METRICS if ":" not in key else GROUP_METRICS
        lines += [f"## {key}", "", to_markdown(table, metrics=metrics), ""]
    return "\n".join(lines).rstrip()


def unsealed_report(payload: Mapping[str, Any], *, n_boot: int = DEFAULT_N_BOOT) -> tuple[str, dict[str, Any]]:
    summary = payload["summary"]
    title = f"Prior rounds: {payload.get('run_kind')} (unsealed)"
    return markdown_round(summary, title=title), {"run_kind": payload.get("run_kind"), "summary": summary}


def _feedback_tables(summary: Mapping[str, Any], models: Sequence[str]) -> list[str]:
    lines: list[str] = []
    for key, table in (summary.get("groups") or {}).items():
        parts = key.split(":")
        if not (key in SOURCES or (len(parts) == 3 and parts[1] in FEEDBACK_PREFIXES)):
            continue
        rows = {m: e for m, e in table.items() if m in models}
        if not rows:
            continue
        lines += [f"### {key}", "", to_markdown(rows, metrics=FEEDBACK_METRICS), ""]
    return lines


UPDATE_INPUT_NOTE = ("**Input to the update rule.** Of this round's held-out results, only this section (the "
                     "unsealed test split) may prioritize performance gaps for the next library.")
VALIDATION_NOTE = ("**Visible validation, excluded from the update rule.** This split may be scored with interim "
                   "baseline settings, and the raw-X baselines' settings were selected on its cohorts, so its "
                   "forest comparisons can be in-sample. Do not use it to rank weaknesses.")
PAIRED_NOTE = ("Exploratory paired differences on each group's shared cohorts, without multiplicity adjustment. "
               "`forest_rmse:` is the current model's CATE RMSE minus the source's comparator forest's (positive "
               "favors the forest). `G1:` is the current model's pooled heterogeneity skill minus the previous "
               "round's model's (positive favors the current model), and `G2:` their CATE RMSE difference "
               "(negative favors the current model); in the test section's source groups these two are the "
               "round's G1 and G2 endpoints, whose Holm-adjusted inference is in the unsealed round report. The "
               "interval is the program-level 95% interval, which resamples programs and then patient worlds, so "
               "a record program on several worlds counts once; it is never built from two methods' separate "
               "intervals. Independent programs count tabular specs and record programs once each (repeated "
               "draws and context sizes do not add to them); a difference with fewer than "
               f"{MIN_FEEDBACK_PROGRAMS} is too small to weigh.")
DESIGNER_HEADER = (" Each split section also gives exploratory paired differences on shared cohorts; only the "
                   "unsealed test section feeds the update rule.")


def _section_role(title: str, summary: Mapping[str, Any]) -> str | None:
    """``val``, ``test``, or ``reserve`` from the summary's run-kind label, else from the section title."""

    label = str(summary.get("label") or "")
    if label.startswith("prior_reserve_") or title.strip().lower().startswith("reserve"):
        return "reserve"
    if label.endswith("_val") or title.strip().lower().startswith("val"):
        return "val"
    if label.endswith("_test") or title.strip().lower().startswith("test"):
        return "test"
    return None


def _paired_lines(summary: Mapping[str, Any], round_number: int, methods_spec: Mapping[str, Any]) -> list[str]:
    lines = ["### Paired differences (exploratory)", "", PAIRED_NOTE, ""]
    if not any(entry["pairs"] for entry in round_models(methods_spec).values()):
        lines += [("Round 1 has no previous checkpoint" if int(round_number) <= 1
                   else "No previous-round checkpoint is registered")
                  + ", so there is no progress comparison (`G1:`, `G2:`).", ""]
    paired = summary.get("paired_differences")
    if paired is None:
        return lines + ["Not computed for this split (scored before paired differences were reported).", ""]
    rows = []
    for group, diffs in paired.items():
        for key, value in diffs.items():
            ci = f"[{_fmt(value.get('program_ci_low'))}, {_fmt(value.get('program_ci_high'))}]"
            weight = f"too small to weigh (<{MIN_FEEDBACK_PROGRAMS} programs)" if value.get("too_small") else ""
            rows.append(f"| {group} | {key} | {value.get('cohorts', 0)} | {value.get('independent_programs', 0)} | "
                        f"{_fmt(value.get('mean'))} | {ci} | {weight} |")
    if not rows:
        return lines + ["No shared cohorts.", ""]
    return lines + ["| Group | Difference | Cohorts | Independent programs | Mean | Program-level 95% CI | Weight |",
                    "|---|---|---:|---:|---:|---|---|", *rows, ""]


def feedback_markdown(round_number: int, sections: Sequence[tuple[str, Mapping[str, Any]]],
                      methods_spec: Mapping[str, Any], *, audience: str = "designer",
                      submission_counts: Mapping[str, Mapping[str, int]] | None = None) -> str:
    """Aggregates by source, tag, DL bucket, P bucket, and context size for the prior designer
    and the challenger: model and comparator rows only, no spec contents, hashes, or cohorts.

    The designer's version labels each section's role (the unsealed test split is the input to
    the update rule; the val split is visible validation, excluded from it) and adds the
    in-prior versus held-out gap and the exploratory paired differences; the challenger's adds
    the counts of its submissions by kind and decision (``submission_counts``). A reserve
    summary is never shown."""

    designer = audience == "designer"
    keep = [e["name"] for e in methods_spec.get("methods", []) if e.get("kind") != "baselines"]
    keep += [str(c) for c in (methods_spec.get("comparators") or {}).values()]
    lines = [f"# Prior rounds feedback for the {audience}: round {int(round_number):02d}", "",
             ("Aggregates only (mean and 95% cluster-bootstrap interval per group). Groups: source, "
              "`tag:`, `dl:` (description-length bucket), `p:` (P bucket), `n:` (context size)."
              + (DESIGNER_HEADER if designer else "")), ""]
    for title, summary in sections:
        role = _section_role(title, summary)
        if role == "reserve":
            continue
        lines += [f"## {title}", ""]
        if designer and role in ("val", "test"):
            lines += [UPDATE_INPUT_NOTE if role == "test" else VALIDATION_NOTE, ""]
        lines += _feedback_tables(summary, keep) or ["No scored cohorts.", ""]
        if designer:
            lines += _gap_table(summary.get("in_prior_gap") or {}, "###")
            lines += _paired_lines(summary, round_number, methods_spec)
    if audience == "challenger" and submission_counts:
        lines += ["## Submissions", "", "| Kind | Decision | Count |", "|---|---|---:|"]
        for kind, counts in submission_counts.items():
            lines += [f"| {kind} | {reason} | {n} |" for reason, n in sorted(counts.items())]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Typed feedback for the deterministic library update (``library optimize``)

FEEDBACK_SCHEMA = "oci_prior_feedback_v1"
FEEDBACK_KINDS = ("forest_rmse", "G1", "G2")
FEEDBACK_ENTRY_KEYS = ("source", "model", "group_prefix", "group_value", "kind", "comparison", "mean",
                       "program_ci_low", "program_ci_high", "independent_programs", "too_small")
_FEEDBACK_KEYS = ("schema", "round", "split", "summary_sha256", "entries")
_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:+-")


class FeedbackError(ValueError):
    """A feedback file is not a valid ``oci_prior_feedback_v1`` export."""


def summary_sha256(summary: Mapping[str, Any]) -> str:
    """SHA-256 of a summary's canonical JSON (sorted keys, compact separators)."""

    import hashlib

    text = json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    import math

    value = float(value)
    return value if math.isfinite(value) else None


def feedback_json(round_number: int, summary: Mapping[str, Any], methods_spec: Mapping[str, Any]) -> dict[str, Any]:
    """The update rule's input (``oci_prior_feedback_v1``) from a round's unsealed **test** summary only:
    one entry per paired difference of the source group and its tag, DL-bucket, P-bucket, and
    context-size groups, holding only the allowlisted fields (source, model, group prefix and value,
    kind, comparison, mean, program-level interval, independent programs, too small). Never
    validation or reserve results, cohorts, program identities, or free text. Raises
    :class:`FeedbackError` for a summary labelled as another split (``val``, ``reserve``) or
    another round."""

    label = str(summary.get("label") or "")
    if label and _section_role("", summary) != "test":
        raise FeedbackError("the feedback export takes an unsealed test summary only")
    labelled = re.fullmatch(r"prior_round_(\d+)_test", label)
    rounds = [summary.get("round")] + ([labelled.group(1)] if labelled else [])
    for value in rounds:
        if value is None:
            continue
        try:
            other = int(value) != int(round_number)
        except (TypeError, ValueError):
            other = True
        if other:
            raise FeedbackError(f"the summary is not round {int(round_number)}'s")
    models = round_models(methods_spec)
    comparators = dict(methods_spec.get("comparators") or {})
    entries = []
    for group, diffs in (summary.get("paired_differences") or {}).items():
        parts = str(group).split(":")
        if parts[0] not in SOURCES or not (len(parts) == 1 or (len(parts) == 3 and parts[1] in FEEDBACK_PREFIXES)):
            continue
        source = parts[0]
        prefix, value = (parts[1], parts[2]) if len(parts) == 3 else (None, None)
        keys = []
        if comparators.get(source):
            keys += [(f"forest_rmse:{m}-{comparators[source]}", "forest_rmse", m, str(comparators[source]))
                     for m in models[source]["current"]]
        for current, previous in models[source]["pairs"]:
            keys += [(f"{kind}:{current}-{previous}", kind, current, previous) for kind in ("G1", "G2")]
        for key, kind, model, comparison in keys:
            diff = diffs.get(key)
            if diff is None:
                continue
            independent = int(diff.get("independent_programs") or 0)
            entries.append({"source": source, "model": str(model), "group_prefix": prefix, "group_value": value,
                            "kind": kind, "comparison": comparison, "mean": _finite(diff.get("mean")),
                            "program_ci_low": _finite(diff.get("program_ci_low")),
                            "program_ci_high": _finite(diff.get("program_ci_high")),
                            "independent_programs": independent, "too_small": independent < MIN_FEEDBACK_PROGRAMS})
    entries.sort(key=lambda e: (e["source"], e["group_prefix"] or "", e["group_value"] or "", e["kind"], e["model"],
                                e["comparison"]))
    return validate_feedback({"schema": FEEDBACK_SCHEMA, "round": int(round_number), "split": "test",
                              "summary_sha256": summary_sha256(summary), "entries": entries})


def _name(value: Any, where: str, *, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not 0 < len(value) <= 96 or set(value) - _NAME_CHARS:
        raise FeedbackError(f"{where}: expected a short identifier (letters, digits, '._:+-')")
    return value


def validate_feedback(data: Any) -> dict[str, Any]:
    """Check an ``oci_prior_feedback_v1`` export strictly: exactly the allowlisted keys, the test split,
    known sources, kinds, and group prefixes, finite numbers or null, a program-level interval in
    order, and ``too_small`` consistent with the independent programs. Returns the data;
    raises :class:`FeedbackError`."""

    if not isinstance(data, Mapping) or sorted(data) != sorted(_FEEDBACK_KEYS):
        raise FeedbackError(f"feedback must hold exactly the keys {list(_FEEDBACK_KEYS)}")
    if data["schema"] != FEEDBACK_SCHEMA:
        raise FeedbackError(f"feedback schema must be {FEEDBACK_SCHEMA!r}")
    if not isinstance(data["round"], int) or isinstance(data["round"], bool) or data["round"] < 1:
        raise FeedbackError("feedback round must be a positive integer")
    if data["split"] != "test":
        raise FeedbackError("feedback comes from the unsealed test split only")
    sha = data["summary_sha256"]
    if not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef"):
        raise FeedbackError("feedback summary_sha256 must be a lowercase hex SHA-256")
    if not isinstance(data["entries"], list):
        raise FeedbackError("feedback entries must be a list")
    seen = set()
    for i, entry in enumerate(data["entries"]):
        where = f"feedback entries[{i}]"
        if not isinstance(entry, Mapping) or sorted(entry) != sorted(FEEDBACK_ENTRY_KEYS):
            raise FeedbackError(f"{where} must hold exactly the keys {list(FEEDBACK_ENTRY_KEYS)}")
        if entry["source"] not in SOURCES:
            raise FeedbackError(f"{where}: source must be one of {SOURCES}")
        if entry["kind"] not in FEEDBACK_KINDS:
            raise FeedbackError(f"{where}: kind must be one of {FEEDBACK_KINDS}")
        _name(entry["model"], f"{where}.model")
        _name(entry["comparison"], f"{where}.comparison")
        if (entry["group_prefix"] is None) != (entry["group_value"] is None):
            raise FeedbackError(f"{where}: group_prefix and group_value are both null (source group) or both set")
        if entry["group_prefix"] is not None and entry["group_prefix"] not in FEEDBACK_PREFIXES:
            raise FeedbackError(f"{where}: group_prefix must be one of {FEEDBACK_PREFIXES}")
        _name(entry["group_value"], f"{where}.group_value", optional=True)
        for key in ("mean", "program_ci_low", "program_ci_high"):
            value = entry[key]
            if value is not None and _finite(value) is None:
                raise FeedbackError(f"{where}.{key} must be a finite number or null")
        lo, hi = entry["program_ci_low"], entry["program_ci_high"]
        if (lo is None) != (hi is None) or (lo is not None and lo > hi):
            raise FeedbackError(f"{where}: the program-level interval must be ordered (or both null)")
        n = entry["independent_programs"]
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise FeedbackError(f"{where}.independent_programs must be a non-negative integer")
        if entry["too_small"] is not (n < MIN_FEEDBACK_PROGRAMS):
            raise FeedbackError(f"{where}.too_small must be independent_programs < {MIN_FEEDBACK_PROGRAMS}")
        key = (entry["source"], entry["group_prefix"], entry["group_value"], entry["kind"], entry["model"],
               entry["comparison"])
        if key in seen:
            raise FeedbackError(f"{where}: repeats an earlier entry")
        seen.add(key)
    return dict(data)


def progress_markdown(rounds: Sequence[tuple[int, str, Mapping[str, Any]]]) -> str:
    """The progress table: per round and source, every endpoint of the round's scored split
    (``rounds``: ``(round, split label, summary)``)."""

    lines = ["# Prior rounds progress", "",
             ("Primary: the program-level 95% interval and its Holm-adjusted p-value. Secondary: the "
              "cluster-bootstrap interval, conditional on the split's programs."), "",
             "| Round | Split | Source | Endpoint | Cohorts | Mean [program-level 95% CI] | p (program, Holm) | "
             "Cluster 95% CI (secondary) | p (cluster, Holm) |",
             "|---:|---|---|---|---:|---|---:|---|---:|"]
    for round_number, split, summary in rounds:
        for source, tests in (summary.get("endpoints") or {}).items():
            for key, value in tests.items():
                ci = (f"{_fmt(value.get('mean'))} [{_fmt(value.get('program_ci_low'))}, "
                      f"{_fmt(value.get('program_ci_high'))}]")
                cluster_ci = f"[{_fmt(value.get('ci_low'))}, {_fmt(value.get('ci_high'))}]"
                lines.append(f"| {round_number} | {split} | {source} | {key} | {value.get('cohorts', 0)} | {ci} | "
                             f"{_fmt(value.get('program_p_holm'))} | {cluster_ci} | {_fmt(value.get('p_holm'))} |")
    if len(lines) == 6:
        lines.append("| — | — | — | no scored rounds | 0 | — | — | — | — |")
    return "\n".join(lines)


def reserve_trajectory(rounds: Sequence[tuple[int, Mapping[str, Any]]]) -> str:
    """The reserve progress curve: per round, each model's pooled heterogeneity skill per source.

    A method scored in several rounds' runs (a baseline, or round N-1's model in round N's
    run) is listed once, in the first round that scored it."""

    lines = ["# Reserve trajectory (unsealed)", "",
             "| Round | Source | Model | Cohorts | pooled_het_skill [program-level 95% CI] | "
             "cate_rmse [program-level 95% CI] |",
             "|---:|---|---|---:|---|---|"]
    shown: set[tuple[str, str]] = set()
    for round_number, summary in rounds:
        for source in SOURCES:
            table = (summary.get("groups") or {}).get(source) or {}
            for method, entry in table.items():
                if entry.get("reference") or (source, method) in shown:
                    continue
                shown.add((source, method))
                skill = entry.get("pooled_het_skill") or {}
                rmse = entry.get("cate_rmse") or {}
                lines.append(
                    f"| {round_number} | {source} | {method} | {entry.get('cohorts', 0)} | "
                    f"{_fmt(skill.get('mean'))} [{_fmt(skill.get('program_ci_low'))}, "
                    f"{_fmt(skill.get('program_ci_high'))}] | "
                    f"{_fmt(rmse.get('mean'))} [{_fmt(rmse.get('program_ci_low'))}, "
                    f"{_fmt(rmse.get('program_ci_high'))}] |")
    return "\n".join(lines)
