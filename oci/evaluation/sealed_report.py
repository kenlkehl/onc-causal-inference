"""Summaries and reports for the sealed evaluator (``oci.evaluation.sealed``).

A run's per-cohort records of primary cells (``dgp_cell`` ``primary``) are
summarized per arm, per arm and generator, and per arm, generator, and context
size, with equal-weight cohort means and two-stage cluster-bootstrap intervals
(``cate_metrics.summarize``). Secondary cells are never pooled with them: each
is summarized on its own per arm and per arm and generator (keys
``ARM:CELL``), under every estimand scored on it (keys ``ESTIMAND:ARM:CELL``
for the identified ITE and the in- and outside-overlap rows).

Primary endpoints, per arm, on primary cells and the true ITE (each
Holm-adjusted within its arm's family):

* **P1**: ``pooled_het_skill`` over non-null cohorts for each model (one minus
  the summed centered squared error over the summed true centered sum of
  squares), tested against 0;
* **P2**: paired per-cohort CATE RMSE of each model minus the primary comparator
  (``primary_comparator`` in the methods file);
* **P3** (only when unsealing): paired CATE RMSE and pooled heterogeneity skill
  of each run-2 model minus the run-1 model of the same ``lineage``;
* **P4**: paired per-cohort CATE RMSE of each model minus the zero reference
  (a prediction of no effect for every patient).

When unsealing, run 2's re-predictions of run-1 models check determinism and
are not tested again: an arm's Holm family holds P1, P2, and P4 of the run-1
models and of the run-2 models run 1 did not have, and P3.

Each primary group's report also tabulates interval coverage and width for the
methods that report intervals (the cross-fitted AIPW ATE intervals of the
foundation models and doubly robust baselines, and the causal forest's ATE and
per-patient CATE intervals).

Methods-file entries carry ``role`` (``model`` or ``baseline``; baseline suites
default to ``baseline``). A model's predictions are labelled with its entry
name; a baseline suite's with each baseline's name.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from oci.evaluation.cate_metrics import (
    DEFAULT_N_BOOT,
    PRIMARY_METRICS,
    REFERENCE_METHODS,
    ZERO_REFERENCE,
    aggregate_pooled_skill,
    holm_adjust,
    paired_difference,
    paired_pooled_skill_difference,
    summarize,
    to_markdown,
)

PRIMARY_ESTIMAND = "true_ite"
PRIMARY_CELL = "primary"
#: Interval metrics, reported in their own table for the methods that give intervals.
INTERVAL_METRICS = ("ate_covered", "ate_ci_width", "ate_estimate_abs", "cate_coverage", "cate_interval_width")


def is_primary(record: Mapping[str, Any]) -> bool:
    """Whether a record is the true ITE of a primary cell (records without a cell are primary)."""

    return (record.get("estimand", PRIMARY_ESTIMAND) == PRIMARY_ESTIMAND
            and (record.get("dgp_cell") or PRIMARY_CELL) == PRIMARY_CELL)


def model_labels(methods_spec: Mapping[str, Any]) -> list[str]:
    out = []
    for entry in methods_spec.get("methods", []):
        default = "baseline" if entry.get("kind") == "baselines" else "model"
        if entry.get("role", default) == "model":
            out.append(str(entry["name"]))
    return out


def _group_keys(record: Mapping[str, Any]) -> list[str]:
    arm, gen, n = record.get("arm"), record.get("generator"), record.get("n_ctx")
    estimand = record.get("estimand", PRIMARY_ESTIMAND)
    cell = record.get("dgp_cell") or PRIMARY_CELL
    if estimand == PRIMARY_ESTIMAND and cell == PRIMARY_CELL:
        return [f"{arm}", f"{arm}/{gen}", f"{arm}/{gen}/n{n}"]
    prefix = "" if estimand == PRIMARY_ESTIMAND else f"{estimand}:"
    return [f"{prefix}{arm}:{cell}", f"{prefix}{arm}:{cell}/{gen}"]


def _sort_key(key: str) -> tuple[Any, ...]:
    """Primary groups (arm, generator, size), then secondary cells, then other estimands."""

    labels = key.split(":")
    estimand = labels[0] if len(labels) == 3 else ""
    head = labels[-1].split("/")
    arm = labels[-2] if len(labels) > 1 else head[0]
    cell = head[0] if len(labels) > 1 else ""
    gen = head[1] if len(head) > 1 else ""
    n = head[2] if len(head) > 2 else ""
    size = int(n[1:]) if n.startswith("n") and n[1:].isdigit() else -1
    return (len(labels) > 1, estimand, arm, cell, gen, size)


def primary_endpoints(
    records: Sequence[Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    label_prefix: str = "",
    exclude: Collection[str] = (),
) -> dict[str, dict[str, Any]]:
    """P1, P2, and P4 per arm for every model not in ``exclude``.

    The p-values are unadjusted; Holm is applied by the caller.
    """

    comparator = methods_spec.get("primary_comparator")
    models = [model for model in model_labels(methods_spec) if model not in set(exclude)]
    primary = [r for r in records if is_primary(r)]
    out: dict[str, dict[str, Any]] = {}
    for arm in sorted({str(r.get("arm")) for r in primary}):
        rows = [r for r in primary if str(r.get("arm")) == arm]
        tests: dict[str, Any] = {}
        for model in models:
            mine = [r for r in rows if r["method"] == model]
            if not mine:
                continue
            tests[f"P1:{label_prefix}{model}"] = aggregate_pooled_skill(mine, n_boot=n_boot, null_value=0.0)
            if comparator and comparator != model:
                tests[f"P2:{label_prefix}{model}"] = paired_difference(
                    rows, model, comparator, "cate_rmse", n_boot=n_boot
                )
            tests[f"P4:{label_prefix}{model}"] = paired_difference(
                rows, model, ZERO_REFERENCE, "cate_rmse", n_boot=n_boot
            )
        out[arm] = tests
    return out


def summarize_run(
    records: Sequence[Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        for key in _group_keys(record):
            groups.setdefault(key, []).append(record)
    endpoints = primary_endpoints(records, methods_spec, n_boot=n_boot)
    for arm, tests in endpoints.items():
        adjusted = holm_adjust({k: v.get("p_value") for k, v in tests.items()})
        for key, value in tests.items():
            value["p_holm"] = adjusted[key]
    return {
        "groups": {key: summarize(groups[key], n_boot=n_boot) for key in sorted(groups, key=_sort_key)},
        "primary": endpoints,
        "comparator": methods_spec.get("primary_comparator"),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def _endpoint_table(tests: Mapping[str, Mapping[str, Any]]) -> str:
    lines = ["| Endpoint | Cohorts | Mean [95% CI] | p | p (Holm) |", "|---|---:|---|---:|---:|"]
    for key, value in tests.items():
        ci = f"{_fmt(value.get('mean'))} [{_fmt(value.get('ci_low'))}, {_fmt(value.get('ci_high'))}]"
        lines.append(
            f"| {key} | {value.get('cohorts', 0)} | {ci} | {_fmt(value.get('p_value'))} | "
            f"{_fmt(value.get('p_holm'))} |"
        )
    return "\n".join(lines)


def markdown_run(summary: Mapping[str, Any], *, title: str) -> str:
    lines = [f"# {title}", ""]
    if summary.get("comparator"):
        lines += [f"Primary comparator (P2): `{summary['comparator']}`. P4 compares each model with "
                  f"`{ZERO_REFERENCE}`.", ""]
    for arm, tests in summary.get("primary", {}).items():
        if tests:
            lines += [f"## Primary endpoints: {arm}", "", _endpoint_table(tests), ""]
    for key, table in summary.get("groups", {}).items():
        lines += [f"## {key}", "", to_markdown(table, metrics=PRIMARY_METRICS), ""]
        with_intervals = {m: e for m, e in table.items() if any(e.get(k) for k in INTERVAL_METRICS)}
        if with_intervals and ":" not in key:
            lines += [f"Intervals ({key}): ATE interval coverage of the context rows' mean true ITE, "
                      "and per-patient CATE interval coverage of the query rows' true ITE.", "",
                      to_markdown(with_intervals, metrics=INTERVAL_METRICS), ""]
    return "\n".join(lines).rstrip()


def _lineages(methods_spec: Mapping[str, Any]) -> dict[str, str]:
    return {
        str(entry["lineage"]): str(entry["name"])
        for entry in methods_spec.get("methods", [])
        if entry.get("lineage")
    }


def unsealed_report(
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    determinism: Mapping[str, bool],
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[str, dict[str, Any]]:
    """Both runs' summaries, P1/P2/P4 per run, P3 by lineage, one Holm family per arm."""

    run1, run2 = payloads["run1"], payloads["run2"]
    endpoints: dict[str, dict[str, Any]] = {}
    repredicted = set(model_labels(run1["methods_spec"]))
    for kind, payload in (("run1", run1), ("run2", run2)):
        per_arm = primary_endpoints(payload["records"], payload["methods_spec"], n_boot=n_boot,
                                    label_prefix=f"{kind}:",
                                    exclude=repredicted if kind == "run2" else ())
        for arm, tests in per_arm.items():
            endpoints.setdefault(arm, {}).update(tests)
    old, new = _lineages(run1["methods_spec"]), _lineages(run2["methods_spec"])
    combined = []
    for kind, payload in (("run1", run1), ("run2", run2)):
        for record in payload["records"]:
            if is_primary(record) and record["method"] not in REFERENCE_METHODS:
                combined.append({**record, "method": f"{kind}:{record['method']}"})
    for lineage in sorted(set(old) & set(new)):
        for arm in sorted({str(r.get("arm")) for r in combined}):
            rows = [r for r in combined if str(r.get("arm")) == arm]
            a, b = f"run2:{new[lineage]}", f"run1:{old[lineage]}"
            endpoints.setdefault(arm, {})[f"P3:{lineage}:cate_rmse"] = paired_difference(
                rows, a, b, "cate_rmse", n_boot=n_boot
            )
            endpoints[arm][f"P3:{lineage}:pooled_het_skill"] = paired_pooled_skill_difference(
                rows, a, b, n_boot=n_boot
            )
    for arm, tests in endpoints.items():
        adjusted = holm_adjust({k: v.get("p_value") for k, v in tests.items()})
        for key, value in tests.items():
            value["p_holm"] = adjusted[key]

    lines = ["# Sealed test results: run 1 and run 2", ""]
    lines += ["## Determinism of re-predicted run-1 methods", ""]
    if determinism:
        lines += ["| Method | Identical predictions |", "|---|---|"]
        lines += [f"| {name} | {'yes' if same else 'NO'} |" for name, same in sorted(determinism.items())]
    else:
        lines.append("No method was predicted in both runs with the same identity.")
    lines.append("")
    for arm, tests in endpoints.items():
        lines += [f"## Primary endpoints: {arm}", "", _endpoint_table(tests), ""]
    for kind, payload in (("run1", run1), ("run2", run2)):
        body = markdown_run({"groups": payload["summary"]["groups"], "comparator": None},
                            title=f"{kind} detail")
        lines += ["\n".join("#" + line if line.startswith("#") else line for line in body.splitlines()), ""]
    report = {"primary": endpoints, "determinism": dict(determinism),
              "run1_summary": run1["summary"], "run2_summary": run2["summary"]}
    return "\n".join(lines).rstrip(), report
