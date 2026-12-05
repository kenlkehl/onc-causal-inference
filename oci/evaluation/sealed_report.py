"""Summaries and reports for the sealed evaluator (``oci.evaluation.sealed``).

A run's per-cohort records are summarized per arm, per arm and generator, and
per arm, generator, and context size, with equal-weight cohort means and
two-stage cluster-bootstrap intervals (``cate_metrics.summarize``).

Primary endpoints, per arm (each Holm-adjusted within its arm's family):

* **P1**: mean ``het_skill`` over non-null cohorts for each model, tested against 0;
* **P2**: paired per-cohort CATE RMSE of each model minus the primary comparator
  (``primary_comparator`` in the methods file);
* **P3** (only when unsealing): paired CATE RMSE and ``het_skill`` of each
  run-2 model minus the run-1 model of the same ``lineage``;
* **P4**: paired per-cohort CATE RMSE of each model minus the zero reference
  (a prediction of no effect for every patient).

Methods-file entries carry ``role`` (``model`` or ``baseline``; baseline suites
default to ``baseline``). A model's predictions are labelled with its entry
name; a baseline suite's with each baseline's name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from oci.evaluation.cate_metrics import (
    PRIMARY_METRICS,
    REFERENCE_METHODS,
    ZERO_REFERENCE,
    aggregate,
    holm_adjust,
    paired_difference,
    summarize,
    to_markdown,
)

PRIMARY_ESTIMAND = "true_ite"


def model_labels(methods_spec: Mapping[str, Any]) -> list[str]:
    out = []
    for entry in methods_spec.get("methods", []):
        default = "baseline" if entry.get("kind") == "baselines" else "model"
        if entry.get("role", default) == "model":
            out.append(str(entry["name"]))
    return out


def _group_keys(record: Mapping[str, Any]) -> list[str]:
    arm, gen, n = record.get("arm"), record.get("generator"), record.get("n_ctx")
    prefix = "" if record.get("estimand", PRIMARY_ESTIMAND) == PRIMARY_ESTIMAND else "identified:"
    return [f"{prefix}{arm}", f"{prefix}{arm}/{gen}", f"{prefix}{arm}/{gen}/n{n}"]


def _sort_key(key: str) -> tuple[Any, ...]:
    parts = key.split("/")
    n = parts[-1]
    size = int(n[1:]) if len(parts) == 3 and n.startswith("n") and n[1:].isdigit() else -1
    return (key.startswith("identified:"), parts[0], parts[1] if len(parts) > 1 else "", size)


def primary_endpoints(
    records: Sequence[Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    *,
    n_boot: int = 2000,
    label_prefix: str = "",
) -> dict[str, dict[str, Any]]:
    """P1, P2, and P4 per arm for every model (unadjusted p-values; Holm is applied by the caller)."""

    comparator = methods_spec.get("primary_comparator")
    models = model_labels(methods_spec)
    primary = [r for r in records if r.get("estimand", PRIMARY_ESTIMAND) == PRIMARY_ESTIMAND]
    out: dict[str, dict[str, Any]] = {}
    for arm in sorted({str(r.get("arm")) for r in primary}):
        rows = [r for r in primary if str(r.get("arm")) == arm]
        tests: dict[str, Any] = {}
        for model in models:
            mine = [r for r in rows if r["method"] == model]
            if not mine:
                continue
            tests[f"P1:{label_prefix}{model}"] = aggregate(mine, "het_skill", n_boot=n_boot, null_value=0.0)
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
    n_boot: int = 2000,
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
    n_boot: int = 2000,
) -> tuple[str, dict[str, Any]]:
    """Both runs' summaries, P1/P2/P4 per run, P3 by lineage, one Holm family per arm."""

    run1, run2 = payloads["run1"], payloads["run2"]
    endpoints: dict[str, dict[str, Any]] = {}
    for kind, payload in (("run1", run1), ("run2", run2)):
        per_arm = primary_endpoints(payload["records"], payload["methods_spec"], n_boot=n_boot,
                                    label_prefix=f"{kind}:")
        for arm, tests in per_arm.items():
            endpoints.setdefault(arm, {}).update(tests)
    old, new = _lineages(run1["methods_spec"]), _lineages(run2["methods_spec"])
    combined = []
    for kind, payload in (("run1", run1), ("run2", run2)):
        for record in payload["records"]:
            if record.get("estimand", PRIMARY_ESTIMAND) == PRIMARY_ESTIMAND and \
                    record["method"] not in REFERENCE_METHODS:
                combined.append({**record, "method": f"{kind}:{record['method']}"})
    for lineage in sorted(set(old) & set(new)):
        for arm in sorted({str(r.get("arm")) for r in combined}):
            rows = [r for r in combined if str(r.get("arm")) == arm]
            a, b = f"run2:{new[lineage]}", f"run1:{old[lineage]}"
            for metric in ("cate_rmse", "het_skill"):
                endpoints.setdefault(arm, {})[f"P3:{lineage}:{metric}"] = paired_difference(
                    rows, a, b, metric, n_boot=n_boot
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
