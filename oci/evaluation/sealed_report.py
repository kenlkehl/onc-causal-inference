"""Summaries and reports for the single-run sealed evaluator (``oci.evaluation.sealed``).

A run's per-cohort records of primary cells (``dgp_cell`` ``primary``) are
summarized per arm, per arm and generator (``notes_only``, ``longitudinal``,
``longitudinal_no_pros``, ``pros_only``), per arm, generator, and context-size
bucket, per arm and context-size bucket over all generators (``{arm}:size:``),
and per arm and mechanism family (``V``, ``S``, ``L``, ``E1``, ``E2``,
``P1_burst``, ``P2_dropout``, ``P3_cross``), with equal-weight cohort means and
two-stage cluster-bootstrap intervals (``cate_metrics.summarize``). Corpora have
different pools, so a corpus's whole-pool cohort has a size of its own; the
buckets (:func:`context_size_label`: sizes up to 800 on their own, then
801-2,000, 2,001-5,000, 5,001-10,000, 10,001-20,000, and above) pool the large
cohorts of several patient worlds.

Secondary cells (MNAR, latent frailty, structural positivity) are never pooled
with primary cells: each is summarized on its own per arm and per arm and
generator. SES-barrier equity strata (``equity_ses_low`` for ``ses_barrier_score == 0``
and ``equity_ses_high`` for ``ses_barrier_score >= 2``) are reported separately
overall per arm and for the equity/presence mechanism families so subgroup ATE
bias, CATE RMSE, mean predicted CATE, and null false-HTE spread can be audited
directly.

Primary endpoints, per arm, on primary cells and the true ITE (Holm-adjusted
within each arm's family):

* **P1**: ``pooled_het_skill`` over non-null cohorts for each model, tested against 0;
* **P2**: paired per-cohort CATE RMSE of each model minus ``primary_comparator``;
* **P4**: paired per-cohort CATE RMSE of each model minus ``reference:zero``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from itertools import pairwise
from typing import Any

from oci.evaluation.cate_metrics import (
    DEFAULT_N_BOOT,
    PRIMARY_METRICS,
    ZERO_REFERENCE,
    aggregate_pooled_skill,
    holm_adjust,
    paired_difference,
    summarize,
    to_markdown,
)

PRIMARY_ESTIMAND = "true_ite"
PRIMARY_CELL = "primary"
EQUITY_ESTIMANDS = frozenset({"equity_ses_low", "equity_ses_high"})
#: Interval metrics, reported in their own table for the methods that give intervals.
INTERVAL_METRICS = ("ate_covered", "ate_ci_width", "ate_estimate_abs", "cate_coverage", "cate_interval_width")
#: Metrics highlighted for SES-barrier equity strata.
EQUITY_METRICS = ("cate_rmse", "ate_bias", "ate_abs", "pred_mean", "false_het_sd")
#: Context sizes up to the first edge keep their own label; larger sizes fall in ``(lo, hi]`` buckets.
CONTEXT_SIZE_EDGES = (800, 2000, 5000, 10000, 20000)

_MECHANISM_FAMILY = {
    "V1": "V", "V2": "V", "V3": "V", "V4": "V", "V5": "V",
    "S1": "S", "S2": "S", "S3": "S",
    "L1": "L", "L2": "L", "L3": "L", "L4": "L", "L5": "L", "L6": "L",
    "E1": "E1",
    "E2": "E2",
    "P1_burst": "P1_burst",
    "P2_dropout": "P2_dropout",
    "P2_pro_only": "P2_dropout",
    "P3_cross": "P3_cross",
}


def context_size_label(n: int | None) -> str:
    """``n{n}`` for a context size up to 800; else ``n{lo+1}-{hi}`` for the ``(lo, hi]`` bucket of
    :data:`CONTEXT_SIZE_EDGES` that holds it, or ``n{last+1}+`` above the last edge."""

    if n is None:
        return "nNone"
    n = int(n)
    if n <= CONTEXT_SIZE_EDGES[0]:
        return f"n{n}"
    for lo, hi in pairwise(CONTEXT_SIZE_EDGES):
        if n <= hi:
            return f"n{lo + 1}-{hi}"
    return f"n{CONTEXT_SIZE_EDGES[-1] + 1}+"


def _label_order(label: str) -> float:
    """Sort value of a :func:`context_size_label`: its size, upper bound, or lower bound plus a half."""

    body = label.removeprefix("n")
    head, sep, tail = body.partition("-")
    if sep and tail.isdigit():
        return float(tail)
    if body.endswith("+") and body[:-1].isdigit():
        return float(body[:-1]) + 0.5
    return float(head) if head.isdigit() else -1.0


def mechanism_family(mechanism: str | None) -> str | None:
    if not mechanism:
        return None
    return _MECHANISM_FAMILY.get(str(mechanism))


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
    fam = mechanism_family(record.get("dgp_mechanism"))

    if estimand == PRIMARY_ESTIMAND and cell == PRIMARY_CELL:
        size = context_size_label(n)
        keys = [f"{arm}", f"{arm}/{gen}", f"{arm}/{gen}/{size}", f"{arm}:size:{size}"]
        if fam is not None:
            keys.append(f"{arm}:mech:{fam}")
        return keys
    if estimand in EQUITY_ESTIMANDS and cell == PRIMARY_CELL:
        keys = [f"{estimand}:{arm}"]
        if fam in ("E1", "E2", "P1_burst", "P2_dropout", "P3_cross"):
            keys.append(f"{estimand}:{arm}:mech:{fam}")
        return keys
    prefix = "" if estimand == PRIMARY_ESTIMAND else f"{estimand}:"
    return [f"{prefix}{arm}:{cell}", f"{prefix}{arm}:{cell}/{gen}"]


def _sort_key(key: str) -> tuple[Any, ...]:
    """Primary groups (arm, generator, size), size buckets, mechanism families, secondary cells, then equity
    strata."""

    if key.startswith(("equity_ses_low:", "equity_ses_high:")):
        return (4, key, "", "", "", -1)
    if ":outcome:" in key:
        arm, _, otype = key.partition(":outcome:")
        return (1, "", arm, f"outcome:{otype}", "", -1)
    if ":size:" in key:
        arm, _, label = key.partition(":size:")
        return (1, "", arm, "", "", _label_order(label))
    if ":mech:" in key:
        arm, _, fam = key.partition(":mech:")
        return (1, "", arm, fam, "", -1)
    labels = key.split(":")
    estimand = labels[0] if len(labels) == 3 else ""
    head = labels[-1].split("/")
    arm = labels[-2] if len(labels) > 1 else head[0]
    cell = head[0] if len(labels) > 1 else ""
    gen = head[1] if len(head) > 1 else ""
    n = head[2] if len(head) > 2 else ""
    size = _label_order(n) if n.startswith("n") else -1
    bucket = 2 if len(labels) > 1 else 0
    return (bucket, estimand, arm, cell, gen, size)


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
            otypes = {str(r.get("outcome_type", "binary")) for r in mine}
            rmse_metric = "cate_nrmse" if (len(otypes) > 1 or any(ot != "binary" for ot in otypes)) else "cate_rmse"
            tests[f"P1:{label_prefix}{model}"] = aggregate_pooled_skill(mine, n_boot=n_boot, null_value=0.0)
            if comparator and comparator != model:
                tests[f"P2:{label_prefix}{model}"] = paired_difference(
                    rows, model, comparator, rmse_metric, n_boot=n_boot
                )
            tests[f"P4:{label_prefix}{model}"] = paired_difference(
                rows, model, ZERO_REFERENCE, rmse_metric, n_boot=n_boot
            )
        out[arm] = tests
    return out


def summarize_run(
    records: Sequence[Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
) -> dict[str, Any]:
    outcome_types = {str(r.get("outcome_type", "binary")) for r in records}
    multi_outcome = len(outcome_types) > 1 or any(ot != "binary" for ot in outcome_types)
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        for key in _group_keys(record):
            groups.setdefault(key, []).append(record)
        if multi_outcome and is_primary(record):
            arm = record.get("arm")
            otype = str(record.get("outcome_type", "binary"))
            groups.setdefault(f"{arm}:outcome:{otype}", []).append(record)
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
        is_equity = key.startswith(("equity_ses_low:", "equity_ses_high:"))
        metrics = EQUITY_METRICS if is_equity else PRIMARY_METRICS
        lines += [f"## {key}", "", to_markdown(table, metrics=metrics), ""]
        if not is_equity and ":" not in key:
            with_intervals = {m: e for m, e in table.items() if any(e.get(k) for k in INTERVAL_METRICS)}
            if with_intervals:
                lines += [f"Intervals ({key}): ATE interval coverage of the context rows' mean true ITE, "
                          "and per-patient CATE interval coverage of the query rows' true ITE.", "",
                          to_markdown(with_intervals, metrics=INTERVAL_METRICS), ""]
    return "\n".join(lines).rstrip()


def unsealed_report(
    payload: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
) -> tuple[str, dict[str, Any]]:
    """Unsealed report for the single sealed test run (``sealed_2026-12-09``)."""

    run_kind = str(payload.get("run_kind", "sealed_2026-12-09"))
    summary = payload.get("summary")
    if summary is None:
        summary = summarize_run(payload["records"], payload["methods_spec"], n_boot=n_boot)
    report_md = markdown_run(summary, title=f"Sealed test results: {run_kind}")
    report = {
        "run_kind": run_kind,
        "primary": summary.get("primary", {}),
        "summary": summary,
    }
    return report_md, report
