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

Secondary breakdowns (``groups``) per source by tag, DL bucket, P bucket, and context
size; the in-prior versus held-out gap compares a model's last training-time
``eval_cate_rmse`` (its run's ``metrics.jsonl``) with its held-out ``cate_rmse``.
Designer and challenger feedback (:func:`feedback_markdown`) holds only these group
aggregates, never spec contents, hashes, or cohort identifiers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from oci.evaluation.cate_metrics import (
    DEFAULT_N_BOOT,
    PRIMARY_METRICS,
    aggregate_pooled_skill,
    holm_adjust,
    paired_difference,
    paired_pooled_skill_difference,
    summarize,
    to_markdown,
)

SOURCES = ("tabular", "heldout")
#: Metrics of the breakdown groups (the per-source overall group has every metric).
GROUP_METRICS = ("pooled_het_skill", "het_skill", "centered_rmse", "cate_rmse", "ate_abs", "spearman")
FEEDBACK_METRICS = ("pooled_het_skill", "cate_rmse", "ate_abs", "spearman")
STANDARD = "standard"


def is_primary(record: Mapping[str, Any]) -> bool:
    return (record.get("estimand", "true_ite") == "true_ite"
            and (record.get("dgp_cell") or "primary") == "primary")


def annotate(records: Sequence[Mapping[str, Any]], spec_index: Mapping[str, Mapping[str, Any]] | None = None
             ) -> list[dict[str, Any]]:
    index = spec_index or {}
    out = []
    for record in records:
        row = dict(record)
        if row.get("generator") == "tabular":
            row["source"] = "tabular"
            row["tag"] = row.get("dgp_tag")
            row["dl_bucket"] = row.get("dgp_dl_bucket")
            row["p_bucket"] = row.get("dgp_p_bucket")
        else:
            row["source"] = "heldout"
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
            if "eval_cate_rmse" in row:
                last = row
        if last is not None:
            out[entry["name"]] = {k: v for k, v in last.items()
                                  if k == "step" or (k.startswith("eval_") and isinstance(v, (int, float)))}
    return out


def summarize_round(
    records: Sequence[Mapping[str, Any]],
    methods_spec: Mapping[str, Any],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    spec_index: Mapping[str, Mapping[str, Any]] | None = None,
    repo_root: Path | None = None,
    label: str = "",
) -> dict[str, Any]:
    rows = annotate([r for r in records if is_primary(r)], spec_index)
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
            tests[f"E1:{model}"] = aggregate_pooled_skill(model_rows, n_boot=n_boot, null_value=0.0)
            if comparator:
                tests[f"E2:{model}"] = paired_pooled_skill_difference(mine, model, comparator, n_boot=n_boot)
        for current, previous in models[source]["pairs"]:
            tests[f"G1:{current}-{previous}"] = paired_pooled_skill_difference(mine, current, previous, n_boot=n_boot)
            tests[f"G2:{current}-{previous}"] = paired_difference(mine, current, previous, "cate_rmse", n_boot=n_boot)
        endpoints[source] = tests
    adjusted = holm_adjust({f"{s}|{k}": v.get("p_value") for s, tests in endpoints.items() for k, v in tests.items()})
    for source, tests in endpoints.items():
        for key, value in tests.items():
            value["p_holm"] = adjusted[f"{source}|{key}"]
    groups: dict[str, Any] = {}
    for source in SOURCES:
        mine = [r for r in rows if r["source"] == source]
        if not mine:
            continue
        groups[source] = summarize(mine, n_boot=n_boot)
        for field, prefix in (("tag", "tag"), ("dl_bucket", "dl"), ("p_bucket", "p"), ("n_ctx", "n")):
            values = sorted({str(r.get(field)) for r in mine if r.get(field) is not None})
            for value in values:
                subset = [r for r in mine if str(r.get(field)) == value]
                groups[f"{source}:{prefix}:{value}"] = summarize(subset, metrics=GROUP_METRICS, n_boot=n_boot)
    in_prior = _in_prior(methods_spec, repo_root)
    gap: dict[str, Any] = {}
    for name, metrics in in_prior.items():
        for source in SOURCES:
            entry = groups.get(source, {}).get(name)
            held = (entry or {}).get("cate_rmse", {}).get("mean") if entry else None
            if held is not None and "eval_cate_rmse" in metrics:
                gap[name] = {"in_prior_cate_rmse": metrics["eval_cate_rmse"], "heldout_cate_rmse": held,
                             "gap": held - float(metrics["eval_cate_rmse"])}
    return {"label": label, "round": methods_spec.get("round"), "comparators": comparators,
            "endpoints": endpoints, "groups": groups, "in_prior": in_prior, "in_prior_gap": gap}


def _fmt(value: Any, digits: int = 4) -> str:
    return "—" if value is None else f"{float(value):.{digits}f}"


def _endpoint_table(tests: Mapping[str, Mapping[str, Any]]) -> str:
    lines = ["| Endpoint | Cohorts | Clusters | Mean [95% CI] | p | p (Holm) |", "|---|---:|---:|---|---:|---:|"]
    for key, value in tests.items():
        ci = f"{_fmt(value.get('mean'))} [{_fmt(value.get('ci_low'))}, {_fmt(value.get('ci_high'))}]"
        lines.append(f"| {key} | {value.get('cohorts', 0)} | {value.get('clusters', 0)} | {ci} | "
                     f"{_fmt(value.get('p_value'))} | {_fmt(value.get('p_holm'))} |")
    return "\n".join(lines)


def markdown_round(summary: Mapping[str, Any], *, title: str) -> str:
    lines = [f"# {title}", ""]
    comps = summary.get("comparators") or {}
    if comps:
        lines += ["Comparators: " + ", ".join(f"{s} `{c}`" for s, c in comps.items()) + ".", ""]
    for source, tests in (summary.get("endpoints") or {}).items():
        if tests:
            lines += [f"## Endpoints: {source} cohorts", "", _endpoint_table(tests), ""]
    gap = summary.get("in_prior_gap") or {}
    if gap:
        lines += ["## In-prior versus held-out CATE RMSE", "", "| Model | In prior | Held out | Gap |",
                  "|---|---:|---:|---:|"]
        for name, value in gap.items():
            lines.append(f"| {name} | {_fmt(value['in_prior_cate_rmse'])} | {_fmt(value['heldout_cate_rmse'])} | "
                         f"{_fmt(value['gap'])} |")
        lines.append("")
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
        if ":" not in key and key not in SOURCES:
            continue
        rows = {m: e for m, e in table.items() if m in models}
        if not rows:
            continue
        lines += [f"### {key}", "", to_markdown(rows, metrics=FEEDBACK_METRICS), ""]
    return lines


def feedback_markdown(round_number: int, sections: Sequence[tuple[str, Mapping[str, Any]]],
                      methods_spec: Mapping[str, Any], *, audience: str = "designer",
                      submission_counts: Mapping[str, Mapping[str, int]] | None = None) -> str:
    """Aggregates by source, tag, DL bucket, P bucket, and context size for the prior designer
    and the challenger: model and comparator rows only, no spec contents, hashes, or cohorts.

    The designer's version adds the in-prior versus held-out gap; the challenger's adds the
    counts of its submissions by kind and decision (``submission_counts``)."""

    keep = [e["name"] for e in methods_spec.get("methods", []) if e.get("kind") != "baselines"]
    keep += [str(c) for c in (methods_spec.get("comparators") or {}).values()]
    lines = [f"# Prior rounds feedback for the {audience}: round {int(round_number):02d}", "",
             ("Aggregates only (mean and 95% cluster-bootstrap interval per group). Groups: source, "
              "`tag:`, `dl:` (description-length bucket), `p:` (P bucket), `n:` (context size)."), ""]
    for title, summary in sections:
        lines += [f"## {title}", ""]
        lines += _feedback_tables(summary, keep) or ["No scored cohorts.", ""]
        gap = summary.get("in_prior_gap") or {}
        if audience == "designer" and gap:
            lines += ["### In-prior versus held-out CATE RMSE", "", "| Model | In prior | Held out | Gap |",
                      "|---|---:|---:|---:|"]
            lines += [f"| {name} | {_fmt(v['in_prior_cate_rmse'])} | {_fmt(v['heldout_cate_rmse'])} | "
                      f"{_fmt(v['gap'])} |"
                      for name, v in gap.items()]
            lines.append("")
    if audience == "challenger" and submission_counts:
        lines += ["## Submissions", "", "| Kind | Decision | Count |", "|---|---|---:|"]
        for kind, counts in submission_counts.items():
            lines += [f"| {kind} | {reason} | {n} |" for reason, n in sorted(counts.items())]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def progress_markdown(rounds: Sequence[tuple[int, str, Mapping[str, Any]]]) -> str:
    """The progress table: per round and source, every endpoint of the round's scored split
    (``rounds``: ``(round, split label, summary)``)."""

    lines = ["# Prior rounds progress", "",
             "| Round | Split | Source | Endpoint | Cohorts | Mean [95% CI] | p (Holm) |",
             "|---:|---|---|---|---:|---|---:|"]
    for round_number, split, summary in rounds:
        for source, tests in (summary.get("endpoints") or {}).items():
            for key, value in tests.items():
                ci = f"{_fmt(value.get('mean'))} [{_fmt(value.get('ci_low'))}, {_fmt(value.get('ci_high'))}]"
                lines.append(f"| {round_number} | {split} | {source} | {key} | {value.get('cohorts', 0)} | {ci} | "
                             f"{_fmt(value.get('p_holm'))} |")
    if len(lines) == 4:
        lines.append("| — | — | — | no scored rounds | 0 | — | — |")
    return "\n".join(lines)


def reserve_trajectory(rounds: Sequence[tuple[int, Mapping[str, Any]]]) -> str:
    """The reserve progress curve: per round, each model's pooled heterogeneity skill per source."""

    lines = ["# Reserve trajectory (unsealed)", "",
             "| Round | Source | Model | Cohorts | pooled_het_skill [95% CI] | cate_rmse [95% CI] |",
             "|---:|---|---|---:|---|---|"]
    for round_number, summary in rounds:
        for source in SOURCES:
            table = (summary.get("groups") or {}).get(source) or {}
            for method, entry in table.items():
                if entry.get("reference"):
                    continue
                skill = entry.get("pooled_het_skill") or {}
                rmse = entry.get("cate_rmse") or {}
                lines.append(
                    f"| {round_number} | {source} | {method} | {entry.get('cohorts', 0)} | "
                    f"{_fmt(skill.get('mean'))} [{_fmt(skill.get('ci_low'))}, {_fmt(skill.get('ci_high'))}] | "
                    f"{_fmt(rmse.get('mean'))} [{_fmt(rmse.get('ci_low'))}, {_fmt(rmse.get('ci_high'))}] |")
    return "\n".join(lines)
