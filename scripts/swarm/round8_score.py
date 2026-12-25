"""Prespecified Round 8 contrasts and decision. Called only after output lock."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from scripts.swarm import round7_score as metrics
from scripts.swarm.round8_evidence import DOC, dump
from scripts.swarm.round8_factual import (
    METHODS,
    MODES,
    ROOT,
    TEST_WIDE,
    canonical,
    fingerprint,
    planned_methods,
    require,
    sha,
)

PRIMARY = ("off", "sequence")
CONTRASTS = (
    PRIMARY,
    ("off", "presence"),
    ("presence", "bag"),
    ("bag", "sequence"),
    ("off", "bag"),
)
if TEST_WIDE:
    CONTRASTS += (("off", "wide"),)


def _validate_pairs(pairs):
    from scripts.swarm.round8_trial import validate_population, validate_roster

    validate_roster([i for i, _, _, _ in pairs])
    validate_population([(i, s, t) for i, s, t, _ in pairs])
    for info, s, t, pp in pairs:
        require(
            fingerprint(dataclasses.asdict(t)) == info["target"]
            and t.study_id == info["study_id"]
            and t.metadata["law_id"] == info["law"]
            and t.metadata["family_id"] == info["family"]
            and t.metadata["evaluation_group"] == info["group"],
            "Altered truth binding",
        )
        require(
            s.input_digest() == info["key"]
            and set(pp) == set(planned_methods(info["group"])),
            "Missing or mispaired fit",
        )


def _same(a, b):
    """Exact equality of returned estimates, decisions, warnings and OOF arrays."""
    if a.digest("input", "v35") != b.digest("input", "v35"):
        return False
    for k in (
        "selected_alpha",
        "query_positivity_supported",
        "followup_unsupported_query_mask",
        "query_joint_advisory",
        "query_joint_warning",
        "query_empty_pair_warning",
        "unassessed_small_cell_warning",
        "observed_empty_arm_present",
        "discrete_zero_cell_violation",
        "sparse_outcome_warning",
        "zero_influence_warning",
        "tmle_boundary_infeasible",
        "_oof_audit_arrays",
    ):
        if canonical(a.extra.get(k)) != canonical(b.extra.get(k)):
            return False
    return True


def _trace(p):
    d = p.extra["encounters"]
    folds = d["folds"]
    w = p.extra.get("wide_screen", [])
    nested = [
        d for f in p.extra.get("fold_activity", []) for d in f["inner_encounter_widths"]
    ]
    record = {
        "assignment_assessed": p.extra.get("query_positivity_supported") is not None,
        "followup_assessed": p.extra.get("followup_unsupported_query_mask") is not None,
        "inner_nonzero_maps": sum(sum(width.values()) > 0 for width in nested),
        "inner_sequence_maps": sum(width["sequence"] > 0 for width in nested),
        "inner_encounter_maps": sum(
            f["inner_encounter_maps"] for f in p.extra.get("fold_activity", [])
        ),
        "encounter_status": d["inactive_reason"] or "active",
        "encounter_folds": sum(sum(f["widths"].values()) > 0 for f in folds),
        "wide_reduced_folds": sum(f["selected"] < f["input"] for f in w),
        "wide_mean_dimensions": float(np.mean([f["selected"] for f in w]))
        if w
        else None,
    }
    for key in ("context", "query"):
        for field, x in d[key].items():
            record[f"{key}_{field}"] = x
    for tag in ("presence", "bag", "sequence"):
        record[f"diag_{tag}"] = d["diagnostic_widths"][tag]
        record[f"folds_{tag}"] = sum(f["widths"][tag] > 0 for f in folds)
        record[f"total_columns_{tag}"] = sum(f["widths"][tag] for f in folds)
    return record


def _by_feed(info, s, t, pp):
    if s.histories_q is None:
        return []
    # Existence of a feed differs from completeness of an observed code list.
    buckets = {"missing": [], "empty": [], "populated": []}
    for i, h in enumerate(s.histories_q):
        key = (
            "missing"
            if h.encounters is None
            else ("populated" if h.encounters else "empty")
        )
        buckets[key].append(i)
    training = pp["off"].extra["encounters"]["context"]
    result = []
    for m in MODES:
        p = pp[m]
        tr, follow, _ = metrics._warnings(p, s.n_q)
        gap = np.asarray(t.metadata["unsupported_q_mask"])
        for label, ix in buckets.items():
            if not ix:
                continue
            eligible = info["group"] != "structural" and not p.extra["abstained"]
            err = p.cate[ix] - t.cate_q[ix] if eligible else None
            result.append(
                {
                    "law": info["law"],
                    "group": info["group"],
                    "draw": info["draw"],
                    "method": m,
                    "feed": label,
                    "n": len(ix),
                    "training_n": training[label],
                    "query_only_feed_state": training[label] == 0,
                    "prevalence_change": len(ix) / s.n_q - training[label] / s.n_ctx,
                    "eligible": eligible,
                    "unsupported": int(gap[ix].sum()),
                    "tp": int(((tr | follow) & gap)[ix].sum()),
                    "fp": int(((tr | follow) & ~gap)[ix].sum()),
                    "scaled_pehe": metrics._rmse(err) / t.outcome_scale
                    if eligible
                    else None,
                    "scaled_bias": float(err.mean() / t.outcome_scale)
                    if eligible
                    else None,
                }
            )
    return result


def _context_for_arithmetic(t):
    """Promote before computing the reference arm difference, after hash checks.

    NumPy may subtract two valid float32 arm means at their original
    precision, breaking the double precision accounting identity. Keep the
    original truth and its binding unchanged.
    """
    md = dict(t.metadata)
    for name in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx"):
        if name in md:
            md[name] = np.asarray(md[name], dtype=np.float64)
    return dataclasses.replace(t, metadata=md)


def _paired(info, s, t, pp, reference, candidate):
    # Use exactly the same pairwise loss, safety and release definitions at
    # every step. The two generic slots are relabelled before publication.
    both, pair = metrics.paired(
        info,
        s,
        _context_for_arithmetic(t),
        {"reference": pp[reference], "candidate": pp[candidate]},
    )
    pair.update(
        base=reference,
        added=candidate,
        identical=_same(pp[reference], pp[candidate]),
        changed_population=bool(
            pair["comparable"] and pp[reference].ate != pp[candidate].ate
        ),
        changed_conditional=bool(
            pair["comparable"]
            and not np.array_equal(pp[reference].cate, pp[candidate].cate)
        ),
        changed_arms=bool(
            pair["comparable"]
            and any(
                not np.array_equal(getattr(pp[reference], k), getattr(pp[candidate], k))
                for k in ("mu0", "mu1")
            )
        ),
        changed_propensity=bool(
            pair["comparable"]
            and not np.array_equal(
                pp[reference].propensity_q, pp[candidate].propensity_q
            )
        ),
        changed_effect=bool(
            pair["comparable"]
            and (
                pp[reference].ate != pp[candidate].ate
                or not np.array_equal(pp[reference].cate, pp[candidate].cate)
            )
        ),
        attached_sequence=any(
            f["widths"]["sequence"] > 0
            for f in pp[candidate].extra["encounters"]["folds"]
        ),
        estimates_changed=pp[reference].digest("input", "v35")
        != pp[candidate].digest("input", "v35"),
    )
    for r, m in zip(both, (reference, candidate), strict=True):
        r["method"] = m
    return both, pair


def _leave_out(pairs, groups, field):
    keys = sorted({r["law"] for r in pairs if r["group"] in groups})
    if len(keys) < 2:
        return []
    result = []
    for key in keys:
        e = metrics.endpoint([r for r in pairs if r["law"] != key], groups, field)
        result.append(
            {
                "omitted": key,
                "delta": e["delta"],
                "complete": e["complete"],
                "represented": e["represented_laws"],
            }
        )
    return result


def _mcse_guard(endpoint):
    # Keep the earlier descriptive mean on represented laws only. A law
    # missing all its pairs precludes an SE for the prespecified law mix.
    if any(x["paired"] < 2 for x in endpoint["laws"]):
        endpoint["conditional_mcse"] = None
    return endpoint


def analyze(pairs, checks, safeguards):
    from scripts.swarm.round8_trial import N_JOBS

    _validate_pairs(pairs)
    observed = {}
    differences = []
    by_feed = []
    for info, s, t, pp in pairs:
        for reference, candidate in CONTRASTS:
            if candidate == "wide" and info["group"] != "control":
                continue
            rows, delta = _paired(info, s, t, pp, reference, candidate)
            for m, row in zip((reference, candidate), rows, strict=True):
                key = info["key"], m
                row.update(_trace(pp[m]))
                require(
                    canonical(row) == canonical(observed.setdefault(key, row)),
                    "Inconsistent paired cell",
                )
            differences.append(delta)
        by_feed.extend(_by_feed(info, s, t, pp))
    rows = list(observed.values())
    require(len(rows) == N_JOBS, "Unexpected number of scores")
    contrasts = {}
    primary = None
    for base, added in CONTRASTS:
        change = [x for x in differences if (x["base"], x["added"]) == (base, added)]
        local = [
            {**r, "method": "reference" if r["method"] == base else "candidate"}
            for r in rows
            if r["method"] in (base, added)
            and (added != "wide" or r["group"] == "control")
        ]
        if added == "wide":
            result = {
                "endpoints": {
                    k: metrics.endpoint(change, *v)
                    for k, v in metrics.ENDPOINTS.items()
                    if k.startswith("control_")
                }
            }
            result["summary"] = {
                name: metrics.summarize([r for r in local if r["method"] == name])
                for name in ("reference", "candidate")
            }
        else:
            comparison = metrics.decision(
                local, change, {"reference": checks[base], "candidate": checks[added]}
            )
            result = {k: comparison[k] for k in ("endpoints", "summary", "changes")}
            result["sensitivity"] = {
                k: _leave_out(change, *v) for k, v in metrics.ENDPOINTS.items()
            }
            if (base, added) == PRIMARY:
                primary = comparison
        for endpoint in result["endpoints"].values():
            _mcse_guard(endpoint)
        result.update(
            base=base,
            changed_released_effects=sum(x["changed_effect"] for x in change),
            changed_with_sequence_columns=sum(
                x["changed_effect"] and x["attached_sequence"] for x in change
            ),
            added=added,
            paired_studies=len(change),
            different=sum(not x["identical"] for x in change),
            changed_output=sum(x["estimates_changed"] for x in change),
        )
        contrasts[added + "_vs_" + base] = result
    require(primary is not None, "Missing primary comparison")
    controls = [
        x for x in differences if x["group"] == "control" and x["added"] != "wide"
    ]
    gates = {
        **primary["gates"],
        "identical_controls": bool(controls and all(x["identical"] for x in controls)),
        "additional_checks": safeguards["passed"],
        "sequence_activation": contrasts["sequence_vs_bag"][
            "changed_with_sequence_columns"
        ]
        > 0,
    }
    decision = {
        "contrasts": contrasts,
        "primary": "sequence_vs_off",
        "summary": {
            m: metrics.summarize([r for r in rows if r["method"] == m]) for m in METHODS
        },
        "public": checks,
        "gates": gates,
        "provisional_switch": all(gates.values()),
        "failed_gates": [name for name, v in gates.items() if not v],
        "jobs": len(rows),
        "cases": len(pairs),
    }
    return rows, differences, by_feed, decision


def render(pairs, folder: Path, *, prediction_commit, freeze, source):
    from scripts.swarm.round8_probes import validate_public
    from scripts.swarm.round8_safeguards import validate_safeguards

    public = ROOT / DOC / "public"
    checks = validate_public(
        json.loads((public / "probes.json").read_bytes()),
        json.loads((ROOT / DOC / "lock.json").read_bytes()),
    )
    safeguards = validate_safeguards(
        json.loads((public / "safeguards.json").read_bytes())
    )
    rows, differences, by_feed, decision = analyze(pairs, checks, safeguards)
    decision.update(
        prediction_commit=prediction_commit,
        frozen_sha256=freeze,
        source_commit=source,
        public_sha256=sha(public / "probes.json"),
        safeguards_sha256=sha(public / "safeguards.json"),
    )
    folder.mkdir(exist_ok=False)
    metrics.write_csv(folder / "cells.csv", rows)
    metrics.write_csv(folder / "paired.csv", differences)
    metrics.write_csv(folder / "laws.csv", metrics.law_summaries(rows))
    metrics.write_csv(folder / "query_feed.csv", by_feed)
    dump(folder / "summary.json", json.loads(canonical(decision)))
