"""Round 8 commitments and independent checks on recorded estimator activity."""

from __future__ import annotations

import json
import re

import numpy as np

from scripts.swarm import round7_evidence as common
from scripts.swarm.round8_factual import ENV, ROOT, SEED, SETTINGS, canonical, require

# Shared provenance and V3.5 model checks. The Round 7 launcher remains retired.
activation_check = common.activation_check
additions = common.additions
check_imports = common.check_imports
dump = common.dump
encoder = common.encoder
git_files = common.git_files
inventory = common.inventory
live_head = common.live_head
match = common.match

DOC = "docs/swarm/round8"
EVIDENCE = f"{DOC}/evidence"
LOCK = f"{DOC}/lock.json"
WORKER = "scripts/swarm/round8_factual.py"
SCOPE = ("oci", "benchmarks", "scripts", "tests", DOC, "pyproject.toml")
LAUNCH = {f"{EVIDENCE}/{fname}" for fname in ("seal.json", "authorization.json")}
SUITE = "adv_r8_sealed"
GENERATOR = "benchmarks/swarm_bench_v1/adversarial_healthcare_r8_dgps.py"
PRIVATE_PATHS = {
    GENERATOR,
    "tests/test_adversarial_healthcare_r8_dgps.py",
    *(
        f"{DOC}/{name}"
        for name in (
            "design.md",
            "check_truth.py",
            "honesty.md",
            "truth_checks.txt",
            "honesty.sha256",
        )
    ),
}


def validate_source(repo, revision, root=ROOT):
    """Source tree contains exactly the tracked, scoped files in this revision."""
    expected = git_files(repo, revision, *SCOPE)
    files = inventory(root)
    match(files, expected, "source export")
    if root == ROOT:
        check_imports(root)
    return files


def software():
    return {**common.software(), "worker_environment": ENV}


def validate_private(private_files, manifest):
    require(
        set(private_files) == PRIVATE_PATHS
        and all(
            isinstance(x, str) and re.fullmatch("[0-9a-f]{64}", x)
            for x in (*private_files.values(), manifest)
        ),
        "Invalid independent commitments",
    )


def lock_record(private_files, manifest):
    validate_private(private_files, manifest)
    return {
        "suite": SUITE,
        "software": software(),
        "encoder": encoder(),
        "settings": SETTINGS,
        "seed": SEED,
        "generator_files": private_files,
        "manifest": manifest,
    }


def locked(repo, revision, *, check_runtime):
    """The estimator lock predates the first disclosure of private generator files."""
    files = validate_source(repo, revision)
    lock = json.loads((ROOT / LOCK).read_bytes())
    private = lock["generator_files"]
    validate_private(private, lock["manifest"])
    estimator = additions(repo, revision, private)
    original = git_files(repo, estimator, *SCOPE)
    require(not (private.keys() & original.keys()), "Private files at estimator lock")
    match(files, {**original, **private}, "two-stage lock")
    if check_runtime:
        require(
            canonical(lock) == canonical(lock_record(private, lock["manifest"])),
            "Changed model, settings or environment",
        )
    return {"source": revision, "estimator": estimator, "files": files, "lock": lock}


WORKER_PATHS = common.WORKER_PATHS | {
    WORKER,
    "oci/swarm_pipeline/encounter_features.py",
    "oci/swarm_pipeline/encounter_splits.py",
    "oci/swarm_pipeline/wide_screen.py",
}


def worker_files(files):
    subset = {k: v for k, v in files.items() if k in WORKER_PATHS}
    require(subset.keys() == WORKER_PATHS, "Incomplete source in factual worker")
    return subset


def counts(histories, n):
    available = [h.encounters for h in (histories or ()) if h.encounters is not None]
    return {
        "missing": n - len(available),
        "empty": available.count(()),
        "populated": len(available) - available.count(()),
        "visits": sum(map(len, available)),
    }


def _widths(d, mode, active):
    tags = ("presence", "bag", "sequence")
    allowed = {"off": 0, "presence": 1, "bag": 2, "sequence": 3}[mode] if active else 0
    require(
        d.keys() == set(tags)
        and all(
            type(d[k]) is int and 0 <= d[k] <= (limit if i < allowed else 0)
            for i, (k, limit) in enumerate(zip(tags, (24, 25, 43), strict=True))
        ),
        "Unexpected attached encounter widths",
    )
    return sum(d.values())


def _reconstruct(histories, mode, enabled):
    # Refit from original patients outside the worker. An unchanged total
    # cannot establish whether any chronology columns reached the model.
    from oci.swarm_pipeline.encounter_features import fit_encounter_features

    groups = ()
    if enabled and mode != "off" and histories:
        groups = fit_encounter_features(tuple(histories), mode=mode).groups
    return {tag: groups.count(tag) for tag in ("presence", "bag", "sequence")}


def _encounter_trace(s, p, settings, folds, early):
    mode = settings["encounter_mode"]
    t = p.extra.get("encounters")
    ctx = counts(s.histories_ctx, s.n_ctx)
    query = counts(s.histories_q, s.n_q)
    require(
        isinstance(t, dict)
        and set(t)
        == {"context", "query", "mode", "diagnostic_widths", "folds", "inactive_reason"}
        and t["mode"] == mode
        and canonical(t["context"]) == canonical(ctx)
        and canonical(t["query"]) == canonical(query),
        "Incorrect reported encounter mode or population",
    )
    observed = ctx["missing"] < s.n_ctx
    prepared = observed and min(s.A_ctx.sum(), s.n_ctx - s.A_ctx.sum()) >= 4
    _widths(t["diagnostic_widths"], mode, prepared)
    require(
        t["diagnostic_widths"] == _reconstruct(s.histories_ctx, mode, prepared),
        "Diagnostic map differs from context replay",
    )
    records = t["folds"]
    expected = len(folds) if mode != "off" and not early else 0
    require(
        type(records) is list and len(records) == expected,
        "Missing or spurious encounter fit",
    )
    fitted = 0
    for k, actual in enumerate(p.extra.get("fold_activity", [])):
        count = actual["inner_encounter_maps"]
        widths = actual["attached_widths"]
        nested = actual["inner_encounter_widths"]
        require(
            type(nested) is list and len(nested) == count, "Missing inner dimensions"
        )
        for item in nested:
            _widths(item, mode, observed)
        expected_tiers = (
            records[k]["widths"]
            if records
            else dict.fromkeys(("presence", "bag", "sequence"), 0)
        )
        expected = sum(expected_tiers.values())
        require(
            canonical(actual["attached_encounter_tiers"]) == canonical(expected_tiers),
            "Attached encounter terms disagree with emitted tiers",
        )
        expect_maps = records and records[k]["training"]["missing"] < len(folds[k])
        require(
            set(widths) == {"manual", "encounter"}
            and all(type(n) is int and n >= 0 for n in widths.values())
            and widths["encounter"] == expected
            and type(count) is int
            and (count >= 2 if expect_maps else count == 0),
            "Recorded map and actual training design disagree",
        )
    for k, rec in enumerate(records):
        tr = folds[k]
        hs = None if s.histories_ctx is None else [s.histories_ctx[i] for i in tr]
        tally = counts(hs, len(tr))
        seen = tally["missing"] < len(tr)
        width = _widths(rec["widths"], mode, seen)
        require(
            rec["widths"] == _reconstruct(hs, mode, seen),
            "Encounter tier widths differ from training replay",
        )
        fitted += width
        reason = (
            None
            if width
            else ("no_variable_outer_features" if seen else "no_training_feed")
        )
        require(
            type(rec["fold"]) is int
            and rec["fold"] == k
            and canonical(rec["training"]) == canonical(tally)
            and rec["inactive_reason"] == reason,
            "Split or training-feed mismatch",
        )
    reason = None
    if mode == "off":
        reason = "disabled"
    elif early:
        reason = "withheld_before_fitting"
    elif not observed:
        reason = "no_training_feed"
    elif not fitted:
        reason = "no_variable_outer_features"
    require(t["inactive_reason"] == reason, "Incorrect encounter activation status")


def check_fitted_components(s, p, settings):
    from oci.swarm_pipeline.unified_v3 import _swap_symmetric_folds

    common.check_fitted_components(s, p, settings)
    n_min = min(int(s.A_ctx.sum()), s.n_ctx - int(s.A_ctx.sum()))
    k = settings["n_folds"] if n_min >= 20 else (3 if n_min >= 10 else 2)
    early = (
        p.extra["point_estimate_withheld"]
        and p.extra["abstention_reason"] != "treatment_positivity_violation"
    )
    folds = []
    if not early:
        idx = _swap_symmetric_folds(s.A_ctx, k, SEED + 17)
        folds = [np.flatnonzero(idx != j) for j in range(k)]
    _encounter_trace(s, p, settings, folds, early)
    screen = p.extra.get("wide_screen")
    if not settings["use_wide_screen"]:
        require(screen is None, "Unexpected additional screening")
        return
    require(
        type(screen) is list and len(screen) == len(folds), "Missing screening record"
    )
    for j, entry in enumerate(screen):
        reason = entry["reason"]
        require(
            entry["fold"] == j
            and type(entry["input"]) is int
            and type(entry["selected"]) is int
            and entry["selected"]
            == p.extra["fold_activity"][j]["attached_widths"]["manual"]
            and s.d_manual <= entry["input"] <= 2 * s.d_manual
            and 0 < entry["selected"] <= entry["input"]
            and reason
            in ("narrow", "small", "weak", "unstable", "diffuse", "survival", "reduced")
            and (reason == "reduced" or entry["selected"] == entry["input"]),
            "Invalid screening activity",
        )
