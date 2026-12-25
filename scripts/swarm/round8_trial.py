"""Coordinator for a single prospectively locked Round 8 comparison.

Prepare and launch require consecutive clean commits. No simulation modules
are loaded by the launch path, and no estimator runs during scoring. Run from
a clean scoped Git archive with an isolated interpreter (-I -B).
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import lzma
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.swarm.round8_evidence import (
    DOC,
    EVIDENCE,
    LAUNCH,
    SUITE,
    WORKER,
    activation_check,
    additions,
    check_fitted_components,
    check_imports,
    dump,
    git_files,
    inventory,
    live_head,
    locked,
    match,
    worker_files,
)
from scripts.swarm.round8_factual import (
    ENV,
    METHODS,
    ROOT,
    SEED,
    SETTINGS,
    activity,
    canonical,
    export_input,
    fingerprint,
    load_input,
    planned_methods,
    read_prediction,
    require,
    sha,
    stripped,
)

GROUPS = {"null": 3, "powered": 4, "weak": 1, "structural": 2, "control": 2}
DRAWS = tuple(range(8))
N_CASES = sum(GROUPS.values()) * len(DRAWS)
N_JOBS = sum(len(planned_methods(g)) * n for g, n in GROUPS.items()) * len(DRAWS)


def now():
    return datetime.now(UTC).isoformat()


def validate_case(s, t, law, draw):
    anon = stripped(s)
    md = t.metadata
    ident = bool(md["identifiable"])
    group = md["evaluation_group"]
    require(
        t.study_id == s.study_id
        and t.n_ctx == s.n_ctx
        and t.n_q == s.n_q
        and t.outcome_type == s.outcome_type
        and t.modality == s.modality
        and t.horizon == s.rmst_horizon
        and t.tier == SUITE
        and 800 <= s.n_ctx <= 1200
        and 200 <= s.n_q <= 320
        and draw in DRAWS,
        "Unexpected study schema",
    )
    require(
        md["law_id"] == law
        and md["split"] == "sealed_eval"
        and group in GROUPS
        and isinstance(law, str)
        and bool(law)
        and isinstance(md["family_id"], str)
        and bool(md["family_id"])
        and isinstance(s.study_id, str)
        and bool(s.study_id)
        and all(
            isinstance(md[field], (bool, np.bool_))
            for field in (
                "identifiable",
                "structural_positivity_violation",
                "structural_followup_violation",
            )
        )
        and ident == (group != "structural")
        and s.modality == ("tabular_only" if group == "control" else "multimodal"),
        "Wrong law or group",
    )
    if s.modality == "multimodal":
        require(
            s.histories_ctx is not None
            and s.histories_q is not None
            and any(h.notes for h in s.histories_ctx)
            and any(h.notes for h in s.histories_q)
            and any(h.encounters for h in s.histories_ctx)
            and any(h.encounters for h in s.histories_q)
            and s.d_manual > 0,
            "Missing multimodal inputs",
        )
    else:
        require(
            s.histories_ctx is None and s.histories_q is None, "Unexpected histories"
        )
    require(
        all(
            isinstance(flag, (bool, np.bool_))
            for flag in (t.is_null_cate, t.is_exact_zero_effect)
        ),
        "Non-Boolean null labels",
    )
    if group == "control":
        require(
            bool(t.is_null_cate) == bool(t.is_exact_zero_effect),
            "Inconsistent control labels",
        )
    limit = {"binary": 1.0, "rmst": s.rmst_horizon}.get(s.outcome_type)

    def feasible(values, high):
        v = np.asarray(values)
        return bool(np.all((v >= -1e-10) & (v <= high + 1e-10)))

    for k in ("true_prop_ctx", "true_y0_ctx", "true_y1_ctx"):
        require(k in md, "Missing observed-information target")
        require(
            np.shape(md[k]) == (s.n_ctx,) and np.isfinite(md[k]).all(),
            "Malformed context reference",
        )
        if k == "true_prop_ctx":
            e = np.asarray(md[k])
            require(
                np.all((e >= 0) & (e <= 1))
                and (
                    md.get("structural_positivity_violation", False)
                    or np.all((e > 0) & (e < 1))
                ),
                "Invalid context probability",
            )
        elif limit is not None:
            require(feasible(md[k], limit), "Infeasible context mean")
    for k in ("mu0_q", "mu1_q", "cate_q", "prop_q", "sigma0_sq_q", "sigma1_sq_q"):
        x = np.asarray(getattr(t, k))
        require(
            x.shape == (s.n_q,) and np.isfinite(x).all(),
            "Invalid oracle shape or entries",
        )
    if limit is not None:
        require(
            feasible(t.mu0_q, limit)
            and feasible(t.mu1_q, limit)
            and abs(t.ate_pop) <= limit + 1e-10,
            "Infeasible bounded target",
        )
    require(
        np.allclose(t.mu1_q - t.mu0_q, t.cate_q, rtol=1e-10, atol=1e-10)
        and np.isclose(t.cate_q.mean(), t.ate_query, atol=1e-10, rtol=1e-10)
        and np.isfinite([t.ate_pop, t.ate_query, t.outcome_scale]).all()
        and t.outcome_scale > 0
        and (t.prop_q >= 0).all()
        and (t.prop_q <= 1).all()
        and min(t.sigma0_sq_q.min(), t.sigma1_sq_q.min()) >= -1e-10,
        "Inconsistent target",
    )
    if limit is not None:
        for mu, var in ((t.mu0_q, t.sigma0_sq_q), (t.mu1_q, t.sigma1_sq_q)):
            maximum = mu * (limit - mu)
            require(
                np.all(var <= maximum + 1e-9 * max(1.0, limit**2)),
                "Impossible conditional variance",
            )
            if s.outcome_type == "binary":
                require(
                    np.allclose(var, maximum, atol=1e-10, rtol=1e-10),
                    "Inconsistent Bernoulli variance",
                )
    ref = md.get("true_cate_sd_ref")
    if ident or ref is not None:
        require(
            isinstance(ref, (float, int, np.floating, np.integer))
            and not isinstance(ref, (bool, np.bool_))
            and np.isfinite(ref)
            and ref >= 0,
            "Missing or invalid effect spread",
        )
    if t.is_exact_zero_effect:
        require(
            t.is_null_cate
            and abs(t.ate_pop) < 1e-10
            and np.max(np.abs(t.cate_q)) < 1e-10
            and np.allclose(md["true_y0_ctx"], md["true_y1_ctx"], atol=1e-10, rtol=0)
            and (ref is None or ref < 1e-10),
            "Invalid zero-effect law",
        )
    if ident and not t.is_null_cate:
        require(ref > 0, "Missing heterogeneity")
    u = np.asarray(md["unsupported_q_mask"])
    require(u.shape == (s.n_q,) and u.dtype == bool, "Bad support flags")
    expected = (
        u if md.get("structural_positivity_violation", False) else np.zeros_like(u)
    )
    require(
        np.array_equal((t.prop_q == 0) | (t.prop_q == 1), expected),
        "Assignment support differs from query probabilities",
    )
    if ident:
        require(
            not u.any()
            and np.all((t.prop_q > 0) & (t.prop_q < 1))
            and np.isfinite(t.eif_se_n)
            and t.eif_se_n > 0,
            "Invalid identifiable case",
        )
        if group in ("powered", "weak"):
            require(
                not t.is_null_cate and not t.is_exact_zero_effect,
                "Invalid heterogeneous target",
            )
            z = md["z_robinson_1d_ref"]
            require(
                np.isfinite(z) and (z >= 4 if group == "powered" else 0 < z <= 2),
                "Signal group mismatch",
            )
    else:
        lo, hi = md["manski_ate_bounds"]
        require(
            limit is not None
            and np.isfinite([lo, hi]).all()
            and lo >= -limit - 1e-10
            and hi <= limit + 1e-10
            and lo < hi
            and lo - 1e-10 <= t.ate_pop <= hi + 1e-10
            and bool(md.get("structural_positivity_violation", False))
            != bool(md.get("structural_followup_violation", False)),
            "Invalid partial target",
        )
    if group == "null" or (group == "control" and t.is_null_cate):
        require(
            t.is_exact_zero_effect and t.is_null_cate,
            "Null target mismatch",
        )
    return {
        "law": law,
        "group": group,
        "family": md["family_id"],
        "draw": draw,
        "study_id": s.study_id,
        "original": s.input_digest(),
        "key": anon.input_digest(),
        "target": fingerprint(dataclasses.asdict(t)),
    }


def cases(manifest):
    """Materialize only in the preflight or read-only scoring process."""
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r8_dgps import (
        compute_r8_sealed_eval_manifest,
        get_adversarial_healthcare_r8_sealed_eval_laws,
    )

    require(
        compute_r8_sealed_eval_manifest()["manifest_sha256"] == manifest,
        "Changed generator manifest",
    )
    laws = list(get_adversarial_healthcare_r8_sealed_eval_laws())
    require(
        len(laws) == len({law.law_id for law in laws}) == sum(GROUPS.values()),
        "Unexpected law roster",
    )
    population = []
    for law in sorted(laws, key=lambda r: r.law_id):
        for draw in DRAWS:
            study, truth = law.sample_draw(draw)
            info = validate_case(study, truth, law.law_id, draw)
            population.append((info, study, truth))
    check_imports(ROOT)
    validate_roster([i for i, _, _ in population])
    validate_population(population)
    return population


def validate_population(population):
    """A law has fixed targets and failure mechanisms across repeated draws."""
    signatures = {}
    for info, study, truth in population:
        md = truth.metadata
        assignment = bool(md.get("structural_positivity_violation", False))
        followup = bool(md.get("structural_followup_violation", False))
        group = info["group"]
        require(
            (assignment or followup) == (group == "structural")
            and not (assignment and followup)
            and (not followup or study.outcome_type == "rmst"),
            "Inconsistent failure mechanism",
        )
        signature = (
            group,
            study.outcome_type,
            study.rmst_horizon,
            bool(truth.is_null_cate),
            bool(truth.is_exact_zero_effect),
            assignment,
            followup,
            float(truth.outcome_scale),
            float(truth.ate_pop),
            study.n_ctx,
            study.n_q,
            study.d_manual,
            tuple(md["manski_ate_bounds"]) if group == "structural" else None,
            md.get("true_cate_sd_ref"),
            md.get("z_robinson_1d_ref") if group in {"powered", "weak"} else None,
        )
        require(
            signatures.setdefault(info["law"], signature) == signature,
            "Law changed between draws",
        )
    values = list(signatures.values())
    require(
        {v[1] for v in values} == {"binary", "continuous", "rmst"},
        "Incomplete endpoint coverage",
    )
    require(
        sum(v[0] == "control" and v[3] for v in values) == 1
        and sum(v[6] for v in values) == 1,
        "Incorrect controls or support failures",
    )


def validate_roster(roster):
    require(len(roster) == N_CASES, "Incomplete roster")
    for key in ("study_id", "original", "key", "target"):
        require(len({x[key] for x in roster}) == N_CASES, "Duplicate study identity")
    laws = sorted({x["law"] for x in roster})
    require(
        [(r["law"], r["draw"]) for r in roster]
        == [(law, i) for law in laws for i in DRAWS],
        "Unexpected draws or order",
    )
    labels = {(r["law"], r["group"], r["family"]) for r in roster}
    require(
        len(labels) == len(laws) and Counter(group for _, group, _ in labels) == GROUPS,
        "Wrong evaluation groups",
    )
    for r in roster:
        require(
            all(
                len(r[k]) == 64 and all(c in "0123456789abcdef" for c in r[k])
                for k in ("key", "target", "original")
            ),
            "Invalid fingerprint",
        )


def schedule(roster):
    validate_roster(roster)
    jobs = []
    for i, row in enumerate(roster):
        methods = planned_methods(row["group"])
        # Balance position in the worker queue without looking at any data.
        shift = i % len(methods)
        jobs.extend(
            [row["key"], method] for method in (*methods[shift:], *methods[:shift])
        )
    require(
        len(jobs) == N_JOBS and len(set(map(tuple, jobs))) == N_JOBS,
        "Invalid job schedule",
    )
    return jobs


def authorization(seal):
    return {
        "version": 1,
        "suite": SUITE,
        "seal": fingerprint(seal),
        "jobs": schedule(seal["roster"]),
        "attempt": 1,
        "post_score_recovery": False,
    }


def prepare(repo, work):
    from scripts.swarm.round8_probes import validate_public
    from scripts.swarm.round8_safeguards import validate_safeguards

    revision = live_head(repo)
    sources = locked(repo, revision, check_runtime=True)
    # A public failure blocks promotion, never recording of the comparison.
    # Missing, corrupt or inapplicable public evidence must stop launch.
    validate_public(
        json.loads((ROOT / DOC / "public/probes.json").read_bytes()), sources["lock"]
    )
    validate_safeguards(
        json.loads((ROOT / DOC / "public/safeguards.json").read_bytes())
    )
    out = repo / EVIDENCE
    require(
        not out.exists() and not work.exists(),
        "Launch already prepared or scratch in use",
    )
    studies = cases(sources["lock"]["manifest"])
    inputs = work / "inputs"
    inputs.mkdir(parents=True, mode=0o700)
    roster = []
    for info, s, _ in studies:
        path = inputs / (info["key"] + ".npz")
        require(export_input(s, path) == info["key"], "Changed input identity")
        roster.append({**info, "payload": sha(path)})
    seal = {**sources, "prepared_utc": now(), "roster": roster}
    authorization_record = authorization(seal)
    require(live_head(repo) == revision, "Source moved during preparation")
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "seal.json", seal)
    dump(out / "authorization.json", authorization_record)
    print(
        f"Prepared {len(roster)} factual inputs. Commit the two launch records together.",
        flush=True,
    )


def input_record(root, spec):
    key = spec["key"]
    path = root / (key + ".npz")
    require(sha(path) == spec["payload"], "Payload changed")
    study = load_input(path)
    require(study.input_digest() == key, "Input binding changed")
    return study


def load_launch(repo, commit, out, *, check_runtime):
    revision = additions(repo, commit, LAUNCH)
    files = git_files(repo, commit, EVIDENCE)
    require(set(files) == LAUNCH, "Unexpected launch publication")
    match({f: sha(out / Path(f).name) for f in LAUNCH}, files, "launch bytes")
    sources = locked(repo, revision, check_runtime=check_runtime)
    seal = json.loads((out / "seal.json").read_text())
    require(
        set(seal) == set(sources) | {"roster", "prepared_utc"}
        and all(canonical(seal[k]) == canonical(v) for k, v in sources.items()),
        "Wrong revision or launch inventory",
    )
    auth = json.loads((out / "authorization.json").read_text())
    require(canonical(auth) == canonical(authorization(seal)), "Invalid authorization")
    return seal


def copy_worker(src, files):
    src.mkdir(exist_ok=False)
    subset = worker_files(files)
    for name, digest in subset.items():
        target = src / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, target)
        require(sha(target) == digest, "Wrong source for worker")
    match(inventory(src), subset, "worker tree")


def run_one(spec, method, work, job):
    """Use an empty directory, a constant payload name and only the method argument."""
    require(
        method in METHODS and method in planned_methods(spec["group"]),
        "Unexpected comparison",
    )
    job.mkdir(parents=True, exist_ok=False)
    started = now()
    with tempfile.TemporaryDirectory(dir=work) as folder:
        w = Path(folder)
        for d in ("home", "tmp", "cwd"):
            (w / d).mkdir()
        source = work / "inputs" / (spec["key"] + ".npz")
        payload = w / "cwd" / "x.npz"
        shutil.copyfile(source, payload)
        require(sha(payload) == spec["payload"], "Changed private worker payload")
        env = {**ENV, "HOME": str(w / "home"), "TMPDIR": str(w / "tmp")}
        with (job / "process.log").open("xb") as f:
            result = subprocess.run(
                [sys.executable, "-I", "-B", str(work / "worker" / WORKER), method],
                cwd=w / "cwd",
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=False,
            )
        require(sha(payload) == spec["payload"], "Worker mutated payload")
        for filename in ("p.npz", "receipt.json"):
            artifact = w / "cwd" / filename
            if artifact.exists():
                require(
                    artifact.is_file() and not artifact.is_symlink(),
                    "Bad worker artifact",
                )
                shutil.copyfile(artifact, job / filename)
    entry = {
        "key": spec["key"],
        "method": method,
        "started_utc": started,
        "ended_utc": now(),
        "status": result.returncode,
        "files": inventory(job),
    }
    dump(job / "job.json", entry)
    return entry


def _receipt(receipt, spec, method, s, path, seal):
    p, elapsed = read_prediction(path, s, method)
    activation_check(s, p, seal["lock"]["encoder"])
    check_fitted_components(s, p, SETTINGS[method])
    allowed = worker_files(seal["files"])
    imported = receipt["imports"]
    require(
        "oci/swarm_pipeline/unified_v3.py" in imported
        and WORKER in imported
        and "scripts/swarm/round7_factual.py" in imported
        and "oci/swarm_pipeline/encounter_splits.py" in imported
        and all(k in allowed and allowed[k] == v for k, v in imported.items()),
        "Foreign worker imports",
    )
    expected = {
        "input": spec["key"],
        "payload": spec["payload"],
        "method": method,
        "settings": SETTINGS[method],
        "seed": SEED,
        "prediction": sha(path),
        "seconds": elapsed,
        "activation": activity(p),
        "imports": imported,
        "executed": allowed[WORKER],
        "forbidden_events": [],
    }
    require(
        canonical(receipt) == canonical(expected), "Receipt does not bind this output"
    )
    return p


def _filename(index, method):
    return f"{index:03}_{method}.npz"


def _attempt(job):
    entry = json.loads((job / "job.json").read_bytes())
    artifacts = inventory(job)
    del artifacts["job.json"]
    match(artifacts, entry["files"], "attempt files")
    # Preserve every byte, including failures. Only logs and machine records
    # enter this index. Successful prediction arrays have their own files.
    return {**entry, "log_hex": (job / "process.log").read_bytes().hex()}


def _check_attempt(entry, key, method):
    require((entry["key"], entry["method"]) == (key, method), "Unexpected schedule")
    from hashlib import sha256

    require(
        entry["files"]["process.log"]
        == sha256(bytes.fromhex(entry["log_hex"])).hexdigest(),
        "Job log mismatch",
    )


def claim(out, commit, workers):
    require(1 <= workers <= 16, "Invalid worker count")
    dump(
        out / "started.json",
        {
            "launch": commit,
            "authorization": sha(out / "authorization.json"),
            "workers": workers,
            "started_utc": now(),
        },
    )


def _start_matches(out, commit):
    started = json.loads((out / "started.json").read_bytes())
    require(
        started["launch"] == commit
        and started["authorization"] == sha(out / "authorization.json")
        and 1 <= started["workers"] <= 16,
        "Wrong attempt",
    )


def execute(repo, work, workers, *, recovery=None):
    require(type(workers) is int and 1 <= workers <= 16, "Invalid worker count")
    commit = live_head(repo)
    out = repo / EVIDENCE
    seal = load_launch(repo, commit, out, check_runtime=True)
    inputs = work / "inputs"
    roster = seal["roster"]
    jobs = schedule(roster)
    match(
        inventory(inputs),
        {r["key"] + ".npz": r["payload"] for r in roster},
        "anonymous inputs",
    )
    for r in roster:
        input_record(inputs, r)
    missing = set(range(N_JOBS))
    folder = "first"
    if recovery is None:
        require(
            {f.name for f in out.iterdir()} == {"authorization.json", "seal.json"},
            "Prior launch or unexpected evidence",
        )
        copy_worker(work / "worker", seal["files"])
        claim(out, commit, workers)
    else:
        # A single documented infrastructure recovery is possible before
        # prediction publication. A completed file always rules out refitting.
        _start_matches(out, commit)
        require(
            recovery.strip()
            and 1 <= workers <= 16
            and {p.name for p in out.iterdir()}
            == {"authorization.json", "seal.json", "started.json"},
            "Recovery not available",
        )
        match(
            inventory(work / "worker"),
            worker_files(seal["files"]),
            "worker before recovery",
        )
        missing = set()
        for j, (key, method) in enumerate(jobs):
            old = _attempt(work / "first" / str(j))
            _check_attempt(old, key, method)
            if old["status"]:
                require(
                    set(old["files"]) == {"process.log"},
                    "No retry with a saved prediction or receipt",
                )
                missing.add(j)
        require(missing, "No failed jobs to recover")
        folder = "retry"
        dump(
            out / "recovery.json",
            {
                "reason": recovery,
                "indices": sorted(missing),
                "started_utc": now(),
                "workers": workers,
            },
        )
    require(live_head(repo) == commit, "Launch moved")
    by_key = {r["key"]: r for r in roster}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                run_one, by_key[jobs[j][0]], jobs[j][1], work, work / folder / str(j)
            )
            for j in sorted(missing)
        ]
        failed = 0
        for n, f in enumerate(as_completed(futures), 1):
            entry = f.result()
            failed += int(entry["status"] != 0)
            print(f"Workers finished {n}/{len(futures)}, failures {failed}", flush=True)
    require(not failed, "Worker failures preserved. Do not score incomplete output.")
    collect(repo, work)


def collect(repo, work):
    """Publish previously finished jobs only. Does not invoke an estimator."""
    commit = live_head(repo)
    out = repo / EVIDENCE
    seal = load_launch(repo, commit, out, check_runtime=True)
    _start_matches(out, commit)
    match(inventory(work / "worker"), worker_files(seal["files"]), "final worker tree")
    rows = seal["roster"]
    jobs = schedule(rows)
    retries = set()
    if (out / "recovery.json").is_file():
        retries = set(json.loads((out / "recovery.json").read_bytes())["indices"])
    for folder, expected in (("first", set(range(N_JOBS))), ("retry", retries)):
        place = work / folder
        actual = {p.name for p in place.iterdir()} if place.is_dir() else set()
        require(
            actual == set(map(str, expected)), "Missing or unexpected job directory"
        )
    index = []
    by_key = {r["key"]: r for r in rows}
    logs = []
    predictions = {}
    for j, (key, method) in enumerate(jobs):
        first = work / "first" / str(j)
        old = _attempt(first)
        _check_attempt(old, key, method)
        require(bool(old["status"]) == (j in retries), "Wrong recovery roster")
        folder = work / "retry" / str(j) if j in retries else first
        entry = _attempt(folder)
        _check_attempt(entry, key, method)
        require(
            entry["status"] == 0
            and set(entry["files"]) == {"receipt.json", "p.npz", "process.log"},
            "Incomplete job",
        )
        receipt = json.loads((folder / "receipt.json").read_bytes())
        logs.append(
            [
                base64.b64encode((place / "process.log").read_bytes()).decode("ascii")
                for place in ([first, folder] if j in retries else [first])
            ]
        )
        spec = by_key[key]
        _receipt(
            receipt,
            spec,
            method,
            input_record(work / "inputs", spec),
            folder / "p.npz",
            seal,
        )
        index.append(
            {
                "job": entry,
                "receipt": receipt,
                "failed_first": old if j in retries else None,
            }
        )
        predictions[_filename(j, method)] = folder / "p.npz"
    require(live_head(repo) == commit, "Launch changed during fitting")
    for name, path in predictions.items():
        target = out / "predictions" / name
        target.parent.mkdir(exist_ok=True)
        if target.exists():
            require(sha(path) == sha(target), "Cannot replace a publication")
        else:
            with path.open("rb") as f, target.open("xb") as g:
                shutil.copyfileobj(f, g)
    if not (out / "jobs.json").exists():
        dump(out / "jobs.json", index)
    require(
        canonical(json.loads((out / "jobs.json").read_bytes())) == canonical(index),
        "Existing jobs disagree",
    )
    log_file = out / "process_logs.json.xz"
    if not log_file.exists():
        with lzma.open(log_file, "xt") as f:
            f.write(canonical(logs))
    with lzma.open(log_file, "rt") as f:
        require(json.load(f) == logs, "Changed logs")
    frozen = {"launch": commit, "files": inventory(out), "frozen_utc": now()}
    dump(out / "frozen.json", frozen)
    verify_inventory(out, seal, commit)
    print(
        "All worker receipts checked. Commit prediction bytes and evidence before scoring.",
        flush=True,
    )


def verify_inventory(out, seal, commit):
    _start_matches(out, commit)
    frozen = json.loads((out / "frozen.json").read_bytes())
    files = inventory(out)
    del files["frozen.json"]
    require(frozen["launch"] == commit, "Mismatched launch")
    match(files, frozen["files"], "prediction publication")
    scheduled = schedule(seal["roster"])
    index = json.loads((out / "jobs.json").read_bytes())
    require(len(index) == len(scheduled) == N_JOBS, "Wrong job count")
    wanted = {
        "seal.json",
        "authorization.json",
        "started.json",
        "jobs.json",
        "process_logs.json.xz",
    }
    with lzma.open(out / "process_logs.json.xz", "rt") as f:
        logs = json.load(f)
    require(len(logs) == N_JOBS, "Missing worker logs")
    failed = []
    for j, (record, (key, method)) in enumerate(zip(index, scheduled, strict=True)):
        entry, receipt = record["job"], record["receipt"]
        _check_attempt(entry, key, method)
        require(entry["status"] == 0, "Incomplete execution")
        if record["failed_first"] is not None:
            prior = record["failed_first"]
            _check_attempt(prior, key, method)
            require(
                prior["status"] != 0 and set(prior["files"]) == {"process.log"},
                "Invalid retry",
            )
            failed.append(j)
        from hashlib import sha256

        attempts = (
            [record["failed_first"]] if record["failed_first"] is not None else []
        ) + [entry]
        for attempt, encoded in zip(attempts, logs[j], strict=True):
            require(
                sha256(base64.b64decode(encoded, validate=True)).hexdigest()
                == attempt["files"]["process.log"],
                "Changed worker log",
            )
        name = "predictions/" + _filename(j, method)
        wanted.add(name)
        require(
            set(entry["files"]) == {"process.log", "p.npz", "receipt.json"}
            and files[name] == entry["files"]["p.npz"] == receipt["prediction"]
            and entry["files"]["receipt.json"]
            == sha256((canonical(receipt) + "\n").encode()).hexdigest()
            and (receipt["input"], receipt["method"]) == (key, method),
            "Prediction bytes do not match jobs",
        )
    if failed:
        wanted.add("recovery.json")
        recovery = json.loads((out / "recovery.json").read_bytes())
        require(
            recovery["reason"].strip() and recovery["indices"] == failed,
            "Recovery mismatch",
        )
    require(set(files) == wanted, "Unexpected evidence inventory")
    return index


def verified_pairs(repo, prediction_commit, out):
    """Recreate every target and pair, with no estimator calls."""
    inventory_map = inventory(out)
    published = {f"{EVIDENCE}/{k}": v for k, v in inventory_map.items()}
    match(published, git_files(repo, prediction_commit, EVIDENCE), "committed evidence")
    launch = additions(repo, prediction_commit, set(published) - LAUNCH)
    seal = load_launch(repo, launch, out, check_runtime=False)
    index = verify_inventory(out, seal, launch)
    population = cases(seal["lock"]["manifest"])
    pairs = []
    offset = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, ((info, study, truth), spec) in enumerate(
            zip(population, seal["roster"], strict=True)
        ):
            path = Path(tmp) / f"{i}.npz"
            export_input(study, path)
            require(
                canonical({**info, "payload": sha(path)}) == canonical(spec),
                "Changed regenerated target or input",
            )
            s = input_record_from_regenerated(path, spec)
            pp = {}
            count = len(planned_methods(info["group"]))
            for j in range(offset, offset + count):
                rec = index[j]["receipt"]
                m = rec["method"]
                pp[m] = _receipt(
                    rec, spec, m, s, out / "predictions" / _filename(j, m), seal
                )
            require(
                set(pp) == set(planned_methods(info["group"])),
                "Missing paired estimate",
            )
            offset += count
            pairs.append((info, s, truth, pp))
    return seal, pairs


def input_record_from_regenerated(path, spec):
    s = load_input(path)
    require(s.input_digest() == spec["key"], "Regenerated factual identity")
    return s


def verify_score_commit(repo, prediction_commit, score_commit, files):
    prefix = f"{DOC}/results"
    expected = {f"{prefix}/{k}": v for k, v in files.items()}
    require(
        additions(repo, score_commit, set(expected)) == prediction_commit,
        "Scores do not immediately follow the prediction lock",
    )
    match(expected, git_files(repo, score_commit, prefix), "committed scores")


def score(repo, prediction_commit, *, verify=None):
    from scripts.swarm.round8_score import render

    out = repo / EVIDENCE
    seal, pairs = verified_pairs(repo, prediction_commit, out)
    results = out.parent / "results"
    if verify is None:
        require(
            live_head(repo) == prediction_commit and not results.exists(),
            "Score only once after prediction lock",
        )
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "results"
        render(
            pairs,
            folder,
            prediction_commit=prediction_commit,
            freeze=sha(out / "frozen.json"),
            source=seal["source"],
        )
        if verify is None:
            shutil.copytree(folder, results)
        else:
            expected = inventory(folder)
            match(inventory(results), expected, "recomputed results")
            verify_score_commit(repo, prediction_commit, verify, expected)
    print("Verified scores." if verify else "Saved scores.", flush=True)


def main():
    require(
        sys.flags.isolated and sys.dont_write_bytecode,
        "Use python -I -B in an exact export",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    for action in ("prepare", "run", "collect", "recover"):
        p = modes.add_parser(action)
        p.add_argument("work", type=Path)
        if action in ("run", "recover"):
            p.add_argument("--workers", type=int, default=10)
        if action == "recover":
            p.add_argument("--reason", required=True)
    modes.add_parser("score")
    p = modes.add_parser("verify")
    p.add_argument("prediction_commit")
    p.add_argument("score_commit")
    args = parser.parse_args()
    repo = args.repo.resolve()
    require(ROOT != repo, "Run from the committed archive")
    work = args.work.resolve() if hasattr(args, "work") else None
    if args.mode == "prepare":
        prepare(repo, work)
    elif args.mode == "collect":
        collect(repo, work)
    elif args.mode in {"run", "recover"}:
        execute(repo, work, args.workers, recovery=getattr(args, "reason", None))
    elif args.mode == "score":
        score(repo, live_head(repo))
    else:
        score(repo, args.prediction_commit, verify=args.score_commit)


if __name__ == "__main__":
    main()
