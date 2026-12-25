"""Round 7 is retired. Verify the archived scores with scripts/swarm/verify_round7.py.

The remaining fit helper accepts the two locked public panels only.
No trial preparation, private launch, recovery or new scoring is available.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.swarm.round7_evidence import (
    DOC,
    SUITE,
    WORKER,
    activation_check,
    additions,
    check_fitted_components,
    dump,
    git_files,
    inventory,
    match,
    worker_files,
)
from scripts.swarm.round7_factual import (
    ENV,
    METHODS,
    ROOT,
    SEED,
    SETTINGS,
    activity,
    canonical,
    fingerprint,
    load_input,
    read_prediction,
    require,
    sha,
    stripped,
)

RETIRED = "Round 7 is permanently retired. Run scripts/swarm/verify_round7.py for verification."
PUBLIC_ROSTERS = {
    "development.json": "718a1113f737f6076ce13dee23676bcc1f99809c6ebe24a5127a0721f66e7280",
    "width_check.json": "4341fcdf80282f9092c2d3a3636c7e71fa334be6ab5e272aac9399c830b935b8",
}


def _public_input_only(spec):
    """Allow predeclared public inputs. The payload itself is hashed at launch."""
    if type(spec) is not dict:
        raise RuntimeError(RETIRED)
    for name, digest in PUBLIC_ROSTERS.items():
        path = ROOT / DOC / "public" / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Changed public roster")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Changed public roster")
        for record in json.loads(data)["roster"]:
            if spec == record:
                # Use the verified copy even if the caller mutates its own.
                return record
    raise RuntimeError(RETIRED)


GROUPS = {"null": 2, "powered": 3, "weak": 1, "structural": 2, "control": 2}
DRAWS = tuple(range(5))
N_CASES = sum(GROUPS.values()) * len(DRAWS)
N_JOBS = N_CASES * len(METHODS)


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
        and 800 <= s.n_ctx <= 1600
        and 200 <= s.n_q <= 400
        and draw in DRAWS,
        "Unexpected study schema",
    )
    require(
        md["law_id"] == law
        and md["split"] == "sealed_eval"
        and group in GROUPS
        and bool(md["family_id"])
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
            and s.d_manual > 0,
            "Missing multimodal inputs",
        )
    else:
        require(
            s.histories_ctx is None and s.histories_q is None, "Unexpected histories"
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
        if k in md:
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
            np.isfinite([lo, hi]).all()
            and lo < hi
            and lo - 1e-10 <= t.ate_pop <= hi + 1e-10
            and bool(md.get("structural_positivity_violation", False))
            != bool(md.get("structural_followup_violation", False)),
            "Invalid partial target",
        )
    if group == "null" or (group == "control" and t.is_null_cate):
        require(
            t.is_exact_zero_effect
            and t.is_null_cate
            and abs(t.ate_pop) < 1e-10
            and np.max(np.abs(t.cate_q)) < 1e-10,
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
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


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
    return [
        [row["key"], method]
        for i, row in enumerate(roster)
        for method in (METHODS if i % 2 == 0 else METHODS[::-1])
    ]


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
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


def input_record(root, spec):
    key = spec["key"]
    path = root / (key + ".npz")
    require(sha(path) == spec["payload"], "Payload changed")
    study = load_input(path)
    require(study.input_digest() == key, "Input binding changed")
    return study


def load_launch(repo, commit, out, *, check_runtime):
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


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
    spec = _public_input_only(spec)
    if type(method) is not str or method not in METHODS:
        raise RuntimeError(RETIRED)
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
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


def collect(repo, work):
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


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
    wanted = {"seal.json", "authorization.json", "started.json", "jobs.json"}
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
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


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
    """The historical implementation remains in the scored Git archive."""
    raise RuntimeError(RETIRED)


def main():
    if sys.argv[1:2] != ["verify"]:
        raise SystemExit(RETIRED)
    from scripts.swarm import verify_round7

    verify_round7.main(sys.argv[2:])


if __name__ == "__main__":
    main()
