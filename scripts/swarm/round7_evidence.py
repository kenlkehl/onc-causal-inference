"""Round 7 provenance. Clean Git exports are the authority for every phase."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
from importlib import metadata
from pathlib import Path

from scripts.swarm.round7_factual import (
    ENV,
    ROOT,
    SEED,
    SETTINGS,
    canonical,
    check_module_path,
    require,
    sha,
)

DOC = "docs/swarm/round7"
EVIDENCE = f"{DOC}/evidence"
LOCK = f"{DOC}/lock.json"
WORKER = "scripts/swarm/round7_factual.py"
SCOPE = ("oci", "benchmarks", "scripts", "tests", DOC, "pyproject.toml")
LAUNCH = {f"{EVIDENCE}/{fname}" for fname in ("seal.json", "authorization.json")}
SUITE = "adv_r7_sealed"
GENERATOR = "benchmarks/swarm_bench_v1/adversarial_healthcare_r7_dgps.py"
PRIVATE_PATHS = {
    GENERATOR,
    "tests/test_adversarial_healthcare_r7_dgps.py",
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


def dump(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(d, allow_nan=False, sort_keys=True, indent=2) + "\n")


def inventory(root):
    require(root.is_dir() and not root.is_symlink(), "Missing or linked inventory")
    result = {}

    def failed(error):
        raise error

    for base, dirs, files in os.walk(root, onerror=failed):
        for directory in dirs:
            p = Path(base, directory)
            require(not p.is_symlink(), "Directory link in inventory")
        for fname in files:
            p = Path(base, fname)
            result[p.relative_to(root).as_posix()] = sha(p)
    return result


def match(actual, expected, scope):
    if actual != expected:
        changed = sorted(
            k
            for k in set(actual) | set(expected)
            if actual.get(k) != expected.get(k) or (k in actual) != (k in expected)
        )
        raise ValueError(f"Changed {scope} ({len(changed)} entries) {changed[:5]}")


def git(repo, *args):
    # Resolve paths, history and bytes in one real worktree. Ignore inherited
    # alternate index, directory and object database overrides.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    return subprocess.check_output(["git", "-C", str(repo), *args], env=env)


def live_head(repo):
    require(
        Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve()
        == repo.resolve(),
        "Expected repository root",
    )
    state = git(repo, "status", "--porcelain", "--untracked-files=no")
    require(not state, "Tracked worktree or index modified")
    return git(repo, "rev-parse", "HEAD").decode().strip()


def parent(repo, child):
    history = git(repo, "rev-list", "--parents", "-1", child).decode().split()
    require(
        len(history) == 2 and history[0] == child,
        "Expected a single parent for a full revision",
    )
    return history[1]


def git_files(repo, revision, *paths):
    """Read committed file bytes, rejecting links, aliases and special files."""
    with tarfile.open(
        fileobj=io.BytesIO(git(repo, "archive", "--format=tar", revision, "--", *paths))
    ) as archive:
        result = {}
        for member in archive:
            name = member.name
            require(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and name not in result,
                "Bad archive path",
            )
            if member.isdir():
                continue
            require(member.isfile(), "Unsupported member in archive")
            result[name] = hashlib.sha256(
                archive.extractfile(member).read()
            ).hexdigest()
    require(result, "Empty revision scope")
    return result


def additions(repo, child, expected):
    base = parent(repo, child)
    delta = (
        git(repo, "diff", "--no-renames", "--name-status", "-z", base, child)
        .decode()
        .split("\0")
    )
    require(delta[-1] == "", "Bad revision delta")
    rows = delta[:-1]
    require(
        len(rows) == 2 * len(expected)
        and set(rows[::2]) == {"A"}
        and set(rows[1::2]) == set(expected),
        "Unexpected change at a locked boundary",
    )
    return base


def check_imports(root):
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] not in ("oci", "benchmarks", "scripts"):
            continue
        check_module_path(name, module, root)


def validate_source(repo, revision, root=ROOT):
    """Source tree contains exactly the tracked, scoped files in this revision."""
    expected = git_files(repo, revision, *SCOPE)
    files = inventory(root)
    match(files, expected, "source export")
    if root == ROOT:
        check_imports(root)
    return files


def software():
    # Include all distribution versions seen in this isolated interpreter,
    # even for optional ML backends that are inactive on particular jobs.
    return {
        "python": sys.version,
        "python_hash": sha(Path(sys.executable).resolve()),
        "architecture": platform.machine(),
        "libc": list(platform.libc_ver()),
        "packages": sorted([d.name, d.version] for d in metadata.distributions()),
        "worker_environment": ENV,
    }


def encoder():
    from oci.swarm_pipeline.neural_numeric import (
        compute_encoder_weights_sha256,
        compute_tokenizer_sha256,
    )
    from oci.swarm_pipeline.neural_text import DEFAULT_CLINICAL_ENCODER_PATH
    from oci.swarm_pipeline.unified_v3 import _compute_model_dir_sha256

    root = Path(DEFAULT_CLINICAL_ENCODER_PATH)
    files = {p.name: sha(p) for p in root.iterdir() if not p.is_dir()}
    require(
        {"model.safetensors", "tokenizer_config.json", "tokenizer.json", "config.json"}
        <= files.keys(),
        "Missing frozen assets",
    )
    return {
        "path": str(root),
        "files": files,
        "text": _compute_model_dir_sha256(root),
        "numeric": compute_encoder_weights_sha256(root),
        "tokenizer": compute_tokenizer_sha256(root),
    }


def validate_private(private_files, manifest):
    require(
        set(private_files) == PRIVATE_PATHS and not worker_files(private_files),
        "Invalid generator paths",
    )
    require(
        all(
            len(x) == 64 and int(x, 16) >= 0
            for x in (*private_files.values(), manifest)
        ),
        "Invalid commitment",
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


# Keep the full repository inventory in the lock. The executable tree
# contains only the runner and the V3.5 import closure, never other local
# evaluation modules, cached data, optional workflows or reference code.
WORKER_PATHS = frozenset(
    {
        WORKER,
        "oci/__init__.py",
        "oci/models/__init__.py",
        "oci/models/dina.py",
        "oci/longitudinal/__init__.py",
        "oci/longitudinal/clinical_splade.py",
        "oci/longitudinal/tinyoncbert.py",
        *(
            f"oci/swarm_pipeline/{module}.py"
            for module in (
                "__init__",
                "featurizer",
                "featurizer_v2",
                "followup_support",
                "joint_support",
                "neural_mil",
                "neural_numeric",
                "neural_text",
                "observed_variation",
                "phrase_adjustment",
                "phrase_balance",
                "phrase_factors",
                "phrase_transport",
                "round3_components",
                "schema",
                "sparse_prior",
                "sparse_propensity",
                "sparse_score",
                "unified_v3",
            )
        ),
    }
)


def worker_files(files):
    return {k: v for k, v in files.items() if k in WORKER_PATHS}


def activation_check(s, p, model):
    e = p.extra
    has_notes = bool(s.histories_ctx and any(h.notes for h in s.histories_ctx))
    require(
        e.get("neural_text_active") is has_notes and not e.get("neural_mil_active"),
        "Unexpected model activation",
    )
    if has_notes:
        require(
            e.get("neural_weights_sha256") == model["text"]
            and e["neural_model_path"] == model["path"]
            and e["neural_device_used"] == "cpu"
            and e["neural_fallback_reason"] is None,
            "Unexpected text model",
        )
    else:
        require(
            e.get("neural_fallback_reason") == "no_notes_in_study",
            "Unexpected text fallback",
        )
    # A later withholding gate can suppress the model activity fields even
    # when the numeric input cache was prepared normally. Verify both records.
    prep = e.get("numeric_preparation")
    if prep is None:
        require(
            e["abstained"] and (min(s.A_ctx.sum(), (1 - s.A_ctx).sum()) < 4),
            "Missing preparation record",
        )
    elif prep["active"]:
        require(
            has_notes
            and prep
            == {
                "active": True,
                "weights": model["numeric"],
                "path": model["path"],
                "device": "cpu",
                "reason": None,
            },
            "Unexpected numeric encoder",
        )
    else:
        require(
            prep["reason"]
            in {
                "no_notes_in_study",
                "no_numeric_mentions_in_notes",
                "no_valid_mask_anchors",
            }
            and has_notes == (prep["reason"] != "no_notes_in_study"),
            "Unexpected numeric fallback",
        )
    if e["abstained"]:
        require(
            not e["neural_numeric_active"]
            and e["neural_numeric_fallback_reason"]
            == "abstained_" + e["abstention_reason"],
            "Inconsistent early exit",
        )
    else:
        reported = {
            k: e.get(f"neural_numeric_{field}")
            for k, field in (
                ("active", "active"),
                ("path", "model"),
                ("device", "device"),
                ("reason", "fallback_reason"),
                ("weights", "weights_sha256"),
            )
        }
        require(reported == prep, "Numeric cache and reported activation differ")


def check_fitted_components(s, p, settings):
    """Check requested components, allowing a genuine pre-fit support exit."""
    e = p.extra
    if e["neural_text_active"]:
        require(
            tuple(
                e.get(k)
                for k in (
                    "neural_embedder_class",
                    "neural_note_pooling",
                    "neural_chunk_pooling",
                    "neural_patient_pooling",
                    "neural_max_length",
                    "neural_max_chunks_per_note",
                    "neural_chunk_overlap",
                )
            )
            == ("FrozenClinicalNoteEmbedder", "mean", "max", "mean_max", 256, 16, 24),
            "Different effective text pooling",
        )
    held_before_fit = (
        e["point_estimate_withheld"]
        and e["abstention_reason"] != "treatment_positivity_violation"
    )
    records = e.get("fold_activity", [])
    phrase = e.get("phrase_adjustment", [])
    if e.get("numeric_preparation") is not None:
        require(
            bool(e.get("followup_support"))
            == bool(settings.get("use_followup_support") and s.outcome_type == "rmst"),
            "Unexpected follow-up check",
        )
    if held_before_fit:
        require(not records and not phrase, "Unexpected activity on a pre-fit exit")
        return
    require(
        isinstance(e.get("support_screen"), dict)
        == bool(settings.get("use_joint_support")),
        "Unexpected assignment check",
    )
    n_min = min(int(s.A_ctx.sum()), int((1 - s.A_ctx).sum()))
    k = settings["n_folds"] if n_min >= 20 else (3 if n_min >= 10 else 2)
    require(len(records) == k, "Missing fold activity")
    n_phrase = 0
    numeric = 0
    for r in records:
        require(
            type(r.get("effect_attenuation")) in (float, int)
            and 0 <= r["effect_attenuation"] <= 1
            and type(r.get("numeric_columns")) is int
            and r["numeric_columns"] >= 0,
            "Invalid fold activity",
        )
        is_phrase = r["e_phrase"] is not None
        n_phrase += is_phrase
        numeric += r["numeric_columns"] > 0
        require(
            is_phrase
            == bool(settings.get("use_phrase_adjustment") and e["neural_text_active"]),
            "Unexpected phrase fit",
        )
        for key, on in {
            "sparse_score_r": settings.get("use_sparse_effect"),
            "sparse_prior_r": settings.get("use_sparse_prior"),
            "e_phrase": is_phrase,
            "e_sparse_propensity": settings.get("use_sparse_propensity")
            and s.d_manual > 0,
            "m_phrase0": is_phrase and s.outcome_type != "rmst",
            "m_phrase1": is_phrase and s.outcome_type != "rmst",
        }.items():
            value = r[key]
            require(
                (value is not None) == bool(on)
                and (value is None or -1e-8 <= value <= 1 + 1e-8),
                "Inconsistent fold weights",
            )
    require(n_phrase == len(phrase), "Missing phrase activity")
    for entry in phrase:
        require(
            entry["balance_enabled"] == bool(settings.get("use_phrase_balance"))
            and entry["transfer_enabled"] == bool(settings.get("use_phrase_transport"))
            and (entry["balance_enabled"] or not entry["assignment_extra_columns"])
            and (
                entry["transfer_enabled"]
                or not (entry["transported_query"] or entry["transported_validation"])
            ),
            "Inconsistent phrase configuration",
        )
    require(not numeric or e["numeric_preparation"]["active"], "Unexpected numeric fit")
    if not e["abstained"]:
        require(
            numeric == e["n_folds_using_neural_numeric"], "Wrong numeric fold count"
        )
