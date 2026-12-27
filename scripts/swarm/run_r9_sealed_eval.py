#!/usr/bin/env python3
"""Fail-closed Round 9 prospective `adv_r9_sealed` evaluation runner & offline verifier.

Governance & Custody Guarantees:
  1. Fail-closed unseal guard: refuses any `adv_r9_sealed` loading or estimator execution
     unless `--confirm-sealed-unseal` (strict bool `confirm_sealed_unseal=True`) is passed.
  2. Live clean `.git` provenance: captures & verifies `git_head`, `git_dirty=False`,
     `git_modified_count=0`, `git_diff_sha256=="clean"`, `untracked_files_sha256=="none"`,
     `worktree_content_sha256`, `TinyOncBERT` weights/tokenizer SHA-256, and pinned
     `adv_r9_sealed` manifest & generator SHA-256 commitments before running a single fit.
  3. 176-vCPU per-(law, draw, variant, control) parallel worker pool (`n_fold_jobs=1`,
     `neural_device="cpu"`, `seed=0`, single-threaded native math env) executing all
     432 Round 9 jobs (208 `round9_unified` factual + 16 Gate-5 paired numeric ablations
     + 208 `v35_base` factual) plus `frozen_text_controls` on every note-bearing study.
  4. Cryptographic per-study `.npz` persistence + round-trip `r9_pred_digest_v2`
     (`pred.digest(study_id, method, version="v2", strict=True)`) + single-writer
     append-only `emission_commitments.jsonl` + fail-closed offline `--verify-only`
     authenticator returning `authoritative_sealed_verified=True` iff every check passes.
  5. Reuses the audited `scripts.swarm.run_r9_dev_sweep.score_records(..., threshold_profile="d8_strict")`
     adjudicator to emit the complete `protocol_r9.md` Gates 1-5 (`D=8`) scorecard.
"""
from __future__ import annotations

import os

# Pin native threads before importing numpy/scipy/torch/lightgbm.
for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("BLIS_NUM_THREADS", "1"),
    ("NUMBA_NUM_THREADS", "1"),
    ("RAYON_NUM_THREADS", "1"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("HF_HUB_OFFLINE", "1"),
    ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
    ("CUDA_VISIBLE_DEVICES", ""),
    ("PYTHONDONTWRITEBYTECODE", "1"),
):
    os.environ[_env_k] = _env_v

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import datetime as dt
import fcntl
import hashlib
import inspect
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.schema import (
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)

# ---------------------------------------------------------------------------
# Pinned Round 9 `adv_r9_sealed` Governance Constants (from dgp_manifest_r9.md)
# ---------------------------------------------------------------------------

SUITE_NAME = "adv_r9_sealed"
EXPECTED_MANIFEST_SHA256 = (
    "0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6"
)
EXPECTED_GENERATOR_SHA256 = (
    "1295175314edaf5711c3d44efefb3b4a0964738a830cb5202cc7d7b3f2e8a783"
)
EXPECTED_ENCODER_WEIGHTS_SHA256 = (
    "a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd"
)
EXPECTED_ENCODER_TOKENIZER_SHA256 = (
    "34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f"
)
FROZEN_ESTIMATOR_BASELINE_COMMIT = "de812e63c16080665e4b991f292b1c42bdcb970b"

EXPECTED_N_LAWS = 26
EXPECTED_N_DRAWS = 8
EXPECTED_SEED = 0
EXPECTED_VARIANTS: tuple[str, str] = ("round9_unified", "v35_base")
EXPECTED_FACTUAL_PER_VARIANT = EXPECTED_N_LAWS * EXPECTED_N_DRAWS  # 208
EXPECTED_NUMERIC_ABLATION_CONTROLS: tuple[str, str] = (
    "numeric_digit_blind",
    "numeric_value_rand",
)
EXPECTED_NUMERIC_ABLATIONS = EXPECTED_N_DRAWS * len(EXPECTED_NUMERIC_ABLATION_CONTROLS)  # 16
EXPECTED_TOTAL_JOBS = 2 * EXPECTED_FACTUAL_PER_VARIANT + EXPECTED_NUMERIC_ABLATIONS  # 432

EMISSION_COMMITMENT_SCHEMA_VERSION = "r9_emission_commitment_v1"
SEALED_RUN_SCHEMA_VERSION = "r9_sealed_eval_v1"
ONE_SHOT_CLAIM_SCHEMA_VERSION = "r9_sealed_one_shot_claim_v2"
ONE_SHOT_LEDGER_SCHEMA_VERSION = "r9_sealed_completed_job_ledger_v1"
ONE_SHOT_CLAIM_FILENAME = "one_shot_execution_claim.json"
# P0-02D: Fixed suite-specific durable claim registry OUTSIDE both caller-selected output_dir
# and REPO_ROOT (so creating/updating the claim never dirties git status during recovery!).
_ONE_SHOT_CLAIM_REGISTRY_DIR: Path = (
    REPO_ROOT.resolve().parent / ".r9_sealed_one_shot_claims"
)

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_PROVENANCE_PATHS: tuple[str, ...] = (
    "oci",
    "scripts",
    "benchmarks",
    "tests",
    "docs/swarm/round9",
    "docs/swarm/honesty_guard_log.md",
)

_CANONICAL_CF_FAMILIES: frozenset[str] = frozenset(
    {
        "combined_all_surface",
        "max_word_len",
        "pooled_word_lens",
        "sentence_len",
        "sorted_word_lens",
    }
)
_CANONICAL_TS_FAMILIES: frozenset[str] = frozenset(
    {
        "ordered_word_lens",
        "subtoken_pieces_per_word",
        "total_subtokens",
        "word_len_and_subtoken_pieces",
    }
)


# ---------------------------------------------------------------------------
# Basic JSON / Hash / Atomicity Primitives
# ---------------------------------------------------------------------------


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _json_safe(obj: Any) -> Any:
    if obj is None or type(obj) is bool or isinstance(obj, str) or _is_strict_int(obj):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return str(obj)


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_directory(dir_path: Path) -> None:
    """Fsync a directory entry so atomic create/replace transitions are crash-durable."""
    dir_fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _durable_mkdir(dir_path: Path) -> None:
    """Create directory (and parents if needed) and fsync newly created directory + parent."""
    missing: list[Path] = []
    cur = Path(dir_path)
    while not cur.exists():
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    Path(dir_path).mkdir(parents=True, exist_ok=True)
    if missing:
        for p_new in reversed(missing):
            if p_new.parent.is_dir():
                _fsync_directory(p_new.parent)
            if p_new.is_dir():
                _fsync_directory(p_new)


def _durable_append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    """Crash-durable append of one canonical JSON line + fsync(file) + fsync(dir)."""
    _durable_mkdir(path.parent)
    raw = (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)
    _fsync_directory(path.parent)


def _durable_atomic_write_json(path: Path, payload: Any, *, sanitize: bool = True) -> None:
    """Crash-durable atomic JSON write: O_CREAT|O_EXCL temp + fsync(file) + os.replace + fsync(dir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    body = _json_safe(payload) if sanitize else payload
    raw = (json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            written += os.write(fd, view[written:])
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)
    _fsync_directory(path.parent)


def _atomic_write_json(path: Path, payload: Any, *, sanitize: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    body = _json_safe(payload) if sanitize else payload
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(body, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    os.replace(tmp, path)


def _pid_is_alive(pid: int) -> bool:
    if not _is_strict_int(pid) or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_kernel_boot_id() -> str | None:
    boot_p = Path("/proc/sys/kernel/random/boot_id")
    try:
        if boot_p.is_file():
            val = boot_p.read_text(encoding="utf-8").strip()
            return val or None
    except OSError:
        pass
    return None


def _parse_iso_utc(val: Any, *, label: str) -> dt.datetime:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or non-string ISO timestamp {label}={val!r}")
    try:
        parsed = dt.datetime.fromisoformat(val.strip())
    except ValueError as exc:
        raise ValueError(f"Malformed ISO timestamp {label}={val!r}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"Timestamp {label}={val!r} must include timezone offset")
    return parsed


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Clean Live `.git` & Encoder Provenance Capture + Fail-Closed Verification
# ---------------------------------------------------------------------------


def compute_worktree_content_sha256(
    git_head: str, git_diff_sha256: str, untracked_files_sha256: str
) -> str:
    return _sha256_bytes(
        f"{git_head.strip()}|{git_diff_sha256.strip()}|{untracked_files_sha256.strip()}".encode(
            "utf-8"
        )
    )


def capture_r9_sealed_provenance(
    repo_root: Path = REPO_ROOT,
    *,
    encoder_path: str | Path | None = None,
    include_live_manifest: bool = False,
    frozen_estimator_commit: str | None = None,
) -> dict[str, Any]:
    """Capture live git HEAD, dirty/diff/untracked hashes, encoder hashes, and optional manifest."""
    repo_root = Path(repo_root)

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )

    git_present = (repo_root / ".git").exists()
    head_res = _git("rev-parse", "HEAD") if git_present else None
    git_head = (
        head_res.stdout.strip()
        if (head_res is not None and head_res.returncode == 0)
        else "unknown"
    )

    if git_present:
        # HG9-M4-3: Repo-wide cleanliness (never scoped to a subset of paths!)
        st_res = _git("status", "--porcelain")
        status_lines = (
            [ln for ln in st_res.stdout.splitlines() if ln.strip()]
            if st_res.returncode == 0
            else ["git_status_failed"]
        )
        diff_res = _git("diff", "HEAD")
        diff_text = diff_res.stdout if diff_res.returncode == 0 else "git_diff_failed"
        git_diff_sha256 = (
            _sha256_bytes(diff_text.encode("utf-8")) if diff_text else "clean"
        )
        untr_res = _git("ls-files", "--others", "--exclude-standard")
        untracked_rel = (
            sorted(ln.strip() for ln in untr_res.stdout.splitlines() if ln.strip())
            if untr_res.returncode == 0
            else ["git_ls_files_failed"]
        )
        if untracked_rel:
            uh = hashlib.sha256()
            for rel in untracked_rel:
                fp = repo_root / rel
                uh.update(rel.encode("utf-8"))
                uh.update(b"\x00")
                if fp.is_file():
                    uh.update(fp.read_bytes())
                uh.update(b"\x00")
            untracked_sha = uh.hexdigest()
        else:
            untracked_sha = "none"
    else:
        status_lines = ["missing_git_dir"]
        git_diff_sha256 = "missing_git_dir"
        untracked_rel = []
        untracked_sha = "missing_git_dir"

    worktree_sha = compute_worktree_content_sha256(
        git_head, git_diff_sha256, untracked_sha
    )

    # Verify oci/ & benchmarks/ tree matches frozen_estimator_commit if requested.
    estimator_tree_matches_frozen: bool | None = None
    if frozen_estimator_commit and git_present:
        chk = _git(
            "diff",
            "--quiet",
            str(frozen_estimator_commit),
            "HEAD",
            "--",
            "oci",
            "benchmarks",
        )
        estimator_tree_matches_frozen = chk.returncode == 0

    from oci.swarm_pipeline.neural_numeric import (
        DEFAULT_CLINICAL_ENCODER_PATH,
        compute_encoder_weights_sha256,
        compute_tokenizer_sha256,
    )

    enc_path = str(encoder_path or DEFAULT_CLINICAL_ENCODER_PATH)
    enc_weights_sha = compute_encoder_weights_sha256(enc_path)
    enc_tok_sha = compute_tokenizer_sha256(enc_path)

    manifest_sha: str | None = None
    generator_sha: str | None = None
    if include_live_manifest:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps import (
            compute_r9_sealed_eval_manifest,
        )

        m_obj = compute_r9_sealed_eval_manifest()
        manifest_sha = str(m_obj.get("manifest_sha256") or "")
        gen_path = (
            repo_root
            / "benchmarks"
            / "swarm_bench_v1"
            / "adversarial_healthcare_r9_dgps.py"
        )
        generator_sha = _sha256_file(gen_path) if gen_path.is_file() else ""

    return {
        "suite": SUITE_NAME,
        "git_head": git_head,
        "git_dirty": bool(status_lines),
        "git_modified_count": int(len(status_lines)),
        "git_diff_sha256": git_diff_sha256,
        "untracked_files_count": int(len(untracked_rel)),
        "untracked_files": list(untracked_rel),
        "untracked_files_sha256": untracked_sha,
        "worktree_content_sha256": worktree_sha,
        "frozen_estimator_commit": frozen_estimator_commit,
        "estimator_tree_matches_frozen": estimator_tree_matches_frozen,
        "clinical_encoder_provenance": {
            "model_path": enc_path,
            "weights_sha256": enc_weights_sha,
            "tokenizer_sha256": enc_tok_sha,
        },
        "adv_r9_sealed_manifest_sha256": manifest_sha,
        "adv_r9_sealed_generator_sha256": generator_sha,
    }


def verify_clean_frozen_provenance(
    prov: Mapping[str, Any] | None,
    *,
    expected_git_head: str | None = None,
    expected_manifest_sha256: str = EXPECTED_MANIFEST_SHA256,
    expected_generator_sha256: str | None = EXPECTED_GENERATOR_SHA256,
    expected_encoder_weights_sha256: str = EXPECTED_ENCODER_WEIGHTS_SHA256,
    expected_encoder_tokenizer_sha256: str = EXPECTED_ENCODER_TOKENIZER_SHA256,
    expected_frozen_estimator_commit: str | None = FROZEN_ESTIMATOR_BASELINE_COMMIT,
    require_manifest: bool = True,
    require_estimator_tree_match: bool = True,
) -> tuple[bool, str]:
    """Fail-closed provenance verification over git cleanliness, hashes, encoder, and manifest."""
    if not isinstance(prov, Mapping) or not prov:
        return False, "missing provenance mapping"

    raw_head = prov.get("git_head")
    if not isinstance(raw_head, str) or not _HEX40_RE.match(raw_head.strip()):
        return False, f"invalid git_head={raw_head!r}"
    git_head = raw_head.strip()

    if expected_git_head is not None:
        if not isinstance(expected_git_head, str) or not _HEX40_RE.match(
            expected_git_head.strip()
        ):
            return False, f"invalid expected_git_head={expected_git_head!r}"
        if git_head != expected_git_head.strip():
            return (
                False,
                f"git_head mismatch: got {git_head!r}, expected {expected_git_head.strip()!r}",
            )

    if prov.get("git_dirty") is not False:
        return False, f"git_dirty must be exact False, got {prov.get('git_dirty')!r}"

    mod_cnt = prov.get("git_modified_count")
    if not _is_strict_int(mod_cnt) or mod_cnt != 0:
        return False, f"git_modified_count must be exact int 0, got {mod_cnt!r}"

    raw_diff = prov.get("git_diff_sha256")
    if not isinstance(raw_diff, str) or raw_diff.strip() != "clean":
        return False, f"git_diff_sha256 must be 'clean', got {raw_diff!r}"

    raw_untr = prov.get("untracked_files_sha256")
    if not isinstance(raw_untr, str) or raw_untr.strip() != "none":
        return False, f"untracked_files_sha256 must be 'none', got {raw_untr!r}"

    raw_wt = prov.get("worktree_content_sha256")
    expected_wt = compute_worktree_content_sha256(git_head, "clean", "none")
    if not isinstance(raw_wt, str) or raw_wt.strip() != expected_wt:
        return False, f"worktree_content_sha256 mismatch: {raw_wt!r} != {expected_wt!r}"

    if require_estimator_tree_match:
        if (
            not isinstance(expected_frozen_estimator_commit, str)
            or not _HEX40_RE.match(expected_frozen_estimator_commit.strip())
        ):
            return (
                False,
                f"invalid expected_frozen_estimator_commit={expected_frozen_estimator_commit!r}",
            )
        raw_fec = prov.get("frozen_estimator_commit")
        if (
            not isinstance(raw_fec, str)
            or raw_fec.strip() != expected_frozen_estimator_commit.strip()
        ):
            return (
                False,
                f"frozen_estimator_commit mismatch: got {raw_fec!r}, expected {expected_frozen_estimator_commit.strip()!r}",
            )
        if prov.get("estimator_tree_matches_frozen") is not True:
            return (
                False,
                f"estimator_tree_matches_frozen must be True, got {prov.get('estimator_tree_matches_frozen')!r}",
            )

    enc = prov.get("clinical_encoder_provenance")
    if not isinstance(enc, Mapping):
        return False, "missing clinical_encoder_provenance"
    raw_w = enc.get("weights_sha256")
    raw_t = enc.get("tokenizer_sha256")
    if not isinstance(raw_w, str) or raw_w.strip() != expected_encoder_weights_sha256.strip():
        return (
            False,
            f"encoder weights_sha256 mismatch: got {raw_w!r}, expected {expected_encoder_weights_sha256!r}",
        )
    if not isinstance(raw_t, str) or raw_t.strip() != expected_encoder_tokenizer_sha256.strip():
        return (
            False,
            f"encoder tokenizer_sha256 mismatch: got {raw_t!r}, expected {expected_encoder_tokenizer_sha256!r}",
        )

    if require_manifest:
        raw_m = prov.get("adv_r9_sealed_manifest_sha256")
        if not isinstance(raw_m, str) or raw_m.strip() != expected_manifest_sha256.strip():
            return (
                False,
                f"adv_r9_sealed_manifest_sha256 mismatch: got {raw_m!r}, expected {expected_manifest_sha256!r}",
            )
        if expected_generator_sha256 is not None:
            raw_g = prov.get("adv_r9_sealed_generator_sha256")
            if (
                not isinstance(raw_g, str)
                or raw_g.strip() != expected_generator_sha256.strip()
            ):
                return (
                    False,
                    f"adv_r9_sealed_generator_sha256 mismatch: got {raw_g!r}, expected {expected_generator_sha256!r}",
                )

    return True, "ok"


# ---------------------------------------------------------------------------
# Split-Agnostic Paired Numeric-Note Ablations (protocol_r9.md §3)
# ---------------------------------------------------------------------------


def build_paired_numeric_ablation_histories(
    histories: tuple[PatientHistory, ...],
    *,
    templates_by_split: Mapping[str, Mapping[str, Sequence[str]]],
    draw_idx: int,
    is_q: bool,
    control_kind: str,
    role_keys: Sequence[str] | None = None,
) -> tuple[PatientHistory, ...]:
    """Construct exact protocol_r9.md §3 paired numeric ablation controls (split-agnostic)."""
    split_key = "q" if is_q else "ctx"
    if split_key not in templates_by_split:
        raise ValueError(f"templates_by_split missing split {split_key!r}")
    tb = templates_by_split[split_key]
    if role_keys is None:
        ctx_keys = tuple(templates_by_split["ctx"].keys())
        q_keys = tuple(templates_by_split["q"].keys())
        if ctx_keys != q_keys or len(ctx_keys) != 3:
            raise ValueError(
                f"Inconsistent numeric template role keys: ctx={ctx_keys!r} vs q={q_keys!r}"
            )
        rkeys = ctx_keys
    else:
        rkeys = tuple(role_keys)
        if len(rkeys) != 3:
            raise ValueError(f"Expected exactly 3 numeric role keys, got {rkeys!r}")

    if control_kind == "numeric_digit_blind":
        out_hs: list[PatientHistory] = []
        for h in histories:
            new_notes: list[PatientNote] = []
            for nt in h.notes:
                spans: list[tuple[int, int, str]] = []
                for rk in rkeys:
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        pat = (
                            re.escape(pre)
                            + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)"
                            + re.escape(post)
                        )
                        for m in re.finditer(pat, nt.text):
                            masked_val = re.sub(r"[0-9]", "0", m.group(1))
                            spans.append((m.start(1), m.end(1), masked_val))
                txt = nt.text
                for st_pos, en_pos, rep in sorted(
                    spans, key=lambda x: x[0], reverse=True
                ):
                    txt = txt[:st_pos] + rep + txt[en_pos:]
                new_notes.append(PatientNote(nt.day, nt.note_type, txt))
            out_hs.append(
                PatientHistory(
                    notes=tuple(new_notes),
                    labs=h.labs,
                    vitals=h.vitals,
                    pros=h.pros,
                    encounters=h.encounters,
                )
            )
        return tuple(out_hs)

    if control_kind == "numeric_value_rand":
        rng_p = np.random.default_rng(
            np.random.SeedSequence([20260909, int(draw_idx), 1 if is_q else 0])
        )
        slot_records: list[list[dict[int, tuple[str, str, list[tuple[int, int]]]]]] = []
        units_per_role: list[set[str]] = [set(), set(), set()]
        for h in histories:
            snotes = sorted(h.notes, key=lambda n: n.day)
            if len(snotes) < 2:
                raise RuntimeError(
                    f"Expected >= 2 visits per patient for numeric_value_rand, got {len(snotes)}"
                )
            p_visits: list[dict[int, tuple[str, str, list[tuple[int, int]]]]] = []
            for nt in snotes:
                v_roles: dict[int, tuple[str, str, list[tuple[int, int]]]] = {}
                for role_idx, rk in enumerate(rkeys):
                    spans_vr: list[tuple[int, int]] = []
                    val_str: str | None = None
                    unit_str: str | None = None
                    for tm in tb[rk]:
                        pre, post = tm.split("{val}")
                        pat = (
                            re.escape(pre)
                            + r"([0-9]+(?:\.[0-9]+)?)\s+([A-Za-z0-9/]+)"
                            + re.escape(post)
                        )
                        for m in re.finditer(pat, nt.text):
                            spans_vr.append((m.start(1), m.end(1)))
                            val_str = m.group(1)
                            unit_str = m.group(2)
                    if not spans_vr or val_str is None or unit_str is None:
                        raise RuntimeError(
                            f"Failed to match numeric slot role={rk!r} on draw={draw_idx}, is_q={is_q}"
                        )
                    units_per_role[role_idx].add(unit_str)
                    v_roles[role_idx] = (val_str, unit_str, spans_vr)
                p_visits.append(v_roles)
            slot_records.append(p_visits)

        unit_order = [sorted(us) for us in units_per_role]
        replacements: dict[tuple[int, int, int], str] = {}
        for visit_tag in (0, 1):
            for role_idx in (0, 1, 2):
                for unit_str in unit_order[role_idx]:
                    pool_pidxs = [
                        p_i
                        for p_i in range(len(histories))
                        if slot_records[p_i][visit_tag][role_idx][1] == unit_str
                    ]
                    if not pool_pidxs:
                        continue
                    perm = rng_p.permutation(len(pool_pidxs))
                    orig_vals = [
                        slot_records[p_i][visit_tag][role_idx][0]
                        for p_i in pool_pidxs
                    ]
                    for k_pos, p_i in enumerate(pool_pidxs):
                        replacements[(p_i, visit_tag, role_idx)] = orig_vals[
                            int(perm[k_pos])
                        ]

        out_hs = []
        for p_i, h in enumerate(histories):
            snotes = sorted(h.notes, key=lambda n: n.day)
            new_notes = []
            for visit_tag, nt in enumerate(snotes):
                reps: list[tuple[int, int, str]] = []
                for role_idx in (0, 1, 2):
                    new_val = replacements[(p_i, visit_tag, role_idx)]
                    for st_pos, en_pos in slot_records[p_i][visit_tag][role_idx][2]:
                        reps.append((st_pos, en_pos, new_val))
                txt = nt.text
                for st_pos, en_pos, new_val in sorted(
                    reps, key=lambda x: x[0], reverse=True
                ):
                    txt = txt[:st_pos] + new_val + txt[en_pos:]
                new_notes.append(PatientNote(nt.day, nt.note_type, txt))
            out_hs.append(
                PatientHistory(
                    notes=tuple(new_notes),
                    labs=h.labs,
                    vitals=h.vitals,
                    pros=h.pros,
                    encounters=h.encounters,
                )
            )
        return tuple(out_hs)

    raise ValueError(f"Unknown control_kind={control_kind!r}")


def apply_paired_numeric_control(
    study: FactualStudy,
    *,
    templates_by_split: Mapping[str, Mapping[str, Sequence[str]]],
    control_kind: str,
    draw_idx: int,
    role_keys: Sequence[str] | None = None,
) -> FactualStudy:
    if control_kind == "factual":
        return study
    if study.histories_ctx is None or study.histories_q is None:
        raise ValueError("Paired numeric control requires non-None histories_ctx and histories_q")
    h_ctx = build_paired_numeric_ablation_histories(
        study.histories_ctx,
        templates_by_split=templates_by_split,
        draw_idx=draw_idx,
        is_q=False,
        control_kind=control_kind,
        role_keys=role_keys,
    )
    h_q = build_paired_numeric_ablation_histories(
        study.histories_q,
        templates_by_split=templates_by_split,
        draw_idx=draw_idx,
        is_q=True,
        control_kind=control_kind,
        role_keys=role_keys,
    )
    return FactualStudy(
        study_id=study.study_id,
        outcome_type=study.outcome_type,
        modality=study.modality,
        A_ctx=study.A_ctx,
        Y_ctx=study.Y_ctx,
        n_q=study.n_q,
        X_manual_ctx=study.X_manual_ctx,
        X_manual_q=study.X_manual_q,
        manual_feature_names=study.manual_feature_names,
        histories_ctx=h_ctx,
        histories_q=h_q,
        event_ctx=study.event_ctx,
        horizon=study.horizon,
        event_time_ctx=study.event_time_ctx,
        event_indicator_ctx=study.event_indicator_ctx,
        rmst_horizon=study.rmst_horizon,
    )


# ---------------------------------------------------------------------------
# Per-Study `.npz` Persistence & Bit-Exact `r9_pred_digest_v2` Round-Trip
# ---------------------------------------------------------------------------


def _prediction_bundle_sha256(pred_digest: str, extra_sha256: str) -> str:
    return _sha256_bytes(f"{pred_digest}|{extra_sha256}".encode("utf-8"))


def save_r9_prediction_npz(
    pred: CausalPrediction,
    predictions_dir: Path,
    *,
    suite: str,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    study_id: str,
    seed: int,
    study_input_digest: str,
    require_v2_strict: bool,
) -> dict[str, Any]:
    """Persist full prediction arrays + exact pred.extra JSON and self-verify bit-exact digest round-trip."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    safe_name = (
        f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}__{study_id}__s{int(seed)}.npz"
    ).replace("/", "_")
    npz_path = predictions_dir / safe_name

    extra_raw = dict(pred.extra) if isinstance(pred.extra, Mapping) else {}
    digest_version = "v3" if require_v2_strict else "v1"

    if require_v2_strict:
        # Strict R9 candidate: pred.extra MUST be directly RFC-8259 JSON-clean (allow_nan=False)
        extra_str = json.dumps(extra_raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
        pred_digest = str(
            pred.digest(study_id, variant, version="v3", strict=True)
        )
    else:
        # Legacy v35_base: sanitize numpy/NaN fields in extra, compute legacy v1 digest
        extra_str = json.dumps(
            _json_safe(extra_raw), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        pred_digest = str(
            pred.digest(study_id, variant, version="v1", strict=False)
        )

    if not _HEX64_RE.match(pred_digest):
        raise ValueError(f"Invalid prediction digest {pred_digest!r} for {safe_name}")

    extra_sha = _sha256_bytes(extra_str.encode("utf-8"))
    bundle_sha = _prediction_bundle_sha256(pred_digest, extra_sha)

    has_prop = pred.propensity_q is not None
    meta = {
        "schema_version": SEALED_RUN_SCHEMA_VERSION,
        "suite": str(suite),
        "variant": str(variant),
        "law_id": str(law_id),
        "draw_idx": int(draw_idx),
        "control_kind": str(control_kind),
        "study_id": str(study_id),
        "seed": int(seed),
        "study_input_digest": str(study_input_digest),
        "digest_version": digest_version,
        "strict_v2": bool(require_v2_strict),
        "prediction_digest": pred_digest,
        "extra_sha256": extra_sha,
        "bundle_sha256": bundle_sha,
        "abstained": bool(extra_raw.get("abstained", False)),
        "n_q": int(len(pred.cate)),
    }
    meta_str = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False)

    tmp_path = predictions_dir / f".{safe_name}.tmp.{os.getpid()}.{time.time_ns()}.npz"
    np.savez_compressed(
        tmp_path,
        mu0=np.asarray(pred.mu0, dtype=np.float64),
        mu1=np.asarray(pred.mu1, dtype=np.float64),
        cate=np.asarray(pred.cate, dtype=np.float64),
        propensity_q=(
            np.asarray(pred.propensity_q, dtype=np.float64)
            if has_prop
            else np.zeros(0, dtype=np.float64)
        ),
        has_propensity_q=np.asarray([1 if has_prop else 0], dtype=np.int8),
        scalars=np.asarray(
            [
                float(pred.ate),
                float(pred.ate_se),
                float(pred.ate_ci_low),
                float(pred.ate_ci_high),
            ],
            dtype=np.float64,
        ),
        extra_json=np.asarray(extra_str),
        meta_json=np.asarray(meta_str),
    )
    os.replace(tmp_path, npz_path)

    # Mandatory immediate round-trip verification from disk!
    rt_pred, rt_meta, rt_extra_str = load_r9_prediction_npz(npz_path)
    rt_digest = str(
        rt_pred.digest(
            study_id,
            variant,
            version=digest_version,
            strict=bool(require_v2_strict),
        )
    )
    if rt_digest != pred_digest:
        raise RuntimeError(
            f"NPZ round-trip digest mismatch for {safe_name}: live={pred_digest} vs reloaded={rt_digest}"
        )
    if _sha256_bytes(rt_extra_str.encode("utf-8")) != extra_sha:
        raise RuntimeError(f"NPZ round-trip extra_sha256 mismatch for {safe_name}")

    npz_file_sha = _sha256_file(npz_path)
    return {
        "npz_file": safe_name,
        "npz_file_sha256": npz_file_sha,
        "prediction_digest": pred_digest,
        "digest_version": digest_version,
        "extra_sha256": extra_sha,
        "bundle_sha256": bundle_sha,
        "abstained": bool(meta["abstained"]),
        "n_q": int(meta["n_q"]),
        "study_id": str(study_id),
        "variant": str(variant),
        "law_id": str(law_id),
        "draw_idx": int(draw_idx),
        "control_kind": str(control_kind),
        "seed": int(seed),
        "study_input_digest": str(study_input_digest),
    }


def load_r9_prediction_npz(
    npz_path: Path,
) -> tuple[CausalPrediction, dict[str, Any], str]:
    """Load persisted CausalPrediction, metadata dict, and raw extra_json string from `.npz`."""
    with np.load(npz_path, allow_pickle=False) as z:
        sc = np.asarray(z["scalars"], dtype=np.float64).reshape(-1)
        if sc.size != 4:
            raise ValueError(f"Malformed scalars shape {sc.shape} in {npz_path}")
        has_prop = bool(int(np.asarray(z["has_propensity_q"]).reshape(-1)[0]))
        extra_str = str(z["extra_json"].item())
        meta_str = str(z["meta_json"].item())
        extra_obj = json.loads(extra_str)
        meta_obj = json.loads(meta_str)
        if not isinstance(extra_obj, dict) or not isinstance(meta_obj, dict):
            raise ValueError(f"Malformed extra_json/meta_json in {npz_path}")
        pred = CausalPrediction(
            mu0=np.asarray(z["mu0"], dtype=np.float64),
            mu1=np.asarray(z["mu1"], dtype=np.float64),
            cate=np.asarray(z["cate"], dtype=np.float64),
            propensity_q=(
                np.asarray(z["propensity_q"], dtype=np.float64) if has_prop else None
            ),
            ate=float(sc[0]),
            ate_se=float(sc[1]),
            ate_ci_low=float(sc[2]),
            ate_ci_high=float(sc[3]),
            extra=extra_obj,
        )
    return pred, meta_obj, extra_str


def make_emission_commitment(
    art: Mapping[str, Any],
    *,
    suite: str,
    provenance: Mapping[str, Any],
    runtime_sec: float | None = None,
) -> dict[str, Any]:
    """Create one canonical emission-time cryptographic commitment entry (including runtime_sec)."""
    enc = provenance.get("clinical_encoder_provenance") or {}
    rt_raw = art.get("runtime_sec") if runtime_sec is None else runtime_sec
    if (
        rt_raw is None
        or isinstance(rt_raw, bool)
        or not isinstance(rt_raw, (int, float))
        or not math.isfinite(float(rt_raw))
        or float(rt_raw) < 0.0
    ):
        raise ValueError(f"Invalid or missing commitment runtime_sec={rt_raw!r}")
    return {
        "schema_version": EMISSION_COMMITMENT_SCHEMA_VERSION,
        "suite": str(suite),
        "variant": str(art["variant"]),
        "law_id": str(art["law_id"]),
        "draw_idx": int(art["draw_idx"]),
        "control_kind": str(art["control_kind"]),
        "study_id": str(art["study_id"]),
        "seed": int(art["seed"]),
        "study_input_digest": str(art["study_input_digest"]),
        "npz_file": str(art["npz_file"]),
        "npz_file_sha256": str(art["npz_file_sha256"]),
        "prediction_digest": str(art["prediction_digest"]),
        "digest_version": str(art["digest_version"]),
        "extra_sha256": str(art["extra_sha256"]),
        "bundle_sha256": str(art["bundle_sha256"]),
        "abstained": bool(art["abstained"]),
        "n_q": int(art["n_q"]),
        "runtime_sec": float(rt_raw),
        "git_head": str(provenance["git_head"]),
        "worktree_content_sha256": str(provenance["worktree_content_sha256"]),
        "manifest_sha256": str(provenance.get("adv_r9_sealed_manifest_sha256") or ""),
        "encoder_weights_sha256": str(enc.get("weights_sha256") or ""),
        "encoder_tokenizer_sha256": str(enc.get("tokenizer_sha256") or ""),
        "emitted_utc": _utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Frozen Text Controls (content_free + tokenizer_surface)
# ---------------------------------------------------------------------------


def _study_has_ctx_notes(study: FactualStudy) -> bool:
    if study.histories_ctx is None:
        return False
    return any(
        any(
            math.isfinite(float(nt.day))
            and float(nt.day) <= 0.0
            and str(nt.text or "").strip()
            for nt in h.notes
        )
        for h in study.histories_ctx
    )


def _evaluate_frozen_text_controls(
    study: FactualStudy, truth: Any, *, law_id: str, draw_idx: int
) -> dict[str, Any]:
    from benchmarks.swarm_bench_v1.content_free_text_controls import (
        evaluate_content_free_surface_controls,
    )
    from benchmarks.swarm_bench_v1.tokenizer_surface_controls import (
        evaluate_tokenizer_surface_controls,
    )

    has_partial_notes = bool(
        study.histories_ctx is not None
        and any(len(h.notes) == 0 for h in study.histories_ctx)
    )
    cf = evaluate_content_free_surface_controls(
        study,
        truth,
        include_note_presence_baseline=has_partial_notes,
        include_within_ctx_oof=True,
    )
    ts = evaluate_tokenizer_surface_controls(
        study,
        truth,
        include_note_presence_baseline=has_partial_notes,
        include_within_ctx_oof=True,
    )
    return _json_safe(
        {
            "study_id": str(study.study_id),
            "law_id": str(law_id),
            "draw_idx": int(draw_idx),
            "content_free_text_controls": cf,
            "tokenizer_surface_controls": ts,
        }
    )


def validate_frozen_text_control_entry(tc: Any) -> tuple[bool, str]:
    """Authenticate frozen_text_controls schema, canonical family roster, and bounded R^2."""
    if not isinstance(tc, Mapping):
        return False, "entry must be a mapping"
    sid = tc.get("study_id")
    lid = tc.get("law_id")
    di = tc.get("draw_idx")
    if not isinstance(sid, str) or not sid.strip():
        return False, "missing study_id"
    if not isinstance(lid, str) or not lid.strip():
        return False, f"{sid}: missing law_id"
    if not _is_strict_int(di) or di < 0:
        return False, f"{sid}: invalid draw_idx={di!r}"
    for ctrl_key, exp_fams in (
        ("content_free_text_controls", _CANONICAL_CF_FAMILIES),
        ("tokenizer_surface_controls", _CANONICAL_TS_FAMILIES),
    ):
        blk = tc.get(ctrl_key)
        if not isinstance(blk, Mapping):
            return False, f"{sid}: missing {ctrl_key}"
        fams = blk.get("families")
        if not isinstance(fams, Mapping) or set(fams.keys()) != exp_fams:
            return False, f"{sid}: {ctrl_key}.families keys mismatch"
        for fk, fv in fams.items():
            if not isinstance(fv, Mapping):
                return False, f"{sid}: {ctrl_key}.families[{fk!r}] non-mapping"
            for rk in ("prop_r2", "within_ctx_prop_r2"):
                rv = fv.get(rk)
                if (
                    rv is None
                    or isinstance(rv, bool)
                    or not isinstance(rv, (int, float))
                    or not math.isfinite(float(rv))
                    or float(rv) > 1.0 + 1e-6
                ):
                    return False, f"{sid}: {ctrl_key}.{fk}.{rk}={rv!r} invalid"
    return True, "ok"


def summarize_frozen_text_controls(
    text_controls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {"n_studies": len(text_controls)}
    for ctrl_key in ("content_free_text_controls", "tokenizer_surface_controls"):
        raw_all_ac: list[float] = []
        raw_all_wi: list[float] = []
        raw_full_ac: list[float] = []
        raw_full_wi: list[float] = []
        delta_part_ac: list[float] = []
        delta_part_wi: list[float] = []
        for entry in text_controls:
            cblk = entry.get(ctrl_key)
            if not isinstance(cblk, Mapping):
                continue
            fams = cblk.get("families")
            if not isinstance(fams, Mapping):
                continue
            for fv in fams.values():
                if not isinstance(fv, Mapping):
                    continue
                is_partial = "delta_prop_r2_above_has_notes" in fv
                if fv.get("prop_r2") is not None:
                    raw_all_ac.append(float(fv["prop_r2"]))
                    if not is_partial:
                        raw_full_ac.append(float(fv["prop_r2"]))
                if fv.get("within_ctx_prop_r2") is not None:
                    raw_all_wi.append(float(fv["within_ctx_prop_r2"]))
                    if not is_partial:
                        raw_full_wi.append(float(fv["within_ctx_prop_r2"]))
                if is_partial:
                    if fv.get("delta_prop_r2_above_has_notes") is not None:
                        delta_part_ac.append(float(fv["delta_prop_r2_above_has_notes"]))
                    if fv.get("within_ctx_delta_prop_r2_above_has_notes") is not None:
                        delta_part_wi.append(
                            float(fv["within_ctx_delta_prop_r2_above_has_notes"])
                        )
        out[ctrl_key] = {
            "raw_all_max_across_prop_r2": max(raw_all_ac) if raw_all_ac else None,
            "raw_all_max_within_prop_r2": max(raw_all_wi) if raw_all_wi else None,
            "raw_full_note_max_across_prop_r2": max(raw_full_ac) if raw_full_ac else None,
            "raw_full_note_max_within_prop_r2": max(raw_full_wi) if raw_full_wi else None,
            "delta_above_has_notes_partial_max_across_prop_r2": (
                max(delta_part_ac) if delta_part_ac else None
            ),
            "delta_above_has_notes_partial_max_within_prop_r2": (
                max(delta_part_wi) if delta_part_wi else None
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Full-Arg Validation Helper & Worker Execution
# ---------------------------------------------------------------------------


def _ctx_bounds_for_validate(
    study: FactualStudy,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if study.outcome_type == "binary":
        y = np.asarray(study.Y_ctx, dtype=np.float64)
        return y, y
    if study.outcome_type == "rmst":
        assert (
            study.event_time_ctx is not None
            and study.event_indicator_ctx is not None
            and study.rmst_horizon is not None
        )
        h_val = float(study.rmst_horizon)
        if not (math.isfinite(h_val) and h_val > 0.0):
            raise ValueError(f"RMST horizon must be finite and > 0, got {h_val!r}")
        t_norm = np.asarray(study.event_time_ctx, dtype=np.float64) / h_val
        y_lo = np.clip(t_norm, 0.0, 1.0) * h_val
        observed = (
            (np.asarray(study.event_indicator_ctx) == 1)
            & (t_norm < 1.0 - 1e-12)
        )
        y_hi = np.where(observed, y_lo, h_val)
        return y_lo, y_hi
    return None, None


def validate_prediction_full_args(
    pred: CausalPrediction,
    study: FactualStudy,
    *,
    seed: int = EXPECTED_SEED,
    n_folds: int = 5,
) -> bool:
    """Invoke full-arg CausalPrediction.validate(..., seed=...) using exact context bounds (P0-06B)."""
    horizon = float(study.rmst_horizon) if study.rmst_horizon is not None else None
    if study.outcome_type == "binary":
        ctx_scale = 1.0
    elif study.outcome_type == "rmst" and horizon is not None:
        ctx_scale = float(horizon)
    else:
        ctx_scale = max(float(np.std(study.Y_ctx, ddof=0)), 1e-12)

    val_params = inspect.signature(pred.validate).parameters
    if "y_lo_ctx" in val_params:
        y_lo_ctx, y_hi_ctx = _ctx_bounds_for_validate(study)
        val_kw: dict[str, Any] = {
            "horizon": horizon,
            "n_ctx": study.n_ctx,
            "ctx_outcome_scale": ctx_scale,
            "a_ctx": study.A_ctx,
            "y_lo_ctx": y_lo_ctx,
            "y_hi_ctx": y_hi_ctx,
        }
        if "seed" in val_params:
            val_kw["seed"] = int(seed)
        if "n_folds" in val_params:
            val_kw["n_folds"] = int(n_folds)
        pred.validate(study.n_q, study.outcome_type, **val_kw)
        return True
    pred.validate(study.n_q, study.outcome_type, horizon=horizon)
    return False


def _build_r9_estimator(variant: str) -> Any:
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    base_kw: dict[str, Any] = {"n_fold_jobs": 1, "neural_device": "cpu"}
    if variant == "v35_base":
        return UnifiedCausalPipelineV35(**base_kw)
    if variant == "round9_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round9_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round9_unified() not found in this checkout"
            )
        return UnifiedCausalPipelineV35.round9_unified(**base_kw)
    raise ValueError(f"Unsupported variant={variant!r}")


def _worker_run_sealed_estimator_job(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one sealed (law, draw, variant, control) job in a single-threaded worker."""
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    from benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps import (
        R9_SEALED_NUMERIC_TEMPLATES,
        get_adversarial_healthcare_r9_sealed_eval_laws,
    )
    from scripts.swarm import run_r9_dev_sweep as dev_adj

    law_id = str(task["law_id"])
    draw_idx = int(task["draw_idx"])
    control_kind = str(task["control_kind"])
    variant = str(task["variant"])
    seed = int(task["seed"])
    provenance = dict(task["provenance"])
    job_path = Path(task["job_path"])
    commit_path = Path(task["commit_path"])
    predictions_dir = Path(task["predictions_dir"])
    allow_resume = bool(task.get("allow_resume", False))
    claim_id = task.get("claim_id")
    claim_nonce = task.get("claim_nonce")
    expected_ledger_entry = task.get("expected_ledger_entry")

    laws_by_id = {lw.law_id: lw for lw in get_adversarial_healthcare_r9_sealed_eval_laws()}
    law = laws_by_id[law_id]
    study_raw, truth = law.sample_draw(draw_idx)
    if getattr(truth, "tier", None) != SUITE_NAME:
        raise RuntimeError(
            f"Unexpected truth tier {getattr(truth, 'tier', None)!r} for {law_id} d={draw_idx}"
        )

    study = apply_paired_numeric_control(
        study_raw,
        templates_by_split=R9_SEALED_NUMERIC_TEMPLATES,
        control_kind=control_kind,
        draw_idx=draw_idx,
    )
    study_digest = study.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{control_kind}"
    full_key = f"{variant}__{job_key}"
    require_v2_strict = variant == "round9_unified"

    # P0-02D: Fresh runs NEVER adopt pre-existing output; recovery NEVER silently falls through
    # to estimator re-execution if an externally recorded completed checkpoint is missing/corrupt!
    if not allow_resume:
        if job_path.exists() or commit_path.exists():
            raise RuntimeError(
                f"Refusing fresh execution for {full_key}: pre-existing job/commitment file found "
                f"({job_path} / {commit_path}); fresh acquisition cannot adopt existing output."
            )
    else:
        if expected_ledger_entry is not None:
            if not (job_path.is_file() and commit_path.is_file()):
                raise RuntimeError(
                    f"Refusing recovery re-execution for {full_key}: externally recorded completed "
                    f"checkpoint missing on disk ({job_path} / {commit_path})."
                )
            if _sha256_file(job_path) != str(expected_ledger_entry["job_file_sha256"]):
                raise RuntimeError(
                    f"Refusing recovery re-execution for {full_key}: job JSON SHA-256 mismatch vs external ledger."
                )
            if _sha256_file(commit_path) != str(expected_ledger_entry["commit_file_sha256"]):
                raise RuntimeError(
                    f"Refusing recovery re-execution for {full_key}: commitment JSON SHA-256 mismatch vs external ledger."
                )
            existing_job = json.loads(job_path.read_text(encoding="utf-8"))
            existing_comm = json.loads(commit_path.read_text(encoding="utf-8"))
            npz_p = predictions_dir / str(existing_comm["npz_file"])
            if not npz_p.is_file() or _sha256_file(npz_p) != str(expected_ledger_entry["npz_file_sha256"]):
                raise RuntimeError(
                    f"Refusing recovery re-execution for {full_key}: prediction NPZ missing or corrupted vs external ledger."
                )
            if claim_id is not None and (
                existing_job.get("claim_id") != claim_id or existing_comm.get("claim_id") != claim_id
            ):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: checkpoint claim_id mismatch."
                )
            if (
                existing_job.get("status") != "ok"
                or existing_job.get("variant") != variant
                or existing_job.get("commit_sha") != provenance["git_head"]
                or existing_job.get("study_input_digest") != study_digest
                or existing_comm.get("git_head") != provenance["git_head"]
                or existing_comm.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
            ):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: externally recorded checkpoint provenance mismatch."
                )
            return {
                "full_key": full_key,
                "job_key": job_key,
                "variant": variant,
                "resumed": True,
                "already_in_ledger": True,
                "status": "ok",
                "runtime_sec": float(existing_comm["runtime_sec"]),
                "state": existing_job.get("validation", {}).get("state"),
                "abstained": existing_job.get("decision", {}).get("abstained"),
                "commitment": existing_comm,
                "job_path": str(job_path),
                "commit_path": str(commit_path),
            }
        elif job_path.exists() or commit_path.exists():
            # Unrecorded partial checkpoint from a crash right before ledger append: accept ONLY if
            # strictly bound to this exact claim_id + provenance + valid NPZ; refuse unrelated files!
            if not (job_path.is_file() and commit_path.is_file()):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: incomplete unrecorded checkpoint on disk."
                )
            existing_job = json.loads(job_path.read_text(encoding="utf-8"))
            existing_comm = json.loads(commit_path.read_text(encoding="utf-8"))
            npz_p = predictions_dir / str(existing_comm.get("npz_file") or "")
            if (
                claim_id is None
                or existing_job.get("claim_id") != claim_id
                or existing_comm.get("claim_id") != claim_id
                or existing_job.get("status") != "ok"
                or existing_job.get("variant") != variant
                or existing_job.get("commit_sha") != provenance["git_head"]
                or existing_job.get("study_input_digest") != study_digest
                or existing_comm.get("git_head") != provenance["git_head"]
                or existing_comm.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
                or not npz_p.is_file()
                or _sha256_file(npz_p) != existing_comm.get("npz_file_sha256")
            ):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: pre-existing file is not a valid checkpoint "
                    "bound to this claim_id & provenance."
                )
            return {
                "full_key": full_key,
                "job_key": job_key,
                "variant": variant,
                "resumed": True,
                "already_in_ledger": False,
                "status": "ok",
                "runtime_sec": float(existing_comm["runtime_sec"]),
                "state": existing_job.get("validation", {}).get("state"),
                "abstained": existing_job.get("decision", {}).get("abstained"),
                "commitment": existing_comm,
                "job_path": str(job_path),
                "commit_path": str(commit_path),
            }

    t0 = time.perf_counter()
    try:
        est = _build_r9_estimator(variant)
        pred = est.fit_predict(study, seed=seed)
        elapsed = time.perf_counter() - t0

        art = save_r9_prediction_npz(
            pred,
            predictions_dir,
            suite=SUITE_NAME,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=control_kind,
            study_id=study.study_id,
            seed=seed,
            study_input_digest=study_digest,
            require_v2_strict=require_v2_strict,
        )
        record = dev_adj._evaluate_single_prediction(
            law=law,
            draw_idx=draw_idx,
            control_kind=control_kind,
            study=study,
            truth=truth,
            pred=pred,
            variant=variant,
            runtime_sec=elapsed,
            commit_sha=str(provenance["git_head"]),
            study_digest=study_digest,
        )
        record["suite"] = SUITE_NAME
        record["seed"] = int(seed)
        record["study_id"] = str(study.study_id)
        record["error"] = None
        record["traceback"] = None
        record["has_ctx_notes"] = bool(_study_has_ctx_notes(study))
        record["prediction_artifact"] = art
        record["worktree_content_sha256"] = str(provenance["worktree_content_sha256"])
        if claim_id is not None:
            record["claim_id"] = str(claim_id)
        if claim_nonce is not None:
            record["claim_nonce"] = str(claim_nonce)

        comm = make_emission_commitment(
            art, suite=SUITE_NAME, provenance=provenance, runtime_sec=float(elapsed)
        )
        if claim_id is not None:
            comm["claim_id"] = str(claim_id)
        if claim_nonce is not None:
            comm["claim_nonce"] = str(claim_nonce)
        _durable_atomic_write_json(job_path, record)
        _durable_atomic_write_json(commit_path, comm, sanitize=False)
        return {
            "full_key": full_key,
            "job_key": job_key,
            "variant": variant,
            "resumed": False,
            "already_in_ledger": False,
            "status": "ok",
            "runtime_sec": float(elapsed),
            "state": record["validation"]["state"],
            "abstained": record["decision"]["abstained"],
            "commitment": comm,
            "job_path": str(job_path),
            "commit_path": str(commit_path),
        }
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        err_rec = {
            "job_key": job_key,
            "suite": SUITE_NAME,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "variant": variant,
            "seed": int(seed),
            "commit_sha": str(provenance["git_head"]),
            "study_id": str(study.study_id),
            "study_input_digest": study_digest,
            "runtime_sec": float(elapsed),
            "law_id": law_id,
            "draw_idx": int(draw_idx),
            "control_kind": control_kind,
        }
        _atomic_write_json(job_path, err_rec)
        return {
            "full_key": full_key,
            "job_key": job_key,
            "variant": variant,
            "resumed": False,
            "status": "error",
            "runtime_sec": float(elapsed),
            "state": "ERROR",
            "error": err_rec["error"],
            "commitment": None,
        }


def _worker_run_text_control_job(task: dict[str, Any]) -> dict[str, Any] | None:
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps import (
        get_adversarial_healthcare_r9_sealed_eval_laws,
    )

    law_id = str(task["law_id"])
    draw_idx = int(task["draw_idx"])
    laws_by_id = {lw.law_id: lw for lw in get_adversarial_healthcare_r9_sealed_eval_laws()}
    law = laws_by_id[law_id]
    study, truth = law.sample_draw(draw_idx)
    if not _study_has_ctx_notes(study):
        return None
    return _evaluate_frozen_text_controls(study, truth, law_id=law_id, draw_idx=draw_idx)


# ---------------------------------------------------------------------------
# Authoritative Fail-Closed Offline Verifier (`verify_sealed_run`)
# ---------------------------------------------------------------------------


def _json_values_match(
    submitted: Any, fresh: Any, *, path: str = "", tol: float = 1e-9
) -> tuple[bool, str]:
    """Strict recursive equality over JSON-sanitized values (exact bool/int/str, 1e-9 float tol)."""
    if fresh is None or submitted is None:
        if fresh is None and submitted is None:
            return True, "ok"
        return False, f"{path}: submitted={submitted!r} vs fresh={fresh!r}"
    if isinstance(fresh, bool) or isinstance(submitted, bool):
        if type(fresh) is bool and type(submitted) is bool and fresh is submitted:
            return True, "ok"
        return False, f"{path}: bool mismatch submitted={submitted!r} vs fresh={fresh!r}"
    if _is_strict_int(fresh) and _is_strict_int(submitted):
        if submitted == fresh:
            return True, "ok"
        return False, f"{path}: int mismatch submitted={submitted!r} vs fresh={fresh!r}"
    if isinstance(fresh, (int, float)) and isinstance(submitted, (int, float)):
        sf, ff = float(submitted), float(fresh)
        if not (math.isfinite(sf) and math.isfinite(ff)):
            return False, f"{path}: non-finite submitted={sf!r} vs fresh={ff!r}"
        if not math.isclose(sf, ff, rel_tol=tol, abs_tol=tol):
            return False, f"{path}: float mismatch submitted={sf} vs fresh={ff}"
        return True, "ok"
    if isinstance(fresh, str) and isinstance(submitted, str):
        if submitted == fresh:
            return True, "ok"
        return False, f"{path}: str mismatch submitted={submitted!r} vs fresh={fresh!r}"
    if isinstance(fresh, Mapping) and isinstance(submitted, Mapping):
        if set(submitted.keys()) != set(fresh.keys()):
            extra = sorted(set(submitted.keys()) - set(fresh.keys()))
            miss = sorted(set(fresh.keys()) - set(submitted.keys()))
            return False, f"{path}: key mismatch extra={extra[:4]} missing={miss[:4]}"
        for k in sorted(fresh.keys(), key=str):
            ok_c, msg_c = _json_values_match(
                submitted[k], fresh[k], path=f"{path}.{k}" if path else str(k), tol=tol
            )
            if not ok_c:
                return False, msg_c
        return True, "ok"
    if isinstance(fresh, list) and isinstance(submitted, list):
        if len(submitted) != len(fresh):
            return False, f"{path}: len mismatch {len(submitted)} vs {len(fresh)}"
        for i, (sv, fv) in enumerate(zip(submitted, fresh)):
            ok_c, msg_c = _json_values_match(sv, fv, path=f"{path}[{i}]", tol=tol)
            if not ok_c:
                return False, msg_c
        return True, "ok"
    return False, f"{path}: type mismatch {type(submitted).__name__} vs {type(fresh).__name__}"


_ALL_DETERMINISTIC_JOB_KEYS: tuple[str, ...] = (
    "job_key",
    "suite",
    "seed",
    "status",
    "error",
    "traceback",
    "variant",
    "commit_sha",
    "study_id",
    "law_id",
    "family_id",
    "stress_family",
    "evaluation_group",
    "outcome_type",
    "modality",
    "draw_idx",
    "control_kind",
    "n_ctx",
    "n_q",
    "has_ctx_notes",
    "runtime_sec",
    "study_input_digest",
    "prediction_artifact",
    "oracle",
    "validation",
    "decision",
    "metrics",
    "wall_eval",
    "manski_ci_eval",
    "diagnostics",
    "arrays",
)


def _strip_nondeterministic_scorecard_fields(sc: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a scorecard excluding ONLY timestamps & local filesystem path strings.

    P0-01D: Preserves `gates.gate6` intact (never drops Gate 6 from authenticated reconciliation)!
    """
    out = json.loads(json.dumps(sc, allow_nan=False))
    out.pop("generated_utc", None)
    if isinstance(out.get("candidate"), dict):
        out["candidate"].pop("dir", None)
    if isinstance(out.get("baseline"), dict):
        out["baseline"].pop("dir", None)
    if isinstance(out.get("gates"), dict) and isinstance(out["gates"].get("gate6"), dict):
        out["gates"]["gate6"].pop("source_path", None)
    return out


def _strip_text_control_paths(tc: Mapping[str, Any]) -> dict[str, Any]:
    """Strip only local filesystem `tokenizer_source` path before comparing controls (preserving tokenizer_sha256!)."""
    out = json.loads(json.dumps(tc, allow_nan=False))
    ts = out.get("tokenizer_surface_controls")
    if isinstance(ts, dict):
        tp = ts.get("tokenizer_provenance")
        if isinstance(tp, dict):
            tp.pop("tokenizer_source", None)
    return out


def _suite_claim_paths(claim_root_override: Path | None = None) -> tuple[Path, Path]:
    """Return fixed suite-specific `(claim_path, lock_path)` outside caller-selected output dirs & REPO_ROOT."""
    root = (
        Path(claim_root_override).resolve()
        if claim_root_override is not None
        else _ONE_SHOT_CLAIM_REGISTRY_DIR.resolve()
    )
    return root / f"{SUITE_NAME}.claim.json", root / f"{SUITE_NAME}.claim.lock"


def _suite_ledger_path(claim_root_override: Path | None = None) -> Path:
    """Return fixed suite-specific immutable completed-job ledger path beside the external claim."""
    claim_path, _ = _suite_claim_paths(claim_root_override)
    return claim_path.parent / f"{SUITE_NAME}.completed_jobs.jsonl"


@dataclass
class _OneShotClaimHandle:
    """Exclusive OS-locked handle (`fcntl.flock`) to the suite-global one-shot execution claim."""

    claim_path: Path
    lock_path: Path
    output_dir: Path
    run_nonce: str
    claim_id: str = ""
    ledger_path: Path | None = None
    _lock_fd: int | None = None

    def __post_init__(self) -> None:
        if not self.claim_id:
            self.claim_id = self.run_nonce
        if self.ledger_path is None:
            self.ledger_path = self.claim_path.parent / f"{SUITE_NAME}.completed_jobs.jsonl"

    @property
    def active(self) -> bool:
        return self._lock_fd is not None

    def release(self) -> None:
        fd = self._lock_fd
        self._lock_fd = None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def __enter__(self) -> _OneShotClaimHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def _is_path_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _load_completed_jobs_ledger(
    ledger_path: Path, *, expected_claim_id: str
) -> dict[tuple[str, str, int, str], dict[str, Any]]:
    """Load and strictly authenticate the external append-only completed-job ledger (P0-02D)."""
    if not ledger_path.is_file():
        return {}
    entries: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for idx_ln, raw_ln in enumerate(ledger_path.read_text(encoding="utf-8").splitlines()):
        if not raw_ln.strip():
            continue
        ent = json.loads(raw_ln)
        if not isinstance(ent, Mapping):
            raise RuntimeError(f"Corrupt ledger line {idx_ln} in {ledger_path}")
        if ent.get("schema_version") != ONE_SHOT_LEDGER_SCHEMA_VERSION:
            raise RuntimeError(
                f"Invalid ledger schema_version={ent.get('schema_version')!r} at line {idx_ln}"
            )
        if ent.get("suite") != SUITE_NAME or str(ent.get("claim_id") or "") != expected_claim_id:
            raise RuntimeError(
                f"External completed-job ledger claim_id/suite mismatch at line {idx_ln}"
            )
        for hk in ("job_file_sha256", "commit_file_sha256", "npz_file_sha256", "bundle_sha256"):
            hv = ent.get(hk)
            if not isinstance(hv, str) or not _HEX64_RE.match(hv):
                raise RuntimeError(f"Invalid ledger {hk}={hv!r} at line {idx_ln}")
        _parse_iso_utc(ent.get("recorded_utc"), label=f"ledger[{idx_ln}].recorded_utc")
        ck = (
            str(ent["variant"]),
            str(ent["law_id"]),
            int(ent["draw_idx"]),
            str(ent["control_kind"]),
        )
        if ck in entries and dict(ent) != entries[ck]:
            raise RuntimeError(f"Conflicting duplicate ledger entry for {ck} in {ledger_path}")
        entries[ck] = dict(ent)
    return entries


def _verify_ledger_checkpoints_intact(
    output_dir: Path,
    ledger: Mapping[tuple[str, str, int, str], Mapping[str, Any]],
    *,
    expected_claim_id: str,
) -> None:
    """Verify EVERY externally recorded completed job still exists intact in output_dir (P0-02D)."""
    jobs_root = output_dir / "jobs"
    commits_dir = output_dir / "commitments"
    predictions_dir = output_dir / "predictions"
    for ck, ent in sorted(ledger.items()):
        variant, law_id, draw_idx, control_kind = ck
        job_key = f"{law_id}__d{draw_idx}__{control_kind}"
        job_path = jobs_root / variant / f"{job_key}.json"
        commit_path = commits_dir / f"{variant}__{job_key}.json"
        npz_path = predictions_dir / str(ent["npz_file"])
        if not job_path.is_file() or not commit_path.is_file() or not npz_path.is_file():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: externally recorded completed job {ck} is "
                f"missing checkpoint artifact(s) under {output_dir} (cannot re-execute completed work!)."
            )
        if _sha256_file(job_path) != str(ent["job_file_sha256"]):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: job JSON tampered/mismatch for {ck}"
            )
        if _sha256_file(commit_path) != str(ent["commit_file_sha256"]):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: commitment JSON tampered/mismatch for {ck}"
            )
        if _sha256_file(npz_path) != str(ent["npz_file_sha256"]):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: prediction NPZ tampered/mismatch for {ck}"
            )
        job_doc = json.loads(job_path.read_text(encoding="utf-8"))
        comm_doc = json.loads(commit_path.read_text(encoding="utf-8"))
        if job_doc.get("claim_id") != expected_claim_id or comm_doc.get("claim_id") != expected_claim_id:
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: checkpoint claim_id mismatch for {ck}"
            )


def _record_completed_job_in_ledger(
    handle: _OneShotClaimHandle,
    *,
    job_path: Path,
    commit_path: Path,
    predictions_dir: Path,
    comm: Mapping[str, Any],
) -> dict[str, Any]:
    """Durably record one completed job checkpoint into the external suite ledger (P0-02D)."""
    if not isinstance(handle, _OneShotClaimHandle) or not handle.active or handle.ledger_path is None:
        raise RuntimeError("Cannot append completed-job ledger without an active exclusive claim handle")
    npz_path = Path(predictions_dir) / str(comm["npz_file"])
    entry = {
        "schema_version": ONE_SHOT_LEDGER_SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "claim_id": handle.claim_id,
        "run_nonce": handle.run_nonce,
        "variant": str(comm["variant"]),
        "law_id": str(comm["law_id"]),
        "draw_idx": int(comm["draw_idx"]),
        "control_kind": str(comm["control_kind"]),
        "job_key": f"{comm['law_id']}__d{int(comm['draw_idx'])}__{comm['control_kind']}",
        "npz_file": str(comm["npz_file"]),
        "npz_file_sha256": _sha256_file(npz_path),
        "job_file_sha256": _sha256_file(Path(job_path)),
        "commit_file_sha256": _sha256_file(Path(commit_path)),
        "bundle_sha256": str(comm["bundle_sha256"]),
        "runtime_sec": float(comm["runtime_sec"]),
        "recorded_utc": _utc_now_iso(),
    }
    _durable_append_jsonl(handle.ledger_path, entry)
    return entry


def _acquire_one_shot_execution_claim(
    output_dir: Path,
    *,
    provenance: Mapping[str, Any],
    resume_interrupted_run: bool,
    _claim_root_override: Path | None = None,
) -> _OneShotClaimHandle:
    """P0-02D: Acquire exclusive suite-global durable one-shot execution claim outside output_dir.

    Guarantees:
      1. Bound to a single fixed suite-specific path outside caller-selected `output_dir` and
         outside `REPO_ROOT` (never exposed on CLI; `_claim_root_override` is Python-test-only).
      2. Protected by non-blocking exclusive `fcntl.flock(LOCK_EX | LOCK_NB)` held across the
         entire run, immediately rejecting concurrent execution or recovery while an owner is active.
      3. Initial creation uses atomic `O_CREAT | O_EXCL` + `fsync(file)` + `fsync(dir & parent)`,
         and rejects any non-empty/prepopulated `output_dir` (fresh runs NEVER adopt existing output!).
      4. `--resume-interrupted-run` NEVER recreates a missing/moved `output_dir`, rejects terminal
         states (`scoring_locked`, `completed`) and pre-existing scorecards, strictly validates
         ISO-8601 `interrupted_utc`, verifies ALL externally logged completed jobs still exist
         intact on disk, and updates via crash-durable temp+fsync+replace+dir-fsync.
    """
    output_dir_res = Path(output_dir).resolve()
    claim_path, lock_path = _suite_claim_paths(_claim_root_override)
    ledger_path = _suite_ledger_path(_claim_root_override)
    claim_root = claim_path.parent
    if _is_path_inside(claim_path, output_dir_res) or _is_path_inside(output_dir_res, claim_root):
        raise RuntimeError(
            f"Refusing execution: output_dir {output_dir_res} overlaps suite claim registry {claim_root}"
        )

    _durable_mkdir(claim_root)

    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(lock_fd)
        raise RuntimeError(
            f"Refusing execution: exclusive suite one-shot lock {lock_path} is currently held "
            "by an active owner (concurrent acquisition or recovery is prohibited)."
        ) from exc

    enc = provenance["clinical_encoder_provenance"]
    now_iso = _utc_now_iso()
    cur_host = socket.gethostname()
    cur_boot = _read_kernel_boot_id()
    cur_pid = int(os.getpid())

    try:
        if not resume_interrupted_run:
            # P0-02D: Fresh acquisition MUST NEVER adopt pre-existing output!
            if output_dir_res.exists():
                if not output_dir_res.is_dir():
                    raise RuntimeError(
                        f"Refusing fresh execution: output_dir {output_dir_res} exists and is not a directory"
                    )
                if any(output_dir_res.iterdir()):
                    raise RuntimeError(
                        f"Refusing fresh execution: output_dir {output_dir_res} is non-empty / contains "
                        "pre-existing artifacts (fresh acquisition cannot adopt existing output!)."
                    )
            if claim_path.exists():
                existing_status = "unknown"
                existing_out = "unknown"
                try:
                    ex_doc = json.loads(claim_path.read_text(encoding="utf-8"))
                    existing_status = str(ex_doc.get("status"))
                    existing_out = str(ex_doc.get("output_dir"))
                except Exception:
                    pass
                raise RuntimeError(
                    f"Refusing execution: durable one-shot claim already exists at {claim_path} "
                    f"(status={existing_status!r}, output_dir={existing_out!r}). Use "
                    "--resume-interrupted-run ONLY to recover an interrupted run in the original "
                    "output directory with bit-identical provenance."
                )
            if ledger_path.exists():
                raise RuntimeError(
                    f"Refusing fresh execution: pre-existing completed-job ledger found at {ledger_path}"
                )

            run_nonce = uuid.uuid4().hex
            payload = {
                "schema_version": ONE_SHOT_CLAIM_SCHEMA_VERSION,
                "suite": SUITE_NAME,
                "status": "in_progress",
                "output_dir": str(output_dir_res),
                "claim_registry_path": str(claim_path),
                "ledger_path": str(ledger_path),
                "claimed_utc": now_iso,
                "scoring_locked_utc": None,
                "completed_utc": None,
                "last_resumed_utc": None,
                "interrupted_utc": None,
                "interrupted_reason": None,
                "claim_id": run_nonce,
                "run_nonce": run_nonce,
                "pid": cur_pid,
                "hostname": cur_host,
                "boot_id": cur_boot,
                "recovery_count": 0,
                "recovery_history": [],
                "git_head": str(provenance["git_head"]),
                "worktree_content_sha256": str(provenance["worktree_content_sha256"]),
                "frozen_estimator_commit": str(provenance["frozen_estimator_commit"]),
                "manifest_sha256": str(provenance["adv_r9_sealed_manifest_sha256"]),
                "generator_sha256": str(provenance["adv_r9_sealed_generator_sha256"]),
                "encoder_weights_sha256": str(enc["weights_sha256"]),
                "encoder_tokenizer_sha256": str(enc["tokenizer_sha256"]),
                "emission_commitments_sha256": None,
                "run_meta_sha256": None,
                "text_controls_sha256": None,
                "gate6_probes_sha256": None,
                "scorecard_sha256": None,
                "completed_jobs_ledger_sha256": None,
            }
            raw_bytes = (
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode("utf-8")
            try:
                fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError as exc:
                existing_status = "unknown"
                existing_out = "unknown"
                try:
                    ex_doc = json.loads(claim_path.read_text(encoding="utf-8"))
                    existing_status = str(ex_doc.get("status"))
                    existing_out = str(ex_doc.get("output_dir"))
                except Exception:
                    pass
                raise RuntimeError(
                    f"Refusing execution: durable one-shot claim already exists at {claim_path} "
                    f"(status={existing_status!r}, output_dir={existing_out!r}). Use "
                    "--resume-interrupted-run ONLY to recover an interrupted run in the original "
                    "output directory with bit-identical provenance."
                ) from exc
            try:
                view = memoryview(raw_bytes)
                written = 0
                while written < len(raw_bytes):
                    written += os.write(fd, view[written:])
                os.fsync(fd)
            finally:
                os.close(fd)
            _fsync_directory(claim_path.parent)
            # Atomically create empty immutable completed-job ledger beside the claim
            lfd = os.open(str(ledger_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.fsync(lfd)
            finally:
                os.close(lfd)
            _fsync_directory(ledger_path.parent)
            # Only create output_dir AFTER fresh acquisition succeeds!
            _durable_mkdir(output_dir_res)
            _durable_atomic_write_json(
                output_dir_res / ONE_SHOT_CLAIM_FILENAME, payload, sanitize=False
            )
            return _OneShotClaimHandle(
                claim_path=claim_path,
                lock_path=lock_path,
                output_dir=output_dir_res,
                run_nonce=run_nonce,
                claim_id=run_nonce,
                ledger_path=ledger_path,
                _lock_fd=lock_fd,
            )

        # Delimited recovery path for genuinely interrupted runs ONLY (NEVER mkdir output_dir!)
        if not claim_path.is_file():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: no existing suite claim found at {claim_path}"
            )
        existing = json.loads(claim_path.read_text(encoding="utf-8"))
        if (
            not isinstance(existing, Mapping)
            or existing.get("schema_version") != ONE_SHOT_CLAIM_SCHEMA_VERSION
        ):
            raise RuntimeError(f"Corrupt one-shot claim at {claim_path}")
        prior_status = existing.get("status")
        if prior_status in ("completed", "scoring_locked"):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: one-shot claim status is {prior_status!r} "
                "(terminal/scoring-locked runs can NEVER be re-executed!)"
            )
        if prior_status not in ("in_progress", "interrupted"):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: invalid claim status {prior_status!r}"
            )
        if str(existing.get("output_dir") or "") != str(output_dir_res):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: output_dir mismatch "
                f"(claim bound to {existing.get('output_dir')!r}, got {str(output_dir_res)!r})"
            )
        # P0-02D: Require bound output_dir to ALREADY exist (NEVER recreate an empty moved/deleted dir!)
        if not output_dir_res.is_dir():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: bound output_dir {output_dir_res} does not exist "
                "or was moved/deleted (cannot recreate empty output directory and re-execute work!)."
            )
        if (output_dir_res / "scorecard_d8_strict.json").exists():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: scorecard_d8_strict.json already exists in "
                f"{output_dir_res} (scored results were already released; re-execution prohibited!)."
            )
        for k_chk, exp_v in (
            ("suite", SUITE_NAME),
            ("git_head", str(provenance["git_head"])),
            ("worktree_content_sha256", str(provenance["worktree_content_sha256"])),
            ("frozen_estimator_commit", str(provenance["frozen_estimator_commit"])),
            ("manifest_sha256", str(provenance["adv_r9_sealed_manifest_sha256"])),
            ("generator_sha256", str(provenance["adv_r9_sealed_generator_sha256"])),
            ("encoder_weights_sha256", str(enc["weights_sha256"])),
            ("encoder_tokenizer_sha256", str(enc["tokenizer_sha256"])),
        ):
            if str(existing.get(k_chk) or "") != exp_v:
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: claim provenance mismatch on {k_chk}: "
                    f"claim={existing.get(k_chk)!r} vs current={exp_v!r}"
                )

        # Require positive evidence that prior owner was interrupted / abandoned!
        prior_pid = existing.get("pid")
        prior_host = str(existing.get("hostname") or "")
        prior_boot = existing.get("boot_id")
        prior_nonce = str(existing.get("run_nonce") or "")
        claim_id = str(existing.get("claim_id") or "")
        if (
            not _HEX32_RE.match(prior_nonce)
            or not _HEX32_RE.match(claim_id)
            or not _is_strict_int(prior_pid)
            or int(prior_pid) <= 0
        ):
            raise RuntimeError(f"Corrupt prior owner metadata in one-shot claim at {claim_path}")
        t_claimed_ex = _parse_iso_utc(existing.get("claimed_utc"), label="claim.claimed_utc")
        if prior_status == "interrupted":
            # P0-02D: Strictly parse interrupted_utc as valid ISO-8601 UTC timestamp (reject "invalid"!)
            t_int_ex = _parse_iso_utc(
                existing.get("interrupted_utc"), label="claim.interrupted_utc"
            )
            if t_int_ex < t_claimed_ex:
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: claim.interrupted_utc "
                    f"{existing.get('interrupted_utc')!r} precedes claimed_utc {existing.get('claimed_utc')!r}"
                )
            evidence = "explicit_interrupted"
        elif prior_host == cur_host:
            if prior_boot is not None and cur_boot is not None and str(prior_boot) != str(cur_boot):
                evidence = "host_rebooted"
            elif not _pid_is_alive(int(prior_pid)):
                evidence = "prior_pid_dead"
            else:
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: no evidence of interruption for prior "
                    f"owner pid={prior_pid} on {prior_host!r} (process still alive)"
                )
        else:
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: prior in_progress owner on different host "
                f"{prior_host!r} has no explicit interrupted record"
            )

        # P0-02D: Verify ALL externally recorded completed jobs still exist intact in output_dir_res!
        ext_ledger = _load_completed_jobs_ledger(ledger_path, expected_claim_id=claim_id)
        _verify_ledger_checkpoints_intact(output_dir_res, ext_ledger, expected_claim_id=claim_id)

        hist = list(existing.get("recovery_history") or [])
        hist.append(
            {
                "recovered_utc": now_iso,
                "prior_run_nonce": prior_nonce,
                "prior_pid": int(prior_pid),
                "prior_hostname": prior_host,
                "evidence": evidence,
            }
        )
        new_nonce = uuid.uuid4().hex
        updated = dict(existing)
        updated["status"] = "in_progress"
        updated["recovery_history"] = hist
        updated["recovery_count"] = len(hist)
        updated["last_resumed_utc"] = now_iso
        updated["interrupted_utc"] = None
        updated["interrupted_reason"] = None
        updated["run_nonce"] = new_nonce
        updated["pid"] = cur_pid
        updated["hostname"] = cur_host
        updated["boot_id"] = cur_boot
        _durable_atomic_write_json(claim_path, updated, sanitize=False)
        _durable_atomic_write_json(
            output_dir_res / ONE_SHOT_CLAIM_FILENAME, updated, sanitize=False
        )
        return _OneShotClaimHandle(
            claim_path=claim_path,
            lock_path=lock_path,
            output_dir=output_dir_res,
            run_nonce=new_nonce,
            claim_id=claim_id,
            ledger_path=ledger_path,
            _lock_fd=lock_fd,
        )
    except BaseException:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)
        raise


def _mark_one_shot_claim_interrupted(
    handle: _OneShotClaimHandle, *, reason: str
) -> None:
    """Durably record explicit interruption evidence while holding the exclusive lock (only if in_progress)."""
    if not handle.active or not handle.claim_path.is_file():
        return
    existing = json.loads(handle.claim_path.read_text(encoding="utf-8"))
    if (
        not isinstance(existing, Mapping)
        or existing.get("status") != "in_progress"
        or existing.get("run_nonce") != handle.run_nonce
    ):
        return
    updated = dict(existing)
    updated["status"] = "interrupted"
    updated["interrupted_utc"] = _utc_now_iso()
    updated["interrupted_reason"] = str(reason)[:500]
    _durable_atomic_write_json(handle.claim_path, updated, sanitize=False)
    if handle.output_dir.is_dir():
        _durable_atomic_write_json(
            handle.output_dir / ONE_SHOT_CLAIM_FILENAME, updated, sanitize=False
        )


def _lock_one_shot_claim_for_scoring(
    handle: _OneShotClaimHandle,
    *,
    emission_commitments_sha256: str,
    run_meta_sha256: str | None = None,
    text_controls_sha256: str | None = None,
    gate6_probes_sha256: str | None = None,
) -> None:
    """P0-02D: Durably transition claim to non-replayable 'scoring_locked' BEFORE releasing scorecard."""
    if not isinstance(handle, _OneShotClaimHandle) or not handle.active:
        raise RuntimeError("Cannot lock one-shot claim without an active exclusive lock handle")
    if not isinstance(emission_commitments_sha256, str) or not _HEX64_RE.match(
        emission_commitments_sha256.strip()
    ):
        raise ValueError(
            f"Invalid emission_commitments_sha256={emission_commitments_sha256!r} for scoring lock"
        )
    existing = json.loads(handle.claim_path.read_text(encoding="utf-8"))
    if existing.get("status") != "in_progress":
        raise RuntimeError(f"Cannot lock claim for scoring in status {existing.get('status')!r}")
    if existing.get("run_nonce") != handle.run_nonce:
        raise RuntimeError("Cannot lock claim for scoring: run_nonce mismatch")
    meta_p = handle.output_dir / "run_meta.json"
    tc_p = handle.output_dir / "frozen_text_controls.json"
    g6_p = handle.output_dir / "gate6_probes.json"
    updated = dict(existing)
    updated["status"] = "scoring_locked"
    updated["scoring_locked_utc"] = _utc_now_iso()
    updated["emission_commitments_sha256"] = emission_commitments_sha256.strip()
    updated["run_meta_sha256"] = (
        run_meta_sha256.strip()
        if isinstance(run_meta_sha256, str) and run_meta_sha256.strip()
        else (_sha256_file(meta_p) if meta_p.is_file() else None)
    )
    updated["text_controls_sha256"] = (
        text_controls_sha256.strip()
        if isinstance(text_controls_sha256, str) and text_controls_sha256.strip()
        else (_sha256_file(tc_p) if tc_p.is_file() else None)
    )
    updated["gate6_probes_sha256"] = (
        gate6_probes_sha256.strip()
        if isinstance(gate6_probes_sha256, str) and gate6_probes_sha256.strip()
        else (_sha256_file(g6_p) if g6_p.is_file() else None)
    )
    updated["completed_jobs_ledger_sha256"] = (
        _sha256_file(handle.ledger_path)
        if handle.ledger_path is not None and handle.ledger_path.is_file()
        else None
    )
    _durable_atomic_write_json(handle.claim_path, updated, sanitize=False)
    _durable_atomic_write_json(
        handle.output_dir / ONE_SHOT_CLAIM_FILENAME, updated, sanitize=False
    )


def _complete_one_shot_execution_claim(
    handle: _OneShotClaimHandle,
    *,
    emission_commitments_sha256: str,
    run_meta_sha256: str | None = None,
    text_controls_sha256: str | None = None,
    gate6_probes_sha256: str | None = None,
    scorecard_sha256: str | None = None,
) -> str:
    if not isinstance(handle, _OneShotClaimHandle) or not handle.active:
        raise RuntimeError("Cannot complete one-shot claim without an active exclusive lock handle")
    if not isinstance(emission_commitments_sha256, str) or not _HEX64_RE.match(
        emission_commitments_sha256.strip()
    ):
        raise ValueError(
            f"Invalid emission_commitments_sha256={emission_commitments_sha256!r} for claim completion"
        )
    existing = json.loads(handle.claim_path.read_text(encoding="utf-8"))
    if existing.get("status") not in ("in_progress", "scoring_locked"):
        raise RuntimeError(f"Cannot complete claim in status {existing.get('status')!r}")
    if existing.get("run_nonce") != handle.run_nonce:
        raise RuntimeError("Cannot complete claim: run_nonce does not match active lock handle")
    now_iso = _utc_now_iso()
    meta_p = handle.output_dir / "run_meta.json"
    tc_p = handle.output_dir / "frozen_text_controls.json"
    g6_p = handle.output_dir / "gate6_probes.json"
    sc_p = handle.output_dir / "scorecard_d8_strict.json"
    updated = dict(existing)
    updated["status"] = "completed"
    updated["scoring_locked_utc"] = existing.get("scoring_locked_utc") or now_iso
    updated["completed_utc"] = now_iso
    updated["emission_commitments_sha256"] = emission_commitments_sha256.strip()
    updated["run_meta_sha256"] = (
        run_meta_sha256.strip()
        if isinstance(run_meta_sha256, str) and run_meta_sha256.strip()
        else (existing.get("run_meta_sha256") or (_sha256_file(meta_p) if meta_p.is_file() else None))
    )
    updated["text_controls_sha256"] = (
        text_controls_sha256.strip()
        if isinstance(text_controls_sha256, str) and text_controls_sha256.strip()
        else (existing.get("text_controls_sha256") or (_sha256_file(tc_p) if tc_p.is_file() else None))
    )
    updated["gate6_probes_sha256"] = (
        gate6_probes_sha256.strip()
        if isinstance(gate6_probes_sha256, str) and gate6_probes_sha256.strip()
        else (existing.get("gate6_probes_sha256") or (_sha256_file(g6_p) if g6_p.is_file() else None))
    )
    updated["scorecard_sha256"] = (
        scorecard_sha256.strip()
        if isinstance(scorecard_sha256, str) and scorecard_sha256.strip()
        else (_sha256_file(sc_p) if sc_p.is_file() else None)
    )
    updated["completed_jobs_ledger_sha256"] = (
        _sha256_file(handle.ledger_path)
        if handle.ledger_path is not None and handle.ledger_path.is_file()
        else existing.get("completed_jobs_ledger_sha256")
    )
    try:
        _durable_atomic_write_json(handle.claim_path, updated, sanitize=False)
        receipt_p = handle.output_dir / ONE_SHOT_CLAIM_FILENAME
        _durable_atomic_write_json(receipt_p, updated, sanitize=False)
        return _sha256_file(receipt_p)
    finally:
        handle.release()


def _verify_one_shot_execution_claim(
    output_dir: Path,
    *,
    exp_head: str,
    exp_wt: str,
    exp_man: str,
    exp_gen: str | None,
    exp_enc_w: str,
    exp_enc_t: str,
    comm_file_sha: str,
    meta_file_sha: str,
    tc_file_sha: str | None = None,
    g6_file_sha: str | None = None,
    sc_file_sha: str | None = None,
    expected_claim_sha256: str | None = None,
    _claim_root_override: Path | None = None,
) -> tuple[bool, bool, str | None]:
    """Authenticate completed one-shot receipt and whether it is independently anchored (P0-01D).

    Returns `(receipt_valid, independently_anchored, receipt_sha256)`.
    An unanchored offline receipt (neither matching an accessible external suite registry nor
    pinned by `expected_claim_sha256`) yields `independently_anchored = False`, preventing
    `authoritative_sealed_verified = True`!
    """
    receipt_path = Path(output_dir) / ONE_SHOT_CLAIM_FILENAME
    if not receipt_path.is_file():
        if expected_claim_sha256 is not None:
            raise ValueError(
                f"Missing required one-shot execution claim receipt at {receipt_path} "
                f"(expected_claim_sha256={expected_claim_sha256!r})"
            )
        return False, False, None
    receipt_sha = _sha256_file(receipt_path)
    if expected_claim_sha256 is not None and receipt_sha != expected_claim_sha256.strip():
        raise ValueError(
            f"Pinned one-shot claim SHA-256 mismatch: disk={receipt_sha!r} vs expected={expected_claim_sha256!r}"
        )
    claim = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(claim, Mapping):
        raise ValueError(f"Invalid one-shot claim JSON at {receipt_path}")
    if claim.get("schema_version") != ONE_SHOT_CLAIM_SCHEMA_VERSION:
        raise ValueError(
            f"Invalid one-shot claim schema_version={claim.get('schema_version')!r}"
        )
    if claim.get("status") != "completed":
        raise ValueError(
            f"One-shot execution claim at {receipt_path} is not completed: status={claim.get('status')!r}"
        )
    # P0-01D: Strictly authenticate EVERY required lifecycle & ownership field!
    claim_id = claim.get("claim_id")
    if not isinstance(claim_id, str) or not _HEX32_RE.match(claim_id):
        raise ValueError(f"One-shot claim missing or invalid 32-hex claim_id={claim_id!r}")
    run_nonce = claim.get("run_nonce")
    if not isinstance(run_nonce, str) or not _HEX32_RE.match(run_nonce):
        raise ValueError(f"One-shot claim missing or invalid 32-hex run_nonce={run_nonce!r}")
    pid_val = claim.get("pid")
    if not _is_strict_int(pid_val) or int(pid_val) <= 0:
        raise ValueError(f"One-shot claim missing or invalid positive int pid={pid_val!r}")
    host_val = claim.get("hostname")
    if not isinstance(host_val, str) or not host_val.strip():
        raise ValueError(f"One-shot claim missing or invalid hostname={host_val!r}")
    claim_out_dir = claim.get("output_dir")
    if not isinstance(claim_out_dir, str) or not claim_out_dir.strip():
        raise ValueError(f"One-shot claim missing or invalid output_dir={claim_out_dir!r}")
    claim_reg_path = claim.get("claim_registry_path")
    if not isinstance(claim_reg_path, str) or not claim_reg_path.strip():
        raise ValueError(
            f"One-shot claim missing or invalid claim_registry_path={claim_reg_path!r}"
        )
    if _is_path_inside(Path(claim_reg_path), Path(claim_out_dir)):
        raise ValueError(
            f"One-shot claim registry path {claim_reg_path!r} must lie outside output_dir {claim_out_dir!r}"
        )
    t_claimed = _parse_iso_utc(claim.get("claimed_utc"), label="claim.claimed_utc")
    t_locked = _parse_iso_utc(claim.get("scoring_locked_utc"), label="claim.scoring_locked_utc")
    t_completed = _parse_iso_utc(claim.get("completed_utc"), label="claim.completed_utc")
    if t_locked < t_claimed or t_completed < t_locked:
        raise ValueError(
            f"One-shot claim timestamps out of order: claimed={claim.get('claimed_utc')!r}, "
            f"scoring_locked={claim.get('scoring_locked_utc')!r}, completed={claim.get('completed_utc')!r}"
        )
    rec_cnt = claim.get("recovery_count")
    if not _is_strict_int(rec_cnt) or int(rec_cnt) < 0:
        raise ValueError(f"One-shot claim missing or invalid recovery_count={rec_cnt!r}")
    rec_hist = claim.get("recovery_history")
    if not isinstance(rec_hist, list) or len(rec_hist) != int(rec_cnt):
        raise ValueError(
            f"One-shot claim recovery_history length mismatch vs recovery_count={rec_cnt}"
        )
    allowed_ev = {"explicit_interrupted", "prior_pid_dead", "host_rebooted"}
    for idx_r, rent in enumerate(rec_hist):
        if not isinstance(rent, Mapping):
            raise ValueError(f"One-shot claim recovery_history[{idx_r}] must be mapping")
        t_rec = _parse_iso_utc(
            rent.get("recovered_utc"), label=f"claim.recovery_history[{idx_r}].recovered_utc"
        )
        if t_rec < t_claimed or t_rec > t_completed:
            raise ValueError(
                f"One-shot claim recovery_history[{idx_r}].recovered_utc out of [claimed_utc, completed_utc]"
            )
        if not isinstance(rent.get("prior_run_nonce"), str) or not _HEX32_RE.match(
            str(rent["prior_run_nonce"])
        ):
            raise ValueError(f"One-shot claim recovery_history[{idx_r}] invalid prior_run_nonce")
        if not _is_strict_int(rent.get("prior_pid")) or int(rent["prior_pid"]) <= 0:
            raise ValueError(f"One-shot claim recovery_history[{idx_r}] invalid prior_pid")
        if rent.get("evidence") not in allowed_ev:
            raise ValueError(
                f"One-shot claim recovery_history[{idx_r}] invalid evidence={rent.get('evidence')!r}"
            )
    if int(rec_cnt) > 0:
        t_res = _parse_iso_utc(claim.get("last_resumed_utc"), label="claim.last_resumed_utc")
        if t_res < t_claimed or t_res > t_completed:
            raise ValueError("One-shot claim last_resumed_utc out of [claimed_utc, completed_utc]")

    checks = [
        ("suite", SUITE_NAME),
        ("git_head", exp_head),
        ("worktree_content_sha256", exp_wt),
        ("frozen_estimator_commit", FROZEN_ESTIMATOR_BASELINE_COMMIT),
        ("manifest_sha256", exp_man),
        ("encoder_weights_sha256", exp_enc_w),
        ("encoder_tokenizer_sha256", exp_enc_t),
        ("emission_commitments_sha256", comm_file_sha),
        ("run_meta_sha256", meta_file_sha),
    ]
    if exp_gen is not None:
        checks.append(("generator_sha256", exp_gen))
    if tc_file_sha is not None:
        checks.append(("text_controls_sha256", tc_file_sha))
    if sc_file_sha is not None:
        checks.append(("scorecard_sha256", sc_file_sha))
    for k_chk, exp_v in checks:
        if str(claim.get(k_chk) or "") != exp_v:
            raise ValueError(
                f"One-shot execution claim mismatch on {k_chk}: claim={claim.get(k_chk)!r} vs expected={exp_v!r}"
            )
    claim_g6 = claim.get("gate6_probes_sha256")
    if g6_file_sha is not None:
        if str(claim_g6 or "") != g6_file_sha:
            raise ValueError(
                f"One-shot execution claim gate6_probes_sha256 mismatch: claim={claim_g6!r} vs disk={g6_file_sha!r}"
            )
    elif claim_g6 is not None:
        raise ValueError(
            f"One-shot execution claim references gate6_probes_sha256={claim_g6!r} but gate6_probes.json is missing"
        )

    # P0-01D: Cross-check against accessible suite-global registry AND track independent anchoring!
    anchored_by_pin = expected_claim_sha256 is not None
    anchored_by_registry = False
    reg_path, _ = _suite_claim_paths(_claim_root_override)
    checked_regs: list[Path] = []
    if reg_path.is_file():
        checked_regs.append(reg_path)
    p_claimed_reg = Path(claim_reg_path)
    if p_claimed_reg.is_file() and p_claimed_reg.resolve() != reg_path.resolve():
        checked_regs.append(p_claimed_reg)
    for candidate_reg in checked_regs:
        reg_doc = json.loads(candidate_reg.read_text(encoding="utf-8"))
        if reg_doc != dict(claim):
            raise ValueError(
                f"One-shot execution receipt {receipt_path} disagrees with suite-global "
                f"claim registry {candidate_reg}"
            )
        if candidate_reg.resolve() == reg_path.resolve():
            if p_claimed_reg.resolve() != reg_path.resolve():
                raise ValueError(
                    f"One-shot execution receipt claim_registry_path={claim_reg_path!r} "
                    f"disagrees with canonical suite registry {reg_path}"
                )
            anchored_by_registry = True
    return True, bool(anchored_by_pin or anchored_by_registry), receipt_sha


def verify_sealed_run(
    output_dir: Path,
    *,
    expected_git_head: str | None = None,
    expected_manifest_sha256: str = EXPECTED_MANIFEST_SHA256,
    expected_generator_sha256: str | None = EXPECTED_GENERATOR_SHA256,
    expected_encoder_weights_sha256: str = EXPECTED_ENCODER_WEIGHTS_SHA256,
    expected_encoder_tokenizer_sha256: str = EXPECTED_ENCODER_TOKENIZER_SHA256,
    expected_commitments_sha256: str | None = None,
    expected_claim_sha256: str | None = None,
    expected_gate6_sha256: str | None = None,
    expected_job_keys: set[tuple[str, str, int, str]] | None = None,
    expected_total_jobs: int = EXPECTED_TOTAL_JOBS,
    require_text_controls: bool = True,
    recompute_scorecard: bool = True,
    oracle_provider: Callable[[str, int, str], tuple[Any, FactualStudy, Any]] | None = None,
    evaluator_fn: Callable[..., dict[str, Any]] | None = None,
    scorer_fn: Callable[[Mapping[str, dict[str, Any]], Mapping[str, dict[str, Any]]], dict[str, Any]]
    | None = None,
    text_control_fn: Callable[..., dict[str, Any]] | None = None,
    _claim_root_override: Path | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Fail-closed offline verification of all pulled shards, `.npz` digests, commitments, and provenance.

    Clearly distinguishes `structural_integrity_verified` from `authoritative_sealed_verified`:
      - Raises `ValueError` on ANY tampered/corrupt artifact, provenance mismatch, digest failure,
        runtime inconsistency, array mismatch, text-control mismatch, Gate 6 mismatch, run_meta
        inconsistency, claim tamper, or oracle/scorecard mismatch.
      - Sets `authoritative_sealed_verified=True` ONLY for canonical production verification
        (ZERO injected test hooks, exact canonical 432-job `adv_r9_sealed` roster, independently
        pinned `expected_git_head` & `expected_commitments_sha256`, clean frozen estimator tree,
        independently recomputed frozen text controls from regenerated FactualStudy, full-arg
        oracle rescore, complete deep scorecard incl. Gate 6, and verified completed one-shot claim)!
    """
    output_dir = Path(output_dir)
    meta_path = output_dir / "run_meta.json"
    comm_jsonl_path = output_dir / "emission_commitments.jsonl"
    predictions_dir = output_dir / "predictions"
    jobs_root = output_dir / "jobs"

    if not meta_path.is_file():
        raise ValueError(f"Missing required run_meta.json at {meta_path}")
    if not comm_jsonl_path.is_file():
        raise ValueError(f"Missing required emission_commitments.jsonl at {comm_jsonl_path}")
    if not predictions_dir.is_dir():
        raise ValueError(f"Missing required predictions directory at {predictions_dir}")

    run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(run_meta, Mapping):
        raise ValueError(f"Malformed run_meta.json at {meta_path}")
    # P0-01D: Independently authenticate ALL consequential top-level run_meta.json fields!
    if run_meta.get("schema_version") != SEALED_RUN_SCHEMA_VERSION:
        raise ValueError(f"Invalid run_meta.schema_version={run_meta.get('schema_version')!r}")
    if run_meta.get("suite") != SUITE_NAME:
        raise ValueError(f"Invalid run_meta.suite={run_meta.get('suite')!r} != {SUITE_NAME!r}")
    if run_meta.get("blind_sealed_status") != "ACTIVE":
        raise ValueError(
            f"Invalid run_meta.blind_sealed_status={run_meta.get('blind_sealed_status')!r}"
        )
    if not _is_strict_int(run_meta.get("seed")) or int(run_meta["seed"]) != EXPECTED_SEED:
        raise ValueError(f"Invalid run_meta.seed={run_meta.get('seed')!r}")
    if not _is_strict_int(run_meta.get("n_errors")) or int(run_meta["n_errors"]) != 0:
        raise ValueError(
            f"Invalid or non-zero run_meta.n_errors={run_meta.get('n_errors')!r}"
        )

    prov = run_meta.get("code_provenance")
    prov_ok, prov_reason = verify_clean_frozen_provenance(
        prov,
        expected_git_head=expected_git_head,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_generator_sha256=expected_generator_sha256,
        expected_encoder_weights_sha256=expected_encoder_weights_sha256,
        expected_encoder_tokenizer_sha256=expected_encoder_tokenizer_sha256,
        expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT,
        require_manifest=True,
        require_estimator_tree_match=True,
    )
    if not prov_ok:
        raise ValueError(f"Provenance verification failed: {prov_reason}")

    # P0-01D: Require valid wall-time fields & non-inverted ISO timestamps (NEVER optional!)
    for wk in ("calendar_wall_time_sec", "sum_job_wall_time_sec"):
        if wk not in run_meta or run_meta[wk] is None:
            raise ValueError(f"Missing required run_meta.{wk}")
        wv = run_meta[wk]
        if (
            isinstance(wv, bool)
            or not isinstance(wv, (int, float))
            or not math.isfinite(float(wv))
            or float(wv) < 0.0
        ):
            raise ValueError(f"Invalid run_meta.{wk}={wv!r}")
    t_st = _parse_iso_utc(run_meta.get("run_start_utc"), label="run_meta.run_start_utc")
    t_en = _parse_iso_utc(run_meta.get("run_end_utc"), label="run_meta.run_end_utc")
    if t_en < t_st:
        raise ValueError(
            f"Invalid run_meta timestamps: run_end_utc {run_meta['run_end_utc']!r} < run_start_utc {run_meta['run_start_utc']!r}"
        )
    # P0-01D: Require calendar_wall_time_sec consistent with (run_end_utc - run_start_utc)!
    iso_elapsed_sec = (t_en - t_st).total_seconds()
    cal_wall_sec = float(run_meta["calendar_wall_time_sec"])
    wall_tol = max(5.0, 0.05 * max(iso_elapsed_sec, 1.0))
    if abs(cal_wall_sec - iso_elapsed_sec) > wall_tol:
        raise ValueError(
            f"Contradictory run_meta timing: calendar_wall_time_sec={cal_wall_sec} "
            f"disagrees with (run_end_utc - run_start_utc)={iso_elapsed_sec:.3f}s (tol={wall_tol:.3f}s)"
        )
    meta_file_sha = _sha256_file(meta_path)

    assert isinstance(prov, Mapping)
    exp_head = str(prov["git_head"])
    exp_wt = str(prov["worktree_content_sha256"])
    exp_man = str(prov["adv_r9_sealed_manifest_sha256"])
    exp_gen = prov.get("adv_r9_sealed_generator_sha256")
    exp_enc_w = str(prov["clinical_encoder_provenance"]["weights_sha256"])
    exp_enc_t = str(prov["clinical_encoder_provenance"]["tokenizer_sha256"])

    comm_file_sha = _sha256_file(comm_jsonl_path)
    meta_comm_sha = run_meta.get("emission_commitments_sha256")
    if not isinstance(meta_comm_sha, str) or meta_comm_sha != comm_file_sha:
        raise ValueError(
            f"run_meta.emission_commitments_sha256 mismatch: meta={meta_comm_sha!r} vs file={comm_file_sha!r}"
        )
    if expected_commitments_sha256 is not None:
        if comm_file_sha != expected_commitments_sha256.strip():
            raise ValueError(
                f"Pinned emission_commitments_sha256 mismatch: got {comm_file_sha!r}, expected {expected_commitments_sha256!r}"
            )

    # Parse emission_commitments.jsonl strictly (no duplicates, valid schema, provenance, AND runtime_sec)
    commitments: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    seen_npz_files: set[str] = set()
    raw_lines = [
        ln for ln in comm_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not raw_lines:
        raise ValueError("emission_commitments.jsonl is empty")
    for idx_ln, line in enumerate(raw_lines):
        ent = json.loads(line)
        if not isinstance(ent, Mapping):
            raise ValueError(f"Commitment line {idx_ln} is not a mapping")
        if ent.get("schema_version") != EMISSION_COMMITMENT_SCHEMA_VERSION:
            raise ValueError(
                f"Commitment line {idx_ln} invalid schema_version={ent.get('schema_version')!r}"
            )
        if ent.get("suite") != SUITE_NAME:
            raise ValueError(f"Commitment line {idx_ln} invalid suite={ent.get('suite')!r}")
        if not _is_strict_int(ent.get("seed")) or int(ent["seed"]) != EXPECTED_SEED:
            raise ValueError(f"Commitment line {idx_ln} invalid seed={ent.get('seed')!r}")
        if not _is_strict_int(ent.get("draw_idx")) or int(ent["draw_idx"]) < 0:
            raise ValueError(f"Commitment line {idx_ln} invalid draw_idx={ent.get('draw_idx')!r}")
        rt_comm = ent.get("runtime_sec")
        if (
            rt_comm is None
            or isinstance(rt_comm, bool)
            or not isinstance(rt_comm, (int, float))
            or not math.isfinite(float(rt_comm))
            or float(rt_comm) < 0.0
        ):
            raise ValueError(
                f"Commitment line {idx_ln} missing or invalid runtime_sec={rt_comm!r}"
            )
        for pk, pv in (
            ("git_head", exp_head),
            ("worktree_content_sha256", exp_wt),
            ("manifest_sha256", exp_man),
            ("encoder_weights_sha256", exp_enc_w),
            ("encoder_tokenizer_sha256", exp_enc_t),
        ):
            if str(ent.get(pk) or "") != pv:
                raise ValueError(
                    f"Commitment line {idx_ln} provenance mismatch on {pk}: got {ent.get(pk)!r}, expected {pv!r}"
                )
        for hk in (
            "npz_file_sha256",
            "prediction_digest",
            "extra_sha256",
            "bundle_sha256",
        ):
            hv = ent.get(hk)
            if not isinstance(hv, str) or not _HEX64_RE.match(hv):
                raise ValueError(f"Commitment line {idx_ln} invalid {hk}={hv!r}")

        ck = (
            str(ent["variant"]),
            str(ent["law_id"]),
            int(ent["draw_idx"]),
            str(ent["control_kind"]),
        )
        if ck in commitments:
            raise ValueError(f"Duplicate commitment key {ck}")
        npz_name = str(ent.get("npz_file") or "")
        if not npz_name or npz_name in seen_npz_files:
            raise ValueError(f"Missing or duplicate npz_file {npz_name!r} in commitment {ck}")
        seen_npz_files.add(npz_name)
        commitments[ck] = dict(ent)

    # P0-01D: Authenticate run_meta job/law/draw counts against actual commitments!
    distinct_laws = {ck[1] for ck in commitments}
    distinct_draws = {ck[2] for ck in commitments}
    if (
        not _is_strict_int(run_meta.get("n_jobs_committed"))
        or int(run_meta["n_jobs_committed"]) != len(commitments)
    ):
        raise ValueError(
            f"run_meta.n_jobs_committed={run_meta.get('n_jobs_committed')!r} != {len(commitments)}"
        )
    if (
        not _is_strict_int(run_meta.get("n_jobs_expected"))
        or int(run_meta["n_jobs_expected"]) != len(commitments)
    ):
        raise ValueError(
            f"run_meta.n_jobs_expected={run_meta.get('n_jobs_expected')!r} != {len(commitments)}"
        )
    if (
        not _is_strict_int(run_meta.get("n_laws"))
        or int(run_meta["n_laws"]) != len(distinct_laws)
    ):
        raise ValueError(
            f"run_meta.n_laws={run_meta.get('n_laws')!r} != {len(distinct_laws)}"
        )
    if (
        not _is_strict_int(run_meta.get("n_draws"))
        or int(run_meta["n_draws"]) != len(distinct_draws)
    ):
        raise ValueError(
            f"run_meta.n_draws={run_meta.get('n_draws')!r} != {len(distinct_draws)}"
        )
    if (
        "n_resumed" not in run_meta
        or not _is_strict_int(run_meta.get("n_resumed"))
        or int(run_meta["n_resumed"]) < 0
        or int(run_meta["n_resumed"]) > len(commitments)
    ):
        raise ValueError(f"Missing or invalid required run_meta.n_resumed={run_meta.get('n_resumed')!r}")
    if (
        "workers" not in run_meta
        or not _is_strict_int(run_meta.get("workers"))
        or int(run_meta["workers"]) < 1
    ):
        raise ValueError(f"Missing or invalid required run_meta.workers={run_meta.get('workers')!r}")

    # Roster completeness check
    exact_roster_verified = False
    canonical_production_roster_verified = False
    if expected_job_keys is not None:
        if set(commitments.keys()) != set(expected_job_keys):
            miss = sorted(set(expected_job_keys) - set(commitments.keys()))
            extra = sorted(set(commitments.keys()) - set(expected_job_keys))
            raise ValueError(
                f"Commitment roster mismatch: missing={miss[:5]} (n={len(miss)}), extra={extra[:5]} (n={len(extra)})"
            )
        exact_roster_verified = True
    elif len(commitments) != int(expected_total_jobs):
        raise ValueError(
            f"Incomplete sealed roster: got {len(commitments)} commitments, expected {expected_total_jobs}"
        )

    # Verify exact 1-to-1 bijection with jobs/*.json AND predictions/*.npz
    actual_npz_files = {p.name for p in predictions_dir.glob("*.npz")}
    if actual_npz_files != seen_npz_files:
        raise ValueError(
            f"Prediction .npz file bijection mismatch: extra_on_disk={sorted(actual_npz_files - seen_npz_files)[:4]}, "
            f"missing_on_disk={sorted(seen_npz_files - actual_npz_files)[:4]}"
        )
    actual_job_rel_files = {
        f"{p.parent.name}/{p.name}"
        for p in jobs_root.glob("*/*.json")
        if not p.name.startswith(".")
    }
    expected_job_rel_files = {
        f"{v}/{lid}__d{di}__{ck_str}.json"
        for (v, lid, di, ck_str) in commitments
    }
    if actual_job_rel_files != expected_job_rel_files:
        raise ValueError(
            f"Job JSON file bijection mismatch: extra={sorted(actual_job_rel_files - expected_job_rel_files)[:4]}, "
            f"missing={sorted(expected_job_rel_files - actual_job_rel_files)[:4]}"
        )

    cand_records: dict[str, dict[str, Any]] = {}
    base_records: dict[str, dict[str, Any]] = {}
    preds_by_key: dict[tuple[str, str, int, str], CausalPrediction] = {}
    recs_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    exp_part_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    submitted_note_bearing_factual_studies: dict[str, tuple[str, int]] = {}
    verified_npz_count = 0
    r9_full_arg_validated = 0
    r9_strict_v2_verified = 0
    r9_job_count = 0
    sum_comm_runtimes = 0.0

    for ck, comm in sorted(commitments.items()):
        variant, law_id, draw_idx, control_kind = ck
        job_key = f"{law_id}__d{draw_idx}__{control_kind}"
        job_path = jobs_root / variant / f"{job_key}.json"
        if not job_path.is_file():
            raise ValueError(f"Missing job JSON for commitment {ck}: {job_path}")
        rec = json.loads(job_path.read_text(encoding="utf-8"))
        if rec.get("status") != "ok":
            raise ValueError(f"Non-ok job status for {ck}: {rec.get('status')!r} ({rec.get('error')})")
        if rec.get("error") is not None:
            raise ValueError(f"Non-null job error field on ok record for {ck}: {rec.get('error')!r}")
        if rec.get("traceback") is not None:
            raise ValueError(
                f"Non-null job traceback field on ok record for {ck}: {rec.get('traceback')!r}"
            )
        if rec.get("suite") != SUITE_NAME:
            raise ValueError(f"Job suite mismatch for {ck}: got {rec.get('suite')!r}")
        if not _is_strict_int(rec.get("seed")) or int(rec["seed"]) != EXPECTED_SEED:
            raise ValueError(f"Job seed mismatch for {ck}: got {rec.get('seed')!r}")
        if str(rec.get("study_id") or "") != str(comm["study_id"]):
            raise ValueError(
                f"Job study_id mismatch for {ck}: got {rec.get('study_id')!r} vs comm {comm['study_id']!r}"
            )
        if rec.get("variant") != variant or rec.get("law_id") != law_id:
            raise ValueError(f"Job metadata mismatch for {ck}")
        if not _is_strict_int(rec.get("draw_idx")) or int(rec["draw_idx"]) != draw_idx:
            raise ValueError(f"Job draw_idx mismatch for {ck}")
        if rec.get("control_kind") != control_kind:
            raise ValueError(f"Job control_kind mismatch for {ck}")
        if str(rec.get("commit_sha") or "") != exp_head:
            raise ValueError(f"Job commit_sha mismatch for {ck}: {rec.get('commit_sha')!r}")
        if str(rec.get("worktree_content_sha256") or "") != exp_wt:
            raise ValueError(f"Job worktree_content_sha256 mismatch for {ck}")
        if str(rec.get("study_input_digest") or "") != str(comm["study_input_digest"]):
            raise ValueError(f"Job study_input_digest mismatch for {ck}")
        if type(rec.get("has_ctx_notes")) is not bool:
            raise ValueError(
                f"Job JSON missing strict boolean has_ctx_notes for {ck}: got {rec.get('has_ctx_notes')!r}"
            )
        # P0-01D: Require job runtime_sec present AND bit-consistent with cryptographic commitment!
        rt_val = rec.get("runtime_sec")
        if (
            rt_val is None
            or isinstance(rt_val, bool)
            or not isinstance(rt_val, (int, float))
            or not math.isfinite(float(rt_val))
            or float(rt_val) < 0.0
        ):
            raise ValueError(f"Missing or invalid job runtime_sec={rt_val!r} for {ck}")
        rt_comm_f = float(comm["runtime_sec"])
        if not math.isclose(float(rt_val), rt_comm_f, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Job runtime_sec mismatch vs emission commitment for {ck}: "
                f"job={float(rt_val)} vs comm={rt_comm_f}"
            )
        sum_comm_runtimes += rt_comm_f

        # Verify .npz byte hash + reload + recompute digest & scalars from disk!
        npz_path = predictions_dir / str(comm["npz_file"])
        fresh_npz_sha = _sha256_file(npz_path)
        if fresh_npz_sha != comm["npz_file_sha256"]:
            raise ValueError(
                f"NPZ byte SHA-256 tamper detected for {ck}: disk={fresh_npz_sha} vs commitment={comm['npz_file_sha256']}"
            )
        pred_npz, meta_npz, extra_str_npz = load_r9_prediction_npz(npz_path)
        if (
            meta_npz.get("suite") != SUITE_NAME
            or meta_npz.get("variant") != variant
            or meta_npz.get("law_id") != law_id
            or int(meta_npz.get("draw_idx", -1)) != draw_idx
            or meta_npz.get("control_kind") != control_kind
            or meta_npz.get("study_id") != comm["study_id"]
            or int(meta_npz.get("seed", -1)) != EXPECTED_SEED
        ):
            raise ValueError(f"NPZ metadata mismatch for {ck}")

        is_r9 = variant == "round9_unified"
        exp_dver = "v3" if is_r9 else "v1"
        if comm["digest_version"] != exp_dver or meta_npz.get("digest_version") != exp_dver:
            raise ValueError(f"Digest version mismatch for {ck}: got {comm['digest_version']!r}")

        fresh_pred_digest = str(
            pred_npz.digest(
                str(comm["study_id"]), variant, version=exp_dver, strict=is_r9
            )
        )
        fresh_extra_sha = _sha256_bytes(extra_str_npz.encode("utf-8"))
        fresh_bundle_sha = _prediction_bundle_sha256(fresh_pred_digest, fresh_extra_sha)

        if fresh_pred_digest != comm["prediction_digest"]:
            raise ValueError(
                f"Recomputed prediction digest mismatch for {ck}: fresh={fresh_pred_digest} vs comm={comm['prediction_digest']}"
            )
        if fresh_extra_sha != comm["extra_sha256"]:
            raise ValueError(f"Recomputed extra_sha256 mismatch for {ck}")
        if fresh_bundle_sha != comm["bundle_sha256"]:
            raise ValueError(f"Recomputed bundle_sha256 mismatch for {ck}")

        # Cross-check job validation & scalar fields directly against .npz
        val_blk = rec.get("validation") or {}
        if rec.get("outcome_type") in ("binary", "continuous", "rmst"):
            hor_v = (rec.get("oracle") or {}).get("horizon")
            pred_npz.validate(
                int(comm["n_q"]),
                str(rec["outcome_type"]),
                horizon=float(hor_v) if hor_v is not None else None,
            )
        part_blk = rec.get("prediction_artifact")
        if not isinstance(part_blk, Mapping) or not part_blk:
            raise ValueError(f"Missing required job prediction_artifact for {ck}")
        ab_npz = bool(pred_npz.extra.get("abstained", False))
        expected_part = {
            "npz_file": str(comm["npz_file"]),
            "npz_file_sha256": fresh_npz_sha,
            "prediction_digest": fresh_pred_digest,
            "digest_version": exp_dver,
            "extra_sha256": fresh_extra_sha,
            "bundle_sha256": fresh_bundle_sha,
            "abstained": ab_npz,
            "n_q": int(comm["n_q"]),
            "study_id": str(comm["study_id"]),
            "variant": variant,
            "law_id": law_id,
            "draw_idx": int(draw_idx),
            "control_kind": control_kind,
            "seed": EXPECTED_SEED,
            "study_input_digest": str(comm["study_input_digest"]),
        }
        ok_part, msg_part = _json_values_match(
            part_blk, expected_part, path=f"{ck}.prediction_artifact", tol=1e-9
        )
        if not ok_part:
            raise ValueError(f"Job prediction_artifact commitment mismatch: {msg_part}")
        exp_part_by_key[ck] = expected_part
        if is_r9:
            r9_job_count += 1
            if not val_blk.get("validate_ok"):
                raise ValueError(f"round9_unified validate_ok is False for {ck}")
            if not val_blk.get("full_arg_validated"):
                raise ValueError(f"round9_unified full_arg_validated is False for {ck}")
            if not val_blk.get("strict_digest_ok"):
                raise ValueError(f"round9_unified strict_digest_ok is False for {ck}")
            if val_blk.get("state") not in ("S1", "S2", "S3"):
                raise ValueError(f"round9_unified invalid state={val_blk.get('state')!r} for {ck}")
            if str(val_blk.get("digest_sha256") or "") != fresh_pred_digest:
                raise ValueError(f"round9_unified record digest_sha256 mismatch for {ck}")
            r9_full_arg_validated += 1
            r9_strict_v2_verified += 1

        dec_blk = rec.get("decision") or {}
        if type(dec_blk.get("abstained")) is not bool or dec_blk["abstained"] is not ab_npz:
            raise ValueError(f"Abstained mismatch between record and .npz for {ck}")
        if len(pred_npz.cate) != int(comm["n_q"]) or len(pred_npz.mu0) != int(comm["n_q"]):
            raise ValueError(f"n_q array length mismatch in .npz for {ck}")
        if not ab_npz:
            met = rec.get("metrics") or {}
            for rec_k, npz_v in (
                ("ate_pred", float(pred_npz.ate)),
                ("ate_se", float(pred_npz.ate_se)),
                ("ate_ci_low", float(pred_npz.ate_ci_low)),
                ("ate_ci_high", float(pred_npz.ate_ci_high)),
            ):
                rv = met.get(rec_k)
                if (
                    rv is None
                    or isinstance(rv, bool)
                    or not math.isfinite(float(rv))
                    or not math.isclose(float(rv), npz_v, rel_tol=1e-9, abs_tol=1e-9)
                ):
                    raise ValueError(
                        f"Scalar tamper/mismatch for {ck} field {rec_k}: record={rv!r} vs npz={npz_v!r}"
                    )
            arr_blk = rec.get("arrays")
            if isinstance(arr_blk, Mapping):
                for arr_k, npz_arr in (
                    ("mu0_pred", pred_npz.mu0),
                    ("mu1_pred", pred_npz.mu1),
                    ("cate_pred", pred_npz.cate),
                ):
                    if arr_k in arr_blk and arr_blk[arr_k] is not None:
                        ok_a, msg_a = _json_values_match(
                            arr_blk[arr_k],
                            [float(x) for x in np.asarray(npz_arr, dtype=np.float64).reshape(-1).tolist()],
                            path=f"{ck}.arrays.{arr_k}",
                            tol=1e-9,
                        )
                        if not ok_a:
                            raise ValueError(f"Prediction array tamper/mismatch against .npz: {msg_a}")

        if control_kind == "factual" and rec["has_ctx_notes"] is True:
            submitted_note_bearing_factual_studies[str(comm["study_id"])] = (law_id, draw_idx)

        if variant == "round9_unified":
            cand_records[job_key] = rec
        elif variant == "v35_base":
            base_records[job_key] = rec
        preds_by_key[ck] = pred_npz
        recs_by_key[ck] = rec
        verified_npz_count += 1

    # P0-01D: Cross-check run_meta.sum_job_wall_time_sec strictly against committed runtimes!
    meta_sum_wt = float(run_meta["sum_job_wall_time_sec"])
    if not math.isclose(meta_sum_wt, round(sum_comm_runtimes, 2), rel_tol=1e-6, abs_tol=0.02):
        raise ValueError(
            f"Job runtime sum mismatch/tamper: run_meta.sum_job_wall_time_sec={meta_sum_wt} vs "
            f"sum(committed runtime_sec)={round(sum_comm_runtimes, 2)}"
        )

    # Verify frozen_text_controls.json schema, exact inventory (no missing, no extra!), and bounded R^2
    tc_verified = False
    tc_oracle_authenticated = False
    tc_count = 0
    tc_by_sid: dict[str, Mapping[str, Any]] = {}
    tc_doc: Mapping[str, Any] | None = None
    tc_file_sha: str | None = None
    if require_text_controls:
        tc_path = output_dir / "frozen_text_controls.json"
        if not tc_path.is_file():
            raise ValueError(f"Missing required frozen_text_controls.json at {tc_path}")
        tc_file_sha = _sha256_file(tc_path)
        tc_doc_raw = json.loads(tc_path.read_text(encoding="utf-8"))
        if not isinstance(tc_doc_raw, Mapping):
            raise ValueError("frozen_text_controls.json must decode to a JSON object")
        if tc_doc_raw.get("schema_version") != "r9_frozen_text_controls_v1":
            raise ValueError(
                f"Invalid frozen_text_controls schema_version={tc_doc_raw.get('schema_version')!r}"
            )
        if tc_doc_raw.get("suite") != SUITE_NAME:
            raise ValueError(
                f"Invalid frozen_text_controls suite={tc_doc_raw.get('suite')!r}"
            )
        entries = tc_doc_raw.get("entries")
        if not isinstance(entries, list):
            raise ValueError("frozen_text_controls.json missing list 'entries'")
        for ent in entries:
            ok_tc, msg_tc = validate_frozen_text_control_entry(ent)
            if not ok_tc:
                raise ValueError(f"Invalid frozen_text_controls entry: {msg_tc}")
            sid_tc = str(ent["study_id"]).strip()
            if sid_tc in tc_by_sid:
                raise ValueError(f"Duplicate frozen_text_controls entry for {sid_tc!r}")
            tc_by_sid[sid_tc] = ent
        if "n_note_bearing_studies" in tc_doc_raw and (
            not _is_strict_int(tc_doc_raw["n_note_bearing_studies"])
            or int(tc_doc_raw["n_note_bearing_studies"]) != len(tc_by_sid)
        ):
            raise ValueError(
                f"frozen_text_controls.n_note_bearing_studies={tc_doc_raw.get('n_note_bearing_studies')!r} != {len(tc_by_sid)}"
            )
        if "summary" in tc_doc_raw:
            ok_sum, msg_sum = _json_values_match(
                tc_doc_raw["summary"],
                _json_safe(summarize_frozen_text_controls(entries)),
                path="frozen_text_controls.summary",
                tol=1e-9,
            )
            if not ok_sum:
                raise ValueError(f"frozen_text_controls summary mismatch: {msg_sum}")
        # Structural exact set equality against submitted note-bearing factual studies (oracle check re-verifies!)
        missing_tc = sorted(set(submitted_note_bearing_factual_studies) - set(tc_by_sid))
        extra_tc = sorted(set(tc_by_sid) - set(submitted_note_bearing_factual_studies))
        if missing_tc:
            raise ValueError(
                f"Missing frozen_text_controls for {len(missing_tc)} note-bearing study(ies), e.g. {missing_tc[:4]}"
            )
        if extra_tc:
            raise ValueError(
                f"Unexpected extra frozen_text_controls for {len(extra_tc)} study(ies), e.g. {extra_tc[:4]}"
            )
        for sid_nb, (exp_lid, exp_di) in submitted_note_bearing_factual_studies.items():
            ent_nb = tc_by_sid[sid_nb]
            if str(ent_nb["law_id"]) != exp_lid or int(ent_nb["draw_idx"]) != exp_di:
                raise ValueError(
                    f"frozen_text_controls (law_id, draw_idx) mismatch for {sid_nb}"
                )
        tc_doc = tc_doc_raw
        tc_count = len(tc_by_sid)
        tc_verified = True
    else:
        tc_verified = True

    scorecard_recomputed = False
    full_scorecard_verified = False
    oracle_rescore_verified = False
    oracle_rescore_full_arg_count = 0
    scorecard_summary: dict[str, Any] | None = None
    if recompute_scorecard:
        # P0-01D: Independent oracle rescore + UNCONDITIONAL canonical 432-job roster check (when
        # oracle_provider is None) + study_input_digest + full-arg validate + oracle text-control
        # reconstruction & exact matching + COMPLETE deep scorecard incl. Gate 6!
        sealed_laws_for_score: tuple[Any, ...] | None = None
        eval_fn_eff = evaluator_fn
        prov_fn_eff = oracle_provider
        if prov_fn_eff is None:
            from benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps import (
                R9_SEALED_NUMERIC_TEMPLATES,
                get_adversarial_healthcare_r9_sealed_eval_laws,
            )

            sealed_laws_for_score = tuple(get_adversarial_healthcare_r9_sealed_eval_laws())
            # P0-01D: NEVER let caller-provided expected_job_keys suppress canonical 432-job roster check!
            canonical_keys: set[tuple[str, str, int, str]] = set()
            for v_c in EXPECTED_VARIANTS:
                for lw_c in sealed_laws_for_score:
                    for d_c in lw_c.draws:
                        canonical_keys.add((v_c, lw_c.law_id, int(d_c), "factual"))
            for lw_c in sealed_laws_for_score:
                if lw_c.family_id == "f3_numeric_notes":
                    for d_c in lw_c.draws:
                        for ctrl_c in EXPECTED_NUMERIC_ABLATION_CONTROLS:
                            canonical_keys.add(("round9_unified", lw_c.law_id, int(d_c), ctrl_c))
            if len(canonical_keys) != EXPECTED_TOTAL_JOBS:
                raise ValueError(
                    f"Canonical roster size {len(canonical_keys)} != EXPECTED_TOTAL_JOBS {EXPECTED_TOTAL_JOBS}"
                )
            if expected_job_keys is not None and set(expected_job_keys) != canonical_keys:
                raise ValueError(
                    "Caller-supplied expected_job_keys does not match canonical 432-job adv_r9_sealed roster"
                )
            if set(commitments.keys()) != canonical_keys:
                miss_c = sorted(canonical_keys - set(commitments.keys()))
                extra_c = sorted(set(commitments.keys()) - canonical_keys)
                raise ValueError(
                    f"Canonical adv_r9_sealed roster mismatch: missing={miss_c[:5]} (n={len(miss_c)}), "
                    f"extra={extra_c[:5]} (n={len(extra_c)})"
                )
            if (
                int(run_meta["n_laws"]) != EXPECTED_N_LAWS
                or int(run_meta["n_draws"]) != EXPECTED_N_DRAWS
                or int(run_meta["n_jobs_expected"]) != EXPECTED_TOTAL_JOBS
            ):
                raise ValueError(
                    f"run_meta canonical dimensions mismatch: n_laws={run_meta['n_laws']}, "
                    f"n_draws={run_meta['n_draws']}, n_jobs_expected={run_meta['n_jobs_expected']}"
                )
            exact_roster_verified = True
            canonical_production_roster_verified = True

            laws_by_id_v = {lw.law_id: lw for lw in sealed_laws_for_score}
            raw_cache: dict[tuple[str, int], tuple[Any, FactualStudy, Any]] = {}

            def _default_oracle_provider(
                lid: str, di: int, ctrl_k: str
            ) -> tuple[Any, FactualStudy, Any]:
                if (lid, di) not in raw_cache:
                    lw_o = laws_by_id_v[lid]
                    st_raw, tr_o = lw_o.sample_draw(di)
                    raw_cache[(lid, di)] = (lw_o, st_raw, tr_o)
                lw_o, st_raw, tr_o = raw_cache[(lid, di)]
                st_ctrl = apply_paired_numeric_control(
                    st_raw,
                    templates_by_split=R9_SEALED_NUMERIC_TEMPLATES,
                    control_kind=ctrl_k,
                    draw_idx=di,
                )
                return lw_o, st_ctrl, tr_o

            prov_fn_eff = _default_oracle_provider

        if eval_fn_eff is None:
            from scripts.swarm import run_r9_dev_sweep as dev_adj

            eval_fn_eff = dev_adj._evaluate_single_prediction

        fresh_cand_records: dict[str, dict[str, Any]] = {}
        fresh_base_records: dict[str, dict[str, Any]] = {}
        oracle_note_bearing_studies: dict[str, tuple[str, int, FactualStudy, Any]] = {}
        for ck, comm in sorted(commitments.items()):
            variant, law_id, draw_idx, control_kind = ck
            job_key = f"{law_id}__d{draw_idx}__{control_kind}"
            pred_npz = preds_by_key[ck]
            rec_disk = recs_by_key[ck]

            lw_o, st_o, tr_o = prov_fn_eff(law_id, draw_idx, control_kind)
            fresh_sdig = st_o.input_digest()
            if fresh_sdig != str(comm["study_input_digest"]):
                raise ValueError(
                    f"Oracle study_input_digest mismatch for {ck}: fresh={fresh_sdig!r} vs comm={comm['study_input_digest']!r}"
                )
            if str(st_o.study_id) != str(comm["study_id"]):
                raise ValueError(
                    f"Oracle study_id mismatch for {ck}: fresh={st_o.study_id!r} vs comm={comm['study_id']!r}"
                )
            # P0-01D: Derive has_ctx_notes STRICTLY from regenerated FactualStudy (never trust disk!)
            fresh_has_notes = bool(_study_has_ctx_notes(st_o))
            if rec_disk.get("has_ctx_notes") is not fresh_has_notes:
                raise ValueError(
                    f"Oracle has_ctx_notes mismatch for {ck}: disk={rec_disk.get('has_ctx_notes')!r} vs fresh={fresh_has_notes!r}"
                )
            if control_kind == "factual" and fresh_has_notes:
                oracle_note_bearing_studies[str(st_o.study_id)] = (law_id, draw_idx, st_o, tr_o)

            if variant == "round9_unified":
                used_full = validate_prediction_full_args(pred_npz, st_o)
                if not used_full:
                    raise ValueError(f"Full-arg CausalPrediction.validate unavailable for {ck}")
                oracle_rescore_full_arg_count += 1

            fresh_rec = _json_safe(
                eval_fn_eff(
                    law=lw_o,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    study=st_o,
                    truth=tr_o,
                    pred=pred_npz,
                    variant=variant,
                    runtime_sec=float(comm["runtime_sec"]),
                    commit_sha=exp_head,
                    study_digest=fresh_sdig,
                )
            )
            fresh_rec["suite"] = SUITE_NAME
            fresh_rec["seed"] = EXPECTED_SEED
            fresh_rec["study_id"] = str(st_o.study_id)
            fresh_rec["error"] = None
            fresh_rec["traceback"] = None
            fresh_rec["has_ctx_notes"] = fresh_has_notes
            fresh_rec["runtime_sec"] = float(comm["runtime_sec"])
            fresh_rec["prediction_artifact"] = exp_part_by_key[ck]
            for sec_k in _ALL_DETERMINISTIC_JOB_KEYS:
                if sec_k in fresh_rec or sec_k in rec_disk:
                    ok_sec, msg_sec = _json_values_match(
                        rec_disk.get(sec_k),
                        fresh_rec.get(sec_k),
                        path=f"{ck}.{sec_k}",
                        tol=1e-9,
                    )
                    if not ok_sec:
                        raise ValueError(
                            f"Oracle rescore mismatch/tamper detected: {msg_sec}"
                        )
            if variant == "round9_unified":
                fresh_cand_records[job_key] = fresh_rec
            elif variant == "v35_base":
                fresh_base_records[job_key] = fresh_rec

        # P0-01D: Independently authenticate frozen_text_controls coverage & values from regenerated studies!
        if require_text_controls:
            miss_otc = sorted(set(oracle_note_bearing_studies) - set(tc_by_sid))
            extra_otc = sorted(set(tc_by_sid) - set(oracle_note_bearing_studies))
            if miss_otc or extra_otc:
                raise ValueError(
                    f"Oracle frozen_text_controls inventory mismatch: missing={miss_otc[:4]}, extra={extra_otc[:4]}"
                )
            tc_eval_fn = text_control_fn if text_control_fn is not None else _evaluate_frozen_text_controls
            fresh_tc_entries: list[dict[str, Any]] = []
            for sid_nb in sorted(oracle_note_bearing_studies):
                lid_nb, di_nb, st_nb, tr_nb = oracle_note_bearing_studies[sid_nb]
                if text_control_fn is None and tr_nb is None:
                    raise ValueError(
                        f"Cannot authenticate frozen_text_controls for note-bearing study {sid_nb!r} "
                        "without OracleTruth"
                    )
                fresh_tc = _json_safe(
                    tc_eval_fn(st_nb, tr_nb, law_id=lid_nb, draw_idx=di_nb)
                )
                ts_blk = tc_by_sid[sid_nb].get("tokenizer_surface_controls")
                if isinstance(ts_blk, Mapping) and isinstance(ts_blk.get("tokenizer_provenance"), Mapping):
                    tok_sha_sub = ts_blk["tokenizer_provenance"].get("tokenizer_sha256")
                    if tok_sha_sub is not None and str(tok_sha_sub) != exp_enc_t:
                        raise ValueError(
                            f"frozen_text_controls[{sid_nb}] tokenizer_sha256 mismatch: "
                            f"{tok_sha_sub!r} != {exp_enc_t!r}"
                        )
                ok_ftc, msg_ftc = _json_values_match(
                    _strip_text_control_paths(tc_by_sid[sid_nb]),
                    _strip_text_control_paths(fresh_tc),
                    path=f"frozen_text_controls[{sid_nb}]",
                    tol=1e-9,
                )
                if not ok_ftc:
                    raise ValueError(
                        f"Oracle frozen_text_controls value tamper/mismatch: {msg_ftc}"
                    )
                fresh_tc_entries.append(fresh_tc)
            if tc_doc is not None and "summary" in tc_doc:
                ok_fsum, msg_fsum = _json_values_match(
                    tc_doc["summary"],
                    _json_safe(summarize_frozen_text_controls(fresh_tc_entries)),
                    path="frozen_text_controls.oracle_summary",
                    tol=1e-9,
                )
                if not ok_fsum:
                    raise ValueError(f"Oracle frozen_text_controls summary mismatch: {msg_fsum}")
            tc_oracle_authenticated = True

        # P0-01D: Authenticate Gate 6 artifact (if present) and include Gate 6 in scorecard comparison!
        from scripts.swarm import run_r9_dev_sweep as dev_adj

        g6_path = output_dir / "gate6_probes.json"
        g6_fresh: dict[str, Any] | None = None
        if g6_path.is_file():
            g6_fresh = dev_adj._load_gate6_json(
                g6_path,
                expected_commit_sha=exp_head,
                expected_variant="round9_unified",
            )

        if scorer_fn is not None:
            sc = scorer_fn(fresh_cand_records, fresh_base_records)
            if g6_fresh is not None and isinstance(sc.get("gates"), dict) and "gate6" not in sc["gates"]:
                sc["gates"]["gate6"] = g6_fresh
        else:
            assert sealed_laws_for_score is not None
            sc = dev_adj.score_records(
                fresh_cand_records,
                fresh_base_records,
                laws=sealed_laws_for_score,
                threshold_profile="d8_strict",
                gate6_report=g6_fresh,
                suite_label=SUITE_NAME,
                manifest_sha256=exp_man,
                cand_dir_str=str(jobs_root / "round9_unified"),
                base_dir_str=str(jobs_root / "v35_base"),
            )
        sc_disk_path = output_dir / "scorecard_d8_strict.json"
        if not sc_disk_path.is_file():
            raise ValueError(
                f"Missing required scorecard_d8_strict.json at {sc_disk_path} during oracle verification"
            )
        sc_disk = json.loads(sc_disk_path.read_text(encoding="utf-8"))
        g6_disk = (sc_disk.get("gates") or {}).get("gate6")
        if g6_disk is not None:
            if g6_fresh is None:
                raise ValueError(
                    "scorecard_d8_strict.json contains gates.gate6 without authenticated gate6_probes.json on disk"
                )
            dev_adj._normalize_gate6_report(
                g6_disk,
                expected_commit_sha=exp_head,
                expected_variant="round9_unified",
            )
        elif g6_fresh is not None:
            raise ValueError(
                "gate6_probes.json exists on disk but scorecard_d8_strict.json omitted gates.gate6"
            )

        # P0-01D: Full deep numerical & structural scorecard reconciliation INCLUDING Gate 6!
        sc_disk_cmp = _strip_nondeterministic_scorecard_fields(sc_disk)
        sc_fresh_cmp = _strip_nondeterministic_scorecard_fields(sc)
        sc_ok, sc_msg = _json_values_match(
            sc_disk_cmp,
            sc_fresh_cmp,
            path="scorecard_d8_strict",
            tol=1e-9,
        )
        if not sc_ok:
            raise ValueError(
                f"Recomputed scorecard_d8_strict mismatch vs disk: {sc_msg}"
            )
        scorecard_recomputed = True
        full_scorecard_verified = True
        oracle_rescore_verified = True
        scorecard_summary = {
            gk: {
                "passed": bool(sc["gates"][gk]["passed"]),
                "failed_checks": [
                    k for k, v in sc["gates"][gk]["checks"].items() if v is False
                ],
            }
            for gk in ("gate1", "gate2", "gate3", "gate4", "gate5")
        }

    # P0-01D: Always check Gate 6 presence & hash commitment against run_meta and expected_gate6_sha256!
    g6_path = output_dir / "gate6_probes.json"
    g6_file_sha: str | None = _sha256_file(g6_path) if g6_path.is_file() else None
    if expected_gate6_sha256 is not None:
        if g6_file_sha is None:
            raise ValueError(
                f"expected_gate6_sha256={expected_gate6_sha256!r} provided but gate6_probes.json is missing"
            )
        if g6_file_sha != expected_gate6_sha256.strip():
            raise ValueError(
                f"Pinned gate6_probes_sha256 mismatch: disk={g6_file_sha!r} vs expected={expected_gate6_sha256!r}"
            )
    meta_g6_sha = run_meta.get("gate6_probes_sha256")
    if g6_file_sha is not None:
        if str(meta_g6_sha or "") != g6_file_sha:
            raise ValueError(
                f"run_meta.gate6_probes_sha256 mismatch: meta={meta_g6_sha!r} vs disk={g6_file_sha!r}"
            )
    elif meta_g6_sha is not None:
        raise ValueError(
            f"run_meta.gate6_probes_sha256={meta_g6_sha!r} present but gate6_probes.json is missing"
        )

    sc_disk_path_top = output_dir / "scorecard_d8_strict.json"
    sc_file_sha = _sha256_file(sc_disk_path_top) if sc_disk_path_top.is_file() else None

    one_shot_claim_verified, claim_independently_anchored, claim_receipt_sha = (
        _verify_one_shot_execution_claim(
            output_dir,
            exp_head=exp_head,
            exp_wt=exp_wt,
            exp_man=exp_man,
            exp_gen=str(exp_gen) if exp_gen is not None else None,
            exp_enc_w=exp_enc_w,
            exp_enc_t=exp_enc_t,
            comm_file_sha=comm_file_sha,
            meta_file_sha=meta_file_sha,
            tc_file_sha=tc_file_sha,
            g6_file_sha=g6_file_sha,
            sc_file_sha=sc_file_sha,
            expected_claim_sha256=expected_claim_sha256,
            _claim_root_override=_claim_root_override,
        )
    )

    used_test_hooks = any(
        hook is not None
        for hook in (
            oracle_provider,
            evaluator_fn,
            scorer_fn,
            text_control_fn,
            _claim_root_override,
        )
    )

    # P0-01D: Authoritative sealed verification requires canonical production verification,
    # ZERO test hooks, AND independently anchored completed claim & Gate 6 commitments!
    authoritative_missing: list[str] = []
    if used_test_hooks:
        authoritative_missing.append("injected_test_hooks_used")
    if expected_git_head is None:
        authoritative_missing.append("unpinned_expected_git_head")
    if expected_commitments_sha256 is None:
        authoritative_missing.append("unpinned_expected_commitments_sha256")
    if not exact_roster_verified:
        authoritative_missing.append("unverified_exact_job_roster")
    if not canonical_production_roster_verified:
        authoritative_missing.append("canonical_432_roster_not_independently_verified")
    if not require_text_controls or not tc_verified or not tc_oracle_authenticated:
        authoritative_missing.append("text_controls_not_oracle_authenticated")
    if not recompute_scorecard or not oracle_rescore_verified:
        authoritative_missing.append("oracle_rescore_not_performed")
    if oracle_rescore_full_arg_count != r9_job_count:
        authoritative_missing.append("incomplete_oracle_full_arg_validation")
    if not full_scorecard_verified:
        authoritative_missing.append("full_scorecard_not_verified")
    if not one_shot_claim_verified:
        authoritative_missing.append("one_shot_claim_missing_or_unverified")
    if not claim_independently_anchored:
        authoritative_missing.append("one_shot_claim_not_independently_anchored")
    if g6_file_sha is not None and expected_gate6_sha256 is None and not claim_independently_anchored:
        authoritative_missing.append("gate6_not_independently_anchored")
    authoritative_sealed_verified = len(authoritative_missing) == 0

    report = {
        "schema_version": "r9_sealed_verification_v3",
        "verified_utc": _utc_now_iso(),
        "suite": SUITE_NAME,
        "output_dir": str(output_dir),
        "structural_integrity_verified": True,
        "authoritative_sealed_verified": authoritative_sealed_verified,
        "authoritative_missing_requirements": authoritative_missing,
        "used_test_hooks": used_test_hooks,
        "canonical_production_roster_verified": canonical_production_roster_verified,
        "provenance_verified": True,
        "estimator_tree_matches_frozen": True,
        "frozen_estimator_commit": FROZEN_ESTIMATOR_BASELINE_COMMIT,
        "roster_complete": True,
        "exact_roster_verified": exact_roster_verified,
        "one_shot_claim_verified": one_shot_claim_verified,
        "one_shot_claim_independently_anchored": claim_independently_anchored,
        "one_shot_claim_sha256": claim_receipt_sha,
        "gate6_probes_sha256": g6_file_sha,
        "npz_artifacts_verified": verified_npz_count,
        "r9_full_arg_validated": r9_full_arg_validated,
        "r9_strict_v2_verified": r9_strict_v2_verified,
        "emission_commitments_sha256": comm_file_sha,
        "emission_commitments_count": len(commitments),
        "text_controls_verified": tc_verified,
        "text_controls_oracle_authenticated": tc_oracle_authenticated,
        "text_controls_count": tc_count,
        "scorecard_recomputed": scorecard_recomputed,
        "full_scorecard_verified": full_scorecard_verified,
        "oracle_rescore_verified": oracle_rescore_verified,
        "oracle_rescore_full_arg_count": oracle_rescore_full_arg_count,
        "scorecard_gate_summary": scorecard_summary,
        "git_head": exp_head,
        "worktree_content_sha256": exp_wt,
        "manifest_sha256": exp_man,
        "encoder_weights_sha256": exp_enc_w,
        "encoder_tokenizer_sha256": exp_enc_t,
    }
    if write_report:
        _atomic_write_json(output_dir / "verification_report.json", report, sanitize=False)
    return report


# ---------------------------------------------------------------------------
# Full Confirmed M4 Execution Driver (`run_r9_sealed_evaluation`)
# ---------------------------------------------------------------------------


def _load_variant_jobs(variant_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not variant_dir.is_dir():
        return records
    for p in sorted(variant_dir.glob("*.json")):
        if p.name.startswith("."):
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        records[str(rec["job_key"])] = rec
    return records


def _write_d8_scorecard_files(output_dir: Path, sc: dict[str, Any]) -> None:
    from scripts.swarm import run_r9_dev_sweep as dev_adj

    _atomic_write_json(output_dir / "scorecard_d8_strict.json", sc)
    md = dev_adj.render_scorecard_markdown(sc)
    if sc.get("suite") == SUITE_NAME:
        md = md.replace("**Dev Manifest SHA-256:**", "**Sealed Manifest SHA-256:**")
    (output_dir / "scorecard_d8_strict.md").write_text(md, encoding="utf-8")
    rows = sc.get("per_law", [])
    if rows:
        csv_path = output_dir / "per_law_d8_strict.csv"
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)


def _get_retired_sealed_suites(repo_root: Path = REPO_ROOT) -> frozenset[str]:
    """Read RETIRED_CONSUMED_SEALED_SUITES from run_sealed_eval.py (import first, AST fallback)."""
    try:
        from scripts.swarm import run_sealed_eval as _shared_sealed

        return frozenset(_shared_sealed.RETIRED_CONSUMED_SEALED_SUITES)
    except ImportError:
        import ast as _ast

        src_path = Path(repo_root) / "scripts" / "swarm" / "run_sealed_eval.py"
        tree = _ast.parse(src_path.read_text(encoding="utf-8"))
        for node in tree.body:
            target_name = None
            val_node = None
            if isinstance(node, _ast.AnnAssign) and isinstance(node.target, _ast.Name):
                target_name = node.target.id
                val_node = node.value
            elif (
                isinstance(node, _ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], _ast.Name)
            ):
                target_name = node.targets[0].id
                val_node = node.value
            if target_name == "RETIRED_CONSUMED_SEALED_SUITES" and isinstance(
                val_node, _ast.Call
            ) and val_node.args:
                return frozenset(_ast.literal_eval(val_node.args[0]))
        raise RuntimeError(
            "Unable to verify RETIRED_CONSUMED_SEALED_SUITES in scripts/swarm/run_sealed_eval.py"
        )


def run_r9_sealed_evaluation(
    output_dir: Path,
    *,
    confirm_sealed_unseal: bool,
    expected_git_head: str,
    n_workers: int = 160,
    resume_interrupted_run: bool = False,
    run_gate6_probes: bool = False,
) -> dict[str, Any]:
    """Fail-closed one-shot prospective evaluation driver for `adv_r9_sealed` (432 jobs + controls).

    P1-04C:
      - Always binds `frozen_estimator_commit = FROZEN_ESTIMATOR_BASELINE_COMMIT` (cannot be
        overridden or cleared by caller).
      - Requires explicit 40-hex `expected_git_head`.
      - Disallows forced overwriting of completed jobs.
      - Atomically acquires a durable `one_shot_execution_claim.json` before any job runs
        (with delimited `--resume-interrupted-run` recovery strictly for in_progress runs
        matching bit-identical provenance).
    """
    if confirm_sealed_unseal is not True:
        raise RuntimeError(
            "Refusing to access or execute adv_r9_sealed without strict confirm_sealed_unseal=True "
            "(--confirm-sealed-unseal)."
        )
    if not isinstance(expected_git_head, str) or not _HEX40_RE.match(expected_git_head.strip()):
        raise ValueError(
            f"Refusing adv_r9_sealed execution without valid 40-hex expected_git_head, got {expected_git_head!r}"
        )
    expected_git_head = expected_git_head.strip()

    # HG9-M4-2: Automatic post-M4 retirement guard synced with run_sealed_eval.py
    if SUITE_NAME in _get_retired_sealed_suites(REPO_ROOT):
        raise RuntimeError(
            f"Refusing execution: {SUITE_NAME!r} is permanently retired in "
            "scripts.swarm.run_sealed_eval.RETIRED_CONSUMED_SEALED_SUITES "
            "(use --verify-only for read-only historical verification)."
        )

    prov = capture_r9_sealed_provenance(
        REPO_ROOT,
        include_live_manifest=True,
        frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT,
    )
    ok_prov, msg_prov = verify_clean_frozen_provenance(
        prov,
        expected_git_head=expected_git_head,
        expected_manifest_sha256=EXPECTED_MANIFEST_SHA256,
        expected_generator_sha256=EXPECTED_GENERATOR_SHA256,
        expected_encoder_weights_sha256=EXPECTED_ENCODER_WEIGHTS_SHA256,
        expected_encoder_tokenizer_sha256=EXPECTED_ENCODER_TOKENIZER_SHA256,
        expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT,
        require_manifest=True,
        require_estimator_tree_match=True,
    )
    if not ok_prov:
        raise RuntimeError(f"Refusing adv_r9_sealed execution: {msg_prov}")

    output_dir = Path(output_dir)
    # P0-02D: Acquire exclusive suite-global durable one-shot execution claim BEFORE any job runs!
    claim_handle = _acquire_one_shot_execution_claim(
        output_dir,
        provenance=prov,
        resume_interrupted_run=bool(resume_interrupted_run),
    )

    try:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r9_dgps import (
            get_adversarial_healthcare_r9_sealed_eval_laws,
        )
        from scripts.swarm import run_r9_dev_sweep as dev_adj

        sealed_laws = tuple(get_adversarial_healthcare_r9_sealed_eval_laws())
        if len(sealed_laws) != EXPECTED_N_LAWS:
            raise RuntimeError(
                f"Unexpected sealed law count {len(sealed_laws)}, expected {EXPECTED_N_LAWS}"
            )
        if any(len(lw.draws) != EXPECTED_N_DRAWS for lw in sealed_laws):
            raise RuntimeError(f"All sealed laws must have exactly {EXPECTED_N_DRAWS} draws")

        predictions_dir = output_dir / "predictions"
        jobs_root = output_dir / "jobs"
        commits_dir = output_dir / "commitments"
        for d in (
            output_dir,
            predictions_dir,
            jobs_root / "round9_unified",
            jobs_root / "v35_base",
            commits_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        # Load externally recorded completed-job ledger (non-empty ONLY on delimited recovery!)
        assert claim_handle.ledger_path is not None
        ext_ledger = _load_completed_jobs_ledger(
            claim_handle.ledger_path, expected_claim_id=claim_handle.claim_id
        )

        # Build canonical 432-job schedule (round9_unified factual + numeric ablations + v35_base factual)
        tasks: list[dict[str, Any]] = []
        for variant in EXPECTED_VARIANTS:
            for lw in sealed_laws:
                for d in lw.draws:
                    job_key = f"{lw.law_id}__d{int(d)}__factual"
                    ck_t = (variant, lw.law_id, int(d), "factual")
                    tasks.append(
                        {
                            "variant": variant,
                            "law_id": lw.law_id,
                            "draw_idx": int(d),
                            "control_kind": "factual",
                            "seed": EXPECTED_SEED,
                            "provenance": prov,
                            "job_path": str(jobs_root / variant / f"{job_key}.json"),
                            "commit_path": str(commits_dir / f"{variant}__{job_key}.json"),
                            "predictions_dir": str(predictions_dir),
                            "allow_resume": bool(resume_interrupted_run),
                            "claim_id": claim_handle.claim_id,
                            "claim_nonce": claim_handle.run_nonce,
                            "expected_ledger_entry": ext_ledger.get(ck_t),
                        }
                    )
        for lw in sealed_laws:
            if lw.family_id == "f3_numeric_notes":
                for d in lw.draws:
                    for ctrl_k in EXPECTED_NUMERIC_ABLATION_CONTROLS:
                        job_key = f"{lw.law_id}__d{int(d)}__{ctrl_k}"
                        ck_t = ("round9_unified", lw.law_id, int(d), ctrl_k)
                        tasks.append(
                            {
                                "variant": "round9_unified",
                                "law_id": lw.law_id,
                                "draw_idx": int(d),
                                "control_kind": ctrl_k,
                                "seed": EXPECTED_SEED,
                                "provenance": prov,
                                "job_path": str(jobs_root / "round9_unified" / f"{job_key}.json"),
                                "commit_path": str(commits_dir / f"round9_unified__{job_key}.json"),
                                "predictions_dir": str(predictions_dir),
                                "allow_resume": bool(resume_interrupted_run),
                                "claim_id": claim_handle.claim_id,
                                "claim_nonce": claim_handle.run_nonce,
                                "expected_ledger_entry": ext_ledger.get(ck_t),
                            }
                        )

        if len(tasks) != EXPECTED_TOTAL_JOBS:
            raise RuntimeError(
                f"Unexpected total sealed job count {len(tasks)}, expected {EXPECTED_TOTAL_JOBS}"
            )

        tc_tasks = [
            {"law_id": lw.law_id, "draw_idx": int(d)}
            for lw in sealed_laws
            for d in lw.draws
        ]

        run_start_utc = _utc_now_iso()
        t_wall0 = time.perf_counter()
        print(
            f"[r9-sealed] Starting {SUITE_NAME} head={prov['git_head'][:8]} "
            f"manifest={prov['adv_r9_sealed_manifest_sha256'][:12]} "
            f"jobs={len(tasks)} text_ctrl_checks={len(tc_tasks)} workers={n_workers}",
            flush=True,
        )

        ctx = mp.get_context("spawn")
        comm_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        n_errors = 0
        n_resumed = 0
        sum_job_wall = 0.0
        tc_entries: list[dict[str, Any]] = []

        with ProcessPoolExecutor(max_workers=int(n_workers), mp_context=ctx) as pool:
            tc_futs = [pool.submit(_worker_run_text_control_job, t) for t in tc_tasks]
            est_futs = [pool.submit(_worker_run_sealed_estimator_job, t) for t in tasks]

            done_cnt = 0
            for fut in as_completed(est_futs):
                res = fut.result()
                done_cnt += 1
                sum_job_wall += float(res.get("runtime_sec", 0.0))
                if res.get("resumed"):
                    n_resumed += 1
                if res.get("status") != "ok":
                    n_errors += 1
                    print(
                        f"  [{done_cnt:3d}/{len(tasks)}] {res['full_key']} ERROR: {res.get('error')}",
                        flush=True,
                    )
                else:
                    comm = res["commitment"]
                    ck = (
                        str(comm["variant"]),
                        str(comm["law_id"]),
                        int(comm["draw_idx"]),
                        str(comm["control_kind"]),
                    )
                    comm_by_key[ck] = comm
                    # P0-02D: Durably append newly completed job to external suite ledger under flock!
                    if not res.get("already_in_ledger") and ck not in ext_ledger:
                        ext_ledger[ck] = _record_completed_job_in_ledger(
                            claim_handle,
                            job_path=Path(res["job_path"]),
                            commit_path=Path(res["commit_path"]),
                            predictions_dir=predictions_dir,
                            comm=comm,
                        )
                    elapsed_wall = time.perf_counter() - t_wall0
                    print(
                        f"  [{done_cnt:3d}/{len(tasks)}] {res['full_key']} "
                        f"state={res.get('state')} {res.get('runtime_sec', 0.0):.1f}s "
                        f"{'(resumed) ' if res.get('resumed') else ''}(wall {elapsed_wall:.1f}s)",
                        flush=True,
                    )

            for fut in as_completed(tc_futs):
                tc_res = fut.result()
                if tc_res is not None:
                    tc_entries.append(tc_res)

        tc_entries.sort(key=lambda e: (str(e["law_id"]), int(e["draw_idx"]), str(e["study_id"])))
        tc_payload = {
            "schema_version": "r9_frozen_text_controls_v1",
            "suite": SUITE_NAME,
            "n_note_bearing_studies": len(tc_entries),
            "summary": summarize_frozen_text_controls(tc_entries),
            "entries": tc_entries,
        }
        tc_path = output_dir / "frozen_text_controls.json"
        _durable_atomic_write_json(tc_path, tc_payload)
        tc_file_sha = _sha256_file(tc_path)

        # Single-writer deterministic crash-durable emission_commitments.jsonl (sorted by key)
        comm_jsonl_path = output_dir / "emission_commitments.jsonl"
        tmp_comm = output_dir / f".emission_commitments.jsonl.tmp.{os.getpid()}.{time.time_ns()}"
        comm_raw = "".join(
            json.dumps(
                comm_by_key[ck], sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            + "\n"
            for ck in sorted(comm_by_key)
        ).encode("utf-8")
        cfd = os.open(str(tmp_comm), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            view = memoryview(comm_raw)
            written = 0
            while written < len(comm_raw):
                written += os.write(cfd, view[written:])
            os.fsync(cfd)
        finally:
            os.close(cfd)
        os.replace(tmp_comm, comm_jsonl_path)
        _fsync_directory(comm_jsonl_path.parent)
        comm_file_sha = _sha256_file(comm_jsonl_path)

        gate6_report = None
        g6_file_sha: str | None = None
        if run_gate6_probes:
            g6_raw = dev_adj._run_gate6_probes(
                "round9_unified", {}, commit_sha=str(prov["git_head"])
            )
            g6_out_p = output_dir / "gate6_probes.json"
            _durable_atomic_write_json(g6_out_p, g6_raw)
            g6_file_sha = _sha256_file(g6_out_p)
            gate6_report = dev_adj._load_gate6_json(
                g6_out_p,
                expected_commit_sha=str(prov["git_head"]),
                expected_variant="round9_unified",
            )

        calendar_wall_sec = round(time.perf_counter() - t_wall0, 2)
        run_end_utc = _utc_now_iso()

        run_meta = {
            "schema_version": SEALED_RUN_SCHEMA_VERSION,
            "suite": SUITE_NAME,
            "blind_sealed_status": "ACTIVE",
            "seed": EXPECTED_SEED,
            "n_laws": EXPECTED_N_LAWS,
            "n_draws": EXPECTED_N_DRAWS,
            "n_jobs_expected": EXPECTED_TOTAL_JOBS,
            "n_jobs_committed": len(comm_by_key),
            "n_errors": n_errors,
            "n_resumed": n_resumed,
            "workers": int(n_workers),
            "run_start_utc": run_start_utc,
            "run_end_utc": run_end_utc,
            "calendar_wall_time_sec": calendar_wall_sec,
            "sum_job_wall_time_sec": round(sum_job_wall, 2),
            "emission_commitments_sha256": comm_file_sha,
            "gate6_probes_sha256": g6_file_sha,
            "code_provenance": prov,
        }
        meta_out_p = output_dir / "run_meta.json"
        _durable_atomic_write_json(meta_out_p, run_meta)
        meta_file_sha = _sha256_file(meta_out_p)

        if n_errors > 0:
            raise RuntimeError(
                f"adv_r9_sealed finished with {n_errors} job error(s); refusing authoritative verification"
            )

        # P0-02D: Transition external claim to non-replayable 'scoring_locked' BEFORE writing scorecard!
        _lock_one_shot_claim_for_scoring(
            claim_handle,
            emission_commitments_sha256=comm_file_sha,
            run_meta_sha256=meta_file_sha,
            text_controls_sha256=tc_file_sha,
            gate6_probes_sha256=g6_file_sha,
        )

        # Compute complete protocol_r9.md Gates 1-5 (`d8_strict`) scorecard
        cand_all = _load_variant_jobs(jobs_root / "round9_unified")
        base_all = _load_variant_jobs(jobs_root / "v35_base")
        sc = dev_adj.score_records(
            cand_all,
            base_all,
            laws=sealed_laws,
            threshold_profile="d8_strict",
            gate6_report=gate6_report,
            suite_label=SUITE_NAME,
            manifest_sha256=EXPECTED_MANIFEST_SHA256,
            cand_dir_str=str(jobs_root / "round9_unified"),
            base_dir_str=str(jobs_root / "v35_base"),
        )
        _write_d8_scorecard_files(output_dir, sc)
        sc_file_sha = _sha256_file(output_dir / "scorecard_d8_strict.json")

        claim_file_sha = _complete_one_shot_execution_claim(
            claim_handle,
            emission_commitments_sha256=comm_file_sha,
            run_meta_sha256=meta_file_sha,
            text_controls_sha256=tc_file_sha,
            gate6_probes_sha256=g6_file_sha,
            scorecard_sha256=sc_file_sha,
        )
    except BaseException as exc:
        _mark_one_shot_claim_interrupted(
            claim_handle, reason=f"{type(exc).__name__}: {exc}"
        )
        raise
    finally:
        claim_handle.release()

    ver_report = verify_sealed_run(
        output_dir,
        expected_git_head=expected_git_head,
        expected_commitments_sha256=comm_file_sha,
        expected_claim_sha256=claim_file_sha,
        expected_gate6_sha256=g6_file_sha,
        require_text_controls=True,
        recompute_scorecard=True,
        write_report=True,
    )
    print(
        f"[r9-sealed] COMPLETE wall={calendar_wall_sec}s sum_job_wall={round(sum_job_wall, 1)}s "
        f"authoritative_sealed_verified={ver_report['authoritative_sealed_verified']} "
        f"commitments_sha256={comm_file_sha} claim_sha256={claim_file_sha}",
        flush=True,
    )
    return ver_report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed Round 9 `adv_r9_sealed` parallel evaluator & offline verifier."
    )
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Print clean provenance & 432-job plan without accessing adv_r9_sealed.",
    )
    parser.add_argument(
        "--confirm-sealed-unseal",
        action="store_true",
        help="Mandatory explicit authorization flag to execute adv_r9_sealed one-shot run.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Offline fail-closed verification of pulled sealed artifacts & commitments.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output/artifact directory containing jobs/, predictions/, emission_commitments.jsonl.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=160,
        help="Parallel single-threaded worker processes (default 160 on 176-vCPU Spot VM).",
    )
    parser.add_argument(
        "--expected-git-head",
        type=str,
        default=None,
        help="40-hex pinned git HEAD SHA-1 (REQUIRED for --confirm-sealed-unseal and authoritative --verify-only).",
    )
    parser.add_argument(
        "--expected-commitments-sha256",
        type=str,
        default=None,
        help="Pinned 64-hex SHA-256 of emission_commitments.jsonl (REQUIRED for authoritative --verify-only).",
    )
    parser.add_argument(
        "--expected-claim-sha256",
        type=str,
        default=None,
        help="Pinned 64-hex SHA-256 of completed one_shot_execution_claim.json (anchors offline receipt verification).",
    )
    parser.add_argument(
        "--expected-gate6-sha256",
        type=str,
        default=None,
        help="Pinned 64-hex SHA-256 of gate6_probes.json (anchors offline Gate 6 verification).",
    )
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="During --verify-only, skip oracle rescore & full scorecard recomputation (sets authoritative_sealed_verified=False).",
    )
    parser.add_argument(
        "--run-gate6-probes",
        action="store_true",
        help="Also run frozen Gate-6 strict invariance probes on round9_unified.",
    )
    parser.add_argument(
        "--resume-interrupted-run",
        action="store_true",
        help="Recover an interrupted in_progress one-shot execution claim matching bit-identical provenance.",
    )
    args = parser.parse_args(argv)

    if args.dry_run_plan:
        prov = capture_r9_sealed_provenance(
            REPO_ROOT,
            include_live_manifest=False,
            frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT,
        )
        ok_p, msg_p = verify_clean_frozen_provenance(
            prov,
            expected_git_head=args.expected_git_head,
            expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT,
            require_manifest=False,
            require_estimator_tree_match=True,
        )
        plan = {
            "schema_version": SEALED_RUN_SCHEMA_VERSION,
            "suite": SUITE_NAME,
            "expected_n_laws": EXPECTED_N_LAWS,
            "expected_n_draws": EXPECTED_N_DRAWS,
            "expected_variants": list(EXPECTED_VARIANTS),
            "expected_total_jobs": EXPECTED_TOTAL_JOBS,
            "expected_manifest_sha256": EXPECTED_MANIFEST_SHA256,
            "expected_generator_sha256": EXPECTED_GENERATOR_SHA256,
            "expected_encoder_weights_sha256": EXPECTED_ENCODER_WEIGHTS_SHA256,
            "expected_encoder_tokenizer_sha256": EXPECTED_ENCODER_TOKENIZER_SHA256,
            "frozen_estimator_commit": FROZEN_ESTIMATOR_BASELINE_COMMIT,
            "clean_provenance_ok": ok_p,
            "clean_provenance_detail": msg_p,
            "code_provenance": prov,
        }
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.verify_only:
        if args.output_dir is None:
            raise SystemExit("--output-dir is required with --verify-only")
        rep = verify_sealed_run(
            args.output_dir,
            expected_git_head=args.expected_git_head,
            expected_commitments_sha256=args.expected_commitments_sha256,
            expected_claim_sha256=args.expected_claim_sha256,
            expected_gate6_sha256=args.expected_gate6_sha256,
            recompute_scorecard=not bool(args.structural_only),
            write_report=True,
        )
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if not args.confirm_sealed_unseal:
        raise SystemExit(
            "ERROR: Refusing to access or run adv_r9_sealed without --confirm-sealed-unseal "
            "(or pass --dry-run-plan / --verify-only)."
        )
    if args.output_dir is None:
        raise SystemExit("--output-dir is required when executing adv_r9_sealed")
    if not args.expected_git_head:
        raise SystemExit("--expected-git-head is REQUIRED when executing adv_r9_sealed")

    rep = run_r9_sealed_evaluation(
        args.output_dir,
        confirm_sealed_unseal=True,
        expected_git_head=args.expected_git_head,
        n_workers=int(args.n_workers),
        resume_interrupted_run=bool(args.resume_interrupted_run),
        run_gate6_probes=bool(args.run_gate6_probes),
    )
    print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
