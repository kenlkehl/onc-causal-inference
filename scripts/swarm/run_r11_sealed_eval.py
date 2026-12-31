#!/usr/bin/env python3
"""Fail-closed Round 11 prospective `adv_r11_sealed` evaluation runner & offline verifier.

Governance, Custody & Round 11 Hardened Closures (R11-01 + R11-02 + All R10 Hardening):
  1. Fail-closed unseal guard + permanent retirement sync with `run_sealed_eval.py`:
     refuses any `adv_r11_sealed` loading or estimator execution unless strict
     `confirm_sealed_unseal=True` (`--confirm-sealed-unseal`), valid 40-hex
     `expected_git_head`, pinned 64-hex manifest/generator hashes, and clean live
     `.git` provenance are verified (while keeping all 11/11 prior retired suites locked).
  2. Dual-baseline 3-variant canonical roster (34 laws x 8 draws):
       - `round11_unified`: 272 factual + 64 paired numeric ablations (4 laws) = 336 jobs (strict v3)
       - `v35_base`:        272 factual = 272 jobs (legacy v1)
       - `round10_unified`: 272 factual = 272 jobs (strict v3, promoted R10 default @ f8da70f6)
     Total = 880 canonical jobs + `frozen_text_controls` on every note-bearing study.
  3. R11-01 (Astra Priority 6): Portable authenticated relocated `--verify-only` via
     public `--claim-root <dir>` + byte-identical external claim + `--expected-claim-sha256`
     + `ledger_head.json` + full `completed_jobs.jsonl` hash-chain reconciliation +
     explicit `relocation_binding`, emitting `verification_mode` in
     `{"native_authoritative", "relocated_authoritative", "structural_only"}` while
     preserving strict single-claim host semantics on live execution.
  4. R11-02 (Astra Priority 7): Inline authenticated `--companion-attestations-json <path>`
     ingestion validated fail-closed BEFORE acquiring the one-shot claim, archived durably
     as `companion_attestations.json`, and cryptographically bound into `gate6_probes.json`,
     `run_meta.json`, `one_shot_execution_claim.json`, `scorecard_r11_strict.json`, and
     `verification_report.json` so `promotion_evidence_complete == True`,
     `gate6_promotion_ready == True`, and `promotion_eligible == True` in an all-passing blind run.
  5. Preserves ALL Round 10 crash/cleanup/partial-JSON/ledger/quiescence closures:
     R9-02 (dual tokenizer SHAs), P1-02F (external hash-chained ledger + ledger_head),
     P2-01F (per-job claim_id & claim_nonce), P2-02F (strict RFC-3339 UTC), R9-10/P1-07
     (consistent failure accounting), AUD10-M1G-P1-01 (POSIX flock publisher quiescence),
     and R9-13 (read-only `--verify-only` default).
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
import contextlib
import csv
from dataclasses import dataclass, field
import datetime as dt
import fcntl
import hashlib
import inspect
import io
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Iterator, Mapping, Sequence
import uuid
import zipfile
import zlib

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oci.swarm_pipeline.schema import CausalPrediction, FactualStudy

# ---------------------------------------------------------------------------
# Pinned Round 11 `adv_r11_sealed` Governance Constants
# ---------------------------------------------------------------------------

SUITE_NAME = "adv_r11_sealed"
# Pinned at Round 11 M1 Cycle-2 lock from docs/swarm/round11/dgp_manifest_r11.md (commit 4cde1499)
EXPECTED_MANIFEST_SHA256: str = (
    "a843e640ffc208bd4bac1a63a09cc4a3ccfb045ee5cabe4cd8ee0ad61c59f489"
)
EXPECTED_GENERATOR_SHA256: str = (
    "3915e8d0379390d061399aa8b70205bdb7fdc5480329e60ac6fe78fca751b22a"
)
# Pinned clinical encoder hashes (TinyOncBERT 6L-384d) — R9-02 separately pins BOTH tokenizer conventions!
EXPECTED_ENCODER_WEIGHTS_SHA256 = (
    "a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd"
)
EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256 = (
    "34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f"
)
EXPECTED_ENCODER_TOKENIZER_JSON_SHA256 = (
    "9355eae89d401cee6b1f7c9acaf4791191e3b22c918e5f616b6baea13b66e748"
)
# Pinned at Round 11 M3a candidate freeze (`fc37ac82`, HEAD:oci = `bf50a04f...`).
FROZEN_ESTIMATOR_BASELINE_COMMIT: str = "fc37ac8232458c87504e5783933031571cf9b835"
FROZEN_R10_BASELINE_COMMIT: str = "f8da70f6c3907712207b2f2b7350d2c71d71fc5d"
FROZEN_R10_OCI_TREE_SHA1: str = "d363d72a17e0d79743a1b4edcac9057bb5d59816"
FROZEN_R9_BASELINE_COMMIT: str = "5a8fd5769d97db9aac069d4461b56c88ae3bd84b"
FROZEN_R9_OCI_TREE_SHA1: str = "125cdf52db6e5d6faefcc1c0c2c42f04ccf58387"
# Canonical algorithmic default-configuration SHA-256 commitments computed directly
# from v35_base(), round9_unified(), promoted default round10_unified(), and (at M3a) round11_unified().
FROZEN_V35_DEFAULT_CONFIG_SHA256: str = (
    "3cd5d3d612cca7615abc2cc5cc8b5c2f589833691ed5c7c7db4848716cc308d3"
)
FROZEN_R9_DEFAULT_CONFIG_SHA256: str = (
    "dfc0b8e177972fcb96d28ae2f053f4678e8bd351c220f505d5f424184db59dd3"
)
FROZEN_R10_DEFAULT_CONFIG_SHA256: str = (
    "c05f6421b1cbd33c1afc2e3f31b6e5714a36137a6d92690e4abceb13954497b8"
)
FROZEN_R11_DEFAULT_CONFIG_SHA256: str = (
    "77c7727c594ff10bca69c5da32bf5fc85639289dd240ce8bc639aad80e76fb10"
)
_LEDGER_HEAD_ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "suite",
        "claim_id",
        "run_nonce",
        "known_run_nonces",
        "completed_jobs_count",
        "completed_jobs_ledger_size_bytes",
        "completed_jobs_ledger_sha256",
        "completed_jobs_chain_sha256",
        "updated_utc",
    }
)


class SealedExecutionError(RuntimeError):
    """AUD10-M1G-P1-01: Fail-closed execution/quiescence error preserving archive evidence untouched."""


class SealedVerificationError(ValueError):
    """P1-07: Fail-closed verification exception carrying exact reconciled failure/missing/error counts."""

    def __init__(self, message: str, *, accounting: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.accounting: dict[str, Any] = dict(accounting) if isinstance(accounting, Mapping) else {}

EXPECTED_N_LAWS = 34
EXPECTED_N_DRAWS = 8
EXPECTED_SEED = 0
EXPECTED_VARIANTS: tuple[str, str, str] = (
    "round11_unified",
    "v35_base",
    "round10_unified",
)
STRICT_V3_VARIANTS: frozenset[str] = frozenset(
    {"round11_unified", "round10_unified", "round9_unified"}
)
EXPECTED_FACTUAL_PER_VARIANT = EXPECTED_N_LAWS * EXPECTED_N_DRAWS  # 272
EXPECTED_NUMERIC_ABLATION_LAWS = 4
EXPECTED_NUMERIC_ABLATION_CONTROLS: tuple[str, str] = (
    "numeric_digit_blind",
    "numeric_value_rand",
)
_CONTROL_KIND_TO_DGP_ARG: dict[str, str] = {
    "numeric_digit_blind": "digit_blind",
    "digit_blind": "digit_blind",
    "numeric_value_rand": "value_randomized",
    "value_randomized": "value_randomized",
}
EXPECTED_NUMERIC_ABLATIONS = (
    EXPECTED_NUMERIC_ABLATION_LAWS * EXPECTED_N_DRAWS * len(EXPECTED_NUMERIC_ABLATION_CONTROLS)
)  # 64
EXPECTED_TOTAL_JOBS = (
    len(EXPECTED_VARIANTS) * EXPECTED_FACTUAL_PER_VARIANT + EXPECTED_NUMERIC_ABLATIONS
)  # 880

EMISSION_COMMITMENT_SCHEMA_VERSION = "r11_emission_commitment_v1"
SEALED_RUN_SCHEMA_VERSION = "r11_sealed_eval_v1"
ONE_SHOT_CLAIM_SCHEMA_VERSION = "r11_sealed_one_shot_claim_v1"
ONE_SHOT_LEDGER_SCHEMA_VERSION = "r11_sealed_completed_job_ledger_v2"
ONE_SHOT_LEDGER_HEAD_SCHEMA_VERSION = "r11_sealed_ledger_head_v1"
FROZEN_TEXT_CONTROLS_SCHEMA_VERSION = "r11_frozen_text_controls_v1"
VERIFICATION_REPORT_SCHEMA_VERSION = "r11_sealed_verification_v1"
JOB_PUBLICATION_BUNDLE_SCHEMA_VERSION = "r11_sealed_job_publication_bundle_v1"
JOB_PUBLICATION_STAGING_DIRNAME = ".job_publication_staging"
PUBLISHER_QUIESCENCE_LOCK_FILENAME = ".publisher_quiescence.lock"
OPERATIONAL_ERRORS_DIRNAME = "operational_errors"
ONE_SHOT_CLAIM_FILENAME = "one_shot_execution_claim.json"
COMPANION_ATTESTATIONS_FILENAME = "companion_attestations.json"
AUTHORIZATION_RECORD_FILENAME = "authorization_record.json"
AUTHORIZATION_RECORD_SCHEMA_VERSION = "oci_round_auth_v1"
EXPECTED_ROUND_NUMBER = 11
EXPECTED_AUTHORIZATION_MILESTONE = "M4_SEALED_EVAL"
AUTHORIZATION_CONTINUITY_MODES: frozenset[str] = frozenset(
    {
        "pull_and_verify_sha256_before_stop",
        "single_host_durable_claim",
        "relocated_authenticated_claim",
    }
)
_AUTHORIZATION_HOST_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,251}[A-Za-z0-9])?\Z", re.ASCII)
_LOCKED_ARTIFACT_RELPATHS: dict[str, str] = {
    "protocol": "docs/swarm/round11/protocol_r11.md",
    "dgp_generator": "benchmarks/swarm_bench_v1/adversarial_healthcare_r11_dgps.py",
    "anti_cheating": "benchmarks/swarm_bench_v1/anti_cheating.py",
    "dev_runner": "scripts/swarm/run_r11_dev_sweep.py",
    "sealed_runner": "scripts/swarm/run_r11_sealed_eval.py",
}

# Fixed suite-specific durable claim & ledger registry OUTSIDE both caller output_dir and REPO_ROOT.
_ONE_SHOT_CLAIM_REGISTRY_DIR: Path = (
    REPO_ROOT.resolve().parent / ".r11_sealed_one_shot_claims"
)

_EMPTY_FILE_SHA256 = hashlib.sha256(b"").hexdigest()
_HEX32_RE = re.compile(r"\A[0-9a-f]{32}\Z", re.ASCII)
_HEX40_RE = re.compile(r"\A[0-9a-f]{40}\Z", re.ASCII)
_HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)

# P2-02F + P2-01: Strict full-string ASCII canonical RFC-3339 / ISO-8601 UTC timestamp grammar.
# Uses \A...\Z + re.ASCII + [0-9] so trailing newlines and non-ASCII Unicode digits are REJECTED!
_CANONICAL_RFC3339_UTC_RE = re.compile(
    r"\A(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"T"
    r"(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<frac>[0-9]{1,6}))?"
    r"(?P<tz>Z|\+00:00)\Z",
    re.ASCII,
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
# Basic JSON / Hash / Timestamp / Atomicity Primitives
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


def _strict_rfc8259_loads(raw_text: str, *, label: str = "JSON") -> Any:
    """Strict RFC-8259 JSON parser rejecting NaN/Infinity/-Infinity, float overflow (1e999), AND duplicate keys."""
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} rejected in {label}")

    def _reject_nonfinite_float(tok: str) -> float:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite JSON float literal {tok!r} rejected in {label}")
        return val

    def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON object key {k!r} rejected in {label}")
            out[k] = v
        return out

    return json.loads(
        raw_text,
        parse_constant=_reject_const,
        parse_float=_reject_nonfinite_float,
        object_pairs_hook=_reject_dup_keys,
    )


def _extract_terminal_json_verdict_body(rtext: str) -> tuple[str | None, str | None]:
    """Extract the exact unmodified JSON body of a terminal EOF ```json ... ``` block.

    ASTRA11-M1-P0-07: Locates fences using ONLY explicit LF (`\\n`) or CRLF (`\\r\\n`) boundaries —
    NEVER `splitlines()` or unicode `.strip()` — so illegal RFC-8259 control/line-separator chars
    (U+000B, U+000C, U+0085, U+2028, U+2029) are preserved verbatim and rejected by strict JSON parsing!
    """
    r_stripped = rtext.rstrip(" \t\r\n")
    if not r_stripped:
        return (
            None,
            "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)",
        )
    last_nl = r_stripped.rfind("\n")
    if last_nl < 0:
        return (
            None,
            "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)",
        )
    closing_line = r_stripped[last_nl + 1 :]
    if "\r" in closing_line or closing_line.strip(" \t") != "```":
        return (
            None,
            "must terminate with a fenced ```json oci_audit_verdict_v1 block (no trailing non-whitespace text allowed)",
        )
    body_end = last_nl - 1 if (last_nl > 0 and r_stripped[last_nl - 1] == "\r") else last_nl
    cursor = last_nl
    open_body_start: int | None = None
    while cursor > 0:
        prev_nl = r_stripped.rfind("\n", 0, cursor)
        line_raw = r_stripped[prev_nl + 1 : cursor]
        if line_raw.endswith("\r"):
            line_raw = line_raw[:-1]
        if "\r" not in line_raw:
            ls = line_raw.strip(" \t")
            if ls == "```json":
                open_body_start = cursor + 1
                break
            if ls.startswith("```"):
                break
        if prev_nl < 0:
            break
        cursor = prev_nl
    if open_body_start is None or open_body_start > body_end:
        return None, "missing terminal fenced ```json oci_audit_verdict_v1 block"
    return r_stripped[open_body_start:body_end], None


def _is_nonzero_hex40(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX40_RE.match(val)) and val != ("0" * 40)


def _is_nonzero_hex64(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.match(val)) and val != ("0" * 64)


def validate_and_load_authorization_record(
    path: Path,
    *,
    expected_git_head: str | None = None,
    expected_oci_tree_sha1: str | None = None,
    expected_frozen_estimator_commit: str | None = None,
    expected_generator_sha256: str | None = None,
    expected_locked_artifact_sha256s: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
    expected_execution_host: str | None = None,
    expected_claim_root: Path | None = None,
    expected_output_dir: Path | None = None,
    expected_sha256: str | None = None,
    verify_live_artifact_hashes: bool = True,
    check_window_against_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """ASTRA11-M1-P0-07: Fail-closed validator for oci_round_auth_v1 M4 sealed unsealing authorization."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"Authorization record not found or invalid file: {p}")
    raw_bytes = p.read_bytes()
    file_sha256 = _sha256_bytes(raw_bytes)
    if expected_sha256 is not None:
        exp_s = str(expected_sha256).strip()
        if not _is_nonzero_hex64(exp_s) or file_sha256 != exp_s:
            raise ValueError(
                f"Authorization record SHA-256 mismatch at {p}: actual={file_sha256!r} != expected={exp_s!r}"
            )
    doc = _strict_rfc8259_loads(raw_bytes.decode("utf-8"), label=f"authorization_record {p}")
    if not isinstance(doc, Mapping):
        raise ValueError(f"Authorization record at {p} must decode to a JSON object")

    if doc.get("schema_version") != AUTHORIZATION_RECORD_SCHEMA_VERSION:
        raise ValueError(
            f"Authorization record schema_version={doc.get('schema_version')!r} != "
            f"{AUTHORIZATION_RECORD_SCHEMA_VERSION!r}"
        )
    rnd = doc.get("round")
    if not _is_strict_int(rnd) or int(rnd) != EXPECTED_ROUND_NUMBER:
        raise ValueError(
            f"Authorization record round={rnd!r} != required strict int {EXPECTED_ROUND_NUMBER}"
        )
    ms = doc.get("milestone")
    if ms != EXPECTED_AUTHORIZATION_MILESTONE:
        raise ValueError(
            f"Authorization record milestone={ms!r} != required {EXPECTED_AUTHORIZATION_MILESTONE!r}"
        )

    exec_head = doc.get("execution_head")
    frozen_est = doc.get("frozen_estimator_commit")
    oci_tree = doc.get("oci_tree_sha1")
    for fk, fv in (
        ("execution_head", exec_head),
        ("frozen_estimator_commit", frozen_est),
        ("oci_tree_sha1", oci_tree),
    ):
        if not _is_nonzero_hex40(fv):
            raise ValueError(f"Authorization record invalid or zero 40-hex {fk}={fv!r}")
    assert isinstance(exec_head, str) and isinstance(frozen_est, str) and isinstance(oci_tree, str)
    if expected_git_head is not None and exec_head != expected_git_head.strip():
        raise ValueError(
            f"Authorization record execution_head={exec_head!r} != expected {expected_git_head.strip()!r}"
        )
    if expected_oci_tree_sha1 is not None and oci_tree != expected_oci_tree_sha1.strip():
        raise ValueError(
            f"Authorization record oci_tree_sha1={oci_tree!r} != expected {expected_oci_tree_sha1.strip()!r}"
        )
    if (
        expected_frozen_estimator_commit is not None
        and _is_nonzero_hex40(expected_frozen_estimator_commit.strip())
        and frozen_est != expected_frozen_estimator_commit.strip()
    ):
        raise ValueError(
            f"Authorization record frozen_estimator_commit={frozen_est!r} != "
            f"expected {expected_frozen_estimator_commit.strip()!r}"
        )

    locked = doc.get("locked_artifact_sha256s")
    if not isinstance(locked, Mapping):
        raise ValueError("Authorization record missing mapping 'locked_artifact_sha256s'")
    exp_locked_keys = set(_LOCKED_ARTIFACT_RELPATHS.keys())
    if set(locked.keys()) != exp_locked_keys:
        raise ValueError(
            f"Authorization record locked_artifact_sha256s keys={sorted(locked.keys())} != "
            f"required {sorted(exp_locked_keys)}"
        )
    repo_res = Path(repo_root).resolve()
    for ak, rel_p in _LOCKED_ARTIFACT_RELPATHS.items():
        av = locked.get(ak)
        if not _is_nonzero_hex64(av):
            raise ValueError(
                f"Authorization record locked_artifact_sha256s.{ak}={av!r} must be non-zero 64-hex"
            )
        if verify_live_artifact_hashes:
            art_p = repo_res / rel_p
            if not art_p.is_file():
                raise ValueError(f"Authorization record locked artifact missing on disk: {art_p}")
            disk_sha = _sha256_file(art_p)
            if disk_sha != av:
                raise ValueError(
                    f"Authorization record locked_artifact_sha256s.{ak}={av!r} disagrees with live "
                    f"{rel_p} SHA-256={disk_sha!r}"
                )
    if expected_generator_sha256 is not None:
        exp_gen_s = str(expected_generator_sha256).strip()
        if not _is_nonzero_hex64(exp_gen_s) or locked.get("dgp_generator") != exp_gen_s:
            raise ValueError(
                f"Authorization record locked_artifact_sha256s.dgp_generator={locked.get('dgp_generator')!r} "
                f"!= expected {exp_gen_s!r}"
            )
    if expected_locked_artifact_sha256s is not None:
        for ak, exp_v in expected_locked_artifact_sha256s.items():
            if ak not in exp_locked_keys:
                raise ValueError(f"Unexpected expected_locked_artifact_sha256s key {ak!r}")
            exp_vs = str(exp_v).strip()
            if not _is_nonzero_hex64(exp_vs) or locked.get(ak) != exp_vs:
                raise ValueError(
                    f"Authorization record locked_artifact_sha256s.{ak}={locked.get(ak)!r} "
                    f"!= expected {exp_vs!r}"
                )

    verdicts = doc.get("verdicts")
    if not isinstance(verdicts, Mapping):
        raise ValueError("Authorization record missing mapping 'verdicts'")
    req_roles = ("honesty", "auditor", "astra_bridge")
    if set(verdicts.keys()) != set(req_roles):
        raise ValueError(
            f"Authorization record verdicts keys={sorted(verdicts.keys())} != required {list(req_roles)}"
        )
    seen_report_shas: dict[str, str] = {}
    for role in req_roles:
        rv = verdicts.get(role)
        if not isinstance(rv, Mapping):
            raise ValueError(f"Authorization record verdicts.{role} must be a mapping")
        st_v = rv.get("status")
        if role == "astra_bridge":
            if st_v not in ("PASS", "APPROVED"):
                raise ValueError(
                    f"Authorization record verdicts.{role}.status={st_v!r} must be 'PASS' or 'APPROVED'"
                )
            cu_v = rv.get("cycles_used")
            if not _is_strict_int(cu_v) or int(cu_v) not in (1, 2):
                raise ValueError(
                    f"Authorization record verdicts.astra_bridge.cycles_used={cu_v!r} must be strict int in {{1, 2}}"
                )
        else:
            if st_v != "APPROVED":
                raise ValueError(
                    f"Authorization record verdicts.{role}.status={st_v!r} must be 'APPROVED'"
                )
        p0_v = rv.get("open_p0")
        p1_v = rv.get("open_p1")
        if not _is_strict_int(p0_v) or int(p0_v) != 0:
            raise ValueError(f"Authorization record verdicts.{role}.open_p0={p0_v!r} must be strict int 0")
        if not _is_strict_int(p1_v) or int(p1_v) != 0:
            raise ValueError(f"Authorization record verdicts.{role}.open_p1={p1_v!r} must be strict int 0")
        rsha = rv.get("report_sha256")
        if not _is_nonzero_hex64(rsha):
            raise ValueError(
                f"Authorization record verdicts.{role}.report_sha256={rsha!r} must be non-zero 64-hex"
            )
        assert isinstance(rsha, str)
        if rsha in seen_report_shas:
            raise ValueError(
                f"Authorization record verdicts.{role}.report_sha256 duplicates "
                f"verdicts.{seen_report_shas[rsha]}.report_sha256 ({rsha!r})"
            )
        seen_report_shas[rsha] = role
        canon_rp_re = {
            "honesty": re.compile(
                rf"\Adocs/swarm/round{EXPECTED_ROUND_NUMBER}/honesty_r{EXPECTED_ROUND_NUMBER}\.md\Z",
                re.ASCII,
            ),
            "auditor": re.compile(
                rf"\Adocs/swarm/round{EXPECTED_ROUND_NUMBER}/internal_audit_03_prefreeze(?:_c[1-9][0-9]*)?\.md\Z",
                re.ASCII,
            ),
            "astra_bridge": re.compile(
                rf"\Adocs/swarm/round{EXPECTED_ROUND_NUMBER}/astra_audit_03[a-z]?_prefreeze(?:_c[1-9][0-9]*)?\.md\Z",
                re.ASCII,
            ),
        }
        rpath_s = rv.get("report_path")
        if not isinstance(rpath_s, str) or not rpath_s.strip():
            raise ValueError(
                f"Authorization record verdicts.{role}.report_path is mandatory canonical in-repo path"
            )
        rp_rel = Path(rpath_s)
        if rp_rel.is_absolute() or ".." in rp_rel.parts:
            raise ValueError(
                f"Authorization record verdicts.{role}.report_path={rpath_s!r} must be a relative in-repo path"
            )
        if not canon_rp_re[role].match(rp_rel.as_posix()):
            raise ValueError(
                f"Authorization record verdicts.{role}.report_path={rpath_s!r} does not match "
                f"canonical round {EXPECTED_ROUND_NUMBER} {role} approval report path"
            )
        if verify_live_artifact_hashes:
            rp_raw = repo_res / rp_rel
            if rp_raw.is_symlink():
                raise ValueError(
                    f"Authorization record verdicts.{role}.report_path={rpath_s!r} must not be a symlink"
                )
            rp_full = rp_raw.resolve()
            if not _is_path_inside(rp_full, repo_res):
                raise ValueError(
                    f"Authorization record verdicts.{role}.report_path={rpath_s!r} escapes repo root {repo_res}"
                )
            if not rp_full.is_file() or _sha256_file(rp_full) != rsha:
                raise ValueError(
                    f"Authorization record verdicts.{role}.report_path={rpath_s!r} missing or SHA-256 mismatch"
                )
            try:
                rtext = rp_full.read_bytes().decode("utf-8")
            except UnicodeDecodeError as exc_u:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} invalid UTF-8 encoding: {exc_u}"
                ) from exc_u
            # ASTRA11-M1-P0-07: Unambiguous machine-readable terminal EOF RFC-8259 JSON verdict
            # block (`oci_audit_verdict_v1`) with explicit LF/CRLF fence parsing & ZERO normalization!
            raw_vjson, vblk_err = _extract_terminal_json_verdict_body(rtext)
            if vblk_err is not None or raw_vjson is None:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} {vblk_err}"
                )
            vblk = _strict_rfc8259_loads(
                raw_vjson,
                label=f"verdicts.{role} terminal verdict block",
            )
            req_vkeys = {
                "schema_version",
                "round",
                "milestone",
                "role",
                "verdict",
                "open_p0",
                "open_p1",
                "execution_head",
                "frozen_estimator_commit",
                "oci_tree_sha1",
            }
            if role == "astra_bridge":
                req_vkeys.add("cycles_used")
            allowed_vkeys = req_vkeys | {"verdict_utc"}
            if not isinstance(vblk, Mapping):
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} terminal JSON verdict block must be an object"
                )
            miss_vk = sorted(req_vkeys - set(vblk.keys()))
            extra_vk = sorted(set(vblk.keys()) - allowed_vkeys)
            if miss_vk or extra_vk:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block keys invalid "
                    f"(missing={miss_vk}, extra={extra_vk})"
                )
            if vblk.get("schema_version") != "oci_audit_verdict_v1":
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block schema_version="
                    f"{vblk.get('schema_version')!r} != 'oci_audit_verdict_v1'"
                )
            if not _is_strict_int(vblk.get("round")) or int(vblk["round"]) != EXPECTED_ROUND_NUMBER:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block round="
                    f"{vblk.get('round')!r} != {EXPECTED_ROUND_NUMBER}"
                )
            if vblk.get("milestone") not in ("M3_PREFREEZE", "M4_SEALED_EVAL"):
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block milestone="
                    f"{vblk.get('milestone')!r} invalid"
                )
            if vblk.get("role") != role:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block role="
                    f"{vblk.get('role')!r} != {role!r}"
                )
            allowed_verdicts = ("PASS", "APPROVED") if role == "astra_bridge" else ("APPROVED",)
            if vblk.get("verdict") not in allowed_verdicts or vblk.get("verdict") != rv.get("status"):
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block verdict="
                    f"{vblk.get('verdict')!r} != expected {rv.get('status')!r}"
                )
            if (
                not _is_strict_int(vblk.get("open_p0"))
                or int(vblk["open_p0"]) != 0
                or not _is_strict_int(vblk.get("open_p1"))
                or int(vblk["open_p1"]) != 0
            ):
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block open_p0/open_p1 must be strict 0"
                )
            if vblk.get("execution_head") != exec_head:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block execution_head mismatch"
                )
            if vblk.get("frozen_estimator_commit") != frozen_est:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block frozen_estimator_commit mismatch"
                )
            if vblk.get("oci_tree_sha1") != oci_tree:
                raise ValueError(
                    f"Authorization record verdicts.{role} report {rpath_s!r} verdict block oci_tree_sha1 mismatch"
                )
            if role == "astra_bridge":
                bcu = vblk.get("cycles_used")
                if not _is_strict_int(bcu) or int(bcu) not in (1, 2) or int(bcu) != rv.get("cycles_used"):
                    raise ValueError(
                        f"Authorization record verdicts.{role} report {rpath_s!r} verdict block cycles_used={bcu!r} mismatch"
                    )
            if "verdict_utc" in vblk:
                parse_canonical_utc_timestamp(
                    vblk.get("verdict_utc"), label=f"verdicts.{role}.verdict_block.verdict_utc"
                )

    pdd = doc.get("prior_dev_disposition")
    if not isinstance(pdd, Mapping):
        raise ValueError("Authorization record missing mapping 'prior_dev_disposition'")
    pdd_status = pdd.get("status")
    if pdd_status not in ("COMPLETE_NO_FLAGS", "REVIEW_REQUIRED"):
        raise ValueError(
            f"Authorization record prior_dev_disposition.status={pdd_status!r} invalid"
        )
    if not _is_nonzero_hex64(pdd.get("summary_sha256")):
        raise ValueError(
            f"Authorization record prior_dev_disposition.summary_sha256={pdd.get('summary_sha256')!r} "
            "must be non-zero 64-hex"
        )
    h_disp = pdd.get("human_disposition")
    if pdd_status == "REVIEW_REQUIRED":
        if h_disp != "APPROVED":
            raise ValueError(
                f"Authorization record prior_dev_disposition.human_disposition={h_disp!r} must be 'APPROVED' "
                "when status == 'REVIEW_REQUIRED'"
            )
    elif h_disp not in ("APPROVED", "N/A"):
        raise ValueError(
            f"Authorization record prior_dev_disposition.human_disposition={h_disp!r} invalid"
        )

    cust = doc.get("claim_custody_authority")
    if not isinstance(cust, Mapping):
        raise ValueError("Authorization record missing mapping 'claim_custody_authority'")
    dr_raw = cust.get("durable_root")
    if not isinstance(dr_raw, str) or not dr_raw.strip():
        raise ValueError(f"Authorization record invalid claim_custody_authority.durable_root={dr_raw!r}")
    dr_p = Path(dr_raw)
    if not dr_p.is_absolute() or ".." in dr_p.parts:
        raise ValueError(
            f"Authorization record claim_custody_authority.durable_root={dr_raw!r} must be canonical absolute path"
        )
    exp_claim_dirname = f".r{EXPECTED_ROUND_NUMBER}_sealed_one_shot_claims"
    if dr_p.name != exp_claim_dirname:
        raise ValueError(
            f"Authorization record claim_custody_authority.durable_root basename={dr_p.name!r} != {exp_claim_dirname!r}"
        )
    if _is_path_inside(dr_p, repo_res) or _is_path_inside(repo_res, dr_p):
        raise ValueError(
            f"Authorization record claim_custody_authority.durable_root={dr_p} must lie strictly outside repo_root {repo_res}"
        )
    if expected_claim_root is not None and dr_p.resolve() != Path(expected_claim_root).resolve():
        raise ValueError(
            f"Authorization record claim_custody_authority.durable_root={dr_p.resolve()} != "
            f"expected {Path(expected_claim_root).resolve()}"
        )
    if expected_output_dir is not None and (
        _is_path_inside(dr_p, Path(expected_output_dir))
        or _is_path_inside(Path(expected_output_dir), dr_p)
    ):
        raise ValueError(
            f"Authorization record claim_custody_authority.durable_root={dr_p} must lie strictly outside output_dir"
        )
    eh_raw = cust.get("execution_host")
    if not isinstance(eh_raw, str) or not _AUTHORIZATION_HOST_RE.match(eh_raw):
        raise ValueError(
            f"Authorization record invalid claim_custody_authority.execution_host={eh_raw!r}"
        )
    if expected_execution_host is not None and eh_raw != expected_execution_host.strip():
        raise ValueError(
            f"Authorization record claim_custody_authority.execution_host={eh_raw!r} != "
            f"expected {expected_execution_host.strip()!r}"
        )
    cm_raw = cust.get("continuity_mode")
    if not isinstance(cm_raw, str) or cm_raw not in AUTHORIZATION_CONTINUITY_MODES:
        raise ValueError(
            f"Authorization record invalid claim_custody_authority.continuity_mode={cm_raw!r}; "
            f"expected one of {sorted(AUTHORIZATION_CONTINUITY_MODES)}"
        )

    if doc.get("coordinator_authorization") != "[UNSEAL_AUTHORIZED]":
        raise ValueError(
            f"Authorization record coordinator_authorization={doc.get('coordinator_authorization')!r} "
            "must equal '[UNSEAL_AUTHORIZED]'"
        )

    t_auth = parse_canonical_utc_timestamp(doc.get("authorized_utc"), label="auth.authorized_utc")
    t_exp = parse_canonical_utc_timestamp(doc.get("expires_utc"), label="auth.expires_utc")
    if t_exp <= t_auth:
        raise ValueError(
            f"Authorization record expires_utc={doc.get('expires_utc')!r} must be strictly after "
            f"authorized_utc={doc.get('authorized_utc')!r}"
        )
    if check_window_against_utc is not None:
        if check_window_against_utc < t_auth:
            raise ValueError(
                f"Authorization record not yet valid: authorized_utc={doc.get('authorized_utc')!r} "
                f"is in the future relative to {check_window_against_utc.isoformat()}"
            )
        if check_window_against_utc >= t_exp:
            raise ValueError(
                f"Authorization record expired: expires_utc={doc.get('expires_utc')!r} <= "
                f"{check_window_against_utc.isoformat()}"
            )

    return {
        "schema_version": AUTHORIZATION_RECORD_SCHEMA_VERSION,
        "round": int(rnd),
        "milestone": str(ms),
        "execution_head": exec_head,
        "frozen_estimator_commit": frozen_est,
        "oci_tree_sha1": oci_tree,
        "execution_host": eh_raw,
        "durable_root": str(dr_p),
        "continuity_mode": cm_raw,
        "authorized_utc": str(doc["authorized_utc"]),
        "expires_utc": str(doc["expires_utc"]),
        "authorization_record_sha256": file_sha256,
        "source_path": str(p.resolve()),
        "raw_bytes": raw_bytes,
        "document": dict(doc),
    }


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
    """Create directory (and parents if needed) and fsync newly created directories + parent."""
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


_INSTALL_TMP_FILENAME_RE = re.compile(r"^\..+\.tmp\.(\d+)\.(\d+)(?:\.npz)?$")


def _durable_atomic_write_json(path: Path, payload: Any, *, sanitize: bool = True) -> None:
    """Crash-durable atomic JSON write: O_CREAT|O_EXCL temp + fsync(file) + os.replace + fsync(dir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    body = _json_safe(payload) if sanitize else payload
    raw = (json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                os.unlink(tmp)
                _fsync_directory(path.parent)
        except OSError:
            pass
        raise
    _fsync_directory(path.parent)


def _durable_install_file(src: Path, dst: Path, *, expected_sha256: str) -> None:
    """AUD10-M1E-P1-01: Crash-durable idempotent file install (refuses differing pre-existing dst!).

    If `dst` is already durably installed with exact `expected_sha256`, tolerate `src` having already
    been unlinked during ordered staging cleanup (while still failing closed if `src` exists and differs!).
    """
    if dst.exists():
        if dst.is_file() and _sha256_file(dst) == expected_sha256:
            if src.exists():
                if not src.is_file() or _sha256_file(src) != expected_sha256:
                    raise RuntimeError(
                        f"Staged artifact SHA-256 mismatch at {src} alongside installed {dst}"
                    )
            return
        raise RuntimeError(
            f"Refusing to overwrite conflicting pre-existing artifact {dst}: "
            "SHA-256 differs from authenticated publication bundle"
        )
    if not src.is_file():
        raise RuntimeError(f"Missing staged artifact source {src} during durable publication")
    src_sha = _sha256_file(src)
    if src_sha != expected_sha256:
        raise RuntimeError(
            f"Staged artifact SHA-256 mismatch at {src}: got={src_sha}, expected={expected_sha256}"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = src.read_bytes()
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{time.time_ns()}"
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, dst)
    except BaseException:
        try:
            if tmp.exists():
                os.unlink(tmp)
                _fsync_directory(dst.parent)
        except OSError:
            pass
        raise
    _fsync_directory(dst.parent)


def _find_existing_prediction_npzs(
    directory: Path,
    *,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
) -> list[Path]:
    """Return any already-published .npz artifacts for `(variant, law_id, draw_idx, control_kind)`."""
    if not directory.is_dir():
        return []
    base = f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}".replace("/", "_")
    exact_name = f"{base}.npz"
    pref = f"{base}__"
    found: list[Path] = []
    for p in sorted(directory.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.name == exact_name or (p.name.startswith(pref) and p.name.endswith(".npz")):
            found.append(p)
    return found


def _safe_artifact_filename(name: Any, *, label: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or "\\" in name
        or name in (".", "..")
        or name.startswith(".")
    ):
        raise RuntimeError(f"Invalid artifact filename for {label}: {name!r}")
    return name


def _atomic_write_json(path: Path, payload: Any, *, sanitize: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    body = _json_safe(payload) if sanitize else payload
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(body, fh, indent=2, sort_keys=True, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                os.unlink(tmp)
                _fsync_directory(path.parent)
        except OSError:
            pass
        raise


_HELD_QUIESCENCE_EX_LOCKS: dict[Path, tuple[int, int]] = {}
_ACTIVE_CLEANUP_EXPECTATIONS: dict[
    Path, tuple[Mapping[str, str], Mapping[str, Any] | None, str | None]
] = {}


def _install_parent_death_signal_if_linux(expected_ppid: int | None) -> None:
    """AUD10-M1G-P1-01: Best-effort Linux PR_SET_PDEATHSIG(SIGKILL) for spawned pool workers."""
    if sys.platform != "linux" or expected_ppid is None or int(expected_ppid) <= 0:
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        pr_set_pdeathsig = 1
        libc.prctl(pr_set_pdeathsig, int(signal.SIGKILL), 0, 0, 0)
        if os.getppid() != int(expected_ppid):
            os._exit(137)
    except Exception:
        pass


def _init_sealed_worker_pdeathsig(parent_pid: int) -> None:
    """ProcessPoolExecutor initializer enforcing PR_SET_PDEATHSIG(SIGKILL) on Linux."""
    _install_parent_death_signal_if_linux(parent_pid)


@contextlib.contextmanager
def _publisher_shared_guard(output_dir: Path) -> Iterator[None]:
    """AUD10-M1G-P1-01: Acquire & hold shared LOCK_SH across a publisher's entire active lifetime.

    Uses POSIX inode-verified `flock(LOCK_SH | LOCK_NB)` on `<output_dir>/.publisher_quiescence.lock`
    so recovery (`LOCK_EX | LOCK_NB`) is OS-guaranteed to fail closed while ANY publisher from a
    current or abruptly terminated parent attempt remains alive.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / PUBLISHER_QUIESCENCE_LOCK_FILENAME
    fd = -1
    while True:
        cand_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(cand_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(cand_fd)
            raise SealedExecutionError(
                f"Refusing publisher start: exclusive quiescence/recovery lock is held on {lock_path}"
            ) from exc
        except BaseException:
            os.close(cand_fd)
            raise
        try:
            st_fd = os.fstat(cand_fd)
            st_path = os.stat(lock_path)
        except FileNotFoundError:
            os.close(cand_fd)
            continue
        if st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev:
            fd = cand_fd
            break
        os.close(cand_fd)
    try:
        yield
    finally:
        if fd >= 0:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


@contextlib.contextmanager
def _publisher_quiescence_exclusive_guard(
    output_dir: Path, *, remove_lockfile_on_exit: bool = False
) -> Iterator[None]:
    """AUD10-M1G-P1-01: Require verified cross-attempt publisher quiescence via non-blocking LOCK_EX.

    Re-entrant within the same parent process; fails closed immediately with `SealedExecutionError`
    if ANY publisher in another process still holds `LOCK_SH`, preserving ALL staging directories
    and active temporary files untouched.
    """
    out_dir_res = Path(output_dir).resolve()
    if not out_dir_res.is_dir():
        raise SealedExecutionError(
            f"Refusing publisher-quiescence lock: archive directory does not exist at {out_dir_res}"
        )
    held = _HELD_QUIESCENCE_EX_LOCKS.get(out_dir_res)
    if held is not None:
        fd_existing, depth = held
        _HELD_QUIESCENCE_EX_LOCKS[out_dir_res] = (fd_existing, depth + 1)
        try:
            yield
        finally:
            cur_fd, cur_depth = _HELD_QUIESCENCE_EX_LOCKS[out_dir_res]
            _HELD_QUIESCENCE_EX_LOCKS[out_dir_res] = (cur_fd, cur_depth - 1)
        return

    lock_path = out_dir_res / PUBLISHER_QUIESCENCE_LOCK_FILENAME
    fd = -1
    while True:
        cand_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(cand_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(cand_fd)
            raise SealedExecutionError(
                f"Refusing recovery/cleanup: active publisher(s) still hold {lock_path} "
                "(cross-attempt publisher quiescence is NOT established; staging and temp files preserved)."
            ) from exc
        except BaseException:
            os.close(cand_fd)
            raise
        try:
            st_fd = os.fstat(cand_fd)
            st_path = os.stat(lock_path)
        except FileNotFoundError:
            os.close(cand_fd)
            continue
        if st_fd.st_ino == st_path.st_ino and st_fd.st_dev == st_path.st_dev:
            fd = cand_fd
            break
        os.close(cand_fd)

    _HELD_QUIESCENCE_EX_LOCKS[out_dir_res] = (fd, 1)
    clean_exit = False
    try:
        yield
        clean_exit = True
    finally:
        _HELD_QUIESCENCE_EX_LOCKS.pop(out_dir_res, None)
        try:
            if remove_lockfile_on_exit and clean_exit:
                try:
                    os.unlink(lock_path)
                    _fsync_directory(out_dir_res)
                except FileNotFoundError:
                    pass
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _cleanup_abandoned_install_temp_files(output_dir: Path) -> int:
    """AUD10-M1G-P2-01 + AUD10-M1G-P1-01: Parent-owned cleanup of abandoned atomic installation temp files.

    Requires verified exclusive publisher quiescence (`LOCK_EX | LOCK_NB`) so active installation
    temp files owned by a surviving publisher can NEVER be deleted prematurely. Removes ONLY
    regular files matching `_INSTALL_TMP_FILENAME_RE` outside staging; NEVER modifies
    `.job_publication_staging`, `one_shot_execution_claim.json`, or `operational_errors/*.error.json`.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return 0
    with _publisher_quiescence_exclusive_guard(output_dir, remove_lockfile_on_exit=False):
        scan_dirs: list[Path] = [output_dir]
        for sub in (
            "predictions",
            "batch_indep_predictions",
            "jobs",
            "commitments",
            OPERATIONAL_ERRORS_DIRNAME,
        ):
            sd = output_dir / sub
            if sd.is_dir():
                scan_dirs.append(sd)
                if sub == "jobs":
                    for vdir in sorted(sd.iterdir()):
                        if vdir.is_dir() and not vdir.name.startswith("."):
                            scan_dirs.append(vdir)
        removed = 0
        for d in scan_dirs:
            removed_here = False
            for entry in sorted(d.iterdir()):
                if (
                    not entry.is_symlink()
                    and entry.is_file()
                    and _INSTALL_TMP_FILENAME_RE.match(entry.name)
                ):
                    os.unlink(entry)
                    removed += 1
                    removed_here = True
            if removed_here:
                _fsync_directory(d)
        return removed


def _is_temp_like_filename(name: str) -> bool:
    """Return True for any hidden or visible temporary-file naming form (`*.tmp*`)."""
    return bool(".tmp" in name.lower())


def _strict_json_equal(a: Any, b: Any) -> bool:
    """AUD10-M1G-P2-01: Exact type-preserving JSON equality (rejects bool/int conflation like 0 == False)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and a == b
    return bool(a == b)


def _verify_archive_cleanliness(
    output_dir: Path,
    *,
    allow_missing_core_dirs: bool = False,
    allow_active_quiescence_lock: bool = False,
) -> None:
    """AUD10-M1G-P2-01: Enforce completed-archive cleanliness (reject empty/non-empty staging,
    hidden files, and visible/hidden temporary files across root and all artifact directories).

    Preserves `one_shot_execution_claim.json` (canonical non-hidden receipt) and keeps
    `operational_errors/*.error.json` explicitly distinct as supplementary operational diagnostics.
    """
    output_dir = Path(output_dir)
    staging_dir_chk = output_dir / JOB_PUBLICATION_STAGING_DIRNAME
    if staging_dir_chk.exists():
        leftover_stage = (
            sorted(p.name for p in staging_dir_chk.iterdir())
            if staging_dir_chk.is_dir()
            else [staging_dir_chk.name]
        )
        raise ValueError(
            f"Leftover uncommitted job publication staging directory found in archive: "
            f"{staging_dir_chk.name!r} (entries={leftover_stage[:4]})"
        )
    if output_dir.is_dir():
        bad_root: list[str] = []
        for p in sorted(output_dir.iterdir()):
            if allow_active_quiescence_lock and p.name == PUBLISHER_QUIESCENCE_LOCK_FILENAME and p.is_file():
                continue
            if p.name.startswith(".") or p.is_symlink() or _is_temp_like_filename(p.name):
                bad_root.append(p.name)
        if bad_root:
            raise ValueError(
                f"Abandoned temporary or unexpected hidden entries in archive root: {bad_root[:4]}"
            )

    preds_dir = output_dir / "predictions"
    if preds_dir.exists() or not allow_missing_core_dirs:
        if not preds_dir.is_dir():
            raise ValueError(f"Missing required predictions directory at {preds_dir}")
        bad_pred = sorted(
            p.name
            for p in preds_dir.iterdir()
            if (
                p.name.startswith(".")
                or p.is_symlink()
                or not p.is_file()
                or not p.name.endswith(".npz")
                or _is_temp_like_filename(p.name)
            )
        )
        if bad_pred:
            raise ValueError(
                f"Abandoned temporary or unexpected entries in predictions/: {bad_pred[:4]}"
            )

    batch_dir = output_dir / "batch_indep_predictions"
    if batch_dir.exists():
        if not batch_dir.is_dir():
            raise ValueError(f"Expected directory at {batch_dir}")
        bad_batch = sorted(
            p.name
            for p in batch_dir.iterdir()
            if (
                p.name.startswith(".")
                or p.is_symlink()
                or not p.is_file()
                or not p.name.endswith(".npz")
                or _is_temp_like_filename(p.name)
            )
        )
        if bad_batch:
            raise ValueError(
                f"Abandoned temporary or unexpected entries in batch_indep_predictions/: {bad_batch[:4]}"
            )

    jobs_root = output_dir / "jobs"
    if jobs_root.exists() or not allow_missing_core_dirs:
        if not jobs_root.is_dir():
            raise ValueError(f"Missing required jobs directory at {jobs_root}")
        bad_jobs: list[str] = []
        for entry in sorted(jobs_root.iterdir()):
            if (
                entry.name.startswith(".")
                or entry.is_symlink()
                or not entry.is_dir()
                or _is_temp_like_filename(entry.name)
            ):
                bad_jobs.append(entry.name)
                continue
            for jfile in sorted(entry.iterdir()):
                if (
                    jfile.name.startswith(".")
                    or jfile.is_symlink()
                    or not jfile.is_file()
                    or not jfile.name.endswith(".json")
                    or _is_temp_like_filename(jfile.name)
                ):
                    bad_jobs.append(f"{entry.name}/{jfile.name}")
        if bad_jobs:
            raise ValueError(
                f"Abandoned temporary or unexpected entries in jobs/: {bad_jobs[:4]}"
            )

    commits_dir = output_dir / "commitments"
    if commits_dir.exists():
        if not commits_dir.is_dir():
            raise ValueError(f"Expected directory at {commits_dir}")
        bad_commits = sorted(
            p.name
            for p in commits_dir.iterdir()
            if (
                p.name.startswith(".")
                or p.is_symlink()
                or not p.is_file()
                or not p.name.endswith(".json")
                or _is_temp_like_filename(p.name)
            )
        )
        if bad_commits:
            raise ValueError(
                f"Abandoned temporary or unexpected entries in commitments/: {bad_commits[:4]}"
            )

    op_err_dir = output_dir / OPERATIONAL_ERRORS_DIRNAME
    if op_err_dir.exists():
        if not op_err_dir.is_dir():
            raise ValueError(f"Expected directory at {op_err_dir}")
        bad_op = sorted(
            p.name
            for p in op_err_dir.iterdir()
            if (
                p.name.startswith(".")
                or p.is_symlink()
                or not p.is_file()
                or not p.name.endswith(".error.json")
                or _is_temp_like_filename(p.name)
            )
        )
        if bad_op:
            raise ValueError(
                f"Abandoned temporary or unexpected entries in {OPERATIONAL_ERRORS_DIRNAME}/: {bad_op[:4]}"
            )


def _finalize_archive_cleanliness_before_scoring(output_dir: Path) -> None:
    """AUD10-M1G-P1-01 + AUD10-M1G-P2-01: Parent-owned quiescent archive cleanliness finalizer.

    Acquires exclusive non-blocking `LOCK_EX` publisher quiescence before clearing abandoned
    production-shaped installation temp files, retiring an empty `.job_publication_staging` root
    (refusing if ANY staging entry remains), verifying complete archive cleanliness, and removing
    `.publisher_quiescence.lock` while still holding `LOCK_EX`.
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return
    with _publisher_quiescence_exclusive_guard(output_dir, remove_lockfile_on_exit=True):
        _cleanup_abandoned_install_temp_files(output_dir)
        staging_root = output_dir / JOB_PUBLICATION_STAGING_DIRNAME
        if staging_root.exists():
            if staging_root.is_symlink() or not staging_root.is_dir():
                raise RuntimeError(
                    f"Refusing archive finalization: expected staging directory at {staging_root}"
                )
            leftover = sorted(p.name for p in staging_root.iterdir())
            if leftover:
                raise RuntimeError(
                    f"Refusing archive finalization: leftover uncommitted job publication staging entries: {leftover[:4]}"
                )
            os.rmdir(staging_root)
            _fsync_directory(output_dir)
        try:
            _verify_archive_cleanliness(
                output_dir,
                allow_missing_core_dirs=True,
                allow_active_quiescence_lock=True,
            )
        except ValueError as exc:
            raise RuntimeError(f"Refusing archive finalization: {exc}") from exc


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


def parse_canonical_utc_timestamp(val: Any, *, label: str) -> dt.datetime:
    """P2-02F: Strict canonical RFC-3339 / ISO-8601 UTC timestamp parser.

    Requires exact `YYYY-MM-DDTHH:MM:SS[.ffffff](Z|+00:00)` with no leading/trailing
    whitespace, literal uppercase `'T'` separator, strict calendar/clock bounds, and
    canonical UTC designator ONLY (rejects space/`X` separators, naive timestamps,
    non-UTC offsets, `-00:00`, and invalid offsets like `+00:75`).
    """
    if type(val) is not str or not val:
        raise ValueError(f"Missing or non-string canonical UTC timestamp {label}={val!r}")
    m = _CANONICAL_RFC3339_UTC_RE.match(val)
    if m is None:
        raise ValueError(
            f"Noncanonical or invalid RFC-3339 UTC timestamp {label}={val!r} "
            "(expected YYYY-MM-DDTHH:MM:SS[.ffffff](Z|+00:00))"
        )
    year = int(m.group("year"))
    month = int(m.group("month"))
    day = int(m.group("day"))
    hour = int(m.group("hour"))
    minute = int(m.group("minute"))
    second = int(m.group("second"))
    frac = m.group("frac")
    microsecond = int(frac.ljust(6, "0")) if frac is not None else 0
    try:
        return dt.datetime(
            year, month, day, hour, minute, second, microsecond, tzinfo=dt.timezone.utc
        )
    except ValueError as exc:
        raise ValueError(
            f"Out-of-range calendar/clock field in UTC timestamp {label}={val!r}"
        ) from exc


# Backwards-friendly alias
_parse_iso_utc = parse_canonical_utc_timestamp


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


# ---------------------------------------------------------------------------
# Clean Live `.git` & Dual-Tokenizer Encoder Provenance (R9-02)
# ---------------------------------------------------------------------------


def compute_worktree_content_sha256(
    git_head: str, git_diff_sha256: str, untracked_files_sha256: str
) -> str:
    return _sha256_bytes(
        f"{git_head.strip()}|{git_diff_sha256.strip()}|{untracked_files_sha256.strip()}".encode(
            "utf-8"
        )
    )


def compute_tokenizer_json_sha256(model_path: str | Path) -> str | None:
    """R9-02: Compute raw-byte SHA-256 of single-file `tokenizer.json` (matches tokenizer_surface_controls)."""
    p = Path(model_path)
    tok_file = p / "tokenizer.json" if p.is_dir() else p
    if not tok_file.is_file():
        return None
    return _sha256_file(tok_file)


def capture_r11_sealed_provenance(
    repo_root: Path = REPO_ROOT,
    *,
    encoder_path: str | Path | None = None,
    include_live_manifest: bool = False,
    frozen_estimator_commit: str | None = None,
) -> dict[str, Any]:
    """Capture live repo-wide clean `.git` provenance, dual tokenizer hashes (R9-02), and optional manifest."""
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

    estimator_tree_matches_frozen: bool | None = None
    oci_tree_sha1 = "unknown"
    if git_present:
        tree_res = _git("rev-parse", "--verify", "HEAD:oci")
        if tree_res.returncode == 0 and _HEX40_RE.match(tree_res.stdout.strip()):
            oci_tree_sha1 = tree_res.stdout.strip()
    if (
        isinstance(frozen_estimator_commit, str)
        and _HEX40_RE.match(frozen_estimator_commit.strip())
        and git_present
    ):
        chk = _git(
            "diff",
            "--quiet",
            str(frozen_estimator_commit).strip(),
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
    enc_tok_bundle_sha = compute_tokenizer_sha256(enc_path)
    enc_tok_json_sha = compute_tokenizer_json_sha256(enc_path)

    manifest_sha: str | None = None
    generator_sha: str | None = None
    if include_live_manifest:
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
            compute_r11_sealed_manifest,
        )

        m_obj = compute_r11_sealed_manifest()
        manifest_sha = str(m_obj.get("manifest_sha256") or "")
        gen_path = (
            repo_root
            / "benchmarks"
            / "swarm_bench_v1"
            / "adversarial_healthcare_r11_dgps.py"
        )
        generator_sha = _sha256_file(gen_path) if gen_path.is_file() else ""

    from scripts.swarm import run_r11_dev_sweep as _dev_cfg

    v35_cfg_sha = _dev_cfg._compute_estimator_config_sha256(
        _build_r11_estimator("v35_base", verify_default_config=False), "v35_base"
    )
    r9_cfg_sha = _dev_cfg._compute_estimator_config_sha256(
        _build_r11_estimator("round9_unified", verify_default_config=False), "round9_unified"
    )
    r10_cfg_sha = _dev_cfg._compute_estimator_config_sha256(
        _build_r11_estimator("round10_unified", verify_default_config=False), "round10_unified"
    )
    r11_cfg_sha: str | None = _dev_cfg._live_candidate_config_sha256({})

    locked_disk_shas: dict[str, str] = {}
    for lk, lrel in _LOCKED_ARTIFACT_RELPATHS.items():
        lp = repo_root / lrel
        if lp.is_file():
            locked_disk_shas[lk] = _sha256_file(lp)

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
        "oci_tree_sha1": oci_tree_sha1,
        "archival_r10_baseline_commit": FROZEN_R10_BASELINE_COMMIT,
        "archival_r10_oci_tree_sha1": FROZEN_R10_OCI_TREE_SHA1,
        "archival_r9_baseline_commit": FROZEN_R9_BASELINE_COMMIT,
        "archival_r9_oci_tree_sha1": FROZEN_R9_OCI_TREE_SHA1,
        "frozen_estimator_commit": frozen_estimator_commit,
        "estimator_tree_matches_frozen": estimator_tree_matches_frozen,
        "locked_artifact_sha256s": locked_disk_shas,
        "baseline_config_provenance": {
            "v35_base_default_config_sha256": v35_cfg_sha,
            "round9_unified_default_config_sha256": r9_cfg_sha,
            "round10_unified_default_config_sha256": r10_cfg_sha,
            "round11_unified_default_config_sha256": r11_cfg_sha,
            "archival_r10_oci_tree_sha1": FROZEN_R10_OCI_TREE_SHA1,
            "archival_r9_oci_tree_sha1": FROZEN_R9_OCI_TREE_SHA1,
        },
        "clinical_encoder_provenance": {
            "model_path": enc_path,
            "weights_sha256": enc_weights_sha,
            "tokenizer_bundle_sha256": enc_tok_bundle_sha,
            "tokenizer_json_sha256": enc_tok_json_sha,
        },
        "adv_r11_sealed_manifest_sha256": manifest_sha,
        "adv_r11_sealed_generator_sha256": generator_sha,
    }


_UNSET_PIN: Any = object()


def _git_is_commit_object_in_repo(ref: str, repo_root: Path = REPO_ROOT) -> bool:
    """P0-03: Verify via `git cat-file -t` that `<ref>` is a genuine Git commit object."""
    ref_s = str(ref or "").strip()
    if not ref_s or not _HEX40_RE.match(ref_s):
        return False
    try:
        res = subprocess.run(
            ["git", "cat-file", "-t", ref_s],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        return res.returncode == 0 and res.stdout.strip() == "commit"
    except Exception:
        return False


def _git_locked_artifact_sha256s_for_commit(
    commit_sha: str, *, repo_root: Path = REPO_ROOT
) -> dict[str, str]:
    """Independently hash all available locked artifacts from immutable git commit `<commit_sha>`."""
    if not _git_is_commit_object_in_repo(commit_sha, repo_root=repo_root):
        return {}
    out: dict[str, str] = {}
    for ak, rel_p in _LOCKED_ARTIFACT_RELPATHS.items():
        try:
            res = subprocess.run(
                ["git", "show", f"{commit_sha.strip()}:{rel_p}"],
                cwd=str(repo_root),
                capture_output=True,
                check=False,
            )
            if res.returncode == 0:
                out[ak] = _sha256_bytes(res.stdout)
        except Exception:
            continue
    return out


def _git_oci_tree_sha1_in_repo(ref: str, repo_root: Path = REPO_ROOT) -> str:
    """P0-03: Resolve `<ref>:oci` tree SHA-1 ONLY for a genuine Git commit object."""
    if not _git_is_commit_object_in_repo(ref, repo_root=repo_root):
        return "unknown"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--verify", f"{ref.strip()}:oci"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        out = res.stdout.strip()
        return out if (res.returncode == 0 and _HEX40_RE.match(out)) else "unknown"
    except Exception:
        return "unknown"


def verify_clean_frozen_provenance(
    prov: Mapping[str, Any] | None,
    *,
    expected_git_head: str | None = None,
    expected_manifest_sha256: Any = _UNSET_PIN,
    expected_generator_sha256: Any = _UNSET_PIN,
    expected_encoder_weights_sha256: Any = _UNSET_PIN,
    expected_encoder_tokenizer_bundle_sha256: Any = _UNSET_PIN,
    expected_encoder_tokenizer_json_sha256: Any = _UNSET_PIN,
    expected_frozen_estimator_commit: Any = _UNSET_PIN,
    require_manifest: bool = True,
    require_estimator_tree_match: bool = True,
    repo_root: Path = REPO_ROOT,
) -> tuple[bool, str]:
    """Fail-closed provenance verification over git cleanliness, hashes, BOTH tokenizer SHAs (R9-02), and manifest."""
    if expected_manifest_sha256 is _UNSET_PIN:
        expected_manifest_sha256 = EXPECTED_MANIFEST_SHA256
    if expected_generator_sha256 is _UNSET_PIN:
        expected_generator_sha256 = EXPECTED_GENERATOR_SHA256
    if expected_encoder_weights_sha256 is _UNSET_PIN:
        expected_encoder_weights_sha256 = EXPECTED_ENCODER_WEIGHTS_SHA256
    if expected_encoder_tokenizer_bundle_sha256 is _UNSET_PIN:
        expected_encoder_tokenizer_bundle_sha256 = EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256
    if expected_encoder_tokenizer_json_sha256 is _UNSET_PIN:
        expected_encoder_tokenizer_json_sha256 = EXPECTED_ENCODER_TOKENIZER_JSON_SHA256
    if expected_frozen_estimator_commit is _UNSET_PIN:
        expected_frozen_estimator_commit = FROZEN_ESTIMATOR_BASELINE_COMMIT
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

    if not _git_is_commit_object_in_repo(git_head, repo_root=repo_root):
        return False, f"git_head is not an authenticated git commit object: {git_head!r}"
    resolved_oci_tree = _git_oci_tree_sha1_in_repo(git_head, repo_root=repo_root)
    if not _HEX40_RE.match(resolved_oci_tree):
        return False, f"unable to resolve oci tree for git_head={git_head!r}"

    if require_estimator_tree_match:
        if (
            not isinstance(expected_frozen_estimator_commit, str)
            or not _HEX40_RE.match(expected_frozen_estimator_commit.strip())
        ):
            return (
                False,
                f"invalid or unpinned expected_frozen_estimator_commit={expected_frozen_estimator_commit!r}",
            )
        exp_fec = expected_frozen_estimator_commit.strip()
        if not _git_is_commit_object_in_repo(exp_fec, repo_root=repo_root):
            return (
                False,
                f"expected_frozen_estimator_commit is not an authenticated git commit object: {exp_fec!r}",
            )
        raw_fec = prov.get("frozen_estimator_commit")
        if not isinstance(raw_fec, str) or raw_fec.strip() != exp_fec:
            return (
                False,
                f"frozen_estimator_commit mismatch: got {raw_fec!r}, expected {exp_fec!r}",
            )
        if prov.get("estimator_tree_matches_frozen") is not True:
            return (
                False,
                f"estimator_tree_matches_frozen must be True, got {prov.get('estimator_tree_matches_frozen')!r}",
            )
        frozen_oci_tree = _git_oci_tree_sha1_in_repo(exp_fec, repo_root=repo_root)
        if not _HEX40_RE.match(frozen_oci_tree) or resolved_oci_tree != frozen_oci_tree:
            return (
                False,
                f"git_head oci tree {resolved_oci_tree!r} disagrees with frozen commit oci tree {frozen_oci_tree!r}",
            )

    raw_oci_tree = prov.get("oci_tree_sha1")
    if not isinstance(raw_oci_tree, str) or not _HEX40_RE.match(raw_oci_tree.strip()):
        return False, f"missing or invalid oci_tree_sha1={raw_oci_tree!r}"
    if raw_oci_tree.strip() != resolved_oci_tree:
        return (
            False,
            f"oci_tree_sha1 mismatch vs git_head:oci: declared={raw_oci_tree.strip()!r}, resolved={resolved_oci_tree!r}",
        )
    if str(prov.get("archival_r10_baseline_commit") or "") != FROZEN_R10_BASELINE_COMMIT:
        return False, f"missing or mismatched archival_r10_baseline_commit: got {prov.get('archival_r10_baseline_commit')!r}"
    if str(prov.get("archival_r10_oci_tree_sha1") or "") != FROZEN_R10_OCI_TREE_SHA1:
        return False, f"missing or mismatched archival_r10_oci_tree_sha1: got {prov.get('archival_r10_oci_tree_sha1')!r}"
    if str(prov.get("archival_r9_baseline_commit") or "") != FROZEN_R9_BASELINE_COMMIT:
        return False, f"missing or mismatched archival_r9_baseline_commit: got {prov.get('archival_r9_baseline_commit')!r}"
    if str(prov.get("archival_r9_oci_tree_sha1") or "") != FROZEN_R9_OCI_TREE_SHA1:
        return False, f"missing or mismatched archival_r9_oci_tree_sha1: got {prov.get('archival_r9_oci_tree_sha1')!r}"

    # P0-03: baseline_config_provenance is STRICTLY MANDATORY (never accept omission or None!)
    bcfg = prov.get("baseline_config_provenance")
    if not isinstance(bcfg, Mapping):
        return False, "missing or invalid baseline_config_provenance"
    if str(bcfg.get("v35_base_default_config_sha256") or "") != FROZEN_V35_DEFAULT_CONFIG_SHA256:
        return (
            False,
            f"v35_base_default_config_sha256 mismatch: got {bcfg.get('v35_base_default_config_sha256')!r}",
        )
    if str(bcfg.get("round9_unified_default_config_sha256") or "") != FROZEN_R9_DEFAULT_CONFIG_SHA256:
        return (
            False,
            f"round9_unified_default_config_sha256 mismatch: got {bcfg.get('round9_unified_default_config_sha256')!r}",
        )
    if str(bcfg.get("round10_unified_default_config_sha256") or "") != FROZEN_R10_DEFAULT_CONFIG_SHA256:
        return (
            False,
            f"round10_unified_default_config_sha256 mismatch: got {bcfg.get('round10_unified_default_config_sha256')!r}",
        )
    if _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256):
        if str(bcfg.get("round11_unified_default_config_sha256") or "") != FROZEN_R11_DEFAULT_CONFIG_SHA256:
            return (
                False,
                f"round11_unified_default_config_sha256 mismatch: got {bcfg.get('round11_unified_default_config_sha256')!r}",
            )
    if str(bcfg.get("archival_r10_oci_tree_sha1") or "") != FROZEN_R10_OCI_TREE_SHA1:
        return (
            False,
            f"baseline_config_provenance.archival_r10_oci_tree_sha1 mismatch: got {bcfg.get('archival_r10_oci_tree_sha1')!r}",
        )
    if str(bcfg.get("archival_r9_oci_tree_sha1") or "") != FROZEN_R9_OCI_TREE_SHA1:
        return (
            False,
            f"baseline_config_provenance.archival_r9_oci_tree_sha1 mismatch: got {bcfg.get('archival_r9_oci_tree_sha1')!r}",
        )

    enc = prov.get("clinical_encoder_provenance")
    if not isinstance(enc, Mapping):
        return False, "missing clinical_encoder_provenance"
    raw_w = enc.get("weights_sha256")
    raw_tb = enc.get("tokenizer_bundle_sha256")
    raw_tj = enc.get("tokenizer_json_sha256")
    if not isinstance(raw_w, str) or raw_w.strip() != expected_encoder_weights_sha256.strip():
        return (
            False,
            f"encoder weights_sha256 mismatch: got {raw_w!r}, expected {expected_encoder_weights_sha256!r}",
        )
    if (
        not isinstance(raw_tb, str)
        or not _HEX64_RE.match(raw_tb.strip())
        or raw_tb.strip() != expected_encoder_tokenizer_bundle_sha256.strip()
    ):
        return (
            False,
            f"encoder tokenizer_bundle_sha256 mismatch: got {raw_tb!r}, expected {expected_encoder_tokenizer_bundle_sha256!r}",
        )
    if (
        not isinstance(raw_tj, str)
        or not _HEX64_RE.match(raw_tj.strip())
        or raw_tj.strip() != expected_encoder_tokenizer_json_sha256.strip()
    ):
        return (
            False,
            f"encoder tokenizer_json_sha256 mismatch: got {raw_tj!r}, expected {expected_encoder_tokenizer_json_sha256!r}",
        )

    if require_manifest:
        if not isinstance(expected_manifest_sha256, str) or not _HEX64_RE.match(
            expected_manifest_sha256.strip()
        ):
            return (
                False,
                f"invalid or unpinned expected_manifest_sha256={expected_manifest_sha256!r}",
            )
        raw_m = prov.get("adv_r11_sealed_manifest_sha256")
        if not isinstance(raw_m, str) or raw_m.strip() != expected_manifest_sha256.strip():
            return (
                False,
                f"adv_r11_sealed_manifest_sha256 mismatch: got {raw_m!r}, expected {expected_manifest_sha256!r}",
            )
        if expected_generator_sha256 is not None:
            if not isinstance(expected_generator_sha256, str) or not _HEX64_RE.match(
                expected_generator_sha256.strip()
            ):
                return (
                    False,
                    f"invalid or unpinned expected_generator_sha256={expected_generator_sha256!r}",
                )
            raw_g = prov.get("adv_r11_sealed_generator_sha256")
            if (
                not isinstance(raw_g, str)
                or raw_g.strip() != expected_generator_sha256.strip()
            ):
                return (
                    False,
                    f"adv_r11_sealed_generator_sha256 mismatch: got {raw_g!r}, expected {expected_generator_sha256!r}",
                )

    return True, "ok"


# ---------------------------------------------------------------------------
# Split-Agnostic Paired Numeric-Note Controls (via DGP helper)
# ---------------------------------------------------------------------------


def _law_has_numeric_ablations(lw: Any) -> bool:
    flag = getattr(lw, "has_numeric_ablations", None)
    if type(flag) is bool:
        return flag
    raise ValueError(
        f"Law {getattr(lw, 'law_id', '<unknown>')!r} missing strict boolean has_numeric_ablations attribute: {flag!r}"
    )


def apply_paired_numeric_control(
    study: FactualStudy,
    *,
    law_id: str,
    control_kind: str,
    draw_idx: int,
) -> FactualStudy:
    """Apply split-agnostic Round 11 Gate-5 numeric control via `apply_r11_numeric_control`."""
    if control_kind == "factual":
        return study
    if control_kind not in _CONTROL_KIND_TO_DGP_ARG:
        raise ValueError(f"Unknown control_kind={control_kind!r}")
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
        apply_r11_numeric_control,
    )

    dgp_ctrl = _CONTROL_KIND_TO_DGP_ARG[control_kind]
    return apply_r11_numeric_control(
        study,
        law_id=str(law_id),
        control_kind=dgp_ctrl,  # type: ignore[arg-type]
        draw_idx=int(draw_idx),
    )


# ---------------------------------------------------------------------------
# Per-Study `.npz` Persistence & Bit-Exact Strict v3 / Legacy v1 Round-Trip
# ---------------------------------------------------------------------------


def _prediction_bundle_sha256(pred_digest: str, extra_sha256: str) -> str:
    return _sha256_bytes(f"{pred_digest}|{extra_sha256}".encode("utf-8"))


def save_r11_prediction_npz(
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
    require_v3_strict: bool,
    allow_overwrite: bool = False,
) -> dict[str, Any]:
    """Persist full prediction arrays + exact pred.extra JSON and self-verify bit-exact digest round-trip."""
    predictions_dir.mkdir(parents=True, exist_ok=True)
    safe_name = (
        f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}__{study_id}__s{int(seed)}.npz"
    ).replace("/", "_")
    npz_path = predictions_dir / safe_name
    if npz_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"Refusing to overwrite pre-existing prediction artifact {npz_path}"
        )

    extra_raw = dict(pred.extra) if isinstance(pred.extra, Mapping) else {}
    digest_version = "v3" if require_v3_strict else "v1"

    if require_v3_strict:
        extra_str = json.dumps(extra_raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
        pred_digest = str(
            pred.digest(study_id, variant, version="v3", strict=True)
        )
    else:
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
        "strict_v3": bool(require_v3_strict),
        "prediction_digest": pred_digest,
        "extra_sha256": extra_sha,
        "bundle_sha256": bundle_sha,
        "abstained": bool(extra_raw.get("abstained", False)),
        "n_q": int(len(pred.cate)),
    }
    meta_str = json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False)

    tmp_path = predictions_dir / f".{safe_name}.tmp.{os.getpid()}.{time.time_ns()}.npz"
    try:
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
        with tmp_path.open("rb") as _fh_npz:
            os.fsync(_fh_npz.fileno())
        os.replace(tmp_path, npz_path)
    except BaseException:
        try:
            if tmp_path.exists():
                os.unlink(tmp_path)
                _fsync_directory(predictions_dir)
        except OSError:
            pass
        raise
    _fsync_directory(predictions_dir)

    # Mandatory immediate round-trip verification from disk!
    rt_pred, rt_meta, rt_extra_str = load_r11_prediction_npz(npz_path)
    rt_digest = str(
        rt_pred.digest(
            study_id,
            variant,
            version=digest_version,
            strict=bool(require_v3_strict),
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


def load_r11_prediction_npz(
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
        extra_obj = _strict_rfc8259_loads(extra_str, label=f"npz.extra_json {npz_path}")
        meta_obj = _strict_rfc8259_loads(meta_str, label=f"npz.meta_json {npz_path}")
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
    claim_id: str,
    claim_nonce: str,
    runtime_sec: float | None = None,
) -> dict[str, Any]:
    """Create one canonical emission-time cryptographic commitment entry (R9-02 + P2-01F)."""
    enc = provenance.get("clinical_encoder_provenance") or {}
    if not isinstance(claim_id, str) or not _HEX32_RE.match(claim_id):
        raise ValueError(f"Invalid 32-hex claim_id={claim_id!r} for emission commitment")
    if not isinstance(claim_nonce, str) or not _HEX32_RE.match(claim_nonce):
        raise ValueError(f"Invalid 32-hex claim_nonce={claim_nonce!r} for emission commitment")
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
        "claim_id": claim_id,
        "claim_nonce": claim_nonce,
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
        "manifest_sha256": str(provenance.get("adv_r11_sealed_manifest_sha256") or ""),
        "encoder_weights_sha256": str(enc.get("weights_sha256") or ""),
        "encoder_tokenizer_bundle_sha256": str(enc.get("tokenizer_bundle_sha256") or ""),
        "encoder_tokenizer_json_sha256": str(enc.get("tokenizer_json_sha256") or ""),
        "emitted_utc": _utc_now_iso(),
    }


def _validate_publication_bundle_doc(
    bundle_path: Path,
    *,
    expected_bundle: Mapping[str, Any],
    expected_bundle_sha256: str | None = None,
    stage_label: str | Path = "",
) -> None:
    """AUD10-M1E-P1-01: Strictly authenticate `publication_bundle.json` bytes, schema, and every field."""
    if bundle_path.is_symlink() or not bundle_path.is_file():
        raise RuntimeError(
            f"Refusing recovery cleanup at {stage_label}: invalid publication_bundle.json"
        )
    if expected_bundle_sha256 is not None and _sha256_file(bundle_path) != expected_bundle_sha256:
        raise RuntimeError(
            f"Refusing staging cleanup at {stage_label}: publication_bundle.json bytes mutated post-install"
        )
    try:
        raw_b = _strict_rfc8259_loads(
            bundle_path.read_text(encoding="utf-8"), label=f"publication_bundle {bundle_path}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Refusing recovery cleanup at {stage_label}: malformed publication_bundle.json ({exc})"
        ) from exc
    if not isinstance(raw_b, Mapping):
        raise RuntimeError(
            f"Refusing recovery cleanup at {stage_label}: malformed publication_bundle.json"
        )
    exp_keys = set(expected_bundle.keys()) | {"staged_utc"}
    if set(raw_b.keys()) != exp_keys:
        raise RuntimeError(
            f"Refusing recovery cleanup at {stage_label}: publication_bundle.json key mismatch"
        )
    parse_canonical_utc_timestamp(
        raw_b.get("staged_utc"), label=f"{Path(stage_label).name}.staged_utc"
    )
    for k_b, exp_v in expected_bundle.items():
        got_v = raw_b.get(k_b)
        if k_b in ("draw_idx", "seed"):
            if not _is_strict_int(got_v) or int(got_v) != int(exp_v):
                raise RuntimeError(
                    f"Refusing recovery cleanup at {stage_label}: contradicting publication_bundle.json field {k_b!r}"
                )
        elif k_b == "runtime_sec":
            if (
                got_v is None
                or isinstance(got_v, bool)
                or not isinstance(got_v, (int, float))
                or not math.isfinite(float(got_v))
                or not math.isclose(float(got_v), float(exp_v), rel_tol=1e-9, abs_tol=1e-9)
            ):
                raise RuntimeError(
                    f"Refusing recovery cleanup at {stage_label}: contradicting publication_bundle.json field {k_b!r}"
                )
        else:
            if got_v != exp_v:
                raise RuntimeError(
                    f"Refusing recovery cleanup at {stage_label}: contradicting publication_bundle.json field {k_b!r}"
                )


def _ordered_cleanup_committed_stage_dir(
    job_stage_dir: Path,
    *,
    payload_names: Sequence[str],
) -> None:
    """AUD10-M1E-P1-01 + AUD10-M1G-P1-01: Deterministic ordered per-job staging cleanup.

    Verifies EVERY entry name, file type, AND (when active cleanup expectations are bound)
    actual staged payload & `publication_bundle.json` SHA-256 bytes immediately BEFORE each unlink!
    Unlinks staged payload copies FIRST, unlinks `publication_bundle.json` LAST, then removes ONLY
    the empty per-job `job_stage_dir` via `os.rmdir` (NEVER removing the shared staging root!).
    """
    if not job_stage_dir.exists():
        return
    if job_stage_dir.is_symlink() or not job_stage_dir.is_dir():
        raise RuntimeError(f"Expected staging directory at {job_stage_dir}, found non-directory")
    allowed = set(payload_names) | {"publication_bundle.json"}
    unexpected = sorted(
        p.name
        for p in job_stage_dir.iterdir()
        if p.name not in allowed or p.is_symlink() or not p.is_file()
    )
    if unexpected:
        raise RuntimeError(
            f"Refusing staging cleanup at {job_stage_dir}: unexpected foreign entries {unexpected[:4]}"
        )
    exp_ctx = _ACTIVE_CLEANUP_EXPECTATIONS.get(job_stage_dir.resolve())
    exp_hashes: Mapping[str, str] | None = exp_ctx[0] if exp_ctx is not None else None
    exp_bundle: Mapping[str, Any] | None = exp_ctx[1] if exp_ctx is not None else None
    exp_bundle_sha: str | None = exp_ctx[2] if exp_ctx is not None else None

    # Pre-check EVERY present staged file BEFORE performing the first destructive unlink so any
    # post-install staging mutation fails closed with ALL conflicting staging files preserved!
    if exp_hashes is not None:
        for pname in payload_names:
            p = job_stage_dir / pname
            if p.exists():
                if p.is_symlink() or not p.is_file() or pname not in exp_hashes or _sha256_file(p) != exp_hashes[pname]:
                    raise RuntimeError(
                        f"Refusing staging cleanup at {job_stage_dir}: staged payload {pname!r} bytes mutated post-install"
                    )
    bundle_p = job_stage_dir / "publication_bundle.json"
    if bundle_p.exists() and (exp_bundle is not None or exp_bundle_sha is not None):
        if exp_bundle is not None:
            _validate_publication_bundle_doc(
                bundle_p,
                expected_bundle=exp_bundle,
                expected_bundle_sha256=exp_bundle_sha,
                stage_label=job_stage_dir,
            )
        elif exp_bundle_sha is not None and (
            bundle_p.is_symlink() or not bundle_p.is_file() or _sha256_file(bundle_p) != exp_bundle_sha
        ):
            raise RuntimeError(
                f"Refusing staging cleanup at {job_stage_dir}: publication_bundle.json bytes mutated post-install"
            )

    for pname in payload_names:
        p = job_stage_dir / pname
        if p.exists():
            if p.is_symlink() or not p.is_file():
                raise RuntimeError(f"Refusing staging cleanup at {job_stage_dir}: invalid entry {pname!r}")
            if exp_hashes is not None and (pname not in exp_hashes or _sha256_file(p) != exp_hashes[pname]):
                raise RuntimeError(
                    f"Refusing staging cleanup at {job_stage_dir}: staged payload {pname!r} bytes mutated before unlink"
                )
            os.unlink(p)
            _fsync_directory(job_stage_dir)
    if bundle_p.exists():
        if exp_bundle is not None:
            _validate_publication_bundle_doc(
                bundle_p,
                expected_bundle=exp_bundle,
                expected_bundle_sha256=exp_bundle_sha,
                stage_label=job_stage_dir,
            )
        elif exp_bundle_sha is not None and (
            bundle_p.is_symlink() or not bundle_p.is_file() or _sha256_file(bundle_p) != exp_bundle_sha
        ):
            raise RuntimeError(
                f"Refusing staging cleanup at {job_stage_dir}: publication_bundle.json bytes mutated before unlink"
            )
        os.unlink(bundle_p)
        _fsync_directory(job_stage_dir)
    os.rmdir(job_stage_dir)
    _fsync_directory(job_stage_dir.parent)


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON object key {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_json_constant(tok: str) -> Any:
    raise ValueError(f"Disallowed nonfinite JSON constant {tok!r}")


def _assert_all_json_numbers_finite(obj: Any) -> None:
    """Reject any nonfinite float (including numeric overflow literals such as `1e500` -> `inf`)."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Nonfinite floating-point value {obj!r} in JSON")
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _assert_all_json_numbers_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_json_numbers_finite(v)


class _IncompleteJsonObject:
    """Partial RFC-8259 JSON object parsed up to EOF before its closing `}`."""

    __slots__ = ("completed", "seen_keys", "incomplete_key", "incomplete_value", "incomplete_value_kind")

    def __init__(
        self,
        completed: dict[str, Any],
        seen_keys: set[str],
        incomplete_key: str | None = None,
        incomplete_value: Any = None,
        incomplete_value_kind: str | None = None,
    ) -> None:
        self.completed = completed
        self.seen_keys = seen_keys
        self.incomplete_key = incomplete_key
        self.incomplete_value = incomplete_value
        self.incomplete_value_kind = incomplete_value_kind


class _IncompleteJsonArray:
    """Partial RFC-8259 JSON array parsed up to EOF before its closing `]`."""

    __slots__ = ("completed", "has_incomplete_tail")

    def __init__(self, completed: list[Any], has_incomplete_tail: bool = False) -> None:
        self.completed = completed
        self.has_incomplete_tail = has_incomplete_tail


def _is_valid_incomplete_utf8_tail(tail: bytes) -> bool:
    """Return True iff `tail` (1..3 bytes) is a strictly valid proper prefix of one RFC-3629 UTF-8 codepoint."""
    n = len(tail)
    if n < 1 or n > 3:
        return False
    b0 = tail[0]
    if n == 1:
        return (0xC2 <= b0 <= 0xDF) or (0xE0 <= b0 <= 0xF4)
    b1 = tail[1]
    if n == 2:
        if b0 == 0xE0:
            return 0xA0 <= b1 <= 0xBF
        if (0xE1 <= b0 <= 0xEC) or (0xEE <= b0 <= 0xEF):
            return 0x80 <= b1 <= 0xBF
        if b0 == 0xED:
            return 0x80 <= b1 <= 0x9F
        if b0 == 0xF0:
            return 0x90 <= b1 <= 0xBF
        if 0xF1 <= b0 <= 0xF3:
            return 0x80 <= b1 <= 0xBF
        if b0 == 0xF4:
            return 0x80 <= b1 <= 0x8F
        return False
    b2 = tail[2]
    if not (0x80 <= b2 <= 0xBF):
        return False
    if b0 == 0xF0:
        return 0x90 <= b1 <= 0xBF
    if 0xF1 <= b0 <= 0xF3:
        return 0x80 <= b1 <= 0xBF
    if b0 == 0xF4:
        return 0x80 <= b1 <= 0x8F
    return False


_ASCII_DIGITS = "0123456789"


def _scan_json_string_prefix(s: str, i: int) -> tuple[str, str | None, int]:
    """Scan a JSON string starting at `s[i] == '"'`.
    Returns:
      - ("COMPLETE", decoded_str, next_idx)
      - ("TRUNCATED_BODY", None, len(s)) when interrupted at normal string-body position
      - ("TRUNCATED_ESC", None, len(s)) when interrupted right after `\\` or inside `\\uXXXX`
      - ("INVALID", None, i)
    """
    n = len(s)
    j = i + 1
    while j < n:
        ch = s[j]
        if ord(ch) < 0x20:
            return "INVALID", None, j
        if ch == "\\":
            if j + 1 >= n:
                return "TRUNCATED_ESC", None, n
            esc = s[j + 1]
            if esc in '"\\/bfnrt':
                j += 2
            elif esc == "u":
                hex_part = s[j + 2 : j + 6]
                if not all(c in "0123456789abcdefABCDEF" for c in hex_part):
                    return "INVALID", None, j
                if len(hex_part) < 4:
                    return "TRUNCATED_ESC", None, n
                j += 6
            else:
                return "INVALID", None, j
        elif ch == '"':
            try:
                decoded = json.loads(s[i : j + 1])
            except Exception:
                return "INVALID", None, i
            return "COMPLETE", str(decoded), j + 1
        else:
            j += 1
    return "TRUNCATED_BODY", None, n


def _scan_json_number_prefix(s: str, i: int) -> tuple[str, int | float | None, int]:
    """Scan an RFC-8259 JSON number starting at `s[i]`.
    Returns ("COMPLETE", val, next_idx), ("TRUNCATED", None, len(s)), or ("INVALID", None, i).
    """
    n = len(s)
    j = i
    if j < n and s[j] == "-":
        j += 1
        if j == n:
            return "TRUNCATED", None, n
    if j >= n:
        return "INVALID", None, i
    if s[j] == "0":
        j += 1
        if j < n and s[j] in _ASCII_DIGITS:
            return "INVALID", None, j
    elif s[j] in "123456789":
        while j < n and s[j] in _ASCII_DIGITS:
            j += 1
    else:
        return "INVALID", None, j

    if j < n and s[j] == ".":
        j += 1
        if j == n:
            return "TRUNCATED", None, n
        if s[j] not in _ASCII_DIGITS:
            return "INVALID", None, j
        while j < n and s[j] in _ASCII_DIGITS:
            j += 1

    if j < n and s[j] in "eE":
        j += 1
        if j == n:
            return "TRUNCATED", None, n
        if s[j] in "+-":
            j += 1
            if j == n:
                return "TRUNCATED", None, n
        if s[j] not in _ASCII_DIGITS:
            return "INVALID", None, j
        while j < n and s[j] in _ASCII_DIGITS:
            j += 1

    tok = s[i:j]
    # Check overflow immediately (even if truncated right at EOF, appending more digits stays infinite!)
    try:
        val = json.loads(tok)
    except Exception:
        return "INVALID", None, i
    if isinstance(val, float) and not math.isfinite(val):
        return "INVALID", None, i
    if j == n:
        return "TRUNCATED", None, n
    if s[j] not in " \t\r\n,}]":
        return "INVALID", None, j
    return "COMPLETE", val, j


def _validate_truncated_json_object_prefix(
    s: str, *, require_open_string_at_eof: bool = False
) -> tuple[bool, _IncompleteJsonObject | None]:
    """Verify `s` is a valid proper truncated RFC-8259 prefix of a JSON object (no duplicate keys,
    no NaN/Inf/overflow floats, no trailing bytes, no mid-stream syntax errors). Returns a full
    recursive `_IncompleteJsonObject` preserving ALL completed top-level & nested fields (including
    containers) plus any still-open nested container or value kind for exhaustive contradiction checks.
    """
    n = len(s)
    i = 0
    while i < n and s[i] in " \t\r\n":
        i += 1
    if i >= n or s[i] != "{":
        return False, None
    # Stack frames: [kind ("obj"|"arr"), substate, obj_keys_set_or_None, obj_cur_key_or_None, completed_container]
    stack: list[list[Any]] = [["obj", "KEY_OR_END", set(), None, {}]]
    i += 1
    ended_in_string_body = False
    eof_scalar_kind: str | None = None

    def _attach_closed(closed_val: Any) -> None:
        parent = stack[-1]
        if parent[0] == "obj":
            parent[4][str(parent[3])] = closed_val
            parent[3] = None
        else:
            parent[4].append(closed_val)

    while i < n:
        while i < n and s[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if not stack:
            # Non-whitespace trailing garbage after root JSON object closed!
            return False, None
        top = stack[-1]
        kind, state = top[0], top[1]

        if kind == "obj" and state in ("KEY_OR_END", "KEY_ONLY"):
            if state == "KEY_OR_END" and s[i] == "}":
                popped = stack.pop()
                if stack:
                    _attach_closed(popped[4])
                i += 1
                continue
            if s[i] != '"':
                return False, None
            status, kval, next_i = _scan_json_string_prefix(s, i)
            if status == "INVALID":
                return False, None
            if status in ("TRUNCATED_BODY", "TRUNCATED_ESC"):
                ended_in_string_body = status == "TRUNCATED_BODY"
                i = next_i
                break
            assert kval is not None
            if kval in top[2]:
                return False, None
            top[2].add(kval)
            top[3] = kval
            top[1] = "COLON"
            i = next_i
            continue

        if kind == "obj" and state == "COLON":
            if s[i] != ":":
                return False, None
            top[1] = "VALUE"
            i += 1
            continue

        if kind == "obj" and state == "COMMA_OR_END":
            if s[i] == ",":
                top[1] = "KEY_ONLY"
                i += 1
                continue
            if s[i] == "}":
                popped = stack.pop()
                if stack:
                    _attach_closed(popped[4])
                i += 1
                continue
            return False, None

        if kind == "arr" and state == "COMMA_OR_END":
            if s[i] == ",":
                top[1] = "VAL_ONLY"
                i += 1
                continue
            if s[i] == "]":
                popped = stack.pop()
                if stack:
                    _attach_closed(popped[4])
                i += 1
                continue
            return False, None

        # Expecting a JSON value (either obj VALUE or arr VAL_OR_END / VAL_ONLY)
        if kind == "arr" and state == "VAL_OR_END" and s[i] == "]":
            popped = stack.pop()
            if stack:
                _attach_closed(popped[4])
            i += 1
            continue

        ch = s[i]
        if ch == "{":
            if len(stack) >= 64:
                return False, None
            top[1] = "COMMA_OR_END"
            stack.append(["obj", "KEY_OR_END", set(), None, {}])
            i += 1
        elif ch == "[":
            if len(stack) >= 64:
                return False, None
            top[1] = "COMMA_OR_END"
            stack.append(["arr", "VAL_OR_END", None, None, []])
            i += 1
        elif ch == '"':
            status, sval, next_i = _scan_json_string_prefix(s, i)
            if status == "INVALID":
                return False, None
            if status in ("TRUNCATED_BODY", "TRUNCATED_ESC"):
                ended_in_string_body = status == "TRUNCATED_BODY"
                eof_scalar_kind = "str"
                i = next_i
                break
            if kind == "obj":
                top[4][str(top[3])] = sval
                top[3] = None
            else:
                top[4].append(sval)
            top[1] = "COMMA_OR_END"
            i = next_i
        elif ch in "-0123456789":
            status, nval, next_i = _scan_json_number_prefix(s, i)
            if status == "INVALID":
                return False, None
            if status == "TRUNCATED":
                eof_scalar_kind = "num"
                i = next_i
                break
            if kind == "obj":
                top[4][str(top[3])] = nval
                top[3] = None
            else:
                top[4].append(nval)
            top[1] = "COMMA_OR_END"
            i = next_i
        elif ch in "tfn":
            lit_map = {"t": ("true", True), "f": ("false", False), "n": ("null", None)}
            lit_str, lit_val = lit_map[ch]
            rem = s[i:]
            if len(rem) < len(lit_str):
                if lit_str.startswith(rem):
                    eof_scalar_kind = lit_str
                    i = n
                    break
                return False, None
            if not s.startswith(lit_str, i):
                return False, None
            end_lit = i + len(lit_str)
            if end_lit < n and s[end_lit] not in " \t\r\n,}]":
                return False, None
            if kind == "obj":
                top[4][str(top[3])] = lit_val
                top[3] = None
            else:
                top[4].append(lit_val)
            top[1] = "COMMA_OR_END"
            i = end_lit
        else:
            return False, None

    if not stack:
        return False, None
    if require_open_string_at_eof and not ended_in_string_body:
        return False, None

    child_inc: Any = None
    child_kind: str | None = eof_scalar_kind
    for idx_f in range(len(stack) - 1, -1, -1):
        f_kind, f_state, f_keys, f_cur_key, f_vals = stack[idx_f]
        if f_kind == "obj":
            inc_obj = _IncompleteJsonObject(
                completed=f_vals,
                seen_keys=set(f_keys),
                incomplete_key=(str(f_cur_key) if f_cur_key is not None else None),
                incomplete_value=(child_inc if f_cur_key is not None else None),
                incomplete_value_kind=(child_kind if f_cur_key is not None else None),
            )
            child_inc = inc_obj
            child_kind = "obj"
        else:
            inc_arr = _IncompleteJsonArray(
                completed=f_vals,
                has_incomplete_tail=bool(child_inc is not None or child_kind is not None or f_state == "VAL_ONLY"),
            )
            child_inc = inc_arr
            child_kind = "arr"
    assert isinstance(child_inc, _IncompleteJsonObject)
    return True, child_inc


def _verify_uncommitted_npz_entry(
    entry: Path,
    *,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    expected_study_id: str,
    expected_study_digest: str,
    is_temp: bool,
    stage_dir: Path,
) -> tuple[CausalPrediction, Mapping[str, Any], str, str] | None:
    """Authenticate an uncommitted staged `.npz` (or readable `.tmp.*.npz`) against exact job/study identity
    AND bit-exact recomputed prediction/extra/bundle digests."""
    if is_temp:
        try:
            with entry.open("rb") as _fh_head:
                raw_head = _fh_head.read(4)
            is_complete_zip = zipfile.is_zipfile(entry)
        except OSError as exc:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: cannot inspect {entry.name!r} ({exc})"
            ) from exc
        if not is_complete_zip:
            if len(raw_head) == 0 or b"PK\x03\x04".startswith(raw_head) or raw_head == b"PK\x03\x04":
                # Genuinely truncated partial write of an exact-study NPZ temp before ZIP finalization
                return None
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: non-NPZ content in prediction temp {entry.name!r}"
            )
    try:
        pred_npz, meta_npz, extra_str = load_r11_prediction_npz(entry)
    except (zipfile.BadZipFile, EOFError, zlib.error) as exc:
        if is_temp:
            # Genuinely truncated partial write of an exact-study NPZ temp inside ZIP stream
            return None
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: unreadable prediction entry {entry.name!r} ({exc})"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: invalid prediction entry {entry.name!r} ({exc})"
        ) from exc
    is_strict = variant in STRICT_V3_VARIANTS
    exp_dver = "v3" if is_strict else "v1"
    meta_sid = str(meta_npz.get("study_id") or "")
    ab_npz = bool(pred_npz.extra.get("abstained", False))
    try:
        fresh_pred_dig = str(
            pred_npz.digest(expected_study_id, variant, version=exp_dver, strict=is_strict)
        )
    except Exception as exc:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: prediction digest recomputation failed for {entry.name!r} ({exc})"
        ) from exc
    fresh_extra_sha = _sha256_bytes(extra_str.encode("utf-8"))
    fresh_bundle_sha = _prediction_bundle_sha256(fresh_pred_dig, fresh_extra_sha)
    if (
        meta_npz.get("suite") != SUITE_NAME
        or meta_npz.get("variant") != variant
        or meta_npz.get("law_id") != law_id
        or not _is_strict_int(meta_npz.get("draw_idx"))
        or int(meta_npz["draw_idx"]) != int(draw_idx)
        or meta_npz.get("control_kind") != control_kind
        or not _is_strict_int(meta_npz.get("seed"))
        or int(meta_npz["seed"]) != EXPECTED_SEED
        or meta_sid != expected_study_id
        or str(meta_npz.get("study_input_digest") or "") != expected_study_digest
        or meta_npz.get("digest_version") != exp_dver
        or type(meta_npz.get("abstained")) is not bool
        or meta_npz.get("abstained") is not ab_npz
        or not _is_strict_int(meta_npz.get("n_q"))
        or int(meta_npz["n_q"]) != len(pred_npz.cate)
        or len(pred_npz.mu0) != len(pred_npz.cate)
        or str(meta_npz.get("prediction_digest") or "") != fresh_pred_dig
        or str(meta_npz.get("extra_sha256") or "") != fresh_extra_sha
        or str(meta_npz.get("bundle_sha256") or "") != fresh_bundle_sha
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: foreign/wrong-study or tampered prediction entry {entry.name!r}"
        )
    return pred_npz, meta_npz, _sha256_file(entry), extra_str


_EXACT_COMMITMENT_KEYS: frozenset[str] = frozenset(
    {
        "schema_version", "suite", "claim_id", "claim_nonce", "variant", "law_id", "draw_idx",
        "control_kind", "study_id", "seed", "study_input_digest", "npz_file", "npz_file_sha256",
        "prediction_digest", "digest_version", "extra_sha256", "bundle_sha256", "abstained",
        "n_q", "runtime_sec", "git_head", "worktree_content_sha256", "manifest_sha256",
        "encoder_weights_sha256", "encoder_tokenizer_bundle_sha256",
        "encoder_tokenizer_json_sha256", "emitted_utc",
    }
)
_EXACT_PUBLICATION_BUNDLE_KEYS: frozenset[str] = frozenset(
    {
        "schema_version", "suite", "full_key", "job_key", "variant", "law_id", "draw_idx",
        "control_kind", "study_id", "seed", "study_input_digest", "claim_id", "claim_nonce",
        "git_head", "worktree_content_sha256", "manifest_sha256", "npz_file", "npz_file_sha256",
        "prefix_npz_file", "prefix_npz_file_sha256", "job_file_sha256", "commit_file_sha256",
        "prediction_digest", "extra_sha256", "bundle_sha256", "runtime_sec", "staged_utc",
    }
)
_EXACT_PREDICTION_ARTIFACT_KEYS: frozenset[str] = frozenset(
    {
        "npz_file", "npz_file_sha256", "prediction_digest", "digest_version", "extra_sha256",
        "bundle_sha256", "abstained", "n_q", "study_id", "variant", "law_id", "draw_idx",
        "control_kind", "seed", "study_input_digest",
    }
)


def _json_value_matches_kind(val: Any, kind: str) -> bool:
    if kind == "str":
        return isinstance(val, str)
    if kind == "obj":
        return isinstance(val, Mapping)
    if kind == "arr":
        return isinstance(val, list)
    if kind == "num":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if kind == "true":
        return val is True
    if kind == "false":
        return val is False
    if kind == "null":
        return val is None
    return False


def _partial_json_matches_complete(
    partial: Any,
    complete: Any,
    *,
    exclude_top_keys: frozenset[str] = frozenset(),
) -> bool:
    """Return True iff every completed field/key and incomplete container/value-kind in `partial`
    is strictly consistent with the complete JSON value `complete`."""
    if isinstance(partial, _IncompleteJsonObject):
        if not isinstance(complete, Mapping):
            return False
        for k, v in partial.completed.items():
            if k in exclude_top_keys:
                continue
            if k not in complete or not _strict_json_equal(v, complete[k]):
                return False
        for k in partial.seen_keys:
            if k in exclude_top_keys:
                continue
            if k not in complete:
                return False
        ik = partial.incomplete_key
        if ik is not None and ik not in exclude_top_keys:
            if ik not in complete:
                return False
            if partial.incomplete_value is not None:
                return _partial_json_matches_complete(partial.incomplete_value, complete[ik])
            if partial.incomplete_value_kind is not None:
                return _json_value_matches_kind(complete[ik], partial.incomplete_value_kind)
        return True
    if isinstance(partial, _IncompleteJsonArray):
        if not isinstance(complete, list):
            return False
        n_comp = len(partial.completed)
        if n_comp > len(complete):
            return False
        if partial.has_incomplete_tail and n_comp >= len(complete):
            return False
        for idx in range(n_comp):
            if not _strict_json_equal(partial.completed[idx], complete[idx]):
                return False
        return True
    return _strict_json_equal(partial, complete)


def _partial_json_pair_consistent(
    p1: Any,
    p2: Any,
    *,
    exclude_top_keys: frozenset[str] = frozenset(),
) -> bool:
    """Return True iff two partial JSON structures have ZERO affirmative contradictions on overlapping fields."""
    if isinstance(p1, _IncompleteJsonObject) and isinstance(p2, _IncompleteJsonObject):
        for k in p1.completed.keys() & p2.completed.keys():
            if k in exclude_top_keys:
                continue
            if not _strict_json_equal(p1.completed[k], p2.completed[k]):
                return False
        for src, dst in ((p1, p2), (p2, p1)):
            ik = src.incomplete_key
            if ik is not None and ik not in exclude_top_keys and ik in dst.completed:
                if src.incomplete_value is not None:
                    if not _partial_json_matches_complete(src.incomplete_value, dst.completed[ik]):
                        return False
                elif src.incomplete_value_kind is not None:
                    if not _json_value_matches_kind(dst.completed[ik], src.incomplete_value_kind):
                        return False
        if (
            p1.incomplete_key is not None
            and p1.incomplete_key == p2.incomplete_key
            and p1.incomplete_key not in exclude_top_keys
        ):
            if p1.incomplete_value is not None and p2.incomplete_value is not None:
                return _partial_json_pair_consistent(p1.incomplete_value, p2.incomplete_value)
            if p1.incomplete_value_kind is not None and p2.incomplete_value_kind is not None:
                return p1.incomplete_value_kind == p2.incomplete_value_kind
        return True
    if isinstance(p1, _IncompleteJsonArray) and isinstance(p2, _IncompleteJsonArray):
        for idx in range(min(len(p1.completed), len(p2.completed))):
            if not _strict_json_equal(p1.completed[idx], p2.completed[idx]):
                return False
        return True
    if isinstance(p1, (_IncompleteJsonObject, _IncompleteJsonArray)) and not isinstance(
        p2, (_IncompleteJsonObject, _IncompleteJsonArray)
    ):
        return _partial_json_matches_complete(p1, p2)
    if isinstance(p2, (_IncompleteJsonObject, _IncompleteJsonArray)) and not isinstance(
        p1, (_IncompleteJsonObject, _IncompleteJsonArray)
    ):
        return _partial_json_matches_complete(p2, p1)
    return _strict_json_equal(p1, p2)


def _check_partial_json_contradictions(
    partial_obj: _IncompleteJsonObject,
    *,
    json_role: str,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    study_id: str,
    expected_study_digest: str,
    allow_prefix: bool,
    prefix_study_id: str | None,
    expected_prefix_study_digest: str | None,
    full_exact_name: str,
    pref_exact_name: str | None,
    expected_claim_id: str,
    valid_run_nonces: set[str],
    expected_provenance: Mapping[str, Any],
    entry_name: str,
    stage_dir: Path,
) -> None:
    """AUD10-M1E-P1-01 (M1m): Exhaustively validate ALL completed top-level & nested fields (and
    deterministic wrong-type incomplete fields) inside a genuinely truncated JSON temporary."""
    from scripts.swarm import run_r11_dev_sweep as _dev_ck_p

    def _fail(msg: str) -> None:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: truncated JSON temp {entry_name!r} {msg}"
        )

    def _check_incomplete_kind(obj: _IncompleteJsonObject, kind_map: Mapping[str, tuple[str, ...]], ctx: str) -> None:
        ik = obj.incomplete_key
        ikind = obj.incomplete_value_kind
        if ik is not None and ikind is not None and ik in kind_map:
            if ikind not in kind_map[ik]:
                _fail(f"has incompatible JSON value type {ikind!r} for {ctx}{ik!r}")

    def _validate_prediction_artifact_obj(
        art_obj: Any,
        *,
        ctx: str,
        exp_ctrl: str,
        exp_sid_a: str,
        exp_sdig_a: str,
        exp_npz_a: str,
        exp_dver_a: str,
        exp_nq_a: int | None = None,
    ) -> dict[str, Any]:
        is_inc = isinstance(art_obj, _IncompleteJsonObject)
        if not is_inc and not isinstance(art_obj, Mapping):
            _fail(f"has non-object {ctx}")
        comp = art_obj.completed if is_inc else art_obj
        seen = art_obj.seen_keys if is_inc else set(art_obj.keys())
        if is_inc:
            extra_k = seen - _EXACT_PREDICTION_ARTIFACT_KEYS
            if extra_k:
                _fail(f"has unexpected key(s) {sorted(extra_k)!r} in {ctx}")
            _check_incomplete_kind(
                art_obj,
                {
                    "npz_file": ("str",),
                    "npz_file_sha256": ("str",),
                    "prediction_digest": ("str",),
                    "digest_version": ("str",),
                    "extra_sha256": ("str",),
                    "bundle_sha256": ("str",),
                    "abstained": ("true", "false"),
                    "n_q": ("num",),
                    "study_id": ("str",),
                    "variant": ("str",),
                    "law_id": ("str",),
                    "draw_idx": ("num",),
                    "control_kind": ("str",),
                    "seed": ("num",),
                    "study_input_digest": ("str",),
                },
                f"{ctx}.",
            )
        else:
            if seen != _EXACT_PREDICTION_ARTIFACT_KEYS:
                _fail(f"has incompatible key set in {ctx}")
        for ak, aev in (
            ("variant", variant),
            ("law_id", law_id),
            ("control_kind", exp_ctrl),
            ("study_id", exp_sid_a),
            ("study_input_digest", exp_sdig_a),
            ("npz_file", exp_npz_a),
            ("digest_version", exp_dver_a),
        ):
            if ak in comp and not _strict_json_equal(comp[ak], aev):
                _fail(f"contradicts {ctx}.{ak!r}")
        if "draw_idx" in comp and (not _is_strict_int(comp["draw_idx"]) or int(comp["draw_idx"]) != int(draw_idx)):
            _fail(f"contradicts {ctx}.'draw_idx'")
        if "seed" in comp and (not _is_strict_int(comp["seed"]) or int(comp["seed"]) != EXPECTED_SEED):
            _fail(f"contradicts {ctx}.'seed'")
        if "abstained" in comp and type(comp["abstained"]) is not bool:
            _fail(f"has non-boolean {ctx}.'abstained'")
        if "n_q" in comp:
            if not _is_strict_int(comp["n_q"]) or int(comp["n_q"]) < 1:
                _fail(f"has invalid {ctx}.'n_q'")
            if exp_nq_a is not None and int(comp["n_q"]) != int(exp_nq_a):
                _fail(f"contradicts {ctx}.'n_q'")
        for hk in ("npz_file_sha256", "prediction_digest", "extra_sha256", "bundle_sha256"):
            if hk in comp and (not isinstance(comp[hk], str) or not _HEX64_RE.match(comp[hk])):
                _fail(f"has invalid 64-hex {ctx}.{hk!r}")
        if (
            "prediction_digest" in comp
            and "extra_sha256" in comp
            and "bundle_sha256" in comp
            and comp["bundle_sha256"] != _prediction_bundle_sha256(comp["prediction_digest"], comp["extra_sha256"])
        ):
            _fail(f"has inconsistent bundle_sha256 in {ctx}")
        return dict(comp)

    comp = partial_obj.completed
    seen_top = partial_obj.seen_keys
    exp_job_key = f"{law_id}__d{int(draw_idx)}__{control_kind}"
    is_strict = variant in STRICT_V3_VARIANTS
    exp_dver = "v3" if is_strict else "v1"
    exp_head = str(expected_provenance["git_head"])
    exp_wt = str(expected_provenance["worktree_content_sha256"])
    exp_man = str(expected_provenance.get("adv_r11_sealed_manifest_sha256") or "")
    exp_oci_tree = str(expected_provenance.get("oci_tree_sha1") or "")
    enc_p = expected_provenance.get("clinical_encoder_provenance") or {}
    exp_enc_w = str(enc_p.get("weights_sha256") or "")
    exp_enc_tok_b = str(enc_p.get("tokenizer_bundle_sha256") or "")
    exp_enc_tok_j = str(enc_p.get("tokenizer_json_sha256") or "")

    if json_role == "commitment":
        extra_top = seen_top - _EXACT_COMMITMENT_KEYS
        if extra_top:
            _fail(f"has unexpected commitment key(s) {sorted(extra_top)!r}")
    elif json_role == "publication_bundle":
        extra_top = seen_top - _EXACT_PUBLICATION_BUNDLE_KEYS
        if extra_top:
            _fail(f"has unexpected marker key(s) {sorted(extra_top)!r}")

    top_kinds: dict[str, tuple[str, ...]] = {
        "suite": ("str",),
        "variant": ("str",),
        "law_id": ("str",),
        "draw_idx": ("num",),
        "control_kind": ("str",),
        "seed": ("num",),
        "study_id": ("str",),
        "study_input_digest": ("str",),
        "claim_id": ("str",),
        "claim_nonce": ("str",),
        "runtime_sec": ("num",),
        "job_key": ("str",),
        "full_key": ("str",),
        "npz_file": ("str",),
        "git_head": ("str",),
        "commit_sha": ("str",),
        "worktree_content_sha256": ("str",),
        "manifest_sha256": ("str",),
        "oci_tree_sha1": ("str",),
        "estimator_config_sha256": ("str",),
        "checkpoint_config_sha256": ("str",),
        "encoder_weights_sha256": ("str",),
        "encoder_tokenizer_bundle_sha256": ("str",),
        "encoder_tokenizer_json_sha256": ("str",),
        "schema_version": ("str",),
        "digest_version": ("str",),
        "npz_file_sha256": ("str",),
        "prediction_digest": ("str",),
        "extra_sha256": ("str",),
        "bundle_sha256": ("str",),
        "job_file_sha256": ("str",),
        "commit_file_sha256": ("str",),
        "emitted_utc": ("str",),
        "staged_utc": ("str",),
        "abstained": ("true", "false"),
        "n_q": ("num",),
        "prefix_npz_file": (("str",) if allow_prefix else ("null",)),
        "prefix_npz_file_sha256": (("str",) if allow_prefix else ("null",)),
    }
    if json_role == "job":
        top_kinds.update(
            {
                "status": ("str",),
                "error": ("null",),
                "traceback": ("null",),
                "has_ctx_notes": ("true", "false"),
                "overrides": ("obj",),
                "prediction_artifact": ("obj",),
                "validation": ("obj",),
                "decision": ("obj",),
                "oracle": ("obj",),
                "metrics": ("obj",),
                "arrays": ("obj",),
                "capture_shift_batch_indep": (("obj",) if allow_prefix else ("null",)),
            }
        )
    _check_incomplete_kind(partial_obj, top_kinds, "")

    exact_checks: dict[str, Any] = {
        "suite": SUITE_NAME,
        "variant": variant,
        "law_id": law_id,
        "control_kind": control_kind,
        "study_id": study_id,
        "study_input_digest": expected_study_digest,
        "claim_id": expected_claim_id,
        "job_key": exp_job_key,
        "full_key": f"{variant}__{exp_job_key}",
        "npz_file": full_exact_name,
        "prefix_npz_file": (pref_exact_name if allow_prefix else None),
        "git_head": exp_head,
        "commit_sha": exp_head,
        "worktree_content_sha256": exp_wt,
        "manifest_sha256": exp_man,
        "oci_tree_sha1": exp_oci_tree,
        "encoder_weights_sha256": exp_enc_w,
        "encoder_tokenizer_bundle_sha256": exp_enc_tok_b,
        "encoder_tokenizer_json_sha256": exp_enc_tok_j,
    }
    if json_role == "commitment":
        exact_checks["schema_version"] = EMISSION_COMMITMENT_SCHEMA_VERSION
        exact_checks["digest_version"] = exp_dver
    elif json_role == "publication_bundle":
        exact_checks["schema_version"] = JOB_PUBLICATION_BUNDLE_SCHEMA_VERSION
    elif json_role == "job":
        exact_checks["status"] = "ok"
        exact_checks["error"] = None
        exact_checks["traceback"] = None

    for fk, exp_v in exact_checks.items():
        if fk in comp and not _strict_json_equal(comp[fk], exp_v):
            _fail(f"contradicts {fk!r}")
    if "draw_idx" in comp and (not _is_strict_int(comp["draw_idx"]) or int(comp["draw_idx"]) != int(draw_idx)):
        _fail("contradicts 'draw_idx'")
    if "seed" in comp and (not _is_strict_int(comp["seed"]) or int(comp["seed"]) != EXPECTED_SEED):
        _fail("contradicts 'seed'")
    if "claim_nonce" in comp and (not isinstance(comp["claim_nonce"], str) or comp["claim_nonce"] not in valid_run_nonces):
        _fail("has unauthorized 'claim_nonce'")
    if "runtime_sec" in comp:
        rt_p = comp["runtime_sec"]
        if (
            rt_p is None
            or isinstance(rt_p, bool)
            or not isinstance(rt_p, (int, float))
            or not math.isfinite(float(rt_p))
            or float(rt_p) < 0.0
        ):
            _fail("has invalid 'runtime_sec'")

    if json_role == "job":
        if "metrics" in comp and not isinstance(comp["metrics"], Mapping):
            _fail("has non-object 'metrics'")
        if "arrays" in comp and not isinstance(comp["arrays"], Mapping):
            _fail("has non-object 'arrays'")
        if "has_ctx_notes" in comp and type(comp["has_ctx_notes"]) is not bool:
            _fail("has non-boolean 'has_ctx_notes'")
        if "overrides" in comp and not _strict_json_equal(comp["overrides"], {}):
            _fail("contradicts 'overrides'")
        if partial_obj.incomplete_key == "overrides" and isinstance(partial_obj.incomplete_value, _IncompleteJsonObject):
            if partial_obj.incomplete_value.seen_keys:
                _fail("has non-empty 'overrides'")
        if "estimator_config_sha256" in comp:
            ecfg = comp["estimator_config_sha256"]
            if not isinstance(ecfg, str) or not _HEX64_RE.match(ecfg):
                _fail("has invalid 'estimator_config_sha256'")
            if variant == "v35_base" and ecfg != FROZEN_V35_DEFAULT_CONFIG_SHA256:
                _fail("contradicts v35_base 'estimator_config_sha256'")
            if variant == "round9_unified" and ecfg != FROZEN_R9_DEFAULT_CONFIG_SHA256:
                _fail("contradicts round9_unified 'estimator_config_sha256'")
            if variant == "round10_unified" and ecfg != FROZEN_R10_DEFAULT_CONFIG_SHA256:
                _fail("contradicts round10_unified 'estimator_config_sha256'")
            if (
                variant == "round11_unified"
                and _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256)
                and ecfg != FROZEN_R11_DEFAULT_CONFIG_SHA256
            ):
                _fail("contradicts round11_unified 'estimator_config_sha256'")
        if "checkpoint_config_sha256" in comp:
            ckpt = comp["checkpoint_config_sha256"]
            if not isinstance(ckpt, str) or not _HEX64_RE.match(ckpt):
                _fail("has invalid 'checkpoint_config_sha256'")
            est_cfg_eff: str | None = None
            if variant == "v35_base":
                est_cfg_eff = FROZEN_V35_DEFAULT_CONFIG_SHA256
            elif variant == "round9_unified":
                est_cfg_eff = FROZEN_R9_DEFAULT_CONFIG_SHA256
            elif variant == "round10_unified":
                est_cfg_eff = FROZEN_R10_DEFAULT_CONFIG_SHA256
            elif variant == "round11_unified" and _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256):
                est_cfg_eff = FROZEN_R11_DEFAULT_CONFIG_SHA256
            elif isinstance(comp.get("estimator_config_sha256"), str) and _HEX64_RE.match(
                comp["estimator_config_sha256"]
            ):
                est_cfg_eff = str(comp["estimator_config_sha256"])
            if est_cfg_eff is not None:
                rebuilt_ckpt = _dev_ck_p._compute_checkpoint_config_sha256(
                    suite=SUITE_NAME,
                    variant=variant,
                    overrides={},
                    law_id=law_id,
                    draw_idx=int(draw_idx),
                    control_kind=control_kind,
                    seed=EXPECTED_SEED,
                    commit_sha=exp_head,
                    study_input_digest=expected_study_digest,
                    manifest_sha256=exp_man,
                    estimator_config_sha256=est_cfg_eff,
                    oci_tree_sha1=exp_oci_tree,
                    prefix_study_input_digest=(str(expected_prefix_study_digest) if allow_prefix else ""),
                )
                if ckpt != rebuilt_ckpt:
                    _fail("contradicts canonical 'checkpoint_config_sha256'")

        pa_comp: dict[str, Any] = {}
        pa_raw = (
            comp["prediction_artifact"]
            if "prediction_artifact" in comp
            else (partial_obj.incomplete_value if partial_obj.incomplete_key == "prediction_artifact" else None)
        )
        if "prediction_artifact" in comp or (
            partial_obj.incomplete_key == "prediction_artifact" and pa_raw is not None
        ):
            pa_comp = _validate_prediction_artifact_obj(
                pa_raw,
                ctx="prediction_artifact",
                exp_ctrl=control_kind,
                exp_sid_a=study_id,
                exp_sdig_a=expected_study_digest,
                exp_npz_a=full_exact_name,
                exp_dver_a=exp_dver,
            )

        val_raw = (
            comp["validation"]
            if "validation" in comp
            else (partial_obj.incomplete_value if partial_obj.incomplete_key == "validation" else None)
        )
        if "validation" in comp or (partial_obj.incomplete_key == "validation" and val_raw is not None):
            val_is_inc = isinstance(val_raw, _IncompleteJsonObject)
            if not val_is_inc and not isinstance(val_raw, Mapping):
                _fail("has non-object 'validation'")
            val_c = val_raw.completed if val_is_inc else val_raw
            if val_is_inc:
                val_kind_map: dict[str, tuple[str, ...]] = {
                    "validate_ok": (("true",) if is_strict else ("true", "false")),
                    "full_arg_validated": (("true",) if is_strict else ("true", "false")),
                    "strict_digest_ok": (("true",) if is_strict else ("true", "false", "null")),
                    "state": ("str",),
                    "digest_sha256": (("str",) if is_strict else ("str", "null")),
                }
                _check_incomplete_kind(val_raw, val_kind_map, "validation.")
            if is_strict:
                if not val_is_inc:
                    if (
                        val_c.get("validate_ok") is not True
                        or val_c.get("full_arg_validated") is not True
                        or val_c.get("strict_digest_ok") is not True
                        or val_c.get("state") not in ("S1", "S2", "S3")
                        or not isinstance(val_c.get("digest_sha256"), str)
                        or not _HEX64_RE.match(val_c["digest_sha256"])
                    ):
                        _fail("has incompatible completed 'validation' block")
                else:
                    if "validate_ok" in val_c and val_c["validate_ok"] is not True:
                        _fail("contradicts validation.'validate_ok'")
                    if "full_arg_validated" in val_c and val_c["full_arg_validated"] is not True:
                        _fail("contradicts validation.'full_arg_validated'")
                    if "strict_digest_ok" in val_c and val_c["strict_digest_ok"] is not True:
                        _fail("contradicts validation.'strict_digest_ok'")
                    if "state" in val_c and val_c["state"] not in ("S1", "S2", "S3"):
                        _fail("contradicts validation.'state'")
                    if "digest_sha256" in val_c and (
                        not isinstance(val_c["digest_sha256"], str)
                        or not _HEX64_RE.match(val_c["digest_sha256"])
                    ):
                        _fail("has invalid validation.'digest_sha256'")
            elif "digest_sha256" in val_c and val_c["digest_sha256"] is not None:
                if not isinstance(val_c["digest_sha256"], str) or not _HEX64_RE.match(val_c["digest_sha256"]):
                    _fail("has invalid validation.'digest_sha256'")
            if (
                "digest_sha256" in val_c
                and val_c["digest_sha256"] is not None
                and "prediction_digest" in pa_comp
                and val_c["digest_sha256"] != pa_comp["prediction_digest"]
            ):
                _fail("contradicts validation.'digest_sha256' vs prediction_artifact.'prediction_digest'")

        dec_raw = (
            comp["decision"]
            if "decision" in comp
            else (partial_obj.incomplete_value if partial_obj.incomplete_key == "decision" else None)
        )
        if "decision" in comp or (partial_obj.incomplete_key == "decision" and dec_raw is not None):
            dec_is_inc = isinstance(dec_raw, _IncompleteJsonObject)
            if not dec_is_inc and not isinstance(dec_raw, Mapping):
                _fail("has non-object 'decision'")
            dec_c = dec_raw.completed if dec_is_inc else dec_raw
            if dec_is_inc:
                _check_incomplete_kind(dec_raw, {"abstained": ("true", "false")}, "decision.")
            elif type(dec_c.get("abstained")) is not bool:
                _fail("has missing/non-boolean decision.'abstained'")
            if "abstained" in dec_c:
                if type(dec_c["abstained"]) is not bool:
                    _fail("has non-boolean decision.'abstained'")
                if "abstained" in pa_comp and dec_c["abstained"] is not pa_comp["abstained"]:
                    _fail("contradicts decision.'abstained' vs prediction_artifact.'abstained'")

        ora_raw = (
            comp["oracle"]
            if "oracle" in comp
            else (partial_obj.incomplete_value if partial_obj.incomplete_key == "oracle" else None)
        )
        if "oracle" in comp or (partial_obj.incomplete_key == "oracle" and ora_raw is not None):
            ora_is_inc = isinstance(ora_raw, _IncompleteJsonObject)
            if not ora_is_inc and not isinstance(ora_raw, Mapping):
                _fail("has non-object 'oracle'")
            ora_c = ora_raw.completed if ora_is_inc else ora_raw
            if "has_unseen_capture_shift" in ora_c:
                if (
                    not allow_prefix
                    and variant == "round11_unified"
                    and control_kind == "factual"
                    and bool(ora_c["has_unseen_capture_shift"])
                ):
                    _fail("contradicts oracle.'has_unseen_capture_shift' on non-prefix job")
                if allow_prefix and ora_c["has_unseen_capture_shift"] is not True:
                    _fail("contradicts oracle.'has_unseen_capture_shift' on prefix job")

        bi_raw = (
            comp["capture_shift_batch_indep"]
            if "capture_shift_batch_indep" in comp
            else (partial_obj.incomplete_value if partial_obj.incomplete_key == "capture_shift_batch_indep" else None)
        )
        if "capture_shift_batch_indep" in comp or (
            partial_obj.incomplete_key == "capture_shift_batch_indep" and bi_raw is not None
        ):
            if not allow_prefix:
                if bi_raw is not None:
                    _fail("has unexpected 'capture_shift_batch_indep' on non-prefix job")
            else:
                bi_is_inc = isinstance(bi_raw, _IncompleteJsonObject)
                if not bi_is_inc and not isinstance(bi_raw, Mapping):
                    _fail("has non-object 'capture_shift_batch_indep'")
                bi_c = bi_raw.completed if bi_is_inc else bi_raw
                if bi_is_inc:
                    _check_incomplete_kind(
                        bi_raw,
                        {
                            "full_study_input_digest": ("str",),
                            "prefix_study_input_digest": ("str",),
                            "k_prefix": ("num",),
                            "prefix_artifact": ("obj",),
                        },
                        "capture_shift_batch_indep.",
                    )
                if "full_study_input_digest" in bi_c and not _strict_json_equal(
                    bi_c["full_study_input_digest"], expected_study_digest
                ):
                    _fail("contradicts capture_shift_batch_indep.'full_study_input_digest'")
                if "prefix_study_input_digest" in bi_c and not _strict_json_equal(
                    bi_c["prefix_study_input_digest"], expected_prefix_study_digest
                ):
                    _fail("contradicts capture_shift_batch_indep.'prefix_study_input_digest'")
                exp_k_p: int | None = (
                    max(1, int(pa_comp["n_q"]) // 2) if "n_q" in pa_comp else None
                )
                if "k_prefix" in bi_c:
                    if not _is_strict_int(bi_c["k_prefix"]) or int(bi_c["k_prefix"]) < 1:
                        _fail("has invalid capture_shift_batch_indep.'k_prefix'")
                    if exp_k_p is not None and int(bi_c["k_prefix"]) != exp_k_p:
                        _fail("contradicts capture_shift_batch_indep.'k_prefix'")
                    exp_k_p = int(bi_c["k_prefix"])
                elif not bi_is_inc:
                    _fail("missing capture_shift_batch_indep.'k_prefix'")
                if not bi_is_inc:
                    if (
                        "full_study_input_digest" not in bi_c
                        or "prefix_study_input_digest" not in bi_c
                        or "prefix_artifact" not in bi_c
                    ):
                        _fail("has incomplete completed 'capture_shift_batch_indep' block")
                pa_p_raw = (
                    bi_c["prefix_artifact"]
                    if "prefix_artifact" in bi_c
                    else (bi_raw.incomplete_value if bi_is_inc and bi_raw.incomplete_key == "prefix_artifact" else None)
                )
                if "prefix_artifact" in bi_c or (
                    bi_is_inc and bi_raw.incomplete_key == "prefix_artifact" and pa_p_raw is not None
                ):
                    assert prefix_study_id is not None and expected_prefix_study_digest is not None and pref_exact_name is not None
                    _validate_prediction_artifact_obj(
                        pa_p_raw,
                        ctx="capture_shift_batch_indep.prefix_artifact",
                        exp_ctrl="capture_shift_prefix",
                        exp_sid_a=prefix_study_id,
                        exp_sdig_a=expected_prefix_study_digest,
                        exp_npz_a=pref_exact_name,
                        exp_dver_a="v3",
                        exp_nq_a=exp_k_p,
                    )

    elif json_role == "commitment":
        if "abstained" in comp and type(comp["abstained"]) is not bool:
            _fail("has non-boolean 'abstained'")
        if "n_q" in comp and (not _is_strict_int(comp["n_q"]) or int(comp["n_q"]) < 1):
            _fail("has invalid 'n_q'")
        for hk in ("npz_file_sha256", "prediction_digest", "extra_sha256", "bundle_sha256"):
            if hk in comp and (not isinstance(comp[hk], str) or not _HEX64_RE.match(comp[hk])):
                _fail(f"has invalid 64-hex {hk!r}")
        if (
            "prediction_digest" in comp
            and "extra_sha256" in comp
            and "bundle_sha256" in comp
            and comp["bundle_sha256"] != _prediction_bundle_sha256(comp["prediction_digest"], comp["extra_sha256"])
        ):
            _fail("has inconsistent 'bundle_sha256'")
        if "emitted_utc" in comp:
            try:
                parse_canonical_utc_timestamp(comp["emitted_utc"], label=f"{entry_name}.emitted_utc")
            except ValueError:
                _fail("has invalid 'emitted_utc'")

    elif json_role == "publication_bundle":
        for hk in (
            "npz_file_sha256",
            "job_file_sha256",
            "commit_file_sha256",
            "prediction_digest",
            "extra_sha256",
            "bundle_sha256",
        ):
            if hk in comp and (not isinstance(comp[hk], str) or not _HEX64_RE.match(comp[hk])):
                _fail(f"has invalid 64-hex {hk!r}")
        if (
            "prediction_digest" in comp
            and "extra_sha256" in comp
            and "bundle_sha256" in comp
            and comp["bundle_sha256"] != _prediction_bundle_sha256(comp["prediction_digest"], comp["extra_sha256"])
        ):
            _fail("has inconsistent 'bundle_sha256'")
        if "prefix_npz_file_sha256" in comp:
            psha = comp["prefix_npz_file_sha256"]
            if allow_prefix:
                if not isinstance(psha, str) or not _HEX64_RE.match(psha):
                    _fail("has invalid 'prefix_npz_file_sha256'")
            elif psha is not None:
                _fail("has unexpected 'prefix_npz_file_sha256' on non-prefix job")
        if "staged_utc" in comp:
            try:
                parse_canonical_utc_timestamp(comp["staged_utc"], label=f"{entry_name}.staged_utc")
            except ValueError:
                _fail("has invalid 'staged_utc'")


def _verify_uncommitted_json_entry(
    entry: Path,
    *,
    json_role: str,
    is_temp: bool,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    study_id: str,
    expected_study_digest: str,
    allow_prefix: bool,
    prefix_study_id: str | None,
    expected_prefix_study_digest: str | None,
    full_exact_name: str,
    pref_exact_name: str | None,
    expected_claim_id: str,
    valid_run_nonces: set[str],
    expected_provenance: Mapping[str, Any],
    stage_dir: Path,
) -> tuple[str, Any, str | None] | None:
    """AUD10-M1E-P1-01: Strictly authenticate a staged JSON file OR readable `.tmp.*` JSON temporary
    at 100% shared-validator parity with `verify_sealed_run`!

    Returns:
      - `None` ONLY for an empty 0-byte temp.
      - `("PARTIAL", partial_obj, None)` ONLY for a verified proper RFC-8259 truncated prefix of an
        unclosed JSON object (with exact RFC-3629 1..3-byte incomplete UTF-8 tail check, ZERO
        trailing garbage, ZERO mid-stream syntax errors, ZERO nonfinite floats, ZERO duplicate keys,
        and ZERO contradicting completed/incomplete top-level or nested fields), which then ALSO
        participates in cross-entry consistency validation against staged NPZs & sibling JSONs!
      - `("COMPLETE", jdoc, sha256)` for complete JSON documents passing full shared-validator parity.
    """
    from scripts.swarm import run_r11_dev_sweep as _dev_ck_u

    try:
        raw_bytes = entry.read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: cannot read {entry.name!r} ({exc})"
        ) from exc

    if len(raw_bytes) == 0:
        if is_temp:
            return None
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: empty finalized staged JSON {entry.name!r}"
        )

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as ude:
        tail_bytes = raw_bytes[ude.start :]
        if (
            is_temp
            and ude.end == len(raw_bytes)
            and _is_valid_incomplete_utf8_tail(tail_bytes)
        ):
            prefix_text = raw_bytes[: ude.start].decode("utf-8")
            ok_pref, partial_obj = _validate_truncated_json_object_prefix(
                prefix_text, require_open_string_at_eof=True
            )
            if ok_pref and partial_obj is not None:
                _check_partial_json_contradictions(
                    partial_obj,
                    json_role=json_role,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    study_id=study_id,
                    expected_study_digest=expected_study_digest,
                    allow_prefix=allow_prefix,
                    prefix_study_id=prefix_study_id,
                    expected_prefix_study_digest=expected_prefix_study_digest,
                    full_exact_name=full_exact_name,
                    pref_exact_name=pref_exact_name,
                    expected_claim_id=expected_claim_id,
                    valid_run_nonces=valid_run_nonces,
                    expected_provenance=expected_provenance,
                    entry_name=entry.name,
                    stage_dir=stage_dir,
                )
                return "PARTIAL", partial_obj, None
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: invalid UTF-8 in staged JSON {entry.name!r} ({ude})"
        ) from ude

    stripped = raw_text.lstrip(" \t\r\n")
    if not stripped.startswith("{"):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: non-object staged JSON {entry.name!r}"
        )

    decoder = json.JSONDecoder(
        parse_constant=_reject_nonfinite_json_constant,
        object_pairs_hook=_reject_duplicate_json_keys,
    )
    try:
        jdoc, end_idx = decoder.raw_decode(stripped)
    except json.JSONDecodeError as jde:
        if is_temp:
            ok_pref, partial_obj = _validate_truncated_json_object_prefix(stripped)
            if ok_pref and partial_obj is not None:
                _check_partial_json_contradictions(
                    partial_obj,
                    json_role=json_role,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    study_id=study_id,
                    expected_study_digest=expected_study_digest,
                    allow_prefix=allow_prefix,
                    prefix_study_id=prefix_study_id,
                    expected_prefix_study_digest=expected_prefix_study_digest,
                    full_exact_name=full_exact_name,
                    pref_exact_name=pref_exact_name,
                    expected_claim_id=expected_claim_id,
                    valid_run_nonces=valid_run_nonces,
                    expected_provenance=expected_provenance,
                    entry_name=entry.name,
                    stage_dir=stage_dir,
                )
                return "PARTIAL", partial_obj, None
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: malformed staged JSON {entry.name!r} ({jde})"
        ) from jde
    except ValueError as exc:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: invalid staged JSON {entry.name!r} ({exc})"
        ) from exc

    # Reject complete JSON object followed by ANY bytes outside RFC-8259 whitespace ` \t\r\n` (even on temps!)
    if stripped[end_idx:].strip(" \t\r\n") != "":
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: trailing content after JSON object in {entry.name!r}"
        )
    if not isinstance(jdoc, dict):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: non-object staged JSON {entry.name!r}"
        )
    try:
        _assert_all_json_numbers_finite(jdoc)
    except ValueError as exc:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: nonfinite float in staged JSON {entry.name!r} ({exc})"
        ) from exc

    # Common strict identity checks required on ALL staged JSON objects (job, commitment, publication_bundle)
    if (
        jdoc.get("suite") != SUITE_NAME
        or jdoc.get("variant") != variant
        or jdoc.get("law_id") != law_id
        or not _is_strict_int(jdoc.get("draw_idx"))
        or int(jdoc["draw_idx"]) != int(draw_idx)
        or jdoc.get("control_kind") != control_kind
        or not _is_strict_int(jdoc.get("seed"))
        or int(jdoc["seed"]) != EXPECTED_SEED
        or jdoc.get("study_id") != study_id
        or jdoc.get("study_input_digest") != expected_study_digest
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: wrong-study or wrong-job staged JSON {entry.name!r}"
        )

    cid_j = jdoc.get("claim_id")
    cn_j = jdoc.get("claim_nonce")
    if not isinstance(cid_j, str) or cid_j != expected_claim_id:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: wrong or missing claim_id in {entry.name!r}"
        )
    if not isinstance(cn_j, str) or cn_j not in valid_run_nonces:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: unauthorized claim_nonce in {entry.name!r}"
        )

    exp_job_key = f"{law_id}__d{int(draw_idx)}__{control_kind}"
    is_strict = variant in STRICT_V3_VARIANTS
    exp_dver = "v3" if is_strict else "v1"
    exp_head = str(expected_provenance["git_head"])
    exp_wt = str(expected_provenance["worktree_content_sha256"])
    exp_man = str(expected_provenance.get("adv_r11_sealed_manifest_sha256") or "")
    exp_oci_tree = str(expected_provenance.get("oci_tree_sha1") or "")
    enc_p = expected_provenance.get("clinical_encoder_provenance") or {}
    exp_enc_w = str(enc_p.get("weights_sha256") or "")
    exp_enc_tok_bundle = str(enc_p.get("tokenizer_bundle_sha256") or "")
    exp_enc_tok_json = str(enc_p.get("tokenizer_json_sha256") or "")

    rt_j = jdoc.get("runtime_sec")
    if (
        rt_j is None
        or isinstance(rt_j, bool)
        or not isinstance(rt_j, (int, float))
        or not math.isfinite(float(rt_j))
        or float(rt_j) < 0.0
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {stage_dir}: invalid runtime_sec in {entry.name!r}"
        )

    if json_role == "job":
        if (
            jdoc.get("status") != "ok"
            or jdoc.get("error") is not None
            or jdoc.get("traceback") is not None
            or jdoc.get("job_key") != exp_job_key
            or type(jdoc.get("has_ctx_notes")) is not bool
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible job status/header in {entry.name!r}"
            )
        # 100% parity with `_verify_sealed_run_impl` provenance & checkpoint-config authentication
        if (
            jdoc.get("commit_sha") != exp_head
            or jdoc.get("worktree_content_sha256") != exp_wt
            or jdoc.get("manifest_sha256") != exp_man
            or jdoc.get("oci_tree_sha1") != exp_oci_tree
            or jdoc.get("overrides") != {}
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: job provenance mismatch in {entry.name!r}"
            )
        if variant == "v35_base" and jdoc.get("estimator_config_sha256") != FROZEN_V35_DEFAULT_CONFIG_SHA256:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: v35_base estimator_config_sha256 mismatch in {entry.name!r}"
            )
        if variant == "round9_unified" and jdoc.get("estimator_config_sha256") != FROZEN_R9_DEFAULT_CONFIG_SHA256:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: round9_unified estimator_config_sha256 mismatch in {entry.name!r}"
            )
        if variant == "round10_unified" and jdoc.get("estimator_config_sha256") != FROZEN_R10_DEFAULT_CONFIG_SHA256:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: round10_unified estimator_config_sha256 mismatch in {entry.name!r}"
            )
        if (
            variant == "round11_unified"
            and _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256)
            and jdoc.get("estimator_config_sha256") != FROZEN_R11_DEFAULT_CONFIG_SHA256
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: round11_unified estimator_config_sha256 mismatch in {entry.name!r}"
            )
        pa = jdoc.get("prediction_artifact")
        if (
            not isinstance(pa, Mapping)
            or set(pa.keys()) != _EXACT_PREDICTION_ARTIFACT_KEYS
            or pa.get("variant") != variant
            or pa.get("law_id") != law_id
            or not _is_strict_int(pa.get("draw_idx"))
            or int(pa["draw_idx"]) != int(draw_idx)
            or pa.get("control_kind") != control_kind
            or not _is_strict_int(pa.get("seed"))
            or int(pa["seed"]) != EXPECTED_SEED
            or pa.get("study_id") != study_id
            or pa.get("study_input_digest") != expected_study_digest
            or pa.get("npz_file") != full_exact_name
            or pa.get("digest_version") != exp_dver
            or type(pa.get("abstained")) is not bool
            or not _is_strict_int(pa.get("n_q"))
            or int(pa["n_q"]) < 1
            or not isinstance(pa.get("npz_file_sha256"), str)
            or not _HEX64_RE.match(pa["npz_file_sha256"])
            or not isinstance(pa.get("prediction_digest"), str)
            or not _HEX64_RE.match(pa["prediction_digest"])
            or not isinstance(pa.get("extra_sha256"), str)
            or not _HEX64_RE.match(pa["extra_sha256"])
            or pa.get("bundle_sha256") != _prediction_bundle_sha256(pa["prediction_digest"], pa["extra_sha256"])
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible prediction_artifact in {entry.name!r}"
            )
        val_blk = jdoc.get("validation")
        if not isinstance(val_blk, Mapping):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: missing validation block in {entry.name!r}"
            )
        if is_strict:
            if (
                val_blk.get("validate_ok") is not True
                or val_blk.get("full_arg_validated") is not True
                or val_blk.get("strict_digest_ok") is not True
                or val_blk.get("state") not in ("S1", "S2", "S3")
                or val_blk.get("digest_sha256") != pa["prediction_digest"]
            ):
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible validation block in {entry.name!r}"
                )
        elif "digest_sha256" in val_blk and val_blk.get("digest_sha256") is not None:
            if val_blk.get("digest_sha256") != pa["prediction_digest"]:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: validation.digest_sha256 mismatch in {entry.name!r}"
                )
        dec_blk = jdoc.get("decision")
        if (
            not isinstance(dec_blk, Mapping)
            or type(dec_blk.get("abstained")) is not bool
            or dec_blk["abstained"] is not pa["abstained"]
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible decision block in {entry.name!r}"
            )
        bi = jdoc.get("capture_shift_batch_indep")
        if allow_prefix:
            exp_k_pref = max(1, int(pa["n_q"]) // 2)
            if not isinstance(bi, Mapping):
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: missing capture_shift_batch_indep in {entry.name!r}"
                )
            pa_p = bi.get("prefix_artifact")
            if (
                bi.get("full_study_input_digest") != expected_study_digest
                or bi.get("prefix_study_input_digest") != expected_prefix_study_digest
                or not _is_strict_int(bi.get("k_prefix"))
                or int(bi["k_prefix"]) != exp_k_pref
                or not isinstance(pa_p, Mapping)
                or set(pa_p.keys()) != _EXACT_PREDICTION_ARTIFACT_KEYS
                or pa_p.get("variant") != variant
                or pa_p.get("law_id") != law_id
                or not _is_strict_int(pa_p.get("draw_idx"))
                or int(pa_p["draw_idx"]) != int(draw_idx)
                or pa_p.get("control_kind") != "capture_shift_prefix"
                or not _is_strict_int(pa_p.get("seed"))
                or int(pa_p["seed"]) != EXPECTED_SEED
                or pa_p.get("study_id") != prefix_study_id
                or pa_p.get("study_input_digest") != expected_prefix_study_digest
                or pa_p.get("npz_file") != pref_exact_name
                or pa_p.get("digest_version") != "v3"
                or type(pa_p.get("abstained")) is not bool
                or not _is_strict_int(pa_p.get("n_q"))
                or int(pa_p["n_q"]) != exp_k_pref
                or not isinstance(pa_p.get("npz_file_sha256"), str)
                or not _HEX64_RE.match(pa_p["npz_file_sha256"])
                or not isinstance(pa_p.get("prediction_digest"), str)
                or not _HEX64_RE.match(pa_p["prediction_digest"])
                or not isinstance(pa_p.get("extra_sha256"), str)
                or not _HEX64_RE.match(pa_p["extra_sha256"])
                or pa_p.get("bundle_sha256") != _prediction_bundle_sha256(pa_p["prediction_digest"], pa_p["extra_sha256"])
            ):
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible prefix metadata in {entry.name!r}"
                )
        else:
            if bi is not None or bool((jdoc.get("oracle") or {}).get("has_unseen_capture_shift", False)):
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: unexpected prefix metadata in {entry.name!r}"
                )
        try:
            _dev_ck_u._verify_record_checkpoint_config_sha256(
                jdoc,
                label=f"staged_job[{entry.name}]",
                require_present=True,
                expect_prefix_digest=allow_prefix,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: invalid checkpoint_config_sha256 in {entry.name!r} ({exc})"
            ) from exc

    elif json_role == "commitment":
        if (
            set(jdoc.keys()) != _EXACT_COMMITMENT_KEYS
            or jdoc.get("schema_version") != EMISSION_COMMITMENT_SCHEMA_VERSION
            or jdoc.get("npz_file") != full_exact_name
            or jdoc.get("digest_version") != exp_dver
            or type(jdoc.get("abstained")) is not bool
            or not _is_strict_int(jdoc.get("n_q"))
            or int(jdoc["n_q"]) < 1
            or not isinstance(jdoc.get("npz_file_sha256"), str)
            or not _HEX64_RE.match(jdoc["npz_file_sha256"])
            or not isinstance(jdoc.get("prediction_digest"), str)
            or not _HEX64_RE.match(jdoc["prediction_digest"])
            or not isinstance(jdoc.get("extra_sha256"), str)
            or not _HEX64_RE.match(jdoc["extra_sha256"])
            or jdoc.get("bundle_sha256") != _prediction_bundle_sha256(jdoc["prediction_digest"], jdoc["extra_sha256"])
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible commitment metadata in {entry.name!r}"
            )
        for pk, pv in (
            ("git_head", exp_head),
            ("worktree_content_sha256", exp_wt),
            ("manifest_sha256", exp_man),
            ("encoder_weights_sha256", exp_enc_w),
            ("encoder_tokenizer_bundle_sha256", exp_enc_tok_bundle),
            ("encoder_tokenizer_json_sha256", exp_enc_tok_json),
        ):
            if str(jdoc.get(pk) or "") != pv:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: commitment provenance mismatch on {pk!r} in {entry.name!r}"
                )
        try:
            parse_canonical_utc_timestamp(jdoc.get("emitted_utc"), label=f"{entry.name}.emitted_utc")
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: invalid emitted_utc in {entry.name!r}"
            ) from exc

    elif json_role == "publication_bundle":
        if (
            set(jdoc.keys()) != _EXACT_PUBLICATION_BUNDLE_KEYS
            or jdoc.get("schema_version") != JOB_PUBLICATION_BUNDLE_SCHEMA_VERSION
            or jdoc.get("job_key") != exp_job_key
            or jdoc.get("full_key") != f"{variant}__{exp_job_key}"
            or jdoc.get("npz_file") != full_exact_name
            or not isinstance(jdoc.get("npz_file_sha256"), str)
            or not _HEX64_RE.match(jdoc["npz_file_sha256"])
            or not isinstance(jdoc.get("job_file_sha256"), str)
            or not _HEX64_RE.match(jdoc["job_file_sha256"])
            or not isinstance(jdoc.get("commit_file_sha256"), str)
            or not _HEX64_RE.match(jdoc["commit_file_sha256"])
            or not isinstance(jdoc.get("prediction_digest"), str)
            or not _HEX64_RE.match(jdoc["prediction_digest"])
            or not isinstance(jdoc.get("extra_sha256"), str)
            or not _HEX64_RE.match(jdoc["extra_sha256"])
            or jdoc.get("bundle_sha256") != _prediction_bundle_sha256(jdoc["prediction_digest"], jdoc["extra_sha256"])
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible marker temp metadata in {entry.name!r}"
            )
        if allow_prefix:
            p_sha = jdoc.get("prefix_npz_file_sha256")
            if (
                jdoc.get("prefix_npz_file") != pref_exact_name
                or not isinstance(p_sha, str)
                or not _HEX64_RE.match(p_sha)
            ):
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: incompatible prefix in marker temp {entry.name!r}"
                )
        else:
            if jdoc.get("prefix_npz_file") is not None or jdoc.get("prefix_npz_file_sha256") is not None:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {stage_dir}: unexpected prefix in marker temp {entry.name!r}"
                )
        if (
            jdoc.get("git_head") != exp_head
            or jdoc.get("worktree_content_sha256") != exp_wt
            or str(jdoc.get("manifest_sha256") or "") != exp_man
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: wrong provenance in marker temp {entry.name!r}"
            )
        try:
            parse_canonical_utc_timestamp(jdoc.get("staged_utc"), label=f"{entry.name}.staged_utc")
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {stage_dir}: invalid staged_utc in marker temp {entry.name!r}"
            ) from exc
    else:
        raise RuntimeError(f"Unknown staged JSON role {json_role!r}")

    return "COMPLETE", jdoc, _sha256_bytes(raw_bytes)


def _resolve_authorized_nonces_for_direct_publish(
    output_dir: Path,
    *,
    claim_id: str,
    claim_nonce: str,
    valid_run_nonces: Sequence[str] | set[str] | None,
    expected_provenance: Mapping[str, Any] | None = None,
) -> set[str]:
    """AUD10-M1E-P1-01 (M1m): Derive non-empty authenticated run-nonce set for direct publication uncommitted cleanup.

    When `valid_run_nonces` is omitted and an output-directory claim receipt exists, requires BOTH
    canonical claim-history validation (`_validate_known_run_nonces_for_claim`) AND authoritative
    external claim/ledger_head reconciliation (`_reconcile_external_progress_anchors`); refuses
    fail-closed on any inconsistent, corrupt, unanchored, or provenance-mismatched receipt!
    """
    if not isinstance(claim_id, str) or not _HEX32_RE.match(claim_id):
        raise ValueError(f"Invalid 32-hex claim_id={claim_id!r}")
    if not isinstance(claim_nonce, str) or not _HEX32_RE.match(claim_nonce):
        raise ValueError(f"Invalid 32-hex claim_nonce={claim_nonce!r}")
    if valid_run_nonces is not None:
        out: set[str] = set()
        for nc in valid_run_nonces:
            if not isinstance(nc, str) or not _HEX32_RE.match(nc):
                raise ValueError(f"Invalid 32-hex nonce in valid_run_nonces: {nc!r}")
            out.add(nc)
        if not out or claim_nonce not in out:
            raise ValueError(
                f"valid_run_nonces must be non-empty and include active claim_nonce={claim_nonce!r}"
            )
        return out

    output_dir_res = Path(output_dir).resolve()
    receipt_path = output_dir_res / ONE_SHOT_CLAIM_FILENAME
    if not receipt_path.exists() and not receipt_path.is_symlink():
        return {claim_nonce}
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup: invalid one-shot claim receipt at {receipt_path}"
        )

    def _load_strict_json_obj(p: Path, label: str) -> dict[str, Any]:
        try:
            raw_t = p.read_text(encoding="utf-8")
            obj = _strict_rfc8259_loads(raw_t, label=f"{label} {p}")
            _assert_all_json_numbers_finite(obj)
        except Exception as exc:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup: unreadable/corrupt {label} at {p} ({exc})"
            ) from exc
        if not isinstance(obj, dict):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup: non-object {label} at {p}"
            )
        return obj

    def _validate_claim_doc_history_and_prov(doc: Mapping[str, Any], label: str) -> list[str]:
        if (
            doc.get("schema_version") != ONE_SHOT_CLAIM_SCHEMA_VERSION
            or doc.get("suite") != SUITE_NAME
            or doc.get("status") not in ("in_progress", "interrupted")
            or doc.get("claim_id") != claim_id
            or str(doc.get("output_dir") or "") != str(output_dir_res)
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup: {label} metadata/claim_id/output_dir mismatch"
            )
        try:
            known = _validate_known_run_nonces_for_claim(doc)
            t_claimed = parse_canonical_utc_timestamp(doc.get("claimed_utc"), label=f"{label}.claimed_utc")
            _extract_progress_anchor(doc, label=label)
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup: {label} failed canonical claim-history validation ({exc})"
            ) from exc
        rec_cnt = doc.get("recovery_count")
        rec_hist = doc.get("recovery_history")
        if (
            not _is_strict_int(rec_cnt)
            or int(rec_cnt) < 0
            or not isinstance(rec_hist, list)
            or len(rec_hist) != int(rec_cnt)
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup: {label} recovery_count/recovery_history mismatch"
            )
        allowed_ev = {"explicit_interrupted", "prior_pid_dead", "host_rebooted"}
        for idx_r, rent in enumerate(rec_hist):
            if not isinstance(rent, Mapping):
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup: {label}.recovery_history[{idx_r}] must be mapping"
                )
            try:
                t_rec = parse_canonical_utc_timestamp(
                    rent.get("recovered_utc"), label=f"{label}.recovery_history[{idx_r}].recovered_utc"
                )
            except ValueError as exc:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup: invalid {label}.recovery_history[{idx_r}].recovered_utc ({exc})"
                ) from exc
            if t_rec < t_claimed:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup: {label}.recovery_history[{idx_r}].recovered_utc precedes claimed_utc"
                )
            if not _is_strict_int(rent.get("prior_pid")) or int(rent["prior_pid"]) <= 0:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup: invalid {label}.recovery_history[{idx_r}].prior_pid"
                )
            if rent.get("evidence") not in allowed_ev:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup: invalid {label}.recovery_history[{idx_r}].evidence"
                )
        if expected_provenance is not None:
            enc_p = expected_provenance.get("clinical_encoder_provenance") or {}
            for pk, pv in (
                ("git_head", str(expected_provenance.get("git_head") or "")),
                ("worktree_content_sha256", str(expected_provenance.get("worktree_content_sha256") or "")),
                ("manifest_sha256", str(expected_provenance.get("adv_r11_sealed_manifest_sha256") or "")),
                ("encoder_weights_sha256", str(enc_p.get("weights_sha256") or "")),
                ("encoder_tokenizer_bundle_sha256", str(enc_p.get("tokenizer_bundle_sha256") or "")),
                ("encoder_tokenizer_json_sha256", str(enc_p.get("tokenizer_json_sha256") or "")),
            ):
                if pv and str(doc.get(pk) or "") != pv:
                    raise RuntimeError(
                        f"Refusing uncommitted staging cleanup: {label} provenance mismatch on {pk!r}"
                    )
        return known

    rdoc = _load_strict_json_obj(receipt_path, "one-shot claim receipt")
    _validate_claim_doc_history_and_prov(rdoc, "one-shot claim receipt")

    claim_reg_raw = rdoc.get("claim_registry_path")
    ledger_head_raw = rdoc.get("ledger_head_path")
    if (
        not isinstance(claim_reg_raw, str)
        or not claim_reg_raw.strip()
        or not isinstance(ledger_head_raw, str)
        or not ledger_head_raw.strip()
    ):
        raise RuntimeError(
            "Refusing uncommitted staging cleanup: one-shot claim receipt missing external registry/ledger_head path"
        )
    claim_path = Path(claim_reg_raw)
    head_path = Path(ledger_head_raw)
    if (
        claim_path.name != f"{SUITE_NAME}.claim.json"
        or head_path.name != f"{SUITE_NAME}.ledger_head.json"
        or head_path.parent != claim_path.parent
        or _is_path_inside(claim_path, output_dir_res)
        or _is_path_inside(output_dir_res, claim_path.parent)
        or _is_path_inside(head_path, output_dir_res)
        or claim_path.is_symlink()
        or head_path.is_symlink()
        or not claim_path.is_file()
        or not head_path.is_file()
    ):
        raise RuntimeError(
            "Refusing uncommitted staging cleanup: one-shot claim receipt external claim/ledger_head path invalid or absent"
        )
    claim_doc = _load_strict_json_obj(claim_path, "external one-shot claim")
    head_doc = _load_strict_json_obj(head_path, "external ledger_head")
    _validate_claim_doc_history_and_prov(claim_doc, "external one-shot claim")
    if (
        str(claim_doc.get("claim_registry_path") or "") != str(claim_path)
        or str(claim_doc.get("ledger_head_path") or "") != str(head_path)
    ):
        raise RuntimeError(
            "Refusing uncommitted staging cleanup: external one-shot claim path self-binding mismatch"
        )
    try:
        _, effective_known, _, _ = _reconcile_external_progress_anchors(
            claim_doc=claim_doc,
            head_doc=head_doc,
            mirror_doc=rdoc,
            claim_id=claim_id,
            allow_pending_nonce_turnover=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup: claim receipt disagrees with authoritative external claim history ({exc})"
        ) from exc
    if not effective_known or claim_nonce not in effective_known or claim_nonce != effective_known[-1]:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup: active claim_nonce={claim_nonce!r} is not the authoritative current nonce"
        )
    return set(effective_known)


def _cleanup_uncommitted_stage_dir(
    job_stage_dir: Path,
    *,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    study_id: str | None = None,
    prefix_study_id: str | None = None,
    allow_prefix: bool | None = None,
    expected_study_digest: str | None = None,
    expected_prefix_study_digest: str | None = None,
    expected_claim_id: str | None = None,
    valid_run_nonces: set[str] | None = None,
    expected_provenance: Mapping[str, Any] | None = None,
) -> None:
    """AUD10-M1E-P1-01: Strictly study/claim/nonce/provenance-authenticated bounded cleanup of an
    uncommitted Phase-1 staging directory at 100% shared-validator parity with `verify_sealed_run`.

    Bounded non-recursive cleanup with ZERO wildcard study-name fallbacks. Fails closed immediately
    if ANY required independent ownership, authorized-nonce, or provenance metadata is absent.
    Validates EVERY entry (including readable JSON & NPZ temporaries!) and cross-entry cryptographic
    invariants read-only FIRST; preserves ALL files untouched on ANY contradiction or unknown entry.
    """
    from scripts.swarm import run_r11_dev_sweep as _dev_bi_u

    if not job_stage_dir.exists():
        return
    if job_stage_dir.is_symlink() or not job_stage_dir.is_dir():
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: expected directory"
        )
    # Fail closed immediately whenever independent study/prefix/claim/nonce/provenance ownership is absent!
    if (
        not isinstance(study_id, str)
        or not study_id.strip()
        or not isinstance(expected_study_digest, str)
        or not expected_study_digest.strip()
        or type(allow_prefix) is not bool
        or not isinstance(expected_claim_id, str)
        or not _HEX32_RE.match(expected_claim_id)
        or not isinstance(valid_run_nonces, (set, frozenset))
        or len(valid_run_nonces) == 0
        or not all(isinstance(nc, str) and bool(_HEX32_RE.match(nc)) for nc in valid_run_nonces)
        or not isinstance(expected_provenance, Mapping)
        or not expected_provenance.get("git_head")
        or not expected_provenance.get("worktree_content_sha256")
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: "
            f"insufficient independent study identity/digest/claim/nonce/provenance metadata to authenticate ownership"
        )
    if allow_prefix and (
        not isinstance(prefix_study_id, str)
        or not prefix_study_id.strip()
        or not isinstance(expected_prefix_study_digest, str)
        or not expected_prefix_study_digest.strip()
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: "
            f"insufficient independent prefix study identity/digest metadata to authenticate ownership"
        )

    eff_sid = study_id.strip()
    eff_sdig = expected_study_digest.strip()
    eff_allow_pref = bool(allow_prefix)
    eff_pref_sid = prefix_study_id.strip() if eff_allow_pref and isinstance(prefix_study_id, str) else None
    eff_pref_dig = (
        expected_prefix_study_digest.strip()
        if eff_allow_pref and isinstance(expected_prefix_study_digest, str)
        else None
    )
    eff_valid_nonces = set(valid_run_nonces)

    safe_base = f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}".replace("/", "_")
    pref_base = f"{variant}__{law_id}__d{int(draw_idx)}__capture_shift_prefix".replace("/", "_")
    json_tmp_re = re.compile(r"\A\.(?P<role>job|commitment|publication_bundle)\.json\.tmp\.\d+\.\d+\Z")

    full_exact_name = f"{safe_base}__{eff_sid}__s{EXPECTED_SEED}.npz".replace("/", "_")
    full_exact_tmp_re = re.compile(rf"\A\.{re.escape(full_exact_name)}\.tmp\.\d+\.\d+\.npz\Z")

    pref_exact_name = (
        f"{pref_base}__{eff_pref_sid}__s{EXPECTED_SEED}.npz".replace("/", "_")
        if (eff_allow_pref and eff_pref_sid is not None)
        else None
    )
    pref_exact_tmp_re = (
        re.compile(rf"\A\.{re.escape(pref_exact_name)}\.tmp\.\d+\.\d+\.npz\Z")
        if pref_exact_name is not None
        else None
    )

    to_unlink: list[Path] = []
    full_meta_sigs: set[tuple[str, str, int, bool, str, str, str, str]] = set()
    pref_meta_sigs: set[tuple[str, str, int, bool, str, str, str, str]] = set()
    full_pred_obj: CausalPrediction | None = None
    pref_pred_obj: CausalPrediction | None = None
    final_full_sha: str | None = None
    final_pref_sha: str | None = None
    final_job_sha: str | None = None
    final_commit_sha: str | None = None
    readable_jobs: list[dict[str, Any]] = []
    readable_commits: list[dict[str, Any]] = []
    readable_bundles: list[dict[str, Any]] = []
    partial_jobs: list[_IncompleteJsonObject] = []
    partial_commits: list[_IncompleteJsonObject] = []
    partial_bundles: list[_IncompleteJsonObject] = []
    seen_full_pred_digests: set[tuple[str, str, str]] = set()
    seen_pref_pred_digests: set[tuple[str, str, str, int]] = set()
    seen_full_pred_dig: set[str] = set()
    seen_full_extra_sha: set[str] = set()
    seen_full_bundle_sha: set[str] = set()
    seen_full_nq: set[int] = set()
    seen_full_abstained: set[bool] = set()
    seen_pref_pred_dig: set[str] = set()
    seen_pref_extra_sha: set[str] = set()
    seen_pref_bundle_sha: set[str] = set()
    seen_pref_nq: set[int] = set()
    seen_pref_abstained: set[bool] = set()
    seen_est_cfg_shas: set[str] = set()
    seen_ckpt_cfg_shas: set[str] = set()
    if variant == "v35_base":
        seen_est_cfg_shas.add(FROZEN_V35_DEFAULT_CONFIG_SHA256)
    elif variant == "round9_unified":
        seen_est_cfg_shas.add(FROZEN_R9_DEFAULT_CONFIG_SHA256)
    elif variant == "round10_unified":
        seen_est_cfg_shas.add(FROZEN_R10_DEFAULT_CONFIG_SHA256)
    elif variant == "round11_unified" and _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256):
        seen_est_cfg_shas.add(FROZEN_R11_DEFAULT_CONFIG_SHA256)
    seen_json_full_npz_shas: set[str] = set()
    seen_json_pref_npz_shas: set[str] = set()
    seen_bundle_job_shas: set[str] = set()
    seen_bundle_commit_shas: set[str] = set()
    seen_claim_pairs: set[tuple[str, str]] = set()
    seen_runtimes: list[float] = []

    def _record_partial_art_fields(art_raw: Any, *, is_prefix_art: bool) -> None:
        if isinstance(art_raw, _IncompleteJsonObject):
            ac = art_raw.completed
        elif isinstance(art_raw, Mapping):
            ac = art_raw
        else:
            return
        if is_prefix_art:
            if "prediction_digest" in ac:
                seen_pref_pred_dig.add(str(ac["prediction_digest"]))
            if "extra_sha256" in ac:
                seen_pref_extra_sha.add(str(ac["extra_sha256"]))
            if "bundle_sha256" in ac:
                seen_pref_bundle_sha.add(str(ac["bundle_sha256"]))
            if "n_q" in ac:
                seen_pref_nq.add(int(ac["n_q"]))
            if "abstained" in ac:
                seen_pref_abstained.add(bool(ac["abstained"]))
            if "npz_file_sha256" in ac:
                seen_json_pref_npz_shas.add(str(ac["npz_file_sha256"]))
        else:
            if "prediction_digest" in ac:
                seen_full_pred_dig.add(str(ac["prediction_digest"]))
            if "extra_sha256" in ac:
                seen_full_extra_sha.add(str(ac["extra_sha256"]))
            if "bundle_sha256" in ac:
                seen_full_bundle_sha.add(str(ac["bundle_sha256"]))
            if "n_q" in ac:
                seen_full_nq.add(int(ac["n_q"]))
            if "abstained" in ac:
                seen_full_abstained.add(bool(ac["abstained"]))
            if "npz_file_sha256" in ac:
                seen_json_full_npz_shas.add(str(ac["npz_file_sha256"]))

    for entry in sorted(job_stage_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: unexpected foreign entry {entry.name!r}"
            )
        nm = entry.name
        if nm == "publication_bundle.json":
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: unexpected foreign entry 'publication_bundle.json'"
            )

        # Finalized staged JSON (`job.json`, `commitment.json`) or JSON temp (`.job.json.tmp.*`, etc.)
        json_role: str | None = None
        json_is_temp = False
        if nm == "job.json":
            json_role = "job"
        elif nm == "commitment.json":
            json_role = "commitment"
        else:
            m_jt = json_tmp_re.match(nm)
            if m_jt is not None:
                json_role = str(m_jt.group("role"))
                json_is_temp = True

        if json_role is not None:
            j_res = _verify_uncommitted_json_entry(
                entry,
                json_role=json_role,
                is_temp=json_is_temp,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
                study_id=eff_sid,
                expected_study_digest=eff_sdig,
                allow_prefix=eff_allow_pref,
                prefix_study_id=eff_pref_sid,
                expected_prefix_study_digest=eff_pref_dig,
                full_exact_name=full_exact_name,
                pref_exact_name=pref_exact_name,
                expected_claim_id=expected_claim_id,
                valid_run_nonces=eff_valid_nonces,
                expected_provenance=expected_provenance,
                stage_dir=job_stage_dir,
            )
            if j_res is not None:
                j_kind, j_payload, jsha = j_res
                if j_kind == "COMPLETE":
                    jdoc = j_payload
                    assert jsha is not None
                    seen_claim_pairs.add((str(jdoc["claim_id"]), str(jdoc["claim_nonce"])))
                    seen_runtimes.append(float(jdoc["runtime_sec"]))
                    if json_role == "job":
                        readable_jobs.append(jdoc)
                        if not json_is_temp:
                            final_job_sha = jsha
                        seen_est_cfg_shas.add(str(jdoc["estimator_config_sha256"]))
                        seen_ckpt_cfg_shas.add(str(jdoc["checkpoint_config_sha256"]))
                        pa = jdoc["prediction_artifact"]
                        full_meta_sigs.add(
                            (
                                str(pa["study_id"]),
                                str(pa["study_input_digest"]),
                                int(pa["n_q"]),
                                bool(pa["abstained"]),
                                str(pa["digest_version"]),
                                str(pa["prediction_digest"]),
                                str(pa["extra_sha256"]),
                                str(pa["bundle_sha256"]),
                            )
                        )
                        seen_full_pred_digests.add(
                            (
                                str(pa["prediction_digest"]),
                                str(pa["extra_sha256"]),
                                str(pa["bundle_sha256"]),
                            )
                        )
                        seen_full_pred_dig.add(str(pa["prediction_digest"]))
                        seen_full_extra_sha.add(str(pa["extra_sha256"]))
                        seen_full_bundle_sha.add(str(pa["bundle_sha256"]))
                        seen_full_nq.add(int(pa["n_q"]))
                        seen_full_abstained.add(bool(pa["abstained"]))
                        seen_json_full_npz_shas.add(str(pa["npz_file_sha256"]))
                        if eff_allow_pref:
                            pa_p = jdoc["capture_shift_batch_indep"]["prefix_artifact"]
                            pref_meta_sigs.add(
                                (
                                    str(pa_p["study_id"]),
                                    str(pa_p["study_input_digest"]),
                                    int(pa_p["n_q"]),
                                    bool(pa_p["abstained"]),
                                    str(pa_p["digest_version"]),
                                    str(pa_p["prediction_digest"]),
                                    str(pa_p["extra_sha256"]),
                                    str(pa_p["bundle_sha256"]),
                                )
                            )
                            seen_pref_pred_digests.add(
                                (
                                    str(pa_p["prediction_digest"]),
                                    str(pa_p["extra_sha256"]),
                                    str(pa_p["bundle_sha256"]),
                                    int(pa_p["n_q"]),
                                )
                            )
                            seen_pref_pred_dig.add(str(pa_p["prediction_digest"]))
                            seen_pref_extra_sha.add(str(pa_p["extra_sha256"]))
                            seen_pref_bundle_sha.add(str(pa_p["bundle_sha256"]))
                            seen_pref_nq.add(int(pa_p["n_q"]))
                            seen_pref_abstained.add(bool(pa_p["abstained"]))
                            seen_json_pref_npz_shas.add(str(pa_p["npz_file_sha256"]))
                    elif json_role == "commitment":
                        readable_commits.append(jdoc)
                        if not json_is_temp:
                            final_commit_sha = jsha
                        full_meta_sigs.add(
                            (
                                str(jdoc["study_id"]),
                                str(jdoc["study_input_digest"]),
                                int(jdoc["n_q"]),
                                bool(jdoc["abstained"]),
                                str(jdoc["digest_version"]),
                                str(jdoc["prediction_digest"]),
                                str(jdoc["extra_sha256"]),
                                str(jdoc["bundle_sha256"]),
                            )
                        )
                        seen_full_pred_digests.add(
                            (
                                str(jdoc["prediction_digest"]),
                                str(jdoc["extra_sha256"]),
                                str(jdoc["bundle_sha256"]),
                            )
                        )
                        seen_full_pred_dig.add(str(jdoc["prediction_digest"]))
                        seen_full_extra_sha.add(str(jdoc["extra_sha256"]))
                        seen_full_bundle_sha.add(str(jdoc["bundle_sha256"]))
                        seen_full_nq.add(int(jdoc["n_q"]))
                        seen_full_abstained.add(bool(jdoc["abstained"]))
                        seen_json_full_npz_shas.add(str(jdoc["npz_file_sha256"]))
                    elif json_role == "publication_bundle":
                        readable_bundles.append(jdoc)
                        seen_full_pred_digests.add(
                            (
                                str(jdoc["prediction_digest"]),
                                str(jdoc["extra_sha256"]),
                                str(jdoc["bundle_sha256"]),
                            )
                        )
                        seen_full_pred_dig.add(str(jdoc["prediction_digest"]))
                        seen_full_extra_sha.add(str(jdoc["extra_sha256"]))
                        seen_full_bundle_sha.add(str(jdoc["bundle_sha256"]))
                        seen_json_full_npz_shas.add(str(jdoc["npz_file_sha256"]))
                        if eff_allow_pref and jdoc.get("prefix_npz_file_sha256"):
                            seen_json_pref_npz_shas.add(str(jdoc["prefix_npz_file_sha256"]))
                        seen_bundle_job_shas.add(str(jdoc["job_file_sha256"]))
                        seen_bundle_commit_shas.add(str(jdoc["commit_file_sha256"]))
                elif j_kind == "PARTIAL":
                    pobj = j_payload
                    assert isinstance(pobj, _IncompleteJsonObject)
                    pc = pobj.completed
                    if "claim_nonce" in pc:
                        seen_claim_pairs.add((expected_claim_id, str(pc["claim_nonce"])))
                    if "runtime_sec" in pc:
                        seen_runtimes.append(float(pc["runtime_sec"]))
                    if json_role == "job":
                        partial_jobs.append(pobj)
                        if "estimator_config_sha256" in pc:
                            seen_est_cfg_shas.add(str(pc["estimator_config_sha256"]))
                        if "checkpoint_config_sha256" in pc:
                            seen_ckpt_cfg_shas.add(str(pc["checkpoint_config_sha256"]))
                        pa_p0 = (
                            pc["prediction_artifact"]
                            if "prediction_artifact" in pc
                            else (pobj.incomplete_value if pobj.incomplete_key == "prediction_artifact" else None)
                        )
                        if pa_p0 is not None:
                            _record_partial_art_fields(pa_p0, is_prefix_art=False)
                        val_p0 = (
                            pc["validation"]
                            if "validation" in pc
                            else (pobj.incomplete_value if pobj.incomplete_key == "validation" else None)
                        )
                        val_p0_c = val_p0.completed if isinstance(val_p0, _IncompleteJsonObject) else (val_p0 if isinstance(val_p0, Mapping) else {})
                        if "digest_sha256" in val_p0_c and val_p0_c["digest_sha256"] is not None:
                            seen_full_pred_dig.add(str(val_p0_c["digest_sha256"]))
                        dec_p0 = (
                            pc["decision"]
                            if "decision" in pc
                            else (pobj.incomplete_value if pobj.incomplete_key == "decision" else None)
                        )
                        dec_p0_c = dec_p0.completed if isinstance(dec_p0, _IncompleteJsonObject) else (dec_p0 if isinstance(dec_p0, Mapping) else {})
                        if "abstained" in dec_p0_c:
                            seen_full_abstained.add(bool(dec_p0_c["abstained"]))
                        if eff_allow_pref:
                            bi_p0 = (
                                pc["capture_shift_batch_indep"]
                                if "capture_shift_batch_indep" in pc
                                else (pobj.incomplete_value if pobj.incomplete_key == "capture_shift_batch_indep" else None)
                            )
                            if bi_p0 is not None:
                                bi_p0_c = bi_p0.completed if isinstance(bi_p0, _IncompleteJsonObject) else (bi_p0 if isinstance(bi_p0, Mapping) else {})
                                if "k_prefix" in bi_p0_c:
                                    seen_pref_nq.add(int(bi_p0_c["k_prefix"]))
                                pa_pref0 = (
                                    bi_p0_c["prefix_artifact"]
                                    if "prefix_artifact" in bi_p0_c
                                    else (
                                        bi_p0.incomplete_value
                                        if isinstance(bi_p0, _IncompleteJsonObject) and bi_p0.incomplete_key == "prefix_artifact"
                                        else None
                                    )
                                )
                                if pa_pref0 is not None:
                                    _record_partial_art_fields(pa_pref0, is_prefix_art=True)
                    elif json_role == "commitment":
                        partial_commits.append(pobj)
                        _record_partial_art_fields(pobj, is_prefix_art=False)
                    elif json_role == "publication_bundle":
                        partial_bundles.append(pobj)
                        if "prediction_digest" in pc:
                            seen_full_pred_dig.add(str(pc["prediction_digest"]))
                        if "extra_sha256" in pc:
                            seen_full_extra_sha.add(str(pc["extra_sha256"]))
                        if "bundle_sha256" in pc:
                            seen_full_bundle_sha.add(str(pc["bundle_sha256"]))
                        if "npz_file_sha256" in pc:
                            seen_json_full_npz_shas.add(str(pc["npz_file_sha256"]))
                        if eff_allow_pref and pc.get("prefix_npz_file_sha256"):
                            seen_json_pref_npz_shas.add(str(pc["prefix_npz_file_sha256"]))
                        if "job_file_sha256" in pc:
                            seen_bundle_job_shas.add(str(pc["job_file_sha256"]))
                        if "commit_file_sha256" in pc:
                            seen_bundle_commit_shas.add(str(pc["commit_file_sha256"]))
            to_unlink.append(entry)
            continue

        # Exact full prediction NPZ (or its exact atomic temp)
        if nm == full_exact_name or full_exact_tmp_re.match(nm):
            is_t = nm != full_exact_name
            f_res = _verify_uncommitted_npz_entry(
                entry,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
                expected_study_id=eff_sid,
                expected_study_digest=eff_sdig,
                is_temp=is_t,
                stage_dir=job_stage_dir,
            )
            if f_res is not None:
                pred_f, meta_f, fsha, _ = f_res
                full_meta_sigs.add(
                    (
                        str(meta_f["study_id"]),
                        str(meta_f["study_input_digest"]),
                        int(meta_f["n_q"]),
                        bool(meta_f["abstained"]),
                        str(meta_f["digest_version"]),
                        str(meta_f["prediction_digest"]),
                        str(meta_f["extra_sha256"]),
                        str(meta_f["bundle_sha256"]),
                    )
                )
                seen_full_pred_digests.add(
                    (
                        str(meta_f["prediction_digest"]),
                        str(meta_f["extra_sha256"]),
                        str(meta_f["bundle_sha256"]),
                    )
                )
                seen_full_pred_dig.add(str(meta_f["prediction_digest"]))
                seen_full_extra_sha.add(str(meta_f["extra_sha256"]))
                seen_full_bundle_sha.add(str(meta_f["bundle_sha256"]))
                seen_full_nq.add(int(meta_f["n_q"]))
                seen_full_abstained.add(bool(meta_f["abstained"]))
                if full_pred_obj is None or not is_t:
                    full_pred_obj = pred_f
                if not is_t:
                    final_full_sha = fsha
            to_unlink.append(entry)
            continue

        # Exact capture-shift prefix prediction NPZ (or its exact atomic temp), ONLY when allow_prefix=True
        if (
            eff_allow_pref
            and pref_exact_name is not None
            and pref_exact_tmp_re is not None
            and eff_pref_sid is not None
            and eff_pref_dig is not None
            and (nm == pref_exact_name or pref_exact_tmp_re.match(nm))
        ):
            is_tp = nm != pref_exact_name
            p_res = _verify_uncommitted_npz_entry(
                entry,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind="capture_shift_prefix",
                expected_study_id=eff_pref_sid,
                expected_study_digest=eff_pref_dig,
                is_temp=is_tp,
                stage_dir=job_stage_dir,
            )
            if p_res is not None:
                pred_p, meta_p, psha, _ = p_res
                pref_meta_sigs.add(
                    (
                        str(meta_p["study_id"]),
                        str(meta_p["study_input_digest"]),
                        int(meta_p["n_q"]),
                        bool(meta_p["abstained"]),
                        str(meta_p["digest_version"]),
                        str(meta_p["prediction_digest"]),
                        str(meta_p["extra_sha256"]),
                        str(meta_p["bundle_sha256"]),
                    )
                )
                seen_pref_pred_digests.add(
                    (
                        str(meta_p["prediction_digest"]),
                        str(meta_p["extra_sha256"]),
                        str(meta_p["bundle_sha256"]),
                        int(meta_p["n_q"]),
                    )
                )
                seen_pref_pred_dig.add(str(meta_p["prediction_digest"]))
                seen_pref_extra_sha.add(str(meta_p["extra_sha256"]))
                seen_pref_bundle_sha.add(str(meta_p["bundle_sha256"]))
                seen_pref_nq.add(int(meta_p["n_q"]))
                seen_pref_abstained.add(bool(meta_p["abstained"]))
                if pref_pred_obj is None or not is_tp:
                    pref_pred_obj = pred_p
                if not is_tp:
                    final_pref_sha = psha
            to_unlink.append(entry)
            continue

        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: unexpected foreign entry {nm!r}"
        )

    # Cross-entry cryptographic consistency invariants (read-only BEFORE any unlink!)
    if len(readable_jobs) > 1:
        ref_j = readable_jobs[0]
        if any(not _strict_json_equal(ref_j, other_j) for other_j in readable_jobs[1:]):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: contradictory readable staged job documents"
            )
    if readable_jobs and partial_jobs:
        ref_j = readable_jobs[0]
        if any(not _partial_json_matches_complete(pj, ref_j) for pj in partial_jobs):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job temporary contradicts staged job document"
            )
    if len(partial_jobs) > 1:
        for i_pj in range(len(partial_jobs)):
            for j_pj in range(i_pj + 1, len(partial_jobs)):
                if not _partial_json_pair_consistent(partial_jobs[i_pj], partial_jobs[j_pj]):
                    raise RuntimeError(
                        f"Refusing uncommitted staging cleanup at {job_stage_dir}: contradictory truncated job temporaries"
                    )
    if len(readable_commits) > 1:
        ref_c = readable_commits[0]
        if any(
            not _strict_json_equal(
                {k: v for k, v in ref_c.items() if k != "emitted_utc"},
                {k: v for k, v in other_c.items() if k != "emitted_utc"},
            )
            for other_c in readable_commits[1:]
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: contradictory readable staged commitment documents"
            )
    if readable_commits and partial_commits:
        ref_c = readable_commits[0]
        if any(
            not _partial_json_matches_complete(pc, ref_c, exclude_top_keys=frozenset({"emitted_utc"}))
            for pc in partial_commits
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated commitment temporary contradicts staged commitment document"
            )
    if len(partial_commits) > 1:
        for i_pc in range(len(partial_commits)):
            for j_pc in range(i_pc + 1, len(partial_commits)):
                if not _partial_json_pair_consistent(
                    partial_commits[i_pc],
                    partial_commits[j_pc],
                    exclude_top_keys=frozenset({"emitted_utc"}),
                ):
                    raise RuntimeError(
                        f"Refusing uncommitted staging cleanup at {job_stage_dir}: contradictory truncated commitment temporaries"
                    )
    if len(readable_bundles) > 1:
        ref_b = readable_bundles[0]
        if any(
            not _strict_json_equal(
                {k: v for k, v in ref_b.items() if k != "staged_utc"},
                {k: v for k, v in other_b.items() if k != "staged_utc"},
            )
            for other_b in readable_bundles[1:]
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: contradictory readable staged marker temporaries"
            )
    if readable_bundles and partial_bundles:
        ref_b = readable_bundles[0]
        if any(
            not _partial_json_matches_complete(pb, ref_b, exclude_top_keys=frozenset({"staged_utc"}))
            for pb in partial_bundles
        ):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated marker temporary contradicts staged marker document"
            )
    if len(partial_bundles) > 1:
        for i_pb in range(len(partial_bundles)):
            for j_pb in range(i_pb + 1, len(partial_bundles)):
                if not _partial_json_pair_consistent(
                    partial_bundles[i_pb],
                    partial_bundles[j_pb],
                    exclude_top_keys=frozenset({"staged_utc"}),
                ):
                    raise RuntimeError(
                        f"Refusing uncommitted staging cleanup at {job_stage_dir}: contradictory truncated marker temporaries"
                    )
    if len(full_meta_sigs) > 1 or len(pref_meta_sigs) > 1:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: conflicting readable predictions for the same role"
        )
    if (
        len(seen_full_pred_digests) > 1
        or len(seen_pref_pred_digests) > 1
        or len(seen_full_pred_dig) > 1
        or len(seen_full_extra_sha) > 1
        or len(seen_full_bundle_sha) > 1
        or len(seen_full_nq) > 1
        or len(seen_full_abstained) > 1
        or len(seen_pref_pred_dig) > 1
        or len(seen_pref_extra_sha) > 1
        or len(seen_pref_bundle_sha) > 1
        or len(seen_pref_nq) > 1
        or len(seen_pref_abstained) > 1
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: conflicting prediction digests/metadata across staged entries"
        )
    if len(seen_est_cfg_shas) > 1 or len(seen_ckpt_cfg_shas) > 1:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: conflicting estimator/checkpoint config commitments across staged entries"
        )
    if seen_est_cfg_shas and seen_ckpt_cfg_shas:
        est_cfg_cross = next(iter(seen_est_cfg_shas))
        rebuilt_cross_ckpt = _dev_bi_u._compute_checkpoint_config_sha256(
            suite=SUITE_NAME,
            variant=variant,
            overrides={},
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind=control_kind,
            seed=EXPECTED_SEED,
            commit_sha=str(expected_provenance["git_head"]),
            study_input_digest=eff_sdig,
            manifest_sha256=str(expected_provenance.get("adv_r11_sealed_manifest_sha256") or ""),
            estimator_config_sha256=est_cfg_cross,
            oci_tree_sha1=str(expected_provenance.get("oci_tree_sha1") or ""),
            prefix_study_input_digest=(str(eff_pref_dig) if eff_allow_pref and eff_pref_dig else ""),
        )
        if seen_ckpt_cfg_shas != {rebuilt_cross_ckpt}:
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: checkpoint_config_sha256 contradicts canonical reconstruction"
            )
    if len(seen_claim_pairs) > 1:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: conflicting claim_id/claim_nonce across staged JSON entries"
        )
    if len(seen_runtimes) > 1:
        rt0 = seen_runtimes[0]
        if any(not math.isclose(rt0, rtx, rel_tol=1e-9, abs_tol=1e-9) for rtx in seen_runtimes[1:]):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: conflicting runtime_sec across staged JSON entries"
            )
    if len(seen_json_full_npz_shas) > 1 or (
        final_full_sha is not None and seen_json_full_npz_shas and seen_json_full_npz_shas != {final_full_sha}
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: staged JSON full NPZ SHA-256 disagrees with staged NPZ"
        )
    if len(seen_json_pref_npz_shas) > 1 or (
        final_pref_sha is not None and seen_json_pref_npz_shas and seen_json_pref_npz_shas != {final_pref_sha}
    ):
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: staged JSON prefix NPZ SHA-256 disagrees with staged prefix NPZ"
        )
    if final_job_sha is not None and seen_bundle_job_shas and seen_bundle_job_shas != {final_job_sha}:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: marker temp job_file_sha256 disagrees with staged job.json"
        )
    if final_commit_sha is not None and seen_bundle_commit_shas and seen_bundle_commit_shas != {final_commit_sha}:
        raise RuntimeError(
            f"Refusing uncommitted staging cleanup at {job_stage_dir}: marker temp commit_file_sha256 disagrees with staged commitment.json"
        )
    if seen_full_nq and seen_pref_nq:
        full_nq_sig = next(iter(seen_full_nq))
        pref_nq_sig = next(iter(seen_pref_nq))
        if full_nq_sig < 2 or pref_nq_sig != max(1, full_nq_sig // 2):
            raise RuntimeError(
                f"Refusing uncommitted staging cleanup at {job_stage_dir}: incompatible full vs prefix n_q ({full_nq_sig} vs {pref_nq_sig})"
            )
    if full_pred_obj is not None and readable_jobs:
        j0 = readable_jobs[0]
        ab0 = bool(j0["prediction_artifact"]["abstained"])
        if not ab0:
            met0 = j0.get("metrics") or {}
            for rk, nv in (
                ("ate_pred", float(full_pred_obj.ate)),
                ("ate_se", float(full_pred_obj.ate_se)),
                ("ate_ci_low", float(full_pred_obj.ate_ci_low)),
                ("ate_ci_high", float(full_pred_obj.ate_ci_high)),
            ):
                rv = met0.get(rk)
                if (
                    rv is None
                    or isinstance(rv, bool)
                    or not isinstance(rv, (int, float))
                    or not math.isfinite(float(rv))
                    or not math.isclose(float(rv), nv, rel_tol=1e-9, abs_tol=1e-9)
                ):
                    raise RuntimeError(
                        f"Refusing uncommitted staging cleanup at {job_stage_dir}: staged job scalar {rk!r} disagrees with staged NPZ"
                    )
            arr0 = j0.get("arrays")
            if isinstance(arr0, Mapping):
                for ak, na in (
                    ("mu0_pred", full_pred_obj.mu0),
                    ("mu1_pred", full_pred_obj.mu1),
                    ("cate_pred", full_pred_obj.cate),
                ):
                    if ak in arr0 and arr0[ak] is not None:
                        ok_a, msg_a = _json_values_match(
                            arr0[ak],
                            [float(x) for x in np.asarray(na, dtype=np.float64).reshape(-1).tolist()],
                            path=f"staged_job.arrays.{ak}",
                            tol=1e-9,
                        )
                        if not ok_a:
                            raise RuntimeError(
                                f"Refusing uncommitted staging cleanup at {job_stage_dir}: staged job array mismatch ({msg_a})"
                            )
        if eff_allow_pref and pref_pred_obj is not None and eff_pref_dig is not None:
            k_p0 = int(j0["capture_shift_batch_indep"]["k_prefix"])
            fresh_bi = _dev_bi_u._evaluate_capture_shift_batch_independence(
                full_pred_obj,
                pref_pred_obj,
                k_prefix=k_p0,
                full_study_input_digest=eff_sdig,
                prefix_study_input_digest=eff_pref_dig,
            )
            fresh_bi["prefix_artifact"] = dict(j0["capture_shift_batch_indep"]["prefix_artifact"])
            ok_bi, msg_bi = _json_values_match(
                j0["capture_shift_batch_indep"], fresh_bi, path="staged_job.capture_shift_batch_indep", tol=1e-9
            )
            if not ok_bi:
                raise RuntimeError(
                    f"Refusing uncommitted staging cleanup at {job_stage_dir}: staged job batch-indep mismatch ({msg_bi})"
                )
    if full_pred_obj is not None and partial_jobs:
        ab_npz_p = bool(full_pred_obj.extra.get("abstained", False))
        for pj in partial_jobs:
            pjc = pj.completed
            if not ab_npz_p:
                met_p = (
                    pjc["metrics"]
                    if "metrics" in pjc
                    else (pj.incomplete_value if pj.incomplete_key == "metrics" else None)
                )
                if met_p is not None:
                    met_is_inc = isinstance(met_p, _IncompleteJsonObject)
                    met_c = met_p.completed if met_is_inc else (met_p if isinstance(met_p, Mapping) else {})
                    for rk, nv in (
                        ("ate_pred", float(full_pred_obj.ate)),
                        ("ate_se", float(full_pred_obj.ate_se)),
                        ("ate_ci_low", float(full_pred_obj.ate_ci_low)),
                        ("ate_ci_high", float(full_pred_obj.ate_ci_high)),
                    ):
                        if rk in met_c or not met_is_inc:
                            rv = met_c.get(rk)
                            if (
                                rv is None
                                or isinstance(rv, bool)
                                or not isinstance(rv, (int, float))
                                or not math.isfinite(float(rv))
                                or not math.isclose(float(rv), nv, rel_tol=1e-9, abs_tol=1e-9)
                            ):
                                raise RuntimeError(
                                    f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job scalar {rk!r} disagrees with staged NPZ"
                                )
                arr_p = (
                    pjc["arrays"]
                    if "arrays" in pjc
                    else (pj.incomplete_value if pj.incomplete_key == "arrays" else None)
                )
                if arr_p is not None:
                    arr_is_inc = isinstance(arr_p, _IncompleteJsonObject)
                    arr_c = arr_p.completed if arr_is_inc else (arr_p if isinstance(arr_p, Mapping) else {})
                    for ak, na in (
                        ("mu0_pred", full_pred_obj.mu0),
                        ("mu1_pred", full_pred_obj.mu1),
                        ("cate_pred", full_pred_obj.cate),
                    ):
                        exp_list = [float(x) for x in np.asarray(na, dtype=np.float64).reshape(-1).tolist()]
                        if ak in arr_c and arr_c[ak] is not None:
                            ok_a, msg_a = _json_values_match(
                                arr_c[ak], exp_list, path=f"truncated_job.arrays.{ak}", tol=1e-9
                            )
                            if not ok_a:
                                raise RuntimeError(
                                    f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job array mismatch ({msg_a})"
                                )
                        elif arr_is_inc and arr_p.incomplete_key == ak and isinstance(arr_p.incomplete_value, _IncompleteJsonArray):
                            inc_a = arr_p.incomplete_value
                            n_ac = len(inc_a.completed)
                            if n_ac > len(exp_list) or (inc_a.has_incomplete_tail and n_ac >= len(exp_list)):
                                raise RuntimeError(
                                    f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job array {ak!r} length exceeds NPZ"
                                )
                            ok_a, msg_a = _json_values_match(
                                inc_a.completed, exp_list[:n_ac], path=f"truncated_job.arrays.{ak}", tol=1e-9
                            )
                            if not ok_a:
                                raise RuntimeError(
                                    f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job array prefix mismatch ({msg_a})"
                                )
            if eff_allow_pref and pref_pred_obj is not None and eff_pref_dig is not None:
                bi_p = (
                    pjc["capture_shift_batch_indep"]
                    if "capture_shift_batch_indep" in pjc
                    else (pj.incomplete_value if pj.incomplete_key == "capture_shift_batch_indep" else None)
                )
                if bi_p is not None:
                    bi_is_inc = isinstance(bi_p, _IncompleteJsonObject)
                    bi_c = bi_p.completed if bi_is_inc else (bi_p if isinstance(bi_p, Mapping) else {})
                    exp_kp_p = len(pref_pred_obj.cate)
                    fresh_bi_p = _dev_bi_u._evaluate_capture_shift_batch_independence(
                        full_pred_obj,
                        pref_pred_obj,
                        k_prefix=exp_kp_p,
                        full_study_input_digest=eff_sdig,
                        prefix_study_input_digest=eff_pref_dig,
                    )
                    for bk, bv in bi_c.items():
                        if bk == "prefix_artifact":
                            continue
                        if bk not in fresh_bi_p:
                            raise RuntimeError(
                                f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job unexpected batch-indep field {bk!r}"
                            )
                        ok_bk, msg_bk = _json_values_match(
                            bv, fresh_bi_p[bk], path=f"truncated_job.capture_shift_batch_indep.{bk}", tol=1e-9
                        )
                        if not ok_bk:
                            raise RuntimeError(
                                f"Refusing uncommitted staging cleanup at {job_stage_dir}: truncated job batch-indep mismatch ({msg_bk})"
                            )

    for p in to_unlink:
        os.unlink(p)
        _fsync_directory(job_stage_dir)
    os.rmdir(job_stage_dir)
    _fsync_directory(job_stage_dir.parent)


def _expected_publication_bundle_fields(
    *,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    claim_id: str,
    claim_nonce: str,
    provenance: Mapping[str, Any],
    study_id: str,
    study_input_digest: str,
    npz_file: str,
    npz_file_sha256: str,
    prefix_npz_file: str | None,
    prefix_npz_file_sha256: str | None,
    job_file_sha256: str,
    commit_file_sha256: str,
    prediction_digest: str,
    extra_sha256: str,
    bundle_sha256: str,
    runtime_sec: float,
) -> dict[str, Any]:
    """Build exact expected `publication_bundle.json` field mapping (excluding canonical `staged_utc`)."""
    job_key = f"{law_id}__d{int(draw_idx)}__{control_kind}"
    full_key = f"{variant}__{job_key}"
    return {
        "schema_version": JOB_PUBLICATION_BUNDLE_SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "full_key": full_key,
        "job_key": job_key,
        "variant": str(variant),
        "law_id": str(law_id),
        "draw_idx": int(draw_idx),
        "control_kind": str(control_kind),
        "study_id": str(study_id),
        "seed": EXPECTED_SEED,
        "study_input_digest": str(study_input_digest),
        "claim_id": str(claim_id),
        "claim_nonce": str(claim_nonce),
        "git_head": str(provenance["git_head"]),
        "worktree_content_sha256": str(provenance["worktree_content_sha256"]),
        "manifest_sha256": str(provenance.get("adv_r11_sealed_manifest_sha256") or ""),
        "npz_file": str(npz_file),
        "npz_file_sha256": str(npz_file_sha256),
        "prefix_npz_file": str(prefix_npz_file) if prefix_npz_file is not None else None,
        "prefix_npz_file_sha256": (
            str(prefix_npz_file_sha256) if prefix_npz_file_sha256 is not None else None
        ),
        "job_file_sha256": str(job_file_sha256),
        "commit_file_sha256": str(commit_file_sha256),
        "prediction_digest": str(prediction_digest),
        "extra_sha256": str(extra_sha256),
        "bundle_sha256": str(bundle_sha256),
        "runtime_sec": float(runtime_sec),
    }


def _validate_remnant_stage_dir(
    job_stage_dir: Path,
    *,
    expected_staged_hashes: Mapping[str, str],
    expected_bundle: Mapping[str, Any] | None = None,
    expected_bundle_sha256: str | None = None,
) -> list[str]:
    """AUD10-M1E-P1-01: Read-only strict authentication of EVERY entry in a remnant staging directory.

    Fails closed and preserves ALL conflicting evidence on disk whenever ANY foreign entry,
    differing staged payload copy, or contradicting/unexpected `publication_bundle.json` is present.
    """
    if not job_stage_dir.exists():
        return []
    if job_stage_dir.is_symlink() or not job_stage_dir.is_dir():
        raise RuntimeError(f"Expected staging directory at {job_stage_dir}, found non-directory")
    payload_order: list[str] = []
    for entry in sorted(job_stage_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            raise RuntimeError(
                f"Refusing recovery cleanup at {job_stage_dir}: unexpected remnant entry {entry.name!r}"
            )
        if entry.name == "publication_bundle.json":
            if expected_bundle is None:
                raise RuntimeError(
                    f"Refusing recovery cleanup at {job_stage_dir}: unexpected remnant entry 'publication_bundle.json'"
                )
            _validate_publication_bundle_doc(
                entry,
                expected_bundle=expected_bundle,
                expected_bundle_sha256=expected_bundle_sha256,
                stage_label=job_stage_dir,
            )
            continue
        if entry.name not in expected_staged_hashes:
            raise RuntimeError(
                f"Refusing recovery cleanup at {job_stage_dir}: unexpected remnant entry {entry.name!r}"
            )
        if _sha256_file(entry) != expected_staged_hashes[entry.name]:
            raise RuntimeError(
                f"Refusing recovery cleanup at {job_stage_dir}: conflicting remnant file {entry.name!r}"
            )
        payload_order.append(entry.name)
    return payload_order


def _cleanup_verified_remnant_stage_dir(
    job_stage_dir: Path,
    *,
    expected_staged_hashes: Mapping[str, str],
    expected_bundle: Mapping[str, Any] | None = None,
    expected_bundle_sha256: str | None = None,
) -> None:
    """AUD10-M1E-P1-01: Safely clean an empty or fully authenticated remnant stage dir after live install."""
    if not job_stage_dir.exists():
        return
    payload_order = _validate_remnant_stage_dir(
        job_stage_dir,
        expected_staged_hashes=expected_staged_hashes,
        expected_bundle=expected_bundle,
        expected_bundle_sha256=expected_bundle_sha256,
    )
    stage_key = job_stage_dir.resolve()
    bundle_p = job_stage_dir / "publication_bundle.json"
    eff_b_sha = expected_bundle_sha256
    if eff_b_sha is None and bundle_p.is_file():
        eff_b_sha = _sha256_file(bundle_p)
    _ACTIVE_CLEANUP_EXPECTATIONS[stage_key] = (expected_staged_hashes, expected_bundle, eff_b_sha)
    try:
        _ordered_cleanup_committed_stage_dir(job_stage_dir, payload_names=payload_order)
    finally:
        _ACTIVE_CLEANUP_EXPECTATIONS.pop(stage_key, None)


def _install_committed_publication_bundle(
    *,
    bundle: Mapping[str, Any],
    job_stage_dir: Path,
    predictions_dir: Path,
    batch_indep_dir: Path,
    job_path: Path,
    commit_path: Path,
    expected_bundle: Mapping[str, Any] | None = None,
    expected_bundle_sha256: str | None = None,
) -> None:
    """AUD10-M1E-P1-01: Idempotently install & verify all committed live artifacts, re-authenticate
    staged payloads & marker bytes immediately prior to retirement, then run ordered cleanup."""
    npz_name = _safe_artifact_filename(bundle.get("npz_file"), label="bundle.npz_file")
    npz_sha = str(bundle.get("npz_file_sha256") or "")
    live_npz = predictions_dir / npz_name
    _durable_install_file(
        job_stage_dir / npz_name,
        live_npz,
        expected_sha256=npz_sha,
    )
    payload_names: list[str] = [npz_name]
    live_checks: list[tuple[Path, str, str]] = [(live_npz, npz_sha, "live_npz")]
    expected_staged_hashes: dict[str, str] = {npz_name: npz_sha}

    pref_name_raw = bundle.get("prefix_npz_file")
    if pref_name_raw is not None:
        pref_name = _safe_artifact_filename(pref_name_raw, label="bundle.prefix_npz_file")
        pref_sha = str(bundle.get("prefix_npz_file_sha256") or "")
        live_pref = batch_indep_dir / pref_name
        _durable_install_file(
            job_stage_dir / pref_name,
            live_pref,
            expected_sha256=pref_sha,
        )
        payload_names.append(pref_name)
        live_checks.append((live_pref, pref_sha, "live_prefix_npz"))
        expected_staged_hashes[pref_name] = pref_sha

    job_sha = str(bundle.get("job_file_sha256") or "")
    commit_sha = str(bundle.get("commit_file_sha256") or "")
    _durable_install_file(
        job_stage_dir / "job.json",
        job_path,
        expected_sha256=job_sha,
    )
    _durable_install_file(
        job_stage_dir / "commitment.json",
        commit_path,
        expected_sha256=commit_sha,
    )
    payload_names.extend(["job.json", "commitment.json"])
    live_checks.extend(
        [
            (job_path, job_sha, "live_job"),
            (commit_path, commit_sha, "live_commitment"),
        ]
    )
    expected_staged_hashes["job.json"] = job_sha
    expected_staged_hashes["commitment.json"] = commit_sha

    # Authenticate EVERY installed live destination against bundle commitment BEFORE retiring staging!
    for lp, exp_h, lbl in live_checks:
        if not lp.is_file() or _sha256_file(lp) != exp_h:
            raise RuntimeError(
                f"Refusing staging retirement: installed {lbl} at {lp} failed SHA-256 verification"
            )

    eff_exp_bundle: Mapping[str, Any] = (
        expected_bundle
        if expected_bundle is not None
        else {k: v for k, v in bundle.items() if k != "staged_utc"}
    )
    # Re-authenticate EVERY present staged payload & publication_bundle.json immediately before cleanup!
    _validate_remnant_stage_dir(
        job_stage_dir,
        expected_staged_hashes=expected_staged_hashes,
        expected_bundle=eff_exp_bundle,
        expected_bundle_sha256=expected_bundle_sha256,
    )
    stage_key = job_stage_dir.resolve()
    _ACTIVE_CLEANUP_EXPECTATIONS[stage_key] = (
        expected_staged_hashes,
        eff_exp_bundle,
        expected_bundle_sha256,
    )
    try:
        _ordered_cleanup_committed_stage_dir(job_stage_dir, payload_names=payload_names)
    finally:
        _ACTIVE_CLEANUP_EXPECTATIONS.pop(stage_key, None)


def publish_sealed_job_artifacts(
    *,
    pred: CausalPrediction,
    record: dict[str, Any],
    provenance: Mapping[str, Any],
    claim_id: str,
    claim_nonce: str,
    suite: str,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    study_id: str,
    seed: int,
    study_input_digest: str,
    require_v3_strict: bool,
    runtime_sec: float,
    predictions_dir: Path,
    job_path: Path,
    commit_path: Path,
    pred_pref: CausalPrediction | None = None,
    prefix_study_id: str | None = None,
    prefix_study_input_digest: str | None = None,
    prefix_k: int | None = None,
    batch_indep_dir: Path | None = None,
    staging_root: Path | None = None,
    valid_run_nonces: Sequence[str] | set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """AUD10-M1E-P1-01: Two-phase crash-recoverable per-job publication protocol.

    Phase 1 stages the prediction .npz, optional capture-shift prefix .npz, job JSON, and
    individual emission commitment JSON inside `.job_publication_staging/<full_key>/`, then
    durably commits `publication_bundle.json` binding all SHA-256s + claim_id + claim_nonce +
    provenance before exposing ANY final artifact.
    Phase 2 idempotently installs all files into `predictions/`, `batch_indep_predictions/`,
    `jobs/`, and `commitments/` (refusing to overwrite conflicting pre-existing artifacts)
    and removes the staging directory only after all final files are durably on disk.
    """
    from scripts.swarm import run_r11_dev_sweep as _dev_pub

    full_key = f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}"
    job_key = f"{law_id}__d{int(draw_idx)}__{control_kind}"
    eff_batch_dir = (
        batch_indep_dir
        if batch_indep_dir is not None
        else (predictions_dir.parent / "batch_indep_predictions")
    )
    eff_staging_root = (
        staging_root
        if staging_root is not None
        else (predictions_dir.parent / JOB_PUBLICATION_STAGING_DIRNAME)
    )
    job_stage_dir = eff_staging_root / full_key
    bundle_path = job_stage_dir / "publication_bundle.json"

    eff_output_dir = predictions_dir.parent
    with _publisher_shared_guard(eff_output_dir):
        existing_npzs = _find_existing_prediction_npzs(
            predictions_dir,
            variant=variant,
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind=control_kind,
        )
        existing_pref_npzs = (
            _find_existing_prediction_npzs(
                eff_batch_dir,
                variant=variant,
                law_id=law_id,
                draw_idx=int(draw_idx),
                control_kind="capture_shift_prefix",
            )
            if pred_pref is not None
            else []
        )
        if (
            job_path.exists()
            or commit_path.exists()
            or existing_npzs
            or existing_pref_npzs
            or bundle_path.exists()
        ):
            raise RuntimeError(
                f"Refusing fresh publication for {full_key}: pre-existing artifact(s) already exist on disk"
            )
        eff_staging_root.mkdir(parents=True, exist_ok=True)
        if job_stage_dir.exists():
            eff_pub_nonces = _resolve_authorized_nonces_for_direct_publish(
                eff_output_dir,
                claim_id=claim_id,
                claim_nonce=claim_nonce,
                valid_run_nonces=valid_run_nonces,
                expected_provenance=provenance,
            )
            _cleanup_uncommitted_stage_dir(
                job_stage_dir,
                variant=variant,
                law_id=law_id,
                draw_idx=int(draw_idx),
                control_kind=control_kind,
                study_id=study_id,
                prefix_study_id=(str(prefix_study_id) if pred_pref is not None and prefix_study_id else None),
                allow_prefix=(pred_pref is not None),
                expected_study_digest=study_input_digest,
                expected_prefix_study_digest=(
                    str(prefix_study_input_digest) if pred_pref is not None and prefix_study_input_digest else None
                ),
                expected_claim_id=claim_id,
                valid_run_nonces=eff_pub_nonces,
                expected_provenance=provenance,
            )
        job_stage_dir.mkdir(parents=False, exist_ok=True)

        art = save_r11_prediction_npz(
            pred,
            job_stage_dir,
            suite=suite,
            variant=variant,
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind=control_kind,
            study_id=study_id,
            seed=int(seed),
            study_input_digest=study_input_digest,
            require_v3_strict=require_v3_strict,
        )
        record["prediction_artifact"] = art

        pref_art: dict[str, Any] | None = None
        if pred_pref is not None:
            if not prefix_study_id or not prefix_study_input_digest or prefix_k is None:
                raise ValueError(
                    f"Incomplete capture-shift prefix arguments for {full_key}"
                )
            pref_art = save_r11_prediction_npz(
                pred_pref,
                job_stage_dir,
                suite=suite,
                variant=variant,
                law_id=law_id,
                draw_idx=int(draw_idx),
                control_kind="capture_shift_prefix",
                study_id=str(prefix_study_id),
                seed=int(seed),
                study_input_digest=str(prefix_study_input_digest),
                require_v3_strict=require_v3_strict,
            )
            bi_rec = _dev_pub._evaluate_capture_shift_batch_independence(
                pred,
                pred_pref,
                k_prefix=int(prefix_k),
                full_study_input_digest=study_input_digest,
                prefix_study_input_digest=str(prefix_study_input_digest),
            )
            bi_rec["prefix_artifact"] = pref_art
            record["capture_shift_batch_indep"] = bi_rec

        comm = make_emission_commitment(
            art,
            suite=suite,
            provenance=provenance,
            claim_id=claim_id,
            claim_nonce=claim_nonce,
            runtime_sec=float(runtime_sec),
        )

        staged_job_path = job_stage_dir / "job.json"
        staged_commit_path = job_stage_dir / "commitment.json"
        _durable_atomic_write_json(staged_job_path, record)
        _durable_atomic_write_json(staged_commit_path, comm, sanitize=False)
        job_file_sha = _sha256_file(staged_job_path)
        commit_file_sha = _sha256_file(staged_commit_path)

        exp_bundle_fields = _expected_publication_bundle_fields(
            variant=variant,
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind=control_kind,
            claim_id=claim_id,
            claim_nonce=claim_nonce,
            provenance=provenance,
            study_id=str(art["study_id"]),
            study_input_digest=study_input_digest,
            npz_file=str(art["npz_file"]),
            npz_file_sha256=str(art["npz_file_sha256"]),
            prefix_npz_file=str(pref_art["npz_file"]) if pref_art is not None else None,
            prefix_npz_file_sha256=str(pref_art["npz_file_sha256"]) if pref_art is not None else None,
            job_file_sha256=job_file_sha,
            commit_file_sha256=commit_file_sha,
            prediction_digest=str(art["prediction_digest"]),
            extra_sha256=str(art["extra_sha256"]),
            bundle_sha256=str(art["bundle_sha256"]),
            runtime_sec=float(comm["runtime_sec"]),
        )
        bundle: dict[str, Any] = dict(exp_bundle_fields)
        bundle["suite"] = str(suite)
        bundle["seed"] = int(seed)
        bundle["staged_utc"] = _utc_now_iso()
        # Commit point: once publication_bundle.json is atomically replaced, recovery completes deterministically!
        _durable_atomic_write_json(bundle_path, bundle, sanitize=False)
        bundle_file_sha = _sha256_file(bundle_path)
        _install_committed_publication_bundle(
            bundle=bundle,
            job_stage_dir=job_stage_dir,
            predictions_dir=predictions_dir,
            batch_indep_dir=eff_batch_dir,
            job_path=job_path,
            commit_path=commit_path,
            expected_bundle={k: v for k, v in bundle.items() if k != "staged_utc"},
            expected_bundle_sha256=bundle_file_sha,
        )
        return record, comm, art


def _verify_npz_matches_artifact(
    npz_path: Path,
    art: Mapping[str, Any],
    *,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    expected_study_digest: str | None = None,
    label: str = "npz",
) -> None:
    """Reload an .npz from disk and verify file SHA-256, metadata, and recomputed digests."""
    if not npz_path.is_file():
        raise RuntimeError(f"Missing {label} artifact at {npz_path}")
    got_sha = _sha256_file(npz_path)
    if got_sha != str(art.get("npz_file_sha256") or ""):
        raise RuntimeError(
            f"{label} SHA-256 mismatch at {npz_path}: disk={got_sha} vs declared={art.get('npz_file_sha256')!r}"
        )
    pred_npz, meta_npz, extra_str = load_r11_prediction_npz(npz_path)
    is_strict = variant in STRICT_V3_VARIANTS
    exp_dver = "v3" if is_strict else "v1"
    if (
        meta_npz.get("suite") != SUITE_NAME
        or meta_npz.get("variant") != variant
        or meta_npz.get("law_id") != law_id
        or not _is_strict_int(meta_npz.get("draw_idx"))
        or int(meta_npz["draw_idx"]) != int(draw_idx)
        or meta_npz.get("control_kind") != control_kind
        or meta_npz.get("study_id") != art.get("study_id")
        or not _is_strict_int(meta_npz.get("seed"))
        or int(meta_npz["seed"]) != EXPECTED_SEED
        or meta_npz.get("digest_version") != exp_dver
        or (expected_study_digest is not None and meta_npz.get("study_input_digest") != expected_study_digest)
        or meta_npz.get("study_input_digest") != art.get("study_input_digest")
        or not _is_strict_int(meta_npz.get("n_q"))
        or int(meta_npz["n_q"]) != len(pred_npz.cate)
    ):
        raise RuntimeError(f"{label} metadata mismatch at {npz_path}")
    fresh_dig = str(
        pred_npz.digest(str(art["study_id"]), variant, version=exp_dver, strict=is_strict)
    )
    fresh_extra_sha = _sha256_bytes(extra_str.encode("utf-8"))
    fresh_bundle_sha = _prediction_bundle_sha256(fresh_dig, fresh_extra_sha)
    if (
        fresh_dig != str(art.get("prediction_digest") or "")
        or fresh_extra_sha != str(art.get("extra_sha256") or "")
        or fresh_bundle_sha != str(art.get("bundle_sha256") or "")
        or bool(pred_npz.extra.get("abstained", False)) is not bool(art.get("abstained"))
        or int(len(pred_npz.cate)) != int(art.get("n_q", -1))
    ):
        raise RuntimeError(f"{label} recomputed digest/content mismatch at {npz_path}")


def _authenticate_and_complete_staged_bundle(
    *,
    job_stage_dir: Path,
    predictions_dir: Path,
    batch_indep_dir: Path,
    job_path: Path,
    commit_path: Path,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    expected_claim_id: str,
    nonce_rank: Mapping[str, int],
    max_existing_rank: int,
    provenance: Mapping[str, Any],
    expected_study_digest: str,
    existing_npzs: Sequence[Path],
    existing_pref_npzs: Sequence[Path],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """AUD10-M1E-P1-01: Authenticate committed staged bundle and durably complete final publication."""
    full_key = f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}"
    job_key = f"{law_id}__d{int(draw_idx)}__{control_kind}"
    bundle_path = job_stage_dir / "publication_bundle.json"
    raw_bundle = _strict_rfc8259_loads(
        bundle_path.read_text(encoding="utf-8"), label=f"publication_bundle {bundle_path}"
    )
    if not isinstance(raw_bundle, Mapping):
        raise RuntimeError(f"Malformed publication_bundle.json for {full_key}")
    b_nonce = raw_bundle.get("claim_nonce")
    if (
        raw_bundle.get("schema_version") != JOB_PUBLICATION_BUNDLE_SCHEMA_VERSION
        or raw_bundle.get("suite") != SUITE_NAME
        or raw_bundle.get("full_key") != full_key
        or raw_bundle.get("job_key") != job_key
        or raw_bundle.get("variant") != variant
        or raw_bundle.get("law_id") != law_id
        or not _is_strict_int(raw_bundle.get("draw_idx"))
        or int(raw_bundle["draw_idx"]) != int(draw_idx)
        or raw_bundle.get("control_kind") != control_kind
        or not _is_strict_int(raw_bundle.get("seed"))
        or int(raw_bundle["seed"]) != EXPECTED_SEED
        or raw_bundle.get("claim_id") != expected_claim_id
        or not isinstance(b_nonce, str)
        or b_nonce not in nonce_rank
        or raw_bundle.get("study_input_digest") != expected_study_digest
        or raw_bundle.get("git_head") != provenance["git_head"]
        or raw_bundle.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
    ):
        raise RuntimeError(
            f"Refusing recovery for {full_key}: staged publication_bundle.json failed authentication"
        )
    parse_canonical_utc_timestamp(raw_bundle.get("staged_utc"), label=f"{full_key}.staged_utc")
    if nonce_rank[b_nonce] < max_existing_rank:
        raise RuntimeError(
            f"Refusing recovery for {full_key}: staged bundle claim_nonce={b_nonce!r} "
            "precedes newer nonce already committed to external ledger."
        )
    npz_name = _safe_artifact_filename(raw_bundle.get("npz_file"), label=f"{full_key}.npz_file")
    exp_npz_sha = str(raw_bundle.get("npz_file_sha256") or "")
    exp_job_sha = str(raw_bundle.get("job_file_sha256") or "")
    exp_comm_sha = str(raw_bundle.get("commit_file_sha256") or "")
    staged_npz = job_stage_dir / npz_name
    staged_job_p = job_stage_dir / "job.json"
    staged_comm_p = job_stage_dir / "commitment.json"
    live_npz = predictions_dir / npz_name

    # AUD10-M1E-P1-01: For EVERY bundle artifact, authenticate ANY present copy (staged AND/OR live)
    # against bundle SHA-256 and resolve cleanly from live when staged was already unlinked during cleanup!
    def _resolve_verified_copy(staged_p: Path, live_p: Path, exp_sha: str, lbl: str) -> Path:
        if staged_p.exists():
            if not staged_p.is_file() or _sha256_file(staged_p) != exp_sha:
                raise RuntimeError(f"Refusing recovery for {full_key}: staged {lbl} SHA-256 mismatch")
        if live_p.exists():
            if not live_p.is_file() or _sha256_file(live_p) != exp_sha:
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: conflicting pre-existing live {lbl} {live_p}"
                )
        if live_p.is_file():
            return live_p
        if staged_p.is_file():
            return staged_p
        raise RuntimeError(
            f"Refusing recovery for {full_key}: incomplete bundle — neither staged nor live {lbl} exists"
        )

    eff_npz_p = _resolve_verified_copy(staged_npz, live_npz, exp_npz_sha, "NPZ")
    eff_job_p = _resolve_verified_copy(staged_job_p, job_path, exp_job_sha, "job JSON")
    eff_comm_p = _resolve_verified_copy(staged_comm_p, commit_path, exp_comm_sha, "commitment JSON")

    staged_job = _strict_rfc8259_loads(eff_job_p.read_text(encoding="utf-8"), label=f"staged_job {eff_job_p}")
    staged_comm = _strict_rfc8259_loads(eff_comm_p.read_text(encoding="utf-8"), label=f"staged_comm {eff_comm_p}")
    if not isinstance(staged_job, dict) or not isinstance(staged_comm, dict):
        raise RuntimeError(f"Refusing recovery for {full_key}: malformed job/commitment JSON")
    exp_man_bundle = str(provenance.get("adv_r11_sealed_manifest_sha256") or "")
    rt_job_st = staged_job.get("runtime_sec")
    rt_comm_st = staged_comm.get("runtime_sec")
    if (
        staged_job.get("status") != "ok"
        or staged_job.get("claim_id") != expected_claim_id
        or staged_comm.get("claim_id") != expected_claim_id
        or staged_job.get("claim_nonce") != b_nonce
        or staged_comm.get("claim_nonce") != b_nonce
        or staged_job.get("variant") != variant
        or staged_job.get("law_id") != law_id
        or not _is_strict_int(staged_job.get("draw_idx"))
        or int(staged_job["draw_idx"]) != int(draw_idx)
        or staged_job.get("control_kind") != control_kind
        or staged_job.get("commit_sha") != provenance["git_head"]
        or staged_job.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
        or staged_job.get("study_input_digest") != expected_study_digest
        or str(staged_job.get("study_id") or "") != str(staged_comm.get("study_id") or "")
        or not str(staged_comm.get("study_id") or "")
        or str(staged_job.get("manifest_sha256") or "") != exp_man_bundle
        or str(staged_comm.get("manifest_sha256") or "") != exp_man_bundle
        or staged_comm.get("variant") != variant
        or staged_comm.get("law_id") != law_id
        or not _is_strict_int(staged_comm.get("draw_idx"))
        or int(staged_comm["draw_idx"]) != int(draw_idx)
        or staged_comm.get("control_kind") != control_kind
        or staged_comm.get("study_input_digest") != expected_study_digest
        or staged_comm.get("git_head") != provenance["git_head"]
        or staged_comm.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
        or staged_comm.get("npz_file") != npz_name
        or staged_comm.get("npz_file_sha256") != raw_bundle.get("npz_file_sha256")
        or staged_comm.get("prediction_digest") != raw_bundle.get("prediction_digest")
        or staged_comm.get("extra_sha256") != raw_bundle.get("extra_sha256")
        or staged_comm.get("bundle_sha256") != raw_bundle.get("bundle_sha256")
        or rt_job_st is None
        or isinstance(rt_job_st, bool)
        or not isinstance(rt_job_st, (int, float))
        or not math.isfinite(float(rt_job_st))
        or float(rt_job_st) < 0.0
        or rt_comm_st is None
        or isinstance(rt_comm_st, bool)
        or not isinstance(rt_comm_st, (int, float))
        or not math.isfinite(float(rt_comm_st))
        or float(rt_comm_st) < 0.0
        or not math.isclose(float(rt_job_st), float(rt_comm_st), rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise RuntimeError(
            f"Refusing recovery for {full_key}: job/commitment disagrees with publication bundle"
        )
    art_staged = staged_job.get("prediction_artifact")
    if not isinstance(art_staged, Mapping) or art_staged.get("npz_file") != npz_name:
        raise RuntimeError(f"Refusing recovery for {full_key}: invalid prediction_artifact")
    _verify_npz_matches_artifact(
        eff_npz_p,
        art_staged,
        variant=variant,
        law_id=law_id,
        draw_idx=int(draw_idx),
        control_kind=control_kind,
        expected_study_digest=expected_study_digest,
        label=f"{full_key}.npz",
    )

    pref_name_raw = raw_bundle.get("prefix_npz_file")
    exp_pref_name_b: str | None = None
    exp_pref_sha_b: str | None = None
    bi_st_check = staged_job.get("capture_shift_batch_indep")
    has_cap_shift_b = bool(
        variant == "round11_unified"
        and control_kind == "factual"
        and (
            bool((staged_job.get("oracle") or {}).get("has_unseen_capture_shift", False))
            or bi_st_check is not None
        )
    )
    if pref_name_raw is not None:
        pref_name = _safe_artifact_filename(pref_name_raw, label=f"{full_key}.prefix_npz_file")
        exp_pref_sha = str(raw_bundle.get("prefix_npz_file_sha256") or "")
        staged_pref_npz = job_stage_dir / pref_name
        live_pref_npz = batch_indep_dir / pref_name
        eff_pref_p = _resolve_verified_copy(staged_pref_npz, live_pref_npz, exp_pref_sha, "prefix NPZ")
        bi_st = staged_job.get("capture_shift_batch_indep")
        if not isinstance(bi_st, Mapping) or not isinstance(bi_st.get("prefix_artifact"), Mapping):
            raise RuntimeError(f"Refusing recovery for {full_key}: job missing prefix_artifact")
        _verify_npz_matches_artifact(
            eff_pref_p,
            bi_st["prefix_artifact"],
            variant=variant,
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind="capture_shift_prefix",
            label=f"{full_key}.prefix_npz",
        )
        final_pref_p = live_pref_npz.resolve()
        for ep in existing_pref_npzs:
            if ep.resolve() != final_pref_p or _sha256_file(ep) != exp_pref_sha:
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: conflicting pre-existing prefix NPZ {ep}"
                )
        exp_pref_name_b = pref_name
        exp_pref_sha_b = exp_pref_sha
    else:
        if has_cap_shift_b:
            raise RuntimeError(
                f"Refusing recovery for {full_key}: capture-shift publication bundle missing prefix_npz_file"
            )
        if existing_pref_npzs:
            raise RuntimeError(
                f"Refusing recovery for {full_key}: unexpected pre-existing prefix NPZ {existing_pref_npzs[0]}"
            )

    final_npz_p = live_npz.resolve()
    for ep in existing_npzs:
        if ep.resolve() != final_npz_p or _sha256_file(ep) != exp_npz_sha:
            raise RuntimeError(
                f"Refusing recovery for {full_key}: conflicting pre-existing prediction NPZ {ep}"
            )

    # AUD10-M1E-P1-01: Enforce the EXACT SAME complete publication_bundle.json schema & field set
    # (exact keys, manifest_sha256, study_id, runtime_sec, claim, provenance, hashes) AND zero
    # foreign entries in `job_stage_dir` READ-ONLY BEFORE installing or deleting a single file!
    exp_staged_hashes_b: dict[str, str] = {
        npz_name: exp_npz_sha,
        "job.json": exp_job_sha,
        "commitment.json": exp_comm_sha,
    }
    if exp_pref_name_b is not None and exp_pref_sha_b is not None:
        exp_staged_hashes_b[exp_pref_name_b] = exp_pref_sha_b
    exp_bundle_b = _expected_publication_bundle_fields(
        variant=variant,
        law_id=law_id,
        draw_idx=int(draw_idx),
        control_kind=control_kind,
        claim_id=expected_claim_id,
        claim_nonce=b_nonce,
        provenance=provenance,
        study_id=str(staged_comm["study_id"]),
        study_input_digest=expected_study_digest,
        npz_file=npz_name,
        npz_file_sha256=exp_npz_sha,
        prefix_npz_file=exp_pref_name_b,
        prefix_npz_file_sha256=exp_pref_sha_b,
        job_file_sha256=exp_job_sha,
        commit_file_sha256=exp_comm_sha,
        prediction_digest=str(staged_comm["prediction_digest"]),
        extra_sha256=str(staged_comm["extra_sha256"]),
        bundle_sha256=str(staged_comm["bundle_sha256"]),
        runtime_sec=float(staged_comm["runtime_sec"]),
    )
    _validate_remnant_stage_dir(
        job_stage_dir,
        expected_staged_hashes=exp_staged_hashes_b,
        expected_bundle=exp_bundle_b,
    )
    bundle_file_sha_b = _sha256_file(bundle_path)

    _install_committed_publication_bundle(
        bundle=raw_bundle,
        job_stage_dir=job_stage_dir,
        predictions_dir=predictions_dir,
        batch_indep_dir=batch_indep_dir,
        job_path=job_path,
        commit_path=commit_path,
        expected_bundle=exp_bundle_b,
        expected_bundle_sha256=bundle_file_sha_b,
    )
    return staged_job, staged_comm, b_nonce


def _reconstruct_commitment_from_unrecorded_job(
    *,
    job_path: Path,
    commit_path: Path,
    predictions_dir: Path,
    batch_indep_dir: Path,
    job_stage_dir: Path,
    variant: str,
    law_id: str,
    draw_idx: int,
    control_kind: str,
    expected_claim_id: str,
    nonce_rank: Mapping[str, int],
    max_existing_rank: int,
    provenance: Mapping[str, Any],
    expected_study_digest: str,
    existing_npzs: Sequence[Path],
    existing_pref_npzs: Sequence[Path],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """AUD10-M1E-P1-01: Deterministically recover missing individual commitment from authenticated job+NPZ."""
    from scripts.swarm import run_r11_dev_sweep as _dev_rec

    full_key = f"{variant}__{law_id}__d{int(draw_idx)}__{control_kind}"
    existing_job = _strict_rfc8259_loads(job_path.read_text(encoding="utf-8"), label=f"unrecorded_job {job_path}")
    if not isinstance(existing_job, dict):
        raise RuntimeError(f"Refusing recovery for {full_key}: malformed job JSON")
    j_nonce = existing_job.get("claim_nonce")
    rt_val = existing_job.get("runtime_sec")
    if (
        existing_job.get("status") != "ok"
        or existing_job.get("claim_id") != expected_claim_id
        or not isinstance(j_nonce, str)
        or j_nonce not in nonce_rank
        or existing_job.get("variant") != variant
        or existing_job.get("law_id") != law_id
        or not _is_strict_int(existing_job.get("draw_idx"))
        or int(existing_job["draw_idx"]) != int(draw_idx)
        or existing_job.get("control_kind") != control_kind
        or existing_job.get("commit_sha") != provenance["git_head"]
        or existing_job.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
        or existing_job.get("study_input_digest") != expected_study_digest
        or rt_val is None
        or isinstance(rt_val, bool)
        or not isinstance(rt_val, (int, float))
        or not math.isfinite(float(rt_val))
        or float(rt_val) < 0.0
    ):
        raise RuntimeError(
            f"Refusing recovery for {full_key}: incomplete unrecorded job JSON failed provenance/claim authentication"
        )
    if nonce_rank[j_nonce] < max_existing_rank:
        raise RuntimeError(
            f"Refusing recovery for {full_key}: unrecorded job claim_nonce={j_nonce!r} "
            "precedes newer nonce already committed to external ledger."
        )
    art = existing_job.get("prediction_artifact")
    if not isinstance(art, Mapping):
        raise RuntimeError(
            f"Refusing recovery for {full_key}: unrecorded job JSON missing prediction_artifact"
        )
    npz_name = _safe_artifact_filename(art.get("npz_file"), label=f"{full_key}.prediction_artifact.npz_file")
    npz_p = (predictions_dir / npz_name).resolve()
    if not npz_p.is_file() or [p.resolve() for p in existing_npzs] != [npz_p]:
        raise RuntimeError(
            f"Refusing recovery for {full_key}: prediction NPZ missing or ambiguous for unrecorded job JSON"
        )
    _verify_npz_matches_artifact(
        npz_p,
        art,
        variant=variant,
        law_id=law_id,
        draw_idx=int(draw_idx),
        control_kind=control_kind,
        expected_study_digest=expected_study_digest,
        label=f"{full_key}.npz",
    )
    bi_rec = existing_job.get("capture_shift_batch_indep")
    has_cap_shift = bool(
        variant == "round11_unified"
        and control_kind == "factual"
        and (
            bool((existing_job.get("oracle") or {}).get("has_unseen_capture_shift", False))
            or bi_rec is not None
        )
    )
    pref_name_rec: str | None = None
    pref_sha_rec: str | None = None
    if has_cap_shift:
        if not isinstance(bi_rec, Mapping) or not isinstance(bi_rec.get("prefix_artifact"), Mapping):
            raise RuntimeError(
                f"Refusing recovery for {full_key}: capture-shift job missing prefix_artifact"
            )
        pref_art = bi_rec["prefix_artifact"]
        pref_name = _safe_artifact_filename(pref_art.get("npz_file"), label=f"{full_key}.prefix_artifact.npz_file")
        pref_p = (batch_indep_dir / pref_name).resolve()
        if not pref_p.is_file() or [p.resolve() for p in existing_pref_npzs] != [pref_p]:
            raise RuntimeError(
                f"Refusing recovery for {full_key}: capture-shift prefix NPZ missing or ambiguous"
            )
        _verify_npz_matches_artifact(
            pref_p,
            pref_art,
            variant=variant,
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind="capture_shift_prefix",
            label=f"{full_key}.prefix_npz",
        )
        pref_name_rec = pref_name
        pref_sha_rec = str(pref_art["npz_file_sha256"])
    elif existing_pref_npzs:
        raise RuntimeError(
            f"Refusing recovery for {full_key}: unexpected pre-existing prefix NPZ {existing_pref_npzs[0]}"
        )
    if existing_job.get("checkpoint_config_sha256") is not None:
        _dev_rec._verify_record_checkpoint_config_sha256(
            existing_job,
            label=f"unrecorded_job[{full_key}]",
            require_present=True,
            expect_prefix_digest=has_cap_shift,
        )
    comm = make_emission_commitment(
        art,
        suite=SUITE_NAME,
        provenance=provenance,
        claim_id=expected_claim_id,
        claim_nonce=j_nonce,
        runtime_sec=float(rt_val),
    )
    rem_hashes_rec: dict[str, str] = {
        npz_name: str(art["npz_file_sha256"]),
        "job.json": _sha256_file(job_path),
    }
    if pref_name_rec is not None and pref_sha_rec is not None:
        rem_hashes_rec[pref_name_rec] = pref_sha_rec
    exp_bundle_rec: dict[str, Any] | None = None
    if job_stage_dir.exists():
        staged_comm_p = job_stage_dir / "commitment.json"
        if staged_comm_p.exists():
            if staged_comm_p.is_symlink() or not staged_comm_p.is_file():
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: invalid staged commitment.json at {staged_comm_p}"
                )
            try:
                staged_comm_obj = _strict_rfc8259_loads(
                    staged_comm_p.read_text(encoding="utf-8"), label=f"staged_comm {staged_comm_p}"
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: malformed staged commitment.json ({exc})"
                ) from exc
            if (
                not isinstance(staged_comm_obj, dict)
                or set(staged_comm_obj.keys()) != set(comm.keys())
            ):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: staged commitment.json schema mismatch"
                )
            parse_canonical_utc_timestamp(
                staged_comm_obj.get("emitted_utc"), label=f"{full_key}.staged_commitment.emitted_utc"
            )
            for ck_k, ck_exp in comm.items():
                if ck_k == "emitted_utc":
                    continue
                ck_got = staged_comm_obj.get(ck_k)
                if ck_k == "runtime_sec":
                    if (
                        ck_got is None
                        or isinstance(ck_got, bool)
                        or not isinstance(ck_got, (int, float))
                        or not math.isfinite(float(ck_got))
                        or not math.isclose(float(ck_got), float(ck_exp), rel_tol=1e-9, abs_tol=1e-9)
                    ):
                        raise RuntimeError(
                            f"Refusing recovery for {full_key}: conflicting staged commitment.json field {ck_k!r}"
                        )
                elif ck_k in ("draw_idx", "seed", "n_q"):
                    if not _is_strict_int(ck_got) or int(ck_got) != int(ck_exp):
                        raise RuntimeError(
                            f"Refusing recovery for {full_key}: conflicting staged commitment.json field {ck_k!r}"
                        )
                elif ck_k == "abstained":
                    if type(ck_got) is not bool or ck_got is not bool(ck_exp):
                        raise RuntimeError(
                            f"Refusing recovery for {full_key}: conflicting staged commitment.json field {ck_k!r}"
                        )
                elif ck_got != ck_exp:
                    raise RuntimeError(
                        f"Refusing recovery for {full_key}: conflicting staged commitment.json field {ck_k!r}"
                    )
            comm = staged_comm_obj
            comm_canon_sha = _sha256_bytes(
                (json.dumps(comm, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            )
            if _sha256_file(staged_comm_p) != comm_canon_sha:
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: non-canonical staged commitment.json bytes"
                )
            rem_hashes_rec["commitment.json"] = comm_canon_sha
        else:
            comm_canon_sha = _sha256_bytes(
                (json.dumps(comm, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
            )
        exp_bundle_rec = _expected_publication_bundle_fields(
            variant=variant,
            law_id=law_id,
            draw_idx=int(draw_idx),
            control_kind=control_kind,
            claim_id=expected_claim_id,
            claim_nonce=j_nonce,
            provenance=provenance,
            study_id=str(comm["study_id"]),
            study_input_digest=expected_study_digest,
            npz_file=npz_name,
            npz_file_sha256=str(art["npz_file_sha256"]),
            prefix_npz_file=pref_name_rec,
            prefix_npz_file_sha256=pref_sha_rec,
            job_file_sha256=rem_hashes_rec["job.json"],
            commit_file_sha256=comm_canon_sha,
            prediction_digest=str(comm["prediction_digest"]),
            extra_sha256=str(comm["extra_sha256"]),
            bundle_sha256=str(comm["bundle_sha256"]),
            runtime_sec=float(comm["runtime_sec"]),
        )
        # Validate remnant staging directory READ-ONLY BEFORE creating commit_path so any foreign or
        # contradictory evidence fails closed and remains preserved untouched on disk!
        _validate_remnant_stage_dir(
            job_stage_dir,
            expected_staged_hashes=rem_hashes_rec,
            expected_bundle=exp_bundle_rec,
        )
    _durable_atomic_write_json(commit_path, comm, sanitize=False)
    if job_stage_dir.exists():
        _cleanup_verified_remnant_stage_dir(
            job_stage_dir,
            expected_staged_hashes=rem_hashes_rec,
            expected_bundle=exp_bundle_rec,
        )
    return existing_job, comm, j_nonce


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
    """Exact normalized RMST horizon membership (`t_norm = T / H < 1.0 - 1e-12`, P1-01F)."""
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
    """Invoke full-arg CausalPrediction.validate(..., seed=...) using exact normalized context bounds."""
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


def _build_r11_estimator(variant: str, *, verify_default_config: bool = True) -> Any:
    from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

    base_kw: dict[str, Any] = {"n_fold_jobs": 1, "neural_device": "cpu"}
    if variant == "v35_base":
        v35_ctor = getattr(UnifiedCausalPipelineV35, "v35_base", UnifiedCausalPipelineV35)
        est = v35_ctor(**base_kw)
    elif variant == "round9_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round9_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round9_unified() not found in this checkout"
            )
        est = UnifiedCausalPipelineV35.round9_unified(**base_kw)
    elif variant == "round10_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round10_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round10_unified() not found in this checkout"
            )
        est = UnifiedCausalPipelineV35.round10_unified(**base_kw)
    elif variant == "round11_unified":
        if not hasattr(UnifiedCausalPipelineV35, "round11_unified"):
            raise AttributeError(
                "UnifiedCausalPipelineV35.round11_unified() not found in this checkout"
            )
        est = UnifiedCausalPipelineV35.round11_unified(**base_kw)
    else:
        raise ValueError(f"Unsupported variant={variant!r}")
    if verify_default_config:
        from scripts.swarm import run_r11_dev_sweep as _dev_cfg

        got_sha = _dev_cfg._compute_estimator_config_sha256(est, variant)
        if variant == "v35_base":
            exp_sha: str | None = FROZEN_V35_DEFAULT_CONFIG_SHA256
        elif variant == "round9_unified":
            exp_sha = FROZEN_R9_DEFAULT_CONFIG_SHA256
        elif variant == "round10_unified":
            exp_sha = FROZEN_R10_DEFAULT_CONFIG_SHA256
        elif variant == "round11_unified" and _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256):
            exp_sha = FROZEN_R11_DEFAULT_CONFIG_SHA256
        else:
            exp_sha = None
        if exp_sha is not None and got_sha != exp_sha:
            raise RuntimeError(
                f"Refusing execution: {variant} default algorithmic config SHA-256 drift detected: "
                f"got={got_sha!r}, expected={exp_sha!r}"
            )
    return est


def _worker_run_sealed_estimator_job(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one sealed (law, draw, variant, control) job in a single-threaded worker."""
    _install_parent_death_signal_if_linux(task.get("parent_pid"))
    predictions_dir = Path(task["predictions_dir"])
    with _publisher_shared_guard(predictions_dir.parent):
        return _worker_run_sealed_estimator_job_locked(task)


def _worker_run_sealed_estimator_job_locked(task: dict[str, Any]) -> dict[str, Any]:
    """Body of `_worker_run_sealed_estimator_job` executing under active `LOCK_SH` publisher guard."""
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass

    from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
        get_adversarial_healthcare_r11_sealed_laws,
    )
    from scripts.swarm import run_r11_dev_sweep as dev_adj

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
    claim_id = str(task["claim_id"])
    claim_nonce = str(task["claim_nonce"])
    valid_run_nonces = set(task.get("valid_run_nonces") or [claim_nonce])
    expected_ledger_entry = task.get("expected_ledger_entry")

    laws_by_id = {lw.law_id: lw for lw in get_adversarial_healthcare_r11_sealed_laws()}
    law = laws_by_id[law_id]
    study_raw, truth = law.sample_draw(draw_idx)
    if getattr(truth, "tier", None) != SUITE_NAME:
        raise RuntimeError(
            f"Unexpected truth tier {getattr(truth, 'tier', None)!r} for {law_id} d={draw_idx}"
        )

    study = apply_paired_numeric_control(
        study_raw,
        law_id=law_id,
        control_kind=control_kind,
        draw_idx=draw_idx,
    )
    study_digest = study.input_digest()
    expects_prefix_w = bool(
        variant == "round11_unified"
        and bool(getattr(law, "has_unseen_capture_shift", False))
        and control_kind == "factual"
        and study.n_q >= 2
    )
    exp_prefix_study_id_w: str | None = None
    exp_prefix_digest_w: str | None = None
    if expects_prefix_w:
        _st_pref_w = dev_adj._slice_study_query_prefix(study, max(1, int(study.n_q) // 2))
        exp_prefix_study_id_w = str(_st_pref_w.study_id)
        exp_prefix_digest_w = _st_pref_w.input_digest()
    job_key = f"{law_id}__d{draw_idx}__{control_kind}"
    full_key = f"{variant}__{job_key}"
    require_v3_strict = variant in STRICT_V3_VARIANTS
    batch_indep_dir = predictions_dir.parent / "batch_indep_predictions"
    staging_root = predictions_dir.parent / JOB_PUBLICATION_STAGING_DIRNAME
    job_stage_dir = staging_root / full_key
    bundle_path = job_stage_dir / "publication_bundle.json"
    existing_npzs = _find_existing_prediction_npzs(
        predictions_dir,
        variant=variant,
        law_id=law_id,
        draw_idx=draw_idx,
        control_kind=control_kind,
    )
    existing_pref_npzs = (
        _find_existing_prediction_npzs(
            batch_indep_dir,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind="capture_shift_prefix",
        )
        if (variant == "round11_unified" and control_kind == "factual")
        else []
    )

    if not allow_resume:
        if (
            job_path.exists()
            or commit_path.exists()
            or existing_npzs
            or existing_pref_npzs
            or job_stage_dir.exists()
        ):
            raise RuntimeError(
                f"Refusing fresh execution for {full_key}: pre-existing job/commitment/prediction/staging file found "
                f"({job_path} / {commit_path}); fresh acquisition cannot adopt or overwrite existing output."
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
            existing_job = _strict_rfc8259_loads(job_path.read_text(encoding="utf-8"), label=f"job {job_path}")
            existing_comm = _strict_rfc8259_loads(commit_path.read_text(encoding="utf-8"), label=f"comm {commit_path}")
            npz_p = predictions_dir / str(existing_comm["npz_file"])
            if not npz_p.is_file() or _sha256_file(npz_p) != str(expected_ledger_entry["npz_file_sha256"]):
                raise RuntimeError(
                    f"Refusing recovery re-execution for {full_key}: prediction NPZ missing or corrupted vs external ledger."
                )
            exp_led_nonce = str(expected_ledger_entry["run_nonce"])
            if (
                existing_job.get("claim_id") != claim_id
                or existing_comm.get("claim_id") != claim_id
                or existing_job.get("claim_nonce") != exp_led_nonce
                or existing_comm.get("claim_nonce") != exp_led_nonce
                or exp_led_nonce not in valid_run_nonces
            ):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: checkpoint claim_id/claim_nonce mismatch vs ledger."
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
            if job_stage_dir.exists():
                rem_hashes_led: dict[str, str] = {
                    str(existing_comm["npz_file"]): str(expected_ledger_entry["npz_file_sha256"]),
                    "job.json": str(expected_ledger_entry["job_file_sha256"]),
                    "commitment.json": str(expected_ledger_entry["commit_file_sha256"]),
                }
                pref_name_led: str | None = None
                pref_sha_led: str | None = None
                bi_led = existing_job.get("capture_shift_batch_indep")
                if isinstance(bi_led, Mapping) and isinstance(bi_led.get("prefix_artifact"), Mapping):
                    pa_led = bi_led["prefix_artifact"]
                    pref_name_led = _safe_artifact_filename(
                        pa_led.get("npz_file"), label=f"{full_key}.prefix_npz"
                    )
                    pref_sha_led = str(pa_led.get("npz_file_sha256") or "")
                    pref_p_led = (batch_indep_dir / pref_name_led).resolve()
                    if (
                        not pref_p_led.is_file()
                        or _sha256_file(pref_p_led) != pref_sha_led
                        or [p.resolve() for p in existing_pref_npzs] != [pref_p_led]
                    ):
                        raise RuntimeError(
                            f"Refusing recovery for {full_key}: capture-shift prefix NPZ missing/tampered"
                        )
                    rem_hashes_led[pref_name_led] = pref_sha_led
                exp_bundle_led = _expected_publication_bundle_fields(
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    claim_id=claim_id,
                    claim_nonce=exp_led_nonce,
                    provenance=provenance,
                    study_id=str(existing_comm["study_id"]),
                    study_input_digest=study_digest,
                    npz_file=str(existing_comm["npz_file"]),
                    npz_file_sha256=str(expected_ledger_entry["npz_file_sha256"]),
                    prefix_npz_file=pref_name_led,
                    prefix_npz_file_sha256=pref_sha_led,
                    job_file_sha256=str(expected_ledger_entry["job_file_sha256"]),
                    commit_file_sha256=str(expected_ledger_entry["commit_file_sha256"]),
                    prediction_digest=str(existing_comm["prediction_digest"]),
                    extra_sha256=str(existing_comm["extra_sha256"]),
                    bundle_sha256=str(existing_comm["bundle_sha256"]),
                    runtime_sec=float(existing_comm["runtime_sec"]),
                )
                _cleanup_verified_remnant_stage_dir(
                    job_stage_dir,
                    expected_staged_hashes=rem_hashes_led,
                    expected_bundle=exp_bundle_led,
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
        elif (
            bundle_path.exists()
            or job_path.exists()
            or commit_path.exists()
            or existing_npzs
            or existing_pref_npzs
        ):
            # AUD10-M1E-P1-01: Never silently requeue or overwrite previously emitted artifacts!
            nonce_rank_w = {nc: i for i, nc in enumerate(list(task.get("valid_run_nonces") or [claim_nonce]))}
            if bundle_path.exists():
                existing_job, existing_comm, _ = _authenticate_and_complete_staged_bundle(
                    job_stage_dir=job_stage_dir,
                    predictions_dir=predictions_dir,
                    batch_indep_dir=batch_indep_dir,
                    job_path=job_path,
                    commit_path=commit_path,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    expected_claim_id=claim_id,
                    nonce_rank=nonce_rank_w,
                    max_existing_rank=0,
                    provenance=provenance,
                    expected_study_digest=study_digest,
                    existing_npzs=existing_npzs,
                    existing_pref_npzs=existing_pref_npzs,
                )
            elif job_path.is_file() and not commit_path.exists():
                existing_job, existing_comm, _ = _reconstruct_commitment_from_unrecorded_job(
                    job_path=job_path,
                    commit_path=commit_path,
                    predictions_dir=predictions_dir,
                    batch_indep_dir=batch_indep_dir,
                    job_stage_dir=job_stage_dir,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    expected_claim_id=claim_id,
                    nonce_rank=nonce_rank_w,
                    max_existing_rank=0,
                    provenance=provenance,
                    expected_study_digest=study_digest,
                    existing_npzs=existing_npzs,
                    existing_pref_npzs=existing_pref_npzs,
                )
            elif job_path.is_file() and commit_path.is_file():
                existing_job = _strict_rfc8259_loads(job_path.read_text(encoding="utf-8"), label=f"job {job_path}")
                existing_comm = _strict_rfc8259_loads(commit_path.read_text(encoding="utf-8"), label=f"comm {commit_path}")
                npz_p = predictions_dir / str(existing_comm.get("npz_file") or "")
                j_nonce = existing_job.get("claim_nonce")
                c_nonce = existing_comm.get("claim_nonce")
                if (
                    existing_job.get("claim_id") != claim_id
                    or existing_comm.get("claim_id") != claim_id
                    or not isinstance(j_nonce, str)
                    or j_nonce != c_nonce
                    or j_nonce not in valid_run_nonces
                    or existing_job.get("status") != "ok"
                    or existing_job.get("variant") != variant
                    or existing_job.get("commit_sha") != provenance["git_head"]
                    or existing_job.get("study_input_digest") != study_digest
                    or existing_comm.get("git_head") != provenance["git_head"]
                    or existing_comm.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
                    or not npz_p.is_file()
                    or _sha256_file(npz_p) != existing_comm.get("npz_file_sha256")
                    or [p.resolve() for p in existing_npzs] != [npz_p.resolve()]
                ):
                    raise RuntimeError(
                        f"Refusing recovery for {full_key}: pre-existing file is not a valid checkpoint "
                        "bound to this claim_id, authorized claim_nonce & provenance."
                    )
                bi_w = existing_job.get("capture_shift_batch_indep")
                pref_name_w: str | None = None
                pref_sha_w: str | None = None
                if isinstance(bi_w, Mapping) and isinstance(bi_w.get("prefix_artifact"), Mapping):
                    pa_w = bi_w["prefix_artifact"]
                    pref_name_w = _safe_artifact_filename(pa_w.get("npz_file"), label=f"{full_key}.prefix_npz")
                    pref_sha_w = str(pa_w.get("npz_file_sha256") or "")
                    pref_p_w = (batch_indep_dir / pref_name_w).resolve()
                    if (
                        not pref_p_w.is_file()
                        or _sha256_file(pref_p_w) != pref_sha_w
                        or [p.resolve() for p in existing_pref_npzs] != [pref_p_w]
                    ):
                        raise RuntimeError(
                            f"Refusing recovery for {full_key}: capture-shift prefix NPZ missing/tampered"
                        )
                if job_stage_dir.exists():
                    rem_hashes_w: dict[str, str] = {
                        str(existing_comm["npz_file"]): str(existing_comm["npz_file_sha256"]),
                        "job.json": _sha256_file(job_path),
                        "commitment.json": _sha256_file(commit_path),
                    }
                    if pref_name_w is not None and pref_sha_w is not None:
                        rem_hashes_w[pref_name_w] = pref_sha_w
                    _cleanup_verified_remnant_stage_dir(
                        job_stage_dir, expected_staged_hashes=rem_hashes_w
                    )
            else:
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: unauthenticated/orphan artifact(s) found on disk "
                    "without matching publication bundle or job record."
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
        elif job_stage_dir.exists():
            # Uncommitted staging dir with zero published artifacts: bounded study-authenticated cleanup!
            _cleanup_uncommitted_stage_dir(
                job_stage_dir,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
                study_id=str(study.study_id),
                prefix_study_id=exp_prefix_study_id_w,
                allow_prefix=expects_prefix_w,
                expected_study_digest=study_digest,
                expected_prefix_study_digest=exp_prefix_digest_w,
                expected_claim_id=claim_id,
                valid_run_nonces=valid_run_nonces,
                expected_provenance=provenance,
            )

    t0 = time.perf_counter()
    try:
        est = _build_r11_estimator(variant)
        pred = est.fit_predict(study, seed=seed)
        elapsed = time.perf_counter() - t0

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
        est_cfg_sha = dev_adj._compute_estimator_config_sha256(est, variant)
        oci_tree_v = str(provenance["oci_tree_sha1"])
        man_sha_v = str(provenance["adv_r11_sealed_manifest_sha256"])
        record["suite"] = SUITE_NAME
        record["seed"] = int(seed)
        record["overrides"] = {}
        record["manifest_sha256"] = man_sha_v
        record["oci_tree_sha1"] = oci_tree_v
        record["estimator_config_sha256"] = est_cfg_sha
        record["study_id"] = str(study.study_id)
        record["error"] = None
        record["traceback"] = None
        record["has_ctx_notes"] = bool(_study_has_ctx_notes(study))
        record["worktree_content_sha256"] = str(provenance["worktree_content_sha256"])
        record["claim_id"] = claim_id
        record["claim_nonce"] = claim_nonce
        pref_dig_for_ckpt = ""
        pred_pref: CausalPrediction | None = None
        pref_study_id: str | None = None
        k_pref_v: int | None = None
        if (
            variant == "round11_unified"
            and bool(getattr(law, "has_unseen_capture_shift", False))
            and control_kind == "factual"
            and study.n_q >= 2
        ):
            # P1-06: Compute paired truncated-query prefix prediction BEFORE staged publication!
            k_pref_v = max(1, int(study.n_q) // 2)
            study_pref = dev_adj._slice_study_query_prefix(study, k_pref_v)
            pref_dig_for_ckpt = study_pref.input_digest()
            pref_study_id = str(study_pref.study_id)
            pred_pref = est.fit_predict(study_pref, seed=seed)
        record["checkpoint_config_sha256"] = dev_adj._compute_checkpoint_config_sha256(
            suite=SUITE_NAME,
            variant=variant,
            overrides={},
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=control_kind,
            seed=int(seed),
            commit_sha=str(provenance["git_head"]),
            study_input_digest=study_digest,
            manifest_sha256=man_sha_v,
            estimator_config_sha256=est_cfg_sha,
            oci_tree_sha1=oci_tree_v,
            prefix_study_input_digest=pref_dig_for_ckpt,
        )

        # AUD10-M1E-P1-01: Two-phase staged publication binds .npz + prefix .npz + job JSON + commitment JSON!
        record, comm, _ = publish_sealed_job_artifacts(
            pred=pred,
            record=record,
            provenance=provenance,
            claim_id=claim_id,
            claim_nonce=claim_nonce,
            suite=SUITE_NAME,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=control_kind,
            study_id=str(study.study_id),
            seed=int(seed),
            study_input_digest=study_digest,
            require_v3_strict=require_v3_strict,
            runtime_sec=float(elapsed),
            predictions_dir=predictions_dir,
            job_path=job_path,
            commit_path=commit_path,
            pred_pref=pred_pref,
            prefix_study_id=pref_study_id,
            prefix_study_input_digest=pref_dig_for_ckpt or None,
            prefix_k=k_pref_v,
            batch_indep_dir=batch_indep_dir,
            staging_root=staging_root,
            valid_run_nonces=valid_run_nonces,
        )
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
        try:
            eif_err_canon, eif_err_avail = dev_adj._canonicalize_oracle_eif_se(
                truth.eif_se_n, structurally_identified=bool(law.structurally_identified)
            )
        except ValueError:
            eif_err_canon, eif_err_avail = None, False
        # R9-10: Structured error record with validation/decision/metrics/arrays blocks (never KeyError!)
        err_rec = {
            "job_key": job_key,
            "suite": SUITE_NAME,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "variant": variant,
            "seed": int(seed),
            "commit_sha": str(provenance["git_head"]),
            "worktree_content_sha256": str(provenance["worktree_content_sha256"]),
            "claim_id": claim_id,
            "claim_nonce": claim_nonce,
            "study_id": str(study.study_id),
            "study_input_digest": study_digest,
            "runtime_sec": float(elapsed),
            "law_id": law_id,
            "family_id": law.family_id,
            "stress_family": law.stress_family,
            "evaluation_group": law.evaluation_group,
            "outcome_type": law.outcome_type,
            "modality": law.modality,
            "draw_idx": int(draw_idx),
            "control_kind": control_kind,
            "n_ctx": int(study.n_ctx),
            "n_q": int(study.n_q),
            "has_ctx_notes": bool(_study_has_ctx_notes(study)),
            "oracle": {
                "ate_pop": float(truth.ate_pop),
                "outcome_scale": float(truth.outcome_scale),
                "eif_se_n": eif_err_canon,
                "eif_se_available": bool(eif_err_avail),
                "horizon": float(truth.horizon) if truth.horizon is not None else None,
                "structurally_identified": bool(law.structurally_identified),
                "ate_feasible": bool(law.ate_feasible),
                "ate_infeasibility_kind": law.ate_infeasibility_kind,
                "cate_feasible": bool(law.cate_feasible),
                "cate_is_null_or_underpowered": bool(law.cate_is_null_or_underpowered),
                "has_unseen_capture_shift": bool(law.has_unseen_capture_shift),
            },
            "validation": {
                "validate_ok": False,
                "validate_error": f"{type(exc).__name__}: {exc}",
                "full_arg_validated": False,
                "strict_digest_ok": False,
                "digest_sha256": None,
                "strict_digest_error": None,
                "has_strict_schema": False,
                "state": "ERROR",
                "state_issues": ["exception"],
                "fabricated_cont_bound": False,
                "regime_a_strat_violation": False,
            },
            "decision": {
                "abstained": False,
                "point_estimate_withheld": False,
                "abstention_reason": None,
                "ate_abstention_reasons": [],
                "cate_abstained": False,
                "cate_abstention_reason": None,
                "selected_alpha": None,
            },
            "metrics": {},
            "wall_eval": None,
            "manski_ci_eval": None,
            "diagnostics": {},
            "arrays": {},
            "prediction_artifact": None,
        }
        # AUD10-M1F-P1-01: Separate pre-publication computation errors from post-commit installation /
        # cleanup errors! Once `publication_bundle.json` (or any live artifact) exists, NEVER overwrite
        # live `jobs/<variant>/<job_key>.json` with an error record — write operational diagnostics
        # separately so subsequent recovery cleanly finishes installation & adopts without re-fitting!
        post_commit_evidence_exists = bool(
            bundle_path.exists()
            or job_path.exists()
            or commit_path.exists()
            or _find_existing_prediction_npzs(
                predictions_dir,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
            )
            or (
                variant == "round11_unified"
                and control_kind == "factual"
                and _find_existing_prediction_npzs(
                    batch_indep_dir,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind="capture_shift_prefix",
                )
            )
        )
        if post_commit_evidence_exists:
            err_rec["error_phase"] = "post_commit_publication"
            err_rec["committed_publication_preserved"] = True
            err_rec["recorded_utc"] = _utc_now_iso()
            op_err_path = (
                predictions_dir.parent
                / OPERATIONAL_ERRORS_DIRNAME
                / f"{full_key}__{claim_nonce}.error.json"
            )
            op_err_persisted = False
            op_err_persist_error: str | None = None
            try:
                _atomic_write_json(op_err_path, err_rec)
                op_err_persisted = op_err_path.is_file()
            except OSError as op_exc:
                op_err_persisted = False
                op_err_persist_error = f"{type(op_exc).__name__}: {op_exc}"
            return {
                "full_key": full_key,
                "job_key": job_key,
                "variant": variant,
                "resumed": False,
                "status": "error",
                "error_phase": "post_commit_publication",
                "committed_publication_preserved": True,
                "operational_error_persisted": bool(op_err_persisted),
                "operational_error_path": str(op_err_path) if op_err_persisted else None,
                "operational_error_persist_error": op_err_persist_error,
                "runtime_sec": float(elapsed),
                "state": "ERROR",
                "error": err_rec["error"],
                "commitment": None,
            }
        if job_stage_dir.exists():
            try:
                _cleanup_uncommitted_stage_dir(
                    job_stage_dir,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    study_id=str(study.study_id),
                    prefix_study_id=exp_prefix_study_id_w,
                    allow_prefix=expects_prefix_w,
                    expected_study_digest=study_digest,
                    expected_prefix_study_digest=exp_prefix_digest_w,
                    expected_claim_id=claim_id,
                    valid_run_nonces=valid_run_nonces,
                    expected_provenance=provenance,
                )
            except (RuntimeError, OSError):
                # Preserve any unexpected foreign staging evidence untouched!
                pass
        err_rec["error_phase"] = "pre_publication"
        err_rec["committed_publication_preserved"] = False
        _atomic_write_json(job_path, err_rec)
        return {
            "full_key": full_key,
            "job_key": job_key,
            "variant": variant,
            "resumed": False,
            "status": "error",
            "error_phase": "pre_publication",
            "committed_publication_preserved": False,
            "runtime_sec": float(elapsed),
            "state": "ERROR",
            "error": err_rec["error"],
            "commitment": None,
        }


def _worker_run_text_control_job(task: dict[str, Any]) -> dict[str, Any] | None:
    from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
        get_adversarial_healthcare_r11_sealed_laws,
    )

    law_id = str(task["law_id"])
    draw_idx = int(task["draw_idx"])
    laws_by_id = {lw.law_id: lw for lw in get_adversarial_healthcare_r11_sealed_laws()}
    law = laws_by_id[law_id]
    study, truth = law.sample_draw(draw_idx)
    if not _study_has_ctx_notes(study):
        return None
    return _evaluate_frozen_text_controls(study, truth, law_id=law_id, draw_idx=draw_idx)


# ---------------------------------------------------------------------------
# Strict JSON Equality & Deterministic Key Sets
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
    "overrides",
    "manifest_sha256",
    "oci_tree_sha1",
    "estimator_config_sha256",
    "checkpoint_config_sha256",
    "status",
    "error",
    "traceback",
    "variant",
    "commit_sha",
    "worktree_content_sha256",
    "claim_id",
    "claim_nonce",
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
    "capture_shift_batch_indep",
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
    """Deep copy of scorecard excluding ONLY generated timestamp & local filesystem paths (preserves Gate 6 & hashes!)."""
    out = _strict_rfc8259_loads(json.dumps(sc, allow_nan=False), label="scorecard_copy")
    out.pop("generated_utc", None)
    for k in ("candidate", "baseline", "r10_baseline", "r9_baseline"):
        if isinstance(out.get(k), dict):
            out[k].pop("dir", None)
    if isinstance(out.get("gates"), dict) and isinstance(out["gates"].get("gate6"), dict):
        out["gates"]["gate6"].pop("source_path", None)
        out["gates"]["gate6"].pop("companion_attestations_source_path", None)
    return out


def _strip_text_control_paths(tc: Mapping[str, Any]) -> dict[str, Any]:
    """Strip only local filesystem `tokenizer_source` path before comparing controls (preserving tokenizer_sha256!)."""
    out = _strict_rfc8259_loads(json.dumps(tc, allow_nan=False), label="text_control_copy")
    ts = out.get("tokenizer_surface_controls")
    if isinstance(ts, dict):
        tp = ts.get("tokenizer_provenance")
        if isinstance(tp, dict):
            tp.pop("tokenizer_source", None)
    return out


# ---------------------------------------------------------------------------
# External Hash-Chained Completion Ledger & One-Shot Claim Custody (P1-02F, P2-01F, P2-02F)
# ---------------------------------------------------------------------------


def _suite_claim_paths(claim_root_override: Path | None = None) -> tuple[Path, Path]:
    """Return fixed suite-specific `(claim_path, lock_path)` outside caller output dirs & REPO_ROOT."""
    root = (
        Path(claim_root_override).resolve()
        if claim_root_override is not None
        else _ONE_SHOT_CLAIM_REGISTRY_DIR.resolve()
    )
    return root / f"{SUITE_NAME}.claim.json", root / f"{SUITE_NAME}.claim.lock"


def _suite_ledger_paths(claim_root_override: Path | None = None) -> tuple[Path, Path]:
    """Return fixed external `(ledger_jsonl_path, ledger_head_path)` beside the external claim."""
    claim_path, _ = _suite_claim_paths(claim_root_override)
    return (
        claim_path.parent / f"{SUITE_NAME}.completed_jobs.jsonl",
        claim_path.parent / f"{SUITE_NAME}.ledger_head.json",
    )


def _genesis_ledger_chain_sha256(claim_id: str) -> str:
    return _sha256_bytes(f"genesis|{SUITE_NAME}|{claim_id}".encode("utf-8"))


def _compute_ledger_entry_chain_sha256(prev_chain_sha256: str, entry_without_chain: Mapping[str, Any]) -> str:
    body_sha = _sha256_bytes(_canonical_json_bytes(entry_without_chain))
    return _sha256_bytes(f"{prev_chain_sha256}|{body_sha}".encode("utf-8"))


@dataclass
class _OneShotClaimHandle:
    """Exclusive OS-locked handle (`fcntl.flock`) to the suite-global one-shot execution claim."""

    claim_path: Path
    lock_path: Path
    output_dir: Path
    run_nonce: str
    claim_id: str = ""
    ledger_path: Path | None = None
    ledger_head_path: Path | None = None
    known_run_nonces: list[str] = field(default_factory=list)
    completed_jobs_count: int = 0
    ledger_size_bytes: int = 0
    ledger_sha256: str = _EMPTY_FILE_SHA256
    ledger_chain_sha256: str = ""
    last_recorded_nonce_rank: int = -1
    _lock_fd: int | None = None

    def __post_init__(self) -> None:
        if not self.claim_id:
            self.claim_id = self.run_nonce
        if not self.known_run_nonces:
            self.known_run_nonces = [self.run_nonce]
        if self.ledger_path is None:
            self.ledger_path = self.claim_path.parent / f"{SUITE_NAME}.completed_jobs.jsonl"
        if self.ledger_head_path is None:
            self.ledger_head_path = self.claim_path.parent / f"{SUITE_NAME}.ledger_head.json"
        if not self.ledger_chain_sha256:
            self.ledger_chain_sha256 = _genesis_ledger_chain_sha256(self.claim_id)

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


def _validate_known_run_nonces_for_claim(claim: Mapping[str, Any]) -> list[str]:
    """Authenticate `known_run_nonces` against `[prior_run_nonces...] + [run_nonce]`."""
    run_nonce = claim.get("run_nonce")
    if not isinstance(run_nonce, str) or not _HEX32_RE.match(run_nonce):
        raise ValueError(f"Invalid 32-hex claim.run_nonce={run_nonce!r}")
    rec_hist = claim.get("recovery_history")
    if not isinstance(rec_hist, list):
        raise ValueError("claim.recovery_history must be a list")
    expected_nonces: list[str] = []
    for idx_r, rent in enumerate(rec_hist):
        if not isinstance(rent, Mapping):
            raise ValueError(f"claim.recovery_history[{idx_r}] must be mapping")
        pn = rent.get("prior_run_nonce")
        if not isinstance(pn, str) or not _HEX32_RE.match(pn):
            raise ValueError(f"claim.recovery_history[{idx_r}] invalid prior_run_nonce={pn!r}")
        expected_nonces.append(pn)
    expected_nonces.append(run_nonce)
    if len(set(expected_nonces)) != len(expected_nonces):
        raise ValueError("Duplicate run_nonce detected across claim recovery history")
    known = claim.get("known_run_nonces")
    if not isinstance(known, list) or known != expected_nonces:
        raise ValueError(
            f"claim.known_run_nonces={known!r} disagrees with recovery history + run_nonce {expected_nonces!r}"
        )
    return expected_nonces


def _extract_progress_anchor(doc: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    cnt = doc.get("completed_jobs_count")
    sz = doc.get("completed_jobs_ledger_size_bytes")
    sha = doc.get("completed_jobs_ledger_sha256")
    chn = doc.get("completed_jobs_chain_sha256")
    if not _is_strict_int(cnt) or int(cnt) < 0:
        raise ValueError(f"{label} invalid completed_jobs_count={cnt!r}")
    if not _is_strict_int(sz) or int(sz) < 0:
        raise ValueError(f"{label} invalid completed_jobs_ledger_size_bytes={sz!r}")
    if not isinstance(sha, str) or not _HEX64_RE.match(sha):
        raise ValueError(f"{label} invalid completed_jobs_ledger_sha256={sha!r}")
    if not isinstance(chn, str) or not _HEX64_RE.match(chn):
        raise ValueError(f"{label} invalid completed_jobs_chain_sha256={chn!r}")
    if int(cnt) == 0 and (int(sz) != 0 or sha != _EMPTY_FILE_SHA256):
        raise ValueError(
            f"{label} contradictory zero-count ledger anchor: size={sz}, sha={sha!r}"
        )
    if int(cnt) > 0 and int(sz) == 0:
        raise ValueError(f"{label} positive count={cnt} with zero ledger size")
    return {
        "completed_jobs_count": int(cnt),
        "completed_jobs_ledger_size_bytes": int(sz),
        "completed_jobs_ledger_sha256": sha,
        "completed_jobs_chain_sha256": chn,
    }


def _load_completed_jobs_ledger(
    ledger_path: Path,
    *,
    expected_claim_id: str,
    expected_valid_run_nonces: Sequence[str],
    expected_count: int,
    expected_ledger_sha256: str,
    expected_ledger_size_bytes: int,
    expected_chain_sha256: str,
    allow_one_unanchored_tail: bool = False,
) -> tuple[dict[tuple[str, str, int, str], dict[str, Any]], dict[str, Any]]:
    """P1-02F: Fail-closed loader authenticating completeness, byte SHA-256, hash chain, and run_nonce!

    NEVER returns an empty inventory if `ledger_path` is absent, truncated, or corrupted.
    """
    if not ledger_path.is_file():
        raise RuntimeError(
            f"Refusing recovery/verification: missing external completed-job ledger at {ledger_path} "
            f"(external commitment requires {expected_count} completed job(s), sha={expected_ledger_sha256[:12]})."
        )
    if not isinstance(expected_claim_id, str) or not _HEX32_RE.match(expected_claim_id):
        raise RuntimeError(f"Invalid expected_claim_id={expected_claim_id!r}")
    if not expected_valid_run_nonces or any(
        not isinstance(n, str) or not _HEX32_RE.match(n) for n in expected_valid_run_nonces
    ):
        raise RuntimeError(f"Invalid expected_valid_run_nonces={expected_valid_run_nonces!r}")
    nonce_rank = {n: idx for idx, n in enumerate(expected_valid_run_nonces)}

    raw_bytes = ledger_path.read_bytes()
    if len(raw_bytes) < int(expected_ledger_size_bytes):
        raise RuntimeError(
            f"Refusing recovery/verification: external completed-job ledger {ledger_path} was truncated "
            f"(disk={len(raw_bytes)} bytes < committed={expected_ledger_size_bytes} bytes, "
            f"committed_count={expected_count})."
        )
    if raw_bytes and not raw_bytes.endswith(b"\n"):
        raise RuntimeError(
            f"Corrupt or truncated external completed-job ledger {ledger_path} (missing trailing newline)"
        )

    raw_lines = raw_bytes.splitlines(keepends=True) if raw_bytes else []
    max_allowed = int(expected_count) + (1 if allow_one_unanchored_tail else 0)
    if len(raw_lines) < int(expected_count):
        raise RuntimeError(
            f"Refusing recovery/verification: external completed-job ledger {ledger_path} has only "
            f"{len(raw_lines)} line(s) < externally committed count {expected_count}."
        )
    if len(raw_lines) > max_allowed:
        raise RuntimeError(
            f"Refusing recovery/verification: external completed-job ledger {ledger_path} has "
            f"{len(raw_lines)} line(s) > allowed maximum {max_allowed} (committed={expected_count})."
        )

    entries: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    running_chain = _genesis_ledger_chain_sha256(expected_claim_id)
    last_nonce_rank = 0
    prefix_bytes_len = 0
    prefix_hasher = hashlib.sha256()
    chain_at_expected: str | None = running_chain if int(expected_count) == 0 else None

    for idx_ln, raw_ln_bytes in enumerate(raw_lines):
        if not raw_ln_bytes.strip():
            raise RuntimeError(f"Unexpected blank line {idx_ln} in external ledger {ledger_path}")
        try:
            ent = _strict_rfc8259_loads(
                raw_ln_bytes.decode("utf-8"), label=f"ledger[{idx_ln}] {ledger_path}"
            )
        except Exception as exc:
            raise RuntimeError(f"Malformed JSON at line {idx_ln} in {ledger_path}") from exc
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
        seq_val = ent.get("seq")
        if not _is_strict_int(seq_val) or int(seq_val) != idx_ln + 1:
            raise RuntimeError(
                f"External completed-job ledger sequence mismatch at line {idx_ln}: got {seq_val!r}, expected {idx_ln + 1}"
            )
        rn = ent.get("run_nonce")
        if not isinstance(rn, str) or rn not in nonce_rank:
            raise RuntimeError(
                f"External completed-job ledger unauthorized run_nonce={rn!r} at line {idx_ln}"
            )
        if nonce_rank[rn] < last_nonce_rank:
            raise RuntimeError(
                f"External completed-job ledger non-monotonic run_nonce order at line {idx_ln}"
            )
        last_nonce_rank = nonce_rank[rn]

        prev_c = ent.get("prev_chain_sha256")
        ent_c = ent.get("entry_chain_sha256")
        if prev_c != running_chain:
            raise RuntimeError(
                f"External completed-job ledger broken hash chain at line {idx_ln}: "
                f"prev={prev_c!r} != expected={running_chain!r}"
            )
        ent_no_chain = {k: v for k, v in ent.items() if k != "entry_chain_sha256"}
        recomp_c = _compute_ledger_entry_chain_sha256(running_chain, ent_no_chain)
        if ent_c != recomp_c:
            raise RuntimeError(
                f"External completed-job ledger tampered entry_chain_sha256 at line {idx_ln}"
            )
        running_chain = recomp_c

        for hk in ("job_file_sha256", "commit_file_sha256", "npz_file_sha256", "bundle_sha256"):
            hv = ent.get(hk)
            if not isinstance(hv, str) or not _HEX64_RE.match(hv):
                raise RuntimeError(f"Invalid ledger {hk}={hv!r} at line {idx_ln}")
        parse_canonical_utc_timestamp(ent.get("recorded_utc"), label=f"ledger[{idx_ln}].recorded_utc")
        ck = (
            str(ent["variant"]),
            str(ent["law_id"]),
            int(ent["draw_idx"]),
            str(ent["control_kind"]),
        )
        if ck in entries:
            raise RuntimeError(f"Duplicate ledger entry for {ck} in {ledger_path}")
        entries[ck] = dict(ent)

        if idx_ln < int(expected_count):
            prefix_bytes_len += len(raw_ln_bytes)
            prefix_hasher.update(raw_ln_bytes)
            if idx_ln + 1 == int(expected_count):
                chain_at_expected = running_chain

    if prefix_bytes_len != int(expected_ledger_size_bytes):
        raise RuntimeError(
            f"External completed-job ledger prefix byte length mismatch at count={expected_count}: "
            f"disk={prefix_bytes_len} != committed={expected_ledger_size_bytes}"
        )
    if prefix_hasher.hexdigest() != expected_ledger_sha256:
        raise RuntimeError(
            f"External completed-job ledger prefix SHA-256 mismatch at count={expected_count}: "
            f"disk={prefix_hasher.hexdigest()} != committed={expected_ledger_sha256}"
        )
    if chain_at_expected != expected_chain_sha256:
        raise RuntimeError(
            f"External completed-job ledger chain hash mismatch at count={expected_count}: "
            f"disk={chain_at_expected} != committed={expected_chain_sha256}"
        )

    actual_state = {
        "completed_jobs_count": len(raw_lines),
        "completed_jobs_ledger_size_bytes": len(raw_bytes),
        "completed_jobs_ledger_sha256": _sha256_bytes(raw_bytes),
        "completed_jobs_chain_sha256": running_chain,
        "last_recorded_nonce_rank": int(last_nonce_rank),
    }
    return entries, actual_state


def _verify_ledger_checkpoints_intact(
    output_dir: Path,
    ledger: Mapping[tuple[str, str, int, str], Mapping[str, Any]],
    *,
    expected_claim_id: str,
    expected_valid_run_nonces: Sequence[str],
) -> None:
    """Verify EVERY externally recorded completed job still exists intact in output_dir with exact claim_id & claim_nonce."""
    valid_nonces = set(expected_valid_run_nonces)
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
        job_doc = _strict_rfc8259_loads(job_path.read_text(encoding="utf-8"), label=f"job {job_path}")
        comm_doc = _strict_rfc8259_loads(commit_path.read_text(encoding="utf-8"), label=f"comm {commit_path}")
        ent_nonce = str(ent["run_nonce"])
        if (
            job_doc.get("claim_id") != expected_claim_id
            or comm_doc.get("claim_id") != expected_claim_id
            or job_doc.get("claim_nonce") != ent_nonce
            or comm_doc.get("claim_nonce") != ent_nonce
            or ent_nonce not in valid_nonces
        ):
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: checkpoint claim_id/claim_nonce mismatch for {ck}"
            )


def _write_ledger_head(
    handle: _OneShotClaimHandle, *, updated_utc: str
) -> None:
    assert handle.ledger_head_path is not None
    head_payload = {
        "schema_version": ONE_SHOT_LEDGER_HEAD_SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "claim_id": handle.claim_id,
        "run_nonce": handle.run_nonce,
        "known_run_nonces": list(handle.known_run_nonces),
        "completed_jobs_count": int(handle.completed_jobs_count),
        "completed_jobs_ledger_size_bytes": int(handle.ledger_size_bytes),
        "completed_jobs_ledger_sha256": handle.ledger_sha256,
        "completed_jobs_chain_sha256": handle.ledger_chain_sha256,
        "updated_utc": updated_utc,
    }
    _durable_atomic_write_json(handle.ledger_head_path, head_payload, sanitize=False)


def _record_completed_job_in_ledger(
    handle: _OneShotClaimHandle,
    *,
    job_path: Path,
    commit_path: Path,
    predictions_dir: Path,
    comm: Mapping[str, Any],
) -> dict[str, Any]:
    """P1-02F: Durably append hash-chained job record to external ledger AND update external progress anchor!"""
    if (
        not isinstance(handle, _OneShotClaimHandle)
        or not handle.active
        or handle.ledger_path is None
        or handle.ledger_head_path is None
    ):
        raise RuntimeError("Cannot append completed-job ledger without an active exclusive claim handle")
    npz_path = Path(predictions_dir) / str(comm["npz_file"])
    now_iso = _utc_now_iso()
    seq = int(handle.completed_jobs_count) + 1
    prev_chain = handle.ledger_chain_sha256
    entry_nonce = str(comm.get("claim_nonce") or handle.run_nonce)
    nonce_rank = {nc: i for i, nc in enumerate(handle.known_run_nonces)}
    if entry_nonce not in nonce_rank:
        raise RuntimeError(
            f"Refusing to record job in ledger with unauthorized claim_nonce={entry_nonce!r}"
        )
    if nonce_rank[entry_nonce] < int(handle.last_recorded_nonce_rank):
        raise RuntimeError(
            f"Refusing non-monotonic run_nonce append to external ledger: "
            f"entry_nonce={entry_nonce!r} (rank {nonce_rank[entry_nonce]}) < "
            f"last_recorded_nonce_rank={handle.last_recorded_nonce_rank}"
        )
    entry_body = {
        "schema_version": ONE_SHOT_LEDGER_SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "seq": seq,
        "prev_chain_sha256": prev_chain,
        "claim_id": handle.claim_id,
        "run_nonce": entry_nonce,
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
        "recorded_utc": now_iso,
    }
    entry_chain = _compute_ledger_entry_chain_sha256(prev_chain, entry_body)
    entry = dict(entry_body, entry_chain_sha256=entry_chain)

    _durable_append_jsonl(handle.ledger_path, entry)

    handle.completed_jobs_count = seq
    handle.ledger_chain_sha256 = entry_chain
    handle.ledger_sha256 = _sha256_file(handle.ledger_path)
    handle.ledger_size_bytes = int(handle.ledger_path.stat().st_size)
    handle.last_recorded_nonce_rank = nonce_rank[entry_nonce]

    # Durably commit external progress anchor to ledger_head, external claim, and output_dir mirror!
    _write_ledger_head(handle, updated_utc=now_iso)
    existing = _strict_rfc8259_loads(handle.claim_path.read_text(encoding="utf-8"), label=f"claim {handle.claim_path}")
    if existing.get("status") == "in_progress" and existing.get("run_nonce") == handle.run_nonce:
        updated = dict(existing)
        updated["completed_jobs_count"] = handle.completed_jobs_count
        updated["completed_jobs_ledger_size_bytes"] = handle.ledger_size_bytes
        updated["completed_jobs_ledger_sha256"] = handle.ledger_sha256
        updated["completed_jobs_chain_sha256"] = handle.ledger_chain_sha256
        updated["last_progress_utc"] = now_iso
        _durable_atomic_write_json(handle.claim_path, updated, sanitize=False)
        if handle.output_dir.is_dir():
            _durable_atomic_write_json(
                handle.output_dir / ONE_SHOT_CLAIM_FILENAME, updated, sanitize=False
            )
    return entry


def _validate_ledger_head_metadata(
    head_doc: Any,
    *,
    claim_id: str,
    expected_run_nonce: str | None = None,
    expected_known_run_nonces: Sequence[str] | None = None,
    min_utc: datetime | None = None,
    max_utc: datetime | None = None,
) -> datetime:
    """AUD10-M1-P2-02 + P2 #3: Strictly validate ledger_head.json schema/fields/suite/claim/nonce/timestamp."""
    if not isinstance(head_doc, Mapping):
        raise ValueError("External ledger_head.json must decode to a JSON object")
    extra_keys = sorted(set(head_doc.keys()) - _LEDGER_HEAD_ALLOWED_FIELDS)
    if extra_keys:
        raise ValueError(f"External ledger_head.json contains unexpected extra field(s): {extra_keys}")
    missing_keys = sorted(_LEDGER_HEAD_ALLOWED_FIELDS - set(head_doc.keys()))
    if missing_keys:
        raise ValueError(f"External ledger_head.json missing required field(s): {missing_keys}")
    if head_doc.get("schema_version") != ONE_SHOT_LEDGER_HEAD_SCHEMA_VERSION:
        raise ValueError(
            f"Invalid ledger_head schema_version={head_doc.get('schema_version')!r}"
        )
    if head_doc.get("suite") != SUITE_NAME or head_doc.get("claim_id") != claim_id:
        raise ValueError("External ledger_head suite/claim_id mismatch")
    head_nonce = head_doc.get("run_nonce")
    if not isinstance(head_nonce, str) or not _HEX32_RE.match(head_nonce):
        raise ValueError(f"Invalid ledger_head run_nonce={head_nonce!r}")
    if expected_run_nonce is not None and head_nonce != expected_run_nonce:
        raise ValueError(
            f"External ledger_head run_nonce={head_nonce!r} != claim run_nonce={expected_run_nonce!r}"
        )
    head_known = head_doc.get("known_run_nonces")
    if (
        not isinstance(head_known, list)
        or not head_known
        or not all(isinstance(x, str) and bool(_HEX32_RE.match(x)) for x in head_known)
        or len(set(head_known)) != len(head_known)
    ):
        raise ValueError(f"Invalid ledger_head known_run_nonces={head_known!r}")
    if expected_known_run_nonces is not None and list(head_known) != list(expected_known_run_nonces):
        raise ValueError("External ledger_head known_run_nonces disagrees with claim")
    if head_nonce != head_known[-1]:
        raise ValueError("External ledger_head run_nonce does not match latest known_run_nonces")
    t_upd = parse_canonical_utc_timestamp(head_doc.get("updated_utc"), label="ledger_head.updated_utc")
    if min_utc is not None and t_upd < min_utc:
        raise ValueError("External ledger_head updated_utc precedes claim.claimed_utc")
    if max_utc is not None and t_upd > max_utc:
        raise ValueError("External ledger_head updated_utc exceeds claim.completed_utc")
    return t_upd


def _adopt_unrecorded_prior_checkpoints(
    tasks: Sequence[Mapping[str, Any]],
    *,
    claim_handle: _OneShotClaimHandle,
    ext_ledger: dict[tuple[str, str, int, str], dict[str, Any]],
    predictions_dir: Path,
    provenance: Mapping[str, Any],
    study_digest_resolver: Callable[[str, int, str], str],
    study_identity_resolver: Callable[[str, int, str], tuple[str, str | None, bool, str | None]] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int, str], dict[str, Any]], int, float]:
    """AUD10-M1-P1-01 + AUD10-M1E-P1-01 + AUD10-M1G-P1-01: Synchronously recover, finish publishing,
    validate, and ledger ALL unrecorded prior-nonce checkpoints & committed publication bundles under
    verified exclusive publisher quiescence (`LOCK_EX | LOCK_NB`) BEFORE spawning fresh workers, and
    fail closed on any active surviving publisher or unauthenticated/orphan artifact.
    """
    with _publisher_quiescence_exclusive_guard(
        predictions_dir.parent, remove_lockfile_on_exit=False
    ):
        return _adopt_unrecorded_prior_checkpoints_locked(
            tasks,
            claim_handle=claim_handle,
            ext_ledger=ext_ledger,
            predictions_dir=predictions_dir,
            provenance=provenance,
            study_digest_resolver=study_digest_resolver,
            study_identity_resolver=study_identity_resolver,
        )


def _adopt_unrecorded_prior_checkpoints_locked(
    tasks: Sequence[Mapping[str, Any]],
    *,
    claim_handle: _OneShotClaimHandle,
    ext_ledger: dict[tuple[str, str, int, str], dict[str, Any]],
    predictions_dir: Path,
    provenance: Mapping[str, Any],
    study_digest_resolver: Callable[[str, int, str], str],
    study_identity_resolver: Callable[[str, int, str], tuple[str, str | None, bool, str | None]] | None = None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int, str], dict[str, Any]], int, float]:
    valid_nonces = list(claim_handle.known_run_nonces)
    nonce_rank = {nc: i for i, nc in enumerate(valid_nonces)}
    max_existing_rank = int(claim_handle.last_recorded_nonce_rank)
    for ent in ext_ledger.values():
        rn = str(ent.get("run_nonce") or "")
        if rn in nonce_rank:
            max_existing_rank = max(max_existing_rank, nonce_rank[rn])

    batch_indep_dir = predictions_dir.parent / "batch_indep_predictions"
    staging_root = predictions_dir.parent / JOB_PUBLICATION_STAGING_DIRNAME
    to_adopt: list[tuple[int, int, tuple[str, str, int, str], Path, Path, dict[str, Any]]] = []
    remaining_tasks: list[dict[str, Any]] = []
    for idx_t, task in enumerate(tasks):
        variant = str(task["variant"])
        law_id = str(task["law_id"])
        draw_idx = int(task["draw_idx"])
        control_kind = str(task["control_kind"])
        ck = (variant, law_id, draw_idx, control_kind)
        job_path = Path(task["job_path"])
        commit_path = Path(task["commit_path"])
        full_key = f"{variant}__{law_id}__d{draw_idx}__{control_kind}"
        job_stage_dir = staging_root / full_key
        bundle_path = job_stage_dir / "publication_bundle.json"

        if ck in ext_ledger:
            # AUD10-M1E-P1-01: Already externally ledgered — authenticate EVERY remnant staging entry
            # (including any surviving publication_bundle.json & staged payload copies) against live
            # ledgered artifacts BEFORE cleanup; FAIL CLOSED & preserve evidence on ANY discrepancy!
            if job_stage_dir.exists():
                led_ent = ext_ledger[ck]
                if not (job_path.is_file() and commit_path.is_file()):
                    raise RuntimeError(
                        f"Refusing recovery cleanup for ledgered {full_key}: missing live job/commitment file"
                    )
                live_job_sha = _sha256_file(job_path)
                live_comm_sha = _sha256_file(commit_path)
                if (
                    live_job_sha != str(led_ent["job_file_sha256"])
                    or live_comm_sha != str(led_ent["commit_file_sha256"])
                ):
                    raise RuntimeError(
                        f"Refusing recovery cleanup for ledgered {full_key}: live job/commitment SHA-256 "
                        "disagrees with external ledger"
                    )
                led_job = _strict_rfc8259_loads(job_path.read_text(encoding="utf-8"), label=f"led_job {job_path}")
                led_comm = _strict_rfc8259_loads(commit_path.read_text(encoding="utf-8"), label=f"led_comm {commit_path}")
                led_nonce = str(led_ent["run_nonce"])
                study_digest_led = study_digest_resolver(law_id, draw_idx, control_kind)
                led_npz_name = _safe_artifact_filename(
                    led_comm.get("npz_file"), label=f"{full_key}.ledger.npz_file"
                )
                led_npz_p = (predictions_dir / led_npz_name).resolve()
                led_existing_npzs = _find_existing_prediction_npzs(
                    predictions_dir,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                )
                if (
                    not isinstance(led_job, Mapping)
                    or not isinstance(led_comm, Mapping)
                    or led_job.get("status") != "ok"
                    or led_job.get("claim_id") != claim_handle.claim_id
                    or led_comm.get("claim_id") != claim_handle.claim_id
                    or led_job.get("claim_nonce") != led_nonce
                    or led_comm.get("claim_nonce") != led_nonce
                    or led_job.get("variant") != variant
                    or led_job.get("law_id") != law_id
                    or not _is_strict_int(led_job.get("draw_idx"))
                    or int(led_job["draw_idx"]) != draw_idx
                    or led_job.get("control_kind") != control_kind
                    or led_job.get("commit_sha") != provenance["git_head"]
                    or led_job.get("study_input_digest") != study_digest_led
                    or led_comm.get("variant") != variant
                    or led_comm.get("law_id") != law_id
                    or not _is_strict_int(led_comm.get("draw_idx"))
                    or int(led_comm["draw_idx"]) != draw_idx
                    or led_comm.get("control_kind") != control_kind
                    or led_comm.get("study_input_digest") != study_digest_led
                    or led_comm.get("git_head") != provenance["git_head"]
                    or led_comm.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
                    or not led_npz_p.is_file()
                    or _sha256_file(led_npz_p) != str(led_ent["npz_file_sha256"])
                    or str(led_comm.get("npz_file_sha256") or "") != str(led_ent["npz_file_sha256"])
                    or [p.resolve() for p in led_existing_npzs] != [led_npz_p]
                ):
                    raise RuntimeError(
                        f"Refusing recovery cleanup for ledgered {full_key}: live checkpoint failed "
                        "claim/provenance/ledger authentication"
                    )
                rem_hashes_led_a: dict[str, str] = {
                    led_npz_name: str(led_ent["npz_file_sha256"]),
                    "job.json": live_job_sha,
                    "commitment.json": live_comm_sha,
                }
                pref_name_led_a: str | None = None
                pref_sha_led_a: str | None = None
                bi_led_a = led_job.get("capture_shift_batch_indep")
                led_existing_pref_npzs = (
                    _find_existing_prediction_npzs(
                        batch_indep_dir,
                        variant=variant,
                        law_id=law_id,
                        draw_idx=draw_idx,
                        control_kind="capture_shift_prefix",
                    )
                    if (variant == "round11_unified" and control_kind == "factual")
                    else []
                )
                if isinstance(bi_led_a, Mapping) and isinstance(bi_led_a.get("prefix_artifact"), Mapping):
                    pa_led_a = bi_led_a["prefix_artifact"]
                    pref_name_led_a = _safe_artifact_filename(
                        pa_led_a.get("npz_file"), label=f"{full_key}.ledger.prefix_npz"
                    )
                    pref_sha_led_a = str(pa_led_a.get("npz_file_sha256") or "")
                    pref_p_led_a = (batch_indep_dir / pref_name_led_a).resolve()
                    if (
                        not pref_p_led_a.is_file()
                        or _sha256_file(pref_p_led_a) != pref_sha_led_a
                        or [p.resolve() for p in led_existing_pref_npzs] != [pref_p_led_a]
                    ):
                        raise RuntimeError(
                            f"Refusing recovery cleanup for ledgered {full_key}: capture-shift prefix NPZ missing/tampered"
                        )
                    rem_hashes_led_a[pref_name_led_a] = pref_sha_led_a
                elif led_existing_pref_npzs:
                    raise RuntimeError(
                        f"Refusing recovery cleanup for ledgered {full_key}: unexpected prefix NPZ {led_existing_pref_npzs[0]}"
                    )
                exp_bundle_led_a = _expected_publication_bundle_fields(
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    claim_id=claim_handle.claim_id,
                    claim_nonce=led_nonce,
                    provenance=provenance,
                    study_id=str(led_comm["study_id"]),
                    study_input_digest=study_digest_led,
                    npz_file=led_npz_name,
                    npz_file_sha256=str(led_ent["npz_file_sha256"]),
                    prefix_npz_file=pref_name_led_a,
                    prefix_npz_file_sha256=pref_sha_led_a,
                    job_file_sha256=live_job_sha,
                    commit_file_sha256=live_comm_sha,
                    prediction_digest=str(led_comm["prediction_digest"]),
                    extra_sha256=str(led_comm["extra_sha256"]),
                    bundle_sha256=str(led_comm["bundle_sha256"]),
                    runtime_sec=float(led_comm["runtime_sec"]),
                )
                _cleanup_verified_remnant_stage_dir(
                    job_stage_dir,
                    expected_staged_hashes=rem_hashes_led_a,
                    expected_bundle=exp_bundle_led_a,
                )
            remaining_tasks.append(dict(task))
            continue

        existing_npzs = _find_existing_prediction_npzs(
            predictions_dir,
            variant=variant,
            law_id=law_id,
            draw_idx=draw_idx,
            control_kind=control_kind,
        )
        existing_pref_npzs = (
            _find_existing_prediction_npzs(
                batch_indep_dir,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind="capture_shift_prefix",
            )
            if (variant == "round11_unified" and control_kind == "factual")
            else []
        )
        has_bundle = bundle_path.exists()
        has_job = job_path.exists()
        has_commit = commit_path.exists()

        if has_bundle:
            study_digest = study_digest_resolver(law_id, draw_idx, control_kind)
            _, existing_comm, b_nonce = _authenticate_and_complete_staged_bundle(
                job_stage_dir=job_stage_dir,
                predictions_dir=predictions_dir,
                batch_indep_dir=batch_indep_dir,
                job_path=job_path,
                commit_path=commit_path,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
                expected_claim_id=claim_handle.claim_id,
                nonce_rank=nonce_rank,
                max_existing_rank=max_existing_rank,
                provenance=provenance,
                expected_study_digest=study_digest,
                existing_npzs=existing_npzs,
                existing_pref_npzs=existing_pref_npzs,
            )
            to_adopt.append((nonce_rank[b_nonce], idx_t, ck, job_path, commit_path, existing_comm))
        elif has_job and has_commit:
            if not (job_path.is_file() and commit_path.is_file()):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: incomplete unrecorded checkpoint on disk."
                )
            existing_job = _strict_rfc8259_loads(job_path.read_text(encoding="utf-8"), label=f"job {job_path}")
            existing_comm = _strict_rfc8259_loads(commit_path.read_text(encoding="utf-8"), label=f"comm {commit_path}")
            npz_p = predictions_dir / str(existing_comm.get("npz_file") or "")
            j_nonce = existing_job.get("claim_nonce")
            c_nonce = existing_comm.get("claim_nonce")
            study_digest = study_digest_resolver(law_id, draw_idx, control_kind)
            if (
                existing_job.get("claim_id") != claim_handle.claim_id
                or existing_comm.get("claim_id") != claim_handle.claim_id
                or not isinstance(j_nonce, str)
                or j_nonce != c_nonce
                or j_nonce not in nonce_rank
                or existing_job.get("status") != "ok"
                or existing_job.get("variant") != variant
                or existing_job.get("law_id") != law_id
                or int(existing_job.get("draw_idx", -1)) != draw_idx
                or existing_job.get("control_kind") != control_kind
                or existing_job.get("commit_sha") != provenance["git_head"]
                or existing_job.get("study_input_digest") != study_digest
                or existing_comm.get("variant") != variant
                or existing_comm.get("law_id") != law_id
                or int(existing_comm.get("draw_idx", -1)) != draw_idx
                or existing_comm.get("control_kind") != control_kind
                or existing_comm.get("study_input_digest") != study_digest
                or existing_comm.get("git_head") != provenance["git_head"]
                or existing_comm.get("worktree_content_sha256") != provenance["worktree_content_sha256"]
                or not npz_p.is_file()
                or _sha256_file(npz_p) != existing_comm.get("npz_file_sha256")
                or [p.resolve() for p in existing_npzs] != [npz_p.resolve()]
            ):
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: pre-existing file is not a valid checkpoint "
                    "bound to this claim_id, authorized claim_nonce & provenance."
                )
            bi_chk = existing_job.get("capture_shift_batch_indep")
            if isinstance(bi_chk, Mapping) and isinstance(bi_chk.get("prefix_artifact"), Mapping):
                pref_art_c = bi_chk["prefix_artifact"]
                pref_name_c = _safe_artifact_filename(pref_art_c.get("npz_file"), label=f"{full_key}.prefix_npz")
                pref_p_c = (batch_indep_dir / pref_name_c).resolve()
                if (
                    not pref_p_c.is_file()
                    or _sha256_file(pref_p_c) != str(pref_art_c.get("npz_file_sha256") or "")
                    or [p.resolve() for p in existing_pref_npzs] != [pref_p_c]
                ):
                    raise RuntimeError(
                        f"Refusing recovery for {full_key}: capture-shift prefix NPZ missing/tampered"
                    )
            r_idx = nonce_rank[j_nonce]
            if r_idx < max_existing_rank:
                raise RuntimeError(
                    f"Refusing recovery for {full_key}: unrecorded checkpoint claim_nonce={j_nonce!r} "
                    f"precedes newer nonce already committed to external ledger."
                )
            if job_stage_dir.exists():
                rem_hashes_a: dict[str, str] = {
                    str(existing_comm["npz_file"]): str(existing_comm["npz_file_sha256"]),
                    "job.json": _sha256_file(job_path),
                    "commitment.json": _sha256_file(commit_path),
                }
                if isinstance(bi_chk, Mapping) and isinstance(bi_chk.get("prefix_artifact"), Mapping):
                    pa_a = bi_chk["prefix_artifact"]
                    if isinstance(pa_a.get("npz_file"), str) and isinstance(pa_a.get("npz_file_sha256"), str):
                        rem_hashes_a[pa_a["npz_file"]] = pa_a["npz_file_sha256"]
                _cleanup_verified_remnant_stage_dir(
                    job_stage_dir, expected_staged_hashes=rem_hashes_a
                )
            to_adopt.append((r_idx, idx_t, ck, job_path, commit_path, existing_comm))
        elif has_job and not has_commit:
            study_digest = study_digest_resolver(law_id, draw_idx, control_kind)
            _, existing_comm, j_nonce = _reconstruct_commitment_from_unrecorded_job(
                job_path=job_path,
                commit_path=commit_path,
                predictions_dir=predictions_dir,
                batch_indep_dir=batch_indep_dir,
                job_stage_dir=job_stage_dir,
                variant=variant,
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
                expected_claim_id=claim_handle.claim_id,
                nonce_rank=nonce_rank,
                max_existing_rank=max_existing_rank,
                provenance=provenance,
                expected_study_digest=study_digest,
                existing_npzs=existing_npzs,
                existing_pref_npzs=existing_pref_npzs,
            )
            to_adopt.append((nonce_rank[j_nonce], idx_t, ck, job_path, commit_path, existing_comm))
        elif has_commit or existing_npzs or existing_pref_npzs:
            # AUD10-M1E-P1-01: Bare orphan .npz or commit-without-job MUST fail closed (NEVER requeue/overwrite!).
            raise RuntimeError(
                f"Refusing recovery for {full_key}: unauthenticated/orphan artifact(s) found on disk "
                f"(commit_exists={has_commit}, n_orphan_npz={len(existing_npzs)}, "
                f"n_orphan_prefix_npz={len(existing_pref_npzs)}) without matching publication bundle or job record."
            )
        else:
            if job_stage_dir.exists():
                # Crash happened during Phase-1 staging BEFORE publication_bundle.json commit point
                # and ZERO final artifacts exist anywhere: bounded study-authenticated cleanup only
                # (refuses & preserves any unexpected or wrong-study entry!).
                exp_dig_u = study_digest_resolver(law_id, draw_idx, control_kind)
                exp_sid_u: str | None = None
                exp_pref_sid_u: str | None = None
                exp_allow_pref_u: bool | None = None
                exp_pref_dig_u: str | None = None
                if study_identity_resolver is not None:
                    exp_sid_u, exp_pref_sid_u, exp_allow_pref_u, exp_pref_dig_u = (
                        study_identity_resolver(law_id, draw_idx, control_kind)
                    )
                    if not (variant == "round11_unified" and control_kind == "factual"):
                        exp_allow_pref_u = False
                        exp_pref_sid_u = None
                        exp_pref_dig_u = None
                elif isinstance(task.get("study_id"), str) and str(task["study_id"]).strip():
                    exp_sid_u = str(task["study_id"]).strip()
                    if variant == "round11_unified" and control_kind == "factual":
                        if type(task.get("has_unseen_capture_shift")) is bool:
                            exp_allow_pref_u = bool(task["has_unseen_capture_shift"])
                            if exp_allow_pref_u:
                                exp_pref_sid_u = (
                                    str(task["prefix_study_id"]).strip()
                                    if isinstance(task.get("prefix_study_id"), str)
                                    and str(task["prefix_study_id"]).strip()
                                    else None
                                )
                                exp_pref_dig_u = (
                                    str(task["prefix_study_input_digest"]).strip()
                                    if isinstance(task.get("prefix_study_input_digest"), str)
                                    and str(task["prefix_study_input_digest"]).strip()
                                    else None
                                )
                    else:
                        exp_allow_pref_u = False
                        exp_pref_sid_u = None
                        exp_pref_dig_u = None
                _cleanup_uncommitted_stage_dir(
                    job_stage_dir,
                    variant=variant,
                    law_id=law_id,
                    draw_idx=draw_idx,
                    control_kind=control_kind,
                    study_id=exp_sid_u,
                    prefix_study_id=exp_pref_sid_u,
                    allow_prefix=exp_allow_pref_u,
                    expected_study_digest=exp_dig_u,
                    expected_prefix_study_digest=exp_pref_dig_u,
                    expected_claim_id=claim_handle.claim_id,
                    valid_run_nonces=set(claim_handle.known_run_nonces),
                    expected_provenance=provenance,
                )
            remaining_tasks.append(dict(task))

    if staging_root.is_dir() and not any(staging_root.iterdir()):
        os.rmdir(staging_root)
        _fsync_directory(staging_root.parent)

    to_adopt.sort(key=lambda item: (item[0], item[1]))
    adopted_comms: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    adopted_wall = 0.0
    for _, _, ck, job_path, commit_path, existing_comm in to_adopt:
        ext_ledger[ck] = _record_completed_job_in_ledger(
            claim_handle,
            job_path=job_path,
            commit_path=commit_path,
            predictions_dir=predictions_dir,
            comm=existing_comm,
        )
        adopted_comms[ck] = existing_comm
        adopted_wall += float(existing_comm["runtime_sec"])
    _cleanup_abandoned_install_temp_files(predictions_dir.parent)
    return remaining_tasks, adopted_comms, len(to_adopt), adopted_wall


def _reconcile_external_progress_anchors(
    *,
    claim_doc: Mapping[str, Any],
    head_doc: Mapping[str, Any],
    mirror_doc: Mapping[str, Any],
    claim_id: str,
    claim_claimed_utc: datetime | None = None,
    allow_pending_nonce_turnover: bool = True,
) -> tuple[dict[str, Any], list[str], str | None, bool]:
    """Cross-check claim, external ledger_head, and mirror progress anchors + idempotent nonce turnover (M1b-03, P2 #3).

    Returns `(anchor, effective_known_run_nonces, pending_head_nonce, mirror_needs_repair)`:
      - Enforces strict permitted field set on `ledger_head.json` AND `updated_utc >= claim.claimed_utc` (P2 #3).
      - Recovers idempotently across EVERY durable write boundary during resume (`ledger_head` -> `claim` -> `mirror`)
        when progress anchors are identical and nonce history advances by at most 1 fresh unique 32-hex nonce (M1b-03).
      - Fails closed on ANY unrelated nonce mismatch, >1 nonce jump, tampered progress anchor, or unknown state!
    """
    t_claimed_eff = claim_claimed_utc
    if t_claimed_eff is None:
        try:
            t_claimed_eff = parse_canonical_utc_timestamp(
                claim_doc.get("claimed_utc"), label="claim.claimed_utc"
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

    try:
        t_head = _validate_ledger_head_metadata(
            head_doc,
            claim_id=claim_id,
            expected_run_nonce=None,
            expected_known_run_nonces=None,
            min_utc=t_claimed_eff,
        )
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    if not isinstance(mirror_doc, Mapping):
        raise RuntimeError("Output-dir mirror claim receipt must decode to a JSON object")
    if mirror_doc.get("suite") != SUITE_NAME or mirror_doc.get("claim_id") != claim_id:
        raise RuntimeError("Output-dir mirror claim receipt suite/claim_id mismatch")

    try:
        claim_known = _validate_known_run_nonces_for_claim(claim_doc)
        mirror_known = _validate_known_run_nonces_for_claim(mirror_doc)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    head_known = list(head_doc["known_run_nonces"])

    a_claim = _extract_progress_anchor(claim_doc, label="claim")
    a_head = _extract_progress_anchor(head_doc, label="ledger_head")
    a_mirror = _extract_progress_anchor(mirror_doc, label="mirror_claim")

    anchors = [("claim", a_claim), ("ledger_head", a_head), ("mirror_claim", a_mirror)]
    counts = [a["completed_jobs_count"] for _, a in anchors]
    max_cnt = max(counts)
    min_cnt = min(counts)
    # At most 1 step difference is possible only across a crash boundary during per-job commit!
    if max_cnt - min_cnt > 1:
        raise RuntimeError(
            f"Contradictory progress anchor counts across external claim / ledger_head / mirror: "
            f"{[(lbl, a['completed_jobs_count']) for lbl, a in anchors]}"
        )
    # Any anchors at the SAME count MUST match bit-identically on size, sha256, and chain!
    by_cnt: dict[int, tuple[str, dict[str, Any]]] = {}
    for lbl, a in anchors:
        c = a["completed_jobs_count"]
        if c in by_cnt:
            prev_lbl, prev_a = by_cnt[c]
            if a != prev_a:
                raise RuntimeError(
                    f"Tampered progress anchor: {lbl} disagrees with {prev_lbl} at count={c}"
                )
        else:
            by_cnt[c] = (lbl, a)

    pending_head_nonce: str | None = None
    mirror_needs_repair = False
    if head_known == claim_known and mirror_known == claim_known:
        effective_known = list(claim_known)
    elif allow_pending_nonce_turnover and (
        len(head_known) == len(claim_known) + 1
        and head_known[:-1] == claim_known
        and head_known[-1] not in claim_known
        and mirror_known == claim_known
        and a_head == a_claim == a_mirror
    ):
        # M1b-03 Boundary 1: Interrupted right after `_write_ledger_head`, before `claim_path` replaced!
        # Idempotent recovery adopts `pending_head_nonce` as the next run_nonce (never leaves an orphan nonce!).
        t_last_prog = parse_canonical_utc_timestamp(
            claim_doc.get("last_progress_utc") or claim_doc.get("claimed_utc"),
            label="claim.last_progress_utc",
        )
        if t_head < t_last_prog:
            raise RuntimeError(
                "Refusing recovery: ledger_head.updated_utc precedes claim.last_progress_utc across nonce turnover"
            )
        effective_known = list(head_known)
        pending_head_nonce = head_known[-1]
    elif allow_pending_nonce_turnover and (
        len(claim_known) == len(mirror_known) + 1
        and claim_known[:-1] == mirror_known
        and head_known == claim_known
        and a_head == a_claim == a_mirror
    ):
        # M1b-03 Boundary 2: Interrupted right after `claim_path` replaced, before `mirror_path` replaced!
        # Caller synchronously repairs `mirror_path` to `claim_doc` BEFORE starting any new turnover!
        effective_known = list(claim_known)
        mirror_needs_repair = True
    elif allow_pending_nonce_turnover and (
        len(claim_known) == len(head_known) + 1
        and claim_known[:-1] == head_known
        and mirror_known in (head_known, claim_known)
        and a_head == a_claim == a_mirror
    ):
        # M1b-03 Boundary 3: Interrupted between `claim_path` and `ledger_head` replacement!
        effective_known = list(claim_known)
        mirror_needs_repair = bool(mirror_known != claim_known)
    else:
        raise RuntimeError(
            f"External ledger_head run_nonce={head_doc.get('run_nonce')!r} / "
            f"known_run_nonces disagrees with claim run_nonce={claim_doc.get('run_nonce')!r}"
        )

    # Always anchor against the HIGHEST committed watermark so downward tampering on any single file fails!
    return by_cnt[max_cnt][1], effective_known, pending_head_nonce, mirror_needs_repair


def _acquire_one_shot_execution_claim(
    output_dir: Path,
    *,
    provenance: Mapping[str, Any],
    resume_interrupted_run: bool,
    authorization_record_sha256: str | None = None,
    companion_attestations_sha256: str | None = None,
    _claim_root_override: Path | None = None,
) -> _OneShotClaimHandle:
    """Acquire exclusive suite-global durable one-shot execution claim with anchored ledger (P1-02F, P2-02F)."""
    output_dir_res = Path(output_dir).resolve()
    claim_path, lock_path = _suite_claim_paths(_claim_root_override)
    ledger_path, ledger_head_path = _suite_ledger_paths(_claim_root_override)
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
    quiescence_cm: Any = None

    try:
        if not resume_interrupted_run:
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
                    ex_doc = _strict_rfc8259_loads(
                        claim_path.read_text(encoding="utf-8"), label=f"existing_claim {claim_path}"
                    )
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
            if ledger_path.exists() or ledger_head_path.exists():
                raise RuntimeError(
                    f"Refusing fresh execution: pre-existing ledger or ledger_head found under {claim_root}"
                )

            run_nonce = uuid.uuid4().hex
            genesis_chain = _genesis_ledger_chain_sha256(run_nonce)
            payload = {
                "schema_version": ONE_SHOT_CLAIM_SCHEMA_VERSION,
                "suite": SUITE_NAME,
                "status": "in_progress",
                "output_dir": str(output_dir_res),
                "claim_registry_path": str(claim_path),
                "ledger_path": str(ledger_path),
                "ledger_head_path": str(ledger_head_path),
                "claimed_utc": now_iso,
                "last_progress_utc": now_iso,
                "scoring_locked_utc": None,
                "completed_utc": None,
                "last_resumed_utc": None,
                "interrupted_utc": None,
                "interrupted_reason": None,
                "claim_id": run_nonce,
                "run_nonce": run_nonce,
                "known_run_nonces": [run_nonce],
                "pid": cur_pid,
                "hostname": cur_host,
                "boot_id": cur_boot,
                "recovery_count": 0,
                "recovery_history": [],
                "git_head": str(provenance["git_head"]),
                "worktree_content_sha256": str(provenance["worktree_content_sha256"]),
                "frozen_estimator_commit": str(provenance["frozen_estimator_commit"]),
                "manifest_sha256": str(provenance["adv_r11_sealed_manifest_sha256"]),
                "generator_sha256": str(provenance["adv_r11_sealed_generator_sha256"]),
                "encoder_weights_sha256": str(enc["weights_sha256"]),
                "encoder_tokenizer_bundle_sha256": str(enc["tokenizer_bundle_sha256"]),
                "encoder_tokenizer_json_sha256": str(enc["tokenizer_json_sha256"]),
                "completed_jobs_count": 0,
                "completed_jobs_ledger_size_bytes": 0,
                "completed_jobs_ledger_sha256": _EMPTY_FILE_SHA256,
                "completed_jobs_chain_sha256": genesis_chain,
                "emission_commitments_sha256": None,
                "run_meta_sha256": None,
                "text_controls_sha256": None,
                "gate6_probes_sha256": None,
                "companion_attestations_sha256": companion_attestations_sha256,
                "authorization_record_sha256": authorization_record_sha256,
                "scorecard_sha256": None,
            }
            raw_bytes = (
                json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode("utf-8")
            try:
                fd = os.open(str(claim_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError as exc:
                raise RuntimeError(
                    f"Refusing execution: durable one-shot claim already exists at {claim_path}"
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

            # Atomically create empty immutable completed-job ledger + external ledger_head anchor
            lfd = os.open(str(ledger_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.fsync(lfd)
            finally:
                os.close(lfd)
            _fsync_directory(ledger_path.parent)

            handle = _OneShotClaimHandle(
                claim_path=claim_path,
                lock_path=lock_path,
                output_dir=output_dir_res,
                run_nonce=run_nonce,
                claim_id=run_nonce,
                ledger_path=ledger_path,
                ledger_head_path=ledger_head_path,
                known_run_nonces=[run_nonce],
                completed_jobs_count=0,
                ledger_size_bytes=0,
                ledger_sha256=_EMPTY_FILE_SHA256,
                ledger_chain_sha256=genesis_chain,
                _lock_fd=lock_fd,
            )
            _write_ledger_head(handle, updated_utc=now_iso)
            _durable_mkdir(output_dir_res)
            _durable_atomic_write_json(
                output_dir_res / ONE_SHOT_CLAIM_FILENAME, payload, sanitize=False
            )
            return handle

        # Delimited recovery path for genuinely interrupted runs ONLY (NEVER mkdir output_dir!)
        if not claim_path.is_file():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: no existing suite claim found at {claim_path}"
            )
        if not ledger_head_path.is_file():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: missing external ledger_head commitment at {ledger_head_path}"
            )
        existing = _strict_rfc8259_loads(
            claim_path.read_text(encoding="utf-8"), label=f"claim {claim_path}"
        )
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
        if not output_dir_res.is_dir():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: bound output_dir {output_dir_res} does not exist "
                "or was moved/deleted (cannot recreate empty output directory and re-execute work!)."
            )
        mirror_path = output_dir_res / ONE_SHOT_CLAIM_FILENAME
        if not mirror_path.is_file():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: missing claim mirror receipt at {mirror_path}"
            )
        if (output_dir_res / "scorecard_r11_strict.json").exists():
            raise RuntimeError(
                f"Refusing --resume-interrupted-run: scorecard_r11_strict.json already exists in "
                f"{output_dir_res} (scored results were already released; re-execution prohibited!)."
            )
        for k_chk, exp_v in (
            ("suite", SUITE_NAME),
            ("git_head", str(provenance["git_head"])),
            ("worktree_content_sha256", str(provenance["worktree_content_sha256"])),
            ("frozen_estimator_commit", str(provenance["frozen_estimator_commit"])),
            ("manifest_sha256", str(provenance["adv_r11_sealed_manifest_sha256"])),
            ("generator_sha256", str(provenance["adv_r11_sealed_generator_sha256"])),
            ("encoder_weights_sha256", str(enc["weights_sha256"])),
            ("encoder_tokenizer_bundle_sha256", str(enc["tokenizer_bundle_sha256"])),
            ("encoder_tokenizer_json_sha256", str(enc["tokenizer_json_sha256"])),
        ):
            if str(existing.get(k_chk) or "") != exp_v:
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: claim provenance mismatch on {k_chk}: "
                    f"claim={existing.get(k_chk)!r} vs current={exp_v!r}"
                )
        # ASTRA11-M1-P0-07: Preserve original authorization & companion bindings across interruption/recovery!
        if existing.get("authorization_record_sha256") is not None or authorization_record_sha256 is not None:
            if str(existing.get("authorization_record_sha256") or "") != str(authorization_record_sha256 or ""):
                raise RuntimeError(
                    "Refusing --resume-interrupted-run: claim authorization_record_sha256 mismatch: "
                    f"claim={existing.get('authorization_record_sha256')!r} vs current={authorization_record_sha256!r}"
                )
        if existing.get("companion_attestations_sha256") is not None or companion_attestations_sha256 is not None:
            if str(existing.get("companion_attestations_sha256") or "") != str(companion_attestations_sha256 or ""):
                raise RuntimeError(
                    "Refusing --resume-interrupted-run: claim companion_attestations_sha256 mismatch: "
                    f"claim={existing.get('companion_attestations_sha256')!r} vs current={companion_attestations_sha256!r}"
                )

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
        known_nonces = _validate_known_run_nonces_for_claim(existing)
        t_claimed_ex = parse_canonical_utc_timestamp(
            existing.get("claimed_utc"), label="claim.claimed_utc"
        )
        if prior_status == "interrupted":
            t_int_ex = parse_canonical_utc_timestamp(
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

        # AUD10-M1G-P1-01: Establish cross-attempt publisher quiescence (`LOCK_EX | LOCK_NB`) BEFORE
        # modifying any claim/ledger/mirror anchor or cleaning abandoned installation temp files!
        quiescence_cm = _publisher_quiescence_exclusive_guard(
            output_dir_res, remove_lockfile_on_exit=False
        )
        quiescence_cm.__enter__()

        # P1-02F + M1b-03 + P2 #3: Two-phase crash-safe recovery!
        # Phase 1 durably reconciles any outstanding ledger progress across all 3 anchors (head -> claim -> mirror)
        # AT THE EXISTING NONCE HISTORY (independently restartable across crashes at ANY step).
        # Phase 2 ONLY begins the next nonce turnover once all 3 progress anchors are bit-identical!
        head_doc = _strict_rfc8259_loads(
            ledger_head_path.read_text(encoding="utf-8"), label=f"ledger_head {ledger_head_path}"
        )
        mirror_doc = _strict_rfc8259_loads(
            mirror_path.read_text(encoding="utf-8"), label=f"claim_mirror {mirror_path}"
        )
        anchor, effective_known_nonces, pending_head_nonce, mirror_needs_repair = _reconcile_external_progress_anchors(
            claim_doc=existing,
            head_doc=head_doc,
            mirror_doc=mirror_doc,
            claim_id=claim_id,
            claim_claimed_utc=t_claimed_ex,
            allow_pending_nonce_turnover=True,
        )
        a_claim_pre = _extract_progress_anchor(existing, label="claim")
        a_head_pre = _extract_progress_anchor(head_doc, label="ledger_head")
        a_mirror_pre = _extract_progress_anchor(mirror_doc, label="mirror_claim")
        anchors_pre_sync = bool(a_head_pre == a_claim_pre == a_mirror_pre)
        ext_ledger, actual_ledger_state = _load_completed_jobs_ledger(
            ledger_path,
            expected_claim_id=claim_id,
            expected_valid_run_nonces=effective_known_nonces,
            expected_count=anchor["completed_jobs_count"],
            expected_ledger_sha256=anchor["completed_jobs_ledger_sha256"],
            expected_ledger_size_bytes=anchor["completed_jobs_ledger_size_bytes"],
            expected_chain_sha256=anchor["completed_jobs_chain_sha256"],
            allow_one_unanchored_tail=(pending_head_nonce is None and anchors_pre_sync),
        )
        if pending_head_nonce is not None:
            # Verify zero ledger entries were committed under an uncommitted pending turnover nonce!
            if any(str(ent.get("run_nonce") or "") == pending_head_nonce for ent in ext_ledger.values()):
                raise RuntimeError(
                    f"Refusing recovery: external ledger contains entry under pending turnover nonce {pending_head_nonce!r}"
                )
        _verify_ledger_checkpoints_intact(
            output_dir_res,
            ext_ledger,
            expected_claim_id=claim_id,
            expected_valid_run_nonces=effective_known_nonces,
        )

        # M1b-03 PHASE 1: Synchronously reconcile all 3 progress anchors to `target_progress` (and repair
        # any lagging mirror) at the EXISTING nonce history BEFORE starting Phase 2 nonce turnover!
        target_progress = {
            "completed_jobs_count": int(actual_ledger_state["completed_jobs_count"]),
            "completed_jobs_ledger_size_bytes": int(actual_ledger_state["completed_jobs_ledger_size_bytes"]),
            "completed_jobs_ledger_sha256": str(actual_ledger_state["completed_jobs_ledger_sha256"]),
            "completed_jobs_chain_sha256": str(actual_ledger_state["completed_jobs_chain_sha256"]),
        }
        if pending_head_nonce is None:
            need_prog_reconcile = not (
                a_head_pre == target_progress
                and a_claim_pre == target_progress
                and a_mirror_pre == target_progress
            )
            if need_prog_reconcile:
                reconciled_head = {
                    "schema_version": ONE_SHOT_LEDGER_HEAD_SCHEMA_VERSION,
                    "suite": SUITE_NAME,
                    "claim_id": claim_id,
                    "run_nonce": str(existing["run_nonce"]),
                    "known_run_nonces": list(effective_known_nonces),
                    "completed_jobs_count": target_progress["completed_jobs_count"],
                    "completed_jobs_ledger_size_bytes": target_progress["completed_jobs_ledger_size_bytes"],
                    "completed_jobs_ledger_sha256": target_progress["completed_jobs_ledger_sha256"],
                    "completed_jobs_chain_sha256": target_progress["completed_jobs_chain_sha256"],
                    "updated_utc": now_iso,
                }
                if a_head_pre != target_progress:
                    _durable_atomic_write_json(ledger_head_path, reconciled_head, sanitize=False)
                reconciled_claim = dict(existing)
                reconciled_claim["completed_jobs_count"] = target_progress["completed_jobs_count"]
                reconciled_claim["completed_jobs_ledger_size_bytes"] = target_progress["completed_jobs_ledger_size_bytes"]
                reconciled_claim["completed_jobs_ledger_sha256"] = target_progress["completed_jobs_ledger_sha256"]
                reconciled_claim["completed_jobs_chain_sha256"] = target_progress["completed_jobs_chain_sha256"]
                reconciled_claim["last_progress_utc"] = now_iso
                if a_claim_pre != target_progress:
                    _durable_atomic_write_json(claim_path, reconciled_claim, sanitize=False)
                if a_mirror_pre != target_progress or mirror_needs_repair:
                    _durable_atomic_write_json(mirror_path, reconciled_claim, sanitize=False)
                existing = reconciled_claim
            elif mirror_needs_repair:
                # Prior resume crashed between replacing `claim_path` and `mirror_path` at synchronized progress!
                _durable_atomic_write_json(mirror_path, dict(existing), sanitize=False)

        # M1b-03 PHASE 2: Nonce turnover (now guaranteed to execute with identical progress across all 3 anchors!)
        hist = list(existing.get("recovery_history") or [])
        rec_hist_entry: dict[str, Any] = {
            "recovered_utc": now_iso,
            "prior_run_nonce": prior_nonce,
            "prior_pid": int(prior_pid),
            "prior_hostname": prior_host,
            "evidence": evidence,
        }
        if pending_head_nonce is not None:
            # M1b-03: Idempotently adopt the pending uncommitted `ledger_head` nonce so
            # `known_run_nonces` maintains an exact 1-to-1 bijection with `recovery_history + [run_nonce]`!
            new_nonce = pending_head_nonce
            new_known_nonces = list(effective_known_nonces)
            rec_hist_entry["adopted_pending_turnover_nonce"] = pending_head_nonce
        else:
            new_nonce = uuid.uuid4().hex
            new_known_nonces = list(effective_known_nonces) + [new_nonce]
        hist.append(rec_hist_entry)
        updated = dict(existing)
        updated["status"] = "in_progress"
        updated["recovery_history"] = hist
        updated["recovery_count"] = len(hist)
        updated["last_resumed_utc"] = now_iso
        updated["last_progress_utc"] = now_iso
        updated["interrupted_utc"] = None
        updated["interrupted_reason"] = None
        updated["run_nonce"] = new_nonce
        updated["known_run_nonces"] = new_known_nonces
        updated["pid"] = cur_pid
        updated["hostname"] = cur_host
        updated["boot_id"] = cur_boot
        updated["completed_jobs_count"] = target_progress["completed_jobs_count"]
        updated["completed_jobs_ledger_size_bytes"] = target_progress["completed_jobs_ledger_size_bytes"]
        updated["completed_jobs_ledger_sha256"] = target_progress["completed_jobs_ledger_sha256"]
        updated["completed_jobs_chain_sha256"] = target_progress["completed_jobs_chain_sha256"]

        # Self-check before committing to disk so an invalid nonce history can NEVER be persisted!
        _validate_known_run_nonces_for_claim(updated)

        handle = _OneShotClaimHandle(
            claim_path=claim_path,
            lock_path=lock_path,
            output_dir=output_dir_res,
            run_nonce=new_nonce,
            claim_id=claim_id,
            ledger_path=ledger_path,
            ledger_head_path=ledger_head_path,
            known_run_nonces=new_known_nonces,
            completed_jobs_count=target_progress["completed_jobs_count"],
            ledger_size_bytes=target_progress["completed_jobs_ledger_size_bytes"],
            ledger_sha256=target_progress["completed_jobs_ledger_sha256"],
            ledger_chain_sha256=target_progress["completed_jobs_chain_sha256"],
            last_recorded_nonce_rank=actual_ledger_state["last_recorded_nonce_rank"],
            _lock_fd=lock_fd,
        )
        _write_ledger_head(handle, updated_utc=now_iso)
        _durable_atomic_write_json(claim_path, updated, sanitize=False)
        _durable_atomic_write_json(mirror_path, updated, sanitize=False)

        # M1b-03: Verify the freshly persisted claim, ledger_head, & mirror before releasing handle!
        written_claim = _strict_rfc8259_loads(claim_path.read_text(encoding="utf-8"), label=f"claim {claim_path}")
        written_head = _strict_rfc8259_loads(ledger_head_path.read_text(encoding="utf-8"), label=f"ledger_head {ledger_head_path}")
        written_mirror = _strict_rfc8259_loads(mirror_path.read_text(encoding="utf-8"), label=f"mirror {mirror_path}")
        if written_mirror != written_claim:
            raise RuntimeError("Post-recovery self-check failed: mirror claim disagrees with external claim")
        ver_nonces = _validate_known_run_nonces_for_claim(written_claim)
        _validate_ledger_head_metadata(
            written_head,
            claim_id=claim_id,
            expected_run_nonce=new_nonce,
            expected_known_run_nonces=ver_nonces,
            min_utc=t_claimed_ex,
        )
        _cleanup_abandoned_install_temp_files(output_dir_res)
        if quiescence_cm is not None:
            quiescence_cm.__exit__(None, None, None)
            quiescence_cm = None
        return handle
    except BaseException:
        if quiescence_cm is not None:
            try:
                quiescence_cm.__exit__(*sys.exc_info())
            finally:
                quiescence_cm = None
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            os.close(lock_fd)
        raise


def _mark_one_shot_claim_interrupted(
    handle: _OneShotClaimHandle, *, reason: str
) -> None:
    """Durably record explicit interruption evidence + exact ledger anchor while holding exclusive lock."""
    if not handle.active or not handle.claim_path.is_file():
        return
    existing = _strict_rfc8259_loads(handle.claim_path.read_text(encoding="utf-8"), label=f"claim {handle.claim_path}")
    if (
        not isinstance(existing, Mapping)
        or existing.get("status") != "in_progress"
        or existing.get("run_nonce") != handle.run_nonce
    ):
        return
    now_iso = _utc_now_iso()
    updated = dict(existing)
    updated["status"] = "interrupted"
    updated["interrupted_utc"] = now_iso
    updated["interrupted_reason"] = str(reason)[:500]
    updated["completed_jobs_count"] = int(handle.completed_jobs_count)
    updated["completed_jobs_ledger_size_bytes"] = int(handle.ledger_size_bytes)
    updated["completed_jobs_ledger_sha256"] = handle.ledger_sha256
    updated["completed_jobs_chain_sha256"] = handle.ledger_chain_sha256
    _write_ledger_head(handle, updated_utc=now_iso)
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
    companion_attestations_sha256: str | None = None,
    authorization_record_sha256: str | None = None,
) -> None:
    """Durably transition claim to non-replayable 'scoring_locked' BEFORE releasing scorecard."""
    if not isinstance(handle, _OneShotClaimHandle) or not handle.active:
        raise RuntimeError("Cannot lock one-shot claim without an active exclusive lock handle")
    if not isinstance(emission_commitments_sha256, str) or not _HEX64_RE.match(
        emission_commitments_sha256.strip()
    ):
        raise ValueError(
            f"Invalid emission_commitments_sha256={emission_commitments_sha256!r} for scoring lock"
        )
    existing = _strict_rfc8259_loads(handle.claim_path.read_text(encoding="utf-8"), label=f"claim {handle.claim_path}")
    if existing.get("status") != "in_progress":
        raise RuntimeError(f"Cannot lock claim for scoring in status {existing.get('status')!r}")
    if existing.get("run_nonce") != handle.run_nonce:
        raise RuntimeError("Cannot lock claim for scoring: run_nonce mismatch")
    _finalize_archive_cleanliness_before_scoring(handle.output_dir)
    now_iso = _utc_now_iso()
    meta_p = handle.output_dir / "run_meta.json"
    tc_p = handle.output_dir / "frozen_text_controls.json"
    g6_p = handle.output_dir / "gate6_probes.json"
    ca_p = handle.output_dir / COMPANION_ATTESTATIONS_FILENAME
    auth_p = handle.output_dir / AUTHORIZATION_RECORD_FILENAME
    updated = dict(existing)
    updated["status"] = "scoring_locked"
    updated["scoring_locked_utc"] = now_iso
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
    updated["companion_attestations_sha256"] = (
        companion_attestations_sha256.strip()
        if isinstance(companion_attestations_sha256, str) and companion_attestations_sha256.strip()
        else (_sha256_file(ca_p) if ca_p.is_file() else None)
    )
    updated["authorization_record_sha256"] = (
        authorization_record_sha256.strip()
        if isinstance(authorization_record_sha256, str) and authorization_record_sha256.strip()
        else (_sha256_file(auth_p) if auth_p.is_file() else None)
    )
    updated["completed_jobs_count"] = int(handle.completed_jobs_count)
    updated["completed_jobs_ledger_size_bytes"] = int(handle.ledger_size_bytes)
    updated["completed_jobs_ledger_sha256"] = handle.ledger_sha256
    updated["completed_jobs_chain_sha256"] = handle.ledger_chain_sha256
    _write_ledger_head(handle, updated_utc=now_iso)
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
    companion_attestations_sha256: str | None = None,
    authorization_record_sha256: str | None = None,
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
    existing = _strict_rfc8259_loads(handle.claim_path.read_text(encoding="utf-8"), label=f"claim {handle.claim_path}")
    if existing.get("status") not in ("in_progress", "scoring_locked"):
        raise RuntimeError(f"Cannot complete claim in status {existing.get('status')!r}")
    if existing.get("run_nonce") != handle.run_nonce:
        raise RuntimeError("Cannot complete claim: run_nonce does not match active lock handle")
    _finalize_archive_cleanliness_before_scoring(handle.output_dir)
    now_iso = _utc_now_iso()
    meta_p = handle.output_dir / "run_meta.json"
    tc_p = handle.output_dir / "frozen_text_controls.json"
    g6_p = handle.output_dir / "gate6_probes.json"
    ca_p = handle.output_dir / COMPANION_ATTESTATIONS_FILENAME
    auth_p = handle.output_dir / AUTHORIZATION_RECORD_FILENAME
    sc_p = handle.output_dir / "scorecard_r11_strict.json"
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
    updated["companion_attestations_sha256"] = (
        companion_attestations_sha256.strip()
        if isinstance(companion_attestations_sha256, str) and companion_attestations_sha256.strip()
        else (
            existing.get("companion_attestations_sha256")
            or (_sha256_file(ca_p) if ca_p.is_file() else None)
        )
    )
    updated["authorization_record_sha256"] = (
        authorization_record_sha256.strip()
        if isinstance(authorization_record_sha256, str) and authorization_record_sha256.strip()
        else (
            existing.get("authorization_record_sha256")
            or (_sha256_file(auth_p) if auth_p.is_file() else None)
        )
    )
    updated["scorecard_sha256"] = (
        scorecard_sha256.strip()
        if isinstance(scorecard_sha256, str) and scorecard_sha256.strip()
        else (_sha256_file(sc_p) if sc_p.is_file() else None)
    )
    updated["completed_jobs_count"] = int(handle.completed_jobs_count)
    updated["completed_jobs_ledger_size_bytes"] = int(handle.ledger_size_bytes)
    updated["completed_jobs_ledger_sha256"] = handle.ledger_sha256
    updated["completed_jobs_chain_sha256"] = handle.ledger_chain_sha256
    try:
        _write_ledger_head(handle, updated_utc=now_iso)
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
    exp_frozen_commit: str,
    exp_man: str,
    exp_gen: str | None,
    exp_enc_w: str,
    exp_enc_tok_bundle: str,
    exp_enc_tok_json: str,
    comm_file_sha: str,
    meta_file_sha: str,
    expected_completed_count: int,
    tc_file_sha: str | None = None,
    g6_file_sha: str | None = None,
    ca_file_sha: str | None = None,
    auth_file_sha: str | None = None,
    sc_file_sha: str | None = None,
    expected_claim_sha256: str | None = None,
    claim_root: Path | None = None,
    _claim_root_override: Path | None = None,
) -> tuple[
    bool,
    bool,
    str | None,
    dict[str, Any] | None,
    dict[tuple[str, str, int, str], dict[str, Any]] | None,
    str,
    dict[str, Any] | None,
]:
    """R11-01 + R11-02: Authenticate completed one-shot receipt, native OR relocated external claim + ledger."""
    if claim_root is not None and _claim_root_override is not None:
        raise ValueError("Pass at most one of claim_root or _claim_root_override")
    eff_claim_root = claim_root if claim_root is not None else _claim_root_override
    out_dir_res = Path(output_dir).resolve()
    receipt_path = out_dir_res / ONE_SHOT_CLAIM_FILENAME
    if not receipt_path.is_file():
        if expected_claim_sha256 is not None:
            raise ValueError(
                f"Missing required one-shot execution claim receipt at {receipt_path} "
                f"(expected_claim_sha256={expected_claim_sha256!r})"
            )
        return False, False, None, None, None, "missing", None
    receipt_sha = _sha256_file(receipt_path)
    if expected_claim_sha256 is not None and receipt_sha != expected_claim_sha256.strip():
        raise ValueError(
            f"Pinned one-shot claim SHA-256 mismatch: disk={receipt_sha!r} vs expected={expected_claim_sha256!r}"
        )
    claim = _strict_rfc8259_loads(
        receipt_path.read_text(encoding="utf-8"), label=f"claim_receipt {receipt_path}"
    )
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
    claim_id = claim.get("claim_id")
    if not isinstance(claim_id, str) or not _HEX32_RE.match(claim_id):
        raise ValueError(f"One-shot claim missing or invalid 32-hex claim_id={claim_id!r}")
    known_nonces = _validate_known_run_nonces_for_claim(claim)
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
    t_claimed = parse_canonical_utc_timestamp(claim.get("claimed_utc"), label="claim.claimed_utc")
    t_locked = parse_canonical_utc_timestamp(claim.get("scoring_locked_utc"), label="claim.scoring_locked_utc")
    t_completed = parse_canonical_utc_timestamp(claim.get("completed_utc"), label="claim.completed_utc")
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
        t_rec = parse_canonical_utc_timestamp(
            rent.get("recovered_utc"), label=f"claim.recovery_history[{idx_r}].recovered_utc"
        )
        if t_rec < t_claimed or t_rec > t_completed:
            raise ValueError(
                f"One-shot claim recovery_history[{idx_r}].recovered_utc out of [claimed_utc, completed_utc]"
            )
        if not _is_strict_int(rent.get("prior_pid")) or int(rent["prior_pid"]) <= 0:
            raise ValueError(f"One-shot claim recovery_history[{idx_r}] invalid prior_pid")
        if rent.get("evidence") not in allowed_ev:
            raise ValueError(
                f"One-shot claim recovery_history[{idx_r}] invalid evidence={rent.get('evidence')!r}"
            )
    if int(rec_cnt) > 0:
        t_res = parse_canonical_utc_timestamp(claim.get("last_resumed_utc"), label="claim.last_resumed_utc")
        if t_res < t_claimed or t_res > t_completed:
            raise ValueError("One-shot claim last_resumed_utc out of [claimed_utc, completed_utc]")

    anchor = _extract_progress_anchor(claim, label="claim")
    if anchor["completed_jobs_count"] != int(expected_completed_count):
        raise ValueError(
            f"One-shot claim completed_jobs_count={anchor['completed_jobs_count']} != "
            f"committed jobs {expected_completed_count}"
        )

    checks = [
        ("suite", SUITE_NAME),
        ("git_head", exp_head),
        ("worktree_content_sha256", exp_wt),
        ("frozen_estimator_commit", exp_frozen_commit),
        ("manifest_sha256", exp_man),
        ("encoder_weights_sha256", exp_enc_w),
        ("encoder_tokenizer_bundle_sha256", exp_enc_tok_bundle),
        ("encoder_tokenizer_json_sha256", exp_enc_tok_json),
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
    claim_ca = claim.get("companion_attestations_sha256")
    if ca_file_sha is not None:
        if str(claim_ca or "") != ca_file_sha:
            raise ValueError(
                f"One-shot execution claim companion_attestations_sha256 mismatch: "
                f"claim={claim_ca!r} vs disk={ca_file_sha!r}"
            )
    elif claim_ca is not None:
        raise ValueError(
            f"One-shot execution claim references companion_attestations_sha256={claim_ca!r} "
            f"but {COMPANION_ATTESTATIONS_FILENAME} is missing"
        )
    claim_auth = claim.get("authorization_record_sha256")
    if auth_file_sha is not None:
        if str(claim_auth or "") != auth_file_sha:
            raise ValueError(
                f"One-shot execution claim authorization_record_sha256 mismatch: "
                f"claim={claim_auth!r} vs disk={auth_file_sha!r}"
            )
    elif claim_auth is not None:
        raise ValueError(
            f"One-shot execution claim references authorization_record_sha256={claim_auth!r} "
            f"but {AUTHORIZATION_RECORD_FILENAME} is missing"
        )

    anchored_by_pin = expected_claim_sha256 is not None
    anchored_by_registry = False
    verified_ledger: dict[tuple[str, str, int, str], dict[str, Any]] | None = None
    claim_location_mode = "pinned_only" if anchored_by_pin else "unanchored"
    relocation_binding: dict[str, Any] | None = None

    reg_path, _ = _suite_claim_paths(eff_claim_root)
    reg_ledger_path, reg_head_path = _suite_ledger_paths(eff_claim_root)
    reg_path_res = reg_path.resolve()
    reg_head_res = reg_head_path.resolve()
    reg_ledger_res = reg_ledger_path.resolve()
    if _is_path_inside(reg_path_res, out_dir_res) or _is_path_inside(out_dir_res, reg_path_res.parent):
        raise ValueError(
            f"External claim registry path {reg_path_res} must lie strictly outside output_dir {out_dir_res}"
        )

    # ASTRA11-M1-P0-08: Reconcile ALL 3 original external custody files (claim.json, ledger_head.json,
    # completed_jobs.jsonl) whenever ANY of them exists on disk at a path different from the verified
    # claim root (fail closed on ANY split-brain conflict, symlink, or mismatched bytes!).
    claim_orig_head_raw = claim.get("ledger_head_path")
    claim_orig_ledger_raw = claim.get("ledger_path")
    if not isinstance(claim_orig_head_raw, str) or not claim_orig_head_raw.strip():
        raise ValueError(f"One-shot claim missing or invalid ledger_head_path={claim_orig_head_raw!r}")
    if not isinstance(claim_orig_ledger_raw, str) or not claim_orig_ledger_raw.strip():
        raise ValueError(f"One-shot claim missing or invalid ledger_path={claim_orig_ledger_raw!r}")
    p_claimed_reg = Path(claim_reg_path)
    p_claimed_head = Path(claim_orig_head_raw)
    p_claimed_ledger = Path(claim_orig_ledger_raw)

    if p_claimed_reg.exists() or p_claimed_reg.is_symlink():
        if p_claimed_reg.is_symlink() or not p_claimed_reg.is_file():
            raise ValueError(f"Split-brain conflict: invalid original claim path {p_claimed_reg}")
        if p_claimed_reg.resolve() != reg_path_res:
            orig_sha = _sha256_file(p_claimed_reg)
            orig_doc = _strict_rfc8259_loads(
                p_claimed_reg.read_text(encoding="utf-8"), label=f"orig_claim {p_claimed_reg}"
            )
            if orig_sha != receipt_sha or not _strict_json_equal(orig_doc, dict(claim)):
                raise ValueError(
                    f"Split-brain conflict: original claim path {p_claimed_reg} disagrees with "
                    f"execution receipt {receipt_path}"
                )

    if p_claimed_head.exists() or p_claimed_head.is_symlink():
        if p_claimed_head.is_symlink() or not p_claimed_head.is_file():
            raise ValueError(f"Split-brain conflict: invalid original ledger_head path {p_claimed_head}")
        if p_claimed_head.resolve() != reg_head_res:
            orig_head_doc = _strict_rfc8259_loads(
                p_claimed_head.read_text(encoding="utf-8"), label=f"orig_ledger_head {p_claimed_head}"
            )
            _validate_ledger_head_metadata(
                orig_head_doc,
                claim_id=claim_id,
                expected_run_nonce=str(claim.get("run_nonce") or ""),
                expected_known_run_nonces=known_nonces,
                min_utc=t_claimed,
                max_utc=t_completed,
            )
            if _extract_progress_anchor(orig_head_doc, label="orig_ledger_head") != anchor:
                raise ValueError(
                    f"Split-brain conflict: original ledger_head {p_claimed_head} disagrees with claim anchor"
                )
            if reg_head_res.is_file():
                if _sha256_file(p_claimed_head) != _sha256_file(reg_head_res):
                    raise ValueError(
                        f"Split-brain conflict: original ledger_head {p_claimed_head} bytes disagree "
                        f"with verified relocated ledger_head {reg_head_res}"
                    )

    if p_claimed_ledger.exists() or p_claimed_ledger.is_symlink():
        if p_claimed_ledger.is_symlink() or not p_claimed_ledger.is_file():
            raise ValueError(f"Split-brain conflict: invalid original ledger path {p_claimed_ledger}")
        if p_claimed_ledger.resolve() != reg_ledger_res:
            orig_led_sha = _sha256_file(p_claimed_ledger)
            orig_led_sz = int(p_claimed_ledger.stat().st_size)
            if (
                orig_led_sha != anchor["completed_jobs_ledger_sha256"]
                or orig_led_sz != anchor["completed_jobs_ledger_size_bytes"]
            ):
                raise ValueError(
                    f"Split-brain conflict: original completed_jobs ledger {p_claimed_ledger} disagrees "
                    "with completed claim anchor"
                )
            if reg_ledger_res.is_file() and orig_led_sha != _sha256_file(reg_ledger_res):
                raise ValueError(
                    f"Split-brain conflict: original completed_jobs ledger {p_claimed_ledger} disagrees "
                    f"with verified relocated ledger {reg_ledger_res}"
                )

    if reg_path_res.is_file():
        # R11-01: Require strict byte-identity + strict JSON equality between external claim and receipt!
        reg_sha = _sha256_file(reg_path_res)
        reg_doc = _strict_rfc8259_loads(
            reg_path_res.read_text(encoding="utf-8"), label=f"external_claim {reg_path_res}"
        )
        if reg_sha != receipt_sha or not _strict_json_equal(reg_doc, dict(claim)):
            raise ValueError(
                f"One-shot execution receipt {receipt_path} disagrees with external "
                f"claim registry {reg_path_res} (byte/content mismatch)"
            )
        expected_claim_name = f"{SUITE_NAME}.claim.json"
        if reg_path_res.name != expected_claim_name or p_claimed_reg.name != expected_claim_name:
            raise ValueError(
                f"External claim filename mismatch: reg={reg_path_res.name!r}, "
                f"recorded={p_claimed_reg.name!r}, expected={expected_claim_name!r}"
            )
        # ASTRA11-M1-P0-08 + HG11-P3-P0-01: Bind native mode strictly to execution hostname,
        # exact canonical _ONE_SHOT_CLAIM_REGISTRY_DIR, AND canonical claim/output paths!
        # Any non-canonical/custom claim_root (!= _ONE_SHOT_CLAIM_REGISTRY_DIR) is ALWAYS "relocated"
        # and MUST require --expected-claim-sha256!
        current_hostname = socket.gethostname()
        is_native = bool(
            str(host_val).strip() == current_hostname
            and p_claimed_reg.resolve() == reg_path_res
            and reg_path_res.parent == _ONE_SHOT_CLAIM_REGISTRY_DIR.resolve()
            and Path(claim_out_dir).resolve() == out_dir_res
        )
        if is_native:
            claim_location_mode = "native"
            relocation_binding = None
        else:
            claim_location_mode = "relocated"
            relocation_binding = {
                "relocated": True,
                "original_hostname": str(host_val),
                "verified_hostname": current_hostname,
                "original_output_dir": str(claim_out_dir),
                "verified_output_dir": str(out_dir_res),
                "original_claim_registry_path": str(claim_reg_path),
                "verified_claim_registry_path": str(reg_path_res),
                "original_ledger_path": str(claim.get("ledger_path") or ""),
                "verified_ledger_path": str(reg_ledger_res),
                "original_ledger_head_path": str(claim.get("ledger_head_path") or ""),
                "verified_ledger_head_path": str(reg_head_res),
                "claim_id": str(claim_id),
                "claim_sha256": receipt_sha,
            }

        # P1-02F + R11-01: Authenticate external ledger_head + full completed_jobs.jsonl hash chain
        # in BOTH native AND relocated modes!
        if not reg_head_path.is_file():
            raise ValueError(
                f"Missing external ledger_head commitment {reg_head_path} beside external suite claim ({claim_location_mode})"
            )
        head_doc = _strict_rfc8259_loads(
            reg_head_path.read_text(encoding="utf-8"), label=f"ledger_head {reg_head_path}"
        )
        _validate_ledger_head_metadata(
            head_doc,
            claim_id=claim_id,
            expected_run_nonce=str(claim.get("run_nonce") or ""),
            expected_known_run_nonces=known_nonces,
            min_utc=t_claimed,
            max_utc=t_completed,
        )
        head_anchor = _extract_progress_anchor(head_doc, label="ledger_head")
        if head_anchor != anchor:
            raise ValueError("External ledger_head disagrees with completed claim progress anchor")
        try:
            verified_ledger, _ = _load_completed_jobs_ledger(
                reg_ledger_path,
                expected_claim_id=claim_id,
                expected_valid_run_nonces=known_nonces,
                expected_count=anchor["completed_jobs_count"],
                expected_ledger_sha256=anchor["completed_jobs_ledger_sha256"],
                expected_ledger_size_bytes=anchor["completed_jobs_ledger_size_bytes"],
                expected_chain_sha256=anchor["completed_jobs_chain_sha256"],
                allow_one_unanchored_tail=False,
            )
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        anchored_by_registry = True
    elif claim_root is not None:
        raise ValueError(
            f"Missing external one-shot claim file at {reg_path_res} under explicit --claim-root {claim_root}"
        )

    return (
        True,
        bool(anchored_by_pin or anchored_by_registry),
        receipt_sha,
        dict(claim),
        verified_ledger,
        claim_location_mode,
        relocation_binding,
    )


# ---------------------------------------------------------------------------
# Authoritative Fail-Closed Offline Verifier (`verify_sealed_run`)
# ---------------------------------------------------------------------------


def _verify_capture_shift_prefix_artifact_structural(
    output_dir: Path,
    *,
    rec: Mapping[str, Any],
    comm: Mapping[str, Any],
    pred_npz: CausalPrediction,
    ck: tuple[str, str, int, str],
) -> None:
    """P1-06: Verify capture-shift paired prefix .npz artifact & exact 0.0 batch independence in structural mode."""
    from scripts.swarm import run_r11_dev_sweep as _dev_bi

    variant, law_id, draw_idx, control_kind = ck
    n_q_full = int(comm["n_q"])
    if n_q_full < 2:
        raise ValueError(f"Capture-shift job {ck} has invalid n_q={n_q_full} < 2")
    k_pref_exp = max(1, n_q_full // 2)
    bi_disk = rec.get("capture_shift_batch_indep")
    if not isinstance(bi_disk, Mapping) or not isinstance(bi_disk.get("prefix_artifact"), Mapping):
        raise ValueError(
            f"Missing required capture_shift_batch_indep.prefix_artifact for capture-shift job {ck}"
        )
    if bi_disk.get("k_prefix") != k_pref_exp or isinstance(bi_disk.get("k_prefix"), bool):
        raise ValueError(
            f"Capture-shift prefix k_prefix mismatch for {ck}: got={bi_disk.get('k_prefix')!r}, expected={k_pref_exp}"
        )
    pref_art_d = bi_disk["prefix_artifact"]
    pref_name = str(pref_art_d.get("npz_file") or "")
    if not pref_name or "/" in pref_name or "\\" in pref_name or pref_name in (".", ".."):
        raise ValueError(f"Invalid capture-shift prefix npz_file={pref_name!r} for {ck}")
    batch_dir = (output_dir / "batch_indep_predictions").resolve()
    pref_npz_p = (batch_dir / pref_name).resolve()
    if pref_npz_p.parent != batch_dir or not pref_npz_p.is_file():
        raise ValueError(f"Missing capture-shift prefix NPZ artifact {pref_npz_p} for {ck}")
    fresh_pref_npz_sha = _sha256_file(pref_npz_p)
    if fresh_pref_npz_sha != str(pref_art_d.get("npz_file_sha256") or ""):
        raise ValueError(f"Capture-shift prefix NPZ SHA-256 tamper detected for {ck}")

    full_dig = str(comm["study_input_digest"])
    pref_dig = str(pref_art_d.get("study_input_digest") or "")
    if not _HEX64_RE.match(pref_dig) or pref_dig == full_dig:
        raise ValueError(f"Invalid or duplicate capture-shift prefix study_input_digest for {ck}: {pref_dig!r}")
    if str(bi_disk.get("full_study_input_digest") or "") != full_dig:
        raise ValueError(f"Capture-shift full_study_input_digest mismatch for {ck}")
    if str(bi_disk.get("prefix_study_input_digest") or "") != pref_dig:
        raise ValueError(f"Capture-shift prefix_study_input_digest mismatch for {ck}")

    pred_pref_npz, meta_pref, extra_pref_str = load_r11_prediction_npz(pref_npz_p)
    if (
        meta_pref.get("suite") != SUITE_NAME
        or meta_pref.get("variant") != variant
        or meta_pref.get("law_id") != law_id
        or int(meta_pref.get("draw_idx", -1)) != draw_idx
        or meta_pref.get("control_kind") != "capture_shift_prefix"
        or meta_pref.get("study_id") != comm["study_id"]
        or int(meta_pref.get("seed", -1)) != EXPECTED_SEED
        or meta_pref.get("digest_version") != "v3"
        or int(meta_pref.get("n_q", -1)) != k_pref_exp
        or len(pred_pref_npz.mu0) != k_pref_exp
    ):
        raise ValueError(f"Capture-shift prefix NPZ metadata/shape mismatch for {ck}")

    if rec.get("outcome_type") in ("binary", "continuous", "rmst"):
        hor_v = (rec.get("oracle") or {}).get("horizon")
        pred_pref_npz.validate(
            k_pref_exp,
            str(rec["outcome_type"]),
            horizon=float(hor_v) if hor_v is not None else None,
        )

    fresh_pref_dig = str(
        pred_pref_npz.digest(str(comm["study_id"]), variant, version="v3", strict=True)
    )
    fresh_pref_extra_sha = _sha256_bytes(extra_pref_str.encode("utf-8"))
    fresh_pref_bundle_sha = _prediction_bundle_sha256(fresh_pref_dig, fresh_pref_extra_sha)
    if fresh_pref_dig != str(pref_art_d.get("prediction_digest") or ""):
        raise ValueError(f"Capture-shift prefix prediction_digest mismatch for {ck}")
    if fresh_pref_extra_sha != str(pref_art_d.get("extra_sha256") or ""):
        raise ValueError(f"Capture-shift prefix extra_sha256 mismatch for {ck}")
    if fresh_pref_bundle_sha != str(pref_art_d.get("bundle_sha256") or ""):
        raise ValueError(f"Capture-shift prefix bundle_sha256 mismatch for {ck}")

    fresh_bi = _dev_bi._evaluate_capture_shift_batch_independence(
        pred_npz,
        pred_pref_npz,
        k_prefix=k_pref_exp,
        full_study_input_digest=full_dig,
        prefix_study_input_digest=pref_dig,
    )
    fresh_bi["prefix_artifact"] = dict(pref_art_d)
    ok_bi, msg_bi = _json_values_match(
        bi_disk,
        _json_safe(fresh_bi),
        path=f"{ck}.capture_shift_batch_indep",
        tol=1e-9,
    )
    if not ok_bi:
        raise ValueError(f"Structural capture_shift_batch_indep mismatch/tamper: {msg_bi}")
    if fresh_bi.get("passed") is not True:
        raise ValueError(f"Structural capture_shift_batch_indep failed exact 0.0 check for {ck}")


def verify_sealed_run(
    output_dir: Path,
    *,
    expected_git_head: str | None = None,
    expected_manifest_sha256: Any = _UNSET_PIN,
    expected_generator_sha256: Any = _UNSET_PIN,
    expected_encoder_weights_sha256: Any = _UNSET_PIN,
    expected_encoder_tokenizer_bundle_sha256: Any = _UNSET_PIN,
    expected_encoder_tokenizer_json_sha256: Any = _UNSET_PIN,
    expected_frozen_estimator_commit: Any = _UNSET_PIN,
    expected_commitments_sha256: str | None = None,
    expected_claim_sha256: str | None = None,
    expected_gate6_sha256: str | None = None,
    expected_companion_attestations_sha256: str | None = None,
    expected_auth_record_sha256: str | None = None,
    expected_locked_artifact_sha256s: Mapping[str, str] | None = None,
    expected_job_keys: set[tuple[str, str, int, str]] | None = None,
    expected_total_jobs: Any = _UNSET_PIN,
    require_text_controls: bool = True,
    recompute_scorecard: bool = True,
    oracle_provider: Callable[[str, int, str], tuple[Any, FactualStudy, Any]] | None = None,
    evaluator_fn: Callable[..., dict[str, Any]] | None = None,
    scorer_fn: Callable[..., dict[str, Any]] | None = None,
    text_control_fn: Callable[..., dict[str, Any]] | None = None,
    claim_root: Path | None = None,
    _claim_root_override: Path | None = None,
    write_report: bool = False,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed offline verification of sealed artifacts, commitments, claim identities, and dual-baseline scorecard.

    R9-13: Defaults to strictly READ-ONLY operation (`write_report=False`).
    R11-01: Supports authenticated relocated verification via public `claim_root` + `expected_claim_sha256`
            + byte-identical external claim + `ledger_head.json` + full `completed_jobs.jsonl` hash chain.
    R11-02: Authenticates `companion_attestations.json` end-to-end across claim, run_meta, gate6, and scorecard.
    """
    # P1-07: Anchor n_jobs_expected ONLY to authoritative caller expectation (NEVER untrusted run_meta!)
    if expected_job_keys is not None:
        init_exp_jobs: int | None = len(expected_job_keys)
    elif expected_total_jobs is _UNSET_PIN:
        init_exp_jobs = EXPECTED_TOTAL_JOBS
    elif _is_strict_int(expected_total_jobs):
        init_exp_jobs = int(expected_total_jobs)
    else:
        init_exp_jobs = None
    acct: dict[str, Any] = {
        "schema_version": VERIFICATION_REPORT_SCHEMA_VERSION,
        "verified_utc": _utc_now_iso(),
        "suite": SUITE_NAME,
        "output_dir": str(Path(output_dir)),
        "verification_mode": "failed",
        "claim_location_mode": "unknown",
        "relocation_binding": None,
        "structural_integrity_verified": False,
        "authoritative_sealed_verified": False,
        "scorecard_recomputed": False,
        "full_scorecard_verified": False,
        "verification_failed": False,
        "archive_level_failure": False,
        "metadata_invalid": False,
        "failure_stage": None,
        "failure_reason": None,
        "submitted_run_meta_n_jobs_expected": None,
        "submitted_run_meta_n_errors": None,
        "n_jobs_expected": init_exp_jobs,
        "n_jobs_attempted": 0,
        "n_jobs_committed": 0,
        "n_jobs_validated": 0,
        "n_jobs_oracle_rescored": 0,
        "n_jobs_scored": 0,
        "n_jobs_failed": 0,
        "n_jobs_missing": 0,
        "n_errors": 0,
    }
    try:
        return _verify_sealed_run_impl(
            output_dir,
            expected_git_head=expected_git_head,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_generator_sha256=expected_generator_sha256,
            expected_encoder_weights_sha256=expected_encoder_weights_sha256,
            expected_encoder_tokenizer_bundle_sha256=expected_encoder_tokenizer_bundle_sha256,
            expected_encoder_tokenizer_json_sha256=expected_encoder_tokenizer_json_sha256,
            expected_frozen_estimator_commit=expected_frozen_estimator_commit,
            expected_commitments_sha256=expected_commitments_sha256,
            expected_claim_sha256=expected_claim_sha256,
            expected_gate6_sha256=expected_gate6_sha256,
            expected_companion_attestations_sha256=expected_companion_attestations_sha256,
            expected_auth_record_sha256=expected_auth_record_sha256,
            expected_locked_artifact_sha256s=expected_locked_artifact_sha256s,
            expected_job_keys=expected_job_keys,
            expected_total_jobs=expected_total_jobs,
            require_text_controls=require_text_controls,
            recompute_scorecard=recompute_scorecard,
            oracle_provider=oracle_provider,
            evaluator_fn=evaluator_fn,
            scorer_fn=scorer_fn,
            text_control_fn=text_control_fn,
            claim_root=claim_root,
            _claim_root_override=_claim_root_override,
            write_report=write_report,
            report_out=report_out,
            _acct=acct,
        )
    except SealedVerificationError:
        raise
    except ValueError as exc:
        # P1-07: Conserve strictly mutually exclusive per-job states (scored/validated + failed + missing == expected,
        # attempted <= expected) AND separate archive/scorecard/metadata failures cleanly from failed job counts!
        acct["verified_utc"] = _utc_now_iso()
        acct["verification_mode"] = "failed"
        acct["verification_failed"] = True
        acct["failure_reason"] = str(exc)
        exp_n = acct.get("n_jobs_expected")
        comm_n = int(acct.get("n_jobs_committed", 0))
        val_n = int(acct.get("n_jobs_validated", 0))
        sc_n = int(acct.get("n_jobs_scored", 0))
        raw_att = max(int(acct.get("n_jobs_attempted", 0)), comm_n, val_n, sc_n)
        if _is_strict_int(exp_n):
            exp_i = int(exp_n)
            att_n = min(exp_i, raw_att)
            comm_capped = min(exp_i, comm_n)
            miss_n = max(0, exp_i - att_n)
        else:
            att_n = raw_att
            comm_capped = comm_n
            miss_n = int(acct.get("n_jobs_missing", 0))
        acct["n_jobs_committed"] = comm_capped
        acct["n_jobs_attempted"] = att_n
        acct["n_jobs_missing"] = miss_n
        completed_target = sc_n if recompute_scorecard else val_n
        job_fail_n = max(0, att_n - completed_target)
        acct["n_jobs_failed"] = job_fail_n
        if job_fail_n == 0 and miss_n == 0:
            # All jobs completed validation/rescoring cleanly -> failure is strictly archive/scorecard/metadata-level!
            acct["archive_level_failure"] = True
        elif acct.get("metadata_invalid") is True or acct.get("failure_stage") in (
            "metadata",
            "provenance",
            "commitments",
            "claim",
            "gate6",
            "companion_attestations",
            "authorization_record",
            "text_controls",
            "scorecard",
            "archive",
        ):
            acct["archive_level_failure"] = True
        if report_out is not None:
            _atomic_write_json(Path(report_out), acct, sanitize=False)
        elif write_report:
            _atomic_write_json(Path(output_dir) / "verification_report.json", acct, sanitize=False)
        raise SealedVerificationError(str(exc), accounting=acct) from exc


def _verify_sealed_run_impl(
    output_dir: Path,
    *,
    expected_git_head: str | None = None,
    expected_manifest_sha256: Any = _UNSET_PIN,
    expected_generator_sha256: Any = _UNSET_PIN,
    expected_encoder_weights_sha256: Any = _UNSET_PIN,
    expected_encoder_tokenizer_bundle_sha256: Any = _UNSET_PIN,
    expected_encoder_tokenizer_json_sha256: Any = _UNSET_PIN,
    expected_frozen_estimator_commit: Any = _UNSET_PIN,
    expected_commitments_sha256: str | None = None,
    expected_claim_sha256: str | None = None,
    expected_gate6_sha256: str | None = None,
    expected_companion_attestations_sha256: str | None = None,
    expected_auth_record_sha256: str | None = None,
    expected_locked_artifact_sha256s: Mapping[str, str] | None = None,
    expected_job_keys: set[tuple[str, str, int, str]] | None = None,
    expected_total_jobs: Any = _UNSET_PIN,
    require_text_controls: bool = True,
    recompute_scorecard: bool = True,
    oracle_provider: Callable[[str, int, str], tuple[Any, FactualStudy, Any]] | None = None,
    evaluator_fn: Callable[..., dict[str, Any]] | None = None,
    scorer_fn: Callable[..., dict[str, Any]] | None = None,
    text_control_fn: Callable[..., dict[str, Any]] | None = None,
    claim_root: Path | None = None,
    _claim_root_override: Path | None = None,
    write_report: bool = False,
    report_out: Path | None = None,
    _acct: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if _acct is None:
        _acct = {}
    if expected_manifest_sha256 is _UNSET_PIN:
        expected_manifest_sha256 = EXPECTED_MANIFEST_SHA256
    if expected_generator_sha256 is _UNSET_PIN:
        expected_generator_sha256 = EXPECTED_GENERATOR_SHA256
    if expected_encoder_weights_sha256 is _UNSET_PIN:
        expected_encoder_weights_sha256 = EXPECTED_ENCODER_WEIGHTS_SHA256
    if expected_encoder_tokenizer_bundle_sha256 is _UNSET_PIN:
        expected_encoder_tokenizer_bundle_sha256 = EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256
    if expected_encoder_tokenizer_json_sha256 is _UNSET_PIN:
        expected_encoder_tokenizer_json_sha256 = EXPECTED_ENCODER_TOKENIZER_JSON_SHA256
    if expected_frozen_estimator_commit is _UNSET_PIN:
        expected_frozen_estimator_commit = FROZEN_ESTIMATOR_BASELINE_COMMIT
    if expected_total_jobs is _UNSET_PIN:
        expected_total_jobs = EXPECTED_TOTAL_JOBS
    output_dir = Path(output_dir)
    meta_path = output_dir / "run_meta.json"
    comm_jsonl_path = output_dir / "emission_commitments.jsonl"
    predictions_dir = output_dir / "predictions"
    jobs_root = output_dir / "jobs"
    commits_dir = output_dir / "commitments"

    if not meta_path.is_file():
        raise ValueError(f"Missing required run_meta.json at {meta_path}")
    if not comm_jsonl_path.is_file():
        raise ValueError(f"Missing required emission_commitments.jsonl at {comm_jsonl_path}")
    if not predictions_dir.is_dir():
        raise ValueError(f"Missing required predictions directory at {predictions_dir}")
    _verify_archive_cleanliness(output_dir, allow_missing_core_dirs=False)

    run_meta = _strict_rfc8259_loads(
        meta_path.read_text(encoding="utf-8"), label=f"run_meta {meta_path}"
    )
    if not isinstance(run_meta, Mapping):
        _acct["metadata_invalid"] = True
        _acct["failure_stage"] = "metadata"
        raise ValueError(f"Malformed run_meta.json at {meta_path}")
    # P1-07: Preserve authoritative expected roster count; record submitted metadata separately without EVER
    # adopting untrusted run_meta.n_jobs_expected or run_meta.n_errors into authoritative accounting fields!
    _acct["submitted_run_meta_n_jobs_expected"] = run_meta.get("n_jobs_expected")
    _acct["submitted_run_meta_n_errors"] = run_meta.get("n_errors")
    _acct["failure_stage"] = "metadata"
    try:
        disk_comm_lines = [
            ln for ln in comm_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        _acct["n_jobs_committed"] = len(disk_comm_lines)
        _acct["n_jobs_attempted"] = len(disk_comm_lines)
    except Exception:
        pass
    if run_meta.get("schema_version") != SEALED_RUN_SCHEMA_VERSION:
        _acct["metadata_invalid"] = True
        raise ValueError(f"Invalid run_meta.schema_version={run_meta.get('schema_version')!r}")
    if run_meta.get("suite") != SUITE_NAME:
        _acct["metadata_invalid"] = True
        raise ValueError(f"Invalid run_meta.suite={run_meta.get('suite')!r} != {SUITE_NAME!r}")
    if run_meta.get("blind_sealed_status") != "ACTIVE":
        _acct["metadata_invalid"] = True
        raise ValueError(
            f"Invalid run_meta.blind_sealed_status={run_meta.get('blind_sealed_status')!r}"
        )
    if not _is_strict_int(run_meta.get("seed")) or int(run_meta["seed"]) != EXPECTED_SEED:
        _acct["metadata_invalid"] = True
        raise ValueError(f"Invalid run_meta.seed={run_meta.get('seed')!r}")
    if not _is_strict_int(run_meta.get("n_errors")) or int(run_meta["n_errors"]) != 0:
        _acct["metadata_invalid"] = True
        raise ValueError(
            f"Invalid or non-zero run_meta.n_errors={run_meta.get('n_errors')!r}"
        )
    _acct["failure_stage"] = "provenance"

    prov = run_meta.get("code_provenance")
    prov_ok, prov_reason = verify_clean_frozen_provenance(
        prov,
        expected_git_head=expected_git_head,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_generator_sha256=expected_generator_sha256,
        expected_encoder_weights_sha256=expected_encoder_weights_sha256,
        expected_encoder_tokenizer_bundle_sha256=expected_encoder_tokenizer_bundle_sha256,
        expected_encoder_tokenizer_json_sha256=expected_encoder_tokenizer_json_sha256,
        expected_frozen_estimator_commit=expected_frozen_estimator_commit,
        require_manifest=True,
        require_estimator_tree_match=True,
    )
    if not prov_ok:
        raise ValueError(f"Provenance verification failed: {prov_reason}")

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
    t_st = parse_canonical_utc_timestamp(run_meta.get("run_start_utc"), label="run_meta.run_start_utc")
    t_en = parse_canonical_utc_timestamp(run_meta.get("run_end_utc"), label="run_meta.run_end_utc")
    if t_en < t_st:
        raise ValueError(
            f"Invalid run_meta timestamps: run_end_utc {run_meta['run_end_utc']!r} < run_start_utc {run_meta['run_start_utc']!r}"
        )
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
    exp_oci_tree = str(prov["oci_tree_sha1"])
    exp_frozen_commit = str(prov["frozen_estimator_commit"])
    exp_man = str(prov["adv_r11_sealed_manifest_sha256"])
    exp_gen = prov.get("adv_r11_sealed_generator_sha256")
    exp_enc_w = str(prov["clinical_encoder_provenance"]["weights_sha256"])
    exp_enc_tok_bundle = str(prov["clinical_encoder_provenance"]["tokenizer_bundle_sha256"])
    exp_enc_tok_json = str(prov["clinical_encoder_provenance"]["tokenizer_json_sha256"])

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

    # Parse emission_commitments.jsonl strictly (R9-02 dual tokenizer pins + P2-01F claim_id/claim_nonce + P2-02F UTC)
    _acct["failure_stage"] = "commitments"
    commitments: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    seen_npz_files: set[str] = set()
    comm_claim_ids: set[str] = set()
    raw_lines = [
        ln for ln in comm_jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not raw_lines:
        raise ValueError("emission_commitments.jsonl is empty")
    for idx_ln, line in enumerate(raw_lines):
        ent = _strict_rfc8259_loads(line, label=f"commitment[{idx_ln}] {comm_jsonl_path}")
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
        c_cid = ent.get("claim_id")
        c_cnonce = ent.get("claim_nonce")
        if not isinstance(c_cid, str) or not _HEX32_RE.match(c_cid):
            raise ValueError(f"Commitment line {idx_ln} missing or invalid 32-hex claim_id={c_cid!r}")
        if not isinstance(c_cnonce, str) or not _HEX32_RE.match(c_cnonce):
            raise ValueError(f"Commitment line {idx_ln} missing or invalid 32-hex claim_nonce={c_cnonce!r}")
        comm_claim_ids.add(c_cid)
        parse_canonical_utc_timestamp(ent.get("emitted_utc"), label=f"commitment[{idx_ln}].emitted_utc")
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
            ("encoder_tokenizer_bundle_sha256", exp_enc_tok_bundle),
            ("encoder_tokenizer_json_sha256", exp_enc_tok_json),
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

    if len(comm_claim_ids) != 1:
        raise ValueError(f"Mixed claim_id across emission commitments: {sorted(comm_claim_ids)}")
    single_comm_claim_id = next(iter(comm_claim_ids))

    _acct["n_jobs_committed"] = len(commitments)
    _acct["n_jobs_attempted"] = max(int(_acct.get("n_jobs_attempted", 0)), len(commitments))
    distinct_laws = {ck[1] for ck in commitments}
    distinct_draws = {ck[2] for ck in commitments}
    if (
        not _is_strict_int(run_meta.get("n_jobs_committed"))
        or int(run_meta["n_jobs_committed"]) != len(commitments)
    ):
        _acct["metadata_invalid"] = True
        _acct["failure_stage"] = "metadata"
        raise ValueError(
            f"run_meta.n_jobs_committed={run_meta.get('n_jobs_committed')!r} != {len(commitments)}"
        )
    if (
        not _is_strict_int(run_meta.get("n_jobs_expected"))
        or int(run_meta["n_jobs_expected"]) != len(commitments)
    ):
        _acct["metadata_invalid"] = True
        _acct["failure_stage"] = "metadata"
        raise ValueError(
            f"run_meta.n_jobs_expected={run_meta.get('n_jobs_expected')!r} != {len(commitments)}"
        )
    if _acct.get("n_jobs_expected") is None:
        _acct["n_jobs_expected"] = len(commitments)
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
    elif expected_total_jobs is not None and len(commitments) != int(expected_total_jobs):
        raise ValueError(
            f"Incomplete sealed roster: got {len(commitments)} commitments, expected {expected_total_jobs}"
        )

    # Check Gate 6, companion attestations (R11-02), & text_controls file SHAs early so we authenticate the claim!
    _acct["failure_stage"] = "claim"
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

    ca_path = output_dir / COMPANION_ATTESTATIONS_FILENAME
    ca_file_sha: str | None = _sha256_file(ca_path) if ca_path.is_file() else None
    if expected_companion_attestations_sha256 is not None:
        if ca_file_sha is None:
            raise ValueError(
                f"expected_companion_attestations_sha256={expected_companion_attestations_sha256!r} "
                f"provided but {COMPANION_ATTESTATIONS_FILENAME} is missing"
            )
        if ca_file_sha != expected_companion_attestations_sha256.strip():
            raise ValueError(
                f"Pinned companion_attestations_sha256 mismatch: disk={ca_file_sha!r} "
                f"vs expected={expected_companion_attestations_sha256!r}"
            )
    meta_ca_sha = run_meta.get("companion_attestations_sha256")
    if ca_file_sha is not None:
        if str(meta_ca_sha or "") != ca_file_sha:
            raise ValueError(
                f"run_meta.companion_attestations_sha256 mismatch: meta={meta_ca_sha!r} vs disk={ca_file_sha!r}"
            )
        if g6_file_sha is None:
            raise ValueError(
                f"{COMPANION_ATTESTATIONS_FILENAME} is present on disk without gate6_probes.json"
            )
    elif meta_ca_sha is not None:
        raise ValueError(
            f"run_meta.companion_attestations_sha256={meta_ca_sha!r} present "
            f"but {COMPANION_ATTESTATIONS_FILENAME} is missing"
        )

    auth_path = output_dir / AUTHORIZATION_RECORD_FILENAME
    auth_file_sha: str | None = _sha256_file(auth_path) if auth_path.is_file() else None
    if expected_auth_record_sha256 is not None:
        if auth_file_sha is None:
            raise ValueError(
                f"expected_auth_record_sha256={expected_auth_record_sha256!r} provided "
                f"but {AUTHORIZATION_RECORD_FILENAME} is missing"
            )
        if auth_file_sha != expected_auth_record_sha256.strip():
            raise ValueError(
                f"Pinned authorization_record_sha256 mismatch: disk={auth_file_sha!r} "
                f"vs expected={expected_auth_record_sha256!r}"
            )
    meta_auth_sha = run_meta.get("authorization_record_sha256")
    if auth_file_sha is not None:
        if str(meta_auth_sha or "") != auth_file_sha:
            raise ValueError(
                f"run_meta.authorization_record_sha256 mismatch: meta={meta_auth_sha!r} vs disk={auth_file_sha!r}"
            )
    elif meta_auth_sha is not None:
        raise ValueError(
            f"run_meta.authorization_record_sha256={meta_auth_sha!r} present "
            f"but {AUTHORIZATION_RECORD_FILENAME} is missing"
        )

    tc_path_early = output_dir / "frozen_text_controls.json"
    tc_file_sha_early: str | None = (
        _sha256_file(tc_path_early) if (require_text_controls and tc_path_early.is_file()) else None
    )
    sc_disk_path_top = output_dir / "scorecard_r11_strict.json"
    sc_file_sha = _sha256_file(sc_disk_path_top) if sc_disk_path_top.is_file() else None

    (
        one_shot_claim_verified,
        claim_independently_anchored,
        claim_receipt_sha,
        claim_doc,
        verified_ledger,
        claim_location_mode,
        relocation_binding,
    ) = _verify_one_shot_execution_claim(
        output_dir,
        exp_head=exp_head,
        exp_wt=exp_wt,
        exp_frozen_commit=exp_frozen_commit,
        exp_man=exp_man,
        exp_gen=str(exp_gen) if exp_gen is not None else None,
        exp_enc_w=exp_enc_w,
        exp_enc_tok_bundle=exp_enc_tok_bundle,
        exp_enc_tok_json=exp_enc_tok_json,
        comm_file_sha=comm_file_sha,
        meta_file_sha=meta_file_sha,
        expected_completed_count=len(commitments),
        tc_file_sha=tc_file_sha_early,
        g6_file_sha=g6_file_sha,
        ca_file_sha=ca_file_sha,
        auth_file_sha=auth_file_sha,
        sc_file_sha=sc_file_sha,
        expected_claim_sha256=expected_claim_sha256,
        claim_root=claim_root,
        _claim_root_override=_claim_root_override,
    )
    _acct["claim_location_mode"] = claim_location_mode
    _acct["relocation_binding"] = relocation_binding

    auth_record_doc: dict[str, Any] | None = None
    locked_artifacts_independently_authenticated = False
    if auth_file_sha is not None:
        _acct["failure_stage"] = "authorization_record"
        auth_exp_claim_root = (
            Path(str(claim_doc["claim_registry_path"])).parent
            if isinstance(claim_doc, Mapping) and claim_doc.get("claim_registry_path")
            else None
        )
        auth_exp_out_dir = (
            Path(str(claim_doc["output_dir"]))
            if isinstance(claim_doc, Mapping) and claim_doc.get("output_dir")
            else output_dir
        )
        # ASTRA11-M1-P0-07: Independently authenticate ALL 5 locked artifact digests against
        # immutable git commit `<exp_head>` blobs (and/or explicit expected_locked_artifact_sha256s
        # + code_provenance.locked_artifact_sha256s) — never trusting 4 unverified non-generator hashes!
        git_locked_map = _git_locked_artifact_sha256s_for_commit(exp_head, repo_root=REPO_ROOT)
        eff_locked_expected: dict[str, str] = dict(git_locked_map)
        if expected_locked_artifact_sha256s is not None:
            if set(expected_locked_artifact_sha256s.keys()) != set(_LOCKED_ARTIFACT_RELPATHS.keys()):
                raise ValueError(
                    f"expected_locked_artifact_sha256s keys={sorted(expected_locked_artifact_sha256s.keys())} "
                    f"!= required {sorted(_LOCKED_ARTIFACT_RELPATHS.keys())}"
                )
            for lk_c, lv_c in expected_locked_artifact_sha256s.items():
                lvs = str(lv_c).strip()
                if not _is_nonzero_hex64(lvs):
                    raise ValueError(f"Invalid expected_locked_artifact_sha256s[{lk_c!r}]={lv_c!r}")
                if lk_c in git_locked_map and git_locked_map[lk_c] != lvs:
                    raise ValueError(
                        f"expected_locked_artifact_sha256s[{lk_c!r}]={lvs!r} disagrees with "
                        f"git {exp_head[:12]}:{_LOCKED_ARTIFACT_RELPATHS[lk_c]} SHA-256={git_locked_map[lk_c]!r}"
                    )
                eff_locked_expected[lk_c] = lvs
        if exp_gen is not None:
            exp_gen_s = str(exp_gen).strip()
            if "dgp_generator" in eff_locked_expected and eff_locked_expected["dgp_generator"] != exp_gen_s:
                raise ValueError(
                    f"expected_generator_sha256={exp_gen_s!r} disagrees with git/locked dgp_generator "
                    f"SHA-256={eff_locked_expected['dgp_generator']!r}"
                )
            eff_locked_expected["dgp_generator"] = exp_gen_s
        prov_locked = prov.get("locked_artifact_sha256s")
        if prov_locked is not None:
            if not isinstance(prov_locked, Mapping) or set(prov_locked.keys()) != set(_LOCKED_ARTIFACT_RELPATHS.keys()):
                raise ValueError("code_provenance.locked_artifact_sha256s must be a 5-key mapping")
            for lk_p, lv_p in prov_locked.items():
                if not _is_nonzero_hex64(lv_p):
                    raise ValueError(f"Invalid code_provenance.locked_artifact_sha256s[{lk_p!r}]={lv_p!r}")
                if lk_p in eff_locked_expected and eff_locked_expected[lk_p] != lv_p:
                    raise ValueError(
                        f"code_provenance.locked_artifact_sha256s[{lk_p!r}]={lv_p!r} disagrees with "
                        f"authenticated git/expected SHA-256={eff_locked_expected[lk_p]!r}"
                    )
                eff_locked_expected[lk_p] = str(lv_p)
        locked_artifacts_independently_authenticated = bool(
            set(git_locked_map.keys()) == set(_LOCKED_ARTIFACT_RELPATHS.keys())
            or (
                expected_locked_artifact_sha256s is not None
                and set(expected_locked_artifact_sha256s.keys()) == set(_LOCKED_ARTIFACT_RELPATHS.keys())
            )
        )

        # ASTRA11-M1-P0-07: Validate authorization chronology against ORIGINAL claim acquisition
        # timestamp, run_start_utc, every recovery event, and EVERY completed job timestamp!
        t_claimed_auth = (
            parse_canonical_utc_timestamp(claim_doc.get("claimed_utc"), label="claim.claimed_utc")
            if isinstance(claim_doc, Mapping)
            else None
        )
        auth_record_doc = validate_and_load_authorization_record(
            auth_path,
            expected_git_head=exp_head,
            expected_oci_tree_sha1=exp_oci_tree,
            expected_frozen_estimator_commit=exp_frozen_commit,
            expected_generator_sha256=(str(exp_gen) if exp_gen is not None else None),
            expected_locked_artifact_sha256s=eff_locked_expected if eff_locked_expected else None,
            expected_execution_host=(
                str(claim_doc["hostname"]) if isinstance(claim_doc, Mapping) and claim_doc.get("hostname") else None
            ),
            expected_claim_root=auth_exp_claim_root,
            expected_output_dir=auth_exp_out_dir,
            expected_sha256=auth_file_sha,
            verify_live_artifact_hashes=False,
            check_window_against_utc=t_claimed_auth if t_claimed_auth is not None else t_st,
        )
        auth_dt = parse_canonical_utc_timestamp(
            auth_record_doc.get("authorized_utc"), label="authorization_record.authorized_utc"
        )
        auth_exp_dt = parse_canonical_utc_timestamp(
            auth_record_doc.get("expires_utc"), label="authorization_record.expires_utc"
        )
        if t_claimed_auth is not None:
            if t_claimed_auth < auth_dt or t_claimed_auth >= auth_exp_dt:
                raise ValueError(
                    f"Original claim claimed_utc={claim_doc.get('claimed_utc')!r} lies outside "
                    f"authorization window [{auth_record_doc.get('authorized_utc')!r}, {auth_record_doc.get('expires_utc')!r})"
                )
            if t_st < t_claimed_auth:
                raise ValueError(
                    f"run_meta.run_start_utc={run_meta.get('run_start_utc')!r} precedes original "
                    f"claim.claimed_utc={claim_doc.get('claimed_utc')!r}"
                )
        if t_st < auth_dt or t_st >= auth_exp_dt:
            raise ValueError(
                f"run_meta.run_start_utc={run_meta.get('run_start_utc')!r} lies outside "
                f"authorization window [{auth_record_doc.get('authorized_utc')!r}, {auth_record_doc.get('expires_utc')!r})"
            )
        if isinstance(claim_doc, Mapping):
            for idx_rh, r_ent in enumerate(claim_doc.get("recovery_history") or []):
                if isinstance(r_ent, Mapping) and r_ent.get("recovered_utc") is not None:
                    t_rec_a = parse_canonical_utc_timestamp(
                        r_ent.get("recovered_utc"), label=f"claim.recovery_history[{idx_rh}].recovered_utc"
                    )
                    if t_rec_a < auth_dt or t_rec_a >= auth_exp_dt:
                        raise ValueError(
                            f"Recovery event [{idx_rh}] recovered_utc={r_ent.get('recovered_utc')!r} "
                            "lies outside authorization window"
                        )
        for ck_t, comm_t in sorted(commitments.items()):
            t_emit = parse_canonical_utc_timestamp(
                comm_t.get("emitted_utc"), label=f"commitment[{ck_t}].emitted_utc"
            )
            if t_emit < auth_dt:
                raise ValueError(
                    f"Commitment {ck_t} emitted_utc={comm_t.get('emitted_utc')!r} precedes "
                    f"authorization_record.authorized_utc={auth_record_doc.get('authorized_utc')!r}"
                )
            if t_claimed_auth is not None and t_emit < t_claimed_auth:
                raise ValueError(
                    f"Commitment {ck_t} emitted_utc={comm_t.get('emitted_utc')!r} precedes "
                    f"claim.claimed_utc={claim_doc.get('claimed_utc')!r}"
                )
        if verified_ledger is not None:
            for ck_l, led_t in sorted(verified_ledger.items()):
                t_led = parse_canonical_utc_timestamp(
                    led_t.get("recorded_utc"), label=f"ledger[{ck_l}].recorded_utc"
                )
                if t_led < auth_dt:
                    raise ValueError(
                        f"Ledger entry {ck_l} recorded_utc={led_t.get('recorded_utc')!r} precedes "
                        f"authorization_record.authorized_utc={auth_record_doc.get('authorized_utc')!r}"
                    )
                if t_claimed_auth is not None and t_led < t_claimed_auth:
                    raise ValueError(
                        f"Ledger entry {ck_l} recorded_utc={led_t.get('recorded_utc')!r} precedes "
                        f"claim.claimed_utc={claim_doc.get('claimed_utc')!r}"
                    )

    authorized_claim_id: str | None = None
    authorized_run_nonces: set[str] | None = None
    if claim_doc is not None:
        authorized_claim_id = str(claim_doc["claim_id"])
        authorized_run_nonces = set(claim_doc["known_run_nonces"])
        if single_comm_claim_id != authorized_claim_id:
            raise ValueError(
                f"Emission commitments claim_id={single_comm_claim_id!r} != authenticated claim_id={authorized_claim_id!r}"
            )
        for ck, comm in sorted(commitments.items()):
            cn = str(comm["claim_nonce"])
            if cn not in authorized_run_nonces:
                raise ValueError(
                    f"Commitment {ck} unauthorized claim_nonce={cn!r} not in claim.known_run_nonces"
                )
            if verified_ledger is not None:
                if ck not in verified_ledger:
                    raise ValueError(f"Commitment {ck} absent from authenticated external completed-job ledger")
                led_ent = verified_ledger[ck]
                if cn != str(led_ent["run_nonce"]):
                    raise ValueError(
                        f"Commitment {ck} claim_nonce={cn!r} disagrees with external ledger run_nonce={led_ent['run_nonce']!r}"
                    )

    # Verify exact 1-to-1 bijection with jobs/*.json AND predictions/*.npz (ZERO hidden/temp files!)
    actual_npz_files = {p.name for p in predictions_dir.iterdir()}
    if actual_npz_files != seen_npz_files:
        raise ValueError(
            f"Prediction .npz file bijection mismatch: extra_on_disk={sorted(actual_npz_files - seen_npz_files)[:4]}, "
            f"missing_on_disk={sorted(seen_npz_files - actual_npz_files)[:4]}"
        )
    actual_job_rel_files = {
        f"{vdir.name}/{jf.name}"
        for vdir in jobs_root.iterdir()
        for jf in vdir.iterdir()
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
    if not commits_dir.is_dir():
        raise ValueError(
            f"Missing required individual commitment JSON directory at {commits_dir}"
        )
    actual_commit_files = {p.name for p in commits_dir.iterdir()}
    expected_commit_files = {
        f"{v}__{lid}__d{di}__{ck_str}.json"
        for (v, lid, di, ck_str) in commitments
    }
    missing_commit_files = sorted(expected_commit_files - actual_commit_files)
    if missing_commit_files:
        raise ValueError(
            f"Missing required individual commitment JSON file(s) in commitments/: {missing_commit_files[:4]}"
        )
    extra_commit_files = sorted(actual_commit_files - expected_commit_files)
    if extra_commit_files:
        raise ValueError(
            f"Unexpected extra individual commitment JSON file(s) in commitments/: {extra_commit_files[:4]}"
        )

    cand_records: dict[str, dict[str, Any]] = {}
    base_records: dict[str, dict[str, Any]] = {}
    r10_base_records: dict[str, dict[str, Any]] = {}
    r9_base_records: dict[str, dict[str, Any]] = {}
    preds_by_key: dict[tuple[str, str, int, str], CausalPrediction] = {}
    recs_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    exp_part_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    submitted_note_bearing_factual_studies: dict[str, tuple[str, int]] = {}
    verified_npz_count = 0
    r11_full_arg_validated = 0
    r11_strict_v3_verified = 0
    r11_job_count = 0
    r10_full_arg_validated = 0
    r10_strict_v3_verified = 0
    r10_job_count = 0
    r9_full_arg_validated = 0
    r9_strict_v3_verified = 0
    r9_job_count = 0
    cand_est_cfgs_seen: set[str] = set()
    sum_comm_runtimes = 0.0
    seen_prefix_npz_files: set[str] = set()

    for ck, comm in sorted(commitments.items()):
        variant, law_id, draw_idx, control_kind = ck
        job_key = f"{law_id}__d{draw_idx}__{control_kind}"
        job_path = jobs_root / variant / f"{job_key}.json"
        if not job_path.is_file():
            raise ValueError(f"Missing job JSON for commitment {ck}: {job_path}")
        if verified_ledger is not None:
            led_e = verified_ledger[ck]
            if _sha256_file(job_path) != str(led_e["job_file_sha256"]):
                raise ValueError(f"Job JSON SHA-256 disagrees with authenticated external ledger for {ck}")
        rec = _strict_rfc8259_loads(
            job_path.read_text(encoding="utf-8"), label=f"job {job_path}"
        )
        if not isinstance(rec, Mapping):
            _acct["failure_stage"] = "job_validation"
            raise ValueError(
                f"Malformed job JSON for {ck} at {job_path}: expected JSON object, got {type(rec).__name__}"
            )
        if rec.get("status") != "ok":
            _acct["failure_stage"] = "job_validation"
            _acct["n_errors"] = int(_acct.get("n_errors", 0)) + 1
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
        # P2-01F: Strictly authenticate job-level claim_id AND claim_nonce against commitment & receipt!
        j_cid = rec.get("claim_id")
        j_cnonce = rec.get("claim_nonce")
        if not isinstance(j_cid, str) or j_cid != str(comm["claim_id"]):
            raise ValueError(
                f"Job claim_id mismatch for {ck}: job={j_cid!r} vs commitment={comm['claim_id']!r}"
            )
        if not isinstance(j_cnonce, str) or j_cnonce != str(comm["claim_nonce"]):
            raise ValueError(
                f"Job claim_nonce mismatch for {ck}: job={j_cnonce!r} vs commitment={comm['claim_nonce']!r}"
            )
        if authorized_claim_id is not None and j_cid != authorized_claim_id:
            raise ValueError(
                f"Job claim_id mismatch vs authenticated receipt for {ck}: job={j_cid!r} vs receipt={authorized_claim_id!r}"
            )
        if authorized_run_nonces is not None and j_cnonce not in authorized_run_nonces:
            raise ValueError(
                f"Job claim_nonce unauthorized vs authenticated receipt for {ck}: job={j_cnonce!r}"
            )
        # AUD10-M1-P2-03 + AUD10-M1G-P2-01: Unconditionally require exact individual commitment JSON
        # bijection & equality across BOTH registry-backed and pinned offline verification!
        indiv_comm_p = commits_dir / f"{variant}__{job_key}.json"
        if not indiv_comm_p.is_file():
            raise ValueError(
                f"Missing required individual commitment JSON {indiv_comm_p} for {ck}"
            )
        indiv_comm = _strict_rfc8259_loads(
            indiv_comm_p.read_text(encoding="utf-8"), label=f"commitment {indiv_comm_p}"
        )
        if not _strict_json_equal(indiv_comm, comm):
            raise ValueError(f"Individual commitment JSON disagrees with emission_commitments.jsonl for {ck}")
        if verified_ledger is not None:
            if _sha256_file(indiv_comm_p) != str(verified_ledger[ck]["commit_file_sha256"]):
                raise ValueError(f"Individual commitment JSON SHA-256 disagrees with external ledger for {ck}")

        if type(rec.get("has_ctx_notes")) is not bool:
            raise ValueError(
                f"Job JSON missing strict boolean has_ctx_notes for {ck}: got {rec.get('has_ctx_notes')!r}"
            )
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
        if verified_ledger is not None and fresh_npz_sha != str(verified_ledger[ck]["npz_file_sha256"]):
            raise ValueError(f"NPZ SHA-256 disagrees with external ledger for {ck}")
        pred_npz, meta_npz, extra_str_npz = load_r11_prediction_npz(npz_path)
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

        is_strict = variant in STRICT_V3_VARIANTS
        exp_dver = "v3" if is_strict else "v1"
        if comm["digest_version"] != exp_dver or meta_npz.get("digest_version") != exp_dver:
            raise ValueError(f"Digest version mismatch for {ck}: got {comm['digest_version']!r}")

        fresh_pred_digest = str(
            pred_npz.digest(
                str(comm["study_id"]), variant, version=exp_dver, strict=is_strict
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
        if is_strict:
            if not val_blk.get("validate_ok"):
                raise ValueError(f"{variant} validate_ok is False for {ck}")
            if not val_blk.get("full_arg_validated"):
                raise ValueError(f"{variant} full_arg_validated is False for {ck}")
            if not val_blk.get("strict_digest_ok"):
                raise ValueError(f"{variant} strict_digest_ok is False for {ck}")
            if val_blk.get("state") not in ("S1", "S2", "S3"):
                raise ValueError(f"{variant} invalid state={val_blk.get('state')!r} for {ck}")
            if str(val_blk.get("digest_sha256") or "") != fresh_pred_digest:
                raise ValueError(f"{variant} record digest_sha256 mismatch for {ck}")
            if variant == "round11_unified":
                r11_job_count += 1
                r11_full_arg_validated += 1
                r11_strict_v3_verified += 1
            elif variant == "round10_unified":
                r10_job_count += 1
                r10_full_arg_validated += 1
                r10_strict_v3_verified += 1
            elif variant == "round9_unified":
                r9_job_count += 1
                r9_full_arg_validated += 1
                r9_strict_v3_verified += 1

        dec_blk = rec.get("decision") or {}
        if type(comm.get("abstained")) is not bool or comm["abstained"] is not ab_npz:
            raise ValueError(f"Abstained mismatch or non-boolean type in commitment for {ck}")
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

        # P1-06 + AUD10-M1E-P2-02: Verify paired capture-shift truncated-query prefix NPZ artifact AND
        # rebuild/authenticate checkpoint_config_sha256 (including prefix digest & provenance consistency)
        # during structural-only verification too (so stale checkpoint digests NEVER pass structural checks!).
        from scripts.swarm import run_r11_dev_sweep as _dev_ck_struct

        has_cap_shift_struct = bool(
            variant == "round11_unified"
            and control_kind == "factual"
            and (
                bool((rec.get("oracle") or {}).get("has_unseen_capture_shift", False))
                or "capture_shift_batch_indep" in rec
            )
        )
        if has_cap_shift_struct:
            _verify_capture_shift_prefix_artifact_structural(
                output_dir,
                rec=rec,
                comm=comm,
                pred_npz=pred_npz,
                ck=ck,
            )
            seen_prefix_npz_files.add(
                str(rec["capture_shift_batch_indep"]["prefix_artifact"]["npz_file"])
            )
        if rec.get("manifest_sha256") != exp_man:
            raise ValueError(
                f"Job manifest_sha256 mismatch for {ck}: got {rec.get('manifest_sha256')!r}, expected {exp_man!r}"
            )
        if rec.get("oci_tree_sha1") != exp_oci_tree:
            raise ValueError(
                f"Job oci_tree_sha1 mismatch for {ck}: got {rec.get('oci_tree_sha1')!r}, expected {exp_oci_tree!r}"
            )
        if variant == "v35_base" and rec.get("estimator_config_sha256") != FROZEN_V35_DEFAULT_CONFIG_SHA256:
            raise ValueError(
                f"Job v35_base estimator_config_sha256 mismatch for {ck}: got {rec.get('estimator_config_sha256')!r}"
            )
        if variant == "round9_unified" and rec.get("estimator_config_sha256") != FROZEN_R9_DEFAULT_CONFIG_SHA256:
            raise ValueError(
                f"Job round9_unified estimator_config_sha256 mismatch for {ck}: got {rec.get('estimator_config_sha256')!r}"
            )
        if variant == "round10_unified" and rec.get("estimator_config_sha256") != FROZEN_R10_DEFAULT_CONFIG_SHA256:
            raise ValueError(
                f"Job round10_unified estimator_config_sha256 mismatch for {ck}: got {rec.get('estimator_config_sha256')!r}"
            )
        if variant == "round11_unified":
            ec_r11 = rec.get("estimator_config_sha256")
            if (
                not isinstance(ec_r11, str)
                or not _HEX64_RE.match(ec_r11)
                or ec_r11
                in (
                    FROZEN_V35_DEFAULT_CONFIG_SHA256,
                    FROZEN_R9_DEFAULT_CONFIG_SHA256,
                    FROZEN_R10_DEFAULT_CONFIG_SHA256,
                )
            ):
                raise ValueError(
                    f"Job round11_unified invalid/aliased estimator_config_sha256 for {ck}: {ec_r11!r}"
                )
            if _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256) and ec_r11 != FROZEN_R11_DEFAULT_CONFIG_SHA256:
                raise ValueError(
                    f"Job round11_unified estimator_config_sha256 mismatch for {ck}: got {ec_r11!r}"
                )
            cand_est_cfgs_seen.add(ec_r11)
        if rec.get("overrides") != {}:
            raise ValueError(f"Non-empty overrides on sealed job {ck}: {rec.get('overrides')!r}")
        _dev_ck_struct._verify_record_checkpoint_config_sha256(
            rec,
            label=f"sealed_job[{ck}]",
            require_present=True,
            expect_prefix_digest=has_cap_shift_struct,
        )

        if control_kind == "factual" and rec["has_ctx_notes"] is True:
            submitted_note_bearing_factual_studies[str(comm["study_id"])] = (law_id, draw_idx)

        if variant == "round11_unified":
            cand_records[job_key] = rec
        elif variant == "v35_base":
            base_records[job_key] = rec
        elif variant == "round10_unified":
            r10_base_records[job_key] = rec
        elif variant == "round9_unified":
            r9_base_records[job_key] = rec
        preds_by_key[ck] = pred_npz
        recs_by_key[ck] = rec
        verified_npz_count += 1
        _acct["n_jobs_validated"] = verified_npz_count

    batch_indep_dir_chk = output_dir / "batch_indep_predictions"
    if batch_indep_dir_chk.is_dir():
        actual_pref_files = {p.name for p in batch_indep_dir_chk.iterdir()}
        if actual_pref_files != seen_prefix_npz_files:
            raise ValueError(
                f"Capture-shift prefix .npz bijection mismatch: "
                f"extra_on_disk={sorted(actual_pref_files - seen_prefix_npz_files)[:4]}, "
                f"missing_on_disk={sorted(seen_prefix_npz_files - actual_pref_files)[:4]}"
            )

    meta_sum_wt = float(run_meta["sum_job_wall_time_sec"])
    if not math.isclose(meta_sum_wt, round(sum_comm_runtimes, 2), rel_tol=1e-6, abs_tol=0.02):
        raise ValueError(
            f"Job runtime sum mismatch/tamper: run_meta.sum_job_wall_time_sec={meta_sum_wt} vs "
            f"sum(committed runtime_sec)={round(sum_comm_runtimes, 2)}"
        )

    # Verify frozen_text_controls.json (R9-02: compare single-file tokenizer_json_sha256!)
    tc_verified = False
    tc_oracle_authenticated = False
    tc_count = 0
    tc_by_sid: dict[str, Mapping[str, Any]] = {}
    tc_doc: Mapping[str, Any] | None = None
    if require_text_controls:
        tc_path = output_dir / "frozen_text_controls.json"
        if not tc_path.is_file():
            raise ValueError(f"Missing required frozen_text_controls.json at {tc_path}")
        tc_doc_raw = _strict_rfc8259_loads(
            tc_path.read_text(encoding="utf-8"), label=f"frozen_text_controls {tc_path}"
        )
        if not isinstance(tc_doc_raw, Mapping):
            raise ValueError("frozen_text_controls.json must decode to a JSON object")
        if tc_doc_raw.get("schema_version") != FROZEN_TEXT_CONTROLS_SCHEMA_VERSION:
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
            # R9-02 + AUD10-M1-P2-03: Unconditionally require tokenizer_provenance & exact single-file
            # tokenizer.json SHA-256 on every note-bearing entry whenever require_text_controls=True!
            ts_blk = ent.get("tokenizer_surface_controls")
            tok_prov = (
                ts_blk.get("tokenizer_provenance")
                if isinstance(ts_blk, Mapping)
                else None
            )
            if not isinstance(tok_prov, Mapping):
                raise ValueError(
                    f"frozen_text_controls[{sid_tc}] missing required tokenizer_provenance"
                )
            tok_sha_sub = tok_prov.get("tokenizer_sha256")
            if not isinstance(tok_sha_sub, str):
                raise ValueError(
                    f"frozen_text_controls[{sid_tc}] missing required tokenizer_json_sha256"
                )
            if tok_sha_sub != exp_enc_tok_json:
                raise ValueError(
                    f"frozen_text_controls[{sid_tc}] tokenizer_json_sha256 mismatch: "
                    f"submitted={tok_sha_sub!r} != expected single-file tokenizer.json SHA {exp_enc_tok_json!r}"
                )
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

    if len(cand_est_cfgs_seen) > 1:
        raise ValueError(
            f"Mixed round11_unified estimator_config_sha256 across archive jobs: {sorted(cand_est_cfgs_seen)}"
        )
    cand_est_cfg_single: str | None = (
        next(iter(cand_est_cfgs_seen)) if len(cand_est_cfgs_seen) == 1 else None
    )

    # R11-02: Unconditionally authenticate companion_attestations.json & gate6_probes.json
    # in BOTH structural-only AND full oracle-rescore modes!
    from scripts.swarm import run_r11_dev_sweep as _dev_g6_auth

    ca_authenticated_doc: dict[str, Any] | None = None
    g6_authenticated_disk: dict[str, Any] | None = None
    if ca_file_sha is not None:
        _acct["failure_stage"] = "companion_attestations"
        ca_authenticated_doc = _dev_g6_auth.validate_and_load_companion_attestations(
            ca_path,
            expected_commit_sha=exp_head,
            expected_oci_tree_sha1=exp_oci_tree,
            expected_estimator_config_sha256=cand_est_cfg_single,
            expected_variant="round11_unified",
            expected_sha256=ca_file_sha,
        )
    if g6_path.is_file():
        _acct["failure_stage"] = "gate6"
        g6_authenticated_disk = _dev_g6_auth._load_gate6_json(
            g6_path,
            expected_commit_sha=exp_head,
            expected_variant="round11_unified",
            expected_oci_tree_sha1=exp_oci_tree,
            expected_estimator_config_sha256=cand_est_cfg_single,
            expected_companion_attestations_sha256=ca_file_sha,
            verified_companion_attestations=ca_authenticated_doc,
        )
        if ca_authenticated_doc is not None:
            if g6_authenticated_disk.get("promotion_evidence") != ca_authenticated_doc["promotion_evidence"]:
                raise ValueError(
                    f"gate6_probes.json promotion_evidence={g6_authenticated_disk.get('promotion_evidence')!r} "
                    f"disagrees with authenticated {COMPANION_ATTESTATIONS_FILENAME} "
                    f"{ca_authenticated_doc['promotion_evidence']!r}"
                )
        else:
            if g6_authenticated_disk.get("companion_attestations_sha256") is not None:
                raise ValueError(
                    f"gate6_probes.json references companion_attestations_sha256="
                    f"{g6_authenticated_disk.get('companion_attestations_sha256')!r} "
                    f"but {COMPANION_ATTESTATIONS_FILENAME} is missing"
                )
            promo_ev_unauth = g6_authenticated_disk.get("promotion_evidence")
            promo_ev_vals = promo_ev_unauth.values() if isinstance(promo_ev_unauth, Mapping) else ()
            if (
                g6_authenticated_disk.get("promotion_evidence_complete") is True
                or any(v is not None for v in promo_ev_vals)
            ):
                raise ValueError(
                    f"gate6_probes.json claims unauthenticated promotion_evidence={promo_ev_unauth!r} "
                    f"(promotion_evidence_complete={g6_authenticated_disk.get('promotion_evidence_complete')!r}) "
                    f"without archived {COMPANION_ATTESTATIONS_FILENAME}"
                )

    scorecard_recomputed = False
    full_scorecard_verified = False
    oracle_rescore_verified = False
    oracle_rescored_count = 0
    oracle_rescore_full_arg_count = 0
    scorecard_summary: dict[str, Any] | None = None
    if recompute_scorecard:
        sealed_laws_for_score: tuple[Any, ...] | None = None
        eval_fn_eff = evaluator_fn
        prov_fn_eff = oracle_provider
        if prov_fn_eff is None:
            from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
                get_adversarial_healthcare_r11_sealed_laws,
            )

            sealed_laws_for_score = tuple(get_adversarial_healthcare_r11_sealed_laws())
            canonical_keys: set[tuple[str, str, int, str]] = set()
            for v_c in EXPECTED_VARIANTS:
                for lw_c in sealed_laws_for_score:
                    for d_c in lw_c.draws:
                        canonical_keys.add((v_c, lw_c.law_id, int(d_c), "factual"))
            for lw_c in sealed_laws_for_score:
                if _law_has_numeric_ablations(lw_c):
                    for d_c in lw_c.draws:
                        for ctrl_c in EXPECTED_NUMERIC_ABLATION_CONTROLS:
                            canonical_keys.add(("round11_unified", lw_c.law_id, int(d_c), ctrl_c))
            if len(canonical_keys) != EXPECTED_TOTAL_JOBS:
                raise ValueError(
                    f"Canonical roster size {len(canonical_keys)} != EXPECTED_TOTAL_JOBS {EXPECTED_TOTAL_JOBS}"
                )
            if expected_job_keys is not None and set(expected_job_keys) != canonical_keys:
                raise ValueError(
                    f"Caller-supplied expected_job_keys does not match canonical {EXPECTED_TOTAL_JOBS}-job {SUITE_NAME} roster"
                )
            if set(commitments.keys()) != canonical_keys:
                miss_c = sorted(canonical_keys - set(commitments.keys()))
                extra_c = sorted(set(commitments.keys()) - canonical_keys)
                raise ValueError(
                    f"Canonical {SUITE_NAME} roster mismatch: missing={miss_c[:5]} (n={len(miss_c)}), "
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
                    law_id=lid,
                    control_kind=ctrl_k,
                    draw_idx=di,
                )
                return lw_o, st_ctrl, tr_o

            prov_fn_eff = _default_oracle_provider

        if eval_fn_eff is None:
            from scripts.swarm import run_r11_dev_sweep as dev_adj

            eval_fn_eff = dev_adj._evaluate_single_prediction

        fresh_cand_records: dict[str, dict[str, Any]] = {}
        fresh_base_records: dict[str, dict[str, Any]] = {}
        fresh_r10_base_records: dict[str, dict[str, Any]] = {}
        fresh_r9_base_records: dict[str, dict[str, Any]] = {}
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
            fresh_has_notes = bool(_study_has_ctx_notes(st_o))
            if rec_disk.get("has_ctx_notes") is not fresh_has_notes:
                raise ValueError(
                    f"Oracle has_ctx_notes mismatch for {ck}: disk={rec_disk.get('has_ctx_notes')!r} vs fresh={fresh_has_notes!r}"
                )
            if control_kind == "factual" and fresh_has_notes:
                oracle_note_bearing_studies[str(st_o.study_id)] = (law_id, draw_idx, st_o, tr_o)

            if variant in STRICT_V3_VARIANTS:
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
            fresh_rec["overrides"] = {}
            fresh_rec["manifest_sha256"] = exp_man
            fresh_rec["oci_tree_sha1"] = exp_oci_tree
            if variant == "v35_base":
                fresh_est_cfg = FROZEN_V35_DEFAULT_CONFIG_SHA256
            elif variant == "round9_unified":
                fresh_est_cfg = FROZEN_R9_DEFAULT_CONFIG_SHA256
            elif variant == "round10_unified":
                fresh_est_cfg = FROZEN_R10_DEFAULT_CONFIG_SHA256
            elif variant == "round11_unified" and _HEX64_RE.match(FROZEN_R11_DEFAULT_CONFIG_SHA256):
                fresh_est_cfg = FROZEN_R11_DEFAULT_CONFIG_SHA256
            else:
                from scripts.swarm import run_r11_dev_sweep as _dev_cfg_s

                live_cand_cfg = _dev_cfg_s._live_candidate_config_sha256({})
                bcfg_prov = prov.get("baseline_config_provenance") if isinstance(prov.get("baseline_config_provenance"), Mapping) else {}
                prov_cand_cfg = bcfg_prov.get("round11_unified_default_config_sha256")
                if live_cand_cfg is not None:
                    fresh_est_cfg = live_cand_cfg
                elif isinstance(prov_cand_cfg, str) and _HEX64_RE.match(prov_cand_cfg):
                    fresh_est_cfg = prov_cand_cfg
                else:
                    disk_ec = rec_disk.get("estimator_config_sha256")
                    if (
                        not isinstance(disk_ec, str)
                        or not _HEX64_RE.match(disk_ec)
                        or disk_ec
                        in (
                            FROZEN_V35_DEFAULT_CONFIG_SHA256,
                            FROZEN_R9_DEFAULT_CONFIG_SHA256,
                            FROZEN_R10_DEFAULT_CONFIG_SHA256,
                        )
                    ):
                        raise ValueError(
                            f"Missing or invalid candidate estimator_config_sha256 for {ck}: {disk_ec!r}"
                        )
                    fresh_est_cfg = str(disk_ec)
            fresh_rec["estimator_config_sha256"] = fresh_est_cfg
            fresh_rec["study_id"] = str(st_o.study_id)
            fresh_rec["error"] = None
            fresh_rec["traceback"] = None
            fresh_rec["has_ctx_notes"] = fresh_has_notes
            fresh_rec["runtime_sec"] = float(comm["runtime_sec"])
            fresh_rec["prediction_artifact"] = exp_part_by_key[ck]
            fresh_rec["worktree_content_sha256"] = exp_wt
            fresh_rec["claim_id"] = str(comm["claim_id"])
            fresh_rec["claim_nonce"] = str(comm["claim_nonce"])
            pref_dig_fresh = ""
            if (
                variant == "round11_unified"
                and bool(getattr(lw_o, "has_unseen_capture_shift", False))
                and control_kind == "factual"
                and st_o.n_q >= 2
            ):
                # P1-06: Independently authenticate paired truncated-query .npz & recompute batch independence!
                from scripts.swarm import run_r11_dev_sweep as _dev_bi

                bi_disk = rec_disk.get("capture_shift_batch_indep")
                if not isinstance(bi_disk, Mapping) or not isinstance(bi_disk.get("prefix_artifact"), Mapping):
                    raise ValueError(
                        f"Missing required capture_shift_batch_indep.prefix_artifact for capture-shift job {ck}"
                    )
                pref_art_d = bi_disk["prefix_artifact"]
                k_pref_o = max(1, int(st_o.n_q) // 2)
                st_pref_o = _dev_bi._slice_study_query_prefix(st_o, k_pref_o)
                exp_pref_dig = st_pref_o.input_digest()
                pref_dig_fresh = exp_pref_dig
                if str(pref_art_d.get("study_input_digest") or "") != exp_pref_dig:
                    raise ValueError(f"Capture-shift prefix study_input_digest mismatch for {ck}")
                pref_npz_p = output_dir / "batch_indep_predictions" / str(pref_art_d.get("npz_file") or "")
                if not pref_npz_p.is_file():
                    raise ValueError(f"Missing capture-shift prefix NPZ artifact {pref_npz_p} for {ck}")
                if _sha256_file(pref_npz_p) != str(pref_art_d.get("npz_file_sha256") or ""):
                    raise ValueError(f"Capture-shift prefix NPZ SHA-256 tamper detected for {ck}")
                pred_pref_npz, _, _ = load_r11_prediction_npz(pref_npz_p)
                if not validate_prediction_full_args(pred_pref_npz, st_pref_o):
                    raise ValueError(f"Full-arg validate unavailable for capture-shift prefix {ck}")
                fresh_pref_dig = str(
                    pred_pref_npz.digest(str(st_pref_o.study_id), variant, version="v3", strict=True)
                )
                if fresh_pref_dig != str(pref_art_d.get("prediction_digest") or ""):
                    raise ValueError(f"Capture-shift prefix prediction_digest mismatch for {ck}")
                fresh_bi = _dev_bi._evaluate_capture_shift_batch_independence(
                    pred_npz,
                    pred_pref_npz,
                    k_prefix=k_pref_o,
                    full_study_input_digest=fresh_sdig,
                    prefix_study_input_digest=exp_pref_dig,
                )
                fresh_bi["prefix_artifact"] = dict(pref_art_d)
                fresh_rec["capture_shift_batch_indep"] = _json_safe(fresh_bi)
                ok_bi, msg_bi = _json_values_match(
                    bi_disk,
                    fresh_rec["capture_shift_batch_indep"],
                    path=f"{ck}.capture_shift_batch_indep",
                    tol=1e-9,
                )
                if not ok_bi:
                    raise ValueError(f"Oracle capture_shift_batch_indep mismatch/tamper: {msg_bi}")
            from scripts.swarm import run_r11_dev_sweep as _dev_ck

            fresh_rec["checkpoint_config_sha256"] = _dev_ck._compute_checkpoint_config_sha256(
                suite=SUITE_NAME,
                variant=variant,
                overrides={},
                law_id=law_id,
                draw_idx=draw_idx,
                control_kind=control_kind,
                seed=EXPECTED_SEED,
                commit_sha=exp_head,
                study_input_digest=fresh_sdig,
                manifest_sha256=exp_man,
                estimator_config_sha256=fresh_est_cfg,
                oci_tree_sha1=exp_oci_tree,
                prefix_study_input_digest=pref_dig_fresh,
            )
            _acct["failure_stage"] = "oracle_rescore"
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
            # P1-07: Increment scored count ONLY AFTER all deterministic comparisons for job `ck` pass!
            oracle_rescored_count += 1
            _acct["n_jobs_oracle_rescored"] = oracle_rescored_count
            _acct["n_jobs_scored"] = oracle_rescored_count
            if variant == "round11_unified":
                fresh_cand_records[job_key] = fresh_rec
            elif variant == "v35_base":
                fresh_base_records[job_key] = fresh_rec
            elif variant == "round10_unified":
                fresh_r10_base_records[job_key] = fresh_rec
            elif variant == "round9_unified":
                fresh_r9_base_records[job_key] = fresh_rec

        _acct["failure_stage"] = "text_controls"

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
                # R9-02: Require single-file tokenizer.json SHA-256 on production text controls!
                ts_blk = tc_by_sid[sid_nb].get("tokenizer_surface_controls")
                tok_prov = (
                    ts_blk.get("tokenizer_provenance")
                    if isinstance(ts_blk, Mapping)
                    else None
                )
                tok_sha_sub = (
                    tok_prov.get("tokenizer_sha256")
                    if isinstance(tok_prov, Mapping)
                    else None
                )
                if text_control_fn is None:
                    if not isinstance(tok_sha_sub, str) or tok_sha_sub != exp_enc_tok_json:
                        raise ValueError(
                            f"frozen_text_controls[{sid_nb}] missing or mismatched tokenizer_json_sha256: "
                            f"{tok_sha_sub!r} != {exp_enc_tok_json!r}"
                        )
                elif tok_sha_sub is not None and str(tok_sha_sub) != exp_enc_tok_json:
                    raise ValueError(
                        f"frozen_text_controls[{sid_nb}] tokenizer_json_sha256 mismatch: "
                        f"{tok_sha_sub!r} != {exp_enc_tok_json!r}"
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

        _acct["failure_stage"] = "scorecard"
        from scripts.swarm import run_r11_dev_sweep as dev_adj

        g6_fresh: dict[str, Any] | None = g6_authenticated_disk

        if scorer_fn is not None:
            sig_s = inspect.signature(scorer_fn)
            if "r10_base_all" in sig_s.parameters:
                sc = scorer_fn(
                    fresh_cand_records,
                    fresh_base_records,
                    r10_base_all=fresh_r10_base_records if fresh_r10_base_records else None,
                    gate6_report=g6_fresh,
                )
            elif len(sig_s.parameters) >= 3:
                sc = scorer_fn(
                    fresh_cand_records,
                    fresh_base_records,
                    fresh_r10_base_records if fresh_r10_base_records else None,
                )
            else:
                sc = scorer_fn(fresh_cand_records, fresh_base_records)
            if g6_fresh is not None and isinstance(sc.get("gates"), dict) and "gate6" not in sc["gates"]:
                sc["gates"]["gate6"] = g6_fresh
        else:
            assert sealed_laws_for_score is not None
            sc = dev_adj.score_records(
                fresh_cand_records,
                fresh_base_records,
                r10_base_all=fresh_r10_base_records if fresh_r10_base_records else None,
                r9_base_all=fresh_r9_base_records if fresh_r9_base_records else None,
                laws=sealed_laws_for_score,
                threshold_profile="r11_strict",
                gate6_report=g6_fresh,
                suite_label=SUITE_NAME,
                manifest_sha256=exp_man,
                cand_dir_str=str(jobs_root / "round11_unified"),
                base_dir_str=str(jobs_root / "v35_base"),
                r10_base_dir_str=str(jobs_root / "round10_unified") if fresh_r10_base_records else None,
                r9_base_dir_str=str(jobs_root / "round9_unified") if fresh_r9_base_records else None,
                execution_n_errors=int(run_meta["n_errors"]),
                expected_candidate_commit_sha=exp_head,
                expected_v35_commit_sha=exp_head,
                expected_r10_commit_sha=exp_head,
                expected_r9_commit_sha=exp_head,
                expected_frozen_candidate_commit_sha=exp_frozen_commit,
                expected_baseline_oci_tree_sha1=exp_oci_tree,
                companion_attestations=ca_authenticated_doc,
            )
        if not sc_disk_path_top.is_file():
            raise ValueError(
                f"Missing required scorecard_r11_strict.json at {sc_disk_path_top} during oracle verification"
            )
        sc_disk = _strict_rfc8259_loads(
            sc_disk_path_top.read_text(encoding="utf-8"), label=f"scorecard {sc_disk_path_top}"
        )
        if not isinstance(sc_disk, Mapping):
            raise ValueError(
                f"Malformed scorecard_r11_strict.json at {sc_disk_path_top}: expected JSON object"
            )
        g6_disk = (sc_disk.get("gates") or {}).get("gate6")
        if g6_disk is not None:
            if g6_fresh is None:
                raise ValueError(
                    "scorecard_r11_strict.json contains gates.gate6 without authenticated gate6_probes.json on disk"
                )
            dev_adj._normalize_gate6_report(
                g6_disk,
                expected_commit_sha=exp_head,
                expected_variant="round11_unified",
                expected_oci_tree_sha1=exp_oci_tree,
                expected_estimator_config_sha256=cand_est_cfg_single,
                expected_companion_attestations_sha256=ca_file_sha,
                verified_companion_attestations=ca_authenticated_doc,
            )
        elif g6_fresh is not None:
            raise ValueError(
                "gate6_probes.json exists on disk but scorecard_r11_strict.json omitted gates.gate6"
            )

        # ASTRA11-M1-C2-P1-07: Zero-tolerance byte-exact offline scorecard reconstruction
        # matching protocol_r11.md:189 verbatim (NO 1e-9 float forgiveness!).
        sc_disk_cmp = _strip_nondeterministic_scorecard_fields(sc_disk)
        sc_fresh_cmp = _strip_nondeterministic_scorecard_fields(sc)
        if not _strict_json_equal(sc_disk_cmp, sc_fresh_cmp) or (
            _canonical_json_bytes(sc_disk_cmp) != _canonical_json_bytes(sc_fresh_cmp)
        ):
            _, sc_msg_exact = _json_values_match(
                sc_disk_cmp,
                sc_fresh_cmp,
                path="scorecard_r11_strict",
                tol=0.0,
            )
            raise ValueError(
                f"Recomputed scorecard_r11_strict exact mismatch vs disk: {sc_msg_exact}"
            )
        # Reconstruct exact raw bytes of scorecard_r11_strict.json (preserving ONLY verified
        # nondeterministic timestamp & filesystem path metadata from sc_disk).
        sc_fresh_render = _strict_rfc8259_loads(json.dumps(_json_safe(sc), allow_nan=False), label="sc_fresh_render")
        if "generated_utc" in sc_disk:
            sc_fresh_render["generated_utc"] = sc_disk["generated_utc"]
        for bk in ("candidate", "baseline", "r10_baseline", "r9_baseline"):
            if isinstance(sc_disk.get(bk), Mapping) and isinstance(sc_fresh_render.get(bk), dict):
                if "dir" in sc_disk[bk]:
                    sc_fresh_render[bk]["dir"] = sc_disk[bk]["dir"]
        if (
            isinstance(sc_disk.get("gates"), Mapping)
            and isinstance(sc_disk["gates"].get("gate6"), Mapping)
            and isinstance(sc_fresh_render.get("gates"), dict)
            and isinstance(sc_fresh_render["gates"].get("gate6"), dict)
        ):
            for pk in ("source_path", "companion_attestations_source_path"):
                if pk in sc_disk["gates"]["gate6"]:
                    sc_fresh_render["gates"]["gate6"][pk] = sc_disk["gates"]["gate6"][pk]
        reconstructed_json_bytes = (
            json.dumps(_json_safe(sc_fresh_render), indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
        actual_json_bytes = sc_disk_path_top.read_bytes()
        if reconstructed_json_bytes != actual_json_bytes:
            raise ValueError(
                "Byte-exact scorecard_r11_strict.json reconstruction mismatch: "
                f"disk_sha256={_sha256_bytes(actual_json_bytes)} != "
                f"reconstructed_sha256={_sha256_bytes(reconstructed_json_bytes)}"
            )
        md_disk_path = output_dir / "scorecard_r11_strict.md"
        if not md_disk_path.is_file():
            raise ValueError(
                f"Missing required scorecard_r11_strict.md at {md_disk_path} during byte-exact offline verification"
            )
        md_fresh = dev_adj.render_scorecard_markdown(sc_fresh_render)
        if sc_fresh_render.get("suite") == SUITE_NAME:
            md_fresh = md_fresh.replace("**Manifest SHA-256:**", "**Sealed Manifest SHA-256:**")
        md_fresh_bytes = md_fresh.encode("utf-8")
        md_disk_bytes = md_disk_path.read_bytes()
        if md_fresh_bytes != md_disk_bytes:
            raise ValueError(
                "Byte-exact scorecard_r11_strict.md reconstruction mismatch: "
                f"disk_sha256={_sha256_bytes(md_disk_bytes)} != "
                f"reconstructed_sha256={_sha256_bytes(md_fresh_bytes)}"
            )
        csv_disk_path = output_dir / "per_law_r11_strict.csv"
        rows_r = sc_fresh_render.get("per_law") or []
        if not rows_r:
            raise ValueError(
                "Recomputed scorecard has empty per_law rows; cannot verify per_law_r11_strict.csv"
            )
        if not csv_disk_path.is_file():
            raise ValueError(
                f"Missing required per_law_r11_strict.csv at {csv_disk_path} during byte-exact offline verification"
            )
        buf_csv = io.StringIO(newline="")
        w_csv = csv.DictWriter(buf_csv, fieldnames=list(rows_r[0].keys()))
        w_csv.writeheader()
        for r_csv in rows_r:
            w_csv.writerow(r_csv)
        csv_fresh_bytes = buf_csv.getvalue().encode("utf-8")
        csv_disk_bytes = csv_disk_path.read_bytes()
        if csv_fresh_bytes != csv_disk_bytes:
            raise ValueError(
                "Byte-exact per_law_r11_strict.csv reconstruction mismatch: "
                f"disk_sha256={_sha256_bytes(csv_disk_bytes)} != "
                f"reconstructed_sha256={_sha256_bytes(csv_fresh_bytes)}"
            )
        scorecard_recomputed = True
        full_scorecard_verified = True
        oracle_rescore_verified = True
        _acct["scorecard_recomputed"] = True
        _acct["full_scorecard_verified"] = True
        scorecard_summary = {
            gk: {
                "passed": bool(sc["gates"][gk]["passed"]),
                "failed_checks": [
                    k for k, v in sc["gates"][gk]["checks"].items() if v is False
                ],
            }
            for gk in ("gate1", "gate2", "gate3", "gate4", "gate5")
        }

    # R11-01: Public `claim_root` is an official portable verification parameter (NOT a test hook!).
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
    strict_total_jobs = r11_job_count + r10_job_count + r9_job_count
    dual_baseline_present = bool(cand_records and base_records and r10_base_records)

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
        authoritative_missing.append(f"canonical_{EXPECTED_TOTAL_JOBS}_roster_not_independently_verified")
    if not dual_baseline_present:
        authoritative_missing.append("dual_baseline_incomplete")
    if not require_text_controls or not tc_verified or not tc_oracle_authenticated:
        authoritative_missing.append("text_controls_not_oracle_authenticated")
    if not recompute_scorecard or not oracle_rescore_verified:
        authoritative_missing.append("oracle_rescore_not_performed")
    if oracle_rescore_full_arg_count != strict_total_jobs:
        authoritative_missing.append("incomplete_oracle_full_arg_validation")
    if not full_scorecard_verified:
        authoritative_missing.append("full_scorecard_not_verified")
    if not one_shot_claim_verified:
        authoritative_missing.append("one_shot_claim_missing_or_unverified")
    if not claim_independently_anchored:
        authoritative_missing.append("one_shot_claim_not_independently_anchored")
    if verified_ledger is None:
        authoritative_missing.append("external_ledger_not_verified")
    if claim_location_mode == "relocated" and expected_claim_sha256 is None:
        authoritative_missing.append("relocated_verification_requires_expected_claim_sha256")
    if g6_file_sha is not None and expected_gate6_sha256 is None and not claim_independently_anchored:
        authoritative_missing.append("gate6_not_independently_anchored")
    if (
        ca_file_sha is not None
        and expected_companion_attestations_sha256 is None
        and not claim_independently_anchored
    ):
        authoritative_missing.append("companion_attestations_not_independently_anchored")
    if auth_record_doc is None:
        authoritative_missing.append("authorization_record_missing_or_unverified")
    else:
        if not locked_artifacts_independently_authenticated:
            authoritative_missing.append("locked_artifacts_not_independently_authenticated")
        if expected_auth_record_sha256 is None and not claim_independently_anchored:
            authoritative_missing.append("authorization_record_not_independently_anchored")
    authoritative_sealed_verified = len(authoritative_missing) == 0
    if authoritative_sealed_verified:
        verification_mode = (
            "relocated_authoritative"
            if claim_location_mode == "relocated"
            else "native_authoritative"
        )
    else:
        verification_mode = "structural_only"

    report = {
        "schema_version": VERIFICATION_REPORT_SCHEMA_VERSION,
        "verified_utc": _utc_now_iso(),
        "suite": SUITE_NAME,
        "output_dir": str(output_dir),
        "verification_mode": verification_mode,
        "claim_location_mode": claim_location_mode,
        "relocation_binding": relocation_binding,
        "structural_integrity_verified": True,
        "authoritative_sealed_verified": authoritative_sealed_verified,
        "verification_failed": False,
        "archive_level_failure": False,
        "metadata_invalid": False,
        "failure_stage": None,
        "authoritative_missing_requirements": authoritative_missing,
        "used_test_hooks": used_test_hooks,
        "canonical_production_roster_verified": canonical_production_roster_verified,
        "dual_baseline_verified": dual_baseline_present,
        "provenance_verified": True,
        "estimator_tree_matches_frozen": True,
        "frozen_estimator_commit": exp_frozen_commit,
        "roster_complete": True,
        "exact_roster_verified": exact_roster_verified,
        "one_shot_claim_verified": one_shot_claim_verified,
        "one_shot_claim_independently_anchored": claim_independently_anchored,
        "one_shot_claim_sha256": claim_receipt_sha,
        "job_claim_identity_verified": bool(one_shot_claim_verified),
        "external_ledger_verified": verified_ledger is not None,
        "gate6_probes_sha256": g6_file_sha,
        "companion_attestations_sha256": ca_file_sha,
        "companion_attestations_verified": bool(ca_authenticated_doc is not None),
        "authorization_record_sha256": auth_file_sha,
        "authorization_record_verified": bool(auth_record_doc is not None),
        "n_jobs_expected": int(run_meta["n_jobs_expected"]),
        "n_jobs_attempted": len(commitments),
        "n_jobs_committed": len(commitments),
        "n_jobs_validated": verified_npz_count,
        "n_jobs_oracle_rescored": oracle_rescored_count,
        "n_jobs_scored": oracle_rescored_count,
        "n_jobs_failed": 0,
        "n_jobs_missing": 0,
        "n_errors": 0,
        "npz_artifacts_verified": verified_npz_count,
        "r11_full_arg_validated": r11_full_arg_validated,
        "r11_strict_v3_verified": r11_strict_v3_verified,
        "r10_full_arg_validated": r10_full_arg_validated,
        "r10_strict_v3_verified": r10_strict_v3_verified,
        "r9_full_arg_validated": r9_full_arg_validated,
        "r9_strict_v3_verified": r9_strict_v3_verified,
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
        "encoder_tokenizer_bundle_sha256": exp_enc_tok_bundle,
        "encoder_tokenizer_json_sha256": exp_enc_tok_json,
    }
    if report_out is not None:
        _atomic_write_json(Path(report_out), report, sanitize=False)
    elif write_report:
        _atomic_write_json(output_dir / "verification_report.json", report, sanitize=False)
    return report


# ---------------------------------------------------------------------------
# Full Confirmed M4 Execution Driver (`run_r11_sealed_evaluation`)
# ---------------------------------------------------------------------------


def _load_variant_jobs(variant_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    seen_tuples: dict[tuple[str, int, str], str] = {}
    if not variant_dir.is_dir():
        return records
    for p in sorted(variant_dir.glob("*.json")):
        if p.name.startswith("."):
            continue
        rec = _strict_rfc8259_loads(p.read_text(encoding="utf-8"), label=f"variant_job {p}")
        if not isinstance(rec, Mapping):
            raise ValueError(f"Malformed job JSON {p}: expected JSON object, got {type(rec).__name__}")
        jk = rec.get("job_key")
        if not isinstance(jk, str) or not jk.strip():
            raise ValueError(f"Malformed job JSON {p}: missing non-empty string job_key")
        if jk in records:
            raise ValueError(f"Duplicate job_key {jk!r} colliding inside {variant_dir} (file {p.name})")
        if p.stem != jk:
            raise ValueError(f"Job filename {p.name!r} does not match embedded job_key {jk!r}")
        lid = rec.get("law_id")
        if not isinstance(lid, str) or not lid.strip():
            raise ValueError(f"Malformed job JSON {p}: missing non-empty string law_id")
        di = rec.get("draw_idx")
        if not _is_strict_int(di) or int(di) < 0:
            raise ValueError(f"Malformed job JSON {p}: non-strict-int or negative draw_idx={di!r}")
        ck = rec.get("control_kind")
        if not isinstance(ck, str) or not ck.strip():
            raise ValueError(f"Malformed job JSON {p}: missing non-empty string control_kind")
        canon_jk = f"{lid}__d{int(di)}__{ck}"
        if jk != canon_jk:
            raise ValueError(
                f"Malformed job JSON {p}: declared job_key {jk!r} disagrees with canonical tuple key {canon_jk!r}"
            )
        comp_tup = (lid, int(di), ck)
        if comp_tup in seen_tuples:
            raise ValueError(
                f"Duplicate canonical job tuple {comp_tup!r} colliding across {seen_tuples[comp_tup]!r} and {p.name!r}"
            )
        seen_tuples[comp_tup] = p.name
        records[jk] = dict(rec)
    return records


def _write_r11_scorecard_files(output_dir: Path, sc: dict[str, Any]) -> None:
    from scripts.swarm import run_r11_dev_sweep as dev_adj

    _atomic_write_json(output_dir / "scorecard_r11_strict.json", sc)
    md = dev_adj.render_scorecard_markdown(sc)
    if sc.get("suite") == SUITE_NAME:
        md = md.replace("**Manifest SHA-256:**", "**Sealed Manifest SHA-256:**")
    (output_dir / "scorecard_r11_strict.md").write_text(md, encoding="utf-8")
    rows = sc.get("per_law", [])
    if rows:
        csv_path = output_dir / "per_law_r11_strict.csv"
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)


def _durable_write_raw_bytes(path: Path, raw_bytes: bytes) -> str:
    """Crash-durable atomic write of exact raw bytes + fsync(file) + os.replace + fsync(dir)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        try:
            view = memoryview(raw_bytes)
            written = 0
            while written < len(raw_bytes):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                os.unlink(tmp)
                _fsync_directory(path.parent)
        except OSError:
            pass
        raise
    _fsync_directory(path.parent)
    return _sha256_file(path)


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


def run_r11_sealed_evaluation(
    output_dir: Path,
    *,
    confirm_sealed_unseal: bool,
    expected_git_head: str,
    auth_record_json: Path | None = None,
    n_workers: int = 160,
    resume_interrupted_run: bool = False,
    run_gate6_probes: bool = False,
    companion_attestations_json: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed one-shot prospective evaluation driver for `adv_r11_sealed` (880 jobs + controls)."""
    if confirm_sealed_unseal is not True:
        raise RuntimeError(
            "Refusing to access or execute adv_r11_sealed without strict confirm_sealed_unseal=True "
            "(--confirm-sealed-unseal)."
        )
    if not isinstance(expected_git_head, str) or not _HEX40_RE.match(expected_git_head.strip()):
        raise ValueError(
            f"Refusing adv_r11_sealed execution without valid 40-hex expected_git_head, got {expected_git_head!r}"
        )
    expected_git_head = expected_git_head.strip()

    if companion_attestations_json is not None and not run_gate6_probes:
        raise ValueError(
            "Refusing --companion-attestations-json without --run-gate6-probes "
            "(companion attestations bind directly into Gate 6 promotion_evidence)."
        )

    if SUITE_NAME in _get_retired_sealed_suites(REPO_ROOT):
        raise RuntimeError(
            f"Refusing execution: {SUITE_NAME!r} is permanently retired in "
            "scripts.swarm.run_sealed_eval.RETIRED_CONSUMED_SEALED_SUITES "
            "(use --verify-only for read-only historical verification)."
        )

    if auth_record_json is None:
        raise RuntimeError(
            "Refusing adv_r11_sealed execution without an authenticated --auth-record JSON "
            f"(schema {AUTHORIZATION_RECORD_SCHEMA_VERSION!r})."
        )

    prov = capture_r11_sealed_provenance(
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
        expected_encoder_tokenizer_bundle_sha256=EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256,
        expected_encoder_tokenizer_json_sha256=EXPECTED_ENCODER_TOKENIZER_JSON_SHA256,
        expected_frozen_estimator_commit=FROZEN_ESTIMATOR_BASELINE_COMMIT,
        require_manifest=True,
        require_estimator_tree_match=True,
    )
    if not ok_prov:
        raise RuntimeError(f"Refusing adv_r11_sealed execution: {msg_prov}")

    output_dir = Path(output_dir)
    # ASTRA11-M1-P0-07: Strictly authenticate oci_round_auth_v1 authorization record BEFORE acquiring
    # the one-shot claim so an invalid/expired/mismatched record NEVER burns the suite claim!
    auth_rec = validate_and_load_authorization_record(
        Path(auth_record_json).resolve(),
        expected_git_head=str(prov["git_head"]),
        expected_oci_tree_sha1=str(prov["oci_tree_sha1"]),
        expected_frozen_estimator_commit=str(prov["frozen_estimator_commit"]),
        expected_generator_sha256=EXPECTED_GENERATOR_SHA256,
        repo_root=REPO_ROOT,
        expected_execution_host=socket.gethostname(),
        expected_claim_root=_ONE_SHOT_CLAIM_REGISTRY_DIR,
        expected_output_dir=output_dir.resolve(),
        verify_live_artifact_hashes=True,
        check_window_against_utc=dt.datetime.now(dt.timezone.utc),
    )

    # R11-02: Authenticate companion attestations BEFORE acquiring the one-shot claim so
    # an invalid or mismatched companion file NEVER burns the suite one-shot claim!
    from scripts.swarm import run_r11_dev_sweep as _dev_pre

    companion_att: dict[str, Any] | None = None
    if companion_attestations_json is not None:
        r11_cfg_pre = (prov.get("baseline_config_provenance") or {}).get(
            "round11_unified_default_config_sha256"
        )
        if not isinstance(r11_cfg_pre, str) or not _HEX64_RE.match(r11_cfg_pre):
            raise RuntimeError(
                "Refusing --companion-attestations-json: unable to resolve canonical "
                "round11_unified estimator_config_sha256 in this checkout"
            )
        companion_att = _dev_pre.validate_and_load_companion_attestations(
            Path(companion_attestations_json).resolve(),
            expected_commit_sha=str(prov["git_head"]),
            expected_oci_tree_sha1=str(prov["oci_tree_sha1"]),
            expected_estimator_config_sha256=r11_cfg_pre,
            expected_variant="round11_unified",
        )

    # ASTRA11-M1-P1-05: Reconcile any pre-existing companion_attestations.json & authorization_record.json
    # in output_dir BEFORE acquiring/resuming the claim and BEFORE running ANY jobs!
    ca_pre_p = output_dir / COMPANION_ATTESTATIONS_FILENAME
    auth_pre_p = output_dir / AUTHORIZATION_RECORD_FILENAME
    if not resume_interrupted_run:
        if ca_pre_p.exists() or ca_pre_p.is_symlink():
            raise RuntimeError(
                f"Refusing fresh execution: pre-existing {COMPANION_ATTESTATIONS_FILENAME} at {ca_pre_p}"
            )
        if auth_pre_p.exists() or auth_pre_p.is_symlink():
            raise RuntimeError(
                f"Refusing fresh execution: pre-existing {AUTHORIZATION_RECORD_FILENAME} at {auth_pre_p}"
            )
    else:
        if ca_pre_p.exists() or ca_pre_p.is_symlink():
            if ca_pre_p.is_symlink() or not ca_pre_p.is_file():
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: invalid {COMPANION_ATTESTATIONS_FILENAME} at {ca_pre_p}"
                )
            if companion_att is None:
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: existing {COMPANION_ATTESTATIONS_FILENAME} at {ca_pre_p} "
                    "requires matching --companion-attestations-json (fail closed before running jobs!)"
                )
            if ca_pre_p.read_bytes() != bytes(companion_att["raw_bytes"]):
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: conflicting {COMPANION_ATTESTATIONS_FILENAME} bytes "
                    f"at {ca_pre_p} vs --companion-attestations-json (will not overwrite!)"
                )
        if auth_pre_p.exists() or auth_pre_p.is_symlink():
            if auth_pre_p.is_symlink() or not auth_pre_p.is_file():
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: invalid {AUTHORIZATION_RECORD_FILENAME} at {auth_pre_p}"
                )
            if auth_pre_p.read_bytes() != bytes(auth_rec["raw_bytes"]):
                raise RuntimeError(
                    f"Refusing --resume-interrupted-run: conflicting {AUTHORIZATION_RECORD_FILENAME} bytes "
                    f"at {auth_pre_p} vs --auth-record (will not overwrite!)"
                )

    claim_handle = _acquire_one_shot_execution_claim(
        output_dir,
        provenance=prov,
        resume_interrupted_run=bool(resume_interrupted_run),
        authorization_record_sha256=str(auth_rec["authorization_record_sha256"]),
        companion_attestations_sha256=(
            str(companion_att["companion_attestations_sha256"]) if companion_att is not None else None
        ),
    )

    try:
        # ASTRA11-M1-P0-07: Durably archive authorization_record.json (and companion_attestations.json
        # if provided) IMMEDIATELY upon claim acquisition BEFORE spawning any job workers!
        auth_out_p = output_dir / AUTHORIZATION_RECORD_FILENAME
        if auth_out_p.exists() and auth_out_p.read_bytes() != bytes(auth_rec["raw_bytes"]):
            raise RuntimeError(
                f"Conflicting {AUTHORIZATION_RECORD_FILENAME} present in {output_dir} after claim acquisition"
            )
        auth_file_sha_init = _durable_write_raw_bytes(auth_out_p, bytes(auth_rec["raw_bytes"]))
        if auth_file_sha_init != auth_rec["authorization_record_sha256"]:
            raise RuntimeError("Durable initial archive write SHA-256 mismatch for authorization_record.json")
        if companion_att is not None:
            ca_init_p = output_dir / COMPANION_ATTESTATIONS_FILENAME
            if ca_init_p.exists() and ca_init_p.read_bytes() != bytes(companion_att["raw_bytes"]):
                raise RuntimeError(
                    f"Conflicting {COMPANION_ATTESTATIONS_FILENAME} present in {output_dir} after claim acquisition"
                )
            ca_init_sha = _durable_write_raw_bytes(ca_init_p, bytes(companion_att["raw_bytes"]))
            if ca_init_sha != companion_att["companion_attestations_sha256"]:
                raise RuntimeError("Durable initial archive write SHA-256 mismatch for companion_attestations.json")
        from benchmarks.swarm_bench_v1.adversarial_healthcare_r11_dgps import (
            get_adversarial_healthcare_r11_sealed_laws,
        )
        from scripts.swarm import run_r11_dev_sweep as dev_adj

        sealed_laws = tuple(get_adversarial_healthcare_r11_sealed_laws())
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
            jobs_root / "round11_unified",
            jobs_root / "v35_base",
            jobs_root / "round10_unified",
            commits_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        assert claim_handle.ledger_path is not None
        ext_ledger, _ = _load_completed_jobs_ledger(
            claim_handle.ledger_path,
            expected_claim_id=claim_handle.claim_id,
            expected_valid_run_nonces=claim_handle.known_run_nonces,
            expected_count=claim_handle.completed_jobs_count,
            expected_ledger_sha256=claim_handle.ledger_sha256,
            expected_ledger_size_bytes=claim_handle.ledger_size_bytes,
            expected_chain_sha256=claim_handle.ledger_chain_sha256,
            allow_one_unanchored_tail=False,
        )

        # Build canonical 880-job schedule (round11_unified 336 + v35_base 272 + round10_unified 272)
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
                            "valid_run_nonces": list(claim_handle.known_run_nonces),
                            "expected_ledger_entry": ext_ledger.get(ck_t),
                            "parent_pid": int(os.getpid()),
                        }
                    )
        for lw in sealed_laws:
            if _law_has_numeric_ablations(lw):
                for d in lw.draws:
                    for ctrl_k in EXPECTED_NUMERIC_ABLATION_CONTROLS:
                        job_key = f"{lw.law_id}__d{int(d)}__{ctrl_k}"
                        ck_t = ("round11_unified", lw.law_id, int(d), ctrl_k)
                        tasks.append(
                            {
                                "variant": "round11_unified",
                                "law_id": lw.law_id,
                                "draw_idx": int(d),
                                "control_kind": ctrl_k,
                                "seed": EXPECTED_SEED,
                                "provenance": prov,
                                "job_path": str(jobs_root / "round11_unified" / f"{job_key}.json"),
                                "commit_path": str(commits_dir / f"round11_unified__{job_key}.json"),
                                "predictions_dir": str(predictions_dir),
                                "allow_resume": bool(resume_interrupted_run),
                                "claim_id": claim_handle.claim_id,
                                "claim_nonce": claim_handle.run_nonce,
                                "valid_run_nonces": list(claim_handle.known_run_nonces),
                                "expected_ledger_entry": ext_ledger.get(ck_t),
                                "parent_pid": int(os.getpid()),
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
            f"[r11-sealed] Starting {SUITE_NAME} head={prov['git_head'][:8]} "
            f"manifest={prov['adv_r11_sealed_manifest_sha256'][:12]} "
            f"jobs={len(tasks)} text_ctrl_checks={len(tc_tasks)} workers={n_workers}",
            flush=True,
        )

        ctx = mp.get_context("spawn")
        comm_by_key: dict[tuple[str, str, int, str], dict[str, Any]] = {}
        n_errors = 0
        n_resumed = 0
        sum_job_wall = 0.0
        tc_entries: list[dict[str, Any]] = []
        total_jobs_count = len(tasks)
        tasks_to_submit = tasks
        if resume_interrupted_run:
            sealed_by_id = {lw.law_id: lw for lw in sealed_laws}
            study_ctrl_cache: dict[tuple[str, int, str], FactualStudy] = {}
            digest_cache: dict[tuple[str, int, str], str] = {}

            def _resolve_sealed_study_obj(lid: str, di: int, ctrl_k: str) -> FactualStudy:
                key_d = (lid, int(di), ctrl_k)
                if key_d not in study_ctrl_cache:
                    st_raw, _ = sealed_by_id[lid].sample_draw(int(di))
                    study_ctrl_cache[key_d] = apply_paired_numeric_control(
                        st_raw, law_id=lid, control_kind=ctrl_k, draw_idx=int(di)
                    )
                return study_ctrl_cache[key_d]

            def _resolve_sealed_study_digest(lid: str, di: int, ctrl_k: str) -> str:
                key_d = (lid, int(di), ctrl_k)
                if key_d not in digest_cache:
                    digest_cache[key_d] = _resolve_sealed_study_obj(lid, di, ctrl_k).input_digest()
                return digest_cache[key_d]

            def _resolve_sealed_study_identity(
                lid: str, di: int, ctrl_k: str
            ) -> tuple[str, str | None, bool, str | None]:
                st_c = _resolve_sealed_study_obj(lid, di, ctrl_k)
                lw_c = sealed_by_id[lid]
                has_pref_c = bool(
                    bool(getattr(lw_c, "has_unseen_capture_shift", False))
                    and ctrl_k == "factual"
                    and st_c.n_q >= 2
                )
                if has_pref_c:
                    st_p = dev_adj._slice_study_query_prefix(st_c, max(1, int(st_c.n_q) // 2))
                    return str(st_c.study_id), str(st_p.study_id), True, st_p.input_digest()
                return str(st_c.study_id), None, False, None

            tasks_to_submit, adopted_comms, n_adopted, adopted_wall = (
                _adopt_unrecorded_prior_checkpoints(
                    tasks,
                    claim_handle=claim_handle,
                    ext_ledger=ext_ledger,
                    predictions_dir=predictions_dir,
                    provenance=prov,
                    study_digest_resolver=_resolve_sealed_study_digest,
                    study_identity_resolver=_resolve_sealed_study_identity,
                )
            )
            comm_by_key.update(adopted_comms)
            n_resumed += n_adopted
            sum_job_wall += adopted_wall
            if n_adopted > 0:
                print(
                    f"[r11-sealed] Adopted & ledgered {n_adopted} unrecorded prior-nonce checkpoint(s) "
                    f"synchronously before spawning fresh workers.",
                    flush=True,
                )

        with _publisher_quiescence_exclusive_guard(output_dir, remove_lockfile_on_exit=False):
            _durable_mkdir(output_dir / JOB_PUBLICATION_STAGING_DIRNAME)

        with ProcessPoolExecutor(
            max_workers=int(n_workers),
            mp_context=ctx,
            initializer=_init_sealed_worker_pdeathsig,
            initargs=(int(os.getpid()),),
        ) as pool:
            tc_futs = [pool.submit(_worker_run_text_control_job, t) for t in tc_tasks]
            est_futs = [pool.submit(_worker_run_sealed_estimator_job, t) for t in tasks_to_submit]

            done_cnt = n_resumed
            for fut in as_completed(est_futs):
                res = fut.result()
                done_cnt += 1
                sum_job_wall += float(res.get("runtime_sec", 0.0))
                if res.get("resumed"):
                    n_resumed += 1
                if res.get("status") != "ok":
                    n_errors += 1
                    print(
                        f"  [{done_cnt:3d}/{total_jobs_count}] {res['full_key']} ERROR: {res.get('error')}",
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
                        f"  [{done_cnt:3d}/{total_jobs_count}] {res['full_key']} "
                        f"state={res.get('state')} {res.get('runtime_sec', 0.0):.1f}s "
                        f"{'(resumed) ' if res.get('resumed') else ''}(wall {elapsed_wall:.1f}s)",
                        flush=True,
                    )

            for fut in as_completed(tc_futs):
                tc_res = fut.result()
                if tc_res is not None:
                    tc_entries.append(tc_res)

        if n_errors == 0:
            _finalize_archive_cleanliness_before_scoring(output_dir)

        tc_entries.sort(key=lambda e: (str(e["law_id"]), int(e["draw_idx"]), str(e["study_id"])))
        tc_payload = {
            "schema_version": FROZEN_TEXT_CONTROLS_SCHEMA_VERSION,
            "suite": SUITE_NAME,
            "n_note_bearing_studies": len(tc_entries),
            "summary": summarize_frozen_text_controls(tc_entries),
            "entries": tc_entries,
        }
        tc_path = output_dir / "frozen_text_controls.json"
        _durable_atomic_write_json(tc_path, tc_payload)
        tc_file_sha = _sha256_file(tc_path)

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
            try:
                view = memoryview(comm_raw)
                written = 0
                while written < len(comm_raw):
                    written += os.write(cfd, view[written:])
                os.fsync(cfd)
            finally:
                os.close(cfd)
            os.replace(tmp_comm, comm_jsonl_path)
        except BaseException:
            try:
                if tmp_comm.exists():
                    os.unlink(tmp_comm)
                    _fsync_directory(comm_jsonl_path.parent)
            except OSError:
                pass
            raise
        _fsync_directory(comm_jsonl_path.parent)
        comm_file_sha = _sha256_file(comm_jsonl_path)

        auth_out_p = output_dir / AUTHORIZATION_RECORD_FILENAME
        if auth_out_p.exists() and auth_out_p.read_bytes() != bytes(auth_rec["raw_bytes"]):
            raise RuntimeError(
                f"Conflicting {AUTHORIZATION_RECORD_FILENAME} appeared in {output_dir} mid-run"
            )
        auth_file_sha = _durable_write_raw_bytes(auth_out_p, bytes(auth_rec["raw_bytes"]))
        if auth_file_sha != auth_rec["authorization_record_sha256"]:
            raise RuntimeError(
                "Durable archive write SHA-256 mismatch for authorization_record.json"
            )

        ca_file_sha: str | None = None
        ca_out_p = output_dir / COMPANION_ATTESTATIONS_FILENAME
        if companion_att is not None:
            if ca_out_p.exists() and ca_out_p.read_bytes() != bytes(companion_att["raw_bytes"]):
                raise RuntimeError(
                    f"Conflicting {COMPANION_ATTESTATIONS_FILENAME} appeared in {output_dir} mid-run"
                )
            ca_file_sha = _durable_write_raw_bytes(ca_out_p, bytes(companion_att["raw_bytes"]))
            if ca_file_sha != companion_att["companion_attestations_sha256"]:
                raise RuntimeError(
                    "Durable archive write SHA-256 mismatch for companion_attestations.json"
                )
        elif ca_out_p.exists():
            raise RuntimeError(
                f"Stale {COMPANION_ATTESTATIONS_FILENAME} exists at {ca_out_p} without "
                "--companion-attestations-json (fail closed to preserve archive custody!)"
            )

        gate6_report = None
        g6_file_sha: str | None = None
        if run_gate6_probes:
            g6_raw = dev_adj._run_gate6_probes(
                "round11_unified",
                {},
                commit_sha=str(prov["git_head"]),
                companion_attestations=companion_att,
            )
            g6_out_p = output_dir / "gate6_probes.json"
            _durable_atomic_write_json(g6_out_p, g6_raw)
            g6_file_sha = _sha256_file(g6_out_p)
            gate6_report = dev_adj._load_gate6_json(
                g6_out_p,
                expected_commit_sha=str(prov["git_head"]),
                expected_variant="round11_unified",
                expected_oci_tree_sha1=str(prov["oci_tree_sha1"]),
                expected_estimator_config_sha256=(
                    (prov.get("baseline_config_provenance") or {}).get(
                        "round11_unified_default_config_sha256"
                    )
                ),
                expected_companion_attestations_sha256=ca_file_sha,
                verified_companion_attestations=companion_att,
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
            "companion_attestations_sha256": ca_file_sha,
            "authorization_record_sha256": auth_file_sha,
            "code_provenance": prov,
        }
        meta_out_p = output_dir / "run_meta.json"
        _durable_atomic_write_json(meta_out_p, run_meta)
        meta_file_sha = _sha256_file(meta_out_p)

        if n_errors > 0:
            raise RuntimeError(
                f"adv_r11_sealed finished with {n_errors} job error(s); refusing authoritative verification"
            )

        _lock_one_shot_claim_for_scoring(
            claim_handle,
            emission_commitments_sha256=comm_file_sha,
            run_meta_sha256=meta_file_sha,
            text_controls_sha256=tc_file_sha,
            gate6_probes_sha256=g6_file_sha,
            companion_attestations_sha256=ca_file_sha,
            authorization_record_sha256=auth_file_sha,
        )

        cand_all = _load_variant_jobs(jobs_root / "round11_unified")
        base_all = _load_variant_jobs(jobs_root / "v35_base")
        r10_base_all = _load_variant_jobs(jobs_root / "round10_unified")
        sc = dev_adj.score_records(
            cand_all,
            base_all,
            r10_base_all=r10_base_all,
            laws=sealed_laws,
            threshold_profile="r11_strict",
            gate6_report=gate6_report,
            suite_label=SUITE_NAME,
            manifest_sha256=EXPECTED_MANIFEST_SHA256,
            cand_dir_str=str(jobs_root / "round11_unified"),
            base_dir_str=str(jobs_root / "v35_base"),
            r10_base_dir_str=str(jobs_root / "round10_unified"),
            execution_n_errors=n_errors,
            expected_candidate_commit_sha=str(prov["git_head"]),
            expected_v35_commit_sha=str(prov["git_head"]),
            expected_r10_commit_sha=str(prov["git_head"]),
            expected_frozen_candidate_commit_sha=str(prov["frozen_estimator_commit"]),
            expected_baseline_oci_tree_sha1=str(prov["oci_tree_sha1"]),
            companion_attestations=companion_att,
        )
        _write_r11_scorecard_files(output_dir, sc)
        sc_file_sha = _sha256_file(output_dir / "scorecard_r11_strict.json")

        claim_file_sha = _complete_one_shot_execution_claim(
            claim_handle,
            emission_commitments_sha256=comm_file_sha,
            run_meta_sha256=meta_file_sha,
            text_controls_sha256=tc_file_sha,
            gate6_probes_sha256=g6_file_sha,
            companion_attestations_sha256=ca_file_sha,
            authorization_record_sha256=auth_file_sha,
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
        expected_companion_attestations_sha256=ca_file_sha,
        expected_auth_record_sha256=auth_file_sha,
        require_text_controls=True,
        recompute_scorecard=True,
        write_report=True,
    )
    print(
        f"[r11-sealed] COMPLETE wall={calendar_wall_sec}s sum_job_wall={round(sum_job_wall, 1)}s "
        f"verification_mode={ver_report['verification_mode']} "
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
        description="Fail-closed Round 11 `adv_r11_sealed` parallel evaluator & read-only offline verifier."
    )
    parser.add_argument(
        "--dry-run-plan",
        action="store_true",
        help="Print clean provenance & 880-job dual-baseline plan without accessing adv_r11_sealed.",
    )
    parser.add_argument(
        "--confirm-sealed-unseal",
        action="store_true",
        help="Mandatory explicit authorization flag to execute adv_r11_sealed one-shot run.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only offline fail-closed verification of pulled sealed artifacts & commitments (R9-13, R11-01).",
    )
    parser.add_argument(
        "--write-report",
        action="store_true",
        help="During --verify-only, explicitly write verification_report.json into --output-dir (default: read-only!).",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="During --verify-only, write verification report JSON to a separate external path without mutating --output-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output/artifact directory containing jobs/, predictions/, emission_commitments.jsonl.",
    )
    parser.add_argument(
        "--claim-root",
        type=Path,
        default=None,
        help=(
            "R11-01: During --verify-only, optional external directory holding relocated "
            "adv_r11_sealed.claim.json + ledger_head.json + completed_jobs.jsonl "
            "(must lie outside --output-dir; requires --expected-claim-sha256 for authoritative clearance)."
        ),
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
        help="Pinned 64-hex SHA-256 of completed one_shot_execution_claim.json (REQUIRED for relocated authoritative --verify-only).",
    )
    parser.add_argument(
        "--expected-gate6-sha256",
        type=str,
        default=None,
        help="Pinned 64-hex SHA-256 of gate6_probes.json (anchors offline Gate 6 verification).",
    )
    parser.add_argument(
        "--expected-companion-attestations-sha256",
        type=str,
        default=None,
        help="R11-02: Pinned 64-hex SHA-256 of archived companion_attestations.json.",
    )
    parser.add_argument(
        "--expected-auth-record-sha256",
        type=str,
        default=None,
        help="ASTRA11-M1-P0-07: Pinned 64-hex SHA-256 of archived authorization_record.json.",
    )
    parser.add_argument(
        "--auth-record",
        type=Path,
        default=None,
        help=(
            "ASTRA11-M1-P0-07: Authenticated M4 unsealing authorization JSON (schema oci_round_auth_v1); "
            "MANDATORY when executing with --confirm-sealed-unseal."
        ),
    )
    parser.add_argument(
        "--structural-only",
        action="store_true",
        help="During --verify-only, skip oracle rescore & full scorecard recomputation (sets authoritative_sealed_verified=False).",
    )
    parser.add_argument(
        "--run-gate6-probes",
        action="store_true",
        help="Also run frozen Gate-6 strict invariance probes on round11_unified.",
    )
    parser.add_argument(
        "--companion-attestations-json",
        type=Path,
        default=None,
        help=(
            "R11-02: Authenticated companion attestations JSON (schema r11_companion_attestations_v1) "
            "binding static_source_audit_passed, legacy_regression_passed, and golden_v2_digests_passed "
            "inline into Gate 6 (requires --run-gate6-probes)."
        ),
    )
    parser.add_argument(
        "--resume-interrupted-run",
        action="store_true",
        help="Recover an interrupted in_progress one-shot execution claim matching bit-identical provenance & ledger.",
    )
    args = parser.parse_args(argv)

    if args.dry_run_plan:
        prov = capture_r11_sealed_provenance(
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
            "expected_encoder_tokenizer_bundle_sha256": EXPECTED_ENCODER_TOKENIZER_BUNDLE_SHA256,
            "expected_encoder_tokenizer_json_sha256": EXPECTED_ENCODER_TOKENIZER_JSON_SHA256,
            "frozen_estimator_commit": FROZEN_ESTIMATOR_BASELINE_COMMIT,
            "frozen_r10_baseline_commit": FROZEN_R10_BASELINE_COMMIT,
            "frozen_r9_baseline_commit": FROZEN_R9_BASELINE_COMMIT,
            "clean_provenance_ok": ok_p,
            "clean_provenance_detail": msg_p,
            "code_provenance": prov,
        }
        print(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if args.verify_only:
        if args.output_dir is None:
            raise SystemExit("--output-dir is required with --verify-only")
        try:
            rep = verify_sealed_run(
                args.output_dir,
                expected_git_head=args.expected_git_head,
                expected_commitments_sha256=args.expected_commitments_sha256,
                expected_claim_sha256=args.expected_claim_sha256,
                expected_gate6_sha256=args.expected_gate6_sha256,
                expected_companion_attestations_sha256=args.expected_companion_attestations_sha256,
                expected_auth_record_sha256=args.expected_auth_record_sha256,
                recompute_scorecard=not bool(args.structural_only),
                claim_root=args.claim_root,
                write_report=bool(args.write_report),
                report_out=args.report_out,
            )
        except SealedVerificationError as exc:
            print(json.dumps(exc.accounting, indent=2, sort_keys=True, allow_nan=False))
            raise SystemExit(1) from exc
        print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
        return 0

    if not args.confirm_sealed_unseal:
        raise SystemExit(
            "ERROR: Refusing to access or run adv_r11_sealed without --confirm-sealed-unseal "
            "(or pass --dry-run-plan / --verify-only)."
        )
    if args.output_dir is None:
        raise SystemExit("--output-dir is required when executing adv_r11_sealed")
    if not args.expected_git_head:
        raise SystemExit("--expected-git-head is REQUIRED when executing adv_r11_sealed")
    if args.auth_record is None:
        raise SystemExit("--auth-record is REQUIRED when executing adv_r11_sealed")

    rep = run_r11_sealed_evaluation(
        args.output_dir,
        confirm_sealed_unseal=True,
        expected_git_head=args.expected_git_head,
        auth_record_json=args.auth_record,
        n_workers=int(args.n_workers),
        resume_interrupted_run=bool(args.resume_interrupted_run),
        run_gate6_probes=bool(args.run_gate6_probes),
        companion_attestations_json=args.companion_attestations_json,
    )
    print(json.dumps(rep, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
