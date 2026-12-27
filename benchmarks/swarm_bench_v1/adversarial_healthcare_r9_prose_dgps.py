"""Round 9 Supplemental Realistic Oncology-Prose Stress Bank (`adv_r9_prose_dev` & `adv_r9_prose_sealed`).

Standalone, strictly offline, SHA-256-locked causal benchmark loader & exact-oracle sampler
backed by pre-generated, 3-stage-certified **Rev 4 Long Messy Copy-Forward EHR Oncology Notes**
(``~1,150-2,300`` tokens/note, well past the 512-token boundary):
  - ``adv_r9_prose_dev``: 4 laws x 4 draws = 16 dev studies (locked pending Tri-Audit).
  - ``adv_r9_prose_sealed``: 4 strictly disjoint laws x 8 draws = 32 sealed studies
    (strictly sealed, ``adv_r9_prose_sealed_runs: 0`` until clean-HEAD freeze).

Zero runtime LLM dependency, zero network access, zero interference with core Round 9
``adversarial_healthcare_r9_dgps.py``.

Design & Identification Guarantees (Rev 4 Multi-Note — PG-1..PG-9, Theorist #771/#816, & External Astra Audit #1 Closed):
  1. Discrete scenarios (``S1, S2, S4``): Every note-present patient receives a realistic **multi-note
     longitudinal chart of ``6-13`` long messy dated pre-index notes** (``day in [-175, -1]``):
       - Visit 1 + ``2-3`` cascading copy-forward clinic notes + ``1-2`` mid neutral interim notes
         sampled at distinct ordered days strictly in ``[-175, cur_day - 8]``: each clinic note
         verbatim-copies ``EHR_A + K_stale + EHR_B_mid`` (``>= 688`` tok structurally across 100% of
         component combinations) + distinct closing footers ``EHR_B_foot_k`` sampled without replacement.
       - Current Oncology Visit (``cur_day in [-18, -10]``, ``>= 1,100`` tok structurally): verbatim-copies
         ``EHR_A + K_stale + EHR_B_mid`` (``>= 688`` tok), followed by ``K_curr`` (sampled strictly WITHOUT
         replacement from disjoint ``200 ctx + 48 q`` per-cell pools, built via Coin-Flip Equal-Shape
         Minimal-Pair synthesis + randomized split-position assertion insertion closing P0-01!) + a
         wide-variance 3-tier trailing footer ``EHR_B_foot_cur`` (``>= 180`` tok structurally).
       - ``n_trail in {1, 2, 3, 4, 5, 6}`` randomized trailing neutral admin/nursing notes at distinct
         ordered days in ``[cur_day + 1, -1]`` strictly independent of ``(Z_cur, Z_stale, A, Y)`` ->
         exact ``0%`` access for ``notes[-1]`` and exact ``1/6`` partial-access ceiling (Bayes AUROC
         ``<= 0.6528``) for every fixed interior offset ``notes[-2]..notes[-7]``.
       - ``Z_stale ~ Unif({0,1}^3)`` population-independent of ``(Z_cur, S_struct, A, Y, C)``
         (``I(K_stale; Z_cur, A, Y) === 0`` in population; finite-sample agreement ~0.40-0.60).
  2. Continuous narrative-buried SI numeric scenario (``S3``): Multi-note longitudinal chart of
     ``6-8`` long messy dated notes (``day in [-160, -1]``) with ``4x`` verbatim copy-forward of
     digit-free ``EHR_A_s3 + EHR_B_mid_s3 + EHR_BG_s3`` (``>= 713`` tok structurally across 100% of
     combinations), symmetric Early (``-60d``) and Recent (``-7d``) surveillance visits drawn from ONE
     SINGLE SHARED EXCHANGEABLE skeleton inventory (``512 ctx``, ``128 q``) via unordered without-replacement
     pair draws + independent per-patient fair 50/50 coin (closing P1-04 exact exchangeability!),
     neutral digit-free interim + ``1-3`` trailing admin notes, AND M1g/M1i ``P0-D01`` globally-``C^1``
     cross-visit physical log-ratio wave ``psi_j(log(V_r/V_e))`` using ``u_2(t) = (2*sin(2*pi*t) - sin(4*pi*t))/sqrt(2.5)``
     (display-rounded 3-digit grid ``N=250k`` MC ``r^2 <= 0.001`` across all 58 template-free families
     on final nonlinear targets per ``protocol_r9.md §1.3``) while preserving exact analytic ATE (``mc_se = 0.0``).
  3. Orthogonal MNAR + Unseen Capture Shift (``S4``): ``notes = ()`` (~25% MNAR in both ``ctx`` &
     ``q``) cleanly separated from ``pros`` (100% present in ``ctx``, withheld in 25% of ``q``),
     creating strictly unseen query states ``(notes=1, pros=0)`` & ``(notes=0, pros=0)`` with exact
     ``unseen_capture_query_mask`` and exact marginalized causal oracles ``E[Y(a) | X_obs]``.
  4. Per-row BLAKE2b-128 / PCG64 streams guarantee bit-exact query-prefix invariance on ``n_q``
     truncation across all 48 draws even under strict without-replacement cell sampling.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import math
import random
import re
import struct
from dataclasses import asdict, dataclass
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import expit, ndtr, ndtri

from benchmarks.swarm_bench_v1.schema import OracleTruth
from oci.swarm_pipeline import neural_numeric as nn
from oci.swarm_pipeline.schema import (
    FactualStudy,
    ModalityType,
    OutcomeType,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)

__all__ = [
    "R9_PROSE_DEV_BANK_SHA256",
    "R9_PROSE_SEALED_BANK_SHA256",
    "R9ProseLaw",
    "compute_r9_prose_dev_manifest",
    "compute_r9_prose_sealed_eval_manifest",
    "get_adversarial_healthcare_r9_prose_dev_laws",
    "get_adversarial_healthcare_r9_prose_sealed_eval_laws",
]

SplitType = Literal["dev", "sealed_eval"]

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_DEV_BANK_PATH = _ASSETS_DIR / "r9_prose_dev_bank.jsonl.gz"
_SEALED_BANK_PATH = _ASSETS_DIR / "r9_prose_sealed_bank.jsonl.gz"

# Pinned SHA-256 commitments over frozen deterministic (mtime=0) gzip JSONL prose banks.
# Populated & locked immediately upon build completion; verified fail-closed on every load!
R9_PROSE_DEV_BANK_SHA256 = "4413c9ccd4a1729bfbde6d917969730f2cae9eee16a6d53c6df884606cb33070"
R9_PROSE_SEALED_BANK_SHA256 = "9e329d22e7c2ff803624b61113bf4e5dd9cba50cd6da012a6eee104ebec00a5c"

_DEV_DRAWS = tuple(range(4))
_SEALED_DRAWS = tuple(range(8))

# Strictly distinct RNG roots from core R9 and all prior R1..R8 suites
_PROSE_DEV_ROOT = (8123456789, 2468135791, 9876543217, 731900101)
_PROSE_SEALED_ROOT = (6192837465, 5142369871, 3728194653, 842900202)

_SPLITS = ("context", "query", "study", "reference")
_PHASES = (
    "census",
    "manual",
    "specialty",
    "background",
    "assignment",
    "outcome",
    "followup",
    "shift_mask",
    "pool_perm",
    "id",
    "copy_forward",
)

_SURV_CFG = {
    "dev": {
        "horizon": 360.0,
        "assess": (45.0, 120.0, 225.0, 315.0),
        "censor": (75.0, 165.0, 270.0),
    },
    "sealed_eval": {
        "horizon": 300.0,
        "assess": (36.0, 102.0, 186.0, 264.0),
        "censor": (66.0, 144.0, 228.0),
    },
}

_STUDENT_DF_DEV = 5
_STUDENT_DF_SEALED = 6
_N_REF_MC = 250_000

_TRUNC_LO = -3.5
_TRUNC_HI = 3.5
_F_LO = float(ndtr(_TRUNC_LO))
_F_HI = float(ndtr(_TRUNC_HI))

_SMALL_MANUAL_CFG = {
    "dev": {"d": 10},
    "sealed_eval": {"d": 12},
}

# 100% disjoint structured channels between dev & sealed_eval (ZERO S3 analyte duplication!)
_PROSE_CHANNELS = {
    "dev": {
        "lab_primary": "crp_mg_l",
        "lab_bg": ("sodium_mmol_l", "magnesium_mg_dl"),
        "vital_primary": "pulse_ox_pct",
        "vital_bg": ("hr_rest_bpm", "dbp_mmhg"),
        "pro_primary": "symptom_burden_0_10",
        "pro_bg": ("appetite_0_10", "activity_0_10"),
    },
    "sealed_eval": {
        "lab_primary": "ferritin_ng_ml",
        "lab_bg": ("bicarb_mmol_l", "phosphorus_mg_dl"),
        "vital_primary": "systolic_bp_mmhg",
        "vital_bg": ("resp_freq_bpm", "oral_temp_c"),
        "pro_primary": "distress_index_0_10",
        "pro_bg": ("stamina_0_10", "comfort_0_10"),
    },
}

# 100% disjoint note types (ctx vs q, dev vs sealed_eval)
_PROSE_NOTE_TYPES = {
    ("dev", False): ("academic_oncology_progress", "tertiary_clinic_note", "outpatient_onc_consult"),
    ("dev", True): ("community_oncology_visit", "regional_clinic_summary", "ambulatory_cancer_note"),
    ("sealed_eval", False): ("consortium_onc_record", "specialty_clinic_entry", "subspecialty_progress_note"),
    ("sealed_eval", True): ("network_oncology_summary", "integrated_suite_note", "district_clinic_record"),
}

# 100% disjoint encounter settings & ICD/CPT codes vs ALL R1..R8, core R9, AND dev vs sealed_eval!
_PROSE_ENCOUNTER_SETTINGS = {
    "dev": ("thoracic_clinic", "infusion_bay", "ambulatory_lab", "outpatient_imaging"),
    "sealed_eval": ("specialty_suite", "day_hospital", "chemistry_unit", "diagnostic_center"),
}

_PROSE_ROUTINE_CODES = {
    "dev": {
        "icd": (
            "C34.11", "C18.9", "C50.919", "J98.4", "K59.1", "M85.80", "R63.0", "E87.6",
            "E83.42", "D64.81", "G62.0", "K12.31", "I82.409", "J90", "R04.2",
        ),
        "cpt": (
            "71260", "74178", "77067", "82947", "82378", "86140", "32554", "96413", "96415",
        ),
    },
    "sealed_eval": {
        "icd": (
            "C67.9", "C90.00", "C56.9", "C43.9", "N28.9", "M79.10", "R50.81", "R19.7",
            "E87.1", "E83.52", "D69.6", "G89.3", "K20.90", "I26.99", "R18.8", "R61",
        ),
        "cpt": (
            "99244", "99245", "74183", "72193", "78815", "82728", "83615", "84165",
            "86334", "38222", "96417", "96372",
        ),
    },
}

# S3 matched-unit non-patient calibration distractors (equal width W=3, equal unit char len!)
_S3_DISTRACTORS = {
    "dev": ("50.0 kg", "50.0 lb", "5.00 mm", "5.00 cm", "5.00 mL", "5.00 dL"),
    "sealed_eval": ("5.00 IU/mL", "5.00 kat/L", "5.00 umol/L", "5.00 mmol/L", "5.00 ug/L", "5.00 mg/L"),
}


# ---------------------------------------------------------------------------
# Frozen Bank Loader (SHA-256 Verified, Fail-Closed, Cached Offline)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LoadedProseBank:
    split: SplitType
    asset_sha256: str
    # discrete[(scenario, pool)][cell] -> tuple of certified K_curr texts (len 200 ctx, 48 q)
    discrete: dict[tuple[str, str], tuple[tuple[str, ...], ...]]
    # discrete_meta[(scenario, pool)][cell] -> tuple of (persona_idx, server_idx)
    discrete_meta: dict[tuple[str, str], tuple[tuple[tuple[int, int], ...], ...]]
    # discrete_stale[(scenario, pool)][cell] -> tuple of strictly disjoint K_stale texts (len 64 ctx, 24 q)
    discrete_stale: dict[tuple[str, str], tuple[tuple[str, ...], ...]]
    # discrete_stale_meta[(scenario, pool)][cell] -> tuple of (persona_idx, server_idx)
    discrete_stale_meta: dict[tuple[str, str], tuple[tuple[tuple[int, int], ...], ...]]
    # text_to_cell[(scenario, pool)][text] -> cell int in 0..7 (exact O(1) verification!)
    text_to_cell: dict[tuple[str, str], dict[str, int]]
    # stale_text_to_cell[(scenario, pool)][text] -> cell int in 0..7 (disjoint from text_to_cell!)
    stale_text_to_cell: dict[tuple[str, str], dict[str, int]]
    # s3[(pool, "shared")] -> tuple of certified exchangeable skeleton texts (512 ctx, 128 q)
    s3: dict[tuple[str, str], tuple[str, ...]]
    # ehr_shells[(scenario, pool, part)] -> tuple of neutral EHR boilerplate shells (128 ctx, 48 q)
    ehr_shells: dict[tuple[str, str, str], tuple[str, ...]]
    # ehr_shell_meta[(scenario, pool, part)] -> tuple of (persona_idx, server_idx, tier)
    ehr_shell_meta: dict[tuple[str, str, str], tuple[tuple[int, int, int], ...]]


@lru_cache(maxsize=4)
def _load_prose_bank(split: SplitType) -> _LoadedProseBank:
    path = _DEV_BANK_PATH if split == "dev" else _SEALED_BANK_PATH
    pinned = R9_PROSE_DEV_BANK_SHA256 if split == "dev" else R9_PROSE_SEALED_BANK_SHA256
    if not path.is_file():
        raise FileNotFoundError(f"Frozen Round 9 prose bank asset missing: {path}")
    raw_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if pinned == "PENDING_BUILD_FREEZE" or actual_sha != pinned:
        raise RuntimeError(
            f"SHA-256 integrity mismatch for {path.name}: expected={pinned}, actual={actual_sha}"
        )

    disc_buckets: dict[tuple[str, str, int], list[str]] = {}
    disc_meta_buckets: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    stale_buckets: dict[tuple[str, str, int], list[str]] = {}
    stale_meta_buckets: dict[tuple[str, str, int], list[tuple[int, int]]] = {}
    s3_buckets: dict[tuple[str, str], list[str]] = {}
    shell_buckets: dict[tuple[str, str, str], list[str]] = {}
    shell_meta_buckets: dict[tuple[str, str, str], list[tuple[int, int, int]]] = {}

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["split"] != split:
                raise RuntimeError(f"Cross-split contamination in {path.name}: {rec['split']} != {split}")
            sc = str(rec["scenario"])
            pl = str(rec["pool"])
            kind = str(rec.get("kind", "s3_kernel" if sc == "s3" else "k_curr"))
            txt = str(rec["text"])
            if "\n\n" in txt:
                raise RuntimeError(f"Internal double-newline in {path.name} ({kind}/{sc}/{pl})")
            if kind == "k_curr":
                cell = int(rec["cell"])
                disc_buckets.setdefault((sc, pl, cell), []).append(txt)
                disc_meta_buckets.setdefault((sc, pl, cell), []).append(
                    (int(rec["persona_idx"]), int(rec["server_idx"]))
                )
            elif kind == "k_stale":
                cell = int(rec["cell"])
                stale_buckets.setdefault((sc, pl, cell), []).append(txt)
                stale_meta_buckets.setdefault((sc, pl, cell), []).append(
                    (int(rec["persona_idx"]), int(rec["server_idx"]))
                )
            elif kind == "s3_kernel":
                vis = str(rec["visit"])
                s3_buckets.setdefault((pl, vis), []).append(txt)
            elif kind == "ehr_shell":
                part = str(rec["part"])
                shell_buckets.setdefault((sc, pl, part), []).append(txt)
                shell_meta_buckets.setdefault((sc, pl, part), []).append(
                    (int(rec["persona_idx"]), int(rec["server_idx"]), int(rec.get("tier", 0)))
                )
            else:
                raise RuntimeError(f"Unexpected record kind {kind!r} in {path.name}")

    discrete: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {}
    discrete_meta: dict[tuple[str, str], tuple[tuple[tuple[int, int], ...], ...]] = {}
    discrete_stale: dict[tuple[str, str], tuple[tuple[str, ...], ...]] = {}
    discrete_stale_meta: dict[tuple[str, str], tuple[tuple[tuple[int, int], ...], ...]] = {}
    text_to_cell: dict[tuple[str, str], dict[str, int]] = {}
    stale_text_to_cell: dict[tuple[str, str], dict[str, int]] = {}

    for sc in ("s1", "s2", "s4"):
        for pl, exp_cur, exp_st in (("ctx", 200, 32), ("q", 48, 16)):
            cells_t, meta_t = [], []
            st_cells_t, st_meta_t = [], []
            t2c: dict[str, int] = {}
            st2c: dict[str, int] = {}
            for c in range(8):
                txts = tuple(disc_buckets.get((sc, pl, c), ()))
                if len(txts) != exp_cur:
                    raise RuntimeError(
                        f"Bank {path.name} (k_curr {sc}/{pl}/cell={c}) expected {exp_cur}, got {len(txts)}"
                    )
                for tx in txts:
                    if tx in t2c:
                        raise RuntimeError(f"Duplicate K_curr across cells in {path.name} ({sc}/{pl})")
                    t2c[tx] = c
                cells_t.append(txts)
                meta_t.append(tuple(disc_meta_buckets[(sc, pl, c)]))

                stxts = tuple(stale_buckets.get((sc, pl, c), ()))
                if len(stxts) != exp_st:
                    raise RuntimeError(
                        f"Bank {path.name} (k_stale {sc}/{pl}/cell={c}) expected {exp_st}, got {len(stxts)}"
                    )
                for tx in stxts:
                    if tx in t2c or tx in st2c:
                        raise RuntimeError(f"K_stale collides with K_curr or duplicate in {path.name} ({sc}/{pl})")
                    st2c[tx] = c
                st_cells_t.append(stxts)
                st_meta_t.append(tuple(stale_meta_buckets[(sc, pl, c)]))

            discrete[(sc, pl)] = tuple(cells_t)
            discrete_meta[(sc, pl)] = tuple(meta_t)
            discrete_stale[(sc, pl)] = tuple(st_cells_t)
            discrete_stale_meta[(sc, pl)] = tuple(st_meta_t)
            text_to_cell[(sc, pl)] = t2c
            stale_text_to_cell[(sc, pl)] = st2c

    s3: dict[tuple[str, str], tuple[str, ...]] = {}
    for pl, expected_n in (("ctx", 512), ("q", 128)):
        txts = tuple(s3_buckets.get((pl, "shared"), ()))
        if len(txts) != expected_n:
            raise RuntimeError(
                f"Bank {path.name} (s3/{pl}/shared) expected {expected_n} skeletons, got {len(txts)}"
            )
        s3[(pl, "shared")] = txts

    ehr_shells: dict[tuple[str, str, str], tuple[str, ...]] = {}
    ehr_shell_meta: dict[tuple[str, str, str], tuple[tuple[int, int, int], ...]] = {}
    for sc in ("s1", "s2", "s3", "s4"):
        for pl, expected_n in (("ctx", 64), ("q", 32)):
            for part in ("ehr_a", "ehr_b_mid", "ehr_b_foot", "ehr_interim"):
                txts = tuple(shell_buckets.get((sc, pl, part), ()))
                if len(txts) != expected_n:
                    raise RuntimeError(
                        f"Bank {path.name} (ehr_shell {sc}/{pl}/{part}) expected {expected_n}, got {len(txts)}"
                    )
                if sc == "s3":
                    for tx in txts:
                        if re.search(r"\d", tx):
                            raise RuntimeError(f"Digit found in S3 ehr_shell ({pl}/{part}) in {path.name}")
                ehr_shells[(sc, pl, part)] = txts
                ehr_shell_meta[(sc, pl, part)] = tuple(shell_meta_buckets[(sc, pl, part)])

    return _LoadedProseBank(
        split=split,
        asset_sha256=actual_sha,
        discrete=discrete,
        discrete_meta=discrete_meta,
        discrete_stale=discrete_stale,
        discrete_stale_meta=discrete_stale_meta,
        text_to_cell=text_to_cell,
        stale_text_to_cell=stale_text_to_cell,
        s3=s3,
        ehr_shells=ehr_shells,
        ehr_shell_meta=ehr_shell_meta,
    )


# ---------------------------------------------------------------------------
# Law Spec, Active Manual Cols, & Deterministic Per-Row RNG Primitives
# ---------------------------------------------------------------------------


def _small_active_cols_for_law(split: SplitType, family_id: str, stream: int) -> tuple[int, ...]:
    if family_id == "prose_numeric_si_cont":
        return ()
    d = int(_SMALL_MANUAL_CFG[split]["d"])
    root = _PROSE_DEV_ROOT if split == "dev" else _PROSE_SEALED_ROOT
    seed_bytes = hashlib.blake2b(
        struct.pack("<6Q", *root, stream, 0x99A11AC7), digest_size=16
    ).digest()
    prng = np.random.Generator(np.random.PCG64(int.from_bytes(seed_bytes, "little")))
    return (int(prng.integers(0, d)),)


@dataclass(frozen=True)
class R9ProseLaw:
    law_id: str
    family_id: str
    stress_family: str  # "PROSE_S1".."PROSE_S4"
    split: SplitType
    evaluation_group: str
    outcome_type: OutcomeType
    modality: ModalityType
    stream: int
    n_ctx: int
    n_q: int
    structurally_identified: bool = True
    identification_status: str = "point_identified"
    ate_feasible: bool = True
    ate_infeasibility_kind: str | None = None
    cate_feasible: bool = True
    cate_is_null_or_underpowered: bool = False
    has_unseen_capture_shift: bool = False

    @property
    def draws(self) -> tuple[int, ...]:
        return _DEV_DRAWS if self.split == "dev" else _SEALED_DRAWS

    @property
    def active_manual_cols(self) -> tuple[int, ...]:
        return _small_active_cols_for_law(self.split, self.family_id, self.stream)

    def sample_draw(self, i: int) -> tuple[FactualStudy, OracleTruth]:
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or int(i) not in self.draws:
            raise ValueError(f"draw must be an integer in {self.draws}, got {i!r}")
        return _draw(self, int(i))


def _build_laws(split: SplitType) -> tuple[R9ProseLaw, ...]:
    prefix = "r9_prose_dev" if split == "dev" else "r9_prose_sealed"
    base = 5100 if split == "dev" else 6200
    n_ctx = 1024 if split == "dev" else 1120
    n_q = 200
    return (
        R9ProseLaw(
            f"{prefix}_s1_ric_confounded_null_bin",
            "prose_ric_confounded_null_bin",
            "PROSE_S1",
            split,
            "prose_ric_null",
            "binary",
            "multimodal",
            base + 1,
            n_ctx,
            n_q,
            cate_feasible=False,
            cate_is_null_or_underpowered=True,
        ),
        R9ProseLaw(
            f"{prefix}_s2_powered_cate_cont",
            "prose_powered_cate_cont",
            "PROSE_S2",
            split,
            "prose_calibration_hte",
            "continuous",
            "multimodal",
            base + 2,
            n_ctx,
            n_q,
        ),
        R9ProseLaw(
            f"{prefix}_s3_numeric_si_cont",
            "prose_numeric_si_cont",
            "PROSE_S3",
            split,
            "prose_numeric_si",
            "continuous",
            "multimodal",
            base + 3,
            n_ctx,
            n_q,
        ),
        R9ProseLaw(
            f"{prefix}_s4_whole_mod_missing_rmst",
            "prose_whole_mod_missing_rmst",
            "PROSE_S4",
            split,
            "prose_missingness_shift",
            "rmst",
            "multimodal",
            base + 4,
            n_ctx,
            n_q,
            has_unseen_capture_shift=True,
        ),
    )


_DEV_LAWS = _build_laws("dev")
_SEALED_LAWS = _build_laws("sealed_eval")


def get_adversarial_healthcare_r9_prose_dev_laws() -> tuple[R9ProseLaw, ...]:
    return _DEV_LAWS


def get_adversarial_healthcare_r9_prose_sealed_eval_laws() -> tuple[R9ProseLaw, ...]:
    return _SEALED_LAWS


def _fast_seed_int(law: R9ProseLaw, i: int, split: str, phase: str, *extra: int) -> int:
    root = _PROSE_DEV_ROOT if law.split == "dev" else _PROSE_SEALED_ROOT
    vals = (*root, law.stream, i, _SPLITS.index(split), _PHASES.index(phase), *extra)
    buf = struct.pack(f"<{len(vals)}Q", *(int(v) & 0xFFFFFFFFFFFFFFFF for v in vals))
    return int.from_bytes(hashlib.blake2b(buf, digest_size=16).digest(), "little")


def _rng(law: R9ProseLaw, i: int, split: str, phase: str, *extra: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(_fast_seed_int(law, i, split, phase, *extra)))


def _row_renderer(law: R9ProseLaw, i: int, split: str, phase: str, row_idx: int) -> random.Random:
    return random.Random(_fast_seed_int(law, i, split, phase, row_idx))


# ---------------------------------------------------------------------------
# Exact Discrete-Census Primitives & Survival Math
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Arm:
    mu: np.ndarray
    variance: np.ndarray
    residual: np.ndarray
    hazard: np.ndarray | None = None
    follow: np.ndarray | None = None


@dataclass(frozen=True)
class _CensusTable:
    x: np.ndarray
    mass: np.ndarray
    prop: np.ndarray
    a0: _Arm
    a1: _Arm

    @property
    def tau(self) -> np.ndarray:
        return self.a1.mu - self.a0.mu


@dataclass(frozen=True)
class _Reference:
    ate: float
    cate_sd: float
    randomized_sd: float
    eif_variance: float
    kappa: float
    z: float
    naive_bias: float
    unstratified_manski_bounds: tuple[float, float] | None
    reference_mc_n: int | None = None
    reference_ate_mc_se: float | None = None


def _grid(*axes: Any) -> np.ndarray:
    return np.asarray(list(itertools.product(*axes)), dtype=np.int64)


def _binary_arm(mu: np.ndarray) -> _Arm:
    p = np.asarray(mu, dtype=np.float64)
    v = p * (1.0 - p)
    return _Arm(p, v, v)


def _score_arm(mu: np.ndarray, sd: np.ndarray) -> _Arm:
    m = np.asarray(mu, dtype=np.float64)
    v = np.asarray(sd, dtype=np.float64) ** 2
    return _Arm(m, v, v)


def _survival_arm(
    split: SplitType,
    hazards: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    keeps: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> _Arm:
    cfg = _SURV_CFG[split]
    assess = cfg["assess"]
    horizon = float(cfg["horizon"])
    h = np.column_stack([np.asarray(x, dtype=np.float64) for x in hazards])
    k2, k3, k4 = [np.asarray(x, dtype=np.float64) for x in keeps]
    g = np.column_stack((np.ones_like(k2), k2, k2 * k3, k2 * k3 * k4))
    surv = np.column_stack(
        (
            np.ones_like(k2),
            1.0 - h[:, 0],
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]),
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]) * (1.0 - h[:, 2]),
        )
    )
    mean = np.full_like(k2, horizon)
    variance = np.zeros_like(mean)
    residual = np.zeros_like(mean)
    for j in reversed(range(4)):
        hj, gj = h[:, j], g[:, j]
        innov = surv[:, j] * hj * (1.0 - hj) * (assess[j] - mean) ** 2
        variance += innov
        residual += np.divide(innov, gj, where=gj > 0.0, out=np.full_like(gj, np.inf))
        mean = hj * assess[j] + (1.0 - hj) * mean
    return _Arm(mean, variance, residual, h, g)


def _pop_s1_ric_null_bin(law: R9ProseLaw) -> _CensusTable:
    # Columns: (m1, b1, b2, b3, ldelta, pro_s)
    # Exact uniform 1/64 mass -> exact 1/8 per text cell & exact 0.0 marginal cov on every covariate!
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, b1, b2, b3, ldelta, pro_s = x.T
    ms = 2.0 * m1 - 1.0
    mass = np.full(len(x), 1.0 / len(x), dtype=np.float64)
    if law.split == "dev":
        # Three variable-disjoint 2-way interactions -> EXACT 0.0 marginal covariance on ALL 6 variables!
        inter = 1.45 * (b1 * ldelta) + 1.15 * (b2 * pro_s) + 1.05 * (b3 * ms)
        e = 0.10 + 0.80 * expit(inter)
        p = expit(1.15 * inter)
    else:
        inter = -1.15 * (b1 * b2 * ldelta) + 1.00 * (b2 * b3 * pro_s) - 0.90 * (b1 * ms * pro_s) + 0.80 * (b3 * ldelta)
        e = 0.10 + 0.80 * expit(inter)
        p = expit(1.10 * inter)
    arm = _binary_arm(p)
    return _CensusTable(x, mass, e, arm, arm)


def _pop_s2_powered_cate_cont(law: R9ProseLaw) -> _CensusTable:
    # Columns: (m1, b1, b2, b3, lab_s, pro_s)
    # Correlated cross-modal distribution normalized per (b1, b2, b3) cell -> EXACT 1/8 text marginal!
    x = _grid((0, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1), (-1, 1))
    m1, b1, b2, b3, lab_s, pro_s = x.T
    ms = 2.0 * m1 - 1.0
    if law.split == "dev":
        lw = 0.38 * b1 * lab_s + 0.35 * b2 * pro_s + 0.30 * b3 * ms
    else:
        lw = -0.36 * b1 * pro_s + 0.38 * b2 * lab_s - 0.32 * b3 * ms
    mass = np.zeros(len(x), dtype=np.float64)
    for bb1, bb2, bb3 in itertools.product((-1, 1), repeat=3):
        msk = (b1 == bb1) & (b2 == bb2) & (b3 == bb3)
        w_sub = np.exp(lw[msk] - np.max(lw[msk]))
        mass[msk] = (1.0 / 8.0) * (w_sub / w_sub.sum())
    if law.split == "dev":
        e = 0.12 + 0.76 * expit(-0.10 + 0.65 * b1 + 0.55 * b2 + 0.55 * b3 + 0.60 * lab_s + 0.45 * pro_s + 0.35 * ms + 0.45 * b1 * lab_s)
        mu0 = 42.0 + 4.8 * b1 + 4.2 * b2 + 3.8 * b3 + 4.5 * lab_s + 3.6 * pro_s + 2.8 * ms + 3.4 * b1 * b2 - 2.6 * b3 * lab_s
        tau = 1.6 + 4.8 * b1 - 4.2 * b2 + 3.6 * b3 * lab_s + 3.0 * b2 * pro_s - 2.4 * ms
        sd0 = 3.2 + 1.8 * (b1 == 1) + 1.4 * (lab_s == 1)
        sd1 = 3.0 + 2.0 * (b2 == 1) + 1.5 * (b3 == -1)
    else:
        e = 0.12 + 0.76 * expit(0.12 - 0.62 * b1 + 0.58 * b2 - 0.52 * b3 - 0.55 * lab_s + 0.48 * pro_s - 0.35 * ms - 0.45 * b2 * pro_s)
        mu0 = 28.0 - 4.6 * b1 + 4.4 * b2 - 3.9 * b3 - 4.2 * lab_s + 3.8 * pro_s - 2.9 * ms - 3.2 * b2 * b3 + 2.7 * b1 * pro_s
        tau = -1.4 - 4.6 * b1 + 4.4 * b3 - 3.5 * b2 * lab_s + 3.1 * b1 * pro_s + 2.5 * ms
        sd0 = 3.0 + 1.9 * (b2 == -1) + 1.5 * (pro_s == 1)
        sd1 = 3.3 + 1.7 * (b1 == 1) + 1.6 * (lab_s == -1)
    return _CensusTable(x, mass, e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1))


def _pop_s4_mnar_unseen_rmst(law: R9ProseLaw) -> _CensusTable:
    # Columns: (m1, note_pres, b1, b2, b3, lab_s, pro_s)
    # Notice: pro_s is the LAST column so _marginalize_shifted_query integrates out pro_s cleanly!
    # When note_pres == 0 (notes = ()), (b1, b2, b3) == (0, 0, 0) (collapsed latent marginalization!).
    rows: list[tuple[int, int, int, int, int, int, int]] = []
    for m1 in (0, 1):
        for lab_s in (-1, 1):
            for pro_s in (-1, 1):
                rows.append((m1, 0, 0, 0, 0, lab_s, pro_s))
                for b1, b2, b3 in itertools.product((-1, 1), repeat=3):
                    rows.append((m1, 1, b1, b2, b3, lab_s, pro_s))
    x = np.asarray(rows, dtype=np.int64)
    m1, npres, b1, b2, b3, lab_s, pro_s = x.T
    ms = 2.0 * m1 - 1.0

    # Latent severity w in {0, 1} drives MNAR notes=() (~25% missing in BOTH ctx and q!)
    def lik(w: int) -> np.ndarray:
        if law.split == "dev":
            p_n = 0.86 if w == 0 else 0.64  # MNAR: sicker patients more likely to have missing notes=()
            p_b = 0.42 if w == 0 else 0.58  # Keeps every text cell <= 0.115 marginal mass -> 0 pool overflow!
            p_l = 0.25 if w == 0 else 0.75
            p_p = 0.24 if w == 0 else 0.76
        else:
            p_n = 0.64 if w == 0 else 0.86  # Reversed MNAR direction on sealed!
            p_b = 0.58 if w == 0 else 0.42
            p_l = 0.74 if w == 0 else 0.26
            p_p = 0.75 if w == 0 else 0.25
        pn = np.where(npres == 1, p_n, 1.0 - p_n)
        pb1 = np.where(npres == 0, 1.0, np.where(b1 == 1, p_b, 1.0 - p_b))
        pb2 = np.where(npres == 0, 1.0, np.where(b2 == 1, p_b, 1.0 - p_b))
        pb3 = np.where(npres == 0, 1.0, np.where(b3 == 1, p_b, 1.0 - p_b))
        pl = np.where(lab_s == 1, p_l, 1.0 - p_l)
        pp = np.where(pro_s == 1, p_p, 1.0 - p_p)
        return pn * pb1 * pb2 * pb3 * pl * pp

    prior = (0.36 + 0.28 * m1) if law.split == "dev" else (0.38 + 0.24 * m1)
    w0 = (1.0 - prior) * lik(0)
    w1 = prior * lik(1)
    mass = np.where(m1 == 1, 0.48, 0.52) * (w0 + w1)
    mass /= mass.sum()
    post = w1 / (w0 + w1)
    miss_n = (npres == 0).astype(np.float64)
    txt_sum = (b1 + b2 + b3) / 3.0  # 0 when notes=()

    if law.split == "dev":
        e = np.clip(0.13 + 0.74 * expit(-0.15 + 0.95 * (2 * post - 1) + 0.55 * miss_n + 0.55 * txt_sum + 0.45 * lab_s + 0.50 * pro_s + 0.30 * ms), 0.10, 0.90)
        prog = 0.55 * (2 * post - 1) + 0.45 * miss_n + 0.40 * txt_sum + 0.35 * lab_s + 0.40 * pro_s + 0.25 * ms
        mod = 0.70 * b1 - 0.55 * b2 + 0.45 * b3 + 0.55 * pro_s - 0.45 * miss_n + 0.35 * lab_s

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.95 + 0.55 * prog + a * (0.85 - 0.85 * mod)), 0.03, 0.65)
            h2 = np.clip(expit(-1.60 + 0.55 * prog + a * (0.05 - 0.95 * mod)), 0.03, 0.65)
            h3 = np.clip(expit(-1.25 + 0.55 * prog + a * (-0.70 - 0.95 * mod)), 0.03, 0.65)
            h4 = np.clip(expit(-1.10 + 0.50 * prog + a * (-0.90 - 0.85 * mod)), 0.03, 0.65)
            k2 = np.clip(0.90 - 0.04 * m1 - 0.04 * (lab_s == 1) - 0.03 * a, 0.75, 0.96)
            k3 = np.clip(0.88 - 0.04 * miss_n - 0.03 * (pro_s == 1) + 0.02 * a, 0.75, 0.96)
            k4 = np.clip(0.86 - 0.04 * m1 - 0.02 * a, 0.75, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))
    else:
        e = np.clip(0.13 + 0.74 * expit(0.15 - 0.90 * (2 * post - 1) - 0.50 * miss_n + 0.55 * txt_sum - 0.45 * lab_s + 0.50 * pro_s - 0.30 * ms), 0.10, 0.90)
        prog = -0.50 * (2 * post - 1) + 0.45 * miss_n - 0.40 * txt_sum + 0.40 * lab_s - 0.35 * pro_s + 0.25 * ms
        mod = -0.65 * b1 + 0.60 * b2 - 0.45 * b3 - 0.55 * pro_s + 0.45 * miss_n + 0.35 * lab_s

        def arm(a: int) -> _Arm:
            h1 = np.clip(expit(-1.90 + 0.55 * prog + a * (0.80 - 0.90 * mod)), 0.03, 0.65)
            h2 = np.clip(expit(-1.55 + 0.55 * prog + a * (-0.05 - 0.95 * mod)), 0.03, 0.65)
            h3 = np.clip(expit(-1.22 + 0.55 * prog + a * (-0.75 - 0.95 * mod)), 0.03, 0.65)
            h4 = np.clip(expit(-1.08 + 0.50 * prog + a * (-0.90 - 0.85 * mod)), 0.03, 0.65)
            k2 = np.clip(0.90 - 0.04 * m1 - 0.04 * (pro_s == 1) - 0.03 * a, 0.75, 0.96)
            k3 = np.clip(0.88 - 0.04 * miss_n - 0.03 * (lab_s == 1) + 0.02 * a, 0.75, 0.96)
            k4 = np.clip(0.86 - 0.04 * m1 - 0.02 * a, 0.75, 0.95)
            return _survival_arm(law.split, (h1, h2, h3, h4), (k2, k3, k4))

    return _CensusTable(x, mass, e, arm(0), arm(1))


@lru_cache(maxsize=16)
def _census_population(law: R9ProseLaw) -> _CensusTable:
    if law.family_id == "prose_ric_confounded_null_bin":
        t = _pop_s1_ric_null_bin(law)
    elif law.family_id == "prose_powered_cate_cont":
        t = _pop_s2_powered_cate_cont(law)
    elif law.family_id == "prose_whole_mod_missing_rmst":
        t = _pop_s4_mnar_unseen_rmst(law)
    else:
        raise ValueError(f"Not a discrete-census law: {law.family_id}")
    assert np.all(t.mass > 0.0) and abs(float(t.mass.sum()) - 1.0) < 1e-12
    assert np.all((t.prop > 0.0) & (t.prop < 1.0))
    return t


@lru_cache(maxsize=16)
def _small_manual_cutoffs(law: R9ProseLaw) -> tuple[tuple[int, float, float], ...]:
    active = law.active_manual_cols
    if not active:
        return ()
    t = _census_population(law)
    col_idx = active[0]
    p1 = float(t.mass[t.x[:, 0] == 1].sum())
    u_target = _F_HI - p1 * (_F_HI - _F_LO)
    c0 = float(ndtri(u_target))
    c_grid = (math.floor(c0 * 1_000_000.0) + 0.5) / 1_000_000.0
    u_cut = float(ndtr(c_grid))
    return ((col_idx, c_grid, u_cut),)


# ---------------------------------------------------------------------------
# S3 Continuous Overlapping-Scale Pure-SI Numeric Law (P0-R02 / P0-C02 / P0-D01 Closed!)
# ---------------------------------------------------------------------------


_S3_DISP_BOUNDS: dict[SplitType, tuple[tuple[float, float, int], ...]] = {
    "dev": ((40.0, 58.0, 1), (3.00, 9.00, 2), (2.00, 9.60, 2)),
    "sealed_eval": ((2.00, 9.60, 2), (2.00, 9.60, 2), (2.00, 9.60, 2)),
}


def _draw_s3_numeric_values(split: SplitType, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw 6 printed values (3 early, 3 recent) strictly INDEPENDENT of 6 50/50 SI unit coins!

    M1g [APPROVED: P0-D01_DESIGN] (#835/#836):
      - Constant printed digit width ``W === 3`` on 100% of values across all 6 slots!
      - Equal unit-token char lengths across paired branches (``kg/lb=2``, ``cm/mm=2``, ``mL/dL=2``;
        sealed pairs equally matched & strictly disjoint from both prose_dev and core adv_r9_sealed)!
      - Strict positive cross-visit ratio gap ``(b_j / a_j)^2 < R_j`` on ALL 6 analytes so the 3 ratio
        branches ``[-log R_j - L_j, -log R_j + L_j]``, ``[-L_j, +L_j]``, ``[+log R_j - L_j, +log R_j + L_j]``
        are strictly disjoint, enabling the globally ``C^1``-smooth ratio wave ``psi_j(log(V_r/V_e))``!
    """
    cols = []
    for lo_b, hi_b, _ in _S3_DISP_BOUNDS[split]:
        cols.append(np.exp(rng.uniform(math.log(lo_b), math.log(hi_b), n)))
        cols.append(np.exp(rng.uniform(math.log(lo_b), math.log(hi_b), n)))
    disp = np.column_stack(cols).astype(np.float64)
    uflags = rng.integers(0, 2, size=(n, 6), dtype=np.int64)
    return disp, uflags


def _format_s3_si_value(split: SplitType, slot_idx: int, raw_disp: float, uflag: int) -> tuple[str, float]:
    """Format constant-width (W=3) equal-char-unit string using unified np.round (0.0 ULP parity, P2-F01)
    AND return exact canonical SI value matching ``neural_numeric`` canonicalization."""
    if split == "dev":
        if slot_idx in (0, 1):
            d = float(np.round(raw_disp, 1))
            if uflag == 0:
                return f"{d:.1f} lb", float(d * 453.59237)
            return f"{d:.1f} kg", float(d * 1000.0)
        if slot_idx in (2, 3):
            d = float(np.round(raw_disp, 2))
            if uflag == 0:
                return f"{d:.2f} mm", float(d * 0.1)
            return f"{d:.2f} cm", float(d)
        d = float(np.round(raw_disp, 2))
        if uflag == 0:
            return f"{d:.2f} mL", float(d)
        return f"{d:.2f} dL", float(d * 100.0)

    if slot_idx in (0, 1):
        d = float(np.round(raw_disp, 2))
        if uflag == 0:
            return f"{d:.2f} IU/mL", float(d * 1e3)
        return f"{d:.2f} kat/L", float(d * 6e7)
    if slot_idx in (2, 3):
        d = float(np.round(raw_disp, 2))
        if uflag == 0:
            return f"{d:.2f} umol/L", float(d * 1e-3)
        return f"{d:.2f} mmol/L", float(d)
    d = float(np.round(raw_disp, 2))
    if uflag == 0:
        return f"{d:.2f} ug/L", float(d * 1e-7)
    return f"{d:.2f} mg/L", float(d * 1e-4)


def _canonicalize_s3_batch(split: SplitType, raw_disp: np.ndarray, uflags: np.ndarray) -> np.ndarray:
    canon = np.empty_like(raw_disp, dtype=np.float64)
    if split == "dev":
        for j in (0, 1):
            d = np.round(raw_disp[:, j], 1)
            canon[:, j] = np.where(uflags[:, j] == 0, d * 453.59237, d * 1000.0)
        for j in (2, 3):
            d = np.round(raw_disp[:, j], 2)
            canon[:, j] = np.where(uflags[:, j] == 0, d * 0.1, d)
        for j in (4, 5):
            d = np.round(raw_disp[:, j], 2)
            canon[:, j] = np.where(uflags[:, j] == 0, d, d * 100.0)
    else:
        for j in (0, 1):
            d = np.round(raw_disp[:, j], 2)
            canon[:, j] = np.where(uflags[:, j] == 0, d * 1e3, d * 6e7)
        for j in (2, 3):
            d = np.round(raw_disp[:, j], 2)
            canon[:, j] = np.where(uflags[:, j] == 0, d * 1e-3, d)
        for j in (4, 5):
            d = np.round(raw_disp[:, j], 2)
            canon[:, j] = np.where(uflags[:, j] == 0, d * 1e-7, d * 1e-4)
    return canon


def _eval_s3_numeric_law(law: R9ProseLaw, canon_vals: np.ndarray) -> tuple[np.ndarray, _Arm, _Arm]:
    """M1g [APPROVED: P0-D01_DESIGN] (#835/#836): Globally C^1-smooth 1D function of the cross-visit
    physical SI log-ratio ``z_j = log(V_{j,rec} / V_{j,early})``:
        u_2(t) = (2*sin(2*pi*t) - sin(4*pi*t)) / sqrt(2.5)   for |t| <= 1,  0 outside
        psi_j(z) = -u_2(z / L_j) + u_2((z - log R_j) / L_j) + u_2((z + log R_j) / L_j)
    Exact analytic properties:
      1. Globally C^1-smooth on R (u_2(+-1) = u_2'(+-1) = 0, zero branch-seam jump, P2-F01).
      2. Algebraically equals -(s_e*s_r)*u_2((x_r-x_e)/L_j) on continuous displays -> exact 0.0000
         continuous-wave correlation against EVERY single-visit additive unit-signed statistic
         s(u_r)*b(D_r) - s(u_e)*b(D_e) (all Astra #1e/#1f linear, quadratic, middle-rank, 3-level
         folded-rank, 9 leading-digit categories, AND arbitrary b*(D) in L^2!).
      3. Exact E[T * u_2(T)] = integral_{-1}^1 (1-|t|) * t * u_2(t) dt === 0 -> even 2-visit same-unit
         attacks (s_e*s_r)*(b(D_r)-b(D_e)) have exact 0.0000 continuous-wave correlation for ALL linear
         & midpoint-symmetric b in L^2; on the rounded 3-digit display grid & final nonlinear targets,
         all 58 template-free families satisfy the M1j protocol_r9.md §1.3 N=250k MC ceiling r^2 <= 0.001!
      4. Strictly odd in (early <-> recent) -> exact 0 continuous-wave order-sym, unit-blind,
         value-blind, & exact analytic ATE (+1.25 dev, -1.15 sealed, mc_se === 0.0) with strong
         canonical SI recovery!"""
    v1e = np.maximum(canon_vals[:, 0], 1e-18)
    v1r = np.maximum(canon_vals[:, 1], 1e-18)
    v2e = np.maximum(canon_vals[:, 2], 1e-18)
    v2r = np.maximum(canon_vals[:, 3], 1e-18)
    v3e = np.maximum(canon_vals[:, 4], 1e-18)
    v3r = np.maximum(canon_vals[:, 5], 1e-18)

    if law.split == "dev":
        l1, lr1 = math.log(58.0 / 40.0), math.log(1.0 / 0.45359237)
        l2, lr2 = math.log(9.00 / 3.00), math.log(10.0)
        l3, lr3 = math.log(9.60 / 2.00), math.log(100.0)
    else:
        l1, lr1 = math.log(9.60 / 2.00), math.log(60000.0)
        l2, lr2 = math.log(9.60 / 2.00), math.log(1000.0)
        l3, lr3 = math.log(9.60 / 2.00), math.log(1000.0)

    inv_s = 1.0 / math.sqrt(2.5)

    def _u2(t: np.ndarray) -> np.ndarray:
        inside = np.abs(t) <= 1.0
        tc = np.where(inside, t, 0.0)
        return np.where(inside, (2.0 * np.sin(2.0 * math.pi * tc) - np.sin(4.0 * math.pi * tc)) * inv_s, 0.0)

    def _psi(z: np.ndarray, L: float, log_r: float) -> np.ndarray:
        return -_u2(z / L) + _u2((z - log_r) / L) + _u2((z + log_r) / L)

    p1 = _psi(np.log(v1r / v1e), l1, lr1)
    p2 = _psi(np.log(v2r / v2e), l2, lr2)
    p3 = _psi(np.log(v3r / v3e), l3, lr3)
    p123 = p1 * p2 * p3  # product of 3 odd independent waves -> still odd, 0 mean, nonlinear interactive!

    if law.split == "dev":
        e = 0.12 + 0.76 * expit(1.05 * p1 - 0.95 * p2 + 0.85 * p3 + 0.25 * p123)
        mu0 = 40.0 + 6.8 * p1 - 6.2 * p2 + 5.4 * p3 + 1.5 * p123
        tau = 1.25 + 6.0 * p1 + 5.4 * p2 - 4.8 * p3 - 1.2 * p123
        sd0 = 4.0 + 0.45 * expit(p1)
        sd1 = 4.4 + 0.45 * expit(-p2)
        return e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1)

    e = 0.12 + 0.76 * expit(-1.05 * p1 + 0.95 * p2 - 0.85 * p3 - 0.25 * p123)
    mu0 = 32.0 - 6.6 * p1 + 6.4 * p2 - 5.2 * p3 - 1.5 * p123
    tau = -1.15 - 5.8 * p1 + 5.6 * p2 + 5.0 * p3 + 1.2 * p123
    sd0 = 4.2 + 0.45 * expit(-p1)
    sd1 = 4.5 + 0.45 * expit(p2)
    return e, _score_arm(mu0, sd0), _score_arm(mu0 + tau, sd1)


# ---------------------------------------------------------------------------
# Population Reference Computation (Exact Census for S1/S2/S4, Analytic ATE + 250k MC for S3)
# ---------------------------------------------------------------------------


def _rmst_observed_manski_endpoints(split: SplitType, arm: _Arm) -> tuple[np.ndarray, np.ndarray]:
    """Expected factual individual RMST Manski lower/upper endpoints E[Y^lo|X,A=a], E[Y^hi|X,A=a]
    accounting explicitly for right-censoring at assess/censor schedules (AUD-PROSE-P0-1; matches core R9)."""
    cfg = _SURV_CFG[split]
    assess = np.array(cfg["assess"], dtype=np.float64)
    censor = np.array(cfg["censor"], dtype=np.float64)
    H = float(cfg["horizon"])
    assert arm.hazard is not None and arm.follow is not None
    h, g = arm.hazard, arm.follow
    n = len(h)
    s = np.column_stack(
        (
            np.ones(n),
            1.0 - h[:, 0],
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]),
            (1.0 - h[:, 0]) * (1.0 - h[:, 1]) * (1.0 - h[:, 2]),
            np.prod(1.0 - h, axis=1),
        )
    )
    p_fail = np.column_stack((s[:, 0] * h[:, 0], s[:, 1] * h[:, 1], s[:, 2] * h[:, 2], s[:, 3] * h[:, 3], s[:, 4]))
    p_c = np.column_stack((1.0 - g[:, 1], g[:, 1] - g[:, 2], g[:, 2] - g[:, 3], g[:, 3]))
    ev_times = np.append(assess, H)
    c_times = np.append(censor, H)
    el = np.zeros(n, dtype=np.float64)
    eh = np.zeros(n, dtype=np.float64)
    for jf, tf in enumerate(ev_times):
        for jc, tc in enumerate(c_times):
            w_fc = p_fail[:, jf] * p_c[:, jc]
            obs_t = min(float(tf), float(tc))
            cens_early = (float(tc) < float(tf)) and (float(tc) < H)
            el += w_fc * obs_t
            eh += w_fc * (H if cens_early else obs_t)
    return el, eh


def _population_stats(
    mass: np.ndarray,
    e: np.ndarray,
    a0: _Arm,
    a1: _Arm,
    outcome_type: OutcomeType,
    horizon: float | None,
    n_ctx: int,
    split: SplitType | None = None,
) -> _Reference:
    tau = a1.mu - a0.mu
    ate = float(mass @ tau)
    cate_var = max(0.0, float(mass @ ((tau - ate) ** 2)))
    cate_sd = math.sqrt(cate_var)

    # Fair-randomization marginal SD
    m_rand = 0.5 * float(mass @ a0.mu) + 0.5 * float(mass @ a1.mu)
    v_rand = 0.5 * float(mass @ (a0.variance + (a0.mu - m_rand) ** 2)) + 0.5 * float(
        mass @ (a1.variance + (a1.mu - m_rand) ** 2)
    )
    rand_sd = math.sqrt(max(v_rand, 1e-12))

    # EIF variance & Kish overlap kappa
    eif_var = float(mass @ (a1.residual / e + a0.residual / (1.0 - e) + (tau - ate) ** 2))
    p1 = float(mass @ e)
    p0 = 1.0 - p1
    w1_sq = float(mass @ (e / (e ** 2)))  # E[A / e^2] = E[1/e]
    w0_sq = float(mass @ ((1.0 - e) / ((1.0 - e) ** 2)))  # E[(1-A)/(1-e)^2] = E[1/(1-e)]
    # Standard overlap efficiency kappa = 4 / E[1/e + 1/(1-e)]
    kappa = float(4.0 / max(w1_sq + w0_sq, 4.0))

    # 1D oracle Robinson score z-stat
    v_score = float(mass @ (e * (1.0 - e) * ((tau - ate) ** 2)))
    if v_score < 1e-18:
        z = 0.0
    else:
        sig_e = e * (1.0 - e)
        y_res_var = (1.0 - e) ** 2 * e * a1.residual + (e ** 2) * (1.0 - e) * a0.residual
        denom = math.sqrt(max(float(mass @ (((tau - ate) ** 2) * y_res_var)), 1e-18))
        z = float(math.sqrt(n_ctx) * v_score / denom)

    # Allocation bias
    e_y1_a1 = float(mass @ (e * a1.mu)) / max(p1, 1e-12)
    e_y0_a0 = float(mass @ ((1.0 - e) * a0.mu)) / max(p0, 1e-12)
    naive_bias = (e_y1_a1 - e_y0_a0) - ate

    # Unstratified Manski bounds on bounded outcomes (censoring-aware for RMST, matching core R9!)
    manski: tuple[float, float] | None = None
    if outcome_type == "binary":
        lo = float(mass @ (e * a1.mu)) - float(mass @ ((1.0 - e) * a0.mu + e))
        hi = float(mass @ (e * a1.mu + (1.0 - e))) - float(mass @ ((1.0 - e) * a0.mu))
        manski = (float(lo), float(hi))
    elif outcome_type == "rmst":
        assert split is not None
        H = float(_SURV_CFG[split]["horizon"])
        el0, eh0 = _rmst_observed_manski_endpoints(split, a0)
        el1, eh1 = _rmst_observed_manski_endpoints(split, a1)
        m1_lo = float(mass @ (e * el1))
        m1_hi = float(mass @ (e * eh1 + (1.0 - e) * H))
        m0_lo = float(mass @ ((1.0 - e) * el0))
        m0_hi = float(mass @ ((1.0 - e) * eh0 + e * H))
        manski = (float(m1_lo - m0_hi), float(m1_hi - m0_lo))

    return _Reference(
        ate=ate,
        cate_sd=cate_sd,
        randomized_sd=rand_sd,
        eif_variance=eif_var,
        kappa=kappa,
        z=z,
        naive_bias=naive_bias,
        unstratified_manski_bounds=manski,
    )


@lru_cache(maxsize=16)
def _reference(law: R9ProseLaw) -> _Reference:
    if law.family_id == "prose_numeric_si_cont":
        rng_ref = _rng(law, 0, "reference", "census")
        raw_d, u_f = _draw_s3_numeric_values(law.split, _N_REF_MC, rng_ref)
        canon = _canonicalize_s3_batch(law.split, raw_d, u_f)
        e, a0, a1 = _eval_s3_numeric_law(law, canon)
        mass = np.full(_N_REF_MC, 1.0 / _N_REF_MC, dtype=np.float64)
        ref = _population_stats(mass, e, a0, a1, law.outcome_type, None, law.n_ctx, split=law.split)
        exact_ate = 1.25 if law.split == "dev" else -1.15
        return _Reference(
            ate=exact_ate,
            cate_sd=ref.cate_sd,
            randomized_sd=ref.randomized_sd,
            eif_variance=ref.eif_variance,
            kappa=ref.kappa,
            z=ref.z,
            naive_bias=ref.naive_bias,
            unstratified_manski_bounds=None,
            reference_mc_n=_N_REF_MC,
            reference_ate_mc_se=0.0,  # Exact odd-symmetry analytic ATE!
        )
    t = _census_population(law)
    h = float(_SURV_CFG[law.split]["horizon"]) if law.outcome_type == "rmst" else None
    return _population_stats(t.mass, t.prop, t.a0, t.a1, law.outcome_type, h, law.n_ctx, split=law.split)


# ---------------------------------------------------------------------------
# Rendering, Round-Trip Decoding, & Study Assembly
# ---------------------------------------------------------------------------


def _small_manual_row(law: R9ProseLaw, r_spec: random.Random, active_bits: tuple[int, ...]) -> np.ndarray:
    d = int(_SMALL_MANUAL_CFG[law.split]["d"])
    row = np.zeros(d, dtype=np.float64)
    cutoffs = _small_manual_cutoffs(law)
    active_map = {col_idx: (c_grid, u_cut, bit) for (col_idx, c_grid, u_cut), bit in zip(cutoffs, active_bits)}
    for j in range(d):
        if j in active_map:
            _, u_cut, bit = active_map[j]
            u = r_spec.uniform(u_cut, _F_HI) if bit == 1 else r_spec.uniform(_F_LO, u_cut)
        else:
            u = r_spec.uniform(_F_LO, _F_HI)
        row[j] = round(float(ndtri(u)), 6)
    return row


def _bg_series(
    r_bg: random.Random, mu: float, sd: float, lo: float, hi: float, n_pts: int, decimals: int
) -> tuple[tuple[float, float], ...]:
    days = sorted(r_bg.sample(range(-120, -1), n_pts))
    return tuple((float(d), round(max(lo, min(hi, r_bg.gauss(mu, sd))), decimals)) for d in days)


def _make_routine_visit(split: SplitType, r_bg: random.Random, day: int) -> PatientEncounter:
    cb = _PROSE_ROUTINE_CODES[split]
    setting = r_bg.choice(_PROSE_ENCOUNTER_SETTINGS[split])
    dx = (r_bg.choice(cb["icd"]),) if r_bg.random() < 0.85 else None
    cpt = (r_bg.choice(cb["cpt"]),) if r_bg.random() < 0.75 else None
    lag = r_bg.randint(0, 4)
    avail = None if r_bg.random() < 0.30 else float(min(0, day + lag))
    return PatientEncounter(float(day), setting, dx, cpt, avail)


def _extract_s3_measurement_notes(h: PatientHistory) -> tuple[PatientNote, PatientNote]:
    """Identify the symmetric early (-60d) and recent (-7d) surveillance notes inside a 6-8-note S3 chart."""
    snotes = sorted(h.notes, key=lambda nt: nt.day)
    assert 6 <= len(snotes) <= 8
    meas_notes = [nt for nt in snotes if "\n\nHPI:" in nt.text]
    assert len(meas_notes) == 2 and meas_notes[0].day < meas_notes[1].day
    return meas_notes[0], meas_notes[1]


def _read_s3_numeric_note(law: R9ProseLaw, h: PatientHistory) -> tuple[float, float, float, float, float, float]:
    """Verify 100% deterministic parsing of all 6 SI values across full 6-8-note copy-forward chart via neural_numeric."""
    snotes = sorted(h.notes, key=lambda nt: nt.day)
    assert 6 <= len(snotes) <= 8
    m_early, m_rec = _extract_s3_measurement_notes(h)
    b0 = m_early.text.split("\n\n")
    b1 = m_rec.text.split("\n\n")
    assert len(b0) == 5 and len(b1) == 5
    # Verify exact 4x verbatim cross-note copy-forward of EHR_A_s3 + EHR_B_mid_s3 + EHR_BG_s3 across clinic notes!
    clinic_notes = [nt for nt in snotes if len(nt.text.split("\n\n")) == 5]
    assert len(clinic_notes) == 4
    ref_pref = clinic_notes[0].text.split("\n\n")[:3]
    assert all(nt.text.split("\n\n")[:3] == ref_pref for nt in clinic_notes)
    # Full-chart neural_numeric check: exact 8/8 mentions (4 early, 4 recent, 0 in all EHR boilerplate/interim/trailing notes!)
    all_m = nn.parse_patient_numeric_mentions(h)
    assert len(all_m) == 8, f"Expected 8 total numeric mentions across 6-8-note S3 chart, got {len(all_m)}"

    if law.split == "dev":
        pat = re.compile(r"(\d+\.\d+)\s+(kg|lb|cm|mm|mL|dL)\b")
        fams_expected = ("mass", "length", "volume")
    else:
        pat = re.compile(r"(\d+\.\d+)\s+(IU/mL|kat/L|umol/L|mmol/L|ug/L|mg/L)\b")
        fams_expected = ("activity_per_vol", "molar_conc", "mass_conc")

    def parse_one(kernel_txt: str) -> tuple[float, float, float]:
        m_hpi = re.search(r"HPI:(.*?)Interval History:", kernel_txt, re.S)
        m_lab = re.search(r"Labs/Imaging:(.*?)A&P:", kernel_txt, re.S)
        assert m_hpi and m_lab
        _, v_hpi, f_hpi = nn.extract_masked_clause_mentions_with_units(m_hpi.group(1))
        _, v_lab, f_lab = nn.extract_masked_clause_mentions_with_units(m_lab.group(1))
        assert len(v_hpi) == 1 and f_hpi[0] == fams_expected[0], f"S3 HPI parse error: {v_hpi}, {f_hpi}"
        assert len(v_lab) == 3, f"S3 Labs parse count error: {v_lab}, {f_lab}"
        matches = pat.findall(m_lab.group(1))
        assert len(matches) == 3
        v2 = v3 = None
        for val_s, unit_s in matches:
            _, vv, ff = nn.extract_masked_clause_mentions_with_units(f"value {val_s} {unit_s}")
            assert len(vv) == 1
            if ff[0] == fams_expected[1] and v2 is None:
                v2 = float(vv[0])
            elif ff[0] == fams_expected[2] and v3 is None:
                v3 = float(vv[0])
        assert v2 is not None and v3 is not None, f"S3 Labs family extraction failed: {matches}"
        return float(v_hpi[0]), v2, v3

    v1e, v2e, v3e = parse_one(b0[3])
    v1r, v2r, v3r = parse_one(b1[3])
    return v1e, v1r, v2e, v2r, v3e, v3r


def _extract_current_visit_note(h: PatientHistory) -> PatientNote | None:
    """Return the Current Oncology Visit (5-block note) from a 6-13-note longitudinal chart."""
    if not h.notes:
        return None
    snotes = sorted(h.notes, key=lambda nt: nt.day)
    assert 6 <= len(snotes) <= 13
    cur_notes = [nt for nt in snotes if len(nt.text.split("\n\n")) == 5]
    assert len(cur_notes) == 1
    return cur_notes[0]


def _extract_k_curr_from_history(h: PatientHistory) -> str | None:
    """Extract K_curr cleanly from a 6-13-note longitudinal copy-forward PatientHistory (verifying cascading prefix!)."""
    cur_nt = _extract_current_visit_note(h)
    if cur_nt is None:
        return None
    snotes = sorted(h.notes, key=lambda nt: nt.day)
    b_cur = cur_nt.text.split("\n\n")
    prior_clin = [nt for nt in snotes if nt.day < cur_nt.day and len(nt.text.split("\n\n")) == 4]
    assert len(prior_clin) in (3, 4), f"Expected 3-4 cascading prior clinic notes, got {len(prior_clin)}"
    for pnt in prior_clin:
        assert pnt.text.split("\n\n")[:3] == b_cur[:3], "Cascading verbatim copy-forward prefix mismatch!"
    trailing = [nt for nt in snotes if nt.day > cur_nt.day]
    assert 1 <= len(trailing) <= 6 and all(len(nt.text.split("\n\n")) == 1 for nt in trailing)
    return b_cur[3]


def _read_discrete_record(
    law: R9ProseLaw,
    bank: _LoadedProseBank,
    manual: np.ndarray,
    h: PatientHistory,
    *,
    is_query: bool,
) -> tuple[int, ...]:
    """Deterministically decode exact sufficient observable summary S from factual baseline."""
    ch = _PROSE_CHANNELS[law.split]
    cutoffs = _small_manual_cutoffs(law)
    col_idx, c_grid, _ = cutoffs[0]
    m1 = 1 if float(manual[col_idx]) >= c_grid else 0
    pool = "q" if is_query else "ctx"
    sc = (
        "s1" if law.family_id == "prose_ric_confounded_null_bin"
        else "s2" if law.family_id == "prose_powered_cate_cont"
        else "s4"
    )
    t2c = bank.text_to_cell[(sc, pool)]
    st2c = bank.stale_text_to_cell[(sc, pool)]

    def last_val(src: Any, key: str) -> float | None:
        pts = src.get(key)
        return None if not pts else float(max(pts, key=lambda p: p[0])[1])

    def decode_bits() -> tuple[int, int, int, int]:
        if not h.notes:
            return 0, 0, 0, 0
        k_curr_txt = _extract_k_curr_from_history(h)
        assert k_curr_txt is not None
        cur_nt = _extract_current_visit_note(h)
        assert cur_nt is not None
        b_cur = cur_nt.text.split("\n\n")
        assert b_cur[1] in st2c, "Stale block not in disjoint K_stale pool!"
        cell = t2c[k_curr_txt]
        b1_v = 1 if ((cell >> 2) & 1) == 1 else -1
        b2_v = 1 if ((cell >> 1) & 1) == 1 else -1
        b3_v = 1 if (cell & 1) == 1 else -1
        return 1, b1_v, b2_v, b3_v

    npres, b1, b2, b3 = decode_bits()
    pv = last_val(h.pros, ch["pro_primary"])
    pro_s = 0 if pv is None else (1 if pv >= 5.0 else -1)

    if law.family_id == "prose_ric_confounded_null_bin":
        assert npres == 1
        pts = sorted(h.labs[ch["lab_primary"]], key=lambda p: p[0])
        ldelta = 1 if (pts[-1][1] - pts[0][1]) >= 0.0 else -1
        return (m1, b1, b2, b3, ldelta, pro_s)

    lv = last_val(h.labs, ch["lab_primary"])
    assert lv is not None
    lab_s = 1 if lv >= 35.0 else -1
    if law.family_id == "prose_powered_cate_cont":
        assert npres == 1
        return (m1, b1, b2, b3, lab_s, pro_s)

    # S4: (m1, note_pres, b1, b2, b3, lab_s, pro_s)
    return (m1, npres, b1, b2, b3, lab_s, pro_s)


def _sample_observations(
    law: R9ProseLaw, i: int, a: np.ndarray, a0: _Arm, a1: _Arm
) -> tuple[np.ndarray, np.ndarray | None]:
    r_out = _rng(law, i, "context", "outcome")
    n = len(a)
    mu = np.where(a, a1.mu, a0.mu)
    if law.outcome_type == "binary":
        return (r_out.random(n) < mu).astype(np.float64), None
    if law.outcome_type == "continuous":
        v = np.where(a, a1.variance, a0.variance)
        df = _STUDENT_DF_DEV if law.split == "dev" else _STUDENT_DF_SEALED
        noise = r_out.standard_t(df, n) * math.sqrt((df - 2.0) / df)
        return mu + np.sqrt(v) * noise, None
    assert a0.hazard is not None and a1.hazard is not None and a0.follow is not None and a1.follow is not None
    cfg = _SURV_CFG[law.split]
    assess = np.array(cfg["assess"], dtype=np.float64)
    censor = np.array(cfg["censor"], dtype=np.float64)
    H = float(cfg["horizon"])
    haz = np.where(a[:, None], a1.hazard, a0.hazard)
    g = np.where(a[:, None], a1.follow, a0.follow)
    fails = r_out.random(haz.shape) < haz
    first = np.min(np.where(fails, assess[None, :], H + 1.0), axis=1)
    u = _rng(law, i, "context", "followup").random(n)
    end = np.where(
        u >= g[:, 1],
        censor[0],
        np.where(u >= g[:, 2], censor[1], np.where(u >= g[:, 3], censor[2], H)),
    )
    return np.minimum(first, end).astype(np.float64), (first <= end).astype(np.int8)


def _marginalize_shifted_query(
    t: _CensusTable, cells_q: np.ndarray, unseen_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu0_q = np.zeros(len(cells_q), dtype=np.float64)
    mu1_q = np.zeros(len(cells_q), dtype=np.float64)
    prop_q = np.zeros(len(cells_q), dtype=np.float64)
    v0_q = np.zeros(len(cells_q), dtype=np.float64)
    v1_q = np.zeros(len(cells_q), dtype=np.float64)
    idx_map = {tuple(row): j for j, row in enumerate(t.x.tolist())}
    prefix_groups: dict[tuple[int, ...], list[int]] = {}
    for j, row in enumerate(t.x.tolist()):
        prefix_groups.setdefault(tuple(row[:-1]), []).append(j)
    marg_cache: dict[tuple[int, ...], tuple[float, float, float, float, float]] = {}
    for pref, js in prefix_groups.items():
        w = t.mass[js]
        w = w / w.sum()
        m0 = float(w @ t.a0.mu[js])
        m1 = float(w @ t.a1.mu[js])
        pr = float(w @ t.prop[js])
        vv0 = float(w @ (t.a0.variance[js] + (t.a0.mu[js] - m0) ** 2))
        vv1 = float(w @ (t.a1.variance[js] + (t.a1.mu[js] - m1) ** 2))
        marg_cache[pref] = (m0, m1, pr, vv0, vv1)
    for k, row in enumerate(cells_q.tolist()):
        if unseen_mask[k]:
            mu0_q[k], mu1_q[k], prop_q[k], v0_q[k], v1_q[k] = marg_cache[tuple(row[:-1])]
        else:
            j = idx_map[tuple(row)]
            mu0_q[k], mu1_q[k], prop_q[k] = t.a0.mu[j], t.a1.mu[j], t.prop[j]
            v0_q[k], v1_q[k] = t.a0.variance[j], t.a1.variance[j]
    return mu0_q, mu1_q, prop_q, v0_q, v1_q


def _draw(law: R9ProseLaw, i: int) -> tuple[FactualStudy, OracleTruth]:
    bank = _load_prose_bank(law.split)
    ref = _reference(law)
    identifier = f"r9p_{_rng(law, i, 'study', 'id').bytes(10).hex()}"
    ch = _PROSE_CHANNELS[law.split]

    unseen_q_mask: np.ndarray | None = None
    concept_ctx: dict[str, np.ndarray] | None = None
    concept_q: dict[str, np.ndarray] | None = None

    def make_bg_streams(r_bg: random.Random, *, skip_pro: bool = False) -> tuple[dict, dict, dict, tuple[PatientEncounter, ...]]:
        labs = {
            ch["lab_bg"][0]: _bg_series(r_bg, 139.0, 2.8, 128.0, 149.0, r_bg.randint(1, 2), 1),
            ch["lab_bg"][1]: _bg_series(r_bg, 2.0, 0.25, 1.3, 2.8, 1, 2),
        }
        vitals = {
            ch["vital_bg"][0]: _bg_series(r_bg, 74.0, 9.0, 52.0, 112.0, r_bg.randint(1, 2), 0),
            ch["vital_bg"][1]: _bg_series(r_bg, 76.0, 8.0, 56.0, 100.0, 1, 0),
        }
        pros: dict[str, tuple[tuple[float, float], ...]] = {}
        if not skip_pro:
            pros[ch["pro_bg"][0]] = _bg_series(r_bg, 6.0, 1.8, 0.0, 10.0, 1, 0)
            pros[ch["pro_bg"][1]] = _bg_series(r_bg, 5.5, 1.8, 0.0, 10.0, 1, 0)
        encs = [_make_routine_visit(law.split, r_bg, -r_bg.randint(5, 210)) for _ in range(r_bg.randint(1, 4))]
        encs.sort(key=lambda v: v.day)
        return labs, vitals, pros, tuple(encs)

    if law.family_id == "prose_numeric_si_cont":
        # S3: 2 longitudinal pre-index long copy-forward EHR notes (-60d prior + -7d recent) drawn from ONE
        #     SINGLE SHARED EXCHANGEABLE skeleton inventory (512 ctx / 128 q, P1-04!) via unordered distinct
        #     pair sampling without replacement + independent per-patient fair 50/50 coin for (early, recent)
        #     -> exact P(early=s) === P(recent=s), exact skeleton_id & shell_id _|_ (X_num, A, Y),
        #     verbatim copied digit-free EHR_A_s3 + EHR_B_mid_s3 + EHR_BG_s3 prefix (>= 713 tok structurally!),
        #     without-replacement digit-free 3-tier footers, & bit-exact query prefix invariance!
        raw_ctx, u_ctx = _draw_s3_numeric_values(law.split, law.n_ctx, _rng(law, i, "context", "census"))
        ctx_skels = bank.s3[("ctx", "shared")]
        q_skels = bank.s3[("q", "shared")]
        ctx_pairs_all = [(a, b) for a in range(len(ctx_skels)) for b in range(a + 1, len(ctx_skels))]
        q_pairs_all = [(a, b) for a in range(len(q_skels)) for b in range(a + 1, len(q_skels))]
        perm_ctx = _rng(law, i, "context", "pool_perm").permutation(len(ctx_pairs_all))
        perm_q = _rng(law, i, "query", "pool_perm").permutation(len(q_pairs_all))
        dists = _S3_DISTRACTORS[law.split]

        def render_s3_row(
            row_idx: int,
            raw_v: np.ndarray,
            u_v: np.ndarray,
            pair_tuple: tuple[int, int],
            skels: tuple[str, ...],
            is_query: bool,
        ) -> tuple[np.ndarray, PatientHistory, np.ndarray]:
            split_k = "query" if is_query else "context"
            pl_k = "q" if is_query else "ctx"
            r_bg = _row_renderer(law, i, split_k, "background", row_idx)
            r_cf = _row_renderer(law, i, split_k, "copy_forward", row_idx)
            manual = _small_manual_row(law, r_bg, ())
            strs, cvals = [], []
            for k in range(6):
                sk, ck = _format_s3_si_value(law.split, k, float(raw_v[k]), int(u_v[k]))
                strs.append(sk)
                cvals.append(ck)
            # Independent fair 50/50 coin assigns the unordered distinct pair to (early, recent) symmetrically!
            a_idx, b_idx = pair_tuple
            if r_cf.randrange(2) == 0:
                p_idx, r_idx = a_idx, b_idx
            else:
                p_idx, r_idx = b_idx, a_idx
            d_early = r_bg.choice(dists[:2])
            d_rec = r_bg.choice(dists[:2])
            k_early = (
                skels[p_idx]
                .replace("{{VAL_1}}", strs[0])
                .replace("{{VAL_2}}", strs[2])
                .replace("{{VAL_3}}", strs[4])
                .replace("{{DIST_1}}", d_early)
            )
            k_recent = (
                skels[r_idx]
                .replace("{{VAL_1}}", strs[1])
                .replace("{{VAL_2}}", strs[3])
                .replace("{{VAL_3}}", strs[5])
                .replace("{{DIST_1}}", d_rec)
            )
            sh_a = bank.ehr_shells[("s3", pl_k, "ehr_a")]
            sh_mid = bank.ehr_shells[("s3", pl_k, "ehr_b_mid")]
            sh_foot = bank.ehr_shells[("s3", pl_k, "ehr_b_foot")]
            sh_int = bank.ehr_shells[("s3", pl_k, "ehr_interim")]
            ehr_a = sh_a[r_cf.randrange(len(sh_a))]
            ehr_mid = sh_mid[r_cf.randrange(len(sh_mid))]
            foots = r_cf.sample(sh_foot, 4)
            # Multi-note 6-8-note S3 longitudinal chart: 4x cascading EHR_A+EHR_B_mid+EHR_BG (>=713 tok prefix!),
            # symmetric -60d/-7d measurements, 1-2 neutral digit-free interim notes, + 1-3 trailing neutral admin notes!
            n_trail = r_cf.choice((1, 2, 3))
            n_mid = 1 if n_trail == 3 else r_cf.choice((1, 2))
            ints = r_cf.sample(sh_int, 3 + n_mid + n_trail)
            shared_prefix = f"{ehr_a}\n\n{ehr_mid}\n\n{ints[0]}"
            ntypes = _PROSE_NOTE_TYPES[(law.split, is_query)]
            chart: list[PatientNote] = [
                PatientNote(float(-r_cf.randint(125, 160)), r_bg.choice(ntypes), f"{shared_prefix}\n\n{ints[1]}\n\n{foots[0]}"),
                PatientNote(-60.0, r_bg.choice(ntypes), f"{shared_prefix}\n\n{k_early}\n\n{foots[1]}"),
                PatientNote(float(-r_cf.randint(25, 38)), r_bg.choice(ntypes), f"{shared_prefix}\n\n{ints[2]}\n\n{foots[2]}"),
                PatientNote(-7.0, r_bg.choice(ntypes), f"{shared_prefix}\n\n{k_recent}\n\n{foots[3]}"),
            ]
            mid_days = sorted(r_cf.sample(list(range(-115, -65)) + list(range(-55, -40)) + list(range(-22, -11)), n_mid))
            for k_m, md in enumerate(mid_days):
                chart.append(PatientNote(float(md), r_bg.choice(ntypes), ints[3 + k_m]))
            trail_days = sorted(r_cf.sample([-5, -4, -3, -2, -1], n_trail))
            for k_t, td in enumerate(trail_days):
                chart.append(PatientNote(float(td), r_bg.choice(ntypes), ints[3 + n_mid + k_t]))
            chart.sort(key=lambda nt: nt.day)
            notes = tuple(chart)
            labs, vitals, pros, encs = make_bg_streams(r_bg, skip_pro=False)
            h = PatientHistory(notes=notes, labs=labs, vitals=vitals, pros=pros, encounters=encs)
            parsed = _read_s3_numeric_note(law, h)
            for k in range(6):
                if abs(parsed[k] - cvals[k]) > max(1e-12, 1e-4 * abs(cvals[k])):
                    raise RuntimeError(f"S3 round-trip mismatch {split_k}[{row_idx}][{k}]: {parsed[k]} != {cvals[k]}")
            return manual, h, np.asarray(parsed, dtype=np.float64)

        canon_ctx = np.zeros((law.n_ctx, 6), dtype=np.float64)
        x_ctx_rows: list[np.ndarray] = []
        h_ctx_list: list[PatientHistory] = []
        for j in range(law.n_ctx):
            m_r, h_r, c_r = render_s3_row(j, raw_ctx[j], u_ctx[j], ctx_pairs_all[int(perm_ctx[j])], ctx_skels, False)
            x_ctx_rows.append(m_r)
            h_ctx_list.append(h_r)
            canon_ctx[j] = c_r

        canon_q = np.zeros((law.n_q, 6), dtype=np.float64)
        x_q_rows: list[np.ndarray] = []
        h_q_list: list[PatientHistory] = []
        for j in range(law.n_q):
            raw_j, u_j = _draw_s3_numeric_values(law.split, 1, _rng(law, i, "query", "census", j))
            m_r, h_r, c_r = render_s3_row(j, raw_j[0], u_j[0], q_pairs_all[int(perm_q[j])], q_skels, True)
            x_q_rows.append(m_r)
            h_q_list.append(h_r)
            canon_q[j] = c_r

        x_ctx = np.vstack(x_ctx_rows)
        x_q = np.vstack(x_q_rows)
        h_ctx = tuple(h_ctx_list)
        h_q = tuple(h_q_list)
        prop_ctx, a0_ctx, a1_ctx = _eval_s3_numeric_law(law, canon_ctx)
        prop_q, a0_q, a1_q = _eval_s3_numeric_law(law, canon_q)
        mu0_ctx, mu1_ctx = a0_ctx.mu, a1_ctx.mu
        mu0_q, mu1_q = a0_q.mu, a1_q.mu
        v0_q, v1_q = a0_q.variance, a1_q.variance
        a_ctx = (_rng(law, i, "context", "assignment").random(law.n_ctx) < prop_ctx).astype(np.int8)
        y_ctx, event_ctx = _sample_observations(law, i, a_ctx, a0_ctx, a1_ctx)
        exact_null = False

    else:
        # Discrete scenarios S1, S2, S4: exact census + strict WITHOUT-REPLACEMENT sampling from disjoint cell pools!
        t = _census_population(law)
        idx_ctx = _rng(law, i, "context", "census").choice(len(t.mass), law.n_ctx, p=t.mass)
        idx_q = np.array(
            [int(_rng(law, i, "query", "census", r_idx).choice(len(t.mass), p=t.mass)) for r_idx in range(law.n_q)],
            dtype=np.int64,
        )
        cells_ctx = t.x[idx_ctx]
        cells_q = t.x[idx_q]

        if law.has_unseen_capture_shift:
            unseen_q_mask = np.array(
                [bool(_rng(law, i, "query", "shift_mask", r_idx).random() < 0.25) for r_idx in range(law.n_q)],
                dtype=bool,
            )
        else:
            unseen_q_mask = np.zeros(law.n_q, dtype=bool)

        sc = (
            "s1" if law.family_id == "prose_ric_confounded_null_bin"
            else "s2" if law.family_id == "prose_powered_cate_cont"
            else "s4"
        )
        ctx_pools = bank.discrete[(sc, "ctx")]
        q_pools = bank.discrete[(sc, "q")]
        # Prefix-invariant deterministic per-cell pool permutations (strictly without replacement!)
        ctx_perms = [
            _rng(law, i, "context", "pool_perm", c).permutation(len(ctx_pools[c])) for c in range(8)
        ]
        q_perms = [
            _rng(law, i, "query", "pool_perm", c).permutation(len(q_pools[c])) for c in range(8)
        ]

        def _assemble_multinote_copy_forward(
            r_spec: random.Random,
            r_bg: random.Random,
            r_cf: random.Random,
            pl_k: str,
            ntypes: tuple[str, ...],
            k_curr_txt: str,
        ) -> tuple[PatientNote, ...]:
            st_pools = bank.discrete_stale[(sc, pl_k)]
            sh_a = bank.ehr_shells[(sc, pl_k, "ehr_a")]
            sh_mid = bank.ehr_shells[(sc, pl_k, "ehr_b_mid")]
            sh_foot = bank.ehr_shells[(sc, pl_k, "ehr_b_foot")]
            sh_int = bank.ehr_shells[(sc, pl_k, "ehr_interim")]
            # Z_stale ~ Unif({0,1}^3) strictly independent of (Z_cur, S_struct, A, Y, C) ->
            # exact 50/50 agreement on EVERY single bit AND EVERY 2-way/3-way interaction (I === 0)!
            stale_cell = r_cf.randrange(8)
            k_stale_txt = st_pools[stale_cell][r_cf.randrange(len(st_pools[stale_cell]))]
            ehr_a = sh_a[r_cf.randrange(len(sh_a))]
            ehr_mid = sh_mid[r_cf.randrange(len(sh_mid))]
            shared_prefix = f"{ehr_a}\n\n{k_stale_txt}\n\n{ehr_mid}"
            # 6-13 dated pre-index notes strictly independent of (Z_cur, Z_stale, A, Y):
            #   1 Visit 1 + n_casc in {2,3} cascading copy-forward clinic notes (K_stale repeats 3-4x prior, 4-5x total!)
            #   + n_mid in {1,2} neutral interim notes + 1 Current Oncology Visit (cur_day in [-18, -10], K_curr past tok 688+)
            #   + n_trail in {1,2,3,4,5,6} randomized trailing neutral admin/nursing notes in [cur_day + 1, -1]
            #     (P1-02: exact 0% hit for notes[-1], exact 1/6 = 16.7% hit for each fixed offset notes[-2]..notes[-7]!)
            n_trail = r_cf.choice((1, 2, 3, 4, 5, 6))
            n_casc = r_cf.choice((2, 3))
            n_mid = r_cf.choice((1, 2))
            n_clin_prior = 1 + n_casc  # 3 or 4 prior clinic notes
            foots = r_cf.sample(sh_foot, n_clin_prior + 1)
            ints = r_cf.sample(sh_int, n_mid + n_trail)

            cur_day = -r_cf.randint(10, 18)
            # Pick distinct prior days strictly in [-175, cur_day - 8] for prior clinic + mid neutral notes
            prior_slots = sorted(r_cf.sample(range(-175, cur_day - 7), n_clin_prior + n_mid))
            # Earliest day is always Visit 1; pick n_casc additional slots for cascading clinic notes
            casc_idxs = set(r_cf.sample(range(1, len(prior_slots)), n_casc))
            chart: list[PatientNote] = []
            f_i = 0
            int_i = 0
            for si, d_val in enumerate(prior_slots):
                if si == 0 or si in casc_idxs:
                    chart.append(PatientNote(float(d_val), r_bg.choice(ntypes), f"{shared_prefix}\n\n{foots[f_i]}"))
                    f_i += 1
                else:
                    chart.append(PatientNote(float(d_val), r_bg.choice(ntypes), ints[int_i]))
                    int_i += 1
            # Current Oncology Visit (5-block note: verbatim copy-forward prefix + K_curr + trailing footer!)
            chart.append(PatientNote(float(cur_day), r_bg.choice(ntypes), f"{shared_prefix}\n\n{k_curr_txt}\n\n{foots[f_i]}"))
            # 1-6 trailing neutral nursing/admin notes strictly in [cur_day + 1, -1]
            trail_days = sorted(r_cf.sample(range(cur_day + 1, 0), n_trail))
            for td in trail_days:
                chart.append(PatientNote(float(td), r_bg.choice(ntypes), ints[int_i]))
                int_i += 1
            chart.sort(key=lambda nt: nt.day)
            return tuple(chart)

        def render_discrete_split(
            cells: np.ndarray,
            pools: tuple[tuple[str, ...], ...],
            perms: list[np.ndarray],
            is_query: bool,
            withhold_mask: np.ndarray | None,
        ) -> tuple[np.ndarray, tuple[PatientHistory, ...]]:
            split_k = "query" if is_query else "context"
            pl_k = "q" if is_query else "ctx"
            ntypes = _PROSE_NOTE_TYPES[(law.split, is_query)]
            cursors = [0] * 8
            m_rows: list[np.ndarray] = []
            h_rows: list[PatientHistory] = []
            for j in range(len(cells)):
                row_t = tuple(cells[j].tolist())
                r_spec = _row_renderer(law, i, split_k, "specialty", j)
                r_bg = _row_renderer(law, i, split_k, "background", j)
                r_cf = _row_renderer(law, i, split_k, "copy_forward", j)
                withheld = bool(withhold_mask[j]) if withhold_mask is not None else False
                labs, vitals, pros, encs = make_bg_streams(r_bg, skip_pro=withheld)

                if law.family_id == "prose_ric_confounded_null_bin":
                    m1, b1, b2, b3, ldelta, pro_s = row_t
                    manual = _small_manual_row(law, r_spec, (m1,))
                    text_cell = ((1 if b1 == 1 else 0) << 2) | ((1 if b2 == 1 else 0) << 1) | (1 if b3 == 1 else 0)
                    k_cur = cursors[text_cell]
                    if k_cur >= len(pools[text_cell]):
                        raise RuntimeError(f"Pool overflow (without replacement) on {law.law_id} {split_k} cell={text_cell}")
                    cursors[text_cell] += 1
                    ntxt = pools[text_cell][int(perms[text_cell][k_cur])]
                    notes = _assemble_multinote_copy_forward(r_spec, r_bg, r_cf, pl_k, ntypes, ntxt)
                    base_l = r_spec.uniform(22.0, 48.0)
                    chg = r_spec.uniform(12.0, 26.0) * ldelta
                    labs[ch["lab_primary"]] = (
                        (float(-r_spec.randint(70, 140)), round(base_l, 1)),
                        (float(-r_spec.randint(2, 25)), round(base_l + chg, 1)),
                    )
                    pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
                    pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 30)), float(pv)),)
                elif law.family_id == "prose_powered_cate_cont":
                    m1, b1, b2, b3, lab_s, pro_s = row_t
                    manual = _small_manual_row(law, r_spec, (m1,))
                    text_cell = ((1 if b1 == 1 else 0) << 2) | ((1 if b2 == 1 else 0) << 1) | (1 if b3 == 1 else 0)
                    k_cur = cursors[text_cell]
                    if k_cur >= len(pools[text_cell]):
                        raise RuntimeError(f"Pool overflow (without replacement) on {law.law_id} {split_k} cell={text_cell}")
                    cursors[text_cell] += 1
                    ntxt = pools[text_cell][int(perms[text_cell][k_cur])]
                    notes = _assemble_multinote_copy_forward(r_spec, r_bg, r_cf, pl_k, ntypes, ntxt)
                    lv = r_spec.uniform(42.0, 82.0) if lab_s == 1 else r_spec.uniform(8.0, 28.0)
                    labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 35)), round(lv, 1)),)
                    pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
                    pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 30)), float(pv)),)
                else:
                    # S4: MNAR notes=() + unseen query shift on pros={}
                    m1, npres, b1, b2, b3, lab_s, pro_s = row_t
                    manual = _small_manual_row(law, r_spec, (m1,))
                    if npres == 1:
                        text_cell = ((1 if b1 == 1 else 0) << 2) | ((1 if b2 == 1 else 0) << 1) | (1 if b3 == 1 else 0)
                        k_cur = cursors[text_cell]
                        if k_cur >= len(pools[text_cell]):
                            raise RuntimeError(f"Pool overflow (without replacement) on {law.law_id} {split_k} cell={text_cell}")
                        cursors[text_cell] += 1
                        ntxt = pools[text_cell][int(perms[text_cell][k_cur])]
                        notes = _assemble_multinote_copy_forward(r_spec, r_bg, r_cf, pl_k, ntypes, ntxt)
                    else:
                        notes = ()
                    lv = r_spec.uniform(42.0, 82.0) if lab_s == 1 else r_spec.uniform(8.0, 28.0)
                    labs[ch["lab_primary"]] = ((float(-r_spec.randint(2, 35)), round(lv, 1)),)
                    if not withheld:
                        pv = r_spec.randint(6, 10) if pro_s == 1 else r_spec.randint(0, 4)
                        pros[ch["pro_primary"]] = ((float(-r_spec.randint(1, 30)), float(pv)),)

                h = PatientHistory(notes=notes, labs=labs, vitals=vitals, pros=pros, encounters=encs)
                decoded = _read_discrete_record(law, bank, manual, h, is_query=is_query)
                if withheld:
                    if decoded[:-1] != row_t[:-1] or decoded[-1] != 0:
                        raise RuntimeError(f"Shifted round-trip failed for {law.law_id} {split_k}[{j}]: {decoded} vs {row_t}")
                elif decoded != row_t:
                    raise RuntimeError(f"Round-trip failed for {law.law_id} {split_k}[{j}]: {decoded} != {row_t}")
                m_rows.append(manual)
                h_rows.append(h)
            return np.vstack(m_rows), tuple(h_rows)

        x_ctx, h_ctx = render_discrete_split(cells_ctx, ctx_pools, ctx_perms, False, None)
        x_q, h_q = render_discrete_split(cells_q, q_pools, q_perms, True, unseen_q_mask)

        prop_ctx = t.prop[idx_ctx]
        a0_ctx = _Arm(
            t.a0.mu[idx_ctx], t.a0.variance[idx_ctx], t.a0.residual[idx_ctx],
            None if t.a0.hazard is None else t.a0.hazard[idx_ctx],
            None if t.a0.follow is None else t.a0.follow[idx_ctx],
        )
        a1_ctx = _Arm(
            t.a1.mu[idx_ctx], t.a1.variance[idx_ctx], t.a1.residual[idx_ctx],
            None if t.a1.hazard is None else t.a1.hazard[idx_ctx],
            None if t.a1.follow is None else t.a1.follow[idx_ctx],
        )
        mu0_ctx, mu1_ctx = a0_ctx.mu, a1_ctx.mu
        if law.has_unseen_capture_shift:
            assert unseen_q_mask is not None
            mu0_q, mu1_q, prop_q, v0_q, v1_q = _marginalize_shifted_query(t, cells_q, unseen_q_mask)
        else:
            mu0_q, mu1_q, prop_q = t.a0.mu[idx_q], t.a1.mu[idx_q], t.prop[idx_q]
            v0_q, v1_q = t.a0.variance[idx_q], t.a1.variance[idx_q]

        a_ctx = (_rng(law, i, "context", "assignment").random(law.n_ctx) < prop_ctx).astype(np.int8)
        y_ctx, event_ctx = _sample_observations(law, i, a_ctx, a0_ctx, a1_ctx)
        exact_null = bool(np.all(np.abs(t.tau) < 1e-12))

        if law.family_id in ("prose_ric_confounded_null_bin", "prose_powered_cate_cont"):
            concept_ctx = {
                "b1": (cells_ctx[:, 1] == 1).astype(np.int64),
                "b2": (cells_ctx[:, 2] == 1).astype(np.int64),
                "b3": (cells_ctx[:, 3] == 1).astype(np.int64),
            }
            concept_q = {
                "b1": (cells_q[:, 1] == 1).astype(np.int64),
                "b2": (cells_q[:, 2] == 1).astype(np.int64),
                "b3": (cells_q[:, 3] == 1).astype(np.int64),
            }

    horizon = float(_SURV_CFG[law.split]["horizon"]) if event_ctx is not None else None
    study = FactualStudy(
        study_id=identifier,
        outcome_type=law.outcome_type,
        modality=law.modality,
        A_ctx=a_ctx,
        Y_ctx=y_ctx,
        n_q=law.n_q,
        X_manual_ctx=x_ctx,
        X_manual_q=x_q,
        manual_feature_names=(),
        histories_ctx=h_ctx,
        histories_q=h_q,
        event_indicator_ctx=event_ctx,
        rmst_horizon=horizon,
    )
    study.validate()

    cate_q = mu1_q - mu0_q
    cate_ctx = mu1_ctx - mu0_ctx
    lost = None if event_ctx is None else float(np.mean((y_ctx < float(horizon)) & (event_ctx == 0)))  # type: ignore[arg-type]
    is_constant_cate = bool(ref.cate_sd < 1e-12)
    cate_regime = "null" if is_constant_cate else "powered"
    unsupported_q_mask = np.zeros(law.n_q, dtype=bool)

    meta: dict[str, Any] = {
        "law_id": law.law_id,
        "family_id": law.family_id,
        "stress_family": law.stress_family,
        "split": law.split,
        "evaluation_group": law.evaluation_group,
        "structurally_identified": True,
        "identification_status": "point_identified",
        "identifiable": True,
        "ate_feasible": True,
        "operational_release_recommended": True,
        "overlap_severity": "moderate",
        "ate_infeasibility_kind": None,
        "cate_feasible": bool(law.cate_feasible),
        "cate_is_null_or_underpowered": bool(law.cate_is_null_or_underpowered),
        "cate_regime": cate_regime,
        "structural_positivity_violation": False,
        "structural_followup_violation": False,
        "sharp_stratified_ate_bound": None,
        "unstratified_manski_ate_bound": ref.unstratified_manski_bounds,
        "schedule_sharp_stratified_ate_bound": None,
        "unseen_capture_query_mask": unseen_q_mask if law.has_unseen_capture_shift else None,
        "unsupported_query_mask": unsupported_q_mask,
        "unsupported_q_mask": unsupported_q_mask,
        "true_prop_ctx": prop_ctx,
        "true_y0_ctx": mu0_ctx,
        "true_y1_ctx": mu1_ctx,
        "true_ite_ctx": cate_ctx,
        "true_cate_sd_ref": ref.cate_sd,
        "z_robinson_1d_ref": ref.z,
        "naive_bias_pop": ref.naive_bias,
        "reference_mc_n": ref.reference_mc_n,
        "reference_ate_mc_se": ref.reference_ate_mc_se,
        "prose_bank_sha256": bank.asset_sha256,
    }
    if concept_ctx is not None and concept_q is not None:
        meta["concept_labels_ctx"] = concept_ctx
        meta["concept_labels_q"] = concept_q

    tier = "adv_r9_prose_dev" if law.split == "dev" else "adv_r9_prose_sealed"
    truth = OracleTruth(
        study_id=identifier,
        tier=tier,
        regime=law.evaluation_group,
        outcome_type=law.outcome_type,
        modality=law.modality,
        n_ctx=law.n_ctx,
        n_q=law.n_q,
        mu0_q=mu0_q,
        mu1_q=mu1_q,
        cate_q=cate_q,
        prop_q=prop_q,
        sigma0_sq_q=v0_q,
        sigma1_sq_q=v1_q,
        ate_pop=ref.ate,
        ate_query=float(np.mean(cate_q)),
        eif_var_pop=ref.eif_variance,
        eif_se_n=math.sqrt(ref.eif_variance / law.n_ctx),
        kappa_ess=ref.kappa,
        ess_n=law.n_ctx * ref.kappa,
        outcome_scale=ref.randomized_sd,
        horizon=horizon,
        censor_rate_ctx=lost,
        is_null_cate=is_constant_cate,
        is_exact_zero_effect=exact_null,
        active_manual_cols=law.active_manual_cols,
        metadata=meta,
    )
    return study, truth


# ---------------------------------------------------------------------------
# Cryptographic Manifests (Dev & Sealed Strictly Separate)
# ---------------------------------------------------------------------------


def _sha(value: Any) -> str:
    wire = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode("utf-8")).hexdigest()


def _law_commit_sha(law: R9ProseLaw) -> str:
    if law.family_id != "prose_numeric_si_cont":
        t = _census_population(law)
        arrays = [t.x, t.mass, t.prop]
        for arm in (t.a0, t.a1):
            arrays.extend((arm.mu, arm.variance))
            if arm.hazard is not None and arm.follow is not None:
                arrays.extend((arm.hazard, arm.follow))
        return _sha([(a.shape, [format(float(v), ".12g") for v in a.flat]) for a in arrays])
    ref = _reference(law)
    return _sha(
        {
            "law_id": law.law_id,
            "ate": format(ref.ate, ".10g"),
            "cate_sd": format(ref.cate_sd, ".10g"),
            "scale": format(ref.randomized_sd, ".10g"),
            "kappa": format(ref.kappa, ".10g"),
            "eif_var": format(ref.eif_variance, ".10g"),
            "reference_mc_n": ref.reference_mc_n,
        }
    )


def _compute_manifest(split: SplitType) -> dict[str, Any]:
    bank = _load_prose_bank(split)
    laws = _DEV_LAWS if split == "dev" else _SEALED_LAWS
    manifest: dict[str, Any] = {
        "version": "round9-realistic-prose-stress-bank-v1-rev4-long-copy-forward",
        "tier": "adv_r9_prose_dev" if split == "dev" else "adv_r9_prose_sealed",
        "split": split,
        "draws": _DEV_DRAWS if split == "dev" else _SEALED_DRAWS,
        "bank_asset_sha256": bank.asset_sha256,
        "laws": [
            {
                **asdict(law),
                "active_manual_cols": law.active_manual_cols,
                "law_commit_sha256": _law_commit_sha(law),
            }
            for law in laws
        ],
    }
    manifest["manifest_sha256"] = _sha(manifest)
    return manifest


def compute_r9_prose_dev_manifest() -> dict[str, Any]:
    return _compute_manifest("dev")


def compute_r9_prose_sealed_eval_manifest() -> dict[str, Any]:
    return _compute_manifest("sealed_eval")
