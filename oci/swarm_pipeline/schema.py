"""Strict factual-only data contracts for OCI causal inference pipelines.

Lives inside ``oci.swarm_pipeline`` so production/installed ``oci`` packages have
ZERO runtime dependency on ``benchmarks``. Re-exported verbatim by
``benchmarks.swarm_bench_v1.schema``.

Estimators receive ONLY ``FactualStudy`` objects (zero oracle fields, zero seeds,
zero DGP regime/law identifiers, zero placement flags) and return
``CausalPrediction``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import re
import struct
from typing import Any, Literal, Mapping, Protocol

import numpy as np

STUDY_HASH_VERSION = "v2"
ENCOUNTER_HASH_VERSION = "v3-encounters"
OutcomeType = Literal["binary", "continuous", "rmst"]
ModalityType = Literal["tabular_only", "longitudinal_text_only", "multimodal"]


def _pack_str(h: "hashlib._Hash", s: str) -> None:
    b = s.encode("utf-8")
    h.update(struct.pack("<Q", len(b)))
    h.update(b)


def _pack_f64_array(h: "hashlib._Hash", arr: np.ndarray) -> None:
    a = np.ascontiguousarray(arr, dtype="<f8")
    # Canonicalize NaN payloads so identical NaN matrices hash identically across platforms.
    if np.isnan(a).any():
        a = a.copy()
        a[np.isnan(a)] = np.nan
    h.update(struct.pack("<Q", a.ndim))
    for dim in a.shape:
        h.update(struct.pack("<Q", int(dim)))
    h.update(a.tobytes())


def _validate_binary_indicators(raw: Any, name: str) -> np.ndarray:
    """Validate raw array contains ONLY finite exact {0, 1} values BEFORE int8 casting.

    Rejects fractional floats (e.g. 0.5), out-of-range integers, and NaN/Inf.
    """
    arr = np.asarray(raw)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if arr.dtype.kind == "b":
        return arr.astype(np.int8)
    if arr.dtype.kind in ("i", "u"):
        if not np.all((arr == 0) | (arr == 1)):
            bad = np.unique(arr[(arr != 0) & (arr != 1)])[:5].tolist()
            raise ValueError(f"{name} must contain only binary {{0, 1}} values, got {bad}")
        return arr.astype(np.int8)
    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite binary {{0, 1}} values")
        if not np.all((arr == 0.0) | (arr == 1.0)):
            bad = np.unique(arr[(arr != 0.0) & (arr != 1.0)])[:5].tolist()
            raise ValueError(
                f"{name} must contain only exact binary {{0, 1}} values (fractional values forbidden), got {bad}"
            )
        return arr.astype(np.int8)
    raise ValueError(f"{name} must be a numeric/boolean binary {{0, 1}} array, got dtype {arr.dtype}")


@dataclass(frozen=True)
class PatientNote:
    """Single pre-index clinical note. ``day`` MUST satisfy ``day <= 0.0``."""

    day: float
    note_type: str
    text: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.day) or self.day > 0.0:
            raise ValueError(f"Post-index or non-finite note timestamp forbidden: day={self.day}")


# Backwards/clarity aliases
NoteRecord = PatientNote
NumericPoint = tuple[float, float]


def _encounter_day(day: Any, field_name: str) -> float:
    if isinstance(day, (bool, np.bool_)) or not isinstance(day, (int, float, np.integer, np.floating)):
        raise ValueError(f"Encounter {field_name} must be a numeric baseline day")
    try:
        number = float(day)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid encounter {field_name}") from exc
    if not math.isfinite(number) or number > 0 or number != day:
        raise ValueError(f"Invalid or post-index encounter {field_name}")
    return number


@dataclass(frozen=True)
class PatientEncounter:
    """One encounter known at the clinical decision.

    Days are relative to index. Passing day zero attests that the event and
    every supplied field were already known at decision time. available_day
    is the last availability time of the supplied information. If omitted,
    the caller attests to availability at service. Exclude later billing data
    upstream. None means unobserved, () means observed with no listed codes.
    Strings preserve leading zeros. Syntax checks do not validate a codebook.
    """

    day: float
    setting: str | None = None
    icd10cm: tuple[str, ...] | None = None
    cpt: tuple[str, ...] | None = None
    available_day: float | None = None

    def __post_init__(self) -> None:
        self.validate()
        object.__setattr__(self, "day", float(self.day))
        if self.available_day is not None:
            object.__setattr__(self, "available_day", float(self.available_day))

    def validate(self) -> None:
        day = _encounter_day(self.day, "day")
        if self.available_day is not None and _encounter_day(self.available_day, "available_day") < day:
            raise ValueError("Encounter availability cannot precede service")
        if self.setting is not None and (
            type(self.setting) is not str
            or not self.setting
            or not self.setting.isprintable()
            or self.setting.strip() != self.setting
        ):
            raise ValueError("Encounter setting must be a trimmed, nonempty string or None")
        for system, codes in (("icd10cm", self.icd10cm), ("cpt", self.cpt)):
            if codes is None:
                continue
            if type(codes) is not tuple or any(
                type(code) is not str or not re.fullmatch(r"[A-Za-z0-9]+(?:[.][A-Za-z0-9]+)?", code)
                for code in codes
            ):
                raise ValueError(f"Encounter {system} must be a tuple of nonempty code strings or None")


def _pack_encounters(h: "hashlib._Hash", visits: tuple[PatientEncounter, ...] | None) -> None:
    # Bind raw visit and code order even when predictions deliberately treat
    # a reordering as equivalent. Presence flags distinguish nulls from ().
    h.update(bytes([visits is not None]))
    if visits is None:
        return
    h.update(struct.pack("<Q", len(visits)))
    for visit in visits:
        h.update(struct.pack("<d??", visit.day, visit.available_day is not None, visit.setting is not None))
        if visit.available_day is not None:
            h.update(struct.pack("<d", visit.available_day))
        if visit.setting is not None:
            _pack_str(h, visit.setting)
        for codes in (visit.icd10cm, visit.cpt):
            h.update(bytes([codes is not None]))
            if codes is not None:
                h.update(struct.pack("<Q", len(codes)))
                for code in codes:
                    _pack_str(h, code)


@dataclass(frozen=True)
class PatientHistory:
    """Baseline notes, named numeric series and a dated encounter feed.

    encounters=None means this patient has no observable encounter feed.
    encounters=() means the feed was observed with no recorded visits.
    """

    notes: tuple[PatientNote, ...] = ()
    labs: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    vitals: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    pros: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    encounters: tuple[PatientEncounter, ...] | None = None

    def validate(self) -> None:
        if self.encounters is not None:
            if type(self.encounters) is not tuple:
                raise ValueError("encounters must be a tuple or None")
            for encounter in self.encounters:
                if type(encounter) is not PatientEncounter:
                    raise ValueError("Expected PatientEncounter records")
                encounter.validate()
        for note in self.notes:
            if not np.isfinite(note.day) or note.day > 0.0:
                raise ValueError(f"Post-index note day={note.day}")
        for series_name, series_map in (
            ("labs", self.labs),
            ("vitals", self.vitals),
            ("pros", self.pros),
        ):
            for key, obs_list in series_map.items():
                for day, val in obs_list:
                    if not np.isfinite(day) or day > 0.0:
                        raise ValueError(
                            f"Post-index timestamp in {series_name}[{key!r}]: day={day}"
                        )
                    if not np.isfinite(val):
                        raise ValueError(
                            f"Non-finite value in {series_name}[{key!r}]: val={val}"
                        )


@dataclass(frozen=True)
class FactualStudy:
    """Factual-only input passed to causal inference pipelines.

    Strictly forbids any oracle, latent state, DGP seed, regime name, placement
    parameter, or query outcomes.
    """

    study_id: str
    outcome_type: OutcomeType
    modality: ModalityType
    A_ctx: np.ndarray
    Y_ctx: np.ndarray
    n_q: int
    X_manual_ctx: np.ndarray | None = None
    X_manual_q: np.ndarray | None = None
    manual_feature_names: tuple[str, ...] = ()
    histories_ctx: tuple[PatientHistory, ...] | None = None
    histories_q: tuple[PatientHistory, ...] | None = None
    event_ctx: np.ndarray | None = None
    horizon: float | None = None
    event_time_ctx: np.ndarray | None = None
    event_indicator_ctx: np.ndarray | None = None
    rmst_horizon: float | None = None

    def __post_init__(self) -> None:
        # Validate raw indicator arrays BEFORE any int8 casting so fractional floats
        # cannot silently truncate even if callers inspect a study before validate().
        a_arr = _validate_binary_indicators(self.A_ctx, "A_ctx")
        object.__setattr__(self, "A_ctx", a_arr)
        y_arr = np.asarray(self.Y_ctx, dtype=np.float64)
        if self.outcome_type == "binary":
            _validate_binary_indicators(self.Y_ctx, "Binary Y_ctx")
        object.__setattr__(self, "Y_ctx", y_arr)
        if self.outcome_type == "rmst":
            # Sync canonical RMST aliases cleanly (backwards-compatible with event_ctx / horizon)
            t_obs = self.event_time_ctx if self.event_time_ctx is not None else self.Y_ctx
            object.__setattr__(self, "event_time_ctx", np.asarray(t_obs, dtype=np.float64))
            ev = self.event_indicator_ctx if self.event_indicator_ctx is not None else self.event_ctx
            if ev is not None:
                ev_arr = _validate_binary_indicators(ev, "event_indicator_ctx")
                object.__setattr__(self, "event_indicator_ctx", ev_arr)
                object.__setattr__(self, "event_ctx", ev_arr)
            hz = self.rmst_horizon if self.rmst_horizon is not None else self.horizon
            if hz is not None:
                hz_f = float(hz)
                object.__setattr__(self, "rmst_horizon", hz_f)
                object.__setattr__(self, "horizon", hz_f)

    @property
    def n_ctx(self) -> int:
        return int(self.A_ctx.shape[0])

    @property
    def d_manual(self) -> int:
        return 0 if self.X_manual_ctx is None else int(self.X_manual_ctx.shape[1])

    def validate(self) -> None:
        if self.outcome_type not in ("binary", "continuous", "rmst"):
            raise ValueError(f"Unsupported outcome_type: {self.outcome_type!r}")
        if self.modality not in ("tabular_only", "longitudinal_text_only", "multimodal"):
            raise ValueError(f"Unsupported modality: {self.modality!r}")
        a_arr = np.asarray(self.A_ctx)
        y_arr = np.asarray(self.Y_ctx)
        if a_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError("A_ctx and Y_ctx must be 1D arrays")
        n = int(a_arr.shape[0])
        if n < 2:
            raise ValueError(f"A_ctx must have at least 2 observations (both arms), got n_ctx={n}")
        if y_arr.shape[0] != n:
            raise ValueError(f"Y_ctx length {y_arr.shape[0]} != n_ctx {n}")
        # Validate raw A_ctx before any casting (rejects fractional floats & single-arm studies)
        a_bin = _validate_binary_indicators(a_arr, "A_ctx")
        if not (np.any(a_bin == 0) and np.any(a_bin == 1)):
            raise ValueError(
                "A_ctx must contain both control (0) and treated (1) observations; single-arm studies are invalid"
            )
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("Y_ctx must contain only finite values")
        if self.outcome_type == "binary":
            _validate_binary_indicators(y_arr, "Binary Y_ctx")
        if self.outcome_type == "rmst":
            if self.rmst_horizon is None or not np.isfinite(self.rmst_horizon) or self.rmst_horizon <= 0.0:
                raise ValueError(f"RMST study requires finite positive rmst_horizon, got {self.rmst_horizon}")
            if self.event_time_ctx is None or self.event_time_ctx.ndim != 1 or self.event_time_ctx.shape[0] != n:
                raise ValueError("RMST study requires 1D event_time_ctx of length n_ctx")
            if not np.all(np.isfinite(self.event_time_ctx)) or float(np.min(self.event_time_ctx)) < 0.0:
                raise ValueError("RMST event_time_ctx must be finite and >= 0")
            if self.event_indicator_ctx is None or self.event_indicator_ctx.ndim != 1 or self.event_indicator_ctx.shape[0] != n:
                raise ValueError("RMST study requires 1D event_indicator_ctx of length n_ctx")
            _validate_binary_indicators(self.event_indicator_ctx, "RMST event_indicator_ctx")
        if self.n_q < 1:
            raise ValueError("n_q must be >= 1")
        if self.X_manual_ctx is not None or self.X_manual_q is not None:
            if self.X_manual_ctx is None or self.X_manual_q is None:
                raise ValueError("X_manual_ctx and X_manual_q must be provided together")
            if self.X_manual_ctx.ndim != 2 or self.X_manual_q.ndim != 2:
                raise ValueError("X_manual arrays must be 2D")
            if self.X_manual_ctx.shape[0] != n or self.X_manual_q.shape[0] != self.n_q:
                raise ValueError("X_manual row counts do not match n_ctx / n_q")
            if self.X_manual_ctx.shape[1] != self.X_manual_q.shape[1]:
                raise ValueError("X_manual column counts disagree between ctx and query")
            if self.manual_feature_names and len(self.manual_feature_names) != self.d_manual:
                raise ValueError("manual_feature_names length does not match d_manual")
        if self.histories_ctx is not None or self.histories_q is not None:
            if self.histories_ctx is None or self.histories_q is None:
                raise ValueError("histories_ctx and histories_q must be provided together")
            if len(self.histories_ctx) != n or len(self.histories_q) != self.n_q:
                raise ValueError("histories length does not match n_ctx / n_q")
            for h in self.histories_ctx:
                h.validate()
            for h in self.histories_q:
                h.validate()
        if self.X_manual_ctx is None and self.histories_ctx is None:
            raise ValueError("Study must supply at least X_manual or histories")

    @property
    def has_encounter_feed(self) -> bool:
        """Whether either split supplies an encounter feed, including observed emptiness."""
        return any(
            patient.encounters is not None
            for histories in (self.histories_ctx, self.histories_q)
            if histories is not None
            for patient in histories
        )

    def input_digest(self) -> str:
        """Complete canonical SHA-256 over ALL factual inputs (deterministic audit trail).

        Hashes study metadata, A_ctx, Y_ctx, X_manual_ctx/q, manual_feature_names,
        all notes (exact IEEE-754 float64 days), labs, vitals, pros, encounter feeds, and RMST fields. Inputs
        without a supplied encounter feed retain their exact historical v2 digest.
        """
        h = hashlib.sha256()
        encounters = self.has_encounter_feed
        _pack_str(h, ENCOUNTER_HASH_VERSION if encounters else STUDY_HASH_VERSION)
        _pack_str(h, self.study_id)
        _pack_str(h, self.outcome_type)
        _pack_str(h, self.modality)
        h.update(struct.pack("<Q", int(self.n_q)))
        h.update(struct.pack("<Q", int(self.A_ctx.shape[0])))
        h.update(np.ascontiguousarray(self.A_ctx, dtype="<i1").tobytes())
        _pack_f64_array(h, self.Y_ctx)

        if self.X_manual_ctx is not None and self.X_manual_q is not None:
            h.update(b"\x01")
            _pack_f64_array(h, self.X_manual_ctx)
            _pack_f64_array(h, self.X_manual_q)
        else:
            h.update(b"\x00")

        h.update(struct.pack("<Q", len(self.manual_feature_names)))
        for fn in self.manual_feature_names:
            _pack_str(h, str(fn))

        if self.histories_ctx is not None and self.histories_q is not None:
            h.update(b"\x01")
            for split_name, hs in (("ctx", self.histories_ctx), ("q", self.histories_q)):
                _pack_str(h, split_name)
                h.update(struct.pack("<Q", len(hs)))
                for pat in hs:
                    h.update(struct.pack("<Q", len(pat.notes)))
                    for n_item in pat.notes:
                        h.update(struct.pack("<d", float(n_item.day)))
                        _pack_str(h, str(n_item.note_type))
                        _pack_str(h, str(n_item.text))
                    for s_name, s_map in (
                        ("labs", pat.labs),
                        ("vitals", pat.vitals),
                        ("pros", pat.pros),
                    ):
                        _pack_str(h, s_name)
                        keys_sorted = sorted(s_map.keys())
                        h.update(struct.pack("<Q", len(keys_sorted)))
                        for k in keys_sorted:
                            _pack_str(h, str(k))
                            pts = s_map[k]
                            h.update(struct.pack("<Q", len(pts)))
                            for day, val in pts:
                                h.update(struct.pack("<dd", float(day), float(val)))
                    if encounters:
                        _pack_encounters(h, pat.encounters)
        else:
            h.update(b"\x00")

        if self.outcome_type == "rmst":
            h.update(b"\x01")
            assert self.rmst_horizon is not None
            assert self.event_time_ctx is not None and self.event_indicator_ctx is not None
            h.update(struct.pack("<d", float(self.rmst_horizon)))
            _pack_f64_array(h, self.event_time_ctx)
            h.update(np.ascontiguousarray(self.event_indicator_ctx, dtype="<i1").tobytes())
        else:
            h.update(b"\x00")
        return h.hexdigest()


@dataclass(frozen=True)
class QueryCohort:
    """Factual-only covariate/history batch for inference on new patients (ZERO outcomes/treatment)."""

    X_manual: np.ndarray | None = None
    histories: tuple[PatientHistory, ...] | None = None
    manual_feature_names: tuple[str, ...] = ()
    study_id: str | None = None
    prespecified_strata: np.ndarray | None = None

    @property
    def n_new(self) -> int:
        if self.X_manual is not None:
            arr = np.asarray(self.X_manual)
            return int(arr.shape[0]) if arr.ndim >= 1 else 0
        if self.histories is not None:
            return len(self.histories)
        return 0

    @property
    def d_manual(self) -> int:
        if self.X_manual is None:
            return 0
        arr = np.asarray(self.X_manual)
        return int(arr.shape[1]) if arr.ndim == 2 else 0

    @classmethod
    def from_study(
        cls,
        study: FactualStudy,
        *,
        prespecified_strata: np.ndarray | None = None,
    ) -> QueryCohort:
        """Extract ONLY the query split of a ``FactualStudy`` (zero access to context/outcomes/treatment)."""
        return cls(
            X_manual=study.X_manual_q,
            histories=study.histories_q,
            manual_feature_names=study.manual_feature_names,
            study_id=study.study_id,
            prespecified_strata=prespecified_strata,
        )

    def validate(self) -> None:
        if self.X_manual is None and self.histories is None:
            raise ValueError("QueryCohort requires at least one of X_manual or histories")
        n: int | None = None
        if self.X_manual is not None:
            xm = np.asarray(self.X_manual, dtype=np.float64)
            if xm.ndim != 2:
                raise ValueError(f"QueryCohort.X_manual must be 2D, got shape {xm.shape}")
            if np.any(np.isinf(xm)):
                raise ValueError("QueryCohort.X_manual must not contain +/-Inf values (NaN is allowed for missingness)")
            n = int(xm.shape[0])
            if self.manual_feature_names and len(self.manual_feature_names) != int(xm.shape[1]):
                raise ValueError("QueryCohort.manual_feature_names length does not match d_manual")
        if self.histories is not None:
            if not isinstance(self.histories, tuple):
                raise ValueError("QueryCohort.histories must be a tuple of PatientHistory or None")
            if n is not None and len(self.histories) != n:
                raise ValueError(f"QueryCohort.histories length {len(self.histories)} != X_manual rows {n}")
            n = len(self.histories)
            for h in self.histories:
                if not isinstance(h, PatientHistory):
                    raise ValueError("QueryCohort.histories elements must be PatientHistory instances")
                h.validate()
        if n is None or n < 1:
            raise ValueError(f"QueryCohort must contain at least 1 patient, got n_new={n}")
        if self.prespecified_strata is not None:
            ps = np.asarray(self.prespecified_strata)
            if ps.ndim != 1 or int(ps.shape[0]) != n:
                raise ValueError(f"QueryCohort.prespecified_strata must be 1D of length {n}, got shape {ps.shape}")


@dataclass(frozen=True)
class TrainingCohort:
    """Context-only factual training cohort for standalone ``.fit()`` (ZERO query fields)."""

    study_id: str
    outcome_type: OutcomeType
    modality: ModalityType
    A_ctx: np.ndarray
    Y_ctx: np.ndarray
    X_manual_ctx: np.ndarray | None = None
    manual_feature_names: tuple[str, ...] = ()
    histories_ctx: tuple[PatientHistory, ...] | None = None
    event_ctx: np.ndarray | None = None
    horizon: float | None = None
    event_time_ctx: np.ndarray | None = None
    event_indicator_ctx: np.ndarray | None = None
    rmst_horizon: float | None = None

    def __post_init__(self) -> None:
        a_arr = _validate_binary_indicators(self.A_ctx, "A_ctx")
        object.__setattr__(self, "A_ctx", a_arr)
        y_arr = np.asarray(self.Y_ctx, dtype=np.float64)
        if self.outcome_type == "binary":
            _validate_binary_indicators(self.Y_ctx, "Binary Y_ctx")
        object.__setattr__(self, "Y_ctx", y_arr)
        if self.outcome_type == "rmst":
            t_obs = self.event_time_ctx if self.event_time_ctx is not None else self.Y_ctx
            object.__setattr__(self, "event_time_ctx", np.asarray(t_obs, dtype=np.float64))
            ev = self.event_indicator_ctx if self.event_indicator_ctx is not None else self.event_ctx
            if ev is not None:
                ev_arr = _validate_binary_indicators(ev, "event_indicator_ctx")
                object.__setattr__(self, "event_indicator_ctx", ev_arr)
                object.__setattr__(self, "event_ctx", ev_arr)
            hz = self.rmst_horizon if self.rmst_horizon is not None else self.horizon
            if hz is not None:
                hz_f = float(hz)
                object.__setattr__(self, "rmst_horizon", hz_f)
                object.__setattr__(self, "horizon", hz_f)

    @property
    def n_ctx(self) -> int:
        return int(self.A_ctx.shape[0])

    @property
    def d_manual(self) -> int:
        return 0 if self.X_manual_ctx is None else int(self.X_manual_ctx.shape[1])

    def validate(self) -> None:
        if self.outcome_type not in ("binary", "continuous", "rmst"):
            raise ValueError(f"Unsupported outcome_type: {self.outcome_type!r}")
        if self.modality not in ("tabular_only", "longitudinal_text_only", "multimodal"):
            raise ValueError(f"Unsupported modality: {self.modality!r}")
        a_arr = np.asarray(self.A_ctx)
        y_arr = np.asarray(self.Y_ctx)
        if a_arr.ndim != 1 or y_arr.ndim != 1:
            raise ValueError("A_ctx and Y_ctx must be 1D arrays")
        n = int(a_arr.shape[0])
        if n < 2:
            raise ValueError(f"A_ctx must have at least 2 observations (both arms), got n_ctx={n}")
        if y_arr.shape[0] != n:
            raise ValueError(f"Y_ctx length {y_arr.shape[0]} != n_ctx {n}")
        a_bin = _validate_binary_indicators(a_arr, "A_ctx")
        if not (np.any(a_bin == 0) and np.any(a_bin == 1)):
            raise ValueError(
                "A_ctx must contain both control (0) and treated (1) observations; single-arm studies are invalid"
            )
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("Y_ctx must contain only finite values")
        if self.outcome_type == "binary":
            _validate_binary_indicators(y_arr, "Binary Y_ctx")
        if self.outcome_type == "rmst":
            if self.rmst_horizon is None or not np.isfinite(self.rmst_horizon) or self.rmst_horizon <= 0.0:
                raise ValueError(f"RMST cohort requires finite positive rmst_horizon, got {self.rmst_horizon}")
            if self.event_time_ctx is None or self.event_time_ctx.ndim != 1 or self.event_time_ctx.shape[0] != n:
                raise ValueError("RMST cohort requires 1D event_time_ctx of length n_ctx")
            if not np.all(np.isfinite(self.event_time_ctx)) or float(np.min(self.event_time_ctx)) < 0.0:
                raise ValueError("RMST event_time_ctx must be finite and >= 0")
            if self.event_indicator_ctx is None or self.event_indicator_ctx.ndim != 1 or self.event_indicator_ctx.shape[0] != n:
                raise ValueError("RMST cohort requires 1D event_indicator_ctx of length n_ctx")
            _validate_binary_indicators(self.event_indicator_ctx, "RMST event_indicator_ctx")
        if self.X_manual_ctx is not None:
            xm = np.asarray(self.X_manual_ctx, dtype=np.float64)
            if xm.ndim != 2 or int(xm.shape[0]) != n:
                raise ValueError("X_manual_ctx must be 2D with n_ctx rows")
            if np.any(np.isinf(xm)):
                raise ValueError("X_manual_ctx must not contain +/-Inf values")
            if self.manual_feature_names and len(self.manual_feature_names) != self.d_manual:
                raise ValueError("manual_feature_names length does not match d_manual")
        if self.histories_ctx is not None:
            if len(self.histories_ctx) != n:
                raise ValueError("histories_ctx length does not match n_ctx")
            for h in self.histories_ctx:
                h.validate()
        if self.X_manual_ctx is None and self.histories_ctx is None:
            raise ValueError("TrainingCohort requires at least one of X_manual_ctx or histories_ctx")


@dataclass(frozen=True)
class CausalPrediction:
    """Frozen joint predictions returned by a causal inference pipeline."""

    mu0: np.ndarray
    mu1: np.ndarray
    cate: np.ndarray
    ate: float
    ate_se: float
    ate_ci_low: float | None = None
    ate_ci_high: float | None = None
    propensity_q: np.ndarray | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        mu0 = np.asarray(self.mu0, dtype=np.float64).reshape(-1)
        mu1 = np.asarray(self.mu1, dtype=np.float64).reshape(-1)
        cate = np.asarray(self.cate, dtype=np.float64).reshape(-1)
        object.__setattr__(self, "mu0", mu0)
        object.__setattr__(self, "mu1", mu1)
        object.__setattr__(self, "cate", cate)
        object.__setattr__(self, "ate", float(self.ate))
        object.__setattr__(self, "ate_se", float(self.ate_se))
        if self.ate_ci_low is None or self.ate_ci_high is None:
            half = 1.959963984540054 * self.ate_se
            object.__setattr__(self, "ate_ci_low", self.ate - half)
            object.__setattr__(self, "ate_ci_high", self.ate + half)
        else:
            object.__setattr__(self, "ate_ci_low", float(self.ate_ci_low))
            object.__setattr__(self, "ate_ci_high", float(self.ate_ci_high))
        if self.propensity_q is not None:
            object.__setattr__(
                self, "propensity_q", np.asarray(self.propensity_q, dtype=np.float64).reshape(-1)
            )

    def validate(
        self,
        n_q: int,
        outcome_type: OutcomeType,
        *,
        horizon: float | None = None,
        n_ctx: int | None = None,
        ctx_outcome_scale: float | None = None,
        a_ctx: np.ndarray | Sequence[int] | None = None,
        y_lo_ctx: np.ndarray | Sequence[float] | None = None,
        y_hi_ctx: np.ndarray | Sequence[float] | None = None,
        seed: int | None = None,
        n_folds: int | None = None,
        allow_saved_model_summary: bool = False,
    ) -> None:
        abstained = bool(isinstance(self.extra, Mapping) and self.extra.get("abstained"))
        withheld = bool(
            abstained and self.extra.get("point_estimate_withheld")
        )
        is_r9_contract = bool(
            isinstance(self.extra, Mapping) and isinstance(self.extra.get("feasibility"), Mapping)
        )
        for name in ("mu0", "mu1", "cate"):
            arr = getattr(self, name)
            if arr.shape != (n_q,):
                raise ValueError(f"{name} shape {arr.shape} != ({n_q},)")
            if not withheld and not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
        if withheld:
            for sname in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
                val = getattr(self, sname)
                if not math.isnan(val):
                    raise ValueError(
                        f"Withheld abstention prediction must have NaN {sname}, got {val}"
                    )
            for name in ("mu0", "mu1", "cate"):
                arr = getattr(self, name)
                if not np.all(np.isnan(arr)):
                    raise ValueError(
                        f"Withheld abstention prediction must have all-NaN {name}"
                    )
        else:
            for sname in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
                val = getattr(self, sname)
                if not np.isfinite(val):
                    raise ValueError(f"{sname} is non-finite: {val}")
            if self.ate_se < 0.0:
                raise ValueError(f"ate_se must be >= 0, got {self.ate_se}")
            if self.ate_ci_low > self.ate_ci_high:
                raise ValueError("ate_ci_low > ate_ci_high")
            if outcome_type == "binary":
                for name in ("mu0", "mu1"):
                    arr = getattr(self, name)
                    if arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
                        raise ValueError(
                            f"Binary {name} out of [0, 1] range: [{arr.min():.6f}, {arr.max():.6f}]"
                        )
            elif outcome_type == "rmst":
                for name in ("mu0", "mu1"):
                    arr = getattr(self, name)
                    hi = float("inf") if horizon is None else float(horizon) * (1.0 + 1e-6)
                    lo = -1e-6 if horizon is None else -1e-6 * float(horizon)
                    if arr.min() < lo or arr.max() > hi:
                        raise ValueError(
                            f"RMST {name} out of [0, {horizon}] range: [{arr.min():.6f}, {arr.max():.6f}]"
                        )
        # Validate identification_bounds ordering, finiteness, outcome range, mask-authenticated masses, and consistency
        if isinstance(self.extra, Mapping):
            ib = self.extra.get("identification_bounds")
            feas = self.extra.get("feasibility")
            if is_r9_contract and abstained and outcome_type != "continuous" and not isinstance(ib, Mapping):
                raise ValueError(
                    "Abstained R9 bounded prediction requires non-None identification_bounds mapping"
                )
            if is_r9_contract and not isinstance(ib, Mapping):
                if any(
                    self.extra.get(k_alias) is not None
                    for k_alias in ("ate_bound_low", "ate_bound_high", "manski_ate_bound")
                ):
                    raise ValueError(
                        "Top-level ate_bound_low/high or manski_ate_bound requires identification_bounds mapping"
                    )
            if isinstance(ib, Mapping):
                h_ref = (
                    1.0
                    if outcome_type == "binary"
                    else (float(horizon) if (outcome_type == "rmst" and horizon is not None) else 1.0)
                )
                tol_9 = 1e-9 * h_ref
                tol_12 = 1e-12 * h_ref
                # Mask-authenticated context support masks, fold IDs, per-fold counts & demotions (M1g §2.5 / P1-D09)
                cm0 = ib.get("ctx_supported_mask_arm0")
                cm1 = ib.get("ctx_supported_mask_arm1")
                cfolds = ib.get("ctx_fold_ids")
                f_counts = ib.get("fold_arm_supported_counts")
                f_demoted = ib.get("fold_demoted_arms")
                f_tr_metrics = ib.get("fold_arm_tr_support_metrics")
                n_f_eff = ib.get("n_folds_effective")
                f_seed_eff = ib.get("fold_split_seed_effective")
                # Audit #2b P0-06B: Bounded R9 abstentions MUST provide complete fold provenance
                if is_r9_contract and abstained and outcome_type != "continuous":
                    if n_f_eff is None or f_seed_eff is None:
                        raise ValueError(
                            "Abstained R9 bounded prediction requires non-None "
                            "identification_bounds.n_folds_effective and fold_split_seed_effective"
                        )
                    if f_counts is None or f_demoted is None:
                        raise ValueError(
                            "Abstained R9 bounded prediction requires non-None "
                            "identification_bounds.fold_arm_supported_counts and fold_demoted_arms"
                        )
                if n_f_eff is not None and (isinstance(n_f_eff, bool) or not isinstance(n_f_eff, int) or n_f_eff < 1):
                    raise ValueError(f"identification_bounds.n_folds_effective must be positive int, got {n_f_eff!r}")
                if f_seed_eff is not None and (isinstance(f_seed_eff, bool) or not isinstance(f_seed_eff, int)):
                    raise ValueError(f"identification_bounds.fold_split_seed_effective must be int, got {f_seed_eff!r}")
                # Audit #2a P0-06 / #2b P0-06B: Independent fold-provenance reconstruction from (a_ctx, seed, n_folds)
                if is_r9_contract and abstained and seed is not None and f_seed_eff is not None:
                    exp_seed_eff = int(seed) + 17
                    if int(f_seed_eff) != exp_seed_eff:
                        raise ValueError(
                            f"identification_bounds.fold_split_seed_effective={f_seed_eff} != seed+17={exp_seed_eff}"
                        )
                if a_ctx is not None and n_folds is not None and n_f_eff is not None:
                    a_nf_r = np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                    n_nf_r = int(a_nf_r.size)
                    n0_nf = int(np.sum(a_nf_r == 0))
                    n1_nf = int(np.sum(a_nf_r == 1))
                    n_min_nf = min(n0_nf, n1_nf)
                    if int(n_folds) <= 1 or n_min_nf < 2 or n_nf_r < 2:
                        exp_n_f = 1
                    else:
                        k_base = (
                            int(n_folds)
                            if n_min_nf >= 20
                            else (min(int(n_folds), 3) if n_min_nf >= 10 else min(int(n_folds), 2))
                        )
                        exp_n_f = max(2, min(k_base, n_nf_r))
                    if int(n_f_eff) != exp_n_f:
                        raise ValueError(
                            f"identification_bounds.n_folds_effective={n_f_eff} != reconstructed {exp_n_f} from (a_ctx, n_folds={n_folds})"
                        )
                if cfolds is not None and n_f_eff is not None:
                    if len(set(cfolds)) != int(n_f_eff):
                        raise ValueError(
                            f"identification_bounds.n_folds_effective={n_f_eff} != unique(ctx_fold_ids)={len(set(cfolds))}"
                        )
                if (
                    a_ctx is not None
                    and cfolds is not None
                    and f_seed_eff is not None
                    and n_f_eff is not None
                    and len(cfolds) > 0
                ):
                    a_fp_r = np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                    if a_fp_r.size == len(cfolds):
                        from .stratified_bounds import _swap_symmetric_folds_local

                        exp_folds = _swap_symmetric_folds_local(a_fp_r, int(n_f_eff), seed=int(f_seed_eff))
                        if list(cfolds) != exp_folds.astype(int).tolist():
                            raise ValueError(
                                "identification_bounds.ctx_fold_ids does not match deterministic "
                                "swap-symmetric folds reconstructed from (a_ctx, n_folds_effective, fold_split_seed_effective)"
                            )
                for cm_name, cm_val in (("ctx_supported_mask_arm0", cm0), ("ctx_supported_mask_arm1", cm1)):
                    if cm_val is not None:
                        if not isinstance(cm_val, (list, tuple)) or not all(isinstance(v, bool) for v in cm_val):
                            raise ValueError(f"identification_bounds.{cm_name} must be a list of bools")
                        if n_ctx is not None and len(cm_val) != n_ctx:
                            raise ValueError(f"identification_bounds.{cm_name} length {len(cm_val)} != n_ctx {n_ctx}")
                if cfolds is not None:
                    if not isinstance(cfolds, (list, tuple)) or not all(
                        isinstance(v, int) and not isinstance(v, bool) for v in cfolds
                    ):
                        raise ValueError("identification_bounds.ctx_fold_ids must be a list of ints")
                    if n_ctx is not None and len(cfolds) != n_ctx:
                        raise ValueError(f"identification_bounds.ctx_fold_ids length {len(cfolds)} != n_ctx {n_ctx}")
                if cm0 is not None and cm1 is not None and len(cm0) != len(cm1):
                    raise ValueError("ctx_supported_mask_arm0 and ctx_supported_mask_arm1 length mismatch")
                if cfolds is not None and cm0 is not None and len(cfolds) != len(cm0):
                    raise ValueError("ctx_fold_ids and ctx_supported_mask_arm0 length mismatch")
                if cm0 is not None and ib.get("supported_mass_arm0") is not None and len(cm0) > 0:
                    m0_exp = float(sum(1 for v in cm0 if v)) / float(len(cm0))
                    if abs(float(ib["supported_mass_arm0"]) - m0_exp) > 1e-12:
                        raise ValueError(
                            f"supported_mass_arm0={ib['supported_mass_arm0']} != mean(ctx_supported_mask_arm0)={m0_exp}"
                        )
                if cm1 is not None and ib.get("supported_mass_arm1") is not None and len(cm1) > 0:
                    m1_exp = float(sum(1 for v in cm1 if v)) / float(len(cm1))
                    if abs(float(ib["supported_mass_arm1"]) - m1_exp) > 1e-12:
                        raise ValueError(
                            f"supported_mass_arm1={ib['supported_mass_arm1']} != mean(ctx_supported_mask_arm1)={m1_exp}"
                        )
                if f_counts is not None and cfolds is not None and cm0 is not None and cm1 is not None:
                    uniq_f_v = sorted(set(cfolds))
                    if not isinstance(f_counts, (list, tuple)) or len(f_counts) != len(uniq_f_v):
                        raise ValueError("identification_bounds.fold_arm_supported_counts length mismatch with ctx_fold_ids")
                    for idx_f, kf in enumerate(uniq_f_v):
                        pair_c = f_counts[idx_f]
                        if (
                            not isinstance(pair_c, (list, tuple))
                            or len(pair_c) != 2
                            or any(isinstance(v, bool) or not isinstance(v, int) for v in pair_c)
                        ):
                            raise ValueError("fold_arm_supported_counts entries must be [int, int]")
                        exp_c0 = sum(1 for i_r, fv in enumerate(cfolds) if fv == kf and cm0[i_r])
                        exp_c1 = sum(1 for i_r, fv in enumerate(cfolds) if fv == kf and cm1[i_r])
                        if int(pair_c[0]) != exp_c0 or int(pair_c[1]) != exp_c1:
                            raise ValueError(
                                f"fold_arm_supported_counts[{idx_f}]={pair_c} != [{exp_c0}, {exp_c1}]"
                            )
                if f_demoted is not None:
                    if not isinstance(f_demoted, (list, tuple)):
                        raise ValueError("identification_bounds.fold_demoted_arms must be a list of [bool, bool]")
                    if f_counts is not None and len(f_demoted) != len(f_counts):
                        raise ValueError("fold_demoted_arms length mismatch with fold_arm_supported_counts")
                    for idx_f, pair_d in enumerate(f_demoted):
                        if (
                            not isinstance(pair_d, (list, tuple))
                            or len(pair_d) != 2
                            or not all(isinstance(v, bool) for v in pair_d)
                        ):
                            raise ValueError("fold_demoted_arms entries must be [bool, bool]")
                        if f_counts is not None:
                            for arm_i in (0, 1):
                                if pair_d[arm_i] and int(f_counts[idx_f][arm_i]) != 0:
                                    raise ValueError(
                                        f"fold_demoted_arms[{idx_f}][{arm_i}]=True requires supported count == 0"
                                    )
                if is_r9_contract and abstained and outcome_type != "continuous" and ib.get("regime") in ("B", "C") and f_tr_metrics is None:
                    raise ValueError(
                        f"Regime {ib.get('regime')} requires non-None identification_bounds.fold_arm_tr_support_metrics"
                    )
                if f_tr_metrics is not None and f_demoted is not None:
                    fm_tr = feas.get("metrics") if isinstance(feas, Mapping) else None
                    n_arms_tr: tuple[int | None, int | None] | None = (
                        (
                            int(fm_tr["n0"]) if fm_tr.get("n0") is not None else None,
                            int(fm_tr["n1"]) if fm_tr.get("n1") is not None else None,
                        )
                        if isinstance(fm_tr, Mapping)
                        else None
                    )
                    _validate_fold_tr_support_metrics(
                        f_tr_metrics,
                        f_demoted=f_demoted,
                        f_counts=f_counts,
                        cfolds=cfolds,
                        regime_tr=ib.get("regime"),
                        outcome_type=outcome_type,
                        is_r9_contract=is_r9_contract,
                        h_ref=(h_ref if outcome_type in ("binary", "rmst") else None),
                        h_ub=(h_ref if outcome_type in ("binary", "rmst") else None),
                        h_scale=h_ref,
                        a_ctx=a_ctx,
                        n_arms=n_arms_tr,
                    )
                if is_r9_contract and abstained and outcome_type != "continuous":
                    if not allow_saved_model_summary:
                        if cm0 is None or cm1 is None or cfolds is None:
                            raise ValueError(
                                "Abstained R9 bounded prediction requires ctx_supported_mask_arm0, "
                                "ctx_supported_mask_arm1, and ctx_fold_ids"
                            )
                    elif any(v is not None for v in (cm0, cm1, cfolds)) and not all(v is not None for v in (cm0, cm1, cfolds)):
                        raise ValueError(
                            "ctx_supported_mask_arm0, ctx_supported_mask_arm1, and ctx_fold_ids must be all present or all None"
                        )
                regime_v = ib.get("regime")
                if is_r9_contract and abstained and outcome_type != "continuous":
                    if regime_v not in ("A", "B", "C"):
                        raise ValueError(
                            f"Abstained R9 bounded prediction requires identification_bounds.regime in ('A','B','C'), got {regime_v!r}"
                        )
                elif regime_v is not None:
                    if abstained and regime_v not in ("A", "B", "C"):
                        raise ValueError(f"Abstained identification_bounds.regime must be 'A'|'B'|'C', got {regime_v!r}")
                    if (not abstained) and regime_v is not None:
                        raise ValueError(f"Released identification_bounds.regime must be None, got {regime_v!r}")
                # Audit #2a P0-06: Independent raw-context Manski & exact Chernoff-KL CI reconstruction (S1)
                if (
                    abstained
                    and outcome_type in ("binary", "rmst")
                    and a_ctx is not None
                    and y_lo_ctx is not None
                    and y_hi_ctx is not None
                ):
                    a_m_r = np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                    yl_m_r = np.asarray(y_lo_ctx, dtype=np.float64).reshape(-1)
                    yh_m_r = np.asarray(y_hi_ctx, dtype=np.float64).reshape(-1)
                    n_m = int(a_m_r.size)
                    if n_m > 0 and yl_m_r.size == n_m and yh_m_r.size == n_m:
                        from .stratified_bounds import _manski_kl_exact_ci

                        m0_lo_r = np.where(a_m_r == 0, yl_m_r, 0.0)
                        m0_hi_r = np.where(a_m_r == 0, yh_m_r, h_ref)
                        m1_lo_r = np.where(a_m_r == 1, yl_m_r, 0.0)
                        m1_hi_r = np.where(a_m_r == 1, yh_m_r, h_ref)
                        zm_lo_r = m1_lo_r - m0_hi_r
                        zm_hi_r = m1_hi_r - m0_lo_r
                        exp_ml = float(np.mean(zm_lo_r))
                        exp_mh = float(np.mean(zm_hi_r))
                        exp_mci_l, exp_mci_h, exp_mset_l, exp_mset_h = _manski_kl_exact_ci(
                            zm_lo_r, zm_hi_r, exp_ml, exp_mh, n=n_m, h_scale=h_ref, alpha=0.05
                        )
                        mb_raw = ib.get("manski_ate_bound")
                        if mb_raw is not None:
                            if abs(float(mb_raw[0]) - exp_ml) > tol_9 or abs(
                                float(mb_raw[1]) - exp_mh
                            ) > tol_9:
                                raise ValueError(
                                    f"identification_bounds.manski_ate_bound={mb_raw} != reconstructed [{exp_ml}, {exp_mh}]"
                                )
                        mci_raw = ib.get("manski_ate_ci_bound")
                        if mci_raw is not None:
                            if abs(float(mci_raw[0]) - exp_mci_l) > tol_9 or abs(
                                float(mci_raw[1]) - exp_mci_h
                            ) > tol_9:
                                raise ValueError(
                                    f"identification_bounds.manski_ate_ci_bound={mci_raw} != reconstructed [{exp_mci_l}, {exp_mci_h}]"
                                )
                        if outcome_type == "rmst" and is_r9_contract:
                            exp_mr0_l, exp_mr0_h = float(np.mean(m0_lo_r)), float(np.mean(m0_hi_r))
                            exp_mr1_l, exp_mr1_h = float(np.mean(m1_lo_r)), float(np.mean(m1_hi_r))
                            mr0_raw = ib.get("manski_rmst0_bound")
                            mr1_raw = ib.get("manski_rmst1_bound")
                            if mr0_raw is not None and (
                                abs(float(mr0_raw[0]) - exp_mr0_l) > tol_9
                                or abs(float(mr0_raw[1]) - exp_mr0_h) > tol_9
                            ):
                                raise ValueError(
                                    f"identification_bounds.manski_rmst0_bound={mr0_raw} != reconstructed [{exp_mr0_l}, {exp_mr0_h}]"
                                )
                            if mr1_raw is not None and (
                                abs(float(mr1_raw[0]) - exp_mr1_l) > tol_9
                                or abs(float(mr1_raw[1]) - exp_mr1_h) > tol_9
                            ):
                                raise ValueError(
                                    f"identification_bounds.manski_rmst1_bound={mr1_raw} != reconstructed [{exp_mr1_l}, {exp_mr1_h}]"
                                )
                        if regime_v == "A":
                            id_set_raw = ib.get("identified_set_ci_bound")
                            if id_set_raw is not None:
                                if abs(float(id_set_raw[0]) - exp_mset_l) > tol_9 or abs(
                                    float(id_set_raw[1]) - exp_mset_h
                                ) > tol_9:
                                    raise ValueError(
                                        f"Regime A identified_set_ci_bound={id_set_raw} != reconstructed [{exp_mset_l}, {exp_mset_h}]"
                                    )

                if outcome_type == "continuous":
                    # Section 2.5 item 3: Continuous outcomes MUST NOT emit fabricated bounded ATE intervals
                    for k_forb in (
                        "manski_ate_bound",
                        "manski_ate_ci_bound",
                        "stratified_ate_bound",
                        "stratified_ate_ci_bound",
                        "identified_set_ci_bound",
                        "rmst0_bound",
                        "rmst1_bound",
                        "manski_rmst0_bound",
                        "manski_rmst1_bound",
                        "ate_bound_low",
                        "ate_bound_high",
                        "bound_width_stratified",
                        "bound_width_ci",
                        "bound_width_manski",
                        "width_reduction_vs_manski",
                        "pre_fallback_ate_bound",
                        "pre_fallback_arm0_bound",
                        "pre_fallback_arm1_bound",
                        "tier1_ub_ate_bound",
                        "ctx_arm0_score_lo",
                        "ctx_arm0_score_hi",
                        "ctx_arm1_score_lo",
                        "ctx_arm1_score_hi",
                        "ctx_tier1_ub_arm0_score_lo",
                        "ctx_tier1_ub_arm0_score_hi",
                        "ctx_tier1_ub_arm1_score_lo",
                        "ctx_tier1_ub_arm1_score_hi",
                        "ctx_targ_weights_arm0",
                        "ctx_targ_weights_arm1",
                        "ctx_row_t_max_arm0",
                        "ctx_row_t_max_arm1",
                        "ctx_row_horizon_class_arm0",
                        "ctx_row_horizon_class_arm1",
                        "fold_arm_tr_support_metrics",
                        "stratified_assumptions",
                    ):
                        if ib.get(k_forb) is not None:
                            raise ValueError(
                                f"Continuous outcome must withhold identification_bounds.{k_forb}"
                            )
                else:
                    def _check_pair(
                        pair_val: Any,
                        label: str,
                        *,
                        is_ate: bool,
                        require_positive_width: bool = False,
                    ) -> tuple[float, float]:
                        if not isinstance(pair_val, (list, tuple)) or len(pair_val) != 2:
                            raise ValueError(f"{label} must be a 2-element [lo, hi] bound, got {pair_val!r}")
                        lo_v, hi_v = float(pair_val[0]), float(pair_val[1])
                        if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                            raise ValueError(f"{label} contains non-finite bound: [{lo_v}, {hi_v}]")
                        if lo_v > hi_v + tol_12:
                            raise ValueError(f"{label} reversed: lo={lo_v} > hi={hi_v}")
                        if require_positive_width and hi_v <= lo_v + tol_12:
                            raise ValueError(
                                f"{label} must have strict positive width: [{lo_v}, {hi_v}]"
                            )
                        if outcome_type == "binary":
                            r_lo = -1.0 - 1e-6 if is_ate else -1e-6
                            r_hi = 1.0 + 1e-6
                            if lo_v < r_lo or hi_v > r_hi:
                                raise ValueError(f"Binary {label} out of [{r_lo}, {r_hi}]: [{lo_v}, {hi_v}]")
                        elif outcome_type == "rmst" and horizon is not None:
                            h_f = float(horizon)
                            r_lo = (-h_f if is_ate else 0.0) - 1e-6 * h_f
                            r_hi = h_f * (1.0 + 1e-6)
                            if lo_v < r_lo or hi_v > r_hi:
                                raise ValueError(f"RMST {label} out of [{r_lo}, {r_hi}]: [{lo_v}, {hi_v}]")
                        return lo_v, hi_v

                    for k_ate in (
                        "manski_ate_bound",
                        "manski_ate_ci_bound",
                        "stratified_ate_bound",
                        "stratified_ate_ci_bound",
                        "identified_set_ci_bound",
                    ):
                        if ib.get(k_ate) is not None:
                            _check_pair(
                                ib[k_ate],
                                f"identification_bounds.{k_ate}",
                                is_ate=True,
                                require_positive_width=bool(abstained),
                            )
                    if ib.get("exact_cell_standardized_sensitivity_bound") is not None:
                        _check_pair(
                            ib["exact_cell_standardized_sensitivity_bound"],
                            "identification_bounds.exact_cell_standardized_sensitivity_bound",
                            is_ate=True,
                        )
                    # Nesting checks: ci_lo <= plug_lo <= plug_hi <= ci_hi (P1-C07 / §2.5)
                    for k_plug, k_ci in (
                        ("manski_ate_bound", "manski_ate_ci_bound"),
                        ("stratified_ate_bound", "stratified_ate_ci_bound"),
                        ("stratified_ate_bound", "identified_set_ci_bound"),
                        ("stratified_ate_ci_bound", "identified_set_ci_bound"),
                    ):
                        if ib.get(k_plug) is not None and ib.get(k_ci) is not None:
                            p_lo, p_hi = float(ib[k_plug][0]), float(ib[k_plug][1])
                            c_lo, c_hi = float(ib[k_ci][0]), float(ib[k_ci][1])
                            if c_lo > p_lo + tol_9 or c_hi < p_hi - tol_9:
                                raise ValueError(
                                    f"identification_bounds.{k_ci} [{c_lo}, {c_hi}] does not nest "
                                    f"{k_plug} [{p_lo}, {p_hi}]"
                                )
                    # Regime A (stratified_ate_bound is None): check identified_set_ci_bound against manski_ate_bound
                    if (
                        ib.get("stratified_ate_bound") is None
                        and ib.get("manski_ate_bound") is not None
                        and ib.get("identified_set_ci_bound") is not None
                    ):
                        m_lo, m_hi = float(ib["manski_ate_bound"][0]), float(ib["manski_ate_bound"][1])
                        s_lo, s_hi = float(ib["identified_set_ci_bound"][0]), float(ib["identified_set_ci_bound"][1])
                        if s_lo > m_lo + tol_9 or s_hi < m_hi - tol_9:
                            raise ValueError(
                                f"identification_bounds.identified_set_ci_bound [{s_lo}, {s_hi}] does not nest "
                                f"manski_ate_bound [{m_lo}, {m_hi}]"
                            )
                    for k_arm in ("rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound"):
                        if ib.get(k_arm) is not None:
                            if is_r9_contract and outcome_type == "binary":
                                raise ValueError(f"Binary outcome must not emit identification_bounds.{k_arm}")
                            _check_pair(ib[k_arm], f"identification_bounds.{k_arm}", is_ate=False)
                    if is_r9_contract and abstained and outcome_type == "rmst":
                        for k_arm in ("rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound"):
                            if ib.get(k_arm) is None:
                                raise ValueError(
                                    f"Abstained R9 RMST prediction requires identification_bounds.{k_arm} non-None"
                                )
                    ib_lo = ib.get("ate_bound_low")
                    ib_hi = ib.get("ate_bound_high")
                    if (ib_lo is None) != (ib_hi is None):
                        raise ValueError("identification_bounds ate_bound_low/high must both be None or both set")
                    if ib_lo is not None and ib_hi is not None:
                        _check_pair((ib_lo, ib_hi), "identification_bounds.ate_bound", is_ate=True)
                        if abstained and float(ib_hi) <= float(ib_lo) + tol_12:
                            raise ValueError(
                                f"Abstained bounded study has degenerate zero-width ATE bound [{ib_lo}, {ib_hi}]"
                            )
                        if ib.get("stratified_ate_bound") is not None:
                            s_lo, s_hi = float(ib["stratified_ate_bound"][0]), float(ib["stratified_ate_bound"][1])
                            if abs(float(ib_lo) - s_lo) > tol_9 or abs(float(ib_hi) - s_hi) > tol_9:
                                raise ValueError(
                                    "identification_bounds.ate_bound_low/high inconsistent with stratified_ate_bound"
                                )
                        elif regime_v is None and ib.get("exact_cell_standardized_sensitivity_bound") is not None:
                            # AUD-M3-P0-1: Legacy bare UnifiedCausalPipelineV35() RMST abstention (regime_v is None)
                            ec_b = ib["exact_cell_standardized_sensitivity_bound"]
                            ec_lo, ec_hi = float(ec_b[0]), float(ec_b[1])
                            if abs(float(ib_lo) - ec_lo) > tol_9 or abs(float(ib_hi) - ec_hi) > tol_9:
                                raise ValueError(
                                    "identification_bounds.ate_bound_low/high inconsistent with exact_cell_standardized_sensitivity_bound"
                                )
                        elif ib.get("manski_ate_bound") is not None:
                            m_lo, m_hi = float(ib["manski_ate_bound"][0]), float(ib["manski_ate_bound"][1])
                            if abs(float(ib_lo) - m_lo) > tol_9 or abs(float(ib_hi) - m_hi) > tol_9:
                                raise ValueError(
                                    "identification_bounds.ate_bound_low/high inconsistent with manski_ate_bound"
                                )
                    # Width, mass, fallback, and Regime A vs B/C consistency checks (M1f §2.5 / P1-D09)
                    for km in ("supported_mass_arm0", "supported_mass_arm1"):
                        if ib.get(km) is not None:
                            mv = float(ib[km])
                            if (not math.isfinite(mv)) or mv < -1e-9 or mv > 1.0 + 1e-9:
                                raise ValueError(f"identification_bounds.{km} out of [0, 1]: {mv}")
                    for kf in ("crossover_fallback", "degenerate_fallback"):
                        if ib.get(kf) is not None and not isinstance(ib[kf], bool):
                            raise ValueError(f"identification_bounds.{kf} must be bool")
                    if ib.get("bound_width_manski") is not None and ib.get("manski_ate_bound") is not None:
                        w_m = float(ib["manski_ate_bound"][1]) - float(ib["manski_ate_bound"][0])
                        if abs(float(ib["bound_width_manski"]) - w_m) > tol_9:
                            raise ValueError("identification_bounds.bound_width_manski inconsistent with manski_ate_bound")
                    if regime_v == "A":
                        if isinstance(feas, Mapping) and feas.get("empirical_support_status") != "operational_infeasible":
                            raise ValueError("Regime A requires empirical_support_status == 'operational_infeasible'")
                        for kn in (
                            "stratified_ate_bound",
                            "stratified_ate_ci_bound",
                            "bound_width_stratified",
                            "width_reduction_vs_manski",
                            "pre_fallback_ate_bound",
                            "pre_fallback_arm0_bound",
                            "pre_fallback_arm1_bound",
                            "tier1_ub_ate_bound",
                            "ctx_arm0_score_lo",
                            "ctx_arm0_score_hi",
                            "ctx_arm1_score_lo",
                            "ctx_arm1_score_hi",
                            "ctx_tier1_ub_arm0_score_lo",
                            "ctx_tier1_ub_arm0_score_hi",
                            "ctx_tier1_ub_arm1_score_lo",
                            "ctx_tier1_ub_arm1_score_hi",
                            "ctx_targ_weights_arm0",
                            "ctx_targ_weights_arm1",
                            "ctx_row_t_max_arm0",
                            "ctx_row_t_max_arm1",
                            "ctx_row_horizon_class_arm0",
                            "ctx_row_horizon_class_arm1",
                            "fold_arm_tr_support_metrics",
                            "stratified_assumptions",
                        ):
                            if ib.get(kn) is not None:
                                raise ValueError(f"Regime A requires identification_bounds.{kn} is None")
                        if cm0 is not None and any(cm0):
                            raise ValueError("Regime A requires ctx_supported_mask_arm0 all False")
                        if cm1 is not None and any(cm1):
                            raise ValueError("Regime A requires ctx_supported_mask_arm1 all False")
                        if f_demoted is not None and not all(d0 and d1 for d0, d1 in f_demoted):
                            raise ValueError("Regime A requires fold_demoted_arms all [True, True]")
                        if ib.get("supported_mass_arm0") not in (None, 0.0) or ib.get("supported_mass_arm1") not in (None, 0.0):
                            raise ValueError("Regime A requires supported_mass_arm0/1 == 0.0")
                        if bool(ib.get("crossover_fallback", False)) or bool(ib.get("degenerate_fallback", False)):
                            raise ValueError("Regime A requires crossover_fallback=False and degenerate_fallback=False")
                    elif regime_v in ("B", "C"):
                        if ib.get("stratified_ate_bound") is None or ib.get("stratified_ate_ci_bound") is None:
                            raise ValueError(f"Regime {regime_v} requires non-None stratified_ate_bound and stratified_ate_ci_bound")
                        zero_unsup_v = bool(
                            cm0 is not None and cm1 is not None and len(cm0) > 0 and all(cm0) and all(cm1)
                        )
                        if zero_unsup_v and not bool(ib.get("degenerate_fallback", False)):
                            raise ValueError("All-supported ctx masks on abstained Regime B/C require degenerate_fallback=True")
                        # Audit #2c P0-03C: Unconditionally require pre_fallback_* on bounded R9 Regimes B/C
                        # and enforce each state-specific evidence contract independently (never skip score,
                        # horizon/class, Tier-1, or targeting-weight reconstruction if a pre-fallback bound is missing!).
                        pf_ate = ib.get("pre_fallback_ate_bound")
                        pf_a0 = ib.get("pre_fallback_arm0_bound")
                        pf_a1 = ib.get("pre_fallback_arm1_bound")
                        t1_ub = ib.get("tier1_ub_ate_bound")
                        cb_flag = bool(ib.get("crossover_fallback", False))
                        db_flag = bool(ib.get("degenerate_fallback", False))
                        if cb_flag and t1_ub is None:
                            raise ValueError("crossover_fallback=True requires non-None tier1_ub_ate_bound")
                        if (not cb_flag) and t1_ub is not None:
                            raise ValueError("crossover_fallback=False requires tier1_ub_ate_bound=None")
                        pf_tuple = (pf_ate, pf_a0, pf_a1)
                        if is_r9_contract and abstained and outcome_type != "continuous":
                            if not all(x is not None for x in pf_tuple):
                                raise ValueError(
                                    f"Regime {regime_v} unconditionally requires pre_fallback_ate_bound, "
                                    "pre_fallback_arm0_bound, and pre_fallback_arm1_bound non-None"
                                )
                        elif any(x is not None for x in pf_tuple) and not all(x is not None for x in pf_tuple):
                            raise ValueError(
                                "pre_fallback_ate_bound, pre_fallback_arm0_bound, and pre_fallback_arm1_bound "
                                "must be all present or all None"
                            )
                        ub_bad_v = False
                        if t1_ub is not None:
                            if not isinstance(t1_ub, (list, tuple)) or len(t1_ub) != 2:
                                raise ValueError("tier1_ub_ate_bound must be a 2-element [lo, hi] bound")
                            l_ub_v, u_ub_v = float(t1_ub[0]), float(t1_ub[1])
                            if not (math.isfinite(l_ub_v) and math.isfinite(u_ub_v)):
                                raise ValueError("tier1_ub_ate_bound contains non-finite bound")
                            d_lo_ub = -h_ref * (1.0 + 1e-6)
                            d_hi_ub = h_ref * (1.0 + 1e-6)
                            if l_ub_v < d_lo_ub or l_ub_v > d_hi_ub or u_ub_v < d_lo_ub or u_ub_v > d_hi_ub:
                                raise ValueError(f"tier1_ub_ate_bound out of [-H, H]: [{l_ub_v}, {u_ub_v}]")
                            ub_bad_v = bool(u_ub_v <= l_ub_v + 1e-12 * h_ref)
                        l_r = u_r = l0_r = u0_r = l1_r = u1_r = None
                        if pf_ate is not None and pf_a0 is not None and pf_a1 is not None:
                            for p_lbl, p_val, p_is_ate in (
                                ("pre_fallback_ate_bound", pf_ate, True),
                                ("pre_fallback_arm0_bound", pf_a0, False),
                                ("pre_fallback_arm1_bound", pf_a1, False),
                            ):
                                if not isinstance(p_val, (list, tuple)) or len(p_val) != 2:
                                    raise ValueError(f"{p_lbl} must be a 2-element [lo, hi] bound")
                                pv0, pv1 = float(p_val[0]), float(p_val[1])
                                if not (math.isfinite(pv0) and math.isfinite(pv1)):
                                    raise ValueError(f"{p_lbl} contains non-finite bound")
                                d_lo = (-h_ref if p_is_ate else 0.0) - 1e-6 * h_ref
                                d_hi = h_ref * (1.0 + 1e-6)
                                if pv0 < d_lo or pv0 > d_hi or pv1 < d_lo or pv1 > d_hi:
                                    raise ValueError(f"{p_lbl} out of domain [{d_lo}, {d_hi}]: [{pv0}, {pv1}]")
                            l_r, u_r = float(pf_ate[0]), float(pf_ate[1])
                            l0_r, u0_r = float(pf_a0[0]), float(pf_a0[1])
                            l1_r, u1_r = float(pf_a1[0]), float(pf_a1[1])
                            raw_bad_v = bool((u_r <= l_r + 1e-12 * h_ref) or (u0_r < l0_r) or (u1_r < l1_r))
                            exp_cb = bool((regime_v == "C") and (not zero_unsup_v) and raw_bad_v)
                            if cb_flag != exp_cb:
                                raise ValueError(
                                    f"crossover_fallback={cb_flag} inconsistent with reconstructed trigger {exp_cb}"
                                )
                            exp_db = bool(
                                zero_unsup_v or (exp_cb and ub_bad_v) or ((regime_v == "B") and raw_bad_v)
                            )
                            if db_flag != exp_db:
                                raise ValueError(
                                    f"degenerate_fallback={db_flag} inconsistent with reconstructed trigger {exp_db}"
                                )
                            s_lo, s_hi = float(ib["stratified_ate_bound"][0]), float(ib["stratified_ate_bound"][1])
                            if (not cb_flag) and (not db_flag):
                                if abs(s_lo - l_r) > tol_12 or abs(s_hi - u_r) > tol_12:
                                    raise ValueError("No-fallback stratified_ate_bound != pre_fallback_ate_bound")
                            elif cb_flag and (not db_flag):
                                if abs(s_lo - float(t1_ub[0])) > tol_12 or abs(s_hi - float(t1_ub[1])) > tol_12:
                                    raise ValueError("Tier-1 fallback stratified_ate_bound != tier1_ub_ate_bound")
                        # Independent Regime B vs Regime C per-row horizon/class presence contract (Audit #2c P0-03C)
                        h_keys = (
                            "ctx_row_t_max_arm0",
                            "ctx_row_t_max_arm1",
                            "ctx_row_horizon_class_arm0",
                            "ctx_row_horizon_class_arm1",
                        )
                        if regime_v == "B" and any(ib.get(hk) is not None for hk in h_keys):
                            raise ValueError("Regime B requires ctx_row_t_max_arm* and ctx_row_horizon_class_arm* all None")
                        if regime_v == "C" and is_r9_contract and abstained and (not allow_saved_model_summary) and not all(ib.get(hk) is not None for hk in h_keys):
                            raise ValueError(
                                "Regime C unconditionally requires all 4 ctx_row_t_max/horizon_class vectors non-None"
                            )
                        if regime_v == "C" and allow_saved_model_summary and any(ib.get(hk) is not None for hk in h_keys) and not all(ib.get(hk) is not None for hk in h_keys):
                            raise ValueError(
                                "ctx_row_t_max/horizon_class vectors must be all present or all None"
                            )
                        # Primary pre-clamping score vector reconstruction (M1h P1-D09 / Audit #2b P0-06B / #2c P0-03C)
                        sc_keys = (
                            "ctx_arm0_score_lo",
                            "ctx_arm0_score_hi",
                            "ctx_arm1_score_lo",
                            "ctx_arm1_score_hi",
                        )
                        sc_present = [ib.get(k) is not None for k in sc_keys]
                        if is_r9_contract and abstained and regime_v in ("B", "C") and (not allow_saved_model_summary) and not all(sc_present):
                            raise ValueError(
                                f"Regime {regime_v} requires all 4 primary score vectors ctx_arm*_score_* non-None"
                            )
                        if any(sc_present) and not all(sc_present):
                            raise ValueError("ctx_arm*_score_* vectors must be all present or all None")
                        s0l = s0h = s1l = s1h = None
                        if all(sc_present):
                            s0l = np.asarray(ib["ctx_arm0_score_lo"], dtype=np.float64).reshape(-1)
                            s0h = np.asarray(ib["ctx_arm0_score_hi"], dtype=np.float64).reshape(-1)
                            s1l = np.asarray(ib["ctx_arm1_score_lo"], dtype=np.float64).reshape(-1)
                            s1h = np.asarray(ib["ctx_arm1_score_hi"], dtype=np.float64).reshape(-1)
                            if not (s0l.size == s0h.size == s1l.size == s1h.size and s0l.size > 0):
                                raise ValueError("ctx_arm*_score_* vectors must be equal-length non-empty")
                            if not (
                                np.all(np.isfinite(s0l))
                                and np.all(np.isfinite(s0h))
                                and np.all(np.isfinite(s1l))
                                and np.all(np.isfinite(s1h))
                            ):
                                raise ValueError("ctx_arm*_score_* vectors must be finite")
                            if n_ctx is not None and s0l.size != n_ctx:
                                raise ValueError("ctx_arm*_score_* length != n_ctx")
                            # M1i/M1j P1-D09: supported-row lo == hi equality!
                            if cm0 is not None and len(cm0) == s0l.size:
                                m0_b = np.asarray(cm0, dtype=bool)
                                if np.any(m0_b) and float(np.max(np.abs(s0l[m0_b] - s0h[m0_b]))) > tol_12:
                                    raise ValueError("Supported arm-0 rows must satisfy ctx_arm0_score_lo == ctx_arm0_score_hi")
                            if cm1 is not None and len(cm1) == s1l.size:
                                m1_b = np.asarray(cm1, dtype=bool)
                                if np.any(m1_b) and float(np.max(np.abs(s1l[m1_b] - s1h[m1_b]))) > tol_12:
                                    raise ValueError("Supported arm-1 rows must satisfy ctx_arm1_score_lo == ctx_arm1_score_hi")
                            # M1j P1-D09 / Audit #2b P0-06B: Regime B vs Regime C per-row horizon & Case U-B raw-data authentication
                            hc_arrs: dict[int, np.ndarray] = {}
                            if regime_v == "C":
                                if not all(ib.get(hk) is not None for hk in h_keys):
                                    raise ValueError(
                                        "Regime C unconditionally requires all 4 ctx_row_t_max/horizon_class vectors non-None"
                                    )
                                uniq_f_h = sorted(set(cfolds)) if cfolds is not None else []
                                f_to_idx = {fv: fi for fi, fv in enumerate(uniq_f_h)}
                                for arm_h, tk_h, ck_h, sl_h, sh_h, cm_h in (
                                    (0, "ctx_row_t_max_arm0", "ctx_row_horizon_class_arm0", s0l, s0h, cm0),
                                    (1, "ctx_row_t_max_arm1", "ctx_row_horizon_class_arm1", s1l, s1h, cm1),
                                ):
                                    tm_v = np.asarray(ib[tk_h], dtype=np.float64).reshape(-1)
                                    hc_v = np.asarray(ib[ck_h], dtype=np.int64).reshape(-1)
                                    if tm_v.size != s0l.size or hc_v.size != s0l.size:
                                        raise ValueError(f"{tk_h}/{ck_h} length mismatch with ctx_arm*_score_*")
                                    if not np.all(np.isfinite(tm_v)) or float(np.min(tm_v)) < -tol_12 or float(np.max(tm_v)) > h_ref + tol_12:
                                        raise ValueError(f"{tk_h} must be finite in [0, {h_ref}]")
                                    if not np.all((hc_v == 0) | (hc_v == 1) | (hc_v == 2)):
                                        raise ValueError(f"{ck_h} values must be in {{0, 1, 2}}")
                                    hc_arrs[arm_h] = hc_v
                                    if cm_h is not None and cfolds is not None and f_tr_metrics is not None:
                                        for i_r in range(s0l.size):
                                            sup_i = bool(cm_h[i_r])
                                            k_idx = f_to_idx[cfolds[i_r]]
                                            elig_i = bool(f_tr_metrics[k_idx][arm_h]["case_ua_eligible_tr"])
                                            t_i = float(tm_v[i_r])
                                            if sup_i or (elig_i and t_i >= h_ref):
                                                exp_c = 2
                                            elif (not elig_i) or t_i <= 0.0:
                                                exp_c = 0
                                            else:
                                                exp_c = 1
                                            if int(hc_v[i_r]) != exp_c:
                                                raise ValueError(
                                                    f"{ck_h}[{i_r}]={int(hc_v[i_r])} != expected {exp_c}"
                                                )
                                            if exp_c == 2 and abs(float(sl_h[i_r]) - float(sh_h[i_r])) > tol_12:
                                                raise ValueError(
                                                    f"Regime C class-2 row {i_r} arm {arm_h} must have score_lo == score_hi"
                                                )
                            if a_ctx is not None and y_lo_ctx is not None and y_hi_ctx is not None:
                                a_r = np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                                yl_r = np.asarray(y_lo_ctx, dtype=np.float64).reshape(-1)
                                yh_r = np.asarray(y_hi_ctx, dtype=np.float64).reshape(-1)
                                if a_r.size == s0l.size and yl_r.size == s0l.size and yh_r.size == s0l.size:
                                    for arm_u, sl_u, sh_u, cm_u in (
                                        (0, s0l, s0h, cm0),
                                        (1, s1l, s1h, cm1),
                                    ):
                                        if regime_v == "B" and cm_u is not None:
                                            ub_mask = ~np.asarray(cm_u, dtype=bool)
                                        elif regime_v == "C" and arm_u in hc_arrs:
                                            ub_mask = hc_arrs[arm_u] == 0
                                        else:
                                            ub_mask = np.zeros(s0l.size, dtype=bool)
                                        if np.any(ub_mask):
                                            exp_l = np.where(a_r[ub_mask] == arm_u, yl_r[ub_mask], 0.0)
                                            exp_h = np.where(a_r[ub_mask] == arm_u, yh_r[ub_mask], h_ref)
                                            if (
                                                float(np.max(np.abs(sl_u[ub_mask] - exp_l))) > tol_12
                                                or float(np.max(np.abs(sh_u[ub_mask] - exp_h))) > tol_12
                                            ):
                                                raise ValueError(
                                                    f"Regime {regime_v} Stage-0 Case U-B row scores mismatch raw context on arm {arm_u}"
                                                )
                            if l_r is not None and u_r is not None and l0_r is not None and u0_r is not None and l1_r is not None and u1_r is not None:
                                rec_a0l = float(np.clip(float(np.mean(s0l)), 0.0, h_ref))
                                rec_a0h = float(np.clip(float(np.mean(s0h)), 0.0, h_ref))
                                rec_a1l = float(np.clip(float(np.mean(s1l)), 0.0, h_ref))
                                rec_a1h = float(np.clip(float(np.mean(s1h)), 0.0, h_ref))
                                rec_atel = float(np.clip(float(np.mean(s1l - s0h)), -h_ref, h_ref))
                                rec_ateh = float(np.clip(float(np.mean(s1h - s0l)), -h_ref, h_ref))
                                if abs(rec_a0l - l0_r) > tol_12 or abs(rec_a0h - u0_r) > tol_12:
                                    raise ValueError("pre_fallback_arm0_bound != clip(mean(ctx_arm0_score_*))")
                                if abs(rec_a1l - l1_r) > tol_12 or abs(rec_a1h - u1_r) > tol_12:
                                    raise ValueError("pre_fallback_arm1_bound != clip(mean(ctx_arm1_score_*))")
                                if abs(rec_atel - l_r) > tol_12 or abs(rec_ateh - u_r) > tol_12:
                                    raise ValueError("pre_fallback_ate_bound != clip(mean(ctx_arm1 - ctx_arm0))")
                        t1_keys = (
                            "ctx_tier1_ub_arm0_score_lo",
                            "ctx_tier1_ub_arm0_score_hi",
                            "ctx_tier1_ub_arm1_score_lo",
                            "ctx_tier1_ub_arm1_score_hi",
                        )
                        t1_present = [ib.get(k) is not None for k in t1_keys]
                        if (not cb_flag) and any(t1_present):
                            raise ValueError("crossover_fallback=False requires ctx_tier1_ub_arm*_score_* all None")
                        if cb_flag and is_r9_contract and (not allow_saved_model_summary) and not all(t1_present):
                            raise ValueError("crossover_fallback=True requires all 4 ctx_tier1_ub_arm*_score_* non-None")
                        if cb_flag and any(t1_present) and not all(t1_present):
                            raise ValueError("ctx_tier1_ub_arm*_score_* vectors must be all present or all None")
                        u0l = u0h = u1l = u1h = None
                        if cb_flag and t1_ub is not None and all(t1_present):
                            u0l = np.asarray(ib["ctx_tier1_ub_arm0_score_lo"], dtype=np.float64).reshape(-1)
                            u0h = np.asarray(ib["ctx_tier1_ub_arm0_score_hi"], dtype=np.float64).reshape(-1)
                            u1l = np.asarray(ib["ctx_tier1_ub_arm1_score_lo"], dtype=np.float64).reshape(-1)
                            u1h = np.asarray(ib["ctx_tier1_ub_arm1_score_hi"], dtype=np.float64).reshape(-1)
                            if not (u0l.size == u0h.size == u1l.size == u1h.size and u0l.size > 0):
                                raise ValueError("ctx_tier1_ub_arm*_score_* vectors must be equal-length non-empty")
                            if not (
                                np.all(np.isfinite(u0l))
                                and np.all(np.isfinite(u0h))
                                and np.all(np.isfinite(u1l))
                                and np.all(np.isfinite(u1h))
                            ):
                                raise ValueError("ctx_tier1_ub_arm*_score_* vectors must be finite")
                            if n_ctx is not None and u0l.size != n_ctx:
                                raise ValueError("ctx_tier1_ub_arm*_score_* length != n_ctx")
                            # M1i P1-D09: Tier-1 supported-row preservation!
                            if s0l is not None and cm0 is not None and len(cm0) == u0l.size:
                                m0_b = np.asarray(cm0, dtype=bool)
                                if np.any(m0_b) and (
                                    float(np.max(np.abs(u0l[m0_b] - s0l[m0_b]))) > tol_12
                                    or float(np.max(np.abs(u0h[m0_b] - s0h[m0_b]))) > tol_12
                                ):
                                    raise ValueError("Tier-1 crossover scores must preserve supported arm-0 rows identically")
                            if s1l is not None and cm1 is not None and len(cm1) == u1l.size:
                                m1_b = np.asarray(cm1, dtype=bool)
                                if np.any(m1_b) and (
                                    float(np.max(np.abs(u1l[m1_b] - s1l[m1_b]))) > tol_12
                                    or float(np.max(np.abs(u1h[m1_b] - s1h[m1_b]))) > tol_12
                                ):
                                    raise ValueError("Tier-1 crossover scores must preserve supported arm-1 rows identically")
                            rec_ubl = float(np.clip(float(np.mean(u1l - u0h)), -h_ref, h_ref))
                            rec_ubh = float(np.clip(float(np.mean(u1h - u0l)), -h_ref, h_ref))
                            if abs(rec_ubl - float(t1_ub[0])) > tol_12 or abs(rec_ubh - float(t1_ub[1])) > tol_12:
                                raise ValueError("tier1_ub_ate_bound != clip(mean(ctx_tier1_ub_arm*))")
                            if a_ctx is not None and y_lo_ctx is not None and y_hi_ctx is not None:
                                a_r = np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                                yl_r = np.asarray(y_lo_ctx, dtype=np.float64).reshape(-1)
                                yh_r = np.asarray(y_hi_ctx, dtype=np.float64).reshape(-1)
                                if a_r.size == u0l.size and yl_r.size == u0l.size and yh_r.size == u0l.size:
                                    for arm_u, ul_u, uh_u, cm_u in ((0, u0l, u0h, cm0), (1, u1l, u1h, cm1)):
                                        if cm_u is not None:
                                            ub_m = ~np.asarray(cm_u, dtype=bool)
                                            if np.any(ub_m):
                                                exp_l = np.where(a_r[ub_m] == arm_u, yl_r[ub_m], 0.0)
                                                exp_h = np.where(a_r[ub_m] == arm_u, yh_r[ub_m], h_ref)
                                                if (
                                                    float(np.max(np.abs(ul_u[ub_m] - exp_l))) > tol_12
                                                    or float(np.max(np.abs(uh_u[ub_m] - exp_h))) > tol_12
                                                ):
                                                    raise ValueError(
                                                        f"Regime C Tier-1 Case U-B unsupported scores mismatch raw context on arm {arm_u}"
                                                    )
                        # M1i P1-D09 / Audit #2b P0-06B / #2c P0-03C: Targeting-weight validation & exact released-branch CI reconstruction!
                        tw0_raw = ib.get("ctx_targ_weights_arm0")
                        tw1_raw = ib.get("ctx_targ_weights_arm1")
                        if is_r9_contract and abstained and regime_v in ("B", "C") and (not allow_saved_model_summary) and (tw0_raw is None or tw1_raw is None):
                            raise ValueError(
                                f"Regime {regime_v} requires both ctx_targ_weights_arm0 and ctx_targ_weights_arm1 non-None"
                            )
                        if (tw0_raw is None) != (tw1_raw is None):
                            raise ValueError("ctx_targ_weights_arm0 and ctx_targ_weights_arm1 must both be present or both None")
                        if tw0_raw is not None and tw1_raw is not None:
                            tw0_a = np.asarray(tw0_raw, dtype=np.float64).reshape(-1)
                            tw1_a = np.asarray(tw1_raw, dtype=np.float64).reshape(-1)
                            if tw0_a.size != tw1_a.size or tw0_a.size == 0:
                                raise ValueError("ctx_targ_weights_arm0/1 must be non-empty equal-length vectors")
                            if n_ctx is not None and tw0_a.size != n_ctx:
                                raise ValueError("ctx_targ_weights_arm0/1 length != n_ctx")
                            if not (np.all(np.isfinite(tw0_a)) and np.all(np.isfinite(tw1_a))):
                                raise ValueError("ctx_targ_weights_arm0/1 must be finite")
                            if float(np.min(tw0_a)) < 0.0 or float(np.min(tw1_a)) < 0.0:
                                raise ValueError("ctx_targ_weights_arm0/1 must be nonnegative")
                            a_arr_v = None if a_ctx is None else np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                            if (not db_flag) and cm0 is not None and cm1 is not None and len(cm0) == tw0_a.size:
                                act_scores = (u0l, u0h, u1l, u1h) if (cb_flag and u0l is not None) else (s0l, s0h, s1l, s1h)
                                if act_scores[0] is not None:
                                    from .stratified_bounds import _sparse_boundary_valid_ci

                                    def _kish_neff(tw_v: np.ndarray, mask_l: Sequence[bool], arm_id: int) -> float:
                                        mb = np.asarray(mask_l, dtype=bool)
                                        if not np.any(mb):
                                            return float(max(tw_v.size, 1))
                                        sel = (mb & (a_arr_v == arm_id)) if (a_arr_v is not None and a_arr_v.size == tw_v.size) else (mb & (tw_v > 0.0))
                                        ws = tw_v[sel]
                                        s1 = float(np.sum(ws))
                                        s2 = float(np.sum(ws * ws))
                                        if ws.size == 0 or s1 <= 1e-12 or s2 <= 0.0:
                                            return 1.0
                                        return max(1.0, min(float(max(tw_v.size, 1)), (s1 * s1) / s2))

                                    ne0_v = _kish_neff(tw0_a, cm0, 0)
                                    ne1_v = _kish_neff(tw1_a, cm1, 1)
                                    ne_v = max(1.0, min(float(max(tw0_a.size, 1)), min(ne0_v, ne1_v)))
                                    z_lo_act = act_scores[2] - act_scores[1]
                                    z_hi_act = act_scores[3] - act_scores[0]
                                    exp_cl, exp_ch, exp_sl, exp_sh = _sparse_boundary_valid_ci(
                                        z_lo_act, z_hi_act, n_eff=ne_v, h_scale=h_ref, alpha=0.05
                                    )
                                    sc_b = ib.get("stratified_ate_ci_bound")
                                    id_b = ib.get("identified_set_ci_bound")
                                    if sc_b is not None and (
                                        abs(float(sc_b[0]) - exp_cl) > tol_9 or abs(float(sc_b[1]) - exp_ch) > tol_9
                                    ):
                                        raise ValueError(
                                            f"stratified_ate_ci_bound {sc_b} != reconstructed [{exp_cl}, {exp_ch}]"
                                        )
                                    if id_b is not None and (
                                        abs(float(id_b[0]) - exp_sl) > tol_9 or abs(float(id_b[1]) - exp_sh) > tol_9
                                    ):
                                        raise ValueError(
                                            f"identified_set_ci_bound {id_b} != reconstructed [{exp_sl}, {exp_sh}]"
                                        )
                        if db_flag:
                            s_lo, s_hi = float(ib["stratified_ate_bound"][0]), float(ib["stratified_ate_bound"][1])
                            sc_lo, sc_hi = float(ib["stratified_ate_ci_bound"][0]), float(ib["stratified_ate_ci_bound"][1])
                            if ib.get("manski_ate_bound") is not None:
                                m_lo, m_hi = float(ib["manski_ate_bound"][0]), float(ib["manski_ate_bound"][1])
                                matches_manski = abs(s_lo - m_lo) <= tol_9 and abs(s_hi - m_hi) <= tol_9
                                matches_full = abs(s_lo + h_ref) <= tol_9 and abs(s_hi - h_ref) <= tol_9
                                if not (matches_manski or matches_full):
                                    raise ValueError("degenerate_fallback=True requires stratified_ate_bound == manski_ate_bound (or [-H, +H])")
                            if ib.get("manski_ate_ci_bound") is not None:
                                mc_lo, mc_hi = float(ib["manski_ate_ci_bound"][0]), float(ib["manski_ate_ci_bound"][1])
                                matches_mci = abs(sc_lo - mc_lo) <= tol_9 and abs(sc_hi - mc_hi) <= tol_9
                                matches_fci = abs(sc_lo + h_ref) <= tol_9 and abs(sc_hi - h_ref) <= tol_9
                                if not (matches_mci or matches_fci):
                                    raise ValueError("degenerate_fallback=True requires stratified_ate_ci_bound == manski_ate_ci_bound (or [-H, +H])")
                        if cb_flag and (not db_flag):
                            if regime_v != "C":
                                raise ValueError("crossover_fallback=True without degenerate_fallback requires regime == 'C'")
                    if ib.get("stratified_ate_bound") is not None:
                        w_s = float(ib["stratified_ate_bound"][1]) - float(ib["stratified_ate_bound"][0])
                        if ib.get("bound_width_stratified") is not None:
                            if abs(float(ib["bound_width_stratified"]) - w_s) > tol_9:
                                raise ValueError("identification_bounds.bound_width_stratified inconsistent with stratified_ate_bound")
                        if ib.get("bound_width_ci") is not None and ib.get("stratified_ate_ci_bound") is not None:
                            w_ci = float(ib["stratified_ate_ci_bound"][1]) - float(ib["stratified_ate_ci_bound"][0])
                            if abs(float(ib["bound_width_ci"]) - w_ci) > tol_9:
                                raise ValueError("identification_bounds.bound_width_ci inconsistent with stratified_ate_ci_bound")
                        if (
                            ib.get("width_reduction_vs_manski") is not None
                            and ib.get("manski_ate_bound") is not None
                        ):
                            w_m = float(ib["manski_ate_bound"][1]) - float(ib["manski_ate_bound"][0])
                            exp_red = (w_m - w_s) / max(w_m, 1e-12) if w_m > 1e-12 * h_ref else 0.0
                            if abs(float(ib["width_reduction_vs_manski"]) - exp_red) > 1e-9:
                                raise ValueError("identification_bounds.width_reduction_vs_manski inconsistent with widths")
                    else:
                        # Regime A (stratified_ate_bound is None): dependent stratified fields MUST be None
                        if ib.get("stratified_ate_ci_bound") is not None:
                            raise ValueError("Regime A (stratified_ate_bound=None) requires stratified_ate_ci_bound=None")
                        if ib.get("bound_width_stratified") is not None:
                            raise ValueError("Regime A (stratified_ate_bound=None) requires bound_width_stratified=None")
                        if ib.get("width_reduction_vs_manski") is not None:
                            raise ValueError("Regime A (stratified_ate_bound=None) requires width_reduction_vs_manski=None")
                        if ib.get("bound_width_ci") is not None and ib.get("manski_ate_ci_bound") is not None:
                            w_mci = float(ib["manski_ate_ci_bound"][1]) - float(ib["manski_ate_ci_bound"][0])
                            if abs(float(ib["bound_width_ci"]) - w_mci) > tol_9:
                                raise ValueError("Regime A bound_width_ci inconsistent with manski_ate_ci_bound")
                    # Top-level duplicated fields must match identification_bounds when both are set
                    if self.extra.get("manski_ate_bound") is not None and ib.get("manski_ate_bound") is not None:
                        t_lo, t_hi = _check_pair(self.extra["manski_ate_bound"], "extra.manski_ate_bound", is_ate=True)
                        i_lo, i_hi = float(ib["manski_ate_bound"][0]), float(ib["manski_ate_bound"][1])
                        if abs(t_lo - i_lo) > tol_9 or abs(t_hi - i_hi) > tol_9:
                            raise ValueError("extra.manski_ate_bound inconsistent with identification_bounds.manski_ate_bound")
                    for k_dup in ("ate_bound_low", "ate_bound_high"):
                        if self.extra.get(k_dup) is not None and ib.get(k_dup) is not None:
                            if abs(float(self.extra[k_dup]) - float(ib[k_dup])) > tol_9:
                                raise ValueError(f"extra.{k_dup} inconsistent with identification_bounds.{k_dup}")
                    if is_r9_contract and abstained and regime_v in ("A", "B", "C"):
                        fm_ab = feas.get("metrics") if isinstance(feas, Mapping) else None
                        n0_ab = int(fm_ab["n0"]) if isinstance(fm_ab, Mapping) and fm_ab.get("n0") is not None else None
                        n1_ab = int(fm_ab["n1"]) if isinstance(fm_ab, Mapping) and fm_ab.get("n1") is not None else None
                        _validate_rmst_arm_bounds(
                            ib,
                            regime_v=regime_v,
                            outcome_type=outcome_type,
                            h_exact=h_ref,
                            h_lb=h_ref,
                            h_ub=h_ref,
                            h_scale=h_ref,
                            n0_m=n0_ab,
                            n1_m=n1_ab,
                        )
            q_sup = self.extra.get("query_structural_supported")
            if q_sup is not None:
                if not isinstance(q_sup, (list, tuple)) or len(q_sup) != n_q or not all(isinstance(v, bool) for v in q_sup):
                    raise ValueError(
                        f"extra.query_structural_supported must be a list of {n_q} bools"
                    )
                # Audit #2a P1-09: Verify structural-support consistency against raw positivity/followup masks
                if is_r9_contract and (not abstained) and n_q > 0:
                    q_pos_r = self.extra.get("query_positivity_supported")
                    q_fu_r = self.extra.get("followup_unsupported_query_mask")
                    exp_pos = [True] * n_q if q_pos_r is None else [bool(v) for v in q_pos_r]
                    exp_fu_ok = [True] * n_q if q_fu_r is None else [not bool(v) for v in q_fu_r]
                    if len(exp_pos) == n_q and len(exp_fu_ok) == n_q:
                        exp_q_sup = [bool(p and f) for p, f in zip(exp_pos, exp_fu_ok)]
                        if list(q_sup) != exp_q_sup:
                            raise ValueError(
                                "Released extra.query_structural_supported inconsistent with "
                                "query_positivity_supported & ~followup_unsupported_query_mask"
                            )
            # Capture-state shift query mask, alias, and stream-rate arithmetic checks (§2.5 item 1 / P1-09)
            css = self.extra.get("capture_state_shift")
            if isinstance(css, Mapping):
                for mk in ("unseen_modality_capture_query_mask", "unseen_joint_pattern_query_mask"):
                    mv = css.get(mk)
                    if mv is not None:
                        if not isinstance(mv, (list, tuple)) or len(mv) != n_q or not all(isinstance(v, bool) for v in mv):
                            raise ValueError(f"capture_state_shift.{mk} must be a list of {n_q} bools")
                if "unseen_modality_capture_query_mask" in self.extra and css.get("unseen_modality_capture_query_mask") is not None:
                    top_um = self.extra["unseen_modality_capture_query_mask"]
                    if not isinstance(top_um, (list, tuple)) or list(top_um) != list(css["unseen_modality_capture_query_mask"]):
                        raise ValueError(
                            "extra.unseen_modality_capture_query_mask alias inconsistent with "
                            "capture_state_shift.unseen_modality_capture_query_mask"
                        )
                if (
                    "any_unseen_query_capture_state" in css
                    and css.get("unseen_modality_capture_query_mask") is not None
                    and css.get("unseen_joint_pattern_query_mask") is not None
                ):
                    exp_any_u = bool(
                        any(css["unseen_modality_capture_query_mask"])
                        or any(css["unseen_joint_pattern_query_mask"])
                    )
                    if bool(css["any_unseen_query_capture_state"]) != exp_any_u:
                        raise ValueError(
                            f"capture_state_shift.any_unseen_query_capture_state={css['any_unseen_query_capture_state']} != {exp_any_u}"
                        )
                ps_css = css.get("per_stream")
                if isinstance(ps_css, Mapping):
                    for s_nm, s_rec in ps_css.items():
                        if not isinstance(s_rec, Mapping):
                            raise ValueError(f"capture_state_shift.per_stream[{s_nm!r}] must be mapping")
                        cr = float(s_rec["ctx_rate"])
                        qr = float(s_rec["q_rate"])
                        ash = float(s_rec["abs_shift"])
                        uq_c = s_rec["unseen_q_count"]
                        if not (math.isfinite(cr) and 0.0 - 1e-12 <= cr <= 1.0 + 1e-12):
                            raise ValueError(f"capture_state_shift.per_stream[{s_nm!r}].ctx_rate out of [0,1]: {cr}")
                        if not (math.isfinite(qr) and 0.0 - 1e-12 <= qr <= 1.0 + 1e-12):
                            raise ValueError(f"capture_state_shift.per_stream[{s_nm!r}].q_rate out of [0,1]: {qr}")
                        if not math.isfinite(ash) or abs(ash - abs(qr - cr)) > 1e-9:
                            raise ValueError(
                                f"capture_state_shift.per_stream[{s_nm!r}].abs_shift={ash} != |q_rate-ctx_rate|={abs(qr - cr)}"
                            )
                        if isinstance(uq_c, bool) or not isinstance(uq_c, int) or uq_c < 0 or uq_c > n_q:
                            raise ValueError(f"capture_state_shift.per_stream[{s_nm!r}].unseen_q_count invalid: {uq_c!r}")
            # Audit #2a P1-09 / Audit #2b P1-06B / Audit #2c P0-03C + P1-02C: Enforce strict semantic
            # domains, ESS/overlap upper bounds, arm-count authentication, ratio identities, and closed OOF schemas.
            if is_r9_contract:
                h_ref_sem = (
                    1.0
                    if outcome_type == "binary"
                    else (float(horizon) if (outcome_type == "rmst" and horizon is not None) else None)
                )
                _validate_r9_semantic_domains(
                    self.extra,
                    n_ctx=n_ctx,
                    a_ctx=a_ctx,
                    outcome_type=outcome_type,
                    h_ref=h_ref_sem,
                    strict_v3=True,
                    check_cross_field_rank=True,
                    allow_saved_model_summary=allow_saved_model_summary,
                )
            # Context-only exhaustive 3-state {S1, S2, S3} truth table (M1g P0-F01 / P1-D09)
            if isinstance(feas, Mapping):
                if "point_estimate_withheld" in self.extra:
                    if not isinstance(self.extra["point_estimate_withheld"], bool):
                        raise ValueError("extra.point_estimate_withheld must be bool")
                    if bool(self.extra["point_estimate_withheld"]) != bool(abstained):
                        raise ValueError("extra.point_estimate_withheld must equal extra.abstained")
                elif abstained:
                    raise ValueError("R9 abstained prediction requires point_estimate_withheld=True")
                ctx_m0 = self.extra.get("ctx_mu0_proj")
                ctx_m1 = self.extra.get("ctx_mu1_proj")
                ctx_cp = self.extra.get("ctx_cate_proj")
                ctx_cate_ptp: float | None = None
                ctx_mag: float = 0.0
                h_scale_ctx: float = 1.0
                if abstained:
                    if ctx_m0 is not None or ctx_m1 is not None or ctx_cp is not None:
                        raise ValueError("State S1 (abstained=True) requires ctx_mu0_proj, ctx_mu1_proj, ctx_cate_proj all None")
                    if self.extra.get("ctx_ate_coherence_err") is not None:
                        raise ValueError("State S1 (abstained=True) requires ctx_ate_coherence_err=None")
                else:
                    if not allow_saved_model_summary:
                        if ctx_m0 is None or ctx_m1 is None or ctx_cp is None:
                            raise ValueError("Released R9 prediction (S2/S3) requires non-None ctx_mu0_proj, ctx_mu1_proj, ctx_cate_proj")
                    elif any(v is not None for v in (ctx_m0, ctx_m1, ctx_cp)) and not all(v is not None for v in (ctx_m0, ctx_m1, ctx_cp)):
                        raise ValueError("ctx_mu0_proj, ctx_mu1_proj, and ctx_cate_proj must be all present or all None")
                    if self.extra.get("ctx_ate_coherence_err") is None:
                        raise ValueError("Released R9 prediction (S2/S3) requires non-None finite ctx_ate_coherence_err")
                    ctx_sub_a: np.ndarray | None = None
                    ctx_cate_a: np.ndarray | None = None
                    if ctx_m0 is not None and ctx_m1 is not None:
                        cm0_a = np.asarray(ctx_m0, dtype=np.float64).reshape(-1)
                        cm1_a = np.asarray(ctx_m1, dtype=np.float64).reshape(-1)
                        if cm0_a.shape != cm1_a.shape or cm0_a.size == 0:
                            raise ValueError("ctx_mu0_proj and ctx_mu1_proj must be non-empty equal-length arrays")
                        if n_ctx is not None and cm0_a.size != n_ctx:
                            raise ValueError(f"ctx_mu0_proj length {cm0_a.size} != n_ctx {n_ctx}")
                        if not (np.all(np.isfinite(cm0_a)) and np.all(np.isfinite(cm1_a))):
                            raise ValueError("ctx_mu0_proj and ctx_mu1_proj must be finite")
                        # Audit #2a P1-09: Enforce bounded context arm range [0, 1] / [0, H]
                        if outcome_type == "binary":
                            if float(cm0_a.min()) < -1e-6 or float(cm0_a.max()) > 1.0 + 1e-6:
                                raise ValueError(f"Binary ctx_mu0_proj out of [0, 1]: [{cm0_a.min()}, {cm0_a.max()}]")
                            if float(cm1_a.min()) < -1e-6 or float(cm1_a.max()) > 1.0 + 1e-6:
                                raise ValueError(f"Binary ctx_mu1_proj out of [0, 1]: [{cm1_a.min()}, {cm1_a.max()}]")
                        elif outcome_type == "rmst" and horizon is not None:
                            h_lim = float(horizon)
                            if float(cm0_a.min()) < -1e-6 * h_lim or float(cm0_a.max()) > h_lim * (1.0 + 1e-6):
                                raise ValueError(f"RMST ctx_mu0_proj out of [0, {h_lim}]")
                            if float(cm1_a.min()) < -1e-6 * h_lim or float(cm1_a.max()) > h_lim * (1.0 + 1e-6):
                                raise ValueError(f"RMST ctx_mu1_proj out of [0, {h_lim}]")
                        ctx_sub_a = cm1_a - cm0_a
                        ctx_cate_a = np.asarray(ctx_cp, dtype=np.float64).reshape(-1)
                        if ctx_cate_a.shape != cm0_a.shape or not np.all(np.isfinite(ctx_cate_a)):
                            raise ValueError("ctx_cate_proj must be finite and match ctx_mu0_proj shape")
                        ctx_cate_ptp = float(np.ptp(ctx_cate_a))
                        if ctx_outcome_scale is not None and math.isfinite(float(ctx_outcome_scale)) and float(ctx_outcome_scale) > 0.0:
                            h_scale_ctx = float(ctx_outcome_scale)
                        else:
                            h_scale_ctx = (
                                1.0
                                if outcome_type == "binary"
                                else (
                                    float(horizon)
                                    if (outcome_type == "rmst" and horizon is not None)
                                    else max(float(np.std(cm0_a)), float(np.std(cm1_a)), 1e-12)
                                )
                            )
                        ctx_mag = max(
                            float(np.max(np.abs(cm0_a))),
                            float(np.max(np.abs(cm1_a))),
                            h_scale_ctx,
                            1e-12,
                        )
                        # M1i P1-D09: Float64 arm-subtraction coherence separated strictly from centered opening!
                        if float(np.max(np.abs(ctx_sub_a - ctx_cate_a))) > 1e-12 * ctx_mag:
                            raise ValueError("Context arm subtraction (ctx_mu1_proj - ctx_mu0_proj) inconsistent with ctx_cate_proj")
                        coh_exp_c = float(abs(float(np.mean(ctx_cate_a)) - self.ate))
                        coh_exp_s = float(abs(float(np.mean(ctx_sub_a)) - self.ate))
                        if "ctx_ate_coherence_err" in self.extra and self.extra["ctx_ate_coherence_err"] is not None:
                            coh_f = float(self.extra["ctx_ate_coherence_err"])
                            if (not math.isfinite(coh_f)) or coh_f < 0.0:
                                raise ValueError(f"Released ctx_ate_coherence_err must be finite >= 0, got {coh_f}")
                            if abs(coh_f - coh_exp_c) > 1e-12 * ctx_mag or abs(coh_f - coh_exp_s) > 1e-12 * ctx_mag:
                                raise ValueError(
                                    f"ctx_ate_coherence_err={coh_f} inconsistent with mean(ctx_cate_proj)-ate={coh_exp_c}"
                                )
                    elif "ctx_ate_coherence_err" in self.extra and self.extra["ctx_ate_coherence_err"] is not None:
                        coh_f = float(self.extra["ctx_ate_coherence_err"])
                        if (not math.isfinite(coh_f)) or coh_f < 0.0:
                            raise ValueError(f"Released ctx_ate_coherence_err must be finite >= 0, got {coh_f}")
                if "ate_abstained" in feas and bool(feas["ate_abstained"]) != bool(abstained):
                    raise ValueError("feasibility.ate_abstained inconsistent with extra.abstained")
                if "ate_feasible" in feas and bool(feas["ate_feasible"]) == bool(abstained):
                    raise ValueError("feasibility.ate_feasible inconsistent with extra.abstained")
                if "cate_abstained" in self.extra and "cate_abstained" in feas:
                    if bool(self.extra["cate_abstained"]) != bool(feas["cate_abstained"]):
                        raise ValueError("extra.cate_abstained inconsistent with feasibility.cate_abstained")
                if "cate_abstention_reason" in self.extra and "cate_abstention_reason" in feas:
                    if self.extra["cate_abstention_reason"] != feas["cate_abstention_reason"]:
                        raise ValueError("extra.cate_abstention_reason inconsistent with feasibility.cate_abstention_reason")
                if "cate_feasible" in feas and (not bool(feas["cate_feasible"])):
                    if "cate_abstained" in self.extra and not bool(self.extra["cate_abstained"]):
                        raise ValueError("feasibility.cate_feasible=False requires extra.cate_abstained=True")
                sel_a = self.extra.get("selected_alpha")
                if sel_a is None:
                    raise ValueError("R9 prediction requires finite float selected_alpha in [0.0, 1.0]")
                if isinstance(sel_a, bool) or not isinstance(sel_a, (int, float, np.integer, np.floating)):
                    raise ValueError(f"selected_alpha must be float, got {type(sel_a).__name__}")
                sa_f = float(sel_a)
                if (not math.isfinite(sa_f)) or sa_f < 0.0 or sa_f > 1.0:
                    raise ValueError(f"selected_alpha must be finite in [0.0, 1.0], got {sel_a}")
                if abstained:
                    # State S1: ATE abstained
                    if "cate_abstained" in self.extra and not bool(self.extra["cate_abstained"]):
                        raise ValueError("State S1 (abstained=True) requires cate_abstained=True")
                    if "cate_abstention_reason" in self.extra and self.extra["cate_abstention_reason"] != "ate_abstained":
                        raise ValueError("State S1 (abstained=True) requires cate_abstention_reason == 'ate_abstained'")
                    if "ate_abstention_reasons" in feas and len(feas["ate_abstention_reasons"]) < 1:
                        raise ValueError("State S1 (abstained=True) requires >= 1 ate_abstention_reasons")
                    if abs(sa_f) > 1e-12:
                        raise ValueError(f"State S1 (abstained=True) requires selected_alpha == 0.0, got {sa_f}")
                else:
                    cate_ab = bool(self.extra.get("cate_abstained", False))
                    cate_rsn = self.extra.get("cate_abstention_reason")
                    q_h_sc = (
                        1.0
                        if outcome_type == "binary"
                        else (float(horizon) if (outcome_type == "rmst" and horizon is not None) else 1e-12)
                    )
                    q_arm_mag = max(
                        float(np.max(np.abs(self.mu0))) if self.mu0.size > 0 else 0.0,
                        float(np.max(np.abs(self.mu1))) if self.mu1.size > 0 else 0.0,
                        abs(float(self.ate)),
                        q_h_sc,
                        1e-12,
                    )
                    if cate_ab:
                        # State S2: ATE released, CATE closed (M1i P1-D09 exact constant ctx_cate_proj & pred.cate,
                        # float64-safe arm-subtraction coherence <= 1e-12 * arm_mag!)
                        if abs(sa_f) > 1e-12:
                            raise ValueError(f"State S2 (cate_abstained=True) requires selected_alpha == 0.0, got {sa_f}")
                        if not isinstance(cate_rsn, str) or not cate_rsn.strip():
                            raise ValueError("State S2 (cate_abstained=True) requires non-empty cate_abstention_reason")
                        if float(np.ptp(self.cate)) != 0.0 or not bool(np.all(self.cate == float(self.ate))):
                            raise ValueError("State S2 (cate_abstained=True) requires exact constant pred.cate == pred.ate")
                        if float(np.max(np.abs((self.mu1 - self.mu0) - self.cate))) > 1e-12 * q_arm_mag:
                            raise ValueError("State S2 (cate_abstained=True) query arm subtraction inconsistent with ate")
                        if ctx_cp is not None and ctx_cate_a is not None:
                            if float(np.ptp(ctx_cate_a)) != 0.0 or not bool(np.all(ctx_cate_a == float(self.ate))):
                                raise ValueError("State S2 (cate_abstained=True) requires exact constant ctx_cate_proj == ate")
                        if ctx_sub_a is not None:
                            if float(np.max(np.abs(ctx_sub_a - float(self.ate)))) > 1e-12 * ctx_mag:
                                raise ValueError("State S2 (cate_abstained=True) context arm subtraction inconsistent with ate")
                    else:
                        # State S3: ATE & CATE released / opened (M1i P0-F01 / P1-D09: translation-invariant
                        # centered-dispersion opening > 1e-7 * ctx_outcome_scale; unconstrained query ptp!)
                        if sa_f <= 0.0 or sa_f > 1.0:
                            raise ValueError(f"State S3 (cate_abstained=False) requires selected_alpha in (0.0, 1.0], got {sa_f}")
                        if cate_rsn is not None:
                            raise ValueError(f"State S3 (cate_abstained=False) requires cate_abstention_reason=None, got {cate_rsn!r}")
                        if float(np.max(np.abs((self.mu1 - self.mu0) - self.cate))) > 1e-12 * q_arm_mag:
                            raise ValueError("State S3 (cate_abstained=False) query arm subtraction inconsistent with pred.cate")
                        if ctx_cate_ptp is not None and ctx_cate_ptp <= 1e-7 * h_scale_ctx:
                            raise ValueError("State S3 (cate_abstained=False) requires non-flat context CATE (> 1e-7 * ctx_outcome_scale)")
                    oof_sel_v = self.extra.get("oof_selection")
                    if isinstance(oof_sel_v, Mapping) and "selected_alpha_pre_collapse" in oof_sel_v and "collapsed_to_s2" in oof_sel_v:
                        sel_a_oof = float(oof_sel_v["selected_alpha"])
                        pre_a = float(oof_sel_v["selected_alpha_pre_collapse"])
                        if not math.isfinite(sel_a_oof) or abs(sel_a_oof - sa_f) > 1e-12:
                            raise ValueError("oof_selection.selected_alpha inconsistent with extra.selected_alpha")
                        if (not math.isfinite(pre_a)) or pre_a < 0.0 or pre_a > 1.0:
                            raise ValueError(f"oof_selection.selected_alpha_pre_collapse must be finite in [0,1], got {pre_a}")
                        col_s2 = bool(oof_sel_v["collapsed_to_s2"])
                        if cate_ab:
                            if col_s2 != (pre_a > 0.0):
                                raise ValueError("State S2 oof_selection.collapsed_to_s2 != (selected_alpha_pre_collapse > 0)")
                        else:
                            if col_s2 or abs(pre_a - sa_f) > 1e-12:
                                raise ValueError("State S3 requires collapsed_to_s2=False and selected_alpha_pre_collapse == selected_alpha")
                emp_st = feas.get("empirical_support_status")
                if emp_st is not None:
                    if (emp_st == "supported_point_identified") != (not bool(abstained)):
                        raise ValueError(
                            f"feasibility.empirical_support_status={emp_st!r} inconsistent with abstained={abstained}"
                        )
        if self.propensity_q is not None:
            if self.propensity_q.shape != (n_q,) or not np.all(np.isfinite(self.propensity_q)):
                raise ValueError("propensity_q invalid shape or non-finite")

    def build_r9_digest_payload_v2(
        self,
        study_id: str,
        method_name: str,
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Build the exact 7-section harmonized typed payload for byte-level r9_pred_digest_v2 (M1i P1-D09)."""
        ex = self.extra if isinstance(self.extra, Mapping) else {}
        n_q = int(self.cate.size)

        def _req(mapping: Mapping[str, Any], key: str, default: Any) -> Any:
            if key in mapping:
                return mapping[key]
            if strict:
                raise ValueError(f"Missing required r9_pred_digest_v2 key: {key!r}")
            return default

        ab = bool(_req(ex, "abstained", False))
        feas_raw = ex.get("feasibility")
        if strict and not isinstance(feas_raw, Mapping):
            raise ValueError("Missing required r9_pred_digest_v2 section: 'feasibility'")
        feas = feas_raw if isinstance(feas_raw, Mapping) else {}

        ib_raw = ex.get("identification_bounds")
        if strict and ab and not isinstance(ib_raw, Mapping):
            raise ValueError("Missing required r9_pred_digest_v2 section: 'identification_bounds'")
        if strict and (not ab):
            if "identification_bounds" not in ex:
                raise ValueError("Missing required r9_pred_digest_v2 section: 'identification_bounds'")
            if ib_raw is not None and not isinstance(ib_raw, Mapping):
                raise ValueError("Released r9_pred_digest_v2 'identification_bounds' must be None or mapping")
        ib = ib_raw if isinstance(ib_raw, Mapping) else {}

        css_raw = ex.get("capture_state_shift")
        if strict and not isinstance(css_raw, Mapping):
            raise ValueError("Missing required r9_pred_digest_v2 section: 'capture_state_shift'")
        css = css_raw if isinstance(css_raw, Mapping) else {}

        def _strict_str_list(val: Any, label: str) -> list[str]:
            if not isinstance(val, (list, tuple)):
                raise ValueError(f"r9_pred_digest_v2 {label} expected list/tuple of str, got {type(val).__name__}")
            if not all(type(x) is str for x in val):
                raise ValueError(f"r9_pred_digest_v2 {label} must contain strictly str elements")
            return sorted(val)

        def _strict_opt_list(val: Any) -> list[Any] | None:
            if val is None:
                return None
            if not isinstance(val, (list, tuple)):
                raise ValueError(f"r9_pred_digest_v2 expected list/tuple or None, got {type(val).__name__}")
            return list(val)

        raw_warns = _req(ex, "warnings", [])
        raw_ate_rsns = _req(feas, "ate_abstention_reasons", [])
        raw_ate_warns = _req(feas, "ate_warnings", [])
        raw_cate_warns = _req(feas, "cate_warnings", [])
        q_sup_raw = _req(ex, "query_structural_supported", [not ab] * n_q)
        css_mod_raw = _req(css, "unseen_modality_capture_query_mask", [False] * n_q)
        css_jnt_raw = _req(css, "unseen_joint_pattern_query_mask", [False] * n_q)

        _default_per_stream = {
            s: {"ctx_rate": 0.0, "q_rate": 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
            for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
        }
        css_ps_raw = _req(css, "per_stream", _default_per_stream)

        _default_feas_metrics: dict[str, Any] = {
            "n_ctx": 0, "n0": 0, "n1": 0, "d_manual_varying": 0,
            "effective_rank": 0.0, "p_eff_over_n_min": 0.0, "wide_screen_reduced": False,
            "global_treat_p": None, "global_shared_conf_p": None,
            "ess_arm0": None, "ess_arm1": None, "ess_ratio_arm0": None, "ess_ratio_arm1": None,
            "ess_raw_loo1_arm0": None, "ess_raw_loo1_arm1": None,
            "ess_raw_loo1_ratio_arm0": None, "ess_raw_loo1_ratio_arm1": None,
            "ess_rmst_arm0": None, "ess_rmst_arm1": None,
            "max_weight_share_arm0": None, "max_weight_share_arm1": None,
            "n_eff_cate_overlap": None, "cate_mdes_oracle_1dof_lb": None,
            "cate_oof_dr_blp_slope": None, "cate_oof_dr_blp_se": None,
            "cate_oof_rob_blp_slope": None, "cate_oof_rob_blp_se": None,
        }
        feas_met_raw = _req(feas, "metrics", _default_feas_metrics)
        if isinstance(feas_met_raw, Mapping) and not strict:
            feas_met_payload = {k: feas_met_raw.get(k, dv) for k, dv in _default_feas_metrics.items()}
        else:
            feas_met_payload = feas_met_raw

        def _ib_req(key: str, default: Any) -> Any:
            if key in ib:
                return ib[key]
            if strict and isinstance(ib_raw, Mapping):
                raise ValueError(f"Missing required identification_bounds key: {key!r}")
            return default

        # Extract strictly canonical M1j/Audit-#2b oof_selection when present
        oof_raw = _req(ex, "oof_selection", None)
        if oof_raw is None:
            oof_payload = None
        elif isinstance(oof_raw, Mapping):
            if strict:
                extra_oof_keys = set(oof_raw.keys()) - _R9_OOF_ALLOWED_PARENT_KEYS
                if extra_oof_keys:
                    raise ValueError(f"Unexpected parent keys in oof_selection: {sorted(extra_oof_keys)}")
            as_raw = _req(oof_raw, "alpha_scores", {})
            if not isinstance(as_raw, Mapping):
                raise ValueError("r9_pred_digest_v2 oof_selection.alpha_scores must be mapping")
            as_payload: dict[str, Any] = {}
            _as_allowed_keys = {
                "mean_diff",
                "se_diff",
                "z_improv",
                "arms_ok",
                "accepted",
                "skip_reason",
                "orth_rloss_mean_diff",
                "orth_rloss_se_diff",
                "orth_rloss_z_improv",
                "orth_rloss_ok",
            }
            for ak, av in as_raw.items():
                if type(ak) is not str or not isinstance(av, Mapping):
                    raise ValueError("r9_pred_digest_v2 oof_selection.alpha_scores entries must be str -> mapping")
                if strict:
                    extra_ak = set(av.keys()) - _as_allowed_keys
                    if extra_ak:
                        raise ValueError(f"Unexpected keys in oof_selection.alpha_scores[{ak!r}]: {sorted(extra_ak)}")
                as_payload[ak] = {
                    "mean_diff": _req(av, "mean_diff", 0.0),
                    "se_diff": _req(av, "se_diff", None),
                    "z_improv": _req(av, "z_improv", 0.0),
                    "arms_ok": _req(av, "arms_ok", None),
                    "accepted": _req(av, "accepted", False),
                    "skip_reason": _req(av, "skip_reason", None),
                    "orth_rloss_mean_diff": _req(av, "orth_rloss_mean_diff", None),
                    "orth_rloss_se_diff": _req(av, "orth_rloss_se_diff", None),
                    "orth_rloss_z_improv": _req(av, "orth_rloss_z_improv", None),
                    "orth_rloss_ok": _req(av, "orth_rloss_ok", None),
                }
            sel_a_v = _req(oof_raw, "selected_alpha", 0.0)
            pre_a_v = (
                oof_raw["selected_alpha_pre_collapse"]
                if "selected_alpha_pre_collapse" in oof_raw
                else (_req(oof_raw, "selected_alpha_pre_collapse", sel_a_v) if strict else sel_a_v)
            )
            if strict:
                if not math.isfinite(float(sel_a_v)) or not math.isfinite(float(pre_a_v)):
                    raise ValueError("r9_pred_digest_v2 strict mode forbids NaN/inf selected_alpha(_pre_collapse)")
            oof_payload = {
                "z_margin": _req(oof_raw, "z_margin", 0.75),
                "require_orthogonal_rloss": _req(oof_raw, "require_orthogonal_rloss", True),
                "selected_alpha_pre_collapse": pre_a_v,
                "selected_alpha": sel_a_v,
                "collapsed_to_s2": (
                    oof_raw["collapsed_to_s2"]
                    if "collapsed_to_s2" in oof_raw
                    else (_req(oof_raw, "collapsed_to_s2", False) if strict else False)
                ),
                "alpha_scores": as_payload,
            }
        else:
            raise ValueError(f"r9_pred_digest_v2 oof_selection expected mapping or None, got {type(oof_raw).__name__}")

        # Extract strictly canonical M1j 13-key rmst_support_lrt_diag (R:2140-2454) when present
        lrt_raw = _req(ex, "rmst_support_lrt_diag", None)
        if lrt_raw is None:
            lrt_payload = None
        elif isinstance(lrt_raw, Mapping):
            _lrt_allowed_keys = {
                "active",
                "calibration_note",
                "n_arms",
                "n_streams",
                "streams",
                "q_grid",
                "checkpoints",
                "m_tot",
                "m_b1",
                "m_b2_lrt",
                "m_b2_comp",
                "n_hits",
                "best_observed",
            }
            if strict:
                extra_lrt = set(lrt_raw.keys()) - _lrt_allowed_keys
                if extra_lrt:
                    raise ValueError(f"Unexpected keys in rmst_support_lrt_diag: {sorted(extra_lrt)}")
            lrt_payload = {
                "active": _req(lrt_raw, "active", False),
                "calibration_note": _req(lrt_raw, "calibration_note", ""),
                "n_arms": _req(lrt_raw, "n_arms", 2),
                "n_streams": _req(lrt_raw, "n_streams", 4),
                "streams": _req(lrt_raw, "streams", None),
                "q_grid": _req(lrt_raw, "q_grid", []),
                "checkpoints": _req(lrt_raw, "checkpoints", []),
                "m_tot": _req(lrt_raw, "m_tot", 0),
                "m_b1": _req(lrt_raw, "m_b1", 0),
                "m_b2_lrt": _req(lrt_raw, "m_b2_lrt", 0),
                "m_b2_comp": _req(lrt_raw, "m_b2_comp", 0),
                "n_hits": _req(lrt_raw, "n_hits", 0),
                "best_observed": _req(lrt_raw, "best_observed", None),
            }
        else:
            raise ValueError(f"r9_pred_digest_v2 rmst_support_lrt_diag expected mapping or None, got {type(lrt_raw).__name__}")
        if strict:
            _validate_r9_semantic_domains(ex, n_ctx=None, strict_v3=False)

        if "balance_max_smd" in ex:
            bal_smd_raw = ex["balance_max_smd"]
        elif strict:
            bal_smd_raw = _req(ex, "balance_max_smd", None)
        else:
            raw_smd_fb = ex.get("balance_max_smd_all")
            bal_smd_raw = (
                float(raw_smd_fb)
                if isinstance(raw_smd_fb, (int, float, np.integer, np.floating))
                and not isinstance(raw_smd_fb, (bool, np.bool_))
                and math.isfinite(float(raw_smd_fb))
                else None
            )

        _default_mil_summary = {
            "prop_mil_weight": None, "prop_stack_eligible": False,
            "arm0_mil_weight": None, "arm0_stack_eligible": False,
            "arm1_mil_weight": None, "arm1_stack_eligible": False,
            "cate_mil_weight": None, "cate_stack_eligible": False,
        }
        mil_ws_raw = _req(ex, "mil_weight_summary", _default_mil_summary)

        return {
            "schema_version": "r9_pred_digest_v2",
            "core": {
                "method_name": method_name,
                "study_id": study_id,
                "mu0": self.mu0,
                "mu1": self.mu1,
                "cate": self.cate,
                "propensity_q": self.propensity_q,
                "ate": self.ate,
                "ate_se": self.ate_se,
                "ate_ci_low": self.ate_ci_low,
                "ate_ci_high": self.ate_ci_high,
            },
            "extra_top": {
                "abstained": _req(ex, "abstained", False),
                "point_estimate_withheld": _req(ex, "point_estimate_withheld", ab),
                "abstention_reason": _req(ex, "abstention_reason", None),
                "cate_abstained": _req(ex, "cate_abstained", ab),
                "cate_abstention_reason": _req(ex, "cate_abstention_reason", "ate_abstained" if ab else None),
                "selected_alpha": _req(ex, "selected_alpha", 0.0),
                "ctx_mu0_proj": _req(ex, "ctx_mu0_proj", None),
                "ctx_mu1_proj": _req(ex, "ctx_mu1_proj", None),
                "ctx_cate_proj": _req(ex, "ctx_cate_proj", None),
                "ctx_ate_coherence_err": _req(ex, "ctx_ate_coherence_err", None),
                "query_structural_supported": q_sup_raw,
                "warnings": _strict_str_list(raw_warns, "warnings"),
                "ate_bound_low_alias": ex.get("ate_bound_low"),
                "ate_bound_high_alias": ex.get("ate_bound_high"),
                "manski_ate_bound_alias": _strict_opt_list(ex.get("manski_ate_bound")),
            },
            "diagnostics": {
                "oof_selection": oof_payload,
                "prop_weights": _req(ex, "prop_weights", None),
                "outcome_arm0_weights": _req(ex, "outcome_arm0_weights", None),
                "outcome_arm1_weights": _req(ex, "outcome_arm1_weights", None),
                "cate_weights": _req(ex, "cate_weights", None),
                "riesz_weights_arm0": _req(ex, "riesz_weights_arm0", None),
                "riesz_weights_arm1": _req(ex, "riesz_weights_arm1", None),
                "neural_text_active": _req(ex, "neural_text_active", False),
                "neural_numeric_active": _req(ex, "neural_numeric_active", False),
                "n_text_num_neural_cols_mean": _req(ex, "n_text_num_neural_cols_mean", 0.0),
                "sentence_nystrom_active": _req(ex, "sentence_nystrom_active", False),
                "balance_max_smd": bal_smd_raw,
                "propensity_clip_rate": _req(ex, "propensity_clip_rate", None),
                "riesz_ess_arm0": _req(ex, "riesz_ess_arm0", None),
                "riesz_ess_arm1": _req(ex, "riesz_ess_arm1", None),
                "riesz_balance_residual_arm0": _req(ex, "riesz_balance_residual_arm0", None),
                "riesz_balance_residual_arm1": _req(ex, "riesz_balance_residual_arm1", None),
                "riesz_sum_inv_median_dev": _req(ex, "riesz_sum_inv_median_dev", None),
                "riesz_sum_inv_max_dev": _req(ex, "riesz_sum_inv_max_dev", None),
                "nu_ipw": _req(ex, "nu_ipw", None),
                "ess_ate_harmonic_diag": _req(ex, "ess_ate_harmonic_diag", None),
                "query_positivity_supported": _req(ex, "query_positivity_supported", None),
                "followup_unsupported_query_mask": _req(ex, "followup_unsupported_query_mask", None),
                "rmst_support_lrt_diag": lrt_payload,
                "unassessed_small_cell_warning": _req(ex, "unassessed_small_cell_warning", None),
                "neural_mil_active": _req(ex, "neural_mil_active", False),
                "neural_mil_requested_mode": _req(ex, "neural_mil_requested_mode", None),
                "neural_mil_mode": _req(ex, "neural_mil_mode", None),
                "neural_mil_integration_mode": _req(ex, "neural_mil_integration_mode", None),
                "neural_mil_inner_folds": _req(ex, "neural_mil_inner_folds", None),
                "neural_mil_sl_active_folds": _req(ex, "neural_mil_sl_active_folds", None),
                "neural_mil_effective_unfreeze_layers": _req(ex, "neural_mil_effective_unfreeze_layers", None),
                "neural_mil_n_features": _req(ex, "neural_mil_n_features", None),
                "neural_mil_dina_accepted_folds": _req(ex, "neural_mil_dina_accepted_folds", None),
                "neural_mil_dina_accepted_fits": _req(ex, "neural_mil_dina_accepted_fits", None),
                "neural_mil_dina_total_fits": _req(ex, "neural_mil_dina_total_fits", None),
                "neural_mil_weights_sha256": _req(ex, "neural_mil_weights_sha256", None),
                "neural_mil_tokenizer_sha256": _req(ex, "neural_mil_tokenizer_sha256", None),
                "mil_weight_summary": mil_ws_raw,
                "n_num_km_clusters_mean": _req(ex, "n_num_km_clusters_mean", None),
                "num_km_anisotropy_centering_applied": _req(ex, "num_km_anisotropy_centering_applied", None),
                "num_km_eff_sim_threshold": _req(ex, "num_km_eff_sim_threshold", None),
                "num_km_eff_seed_stop_sim": _req(ex, "num_km_eff_seed_stop_sim", None),
                "num_km_eff_merge_sim": _req(ex, "num_km_eff_merge_sim", None),
            },
            "feasibility": {
                "empirical_support_status": _req(
                    feas,
                    "empirical_support_status",
                    "operational_infeasible" if ab else "supported_point_identified",
                ),
                "ate_feasible": _req(feas, "ate_feasible", not ab),
                "ate_abstained": _req(feas, "ate_abstained", ab),
                "ate_abstention_reasons": _strict_str_list(raw_ate_rsns, "ate_abstention_reasons"),
                "ate_warnings": _strict_str_list(raw_ate_warns, "ate_warnings"),
                "cate_feasible": _req(feas, "cate_feasible", not ab),
                "cate_abstained": _req(feas, "cate_abstained", ab),
                "cate_abstention_reason": _req(
                    feas, "cate_abstention_reason", "ate_abstained" if ab else None
                ),
                "cate_warnings": _strict_str_list(raw_cate_warns, "cate_warnings"),
                "metrics": feas_met_payload,
            },
            "identification_bounds": {
                "regime": _ib_req("regime", None),
                "n_folds_effective": _ib_req("n_folds_effective", None),
                "fold_split_seed_effective": _ib_req("fold_split_seed_effective", None),
                "manski_ate_bound": _strict_opt_list(_ib_req("manski_ate_bound", None)),
                "manski_ate_ci_bound": _strict_opt_list(_ib_req("manski_ate_ci_bound", None)),
                "stratified_ate_bound": _strict_opt_list(_ib_req("stratified_ate_bound", None)),
                "stratified_ate_ci_bound": _strict_opt_list(_ib_req("stratified_ate_ci_bound", None)),
                "identified_set_ci_bound": _strict_opt_list(_ib_req("identified_set_ci_bound", None)),
                "ate_bound_low": _ib_req("ate_bound_low", None),
                "ate_bound_high": _ib_req("ate_bound_high", None),
                "bound_width_manski": _ib_req("bound_width_manski", None),
                "bound_width_stratified": _ib_req("bound_width_stratified", None),
                "bound_width_ci": _ib_req("bound_width_ci", None),
                "width_reduction_vs_manski": _ib_req("width_reduction_vs_manski", None),
                "pre_fallback_ate_bound": _strict_opt_list(_ib_req("pre_fallback_ate_bound", None)),
                "pre_fallback_arm0_bound": _strict_opt_list(_ib_req("pre_fallback_arm0_bound", None)),
                "pre_fallback_arm1_bound": _strict_opt_list(_ib_req("pre_fallback_arm1_bound", None)),
                "tier1_ub_ate_bound": _strict_opt_list(_ib_req("tier1_ub_ate_bound", None)),
                "ctx_arm0_score_lo": _ib_req("ctx_arm0_score_lo", None),
                "ctx_arm0_score_hi": _ib_req("ctx_arm0_score_hi", None),
                "ctx_arm1_score_lo": _ib_req("ctx_arm1_score_lo", None),
                "ctx_arm1_score_hi": _ib_req("ctx_arm1_score_hi", None),
                "ctx_tier1_ub_arm0_score_lo": _ib_req("ctx_tier1_ub_arm0_score_lo", None),
                "ctx_tier1_ub_arm0_score_hi": _ib_req("ctx_tier1_ub_arm0_score_hi", None),
                "ctx_tier1_ub_arm1_score_lo": _ib_req("ctx_tier1_ub_arm1_score_lo", None),
                "ctx_tier1_ub_arm1_score_hi": _ib_req("ctx_tier1_ub_arm1_score_hi", None),
                "ctx_targ_weights_arm0": _ib_req("ctx_targ_weights_arm0", None),
                "ctx_targ_weights_arm1": _ib_req("ctx_targ_weights_arm1", None),
                "ctx_row_t_max_arm0": _ib_req("ctx_row_t_max_arm0", None),
                "ctx_row_t_max_arm1": _ib_req("ctx_row_t_max_arm1", None),
                "ctx_row_horizon_class_arm0": _ib_req("ctx_row_horizon_class_arm0", None),
                "ctx_row_horizon_class_arm1": _ib_req("ctx_row_horizon_class_arm1", None),
                "supported_mass_arm0": _ib_req("supported_mass_arm0", 0.0 if ab else 1.0),
                "supported_mass_arm1": _ib_req("supported_mass_arm1", 0.0 if ab else 1.0),
                "ctx_supported_mask_arm0": _ib_req("ctx_supported_mask_arm0", None),
                "ctx_supported_mask_arm1": _ib_req("ctx_supported_mask_arm1", None),
                "ctx_fold_ids": _ib_req("ctx_fold_ids", None),
                "fold_arm_supported_counts": _ib_req("fold_arm_supported_counts", None),
                "fold_demoted_arms": _ib_req("fold_demoted_arms", None),
                "fold_arm_tr_support_metrics": _project_tr_metrics_v2(_ib_req("fold_arm_tr_support_metrics", None)),
                "crossover_fallback": _ib_req("crossover_fallback", False),
                "degenerate_fallback": _ib_req("degenerate_fallback", False),
                "stratified_assumptions": _ib_req("stratified_assumptions", None),
                "overlap_ate_estimate": _ib_req("overlap_ate_estimate", None),
                "overlap_ate_se": _ib_req("overlap_ate_se", None),
                "overlap_population_mass": _ib_req("overlap_population_mass", None),
            },
            "capture_state_shift": {
                "per_stream": css_ps_raw,
                "unseen_modality_capture_query_mask": css_mod_raw,
                "unseen_joint_pattern_query_mask": css_jnt_raw,
                "any_unseen_query_capture_state": _req(css, "any_unseen_query_capture_state", False),
                "cohort_shift_warning": _req(css, "cohort_shift_warning", False),
            },
        }

    def build_r9_digest_payload_v3(
        self,
        study_id: str,
        method_name: str,
        *,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Build the explicit versioned 7-section r9_pred_digest_v3 payload (Audit #2b P1-04B & P1-06B).

        Extends frozen r9_pred_digest_v2 strictly with:
          - oof_selection.krogh_vedelsby_bag_amb_unit (F|N),
          - fold_arm_tr_support_metrics[*][*].{has_censoring_tr (B|N), n_at_risk_h_tr (I|N)}.
        """
        pl = self.build_r9_digest_payload_v2(study_id, method_name, strict=strict)
        ex = self.extra if isinstance(self.extra, Mapping) else {}
        if strict:
            _validate_r9_semantic_domains(ex, n_ctx=None, strict_v3=True)
        pl["schema_version"] = "r9_pred_digest_v3"

        oof_pl = pl["diagnostics"]["oof_selection"]
        if oof_pl is not None:
            oof_raw = ex.get("oof_selection")
            bag_amb_v = None
            if isinstance(oof_raw, Mapping) and "krogh_vedelsby_bag_amb_unit" in oof_raw:
                bag_amb_v = oof_raw["krogh_vedelsby_bag_amb_unit"]
            oof_pl["krogh_vedelsby_bag_amb_unit"] = bag_amb_v

        ib_raw = ex.get("identification_bounds")
        raw_tr_m = ib_raw.get("fold_arm_tr_support_metrics") if isinstance(ib_raw, Mapping) else None
        if raw_tr_m is not None:
            pl["identification_bounds"]["fold_arm_tr_support_metrics"] = _normalize_tr_metrics_v3(raw_tr_m)
        else:
            pl["identification_bounds"]["fold_arm_tr_support_metrics"] = None
        for k_arm_b in ("rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound"):
            raw_ab = ib_raw.get(k_arm_b) if isinstance(ib_raw, Mapping) else None
            if raw_ab is not None and not isinstance(raw_ab, (list, tuple)):
                raise ValueError(
                    f"r9_pred_digest_v3 {k_arm_b} expected list/tuple or None, got {type(raw_ab).__name__}"
                )
            pl["identification_bounds"][k_arm_b] = None if raw_ab is None else list(raw_ab)
        return pl

    def digest(
        self,
        study_id: str,
        method_name: str,
        *,
        version: str | None = None,
        strict: bool = False,
    ) -> str:
        """Deterministic SHA-256 over frozen predictions (legacy v1, frozen v2, and versioned r9_pred_digest_v3)."""
        if version not in (None, "v1", "v2", "v3"):
            raise ValueError(f"Unsupported prediction digest version: {version!r} (expected None, 'v1', 'v2', or 'v3')")
        is_r9 = bool(
            isinstance(self.extra, Mapping)
            and any(
                rk in self.extra
                for rk in (
                    "feasibility",
                    "query_structural_supported",
                    "cate_abstained",
                    "capture_state_shift",
                    "ctx_ate_coherence_err",
                    "ctx_mu0_proj",
                )
            )
        )
        eff_ver = version if version is not None else ("v3" if is_r9 else "v1")

        if eff_ver == "v1":
            h = hashlib.sha256()
            h.update(f"{method_name}\x00{study_id}\x00".encode())
            for name in ("mu0", "mu1", "cate", "propensity_q"):
                arr = getattr(self, name)
                h.update(name.encode())
                if arr is None:
                    h.update(b"\x00none")
                else:
                    h.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
            for name in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
                h.update(f"{name}={getattr(self, name):.17g}|".encode())
            if isinstance(self.extra, Mapping):
                ab = bool(self.extra.get("abstained", False))
                wh = bool(self.extra.get("point_estimate_withheld", False))
                rs = self.extra.get("abstention_reason")
                h.update(f"ab={int(ab)}|wh={int(wh)}|reason={rs}|".encode())
                ib = self.extra.get("identification_bounds")
                if isinstance(ib, Mapping) and ib:
                    import json as _json

                    h.update(_json.dumps(ib, sort_keys=True, default=str).encode())
            return h.hexdigest()

        if eff_ver == "v2":
            payload_v2 = self.build_r9_digest_payload_v2(study_id, method_name, strict=strict)
            return hashlib.sha256(encode_r9_digest_payload_v2(payload_v2)).hexdigest()

        payload_v3 = self.build_r9_digest_payload_v3(study_id, method_name, strict=strict)
        return hashlib.sha256(encode_r9_digest_payload_v3(payload_v3)).hexdigest()


def _r9_enc_bool(v: Any) -> bytes:
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError(f"r9_pred_digest_v2 expected bool, got {type(v).__name__}")
    return b"B\x01" if bool(v) else b"B\x00"


def _r9_enc_int(v: Any) -> bytes:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"r9_pred_digest_v2 expected int (not bool), got {type(v).__name__}")
    iv = int(v)
    if iv < -(1 << 63) or iv > (1 << 63) - 1:
        raise ValueError(f"r9_pred_digest_v2 int out of signed int64 range: {iv}")
    return b"I" + struct.pack("<q", iv)


def _r9_enc_float(v: Any) -> bytes:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (float, np.floating)):
        raise ValueError(f"r9_pred_digest_v2 expected strictly float (no bool/int), got {type(v).__name__}")
    fv = float(v)
    if math.isinf(fv):
        raise ValueError(f"r9_pred_digest_v2 forbids +/-inf: {fv}")
    if math.isnan(fv):
        return b"F\x01" + (b"\x00" * 8)
    return b"F\x00" + struct.pack("<d", 0.0 if fv == 0.0 else fv)


def _r9_enc_str(v: Any) -> bytes:
    if type(v) is not str:
        raise ValueError(f"r9_pred_digest_v2 expected str, got {type(v).__name__}")
    b = v.encode("utf-8")
    return b"S" + struct.pack("<Q", len(b)) + b


def _r9_enc_array(v: Any) -> bytes:
    if isinstance(v, np.ndarray):
        if v.dtype.kind != "f":
            raise ValueError(f"r9_pred_digest_v2 ndarray must have real float dtype, got {v.dtype}")
        a = np.ascontiguousarray(v, dtype="<f8").copy()
    elif isinstance(v, (list, tuple)):
        if not all(isinstance(x, (float, np.floating)) and not isinstance(x, (bool, np.bool_)) for x in v):
            raise ValueError("r9_pred_digest_v2 array list must contain strictly float elements (no bool/int/str)")
        a = np.ascontiguousarray(np.array(v, dtype="<f8"), dtype="<f8")
    else:
        raise ValueError(f"r9_pred_digest_v2 expected float ndarray or list[float], got {type(v).__name__}")
    if np.isinf(a).any():
        raise ValueError("r9_pred_digest_v2 forbids +/-inf in float64 array")
    a[a == 0.0] = 0.0
    if np.isnan(a).any():
        u64 = a.view("<u8")
        u64[np.isnan(a)] = np.uint64(0x7FF8000000000000)
    hdr = b"A" + struct.pack("<Q", a.ndim) + b"".join(struct.pack("<Q", int(d)) for d in a.shape)
    return hdr + a.tobytes()


def _r9_enc_str_float_map(v: Any) -> bytes:
    if not isinstance(v, Mapping):
        raise ValueError(f"r9_pred_digest_v2 expected str->float mapping, got {type(v).__name__}")
    if not all(type(k) is str for k in v.keys()):
        raise ValueError("r9_pred_digest_v2 str->float mapping keys must be str")
    ks = sorted(v.keys())
    return b"M" + struct.pack("<Q", len(ks)) + b"".join(_r9_enc_str(k) + _r9_enc_float(v[k]) for k in ks)


def _r9_enc_mask(v: Any) -> bytes:
    if isinstance(v, np.ndarray):
        if v.ndim != 1 or v.dtype.kind != "b":
            raise ValueError("r9_pred_digest_v2 bool mask ndarray must be 1D bool")
        seq = v.tolist()
    elif isinstance(v, (list, tuple)):
        seq = list(v)
    else:
        raise ValueError(f"r9_pred_digest_v2 expected bool mask sequence, got {type(v).__name__}")
    if not all(isinstance(x, (bool, np.bool_)) for x in seq):
        raise ValueError("r9_pred_digest_v2 bool mask must contain strictly bool elements (no int)")
    bits = np.packbits(np.asarray(seq, dtype=np.uint8), bitorder="big").tobytes()
    return b"K" + struct.pack("<Q", len(seq)) + bits


def _r9_opt(fn):
    def _wrapped(v: Any) -> bytes:
        return b"N" if v is None else fn(v)
    return _wrapped


def _r9_list(elem_fn):
    def _wrapped(v: Any) -> bytes:
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"r9_pred_digest_v2 expected list/tuple, got {type(v).__name__}")
        return b"L" + struct.pack("<Q", len(v)) + b"".join(elem_fn(x) for x in v)
    return _wrapped


def _r9_map(spec: Mapping[str, Any]):
    req_keys = sorted(spec.keys())

    def _wrapped(v: Any) -> bytes:
        if not isinstance(v, Mapping):
            raise ValueError(f"r9_pred_digest_v2 expected mapping, got {type(v).__name__}")
        got_keys = set(v.keys())
        exp_keys = set(req_keys)
        if got_keys != exp_keys:
            missing = sorted(exp_keys - got_keys)
            extra = sorted(got_keys - exp_keys)
            raise ValueError(f"r9_pred_digest_v2 map key mismatch: missing={missing}, extra={extra}")
        return (
            b"M"
            + struct.pack("<Q", len(req_keys))
            + b"".join(_r9_enc_str(k) + spec[k](v[k]) for k in req_keys)
        )
    return _wrapped


def _r9_enc_scalar_union(v: Any) -> bytes:
    """Strict pre-normalization encoder for scalar union B|I|F|S|N."""
    if v is None:
        return b"N"
    if isinstance(v, (bool, np.bool_)):
        return _r9_enc_bool(v)
    if isinstance(v, (int, np.integer)):
        return _r9_enc_int(v)
    if isinstance(v, (float, np.floating)):
        return _r9_enc_float(v)
    if type(v) is str:
        return _r9_enc_str(v)
    raise ValueError(f"r9_pred_digest_v2 expected scalar B|I|F|S|N, got {type(v).__name__}")


def _r9_enc_str_scalar_map(v: Any) -> bytes:
    if not isinstance(v, Mapping):
        raise ValueError(f"r9_pred_digest_v2 expected str->scalar mapping, got {type(v).__name__}")
    if not all(type(k) is str for k in v.keys()):
        raise ValueError("r9_pred_digest_v2 str->scalar mapping keys must be str")
    ks = sorted(v.keys())
    return b"M" + struct.pack("<Q", len(ks)) + b"".join(_r9_enc_str(k) + _r9_enc_scalar_union(v[k]) for k in ks)


def _r9_str_map(val_fn):
    def _wrapped(v: Any) -> bytes:
        if not isinstance(v, Mapping):
            raise ValueError(f"r9_pred_digest_v2 expected str->val mapping, got {type(v).__name__}")
        if not all(type(k) is str for k in v.keys()):
            raise ValueError("r9_pred_digest_v2 mapping keys must be str")
        ks = sorted(v.keys())
        return b"M" + struct.pack("<Q", len(ks)) + b"".join(_r9_enc_str(k) + val_fn(v[k]) for k in ks)
    return _wrapped


_R9_TR_METRICS_ENCODER = _r9_map(
    {
        "n_sup_tr": _r9_enc_int,
        "ess_rb_tr": _r9_enc_float,
        "f_ext_tr": _r9_enc_float,
        "km_g_h_tr": _r9_opt(_r9_enc_float),
        "has_residual_wall_tr": _r9_enc_bool,
        "global_arm_failed_tr": _r9_enc_bool,
        "n_unsup_arm_tr": _r9_enc_int,
        "ess_unsup_tr": _r9_opt(_r9_enc_float),
        "t_pool_tr": _r9_opt(_r9_enc_float),
        "min_elig_t_raw_tr": _r9_opt(_r9_enc_float),
        "t_fb_tr": _r9_opt(_r9_enc_float),
        "min_t_max_tr": _r9_opt(_r9_enc_float),
        "all_full_demoted_tr": _r9_enc_bool,
        "case_ua_eligible_tr": _r9_enc_bool,
    }
)

_R9_ALPHA_SCORE_ENTRY_ENCODER = _r9_map(
    {
        "mean_diff": _r9_enc_float,
        "se_diff": _r9_opt(_r9_enc_float),
        "z_improv": _r9_enc_float,
        "arms_ok": _r9_opt(_r9_enc_bool),
        "accepted": _r9_enc_bool,
        "skip_reason": _r9_opt(_r9_enc_str),
        "orth_rloss_mean_diff": _r9_opt(_r9_enc_float),
        "orth_rloss_se_diff": _r9_opt(_r9_enc_float),
        "orth_rloss_z_improv": _r9_opt(_r9_enc_float),
        "orth_rloss_ok": _r9_opt(_r9_enc_bool),
    }
)

_R9_OOF_SELECTION_ENCODER = _r9_map(
    {
        "z_margin": _r9_enc_float,
        "require_orthogonal_rloss": _r9_enc_bool,
        "selected_alpha_pre_collapse": _r9_enc_float,
        "selected_alpha": _r9_enc_float,
        "collapsed_to_s2": _r9_enc_bool,
        "alpha_scores": _r9_str_map(_R9_ALPHA_SCORE_ENTRY_ENCODER),
    }
)

_R9_RMST_LRT_DIAG_ENCODER = _r9_map(
    {
        "active": _r9_enc_bool,
        "calibration_note": _r9_enc_str,
        "n_arms": _r9_enc_int,
        "n_streams": _r9_enc_int,
        "streams": _r9_opt(_r9_list(_r9_enc_str)),
        "q_grid": _r9_list(_r9_enc_float),
        "checkpoints": _r9_list(_r9_enc_float),
        "m_tot": _r9_enc_int,
        "m_b1": _r9_enc_int,
        "m_b2_lrt": _r9_enc_int,
        "m_b2_comp": _r9_enc_int,
        "n_hits": _r9_enc_int,
        "best_observed": _r9_opt(_r9_enc_str_scalar_map),
    }
)

_R9_MIL_WEIGHT_SUMMARY_ENCODER = _r9_map(
    {
        "prop_mil_weight": _r9_opt(_r9_enc_float),
        "prop_stack_eligible": _r9_enc_bool,
        "arm0_mil_weight": _r9_opt(_r9_enc_float),
        "arm0_stack_eligible": _r9_enc_bool,
        "arm1_mil_weight": _r9_opt(_r9_enc_float),
        "arm1_stack_eligible": _r9_enc_bool,
        "cate_mil_weight": _r9_opt(_r9_enc_float),
        "cate_stack_eligible": _r9_enc_bool,
    }
)

_R9_FEAS_METRICS_ENCODER = _r9_map(
    {
        "n_ctx": _r9_enc_int,
        "n0": _r9_enc_int,
        "n1": _r9_enc_int,
        "d_manual_varying": _r9_enc_int,
        "effective_rank": _r9_enc_float,
        "p_eff_over_n_min": _r9_enc_float,
        "wide_screen_reduced": _r9_enc_bool,
        "global_treat_p": _r9_opt(_r9_enc_float),
        "global_shared_conf_p": _r9_opt(_r9_enc_float),
        "ess_arm0": _r9_opt(_r9_enc_float),
        "ess_arm1": _r9_opt(_r9_enc_float),
        "ess_ratio_arm0": _r9_opt(_r9_enc_float),
        "ess_ratio_arm1": _r9_opt(_r9_enc_float),
        "ess_raw_loo1_arm0": _r9_opt(_r9_enc_float),
        "ess_raw_loo1_arm1": _r9_opt(_r9_enc_float),
        "ess_raw_loo1_ratio_arm0": _r9_opt(_r9_enc_float),
        "ess_raw_loo1_ratio_arm1": _r9_opt(_r9_enc_float),
        "ess_rmst_arm0": _r9_opt(_r9_enc_float),
        "ess_rmst_arm1": _r9_opt(_r9_enc_float),
        "max_weight_share_arm0": _r9_opt(_r9_enc_float),
        "max_weight_share_arm1": _r9_opt(_r9_enc_float),
        "n_eff_cate_overlap": _r9_opt(_r9_enc_float),
        "cate_mdes_oracle_1dof_lb": _r9_opt(_r9_enc_float),
        "cate_oof_dr_blp_slope": _r9_opt(_r9_enc_float),
        "cate_oof_dr_blp_se": _r9_opt(_r9_enc_float),
        "cate_oof_rob_blp_slope": _r9_opt(_r9_enc_float),
        "cate_oof_rob_blp_se": _r9_opt(_r9_enc_float),
    }
)

_R9_STREAM_ENTRY_ENCODER = _r9_map(
    {
        "ctx_rate": _r9_enc_float,
        "q_rate": _r9_enc_float,
        "abs_shift": _r9_enc_float,
        "unseen_q_count": _r9_enc_int,
    }
)

_R9_PER_STREAM_ENCODER = _r9_map(
    {
        "manual": _R9_STREAM_ENTRY_ENCODER,
        "notes": _R9_STREAM_ENTRY_ENCODER,
        "encounters": _R9_STREAM_ENTRY_ENCODER,
        "labs": _R9_STREAM_ENTRY_ENCODER,
        "vitals": _R9_STREAM_ENTRY_ENCODER,
        "pros": _R9_STREAM_ENTRY_ENCODER,
    }
)

_R9_DIGEST_V2_ENCODER = _r9_map(
    {
        "schema_version": _r9_enc_str,
        "core": _r9_map(
            {
                "method_name": _r9_enc_str,
                "study_id": _r9_enc_str,
                "mu0": _r9_enc_array,
                "mu1": _r9_enc_array,
                "cate": _r9_enc_array,
                "propensity_q": _r9_opt(_r9_enc_array),
                "ate": _r9_enc_float,
                "ate_se": _r9_enc_float,
                "ate_ci_low": _r9_enc_float,
                "ate_ci_high": _r9_enc_float,
            }
        ),
        "extra_top": _r9_map(
            {
                "abstained": _r9_enc_bool,
                "point_estimate_withheld": _r9_enc_bool,
                "abstention_reason": _r9_opt(_r9_enc_str),
                "cate_abstained": _r9_enc_bool,
                "cate_abstention_reason": _r9_opt(_r9_enc_str),
                "selected_alpha": _r9_enc_float,
                "ctx_mu0_proj": _r9_opt(_r9_enc_array),
                "ctx_mu1_proj": _r9_opt(_r9_enc_array),
                "ctx_cate_proj": _r9_opt(_r9_enc_array),
                "ctx_ate_coherence_err": _r9_opt(_r9_enc_float),
                "query_structural_supported": _r9_enc_mask,
                "warnings": _r9_list(_r9_enc_str),
                "ate_bound_low_alias": _r9_opt(_r9_enc_float),
                "ate_bound_high_alias": _r9_opt(_r9_enc_float),
                "manski_ate_bound_alias": _r9_opt(_r9_list(_r9_enc_float)),
            }
        ),
        "diagnostics": _r9_map(
            {
                "oof_selection": _r9_opt(_R9_OOF_SELECTION_ENCODER),
                "prop_weights": _r9_opt(_r9_enc_str_float_map),
                "outcome_arm0_weights": _r9_opt(_r9_enc_str_float_map),
                "outcome_arm1_weights": _r9_opt(_r9_enc_str_float_map),
                "cate_weights": _r9_opt(_r9_enc_str_float_map),
                "riesz_weights_arm0": _r9_opt(_r9_enc_str_float_map),
                "riesz_weights_arm1": _r9_opt(_r9_enc_str_float_map),
                "neural_text_active": _r9_enc_bool,
                "neural_numeric_active": _r9_enc_bool,
                "n_text_num_neural_cols_mean": _r9_enc_float,
                "sentence_nystrom_active": _r9_enc_bool,
                "balance_max_smd": _r9_opt(_r9_enc_float),
                "propensity_clip_rate": _r9_opt(_r9_enc_float),
                "riesz_ess_arm0": _r9_opt(_r9_enc_float),
                "riesz_ess_arm1": _r9_opt(_r9_enc_float),
                "riesz_balance_residual_arm0": _r9_opt(_r9_enc_float),
                "riesz_balance_residual_arm1": _r9_opt(_r9_enc_float),
                "riesz_sum_inv_median_dev": _r9_opt(_r9_enc_float),
                "riesz_sum_inv_max_dev": _r9_opt(_r9_enc_float),
                "nu_ipw": _r9_opt(_r9_enc_float),
                "ess_ate_harmonic_diag": _r9_opt(_r9_enc_float),
                "query_positivity_supported": _r9_opt(_r9_enc_mask),
                "followup_unsupported_query_mask": _r9_opt(_r9_enc_mask),
                "rmst_support_lrt_diag": _r9_opt(_R9_RMST_LRT_DIAG_ENCODER),
                "unassessed_small_cell_warning": _r9_opt(_r9_enc_bool),
                "neural_mil_active": _r9_enc_bool,
                "neural_mil_requested_mode": _r9_opt(_r9_enc_str),
                "neural_mil_mode": _r9_opt(_r9_enc_str),
                "neural_mil_integration_mode": _r9_opt(_r9_enc_str),
                "neural_mil_inner_folds": _r9_opt(_r9_enc_int),
                "neural_mil_sl_active_folds": _r9_opt(_r9_enc_int),
                "neural_mil_effective_unfreeze_layers": _r9_opt(_r9_enc_int),
                "neural_mil_n_features": _r9_opt(_r9_enc_int),
                "neural_mil_dina_accepted_folds": _r9_opt(_r9_enc_int),
                "neural_mil_dina_accepted_fits": _r9_opt(_r9_enc_int),
                "neural_mil_dina_total_fits": _r9_opt(_r9_enc_int),
                "neural_mil_weights_sha256": _r9_opt(_r9_enc_str),
                "neural_mil_tokenizer_sha256": _r9_opt(_r9_enc_str),
                "mil_weight_summary": _R9_MIL_WEIGHT_SUMMARY_ENCODER,
                "n_num_km_clusters_mean": _r9_opt(_r9_enc_float),
                "num_km_anisotropy_centering_applied": _r9_opt(_r9_enc_bool),
                "num_km_eff_sim_threshold": _r9_opt(_r9_enc_float),
                "num_km_eff_seed_stop_sim": _r9_opt(_r9_enc_float),
                "num_km_eff_merge_sim": _r9_opt(_r9_enc_float),
            }
        ),
        "feasibility": _r9_map(
            {
                "empirical_support_status": _r9_enc_str,
                "ate_feasible": _r9_enc_bool,
                "ate_abstained": _r9_enc_bool,
                "ate_abstention_reasons": _r9_list(_r9_enc_str),
                "ate_warnings": _r9_list(_r9_enc_str),
                "cate_feasible": _r9_enc_bool,
                "cate_abstained": _r9_enc_bool,
                "cate_abstention_reason": _r9_opt(_r9_enc_str),
                "cate_warnings": _r9_list(_r9_enc_str),
                "metrics": _R9_FEAS_METRICS_ENCODER,
            }
        ),
        "identification_bounds": _r9_map(
            {
                "regime": _r9_opt(_r9_enc_str),
                "n_folds_effective": _r9_opt(_r9_enc_int),
                "fold_split_seed_effective": _r9_opt(_r9_enc_int),
                "manski_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "manski_ate_ci_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "stratified_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "stratified_ate_ci_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "identified_set_ci_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "ate_bound_low": _r9_opt(_r9_enc_float),
                "ate_bound_high": _r9_opt(_r9_enc_float),
                "bound_width_manski": _r9_opt(_r9_enc_float),
                "bound_width_stratified": _r9_opt(_r9_enc_float),
                "bound_width_ci": _r9_opt(_r9_enc_float),
                "width_reduction_vs_manski": _r9_opt(_r9_enc_float),
                "pre_fallback_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "pre_fallback_arm0_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "pre_fallback_arm1_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "tier1_ub_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "ctx_arm0_score_lo": _r9_opt(_r9_enc_array),
                "ctx_arm0_score_hi": _r9_opt(_r9_enc_array),
                "ctx_arm1_score_lo": _r9_opt(_r9_enc_array),
                "ctx_arm1_score_hi": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm0_score_lo": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm0_score_hi": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm1_score_lo": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm1_score_hi": _r9_opt(_r9_enc_array),
                "ctx_targ_weights_arm0": _r9_opt(_r9_enc_array),
                "ctx_targ_weights_arm1": _r9_opt(_r9_enc_array),
                "ctx_row_t_max_arm0": _r9_opt(_r9_enc_array),
                "ctx_row_t_max_arm1": _r9_opt(_r9_enc_array),
                "ctx_row_horizon_class_arm0": _r9_opt(_r9_list(_r9_enc_int)),
                "ctx_row_horizon_class_arm1": _r9_opt(_r9_list(_r9_enc_int)),
                "supported_mass_arm0": _r9_enc_float,
                "supported_mass_arm1": _r9_enc_float,
                "ctx_supported_mask_arm0": _r9_opt(_r9_enc_mask),
                "ctx_supported_mask_arm1": _r9_opt(_r9_enc_mask),
                "ctx_fold_ids": _r9_opt(_r9_list(_r9_enc_int)),
                "fold_arm_supported_counts": _r9_opt(_r9_list(_r9_list(_r9_enc_int))),
                "fold_demoted_arms": _r9_opt(_r9_list(_r9_list(_r9_enc_bool))),
                "fold_arm_tr_support_metrics": _r9_opt(_r9_list(_r9_list(_R9_TR_METRICS_ENCODER))),
                "crossover_fallback": _r9_enc_bool,
                "degenerate_fallback": _r9_enc_bool,
                "stratified_assumptions": _r9_opt(_r9_enc_str),
                "overlap_ate_estimate": _r9_opt(_r9_enc_float),
                "overlap_ate_se": _r9_opt(_r9_enc_float),
                "overlap_population_mass": _r9_opt(_r9_enc_float),
            }
        ),
        "capture_state_shift": _r9_map(
            {
                "per_stream": _R9_PER_STREAM_ENCODER,
                "unseen_modality_capture_query_mask": _r9_enc_mask,
                "unseen_joint_pattern_query_mask": _r9_enc_mask,
                "any_unseen_query_capture_state": _r9_enc_bool,
                "cohort_shift_warning": _r9_enc_bool,
            }
        ),
    }
)


def encode_r9_digest_payload_v2(payload: Mapping[str, Any]) -> bytes:
    """Encode the fixed 7-section r9_pred_digest_v2 payload into unambiguous canonical bytes."""
    if not isinstance(payload, Mapping) or payload.get("schema_version") != "r9_pred_digest_v2":
        raise ValueError("r9_pred_digest_v2 payload requires schema_version == 'r9_pred_digest_v2'")
    return _R9_DIGEST_V2_ENCODER(payload)


_R9_OOF_ALLOWED_PARENT_KEYS = frozenset(
    {
        "z_margin",
        "require_orthogonal_rloss",
        "selected_alpha_pre_collapse",
        "selected_alpha",
        "collapsed_to_s2",
        "alpha_scores",
        "alpha_grid",
        "oof_loss_by_alpha",
        "oof_r_loss_gain_by_alpha",
        "opened",
        "skipped_by_cate_feasibility",
        "krogh_vedelsby_bag_amb_unit",
    }
)

_R9_TR_METRICS_V2_KEYS = (
    "n_sup_tr",
    "ess_rb_tr",
    "f_ext_tr",
    "km_g_h_tr",
    "has_residual_wall_tr",
    "global_arm_failed_tr",
    "n_unsup_arm_tr",
    "ess_unsup_tr",
    "t_pool_tr",
    "min_elig_t_raw_tr",
    "t_fb_tr",
    "min_t_max_tr",
    "all_full_demoted_tr",
    "case_ua_eligible_tr",
)


def _project_tr_metrics_v2(raw_tr: Any) -> Any:
    """Project 16-key v3 fold_arm_tr_support_metrics down to frozen 14-key v2 schema while rejecting unknown keys."""
    if raw_tr is None:
        return None
    if not isinstance(raw_tr, (list, tuple)):
        return raw_tr
    allowed_v3 = set(_R9_TR_METRICS_V2_KEYS) | {"has_censoring_tr", "n_at_risk_h_tr"}
    out = []
    for pair in raw_tr:
        if not isinstance(pair, (list, tuple)):
            return raw_tr
        p_out = []
        for md in pair:
            if not isinstance(md, Mapping):
                return raw_tr
            extra_k = set(md.keys()) - allowed_v3
            if extra_k:
                raise ValueError(f"Unexpected keys in fold_arm_tr_support_metrics: {sorted(extra_k)}")
            p_out.append({k: md[k] for k in _R9_TR_METRICS_V2_KEYS if k in md})
        out.append(p_out)
    return out


def _normalize_tr_metrics_v3(raw_tr: Any) -> Any:
    """Normalize fold_arm_tr_support_metrics to exact 16-key r9_pred_digest_v3 schema."""
    if raw_tr is None:
        return None
    if not isinstance(raw_tr, (list, tuple)):
        return raw_tr
    allowed_v3 = set(_R9_TR_METRICS_V2_KEYS) | {"has_censoring_tr", "n_at_risk_h_tr"}
    out = []
    for pair in raw_tr:
        if not isinstance(pair, (list, tuple)):
            return raw_tr
        p_out = []
        for md in pair:
            if not isinstance(md, Mapping):
                return raw_tr
            extra_k = set(md.keys()) - allowed_v3
            if extra_k:
                raise ValueError(f"Unexpected keys in fold_arm_tr_support_metrics: {sorted(extra_k)}")
            d_v3 = {k: md[k] for k in _R9_TR_METRICS_V2_KEYS if k in md}
            d_v3["has_censoring_tr"] = md.get("has_censoring_tr", None)
            d_v3["n_at_risk_h_tr"] = md.get("n_at_risk_h_tr", None)
            p_out.append(d_v3)
        out.append(p_out)
    return out


def _min_clipped_ipw_ess(n_w: int, r_max: float = 1e4) -> float:
    """Exact discrete Kantorovich lower bound on Kish ESS for n_w weights in [1.0, r_max]."""
    if n_w <= 0:
        return 0.0
    if n_w == 1:
        return 1.0
    r = float(r_max)
    x_star = float(n_w) / (r + 1.0)
    cand_k = {
        1,
        n_w - 1,
        max(1, min(n_w - 1, int(math.floor(x_star)))),
        max(1, min(n_w - 1, int(math.ceil(x_star)))),
    }
    best = float(n_w)
    for k in cand_k:
        num = float(k) * r + float(n_w - k)
        den = float(k) * r * r + float(n_w - k)
        val = (num * num) / den
        if val < best:
            best = val
    return best


def _max_clipped_ipw_share(n_w: int, r_max: float = 1e4) -> float:
    """Exact upper bound on normalized maximum weight share for n_w weights in [1.0, r_max]."""
    if n_w <= 1:
        return 1.0
    r = float(r_max)
    return r / (r + float(n_w - 1))


def _min_clipped_ipw_ess_for_share(n_w: int, m_share: float, r_max: float = 1e4) -> float:
    """Exact joint clipped-IPW Kantorovich lower bound on Kish ESS given (n_w, max_weight_share) (P2-05F).

    For n_w weights in [1.0, r_max], normalized weights p satisfy p_i in [ell, m] with
    ell = m / r_max, sum(p_i) = 1, and max(p_i) = m. By Schur-convexity of sum(p_i^2),
    the unique extreme-point maximizer packs k = floor((1 - n_w * ell) / (m - ell))
    weights at m, one remainder weight r = 1 - k*m - (n_w - 1 - k)*ell in [ell, m],
    and the remaining (n_w - 1 - k) weights at ell.
    """
    if n_w <= 0:
        return 0.0
    if n_w == 1:
        return 1.0
    m = float(m_share)
    r = float(r_max)
    if (not math.isfinite(m)) or m <= 1.0 / float(n_w):
        return float(n_w)
    ell = m / r
    span = m - ell
    if span <= 0.0:
        return float(n_w)
    delta_tot = 1.0 - float(n_w) * ell
    if delta_tot <= 0.0:
        return float(n_w)
    k = max(1, min(n_w, int(math.floor(delta_tot / span))))
    if k >= n_w:
        s2_max = float(n_w) * m * m
    else:
        n_low = n_w - 1 - k
        r_rem = max(ell, min(m, 1.0 - float(k) * m - float(n_low) * ell))
        s2_max = float(k) * m * m + r_rem * r_rem + float(n_low) * ell * ell
    return 1.0 / max(s2_max, 1e-18)


def _validate_fold_tr_support_metrics(
    f_tr_metrics: Any,
    *,
    f_demoted: Sequence[Sequence[bool]],
    f_counts: Sequence[Sequence[int]] | None,
    cfolds: Sequence[int] | None,
    regime_tr: str | None,
    outcome_type: str | None,
    is_r9_contract: bool,
    h_ref: float | None,
    h_ub: float | None,
    h_scale: float,
    a_ctx: np.ndarray | Sequence[int] | None = None,
    n_arms: tuple[int | None, int | None] | None = None,
) -> None:
    """Shared fold_arm_tr_support_metrics validator (100% parity between validate() and strict v3)."""
    if not isinstance(f_tr_metrics, (list, tuple)) or len(f_tr_metrics) != len(f_demoted):
        raise ValueError("fold_arm_tr_support_metrics length mismatch with fold_demoted_arms")
    req_tr_k_v2 = {
        "n_sup_tr",
        "ess_rb_tr",
        "f_ext_tr",
        "km_g_h_tr",
        "has_residual_wall_tr",
        "global_arm_failed_tr",
        "n_unsup_arm_tr",
        "ess_unsup_tr",
        "t_pool_tr",
        "min_elig_t_raw_tr",
        "t_fb_tr",
        "min_t_max_tr",
        "all_full_demoted_tr",
        "case_ua_eligible_tr",
    }
    req_tr_k_v3 = req_tr_k_v2 | {"has_censoring_tr", "n_at_risk_h_tr"}
    uniq_f_tr = sorted(set(cfolds)) if cfolds is not None else list(range(len(f_demoted)))
    n_ib = len(cfolds) if cfolds is not None else None
    cf_arr = np.asarray(cfolds, dtype=np.int64) if cfolds is not None else None
    a_arr = (
        np.asarray(a_ctx, dtype=np.int64).reshape(-1)
        if (a_ctx is not None and n_ib is not None and len(a_ctx) == n_ib)
        else None
    )
    tol_12 = 1e-12 * max(float(h_scale), 1e-300)
    h_lim = h_ref if h_ref is not None else h_ub

    # Precompute exact canonical stratified per-fold arm training counts when a_ctx is absent (P2-04F)
    k_cnt_tr = len(uniq_f_tr)
    n0_tot_tr: int | None = None
    n1_tot_tr: int | None = None
    canonical_strat_folds = False
    if a_arr is not None:
        n0_tot_tr = int(np.sum(a_arr == 0))
        n1_tot_tr = int(np.sum(a_arr == 1))
    elif n_arms is not None and n_arms[0] is not None and n_arms[1] is not None:
        n0_tot_tr = int(n_arms[0])
        n1_tot_tr = int(n_arms[1])
    if (
        is_r9_contract
        and cf_arr is not None
        and n_ib is not None
        and n0_tot_tr is not None
        and n1_tot_tr is not None
        and (n0_tot_tr + n1_tot_tr) == n_ib
        and k_cnt_tr >= 1
        and uniq_f_tr == list(range(k_cnt_tr))
    ):
        if k_cnt_tr == 1:
            canonical_strat_folds = True
        else:
            canonical_strat_folds = all(
                int(np.sum(cf_arr == kk))
                == (
                    (n0_tot_tr // k_cnt_tr + (1 if kk < (n0_tot_tr % k_cnt_tr) else 0))
                    + (n1_tot_tr // k_cnt_tr + (1 if kk < (n1_tot_tr % k_cnt_tr) else 0))
                )
                for kk in range(k_cnt_tr)
            )
    implied_arm_tr_by_fold: list[list[int]] = []

    for idx_f, pair_m in enumerate(f_tr_metrics):
        if not isinstance(pair_m, (list, tuple)) or len(pair_m) != 2:
            raise ValueError("fold_arm_tr_support_metrics entries must be [dict, dict]")
        n_fk_rows = (
            int(np.sum(cf_arr == uniq_f_tr[idx_f]))
            if (cf_arr is not None and idx_f < len(uniq_f_tr))
            else None
        )
        n_tr_k = (n_ib - n_fk_rows) if (n_ib is not None and n_fk_rows is not None) else None
        fold_implied_pair: list[int] = [0, 0]
        for arm_i in (0, 1):
            md = pair_m[arm_i]
            if not isinstance(md, Mapping):
                raise ValueError(
                    f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] must be mapping"
                )
            md_keys = set(md.keys())
            is_rmst_tr = bool(
                outcome_type == "rmst"
                or regime_tr == "C"
                or (md.get("km_g_h_tr") is not None)
            )
            if is_rmst_tr and is_r9_contract:
                if md_keys != req_tr_k_v3:
                    raise ValueError(
                        f"RMST fold_arm_tr_support_metrics[{idx_f}][{arm_i}] must have exact 16 keys "
                        "(including has_censoring_tr and n_at_risk_h_tr)"
                    )
            elif md_keys not in (req_tr_k_v2, req_tr_k_v3):
                raise ValueError(
                    f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] must have exact 14 (v2) or 16 (v3) keys"
                )
            raw_n_sup = md["n_sup_tr"]
            raw_n_unsup = md["n_unsup_arm_tr"]
            raw_ess_rb = md["ess_rb_tr"]
            raw_f_ext = md["f_ext_tr"]
            if isinstance(raw_n_sup, (bool, np.bool_)) or not isinstance(raw_n_sup, (int, np.integer)):
                raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_sup_tr must be int")
            if isinstance(raw_n_unsup, (bool, np.bool_)) or not isinstance(raw_n_unsup, (int, np.integer)):
                raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_unsup_arm_tr must be int")
            if isinstance(raw_ess_rb, (bool, np.bool_)) or not isinstance(raw_ess_rb, (int, float, np.integer, np.floating)):
                raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_rb_tr must be float")
            if isinstance(raw_f_ext, (bool, np.bool_)) or not isinstance(raw_f_ext, (int, float, np.integer, np.floating)):
                raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].f_ext_tr must be float")
            n_sup_v = int(raw_n_sup)
            n_unsup_v = int(raw_n_unsup)
            ess_rb_v = float(raw_ess_rb)
            f_ext_v = float(raw_f_ext)
            if (not math.isfinite(ess_rb_v)) or ess_rb_v < 0.0:
                raise ValueError(
                    f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_rb_tr must be finite >= 0, got {ess_rb_v}"
                )
            if (not math.isfinite(f_ext_v)) or f_ext_v < -1e-9 or f_ext_v > 1.0 + 1e-9:
                raise ValueError(
                    f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].f_ext_tr out of [0, 1]: {f_ext_v}"
                )
            if n_sup_v < 0 or n_unsup_v < 0:
                raise ValueError(
                    f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] counts must be >= 0 "
                    f"(n_sup_tr={n_sup_v}, n_unsup_arm_tr={n_unsup_v})"
                )
            if n_tr_k is not None:
                if n_sup_v > n_tr_k:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_sup_tr={n_sup_v} exceeds n_tr={n_tr_k}"
                    )
                if n_unsup_v > n_tr_k:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_unsup_arm_tr={n_unsup_v} exceeds n_tr={n_tr_k}"
                    )
            n_arm_tot_i = (n0_tot_tr if arm_i == 0 else n1_tot_tr)
            n_oth_tot_i = (n1_tot_tr if arm_i == 0 else n0_tot_tr)
            if a_arr is not None and cf_arr is not None and idx_f < len(uniq_f_tr):
                n_tr_arm_k: int | None = int(np.sum((cf_arr != uniq_f_tr[idx_f]) & (a_arr == arm_i)))
            elif canonical_strat_folds and n_arm_tot_i is not None and idx_f < len(uniq_f_tr):
                if k_cnt_tr == 1:
                    n_tr_arm_k = 0
                else:
                    kf_cur = uniq_f_tr[idx_f]
                    n_tr_arm_k = n_arm_tot_i - (
                        (n_arm_tot_i // k_cnt_tr) + (1 if kf_cur < (n_arm_tot_i % k_cnt_tr) else 0)
                    )
            else:
                n_tr_arm_k = None
            if n_arm_tot_i is not None:
                if n_sup_v > n_arm_tot_i:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_sup_tr={n_sup_v} exceeds total arm count {n_arm_tot_i}"
                    )
                if n_unsup_v > n_arm_tot_i:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_unsup_arm_tr={n_unsup_v} exceeds total arm count {n_arm_tot_i}"
                    )
            if n_tr_arm_k is not None:
                if n_sup_v > n_tr_arm_k:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_sup_tr={n_sup_v} exceeds arm training count {n_tr_arm_k}"
                    )
                if n_unsup_v > n_tr_arm_k:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_unsup_arm_tr={n_unsup_v} exceeds arm training count {n_tr_arm_k}"
                    )
            for b_k in ("has_residual_wall_tr", "global_arm_failed_tr", "all_full_demoted_tr", "case_ua_eligible_tr"):
                if not isinstance(md[b_k], bool):
                    raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].{b_k} must be bool")

            km_v = md["km_g_h_tr"]
            rmst_ok_v = True
            if is_rmst_tr:
                if km_v is None or isinstance(km_v, bool) or (not math.isfinite(float(km_v))) or float(km_v) < -1e-12 or float(km_v) > 1.0 + 1e-12:
                    raise ValueError(
                        f"RMST fold_arm_tr_support_metrics[{idx_f}][{arm_i}].km_g_h_tr invalid: {km_v!r}"
                    )
                if md_keys == req_tr_k_v3:
                    has_c_v = md["has_censoring_tr"]
                    n_rk_v = md["n_at_risk_h_tr"]
                    if not isinstance(has_c_v, bool):
                        raise ValueError(
                            f"RMST fold_arm_tr_support_metrics[{idx_f}][{arm_i}].has_censoring_tr must be bool"
                        )
                    if isinstance(n_rk_v, bool) or not isinstance(n_rk_v, int) or n_rk_v < 0 or n_rk_v > max(n_sup_v, 0):
                        raise ValueError(
                            f"RMST fold_arm_tr_support_metrics[{idx_f}][{arm_i}].n_at_risk_h_tr invalid: {n_rk_v!r} (n_sup_tr={n_sup_v})"
                        )
                    if (not has_c_v) and abs(float(km_v) - 1.0) > 1e-12:
                        raise ValueError(
                            f"RMST fold_arm_tr_support_metrics[{idx_f}][{arm_i}] has_censoring_tr=False requires km_g_h_tr == 1.0"
                        )
                    rmst_ok_v = bool((not has_c_v) or (float(km_v) >= 0.05 and int(n_rk_v) >= 5))
                else:
                    rmst_ok_v = bool(float(km_v) >= 0.05)

            local_ok = bool(
                n_sup_v >= 10
                and ess_rb_v >= 0.35
                and (float(n_sup_v) * ess_rb_v) >= 8.0
                and f_ext_v < 0.05
                and (not bool(md["has_residual_wall_tr"]))
                and rmst_ok_v
            )
            exp_dem = bool(not local_ok)
            if bool(f_demoted[idx_f][arm_i]) != exp_dem:
                raise ValueError(
                    f"fold_demoted_arms[{idx_f}][{arm_i}]={f_demoted[idx_f][arm_i]} != "
                    f"(not local_ok)={exp_dem}"
                )
            if exp_dem and f_counts is not None and int(f_counts[idx_f][arm_i]) != 0:
                raise ValueError(
                    f"fold_demoted_arms[{idx_f}][{arm_i}]=True requires supported count == 0"
                )

            # Audit #2e P1-01D & R10 P2-04F: Exact producer bounds on fold counts & coupled (ess_rb_tr, f_ext_tr)!
            fold_implied_pair[arm_i] = n_unsup_v if exp_dem else (n_sup_v + n_unsup_v)
            if n_tr_k is not None:
                if not exp_dem:
                    if n_sup_v + n_unsup_v > n_tr_k:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] non-demoted "
                            f"n_sup_tr+n_unsup_arm_tr={n_sup_v + n_unsup_v} > n_tr={n_tr_k}"
                        )
                    if n_tr_arm_k is not None and (n_sup_v + n_unsup_v) != n_tr_arm_k:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] non-demoted "
                            f"n_sup_tr+n_unsup_arm_tr={n_sup_v + n_unsup_v} != n_tr_arm={n_tr_arm_k}"
                        )
                else:
                    if n_sup_v > n_unsup_v:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] demoted "
                            f"n_sup_tr={n_sup_v} > n_unsup_arm_tr={n_unsup_v}"
                        )
                    if n_tr_arm_k is not None and n_unsup_v != n_tr_arm_k:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] demoted "
                            f"n_unsup_arm_tr={n_unsup_v} != n_tr_arm={n_tr_arm_k}"
                        )
                s_min_tr = max(16, n_sup_v + 5)
                s_max_tr = (n_tr_k - n_unsup_v) if (not exp_dem) else n_tr_k
                if n_tr_arm_k is not None:
                    s_max_tr = min(s_max_tr, n_sup_v + max(0, n_tr_k - n_tr_arm_k))
                elif n_oth_tot_i is not None:
                    s_max_tr = min(s_max_tr, n_sup_v + n_oth_tot_i)
                if n_sup_v < 10 or n_tr_k < 16 or s_max_tr < s_min_tr:
                    if ess_rb_v > 1e-12 or abs(f_ext_v - 1.0) > 1e-12 or not bool(md["has_residual_wall_tr"]):
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] ineligible training support "
                            f"(n_sup_tr={n_sup_v}, n_tr={n_tr_k}) requires ess_rb_tr==0, f_ext_tr==1, has_residual_wall_tr==True"
                        )
                elif ess_rb_v <= 1e-12:
                    # Structurally eligible fold that fell back to Case I (e.g. n_oth_s < 5 or global fail)
                    # MUST emit exact default sentinel (ess_rb_tr == 0, f_ext_tr == 1, has_residual_wall_tr == True).
                    if abs(f_ext_v - 1.0) > 1e-12 or not bool(md["has_residual_wall_tr"]):
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] zero ess_rb_tr={ess_rb_v} "
                            f"requires f_ext_tr==1.0 and has_residual_wall_tr==True (got f_ext_tr={f_ext_v})"
                        )
                else:
                    # Case II eligible producer branch: exact coupled two-sided bounds on ess_rb_tr given f_ext_tr
                    # for e_i in [1e-4, 1 - 1e-4] with fraction f_ext_tr < 0.05 (P2-04F).
                    f_cl = min(1.0, max(0.0, f_ext_v))
                    m_min_tr = 20.0 * f_cl + (1.0 - f_cl) / (1.0 - 1e-4)
                    m_max_tr = 1e4 * f_cl + 20.0 * (1.0 - f_cl)
                    ess_rb_ub = float(s_max_tr) / (float(n_sup_v) * m_min_tr)
                    ess_rb_lb = float(s_min_tr) / (float(n_sup_v) * m_max_tr)
                    if ess_rb_v > ess_rb_ub + 1e-6:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_rb_tr={ess_rb_v} "
                            f"exceeds coupled producer upper bound {ess_rb_ub:.6f} for f_ext_tr={f_ext_v}"
                        )
                    if ess_rb_v < ess_rb_lb - 1e-9:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_rb_tr={ess_rb_v} "
                            f"below coupled producer lower bound {ess_rb_lb:.6f} for f_ext_tr={f_ext_v}"
                        )

            ess_u_v = md["ess_unsup_tr"]
            if ess_u_v is not None:
                if isinstance(ess_u_v, (bool, np.bool_)) or not isinstance(ess_u_v, (int, float, np.integer, np.floating)):
                    raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_unsup_tr must be float")
                ess_u_f = float(ess_u_v)
                if (not math.isfinite(ess_u_f)) or ess_u_f < 0.0:
                    raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_unsup_tr must be finite >= 0")
                if ess_u_f != 0.0 and ess_u_f < 1.0 - 1e-6:
                    raise ValueError(f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_unsup_tr={ess_u_f} violates Kish ESS >= 1")
                if ess_u_f > float(n_unsup_v) + 1e-6:
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].ess_unsup_tr={ess_u_f} exceeds n_unsup_arm_tr={n_unsup_v}"
                    )

            # M1j P1-D09 Stage-1 global-demotion precedence
            if exp_dem:
                if (
                    bool(md["case_ua_eligible_tr"])
                    or bool(md["all_full_demoted_tr"])
                    or md["t_pool_tr"] is not None
                    or md["min_elig_t_raw_tr"] is not None
                    or md["t_fb_tr"] is not None
                    or md["min_t_max_tr"] is not None
                ):
                    raise ValueError(
                        f"fold_demoted_arms[{idx_f}][{arm_i}]=True takes precedence over Case U-A"
                    )
            exp_ua = bool(
                regime_tr == "C"
                and (not exp_dem)
                and n_unsup_v >= 10
                and ess_u_v is not None
                and float(ess_u_v) >= 8.0
            )
            if bool(md["case_ua_eligible_tr"]) != exp_ua:
                raise ValueError(
                    f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].case_ua_eligible_tr="
                    f"{md['case_ua_eligible_tr']} != {exp_ua}"
                )
            min_t_v = md["min_t_max_tr"]
            if not exp_ua:
                if (
                    bool(md["all_full_demoted_tr"])
                    or md["t_pool_tr"] is not None
                    or md["min_elig_t_raw_tr"] is not None
                    or md["t_fb_tr"] is not None
                    or min_t_v is not None
                ):
                    raise ValueError(
                        f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}] case_ua_eligible_tr=False forbids Case U-A horizons"
                    )
            else:
                t_p_v = md["t_pool_tr"]
                t_m_v = md["min_elig_t_raw_tr"]
                t_f_v = md["t_fb_tr"]
                if t_p_v is None or t_f_v is None or min_t_v is None:
                    raise ValueError("case_ua_eligible_tr=True requires non-None t_pool_tr, t_fb_tr, min_t_max_tr")
                for h_nm, h_val in (("t_pool_tr", t_p_v), ("t_fb_tr", t_f_v), ("min_t_max_tr", min_t_v)):
                    hf_v = float(h_val)
                    if (not math.isfinite(hf_v)) or hf_v < -tol_12 or (h_lim is not None and hf_v > float(h_lim) + tol_12):
                        raise ValueError(f"Invalid Case U-A {h_nm}={hf_v} outside [0, {h_lim}]")
                if t_m_v is not None:
                    tm_f = float(t_m_v)
                    if (not math.isfinite(tm_f)) or tm_f < -tol_12 or (h_lim is not None and tm_f > float(h_lim) + tol_12):
                        raise ValueError(f"Invalid Case U-A min_elig_t_raw_tr={tm_f} outside [0, {h_lim}]")
                exp_tfb = float(t_p_v) if t_m_v is None else min(float(t_p_v), float(t_m_v))
                if abs(float(t_f_v) - exp_tfb) > tol_12:
                    raise ValueError(
                        f"t_fb_tr={t_f_v} != min(t_pool_tr={t_p_v}, min_elig_t_raw_tr={t_m_v})={exp_tfb}"
                    )
                if h_ref is not None:
                    exp_all_full = bool(float(min_t_v) >= float(h_ref))
                    if bool(md["all_full_demoted_tr"]) != exp_all_full:
                        raise ValueError(
                            f"fold_arm_tr_support_metrics[{idx_f}][{arm_i}].all_full_demoted_tr="
                            f"{md['all_full_demoted_tr']} != {exp_all_full}"
                        )
                if bool(md["all_full_demoted_tr"]) and f_counts is not None and n_fk_rows is not None:
                    if int(f_counts[idx_f][arm_i]) != n_fk_rows:
                        raise ValueError(
                            f"all_full_demoted_tr=True requires fold_arm_supported_counts[{idx_f}][{arm_i}]"
                            f"== {n_fk_rows}, got {f_counts[idx_f][arm_i]}"
                        )
        implied_arm_tr_by_fold.append(fold_implied_pair)
        if is_r9_contract and n_tr_k is not None and (fold_implied_pair[0] + fold_implied_pair[1]) != n_tr_k:
            raise ValueError(
                f"fold_arm_tr_support_metrics[{idx_f}] cross-arm implied training counts "
                f"{fold_implied_pair[0]}+{fold_implied_pair[1]} != n_tr={n_tr_k}"
            )
    if (
        is_r9_contract
        and k_cnt_tr >= 2
        and len(implied_arm_tr_by_fold) == k_cnt_tr
        and n0_tot_tr is not None
        and n1_tot_tr is not None
    ):
        for arm_i, n_arm_tot_i in ((0, n0_tot_tr), (1, n1_tot_tr)):
            sum_imp = sum(pair_imp[arm_i] for pair_imp in implied_arm_tr_by_fold)
            exp_sum = (k_cnt_tr - 1) * n_arm_tot_i
            if sum_imp != exp_sum:
                raise ValueError(
                    f"fold_arm_tr_support_metrics cross-fold implied training sum for arm {arm_i} "
                    f"({sum_imp}) != (K-1)*n{arm_i} ({exp_sum})"
                )


def _validate_rmst_arm_bounds(
    ib: Mapping[str, Any],
    *,
    regime_v: str,
    outcome_type: str | None,
    h_exact: float | None,
    h_lb: float,
    h_ub: float,
    h_scale: float,
    n0_m: int | None = None,
    n1_m: int | None = None,
) -> None:
    """Authenticate the 4 RMST arm-bound fields across validate() and strict v3 (Audit #2e P1-01D)."""
    arm_keys = ("rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound")
    present = [ib.get(k) is not None for k in arm_keys]
    if any(present) and not all(present):
        raise ValueError(
            "identification_bounds.{rmst0_bound,rmst1_bound,manski_rmst0_bound,manski_rmst1_bound} "
            "must be all present or all None"
        )
    f_tr_m = ib.get("fold_arm_tr_support_metrics")
    has_km_tr = bool(
        isinstance(f_tr_m, (list, tuple))
        and any(
            isinstance(pair, (list, tuple))
            and any(isinstance(md, Mapping) and md.get("km_g_h_tr") is not None for md in pair)
            for pair in f_tr_m
        )
    )
    must_have = bool(outcome_type == "rmst" or regime_v == "C" or has_km_tr)
    if must_have and not all(present):
        raise ValueError(
            "RMST identification_bounds unconditionally requires rmst0_bound, rmst1_bound, "
            "manski_rmst0_bound, and manski_rmst1_bound non-None"
        )
    if not all(present):
        return
    if outcome_type == "binary":
        raise ValueError("Binary outcome must not emit RMST arm bounds")

    tol_9 = 1e-9 * max(float(h_scale), 1e-300)
    tol_12 = 1e-12 * max(float(h_scale), 1e-300)
    parsed: dict[str, tuple[float, float]] = {}
    for k in arm_keys:
        v = ib[k]
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            raise ValueError(f"identification_bounds.{k} must be a 2-element [lo, hi] bound")
        lo_v, hi_v = float(v[0]), float(v[1])
        if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
            raise ValueError(f"identification_bounds.{k} must be finite")
        if lo_v < -tol_9 or lo_v > hi_v + tol_12:
            raise ValueError(f"identification_bounds.{k} invalid ordering/sign: [{lo_v}, {hi_v}]")
        if h_exact is not None and hi_v > float(h_exact) * (1.0 + 1e-6):
            raise ValueError(f"identification_bounds.{k} exceeds horizon {h_exact}: [{lo_v}, {hi_v}]")
        elif hi_v > float(h_ub) * (1.0 + 1e-6) + tol_9:
            raise ValueError(f"identification_bounds.{k} exceeds physical horizon bound: [{lo_v}, {hi_v}]")
        parsed[k] = (lo_v, hi_v)

    r0_l, r0_h = parsed["rmst0_bound"]
    r1_l, r1_h = parsed["rmst1_bound"]
    mr0_l, mr0_h = parsed["manski_rmst0_bound"]
    mr1_l, mr1_h = parsed["manski_rmst1_bound"]

    # 1. Manski ATE vs Manski per-arm identity
    mb_v = ib.get("manski_ate_bound")
    if mb_v is not None:
        m_lo, m_hi = float(mb_v[0]), float(mb_v[1])
        exp_m_lo = mr1_l - mr0_h
        exp_m_hi = mr1_h - mr0_l
        degen_m = bool(
            (n0_m is not None and n1_m is not None and min(n0_m, n1_m) < 1)
            or (exp_m_hi <= exp_m_lo + 1e-12 * h_scale)
        )
        if not degen_m:
            if abs(m_lo - exp_m_lo) > tol_9 or abs(m_hi - exp_m_hi) > tol_9:
                raise ValueError(
                    f"identification_bounds.manski_ate_bound={mb_v} inconsistent with "
                    f"manski_rmst1_bound - manski_rmst0_bound = [{exp_m_lo}, {exp_m_hi}]"
                )
        else:
            matches_diff = abs(m_lo - exp_m_lo) <= tol_9 and abs(m_hi - exp_m_hi) <= tol_9
            matches_sym = abs(m_lo + m_hi) <= tol_9 and m_hi > 0.0
            if not (matches_diff or matches_sym):
                raise ValueError("Degenerate manski_ate_bound inconsistent with manski_rmst0/1_bound")

    # 2. Branch-exact authentication of rmst0_bound & rmst1_bound (stratified_bounds.py:1945-2003)
    cb_v = bool(ib.get("crossover_fallback", False))
    db_v = bool(ib.get("degenerate_fallback", False))
    if regime_v == "A":
        if abs(r0_l - mr0_l) > tol_9 or abs(r0_h - mr0_h) > tol_9:
            raise ValueError("Regime A rmst0_bound != manski_rmst0_bound")
        if abs(r1_l - mr1_l) > tol_9 or abs(r1_h - mr1_h) > tol_9:
            raise ValueError("Regime A rmst1_bound != manski_rmst1_bound")
    elif db_v:
        m0_ok = abs(r0_l - mr0_l) <= tol_9 and abs(r0_h - mr0_h) <= tol_9
        m1_ok = abs(r1_l - mr1_l) <= tol_9 and abs(r1_h - mr1_h) <= tol_9
        f0_ok = abs(r0_l) <= tol_9 and (
            abs(r0_h - float(h_exact)) <= tol_9 if h_exact is not None else (h_lb - tol_9 <= r0_h <= h_ub + tol_9)
        )
        f1_ok = abs(r1_l) <= tol_9 and (
            abs(r1_h - float(h_exact)) <= tol_9 if h_exact is not None else (h_lb - tol_9 <= r1_h <= h_ub + tol_9)
        )
        if not ((m0_ok and m1_ok) or (f0_ok and f1_ok)):
            raise ValueError("degenerate_fallback=True requires rmst0/1_bound == manski_rmst0/1_bound (or [0, H])")
    elif not cb_v:
        pf0 = ib.get("pre_fallback_arm0_bound")
        pf1 = ib.get("pre_fallback_arm1_bound")
        if pf0 is not None and (abs(r0_l - float(pf0[0])) > tol_9 or abs(r0_h - float(pf0[1])) > tol_9):
            raise ValueError(
                f"No-fallback rmst0_bound={[r0_l, r0_h]} != pre_fallback_arm0_bound={pf0}"
            )
        if pf1 is not None and (abs(r1_l - float(pf1[0])) > tol_9 or abs(r1_h - float(pf1[1])) > tol_9):
            raise ValueError(
                f"No-fallback rmst1_bound={[r1_l, r1_h]} != pre_fallback_arm1_bound={pf1}"
            )
    else:
        # Regime C Tier-1 crossover_fallback=True, degenerate_fallback=False
        for arm_lbl, r_lo, r_hi, mr_lo, mr_hi, kl_u, kh_u in (
            ("rmst0_bound", r0_l, r0_h, mr0_l, mr0_h, "ctx_tier1_ub_arm0_score_lo", "ctx_tier1_ub_arm0_score_hi"),
            ("rmst1_bound", r1_l, r1_h, mr1_l, mr1_h, "ctx_tier1_ub_arm1_score_lo", "ctx_tier1_ub_arm1_score_hi"),
        ):
            ul_raw = ib.get(kl_u)
            uh_raw = ib.get(kh_u)
            if ul_raw is None or uh_raw is None:
                continue
            m_ul = float(np.mean(np.asarray(ul_raw, dtype=np.float64)))
            m_uh = float(np.mean(np.asarray(uh_raw, dtype=np.float64)))
            if h_exact is not None:
                c_ul = float(np.clip(m_ul, 0.0, float(h_exact)))
                c_uh = float(np.clip(m_uh, 0.0, float(h_exact)))
                if c_ul > c_uh:
                    c_ul, c_uh = mr_lo, mr_hi
                if abs(r_lo - c_ul) > tol_9 or abs(r_hi - c_uh) > tol_9:
                    raise ValueError(
                        f"Tier-1 {arm_lbl}={[r_lo, r_hi]} != reconstructed [{c_ul}, {c_uh}]"
                    )
            else:
                if m_ul > m_uh + tol_12:
                    if abs(r_lo - mr_lo) > tol_9 or abs(r_hi - mr_hi) > tol_9:
                        raise ValueError(f"Tier-1 inverted {arm_lbl} != manski_{arm_lbl}")
                else:
                    for mv_u, rv_u in ((m_ul, r_lo), (m_uh, r_hi)):
                        if abs(mv_u - rv_u) > tol_9:
                            at_0 = rv_u <= tol_9 and mv_u < 0.0
                            at_h = mv_u > rv_u + tol_9 and (h_lb - tol_9 <= rv_u <= h_ub + tol_9)
                            if not (at_0 or at_h):
                                raise ValueError(
                                    f"Tier-1 {arm_lbl} endpoint {rv_u} inconsistent with mean({kl_u}/{kh_u})={mv_u}"
                                )


def _validate_r9_semantic_domains(
    ex: Mapping[str, Any],
    *,
    n_ctx: int | None = None,
    a_ctx: np.ndarray | Sequence[int] | None = None,
    outcome_type: str | None = None,
    h_ref: float | None = None,
    strict_v3: bool = False,
    check_cross_field_rank: bool = False,
    allow_saved_model_summary: bool = False,
) -> None:
    """Enforce Audit #2b P1-06B & Audit #2c P0-03C/P1-02C semantic domains, ESS bounds, and OOF schemas."""
    # 1. Stacking weight maps: nonnegative finite simplex weights in [0, 1]
    for wk in (
        "prop_weights",
        "outcome_arm0_weights",
        "outcome_arm1_weights",
        "cate_weights",
        "riesz_weights_arm0",
        "riesz_weights_arm1",
    ):
        wm = ex.get(wk)
        if wm is None:
            continue
        if not isinstance(wm, Mapping):
            raise ValueError(f"extra.{wk} must be mapping or None")
        w_sum = 0.0
        for k_w, v_w in wm.items():
            if isinstance(v_w, (bool, np.bool_)) or not isinstance(v_w, (int, float, np.integer, np.floating)):
                raise ValueError(f"extra.{wk}[{k_w!r}] must be finite float, got {v_w!r}")
            fv = float(v_w)
            if (not math.isfinite(fv)) or fv < -1e-9 or fv > 1.0 + 1e-9:
                raise ValueError(f"extra.{wk}[{k_w!r}] must be in [0, 1], got {fv!r}")
            w_sum += fv
        if len(wm) > 0:
            if wk in ("riesz_weights_arm0", "riesz_weights_arm1"):
                if w_sum > 1.0 + 1e-4:
                    raise ValueError(f"extra.{wk} weight sum {w_sum} exceeds 1.0")
            else:
                if abs(w_sum - 1.0) > 1e-4:
                    raise ValueError(f"extra.{wk} simplex weight sum {w_sum} != 1.0")

    # 2. Feasibility metrics admissible domains, upper bounds, ratio identities & arm-count authentication (P1-02C)
    n_c_m: int | None = int(n_ctx) if n_ctx is not None else None
    n0_m: int | None = None
    n1_m: int | None = None
    feas = ex.get("feasibility")
    if isinstance(feas, Mapping):
        fm = feas.get("metrics")
        if isinstance(fm, Mapping):
            for ik in ("n_ctx", "n0", "n1", "d_manual_varying"):
                iv = fm.get(ik)
                if iv is not None:
                    if isinstance(iv, (bool, np.bool_)) or not isinstance(iv, (int, np.integer)) or int(iv) < 0:
                        raise ValueError(f"feasibility.metrics.{ik} must be non-negative int, got {iv!r}")
            if fm.get("n_ctx") is not None:
                n_c_m = int(fm["n_ctx"])
            if fm.get("n0") is not None:
                n0_m = int(fm["n0"])
            if fm.get("n1") is not None:
                n1_m = int(fm["n1"])
            if fm.get("n_ctx") is not None and fm.get("n0") is not None and fm.get("n1") is not None:
                if int(fm["n0"]) + int(fm["n1"]) != int(fm["n_ctx"]):
                    raise ValueError(
                        f"feasibility.metrics n0+n1 ({int(fm['n0']) + int(fm['n1'])}) != n_ctx ({int(fm['n_ctx'])})"
                    )
                if n_ctx is not None and int(fm["n_ctx"]) != int(n_ctx):
                    raise ValueError(f"feasibility.metrics.n_ctx={fm['n_ctx']} != n_ctx={n_ctx}")
            if a_ctx is not None:
                a_fm = np.asarray(a_ctx, dtype=np.int64).reshape(-1)
                exp_n_a = int(a_fm.size)
                exp_n0_a = int(np.sum(a_fm == 0))
                exp_n1_a = int(np.sum(a_fm == 1))
                if fm.get("n_ctx") is not None and int(fm["n_ctx"]) != exp_n_a:
                    raise ValueError(f"feasibility.metrics.n_ctx={fm['n_ctx']} != len(a_ctx)={exp_n_a}")
                if fm.get("n0") is not None and int(fm["n0"]) != exp_n0_a:
                    raise ValueError(f"feasibility.metrics.n0={fm['n0']} != sum(a_ctx==0)={exp_n0_a}")
                if fm.get("n1") is not None and int(fm["n1"]) != exp_n1_a:
                    raise ValueError(f"feasibility.metrics.n1={fm['n1']} != sum(a_ctx==1)={exp_n1_a}")
                if n_c_m is None:
                    n_c_m = exp_n_a
                if n0_m is None:
                    n0_m = exp_n0_a
                if n1_m is None:
                    n1_m = exp_n1_a
            for nn_k in (
                "effective_rank",
                "p_eff_over_n_min",
                "ess_arm0",
                "ess_arm1",
                "ess_raw_loo1_arm0",
                "ess_raw_loo1_arm1",
                "ess_rmst_arm0",
                "ess_rmst_arm1",
                "n_eff_cate_overlap",
                "cate_mdes_oracle_1dof_lb",
                "cate_oof_dr_blp_se",
                "cate_oof_rob_blp_se",
            ):
                vv = fm.get(nn_k)
                if vv is not None:
                    if isinstance(vv, (bool, np.bool_)) or not isinstance(vv, (int, float, np.integer, np.floating)):
                        raise ValueError(f"feasibility.metrics.{nn_k} must be finite float >= 0, got {vv!r}")
                    fv = float(vv)
                    if (not math.isfinite(fv)) or fv < 0.0:
                        raise ValueError(f"feasibility.metrics.{nn_k} must be finite >= 0, got {fv!r}")
            for u01_k in (
                "global_treat_p",
                "global_shared_conf_p",
                "ess_ratio_arm0",
                "ess_ratio_arm1",
                "ess_raw_loo1_ratio_arm0",
                "ess_raw_loo1_ratio_arm1",
                "max_weight_share_arm0",
                "max_weight_share_arm1",
            ):
                vv = fm.get(u01_k)
                if vv is not None:
                    if isinstance(vv, (bool, np.bool_)) or not isinstance(vv, (int, float, np.integer, np.floating)):
                        raise ValueError(f"feasibility.metrics.{u01_k} must be finite float in [0, 1], got {vv!r}")
                    fv = float(vv)
                    if (not math.isfinite(fv)) or fv < -1e-9 or fv > 1.0 + 1e-9:
                        raise ValueError(f"feasibility.metrics.{u01_k} must be in [0, 1], got {fv!r}")
            for fin_k in ("cate_oof_dr_blp_slope", "cate_oof_rob_blp_slope"):
                vv = fm.get(fin_k)
                if vv is not None:
                    if isinstance(vv, (bool, np.bool_)) or not isinstance(vv, (int, float, np.integer, np.floating)) or not math.isfinite(float(vv)):
                        raise ValueError(f"feasibility.metrics.{fin_k} must be finite float, got {vv!r}")

            # Audit #2c P1-02C / Audit #2d P1-02D: Sharp Cauchy-Schwarz ESS & leverage bounds,
            # ratio identities, ESS >= 1.0 lower bound, and paired presence checks per arm.
            for arm_idx, n_a in ((0, n0_m), (1, n1_m)):
                if n_a is None:
                    continue
                ess_k = f"ess_arm{arm_idx}"
                rat_k = f"ess_ratio_arm{arm_idx}"
                loo_k = f"ess_raw_loo1_arm{arm_idx}"
                lrat_k = f"ess_raw_loo1_ratio_arm{arm_idx}"
                rmst_k = f"ess_rmst_arm{arm_idx}"
                lmax_k = f"max_weight_share_arm{arm_idx}"
                ess_v = fm.get(ess_k)
                rat_v = fm.get(rat_k)
                loo_v = fm.get(loo_k)
                lrat_v = fm.get(lrat_k)
                rmst_v = fm.get(rmst_k)
                lmax_v = fm.get(lmax_k)
                if rat_v is not None and ess_v is None:
                    raise ValueError(
                        f"feasibility.metrics.{rat_k} cannot be non-None when {ess_k} is None"
                    )
                if lrat_v is not None and loo_v is None:
                    raise ValueError(
                        f"feasibility.metrics.{lrat_k} cannot be non-None when {loo_k} is None"
                    )
                if lmax_v is not None and ess_v is None:
                    raise ValueError(
                        f"feasibility.metrics.{lmax_k} cannot be non-None when {ess_k} is None"
                    )
                if strict_v3:
                    if ess_v is not None and rat_v is None:
                        raise ValueError(
                            f"feasibility.metrics.{rat_k} must be non-None when {ess_k} is present"
                        )
                    if loo_v is not None and lrat_v is None:
                        raise ValueError(
                            f"feasibility.metrics.{lrat_k} must be non-None when {loo_k} is present"
                        )
                if ess_v is not None:
                    ef = float(ess_v)
                    if ef != 0.0 and ef < 1.0 - 1e-6:
                        raise ValueError(
                            f"feasibility.metrics.{ess_k}={ef} violates positive Kish ESS >= 1.0 lower bound"
                        )
                    if n_a > 0:
                        ess_k_min = _min_clipped_ipw_ess(n_a, 1e4)
                        if ef < ess_k_min - 1e-9:
                            raise ValueError(
                                f"feasibility.metrics.{ess_k}={ef} below clipped-IPW Kantorovich lower bound "
                                f"{ess_k_min:.6f} for n{arm_idx}={n_a}"
                            )
                    cap_a = 1e-9 if n_a == 0 else float(n_a) + 1e-6
                    if ef > cap_a:
                        raise ValueError(f"feasibility.metrics.{ess_k}={ef} exceeds n{arm_idx}={n_a}")
                    if rat_v is not None:
                        exp_r = (ef / float(n_a)) if n_a > 0 else 0.0
                        if abs(float(rat_v) - exp_r) > 1e-5:
                            raise ValueError(
                                f"feasibility.metrics.{rat_k}={float(rat_v)} != {ess_k}/n{arm_idx}={exp_r}"
                            )
                    if lmax_v is not None and n_a > 0:
                        lm = float(lmax_v)
                        m_k_max = _max_clipped_ipw_share(n_a, 1e4)
                        if lm > m_k_max + 1e-9:
                            raise ValueError(
                                f"feasibility.metrics.{lmax_k}={lm} exceeds clipped-IPW upper bound "
                                f"{m_k_max:.6f} for n{arm_idx}={n_a}"
                            )
                        if ef > 0.0:
                            if lm < (1.0 / float(n_a)) - 1e-6:
                                raise ValueError(
                                    f"feasibility.metrics.{lmax_k}={lm} < 1/n{arm_idx}={1.0 / float(n_a)}"
                                )
                            if lm < (1.0 / ef) - 1e-6:
                                raise ValueError(
                                    f"feasibility.metrics.{lmax_k}={lm} < 1/{ess_k}={1.0 / ef}"
                                )
                            # Sharp Cauchy-Schwarz upper bound: ESS <= 1 / (m^2 + (1-m)^2/(n-1)) for n >= 2
                            if n_a == 1:
                                if abs(lm - 1.0) > 1e-6 or abs(ef - 1.0) > 1e-5:
                                    raise ValueError(
                                        f"feasibility.metrics.{ess_k}/{lmax_k} invalid for singleton n{arm_idx}=1"
                                    )
                            else:
                                den_hi = lm * lm + ((1.0 - lm) * (1.0 - lm)) / float(n_a - 1)
                                ess_hi = 1.0 / max(den_hi, 1e-18)
                                if ef > ess_hi + 1e-4 * max(1.0, ess_hi):
                                    raise ValueError(
                                        f"feasibility.metrics.{ess_k}={ef} exceeds sharp Cauchy-Schwarz "
                                        f"bound {ess_hi:.6f} for (n{arm_idx}={n_a}, {lmax_k}={lm})"
                                    )
                            # Exact joint clipped-IPW (ESS, max_weight_share) Kantorovich lower bound (P2-05F)
                            ess_lo = _min_clipped_ipw_ess_for_share(n_a, lm, 1e4)
                            if ef < ess_lo - 1e-6 * max(1.0, ess_lo):
                                raise ValueError(
                                    f"feasibility.metrics.{ess_k}={ef} below exact clipped-IPW Kantorovich "
                                    f"lower bound {ess_lo:.6f} for (n{arm_idx}={n_a}, {lmax_k}={lm})"
                                )
                        elif abs(lm - 1.0) > 1e-6:
                            raise ValueError(
                                f"feasibility.metrics.{lmax_k}={lm} must be 1.0 when {ess_k}==0"
                            )
                n_loo = n_a if n_a <= 2 else (n_a - 1)
                if loo_v is not None:
                    lf = float(loo_v)
                    if lf != 0.0 and lf < 1.0 - 1e-6:
                        raise ValueError(
                            f"feasibility.metrics.{loo_k}={lf} violates positive Kish ESS >= 1.0 lower bound"
                        )
                    if n_loo > 0:
                        loo_k_min = _min_clipped_ipw_ess(n_loo, 1e4)
                        if lf < loo_k_min - 1e-9:
                            raise ValueError(
                                f"feasibility.metrics.{loo_k}={lf} below clipped-IPW Kantorovich lower bound "
                                f"{loo_k_min:.6f} for n_loo={n_loo}"
                            )
                    cap_loo = 1e-9 if n_loo == 0 else float(n_loo) + 1e-6
                    if lf > cap_loo:
                        raise ValueError(
                            f"feasibility.metrics.{loo_k}={lf} exceeds eligible LOO-1 arm size {n_loo}"
                        )
                    if lrat_v is not None:
                        exp_rl = (lf / float(n_loo)) if n_loo > 0 else 0.0
                        if abs(float(lrat_v) - exp_rl) > 1e-5:
                            raise ValueError(
                                f"feasibility.metrics.{lrat_k}={float(lrat_v)} != {loo_k}/{n_loo}={exp_rl}"
                            )
                if rmst_v is not None:
                    rf_m = float(rmst_v)
                    if rf_m != 0.0 and rf_m < 1.0 - 1e-6:
                        raise ValueError(
                            f"feasibility.metrics.{rmst_k}={rf_m} violates positive Kish ESS >= 1.0 lower bound"
                        )
                    cap_r = 1e-9 if n_a == 0 else float(n_a) + 1e-6
                    if rf_m > cap_r:
                        raise ValueError(f"feasibility.metrics.{rmst_k}={rf_m} exceeds n{arm_idx}={n_a}")

            # AM-GM overlap bound: n_eff_cate_overlap = sum(e*(1-e)) <= 0.25 * n_ctx (v3/validate); <= n_ctx on legacy v2
            if n_c_m is not None and fm.get("n_eff_cate_overlap") is not None:
                ne_f = float(fm["n_eff_cate_overlap"])
                cap_ne = (0.25 * float(n_c_m)) if strict_v3 else float(n_c_m)
                if ne_f > cap_ne + 1e-6:
                    raise ValueError(
                        f"feasibility.metrics.n_eff_cate_overlap={ne_f} exceeds admissible upper bound {cap_ne}"
                    )

            # Effective rank (>= 1 when nonzero for PSD spectrum) and p_eff_over_n_min bounds & exact ratio identity
            if fm.get("effective_rank") is not None:
                rk_chk = float(fm["effective_rank"])
                if rk_chk != 0.0 and rk_chk < 1.0 - 1e-6:
                    raise ValueError(
                        f"feasibility.metrics.effective_rank={rk_chk} violates nonzero PSD effective rank >= 1.0"
                    )
            if n_c_m is not None and fm.get("d_manual_varying") is not None and fm.get("effective_rank") is not None:
                dv_m = int(fm["d_manual_varying"])
                max_rk = float(min(max(n_c_m - 1, 0), dv_m)) if n_c_m > 0 else 0.0
                rk_f = float(fm["effective_rank"])
                if rk_f > max_rk + 1e-6:
                    raise ValueError(
                        f"feasibility.metrics.effective_rank={rk_f} exceeds min(n_ctx-1, d_manual_varying)={max_rk}"
                    )
                if fm.get("p_eff_over_n_min") is not None and n0_m is not None and n1_m is not None:
                    n_min_m = max(min(n0_m, n1_m), 1)
                    pf_f = float(fm["p_eff_over_n_min"])
                    if pf_f > (max_rk / float(n_min_m)) + 1e-6:
                        raise ValueError(
                            f"feasibility.metrics.p_eff_over_n_min={pf_f} exceeds max_rank/n_min={max_rk / float(n_min_m)}"
                        )
                    if check_cross_field_rank or strict_v3:
                        exp_pf = rk_f / float(n_min_m)
                        if abs(pf_f - exp_pf) > 1e-5:
                            raise ValueError(
                                f"feasibility.metrics.p_eff_over_n_min={pf_f} != effective_rank/max(min(n0,n1),1)={exp_pf}"
                            )

    # 3. Top-level nonnegative / finite / bounded diagnostic scalars + ESS support & >= 1.0 / Kantorovich bounds
    for d_nn in (
        "balance_max_smd",
        "riesz_ess_arm0",
        "riesz_ess_arm1",
        "nu_ipw",
        "ess_ate_harmonic_diag",
        "n_text_num_neural_cols_mean",
    ):
        vv = ex.get(d_nn)
        if vv is not None:
            if isinstance(vv, (bool, np.bool_)) or not isinstance(vv, (int, float, np.integer, np.floating)):
                raise ValueError(f"extra.{d_nn} must be finite float >= 0, got {vv!r}")
            fv = float(vv)
            if (not math.isfinite(fv)) or fv < 0.0:
                raise ValueError(f"extra.{d_nn} must be finite >= 0, got {fv!r}")
            if d_nn in ("riesz_ess_arm0", "riesz_ess_arm1", "nu_ipw") and (fv != 0.0 and fv < 1.0 - 1e-6):
                raise ValueError(f"extra.{d_nn}={fv} violates positive Kish ESS >= 1.0 lower bound")
    if n0_m is not None and ex.get("riesz_ess_arm0") is not None:
        r0_f = float(ex["riesz_ess_arm0"])
        if r0_f > (1e-9 if n0_m == 0 else float(n0_m) + 1e-6):
            raise ValueError(f"extra.riesz_ess_arm0={r0_f} exceeds n0={n0_m}")
        if n0_m > 0 and r0_f < _min_clipped_ipw_ess(n0_m, 1e4) - 1e-9:
            raise ValueError(f"extra.riesz_ess_arm0={r0_f} below clipped-weight Kantorovich lower bound for n0={n0_m}")
    if n1_m is not None and ex.get("riesz_ess_arm1") is not None:
        r1_f = float(ex["riesz_ess_arm1"])
        if r1_f > (1e-9 if n1_m == 0 else float(n1_m) + 1e-6):
            raise ValueError(f"extra.riesz_ess_arm1={r1_f} exceeds n1={n1_m}")
        if n1_m > 0 and r1_f < _min_clipped_ipw_ess(n1_m, 1e4) - 1e-9:
            raise ValueError(f"extra.riesz_ess_arm1={r1_f} below clipped-weight Kantorovich lower bound for n1={n1_m}")
    if n_c_m is not None and ex.get("nu_ipw") is not None:
        nu_f = float(ex["nu_ipw"])
        if nu_f > (1e-9 if n_c_m == 0 else float(n_c_m) + 1e-6):
            raise ValueError(f"extra.nu_ipw={nu_f} exceeds n_ctx={n_c_m}")
        if n_c_m > 0 and nu_f < _min_clipped_ipw_ess(n_c_m, 1e4) - 1e-9:
            raise ValueError(f"extra.nu_ipw={nu_f} below clipped-weight Kantorovich lower bound for n_ctx={n_c_m}")
    if n_c_m is not None and ex.get("ess_ate_harmonic_diag") is not None:
        if float(ex["ess_ate_harmonic_diag"]) > (1e-9 if n_c_m == 0 else float(n_c_m) + 1e-6):
            raise ValueError(
                f"extra.ess_ate_harmonic_diag={float(ex['ess_ate_harmonic_diag'])} exceeds n_ctx={n_c_m}"
            )
    if strict_v3 and n_c_m is not None:
        for ctx_p_k in ("ctx_mu0_proj", "ctx_mu1_proj", "ctx_cate_proj"):
            cp_v = ex.get(ctx_p_k)
            if cp_v is not None and len(cp_v) != n_c_m:
                raise ValueError(f"extra.{ctx_p_k} length {len(cp_v)} != feasibility.metrics.n_ctx {n_c_m}")
    for d_fin in (
        "riesz_balance_residual_arm0",
        "riesz_balance_residual_arm1",
        "riesz_sum_inv_median_dev",
        "riesz_sum_inv_max_dev",
    ):
        vv = ex.get(d_fin)
        if vv is not None:
            if isinstance(vv, (bool, np.bool_)) or not isinstance(vv, (int, float, np.integer, np.floating)):
                raise ValueError(f"extra.{d_fin} must be finite float, got {vv!r}")
            if not math.isfinite(float(vv)):
                raise ValueError(f"extra.{d_fin} must be finite, got {vv!r}")
    pcr = ex.get("propensity_clip_rate")
    if pcr is not None:
        if isinstance(pcr, (bool, np.bool_)) or not isinstance(pcr, (int, float, np.integer, np.floating)):
            raise ValueError(f"extra.propensity_clip_rate must be finite float in [0, 1], got {pcr!r}")
        if (not math.isfinite(float(pcr))) or float(pcr) < -1e-9 or float(pcr) > 1.0 + 1e-9:
            raise ValueError(f"extra.propensity_clip_rate out of [0, 1]: {pcr!r}")

    # 4. Closed parent OOF schema + finite non-negative krogh_vedelsby_bag_amb_unit
    oof_raw = ex.get("oof_selection")
    if isinstance(oof_raw, Mapping):
        extra_oof_keys = set(oof_raw.keys()) - _R9_OOF_ALLOWED_PARENT_KEYS
        if extra_oof_keys:
            raise ValueError(f"Unexpected parent keys in oof_selection: {sorted(extra_oof_keys)}")
        if "krogh_vedelsby_bag_amb_unit" in oof_raw and oof_raw["krogh_vedelsby_bag_amb_unit"] is not None:
            bv = oof_raw["krogh_vedelsby_bag_amb_unit"]
            if isinstance(bv, (bool, np.bool_)) or not isinstance(bv, (int, float, np.integer, np.floating)):
                raise ValueError(f"oof_selection.krogh_vedelsby_bag_amb_unit must be finite float >= 0, got {bv!r}")
            if (not math.isfinite(float(bv))) or float(bv) < 0.0:
                raise ValueError(f"oof_selection.krogh_vedelsby_bag_amb_unit must be finite >= 0, got {bv!r}")

    # 5. Audit #2c P0-03C / Audit #2d-2e P1-01D & P1-01E: Enforce COMPLETE structural evidence
    # presence, scale-invariant tolerances, physical horizon bounds, and 100% validate() <-> strict v3 parity.
    if strict_v3 and bool(ex.get("abstained", False)):
        ib_raw = ex.get("identification_bounds")
        if not isinstance(ib_raw, Mapping):
            if outcome_type in ("binary", "rmst") or any(
                ex.get(ak) is not None for ak in ("ate_bound_low", "ate_bound_high", "manski_ate_bound")
            ):
                raise ValueError("Abstained R9 bounded prediction requires non-None identification_bounds mapping")
        if isinstance(ib_raw, Mapping):
            reg_v = ib_raw.get("regime")
            has_any_bounded = any(
                ib_raw.get(bk) is not None
                for bk in (
                    "manski_ate_bound",
                    "manski_ate_ci_bound",
                    "stratified_ate_bound",
                    "stratified_ate_ci_bound",
                    "identified_set_ci_bound",
                    "rmst0_bound",
                    "rmst1_bound",
                    "manski_rmst0_bound",
                    "manski_rmst1_bound",
                    "ate_bound_low",
                    "ate_bound_high",
                    "bound_width_manski",
                    "bound_width_stratified",
                    "bound_width_ci",
                    "width_reduction_vs_manski",
                    "pre_fallback_ate_bound",
                    "pre_fallback_arm0_bound",
                    "pre_fallback_arm1_bound",
                    "tier1_ub_ate_bound",
                    "ctx_arm0_score_lo",
                    "ctx_arm0_score_hi",
                    "ctx_arm1_score_lo",
                    "ctx_arm1_score_hi",
                    "ctx_targ_weights_arm0",
                    "ctx_targ_weights_arm1",
                    "ctx_row_t_max_arm0",
                    "ctx_row_t_max_arm1",
                    "ctx_row_horizon_class_arm0",
                    "ctx_row_horizon_class_arm1",
                    "fold_arm_tr_support_metrics",
                )
            ) or any(ex.get(ak) is not None for ak in ("ate_bound_low", "ate_bound_high", "manski_ate_bound"))
            is_bounded_ib = bool(
                has_any_bounded
                or (reg_v == "C")
                or (outcome_type in ("binary", "rmst"))
            )
            if is_bounded_ib and reg_v not in ("A", "B", "C"):
                raise ValueError(
                    f"Abstained bounded R9 prediction requires identification_bounds.regime in {{'A','B','C'}}, got {reg_v!r}"
                )
            if reg_v in ("A", "B", "C"):
                # Common mandatory fold provenance & support masks across ALL abstained regimes (continuous & bounded!)
                req_prov_scalar = (
                    "n_folds_effective",
                    "fold_split_seed_effective",
                    "fold_arm_supported_counts",
                    "fold_demoted_arms",
                )
                req_prov_ctx = (
                    "ctx_supported_mask_arm0",
                    "ctx_supported_mask_arm1",
                    "ctx_fold_ids",
                )
                for req_prov in req_prov_scalar:
                    if ib_raw.get(req_prov) is None:
                        raise ValueError(
                            f"Abstained Regime {reg_v} unconditionally requires identification_bounds.{req_prov} non-None"
                        )
                cm0_v = ib_raw.get("ctx_supported_mask_arm0")
                cm1_v = ib_raw.get("ctx_supported_mask_arm1")
                cf_v = ib_raw.get("ctx_fold_ids")
                has_ctx_masks = all(v is not None for v in (cm0_v, cm1_v, cf_v))
                if not allow_saved_model_summary:
                    for req_prov in req_prov_ctx:
                        if ib_raw.get(req_prov) is None:
                            raise ValueError(
                                f"Abstained Regime {reg_v} unconditionally requires identification_bounds.{req_prov} non-None"
                            )
                elif any(v is not None for v in (cm0_v, cm1_v, cf_v)) and not has_ctx_masks:
                    raise ValueError(
                        "ctx_supported_mask_arm0, ctx_supported_mask_arm1, and ctx_fold_ids must be all present or all None"
                    )
                n_f_v = ib_raw["n_folds_effective"]
                if isinstance(n_f_v, bool) or not isinstance(n_f_v, int) or n_f_v < 1:
                    raise ValueError("identification_bounds.n_folds_effective must be positive int")
                fc_v = ib_raw["fold_arm_supported_counts"]
                fd_v = ib_raw["fold_demoted_arms"]
                sm0_v = float(ib_raw.get("supported_mass_arm0", -1.0))
                sm1_v = float(ib_raw.get("supported_mass_arm1", -1.0))
                if not (math.isfinite(sm0_v) and -1e-9 <= sm0_v <= 1.0 + 1e-9 and math.isfinite(sm1_v) and -1e-9 <= sm1_v <= 1.0 + 1e-9):
                    raise ValueError("identification_bounds.supported_mass_arm0/1 out of [0, 1]")
                n_ib: int | None = None
                m0_arr: np.ndarray | None = None
                m1_arr: np.ndarray | None = None
                uniq_cf: list[int] = []
                if has_ctx_masks:
                    if not (isinstance(cm0_v, (list, tuple)) and isinstance(cm1_v, (list, tuple)) and isinstance(cf_v, (list, tuple))):
                        raise ValueError("ctx_supported_mask_arm0/1 and ctx_fold_ids must be lists")
                    n_ib = len(cf_v)
                    if n_ib == 0 or len(cm0_v) != n_ib or len(cm1_v) != n_ib:
                        raise ValueError("ctx_supported_mask_arm0/1 and ctx_fold_ids must have equal positive length")
                    if n_c_m is not None and n_ib != n_c_m:
                        raise ValueError(f"ctx_fold_ids length {n_ib} != n_ctx {n_c_m}")
                    if n_f_v != len(set(cf_v)):
                        raise ValueError("identification_bounds.n_folds_effective inconsistent with ctx_fold_ids")
                    m0_arr = np.asarray(cm0_v, dtype=bool)
                    m1_arr = np.asarray(cm1_v, dtype=bool)
                    if abs(sm0_v - float(np.mean(m0_arr))) > 1e-9 or abs(sm1_v - float(np.mean(m1_arr))) > 1e-9:
                        raise ValueError("identification_bounds.supported_mass_arm0/1 inconsistent with ctx_supported_mask_arm0/1")
                    uniq_cf = sorted(set(cf_v))
                    if len(fc_v) != len(uniq_cf) or len(fd_v) != len(uniq_cf):
                        raise ValueError("fold_arm_supported_counts/fold_demoted_arms length != unique(ctx_fold_ids)")
                    cf_arr = np.asarray(cf_v, dtype=np.int64)
                    for fi_u, fv_u in enumerate(uniq_cf):
                        f_mask = cf_arr == fv_u
                        c0_exp = int(np.sum(m0_arr[f_mask]))
                        c1_exp = int(np.sum(m1_arr[f_mask]))
                        if int(fc_v[fi_u][0]) != c0_exp or int(fc_v[fi_u][1]) != c1_exp:
                            raise ValueError("fold_arm_supported_counts inconsistent with ctx_supported_mask_arm0/1 & ctx_fold_ids")
                        for arm_fd in (0, 1):
                            if bool(fd_v[fi_u][arm_fd]) and int(fc_v[fi_u][arm_fd]) != 0:
                                raise ValueError(
                                    f"fold_demoted_arms[{fi_u}][{arm_fd}]=True requires supported count == 0"
                                )
                else:
                    if len(fc_v) != n_f_v or len(fd_v) != n_f_v:
                        raise ValueError("fold_arm_supported_counts/fold_demoted_arms length != n_folds_effective")
                    for fi_u in range(n_f_v):
                        for arm_fd in (0, 1):
                            if bool(fd_v[fi_u][arm_fd]) and int(fc_v[fi_u][arm_fd]) != 0:
                                raise ValueError(
                                    f"fold_demoted_arms[{fi_u}][{arm_fd}]=True requires supported count == 0"
                                )
                if not is_bounded_ib:
                    # Unbounded continuous abstention (Regime A or B): all bounded/fallback flags must be False/None
                    if bool(ib_raw.get("crossover_fallback", False)) or bool(ib_raw.get("degenerate_fallback", False)):
                        raise ValueError("Continuous abstention requires crossover_fallback=False and degenerate_fallback=False")
                    if reg_v == "A":
                        if m0_arr is not None and m1_arr is not None and (any(m0_arr) or any(m1_arr)):
                            raise ValueError("Continuous Regime A requires ctx_supported_mask_arm0/1 all False")
                        if sm0_v > 1e-12 or sm1_v > 1e-12:
                            raise ValueError("Continuous Regime A requires supported_mass_arm0/1 == 0.0")
                    return

                for req_bnd in (
                    "manski_ate_bound",
                    "manski_ate_ci_bound",
                    "identified_set_ci_bound",
                    "ate_bound_low",
                    "ate_bound_high",
                    "bound_width_manski",
                    "bound_width_ci",
                ):
                    if ib_raw.get(req_bnd) is None:
                        raise ValueError(
                            f"Abstained bounded Regime {reg_v} unconditionally requires identification_bounds.{req_bnd} non-None"
                        )
                # Manski & identified-set CI parsing
                mb_v = ib_raw["manski_ate_bound"]
                mci_v = ib_raw["manski_ate_ci_bound"]
                id_v = ib_raw["identified_set_ci_bound"]
                if not (
                    isinstance(mb_v, (list, tuple)) and len(mb_v) == 2
                    and isinstance(mci_v, (list, tuple)) and len(mci_v) == 2
                    and isinstance(id_v, (list, tuple)) and len(id_v) == 2
                ):
                    raise ValueError("manski_ate_bound, manski_ate_ci_bound, and identified_set_ci_bound must be 2-element [lo, hi]")
                m_lo, m_hi = float(mb_v[0]), float(mb_v[1])
                mc_lo, mc_hi = float(mci_v[0]), float(mci_v[1])
                id_lo, id_hi = float(id_v[0]), float(id_v[1])
                if not (
                    math.isfinite(m_lo) and math.isfinite(m_hi)
                    and math.isfinite(mc_lo) and math.isfinite(mc_hi)
                    and math.isfinite(id_lo) and math.isfinite(id_hi)
                ):
                    raise ValueError("manski / identified_set bounds must be finite")
                w_m = m_hi - m_lo

                # Audit #2e P1-01E: Compute scale-invariant physical horizon bounds [h_lb, h_ub] strictly
                # from bounded physical quantities (0.5*w_m <= H <= w_m; NEVER max(s0h_d), NEVER unhalved w_m,
                # and ZERO max(1.0, ...) floor so H=1e-14/1e-30 validates cleanly!).
                phys_vals: list[float] = [
                    0.5 * max(w_m, 0.0),
                    abs(m_lo), abs(m_hi),
                    abs(mc_lo), abs(mc_hi),
                    0.5 * max(mc_hi - mc_lo, 0.0),
                    abs(id_lo), abs(id_hi),
                    0.5 * max(id_hi - id_lo, 0.0),
                ]
                for b_ate_k in ("stratified_ate_bound", "stratified_ate_ci_bound", "pre_fallback_ate_bound", "tier1_ub_ate_bound"):
                    bv_p = ib_raw.get(b_ate_k)
                    if isinstance(bv_p, (list, tuple)) and len(bv_p) == 2:
                        b0_f, b1_f = float(bv_p[0]), float(bv_p[1])
                        if math.isfinite(b0_f) and math.isfinite(b1_f):
                            phys_vals.extend([abs(b0_f), abs(b1_f), 0.5 * max(b1_f - b0_f, 0.0)])
                for b_arm_k in (
                    "pre_fallback_arm0_bound", "pre_fallback_arm1_bound",
                    "rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound",
                ):
                    bv_a = ib_raw.get(b_arm_k)
                    if isinstance(bv_a, (list, tuple)) and len(bv_a) == 2:
                        b0_f, b1_f = float(bv_a[0]), float(bv_a[1])
                        if math.isfinite(b0_f) and math.isfinite(b1_f):
                            phys_vals.extend([max(b0_f, 0.0), max(b1_f, 0.0)])
                for tk_p in ("ctx_row_t_max_arm0", "ctx_row_t_max_arm1"):
                    tv_p = ib_raw.get(tk_p)
                    if tv_p is not None and len(tv_p) > 0:
                        t_arr_p = np.asarray(tv_p, dtype=np.float64)
                        if np.all(np.isfinite(t_arr_p)):
                            phys_vals.append(max(float(np.max(t_arr_p)), 0.0))
                h_lb = max(phys_vals) if phys_vals else 0.0
                if h_ref is not None and math.isfinite(float(h_ref)) and float(h_ref) > 0.0:
                    h_exact: float | None = float(h_ref)
                    h_lb_eff = float(h_ref)
                    h_ub_eff = float(h_ref)
                else:
                    h_exact = None
                    if outcome_type == "binary":
                        h_exact = 1.0
                    elif reg_v == "B" and ib_raw.get("rmst0_bound") is None:
                        f_tr_chk = ib_raw.get("fold_arm_tr_support_metrics")
                        if isinstance(f_tr_chk, (list, tuple)) and all(
                            isinstance(pr, (list, tuple))
                            and all(isinstance(md, Mapping) and md.get("km_g_h_tr") is None for md in pr)
                            for pr in f_tr_chk
                        ):
                            h_exact = 1.0
                    elif reg_v == "C" and m0_arr is not None and m1_arr is not None and n_ib is not None:
                        tm_exact_vals: list[float] = []
                        for tk_e, ck_e, cm_e in (
                            ("ctx_row_t_max_arm0", "ctx_row_horizon_class_arm0", m0_arr),
                            ("ctx_row_t_max_arm1", "ctx_row_horizon_class_arm1", m1_arr),
                        ):
                            tv_e = ib_raw.get(tk_e)
                            cv_e = ib_raw.get(ck_e)
                            if tv_e is not None and cv_e is not None and len(tv_e) == n_ib and len(cv_e) == n_ib:
                                ta_e = np.asarray(tv_e, dtype=np.float64)
                                ca_e = np.asarray(cv_e, dtype=np.int64)
                                c2_m = cm_e | (ca_e == 2)
                                if np.any(c2_m) and np.all(np.isfinite(ta_e[c2_m])):
                                    tm_exact_vals.extend(ta_e[c2_m].tolist())
                        if tm_exact_vals:
                            h_c2_min = min(tm_exact_vals)
                            h_c2_max = max(tm_exact_vals)
                            if h_c2_max > 0.0 and (h_c2_max - h_c2_min) <= 1e-12 * h_c2_max:
                                h_exact = float(h_c2_max)
                    if h_exact is not None:
                        h_lb_eff = h_exact
                        h_ub_eff = h_exact
                    else:
                        h_lb_eff = h_lb
                        h_ub_eff = max(w_m, h_lb)
                h_scale_d = h_exact if h_exact is not None else max(h_lb_eff, 1e-300)
                tol_9 = 1e-9 * h_scale_d
                tol_12 = 1e-12 * h_scale_d

                if m_lo > m_hi + tol_12 or mc_lo > m_lo + tol_9 or mc_hi < m_hi - tol_9:
                    raise ValueError("manski_ate_bound / manski_ate_ci_bound ordering invalid")
                if id_lo > id_hi + tol_12:
                    raise ValueError("identified_set_ci_bound reversed")
                if abs(float(ib_raw["bound_width_manski"]) - w_m) > tol_9:
                    raise ValueError("identification_bounds.bound_width_manski != manski_ate_bound[1] - manski_ate_bound[0]")
                # Top-level alias checks
                al_lo = float(ib_raw["ate_bound_low"])
                al_hi = float(ib_raw["ate_bound_high"])
                if ex.get("ate_bound_low") is not None and abs(float(ex["ate_bound_low"]) - al_lo) > tol_9:
                    raise ValueError("extra.ate_bound_low != identification_bounds.ate_bound_low")
                if ex.get("ate_bound_high") is not None and abs(float(ex["ate_bound_high"]) - al_hi) > tol_9:
                    raise ValueError("extra.ate_bound_high != identification_bounds.ate_bound_high")
                if ex.get("manski_ate_bound") is not None:
                    ex_mb = ex["manski_ate_bound"]
                    if abs(float(ex_mb[0]) - m_lo) > tol_9 or abs(float(ex_mb[1]) - m_hi) > tol_9:
                        raise ValueError("extra.manski_ate_bound != identification_bounds.manski_ate_bound")

                if reg_v == "A":
                    if (m0_arr is not None and any(m0_arr)) or (m1_arr is not None and any(m1_arr)) or sm0_v > 1e-12 or sm1_v > 1e-12:
                        raise ValueError("Regime A requires ctx_supported_mask_arm0/1 all False")
                    if not all(bool(d0) and bool(d1) for d0, d1 in fd_v):
                        raise ValueError("Regime A requires fold_demoted_arms all [True, True]")
                    if bool(ib_raw.get("crossover_fallback", False)) or bool(ib_raw.get("degenerate_fallback", False)):
                        raise ValueError("Regime A requires crossover_fallback=False and degenerate_fallback=False")
                    if id_lo > m_lo + tol_9 or id_hi < m_hi - tol_9:
                        raise ValueError("Regime A identified_set_ci_bound does not nest manski_ate_bound")
                    if abs(al_lo - m_lo) > tol_9 or abs(al_hi - m_hi) > tol_9:
                        raise ValueError("Regime A requires ate_bound_low/high == manski_ate_bound")
                    if abs(float(ib_raw["bound_width_ci"]) - (mc_hi - mc_lo)) > tol_9:
                        raise ValueError("Regime A requires bound_width_ci == manski_ate_ci_bound width")
                    for none_k in (
                        "stratified_ate_bound",
                        "stratified_ate_ci_bound",
                        "bound_width_stratified",
                        "width_reduction_vs_manski",
                        "pre_fallback_ate_bound",
                        "pre_fallback_arm0_bound",
                        "pre_fallback_arm1_bound",
                        "tier1_ub_ate_bound",
                        "ctx_arm0_score_lo",
                        "ctx_arm0_score_hi",
                        "ctx_arm1_score_lo",
                        "ctx_arm1_score_hi",
                        "ctx_tier1_ub_arm0_score_lo",
                        "ctx_tier1_ub_arm0_score_hi",
                        "ctx_tier1_ub_arm1_score_lo",
                        "ctx_tier1_ub_arm1_score_hi",
                        "ctx_targ_weights_arm0",
                        "ctx_targ_weights_arm1",
                        "ctx_row_t_max_arm0",
                        "ctx_row_t_max_arm1",
                        "ctx_row_horizon_class_arm0",
                        "ctx_row_horizon_class_arm1",
                        "fold_arm_tr_support_metrics",
                    ):
                        if ib_raw.get(none_k) is not None:
                            raise ValueError(f"Regime A requires identification_bounds.{none_k} is None")
                    _validate_rmst_arm_bounds(
                        ib_raw,
                        regime_v="A",
                        outcome_type=outcome_type,
                        h_exact=h_exact,
                        h_lb=h_lb_eff,
                        h_ub=h_ub_eff,
                        h_scale=h_scale_d,
                        n0_m=n0_m,
                        n1_m=n1_m,
                    )
                else:
                    # Regimes B and C
                    req_scalar_bc = (
                        "stratified_ate_bound",
                        "stratified_ate_ci_bound",
                        "bound_width_stratified",
                        "width_reduction_vs_manski",
                        "fold_arm_tr_support_metrics",
                        "pre_fallback_ate_bound",
                        "pre_fallback_arm0_bound",
                        "pre_fallback_arm1_bound",
                    )
                    req_ctx_bc = (
                        "ctx_arm0_score_lo",
                        "ctx_arm0_score_hi",
                        "ctx_arm1_score_lo",
                        "ctx_arm1_score_hi",
                        "ctx_targ_weights_arm0",
                        "ctx_targ_weights_arm1",
                    )
                    for req_k in req_scalar_bc:
                        if ib_raw.get(req_k) is None:
                            raise ValueError(
                                f"Abstained Regime {reg_v} unconditionally requires identification_bounds.{req_k} non-None"
                            )
                    has_ctx_bc_scores = all(ib_raw.get(k) is not None for k in req_ctx_bc)
                    if not allow_saved_model_summary:
                        for req_k in req_ctx_bc:
                            if ib_raw.get(req_k) is None:
                                raise ValueError(
                                    f"Abstained Regime {reg_v} unconditionally requires identification_bounds.{req_k} non-None"
                                )
                    elif any(ib_raw.get(k) is not None for k in req_ctx_bc) and not has_ctx_bc_scores:
                        raise ValueError("Regime B/C ctx_arm*_score_* and ctx_targ_weights_arm* must be all present or all None")
                    # Audit #2e P1-01D: Shared fold_arm_tr_support_metrics & fold_demoted_arms validation in strict v3!
                    f_tr_d = ib_raw["fold_arm_tr_support_metrics"]
                    _validate_fold_tr_support_metrics(
                        f_tr_d,
                        f_demoted=fd_v,
                        f_counts=fc_v,
                        cfolds=cf_v,
                        regime_tr=reg_v,
                        outcome_type=outcome_type,
                        is_r9_contract=True,
                        h_ref=h_exact,
                        h_ub=h_ub_eff,
                        h_scale=h_scale_d,
                        a_ctx=a_ctx,
                        n_arms=(n0_m, n1_m),
                    )
                    h_ks = (
                        "ctx_row_t_max_arm0",
                        "ctx_row_t_max_arm1",
                        "ctx_row_horizon_class_arm0",
                        "ctx_row_horizon_class_arm1",
                    )
                    has_ctx_h_ks = all(ib_raw.get(hk) is not None for hk in h_ks)
                    if reg_v == "C":
                        if not allow_saved_model_summary:
                            for hk in h_ks:
                                if ib_raw.get(hk) is None:
                                    raise ValueError(
                                        f"Abstained Regime C unconditionally requires identification_bounds.{hk} non-None"
                                    )
                        elif any(ib_raw.get(hk) is not None for hk in h_ks) and not has_ctx_h_ks:
                            raise ValueError("Regime C ctx_row_t_max/horizon_class vectors must be all present or all None")
                    else:
                        for hk in h_ks:
                            if ib_raw.get(hk) is not None:
                                raise ValueError(
                                    f"Abstained Regime B requires identification_bounds.{hk} is None"
                                )
                    cb_v = bool(ib_raw.get("crossover_fallback", False))
                    db_v = bool(ib_raw.get("degenerate_fallback", False))
                    t1_ctx_ks = (
                        "ctx_tier1_ub_arm0_score_lo",
                        "ctx_tier1_ub_arm0_score_hi",
                        "ctx_tier1_ub_arm1_score_lo",
                        "ctx_tier1_ub_arm1_score_hi",
                    )
                    t1_ks = ("tier1_ub_ate_bound", *t1_ctx_ks)
                    has_ctx_t1_scores = all(ib_raw.get(tk) is not None for tk in t1_ctx_ks)
                    if cb_v:
                        if ib_raw.get("tier1_ub_ate_bound") is None:
                            raise ValueError(
                                "crossover_fallback=True unconditionally requires identification_bounds.tier1_ub_ate_bound non-None"
                            )
                        if not allow_saved_model_summary:
                            for tk in t1_ctx_ks:
                                if ib_raw.get(tk) is None:
                                    raise ValueError(
                                        f"crossover_fallback=True unconditionally requires identification_bounds.{tk} non-None"
                                    )
                        elif any(ib_raw.get(tk) is not None for tk in t1_ctx_ks) and not has_ctx_t1_scores:
                            raise ValueError("ctx_tier1_ub_arm*_score_* vectors must be all present or all None")
                    else:
                        for tk in t1_ks:
                            if ib_raw.get(tk) is not None:
                                raise ValueError(
                                    f"crossover_fallback=False requires identification_bounds.{tk} is None"
                                )
                    # Internal stratified bound, nesting, width, reduction, and pre-fallback consistency
                    sb_v = ib_raw["stratified_ate_bound"]
                    sci_v = ib_raw["stratified_ate_ci_bound"]
                    pf_ate_v = ib_raw["pre_fallback_ate_bound"]
                    pf_a0_v = ib_raw["pre_fallback_arm0_bound"]
                    pf_a1_v = ib_raw["pre_fallback_arm1_bound"]
                    s_lo, s_hi = float(sb_v[0]), float(sb_v[1])
                    sc_lo, sc_hi = float(sci_v[0]), float(sci_v[1])
                    l_r, u_r = float(pf_ate_v[0]), float(pf_ate_v[1])
                    l0_r, u0_r = float(pf_a0_v[0]), float(pf_a0_v[1])
                    l1_r, u1_r = float(pf_a1_v[0]), float(pf_a1_v[1])
                    if s_lo > s_hi + tol_12 or sc_lo > s_lo + tol_9 or sc_hi < s_hi - tol_9:
                        raise ValueError("stratified_ate_bound / stratified_ate_ci_bound ordering invalid")
                    if id_lo > s_lo + tol_9 or id_hi < s_hi - tol_9 or id_lo > sc_lo + tol_9 or id_hi < sc_hi - tol_9:
                        raise ValueError("identified_set_ci_bound does not nest stratified_ate_bound/stratified_ate_ci_bound")
                    w_s = s_hi - s_lo
                    if abs(al_lo - s_lo) > tol_9 or abs(al_hi - s_hi) > tol_9:
                        raise ValueError("Regime B/C ate_bound_low/high != stratified_ate_bound")
                    if abs(float(ib_raw["bound_width_stratified"]) - w_s) > tol_9:
                        raise ValueError("identification_bounds.bound_width_stratified != stratified_ate_bound width")
                    if abs(float(ib_raw["bound_width_ci"]) - (sc_hi - sc_lo)) > tol_9:
                        raise ValueError("identification_bounds.bound_width_ci != stratified_ate_ci_bound width")
                    exp_red = (w_m - w_s) / max(w_m, 1e-12) if w_m > 1e-12 * h_scale_d else 0.0
                    if abs(float(ib_raw["width_reduction_vs_manski"]) - exp_red) > 1e-9:
                        raise ValueError("identification_bounds.width_reduction_vs_manski inconsistent with widths")
                    # Reconstruct fallback flags using actual horizon scale (ZERO 1.0 floor -> H=1e-14/1e-30 PASS!)
                    if m0_arr is not None and m1_arr is not None:
                        zero_unsup_d = bool(np.all(m0_arr) and np.all(m1_arr))
                    else:
                        zero_unsup_d = bool(sm0_v >= 1.0 - 1e-12 and sm1_v >= 1.0 - 1e-12)
                    eps_lo_d = 1e-12 * h_lb_eff
                    eps_hi_d = 1e-12 * h_ub_eff
                    raw_bad_lo = bool((u_r <= l_r + eps_lo_d) or (u0_r < l0_r) or (u1_r < l1_r))
                    raw_bad_hi = bool((u_r <= l_r + eps_hi_d) or (u0_r < l0_r) or (u1_r < l1_r))
                    cb_ok_set = {
                        bool((reg_v == "C") and (not zero_unsup_d) and rb)
                        for rb in (raw_bad_lo, raw_bad_hi)
                    }
                    if cb_v not in cb_ok_set:
                        raise ValueError(f"crossover_fallback={cb_v} inconsistent with pre_fallback bounds ({cb_ok_set})")
                    ub_bad_lo = ub_bad_hi = False
                    if cb_v:
                        t1_v = ib_raw["tier1_ub_ate_bound"]
                        ub_bad_lo = bool(float(t1_v[1]) <= float(t1_v[0]) + eps_lo_d)
                        ub_bad_hi = bool(float(t1_v[1]) <= float(t1_v[0]) + eps_hi_d)
                    db_ok_set = {
                        bool(zero_unsup_d or (cb_v and ubb) or ((reg_v == "B") and rb))
                        for rb in (raw_bad_lo, raw_bad_hi)
                        for ubb in (ub_bad_lo, ub_bad_hi)
                    }
                    if db_v not in db_ok_set:
                        raise ValueError(f"degenerate_fallback={db_v} inconsistent with pre_fallback bounds ({db_ok_set})")
                    if (not cb_v) and (not db_v):
                        if abs(s_lo - l_r) > tol_12 or abs(s_hi - u_r) > tol_12:
                            raise ValueError("No-fallback stratified_ate_bound != pre_fallback_ate_bound")
                    elif cb_v and (not db_v):
                        t1_v = ib_raw["tier1_ub_ate_bound"]
                        if abs(s_lo - float(t1_v[0])) > tol_12 or abs(s_hi - float(t1_v[1])) > tol_12:
                            raise ValueError("Tier-1 fallback stratified_ate_bound != tier1_ub_ate_bound")
                    elif db_v:
                        matches_m = abs(s_lo - m_lo) <= tol_9 and abs(s_hi - m_hi) <= tol_9
                        matches_sym = abs(s_lo + s_hi) <= tol_9 and s_hi >= max(abs(m_lo), abs(m_hi)) - tol_9
                        if not (matches_m or matches_sym):
                            raise ValueError("degenerate_fallback=True requires stratified_ate_bound == manski_ate_bound (or [-H, +H])")
                    # Score & targeting weight validation (including non-negativity of targeting weights!)
                    if has_ctx_bc_scores and n_ib is not None and m0_arr is not None and m1_arr is not None:
                        s0l_d = np.asarray(ib_raw["ctx_arm0_score_lo"], dtype=np.float64).reshape(-1)
                        s0h_d = np.asarray(ib_raw["ctx_arm0_score_hi"], dtype=np.float64).reshape(-1)
                        s1l_d = np.asarray(ib_raw["ctx_arm1_score_lo"], dtype=np.float64).reshape(-1)
                        s1h_d = np.asarray(ib_raw["ctx_arm1_score_hi"], dtype=np.float64).reshape(-1)
                        tw0_d = np.asarray(ib_raw["ctx_targ_weights_arm0"], dtype=np.float64).reshape(-1)
                        tw1_d = np.asarray(ib_raw["ctx_targ_weights_arm1"], dtype=np.float64).reshape(-1)
                        if not (s0l_d.size == s0h_d.size == s1l_d.size == s1h_d.size == tw0_d.size == tw1_d.size == n_ib):
                            raise ValueError("Regime B/C score/weight vectors must match ctx_fold_ids length")
                        if not (np.all(np.isfinite(tw0_d)) and np.all(np.isfinite(tw1_d))):
                            raise ValueError("ctx_targ_weights_arm0/1 must be finite")
                        if float(np.min(tw0_d)) < 0.0 or float(np.min(tw1_d)) < 0.0:
                            raise ValueError("ctx_targ_weights_arm0/1 must be nonnegative")
                        if np.any(m0_arr) and float(np.max(np.abs(s0l_d[m0_arr] - s0h_d[m0_arr]))) > tol_12:
                            raise ValueError("Supported arm-0 rows must satisfy ctx_arm0_score_lo == ctx_arm0_score_hi")
                        if np.any(m1_arr) and float(np.max(np.abs(s1l_d[m1_arr] - s1h_d[m1_arr]))) > tol_12:
                            raise ValueError("Supported arm-1 rows must satisfy ctx_arm1_score_lo == ctx_arm1_score_hi")
                        # Audit #2e P1-01E: Verify pre_fallback bounds against score means WITHOUT using max(s*h_d) as H!
                        for mean_v, pf_v_sc, lbl_pf in (
                            (float(np.mean(s0l_d)), l0_r, "pre_fallback_arm0_bound[0]"),
                            (float(np.mean(s0h_d)), u0_r, "pre_fallback_arm0_bound[1]"),
                            (float(np.mean(s1l_d)), l1_r, "pre_fallback_arm1_bound[0]"),
                            (float(np.mean(s1h_d)), u1_r, "pre_fallback_arm1_bound[1]"),
                        ):
                            if pf_v_sc < -tol_9:
                                raise ValueError(f"{lbl_pf} cannot be negative")
                            if h_exact is not None:
                                exp_clip = float(np.clip(mean_v, 0.0, h_exact))
                                if abs(exp_clip - pf_v_sc) > tol_12:
                                    raise ValueError(
                                        f"{lbl_pf}={pf_v_sc} != clip(mean(ctx_arm*_score_*), 0, {h_exact})={exp_clip}"
                                    )
                            elif abs(mean_v - pf_v_sc) > tol_12:
                                at_zero_clip = (pf_v_sc <= tol_12 and mean_v < 0.0)
                                at_hi_clip = (mean_v > pf_v_sc + tol_12 and (h_lb_eff - tol_9 <= pf_v_sc <= h_ub_eff + tol_9))
                                if not (at_zero_clip or at_hi_clip):
                                    raise ValueError(f"{lbl_pf}={pf_v_sc} inconsistent with mean(ctx_arm*_score_*)={mean_v}")
                        for mean_a, pf_a_sc, lbl_pa in (
                            (float(np.mean(s1l_d - s0h_d)), l_r, "pre_fallback_ate_bound[0]"),
                            (float(np.mean(s1h_d - s0l_d)), u_r, "pre_fallback_ate_bound[1]"),
                        ):
                            if h_exact is not None:
                                exp_clip_a = float(np.clip(mean_a, -h_exact, h_exact))
                                if abs(exp_clip_a - pf_a_sc) > tol_12:
                                    raise ValueError(
                                        f"{lbl_pa}={pf_a_sc} != clip(mean(ctx_arm1-ctx_arm0), +/-{h_exact})={exp_clip_a}"
                                    )
                            elif abs(mean_a - pf_a_sc) > tol_12:
                                clipped_toward_zero = (
                                    (mean_a < pf_a_sc - tol_12 and (-h_ub_eff - tol_9 <= pf_a_sc <= -h_lb_eff + tol_9))
                                    or (mean_a > pf_a_sc + tol_12 and (h_lb_eff - tol_9 <= pf_a_sc <= h_ub_eff + tol_9))
                                )
                                if not clipped_toward_zero:
                                    raise ValueError(f"{lbl_pa}={pf_a_sc} inconsistent with mean(ctx_arm1 - ctx_arm0)={mean_a}")
                        if reg_v == "C" and has_ctx_h_ks and cf_v is not None and cm0_v is not None and cm1_v is not None:
                            f_to_idx_d = {fv_k: fi_k for fi_k, fv_k in enumerate(uniq_cf)}
                            for arm_d, tk_d, ck_d, sl_d, sh_d, cm_d in (
                                (0, "ctx_row_t_max_arm0", "ctx_row_horizon_class_arm0", s0l_d, s0h_d, cm0_v),
                                (1, "ctx_row_t_max_arm1", "ctx_row_horizon_class_arm1", s1l_d, s1h_d, cm1_v),
                            ):
                                tm_d = np.asarray(ib_raw[tk_d], dtype=np.float64).reshape(-1)
                                hc_d = np.asarray(ib_raw[ck_d], dtype=np.int64).reshape(-1)
                                if tm_d.size != n_ib or hc_d.size != n_ib:
                                    raise ValueError(f"{tk_d}/{ck_d} length != ctx_fold_ids length")
                                if not np.all(np.isfinite(tm_d)) or float(np.min(tm_d)) < -tol_12 or float(np.max(tm_d)) > h_ub_eff + tol_12:
                                    raise ValueError(f"{tk_d} must be finite in [0, {h_ub_eff}]")
                                if not np.all((hc_d == 0) | (hc_d == 1) | (hc_d == 2)):
                                    raise ValueError(f"{ck_d} values must be in {{0, 1, 2}}")
                                for i_r in range(n_ib):
                                    sup_i = bool(cm_d[i_r])
                                    k_idx_d = f_to_idx_d[cf_v[i_r]]
                                    elig_i = bool(f_tr_d[k_idx_d][arm_d]["case_ua_eligible_tr"])
                                    t_i = float(tm_d[i_r])
                                    got_c = int(hc_d[i_r])
                                    if h_exact is not None:
                                        if sup_i or (elig_i and t_i >= h_exact):
                                            exp_c = 2
                                        elif (not elig_i) or t_i <= 0.0:
                                            exp_c = 0
                                        else:
                                            exp_c = 1
                                        if got_c != exp_c:
                                            raise ValueError(f"{ck_d}[{i_r}]={got_c} != expected {exp_c}")
                                    else:
                                        if sup_i:
                                            if got_c != 2:
                                                raise ValueError(f"{ck_d}[{i_r}]={got_c} != expected 2 (supported)")
                                        elif (not elig_i) or t_i <= 0.0:
                                            if got_c != 0:
                                                raise ValueError(f"{ck_d}[{i_r}]={got_c} != expected 0 (ineligible/zero horizon)")
                                        elif t_i < h_lb_eff - tol_9 and got_c != 1:
                                            raise ValueError(f"{ck_d}[{i_r}]={got_c} != expected 1 (interior horizon)")
                                    if got_c == 2 and abs(float(sl_d[i_r]) - float(sh_d[i_r])) > tol_12:
                                        raise ValueError(
                                            f"Regime C class-2 row {i_r} arm {arm_d} must have score_lo == score_hi"
                                        )
                    if cb_v and has_ctx_t1_scores and n_ib is not None:
                        u0l_d = np.asarray(ib_raw["ctx_tier1_ub_arm0_score_lo"], dtype=np.float64).reshape(-1)
                        u0h_d = np.asarray(ib_raw["ctx_tier1_ub_arm0_score_hi"], dtype=np.float64).reshape(-1)
                        u1l_d = np.asarray(ib_raw["ctx_tier1_ub_arm1_score_lo"], dtype=np.float64).reshape(-1)
                        u1h_d = np.asarray(ib_raw["ctx_tier1_ub_arm1_score_hi"], dtype=np.float64).reshape(-1)
                        if not (u0l_d.size == u0h_d.size == u1l_d.size == u1h_d.size == n_ib):
                            raise ValueError("ctx_tier1_ub_arm*_score_* length != ctx_fold_ids length")
                        t1_v = ib_raw["tier1_ub_ate_bound"]
                        for mean_u, t1_sc, lbl_u in (
                            (float(np.mean(u1l_d - u0h_d)), float(t1_v[0]), "tier1_ub_ate_bound[0]"),
                            (float(np.mean(u1h_d - u0l_d)), float(t1_v[1]), "tier1_ub_ate_bound[1]"),
                        ):
                            if h_exact is not None:
                                exp_u = float(np.clip(mean_u, -h_exact, h_exact))
                                if abs(exp_u - t1_sc) > tol_12:
                                    raise ValueError(f"{lbl_u}={t1_sc} != clip(mean(ctx_tier1_ub_arm*))={exp_u}")
                            elif abs(mean_u - t1_sc) > tol_12:
                                clipped_u = (
                                    (mean_u < t1_sc - tol_12 and (-h_ub_eff - tol_9 <= t1_sc <= -h_lb_eff + tol_9))
                                    or (mean_u > t1_sc + tol_12 and (h_lb_eff - tol_9 <= t1_sc <= h_ub_eff + tol_9))
                                )
                                if not clipped_u:
                                    raise ValueError(f"{lbl_u}={t1_sc} inconsistent with mean(ctx_tier1_ub_arm*)={mean_u}")
                    _validate_rmst_arm_bounds(
                        ib_raw,
                        regime_v=reg_v,
                        outcome_type=outcome_type,
                        h_exact=h_exact,
                        h_lb=h_lb_eff,
                        h_ub=h_ub_eff,
                        h_scale=h_scale_d,
                        n0_m=n0_m,
                        n1_m=n1_m,
                    )


_R9_TR_METRICS_V3_ENCODER = _r9_map(
    {
        "n_sup_tr": _r9_enc_int,
        "ess_rb_tr": _r9_enc_float,
        "f_ext_tr": _r9_enc_float,
        "km_g_h_tr": _r9_opt(_r9_enc_float),
        "has_censoring_tr": _r9_opt(_r9_enc_bool),
        "n_at_risk_h_tr": _r9_opt(_r9_enc_int),
        "has_residual_wall_tr": _r9_enc_bool,
        "global_arm_failed_tr": _r9_enc_bool,
        "n_unsup_arm_tr": _r9_enc_int,
        "ess_unsup_tr": _r9_opt(_r9_enc_float),
        "t_pool_tr": _r9_opt(_r9_enc_float),
        "min_elig_t_raw_tr": _r9_opt(_r9_enc_float),
        "t_fb_tr": _r9_opt(_r9_enc_float),
        "min_t_max_tr": _r9_opt(_r9_enc_float),
        "all_full_demoted_tr": _r9_enc_bool,
        "case_ua_eligible_tr": _r9_enc_bool,
    }
)

_R9_OOF_SELECTION_V3_ENCODER = _r9_map(
    {
        "z_margin": _r9_enc_float,
        "require_orthogonal_rloss": _r9_enc_bool,
        "selected_alpha_pre_collapse": _r9_enc_float,
        "selected_alpha": _r9_enc_float,
        "collapsed_to_s2": _r9_enc_bool,
        "alpha_scores": _r9_str_map(_R9_ALPHA_SCORE_ENTRY_ENCODER),
        "krogh_vedelsby_bag_amb_unit": _r9_opt(_r9_enc_float),
    }
)

_R9_DIGEST_V3_ENCODER = _r9_map(
    {
        "schema_version": _r9_enc_str,
        "core": _r9_map(
            {
                "method_name": _r9_enc_str,
                "study_id": _r9_enc_str,
                "mu0": _r9_enc_array,
                "mu1": _r9_enc_array,
                "cate": _r9_enc_array,
                "propensity_q": _r9_opt(_r9_enc_array),
                "ate": _r9_enc_float,
                "ate_se": _r9_enc_float,
                "ate_ci_low": _r9_enc_float,
                "ate_ci_high": _r9_enc_float,
            }
        ),
        "extra_top": _r9_map(
            {
                "abstained": _r9_enc_bool,
                "point_estimate_withheld": _r9_enc_bool,
                "abstention_reason": _r9_opt(_r9_enc_str),
                "cate_abstained": _r9_enc_bool,
                "cate_abstention_reason": _r9_opt(_r9_enc_str),
                "selected_alpha": _r9_enc_float,
                "ctx_mu0_proj": _r9_opt(_r9_enc_array),
                "ctx_mu1_proj": _r9_opt(_r9_enc_array),
                "ctx_cate_proj": _r9_opt(_r9_enc_array),
                "ctx_ate_coherence_err": _r9_opt(_r9_enc_float),
                "query_structural_supported": _r9_enc_mask,
                "warnings": _r9_list(_r9_enc_str),
                "ate_bound_low_alias": _r9_opt(_r9_enc_float),
                "ate_bound_high_alias": _r9_opt(_r9_enc_float),
                "manski_ate_bound_alias": _r9_opt(_r9_list(_r9_enc_float)),
            }
        ),
        "diagnostics": _r9_map(
            {
                "oof_selection": _r9_opt(_R9_OOF_SELECTION_V3_ENCODER),
                "prop_weights": _r9_opt(_r9_enc_str_float_map),
                "outcome_arm0_weights": _r9_opt(_r9_enc_str_float_map),
                "outcome_arm1_weights": _r9_opt(_r9_enc_str_float_map),
                "cate_weights": _r9_opt(_r9_enc_str_float_map),
                "riesz_weights_arm0": _r9_opt(_r9_enc_str_float_map),
                "riesz_weights_arm1": _r9_opt(_r9_enc_str_float_map),
                "neural_text_active": _r9_enc_bool,
                "neural_numeric_active": _r9_enc_bool,
                "n_text_num_neural_cols_mean": _r9_enc_float,
                "sentence_nystrom_active": _r9_enc_bool,
                "balance_max_smd": _r9_opt(_r9_enc_float),
                "propensity_clip_rate": _r9_opt(_r9_enc_float),
                "riesz_ess_arm0": _r9_opt(_r9_enc_float),
                "riesz_ess_arm1": _r9_opt(_r9_enc_float),
                "riesz_balance_residual_arm0": _r9_opt(_r9_enc_float),
                "riesz_balance_residual_arm1": _r9_opt(_r9_enc_float),
                "riesz_sum_inv_median_dev": _r9_opt(_r9_enc_float),
                "riesz_sum_inv_max_dev": _r9_opt(_r9_enc_float),
                "nu_ipw": _r9_opt(_r9_enc_float),
                "ess_ate_harmonic_diag": _r9_opt(_r9_enc_float),
                "query_positivity_supported": _r9_opt(_r9_enc_mask),
                "followup_unsupported_query_mask": _r9_opt(_r9_enc_mask),
                "rmst_support_lrt_diag": _r9_opt(_R9_RMST_LRT_DIAG_ENCODER),
                "unassessed_small_cell_warning": _r9_opt(_r9_enc_bool),
                "neural_mil_active": _r9_enc_bool,
                "neural_mil_requested_mode": _r9_opt(_r9_enc_str),
                "neural_mil_mode": _r9_opt(_r9_enc_str),
                "neural_mil_integration_mode": _r9_opt(_r9_enc_str),
                "neural_mil_inner_folds": _r9_opt(_r9_enc_int),
                "neural_mil_sl_active_folds": _r9_opt(_r9_enc_int),
                "neural_mil_effective_unfreeze_layers": _r9_opt(_r9_enc_int),
                "neural_mil_n_features": _r9_opt(_r9_enc_int),
                "neural_mil_dina_accepted_folds": _r9_opt(_r9_enc_int),
                "neural_mil_dina_accepted_fits": _r9_opt(_r9_enc_int),
                "neural_mil_dina_total_fits": _r9_opt(_r9_enc_int),
                "neural_mil_weights_sha256": _r9_opt(_r9_enc_str),
                "neural_mil_tokenizer_sha256": _r9_opt(_r9_enc_str),
                "mil_weight_summary": _R9_MIL_WEIGHT_SUMMARY_ENCODER,
                "n_num_km_clusters_mean": _r9_opt(_r9_enc_float),
                "num_km_anisotropy_centering_applied": _r9_opt(_r9_enc_bool),
                "num_km_eff_sim_threshold": _r9_opt(_r9_enc_float),
                "num_km_eff_seed_stop_sim": _r9_opt(_r9_enc_float),
                "num_km_eff_merge_sim": _r9_opt(_r9_enc_float),
            }
        ),
        "feasibility": _r9_map(
            {
                "empirical_support_status": _r9_enc_str,
                "ate_feasible": _r9_enc_bool,
                "ate_abstained": _r9_enc_bool,
                "ate_abstention_reasons": _r9_list(_r9_enc_str),
                "ate_warnings": _r9_list(_r9_enc_str),
                "cate_feasible": _r9_enc_bool,
                "cate_abstained": _r9_enc_bool,
                "cate_abstention_reason": _r9_opt(_r9_enc_str),
                "cate_warnings": _r9_list(_r9_enc_str),
                "metrics": _R9_FEAS_METRICS_ENCODER,
            }
        ),
        "identification_bounds": _r9_map(
            {
                "regime": _r9_opt(_r9_enc_str),
                "n_folds_effective": _r9_opt(_r9_enc_int),
                "fold_split_seed_effective": _r9_opt(_r9_enc_int),
                "manski_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "manski_ate_ci_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "stratified_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "stratified_ate_ci_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "identified_set_ci_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "rmst0_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "rmst1_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "manski_rmst0_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "manski_rmst1_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "ate_bound_low": _r9_opt(_r9_enc_float),
                "ate_bound_high": _r9_opt(_r9_enc_float),
                "bound_width_manski": _r9_opt(_r9_enc_float),
                "bound_width_stratified": _r9_opt(_r9_enc_float),
                "bound_width_ci": _r9_opt(_r9_enc_float),
                "width_reduction_vs_manski": _r9_opt(_r9_enc_float),
                "pre_fallback_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "pre_fallback_arm0_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "pre_fallback_arm1_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "tier1_ub_ate_bound": _r9_opt(_r9_list(_r9_enc_float)),
                "ctx_arm0_score_lo": _r9_opt(_r9_enc_array),
                "ctx_arm0_score_hi": _r9_opt(_r9_enc_array),
                "ctx_arm1_score_lo": _r9_opt(_r9_enc_array),
                "ctx_arm1_score_hi": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm0_score_lo": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm0_score_hi": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm1_score_lo": _r9_opt(_r9_enc_array),
                "ctx_tier1_ub_arm1_score_hi": _r9_opt(_r9_enc_array),
                "ctx_targ_weights_arm0": _r9_opt(_r9_enc_array),
                "ctx_targ_weights_arm1": _r9_opt(_r9_enc_array),
                "ctx_row_t_max_arm0": _r9_opt(_r9_enc_array),
                "ctx_row_t_max_arm1": _r9_opt(_r9_enc_array),
                "ctx_row_horizon_class_arm0": _r9_opt(_r9_list(_r9_enc_int)),
                "ctx_row_horizon_class_arm1": _r9_opt(_r9_list(_r9_enc_int)),
                "supported_mass_arm0": _r9_enc_float,
                "supported_mass_arm1": _r9_enc_float,
                "ctx_supported_mask_arm0": _r9_opt(_r9_enc_mask),
                "ctx_supported_mask_arm1": _r9_opt(_r9_enc_mask),
                "ctx_fold_ids": _r9_opt(_r9_list(_r9_enc_int)),
                "fold_arm_supported_counts": _r9_opt(_r9_list(_r9_list(_r9_enc_int))),
                "fold_demoted_arms": _r9_opt(_r9_list(_r9_list(_r9_enc_bool))),
                "fold_arm_tr_support_metrics": _r9_opt(_r9_list(_r9_list(_R9_TR_METRICS_V3_ENCODER))),
                "crossover_fallback": _r9_enc_bool,
                "degenerate_fallback": _r9_enc_bool,
                "stratified_assumptions": _r9_opt(_r9_enc_str),
                "overlap_ate_estimate": _r9_opt(_r9_enc_float),
                "overlap_ate_se": _r9_opt(_r9_enc_float),
                "overlap_population_mass": _r9_opt(_r9_enc_float),
            }
        ),
        "capture_state_shift": _r9_map(
            {
                "per_stream": _R9_PER_STREAM_ENCODER,
                "unseen_modality_capture_query_mask": _r9_enc_mask,
                "unseen_joint_pattern_query_mask": _r9_enc_mask,
                "any_unseen_query_capture_state": _r9_enc_bool,
                "cohort_shift_warning": _r9_enc_bool,
            }
        ),
    }
)


def encode_r9_digest_payload_v3(payload: Mapping[str, Any]) -> bytes:
    """Encode the fixed 7-section r9_pred_digest_v3 payload into unambiguous canonical bytes."""
    if not isinstance(payload, Mapping) or payload.get("schema_version") != "r9_pred_digest_v3":
        raise ValueError("r9_pred_digest_v3 payload requires schema_version == 'r9_pred_digest_v3'")
    return _R9_DIGEST_V3_ENCODER(payload)


class CausalEstimator(Protocol):
    """Protocol implemented by all candidate causal pipelines."""

    name: str

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        ...


__all__ = [
    "CausalEstimator",
    "CausalPrediction",
    "FactualStudy",
    "ModalityType",
    "NoteRecord",
    "NumericPoint",
    "OutcomeType",
    "PatientEncounter",
    "PatientHistory",
    "PatientNote",
    "QueryCohort",
    "TrainingCohort",
    "ENCOUNTER_HASH_VERSION",
    "STUDY_HASH_VERSION",
    "encode_r9_digest_payload_v2",
    "encode_r9_digest_payload_v3",
]
