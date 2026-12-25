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
    ) -> None:
        abstained = bool(isinstance(self.extra, Mapping) and self.extra.get("abstained"))
        withheld = bool(
            abstained and self.extra.get("point_estimate_withheld")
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
        # Validate identification_bounds ordering, finiteness, outcome range, and top-level consistency
        if isinstance(self.extra, Mapping):
            ib = self.extra.get("identification_bounds")
            if isinstance(ib, Mapping):
                h_ref = 1.0 if outcome_type == "binary" else (float(horizon) if (outcome_type == "rmst" and horizon is not None) else 1.0)
                if outcome_type == "continuous":
                    # Section 2.5 item 3: Continuous outcomes MUST NOT emit fabricated bounded ATE intervals
                    for k_forb in (
                        "manski_ate_bound",
                        "manski_ate_ci_bound",
                        "stratified_ate_bound",
                        "stratified_ate_ci_bound",
                        "identified_set_ci_bound",
                        "ate_bound_low",
                        "ate_bound_high",
                        "bound_width_stratified",
                        "bound_width_ci",
                        "bound_width_manski",
                        "width_reduction_vs_manski",
                    ):
                        if ib.get(k_forb) is not None:
                            raise ValueError(
                                f"Continuous outcome must withhold identification_bounds.{k_forb}"
                            )
                else:
                    def _check_pair(pair_val: Any, label: str, *, is_ate: bool) -> tuple[float, float]:
                        if not isinstance(pair_val, (list, tuple)) or len(pair_val) != 2:
                            raise ValueError(f"{label} must be a 2-element [lo, hi] bound, got {pair_val!r}")
                        lo_v, hi_v = float(pair_val[0]), float(pair_val[1])
                        if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
                            raise ValueError(f"{label} contains non-finite bound: [{lo_v}, {hi_v}]")
                        if lo_v > hi_v + 1e-12:
                            raise ValueError(f"{label} reversed: lo={lo_v} > hi={hi_v}")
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
                        "exact_cell_standardized_sensitivity_bound",
                    ):
                        if ib.get(k_ate) is not None:
                            _check_pair(ib[k_ate], f"identification_bounds.{k_ate}", is_ate=True)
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
                            if c_lo > p_lo + 1e-9 or c_hi < p_hi - 1e-9:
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
                        if s_lo > m_lo + 1e-9 or s_hi < m_hi - 1e-9:
                            raise ValueError(
                                f"identification_bounds.identified_set_ci_bound [{s_lo}, {s_hi}] does not nest "
                                f"manski_ate_bound [{m_lo}, {m_hi}]"
                            )
                    for k_arm in ("rmst0_bound", "rmst1_bound", "manski_rmst0_bound", "manski_rmst1_bound"):
                        if ib.get(k_arm) is not None:
                            _check_pair(ib[k_arm], f"identification_bounds.{k_arm}", is_ate=False)
                    ib_lo = ib.get("ate_bound_low")
                    ib_hi = ib.get("ate_bound_high")
                    if (ib_lo is None) != (ib_hi is None):
                        raise ValueError("identification_bounds ate_bound_low/high must both be None or both set")
                    if ib_lo is not None and ib_hi is not None:
                        _check_pair((ib_lo, ib_hi), "identification_bounds.ate_bound", is_ate=True)
                        if abstained and float(ib_hi) <= float(ib_lo) + 1e-12 * h_ref:
                            raise ValueError(
                                f"Abstained bounded study has degenerate zero-width ATE bound [{ib_lo}, {ib_hi}]"
                            )
                        if ib.get("stratified_ate_bound") is not None:
                            s_lo, s_hi = float(ib["stratified_ate_bound"][0]), float(ib["stratified_ate_bound"][1])
                            if abs(float(ib_lo) - s_lo) > 1e-9 or abs(float(ib_hi) - s_hi) > 1e-9:
                                raise ValueError(
                                    "identification_bounds.ate_bound_low/high inconsistent with stratified_ate_bound"
                                )
                        elif ib.get("manski_ate_bound") is not None:
                            m_lo, m_hi = float(ib["manski_ate_bound"][0]), float(ib["manski_ate_bound"][1])
                            if abs(float(ib_lo) - m_lo) > 1e-9 or abs(float(ib_hi) - m_hi) > 1e-9:
                                raise ValueError(
                                    "identification_bounds.ate_bound_low/high inconsistent with manski_ate_bound"
                                )
                    # Width, mass, fallback, and Regime A vs B/C consistency checks (M1e §2.5 / P1-D09)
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
                        if abs(float(ib["bound_width_manski"]) - w_m) > 1e-9:
                            raise ValueError("identification_bounds.bound_width_manski inconsistent with manski_ate_bound")
                    if ib.get("stratified_ate_bound") is not None:
                        w_s = float(ib["stratified_ate_bound"][1]) - float(ib["stratified_ate_bound"][0])
                        if ib.get("bound_width_stratified") is not None:
                            if abs(float(ib["bound_width_stratified"]) - w_s) > 1e-9:
                                raise ValueError("identification_bounds.bound_width_stratified inconsistent with stratified_ate_bound")
                        if ib.get("bound_width_ci") is not None and ib.get("stratified_ate_ci_bound") is not None:
                            w_ci = float(ib["stratified_ate_ci_bound"][1]) - float(ib["stratified_ate_ci_bound"][0])
                            if abs(float(ib["bound_width_ci"]) - w_ci) > 1e-9:
                                raise ValueError("identification_bounds.bound_width_ci inconsistent with stratified_ate_ci_bound")
                        if (
                            ib.get("width_reduction_vs_manski") is not None
                            and ib.get("manski_ate_bound") is not None
                        ):
                            w_m = float(ib["manski_ate_bound"][1]) - float(ib["manski_ate_bound"][0])
                            exp_red = (w_m - w_s) / max(w_m, 1e-12) if w_m > 1e-12 * h_ref else 0.0
                            if abs(float(ib["width_reduction_vs_manski"]) - exp_red) > 1e-7:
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
                            if abs(float(ib["bound_width_ci"]) - w_mci) > 1e-9:
                                raise ValueError("Regime A bound_width_ci inconsistent with manski_ate_ci_bound")
                    # Top-level duplicated fields must match identification_bounds when both are set
                    if self.extra.get("manski_ate_bound") is not None and ib.get("manski_ate_bound") is not None:
                        t_lo, t_hi = _check_pair(self.extra["manski_ate_bound"], "extra.manski_ate_bound", is_ate=True)
                        i_lo, i_hi = float(ib["manski_ate_bound"][0]), float(ib["manski_ate_bound"][1])
                        if abs(t_lo - i_lo) > 1e-9 or abs(t_hi - i_hi) > 1e-9:
                            raise ValueError("extra.manski_ate_bound inconsistent with identification_bounds.manski_ate_bound")
                    for k_dup in ("ate_bound_low", "ate_bound_high"):
                        if self.extra.get(k_dup) is not None and ib.get(k_dup) is not None:
                            if abs(float(self.extra[k_dup]) - float(ib[k_dup])) > 1e-9:
                                raise ValueError(f"extra.{k_dup} inconsistent with identification_bounds.{k_dup}")
            q_sup = self.extra.get("query_structural_supported")
            if q_sup is not None:
                if not isinstance(q_sup, (list, tuple)) or len(q_sup) != n_q or not all(isinstance(v, bool) for v in q_sup):
                    raise ValueError(
                        f"extra.query_structural_supported must be a list of {n_q} bools"
                    )
            # Capture-state shift query mask checks (§2.5 item 1)
            css = self.extra.get("capture_state_shift")
            if isinstance(css, Mapping):
                for mk in ("unseen_modality_capture_query_mask", "unseen_joint_pattern_query_mask"):
                    mv = css.get(mk)
                    if mv is not None:
                        if not isinstance(mv, (list, tuple)) or len(mv) != n_q or not all(isinstance(v, bool) for v in mv):
                            raise ValueError(f"capture_state_shift.{mk} must be a list of {n_q} bools")
            # Feasibility, CATE-opening, and duplicate-field cross-field consistency (M1e §2.5 / P1-D09)
            feas = self.extra.get("feasibility")
            if isinstance(feas, Mapping):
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
                if abstained:
                    if "cate_abstained" in self.extra and not bool(self.extra["cate_abstained"]):
                        raise ValueError("extra.abstained=True requires extra.cate_abstained=True")
                    if "ate_abstention_reasons" in feas and len(feas["ate_abstention_reasons"]) < 1:
                        raise ValueError("extra.abstained=True requires >= 1 ate_abstention_reasons")
                    if sel_a is not None and abs(float(sel_a)) > 1e-12:
                        raise ValueError(f"extra.abstained=True requires selected_alpha in (None, 0.0), got {sel_a}")
                else:
                    if sel_a is not None:
                        sa_f = float(sel_a)
                        if (not math.isfinite(sa_f)) or sa_f < 0.0:
                            raise ValueError(f"Released prediction requires finite selected_alpha >= 0.0, got {sel_a}")
                    if bool(self.extra.get("cate_abstained", False)):
                        if sel_a is not None and abs(float(sel_a)) > 1e-12:
                            raise ValueError(f"cate_abstained=True requires selected_alpha == 0.0, got {sel_a}")
                        if float(np.ptp(self.cate)) > 1e-9:
                            raise ValueError("cate_abstained=True requires flat CATE (ptp == 0.0)")
                emp_st = feas.get("empirical_support_status")
                if emp_st is not None:
                    if (emp_st == "supported_point_identified") != (not bool(abstained)):
                        raise ValueError(
                            f"feasibility.empirical_support_status={emp_st!r} inconsistent with abstained={abstained}"
                        )
        if self.propensity_q is not None:
            if self.propensity_q.shape != (n_q,) or not np.all(np.isfinite(self.propensity_q)):
                raise ValueError("propensity_q invalid shape or non-finite")

    def digest(self, study_id: str, method_name: str) -> str:
        """Deterministic SHA-256 over all frozen predictions."""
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
            # Authenticated M1e §2.5 item 4 gate-critical metadata coverage (backward-compatible
            # with legacy archived R1..R8 predictions that lack Round 9 feasibility/support keys).
            if any(
                rk in self.extra
                for rk in ("feasibility", "query_structural_supported", "cate_abstained", "capture_state_shift")
            ):
                import json as _json

                feas = self.extra.get("feasibility")
                css = self.extra.get("capture_state_shift")
                gate_meta = {
                    "cate_abstained": self.extra.get("cate_abstained"),
                    "cate_abstention_reason": self.extra.get("cate_abstention_reason"),
                    "selected_alpha": self.extra.get("selected_alpha"),
                    "query_structural_supported": self.extra.get("query_structural_supported"),
                    "empirical_support_status": (
                        feas.get("empirical_support_status") if isinstance(feas, Mapping) else None
                    ),
                    "ate_abstention_reasons": (
                        list(feas.get("ate_abstention_reasons", ())) if isinstance(feas, Mapping) else None
                    ),
                    "unseen_modality_capture_query_mask": (
                        css.get("unseen_modality_capture_query_mask") if isinstance(css, Mapping) else None
                    ),
                }
                h.update(b"|r9meta=")
                h.update(_json.dumps(gate_meta, sort_keys=True, default=str).encode())
        return h.hexdigest()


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
    "ENCOUNTER_HASH_VERSION",
    "STUDY_HASH_VERSION",
]
