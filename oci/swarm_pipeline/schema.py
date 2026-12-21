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
import struct
from typing import Any, Literal, Mapping, Protocol

import numpy as np

STUDY_HASH_VERSION = "v2"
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


@dataclass(frozen=True)
class PatientHistory:
    """Pre-index longitudinal unstructured notes and timestamped clinical series."""

    notes: tuple[PatientNote, ...] = ()
    labs: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    vitals: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)
    pros: Mapping[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)

    def validate(self) -> None:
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

    def input_digest(self) -> str:
        """Complete canonical SHA-256 over ALL factual inputs (deterministic audit trail).

        Hashes study metadata, A_ctx, Y_ctx, X_manual_ctx/q, manual_feature_names,
        all notes (exact IEEE-754 float64 days), labs, vitals, pros, and RMST fields.
        """
        h = hashlib.sha256()
        _pack_str(h, STUDY_HASH_VERSION)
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
        withheld = bool(
            isinstance(self.extra, Mapping)
            and self.extra.get("abstained")
            and self.extra.get("point_estimate_withheld")
        )
        for name in ("mu0", "mu1", "cate"):
            arr = getattr(self, name)
            if arr.shape != (n_q,):
                raise ValueError(f"{name} shape {arr.shape} != ({n_q},)")
            if not withheld and not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
        if withheld:
            for sname in ("ate", "ate_se", "ate_ci_low", "ate_ci_high"):
                if np.isfinite(getattr(self, sname)):
                    raise ValueError(
                        f"Withheld abstention prediction must have non-finite {sname} (NaN)"
                    )
            for name in ("mu0", "mu1", "cate"):
                if np.any(np.isfinite(getattr(self, name))):
                    raise ValueError(
                        f"Withheld abstention prediction must have non-finite {name} (NaN)"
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
    "PatientHistory",
    "PatientNote",
    "STUDY_HASH_VERSION",
]
