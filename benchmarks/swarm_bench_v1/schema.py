"""Strict factual-only data contracts for swarm_bench_v1.

Estimators receive ONLY ``FactualStudy`` objects (zero oracle fields, zero seeds,
zero DGP regime/law identifiers, zero placement flags) and return ``CausalPrediction``.
``OracleTruth`` lives strictly on the evaluator side and is loaded ONLY after
predictions are frozen and SHA-256 digested.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any, Literal, Mapping, Protocol

import numpy as np

OutcomeType = Literal["binary", "continuous", "rmst"]
ModalityType = Literal["tabular_only", "longitudinal_text_only", "multimodal"]


@dataclass(frozen=True)
class PatientNote:
    """Single pre-index clinical note. ``day`` MUST satisfy ``day <= 0.0``."""

    day: float
    note_type: str
    text: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.day) or self.day > 0.0:
            raise ValueError(f"Post-index or non-finite note timestamp forbidden: day={self.day}")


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
        if self.outcome_type == "rmst":
            # Sync canonical RMST aliases cleanly (backwards-compatible with event_ctx / horizon)
            t_obs = self.event_time_ctx if self.event_time_ctx is not None else self.Y_ctx
            object.__setattr__(self, "event_time_ctx", np.asarray(t_obs, dtype=np.float64))
            ev = self.event_indicator_ctx if self.event_indicator_ctx is not None else self.event_ctx
            if ev is not None:
                ev_arr = np.asarray(ev, dtype=np.int8)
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
        if self.A_ctx.ndim != 1 or self.Y_ctx.ndim != 1:
            raise ValueError("A_ctx and Y_ctx must be 1D arrays")
        n = self.n_ctx
        if self.Y_ctx.shape[0] != n:
            raise ValueError(f"Y_ctx length {self.Y_ctx.shape[0]} != n_ctx {n}")
        if not np.all(np.isfinite(self.A_ctx)) or not set(np.unique(self.A_ctx)).issubset({0, 1}):
            raise ValueError("A_ctx must contain only finite binary {0, 1} values")
        if not np.all(np.isfinite(self.Y_ctx)):
            raise ValueError("Y_ctx must contain only finite values")
        if self.outcome_type == "binary" and not set(np.unique(self.Y_ctx)).issubset({0.0, 1.0}):
            raise ValueError("Binary Y_ctx must contain only {0, 1}")
        if self.outcome_type == "rmst":
            if self.rmst_horizon is None or not np.isfinite(self.rmst_horizon) or self.rmst_horizon <= 0.0:
                raise ValueError(f"RMST study requires finite positive rmst_horizon, got {self.rmst_horizon}")
            if self.event_time_ctx is None or self.event_time_ctx.ndim != 1 or self.event_time_ctx.shape[0] != n:
                raise ValueError("RMST study requires 1D event_time_ctx of length n_ctx")
            if not np.all(np.isfinite(self.event_time_ctx)) or float(np.min(self.event_time_ctx)) < 0.0:
                raise ValueError("RMST event_time_ctx must be finite and >= 0")
            if self.event_indicator_ctx is None or self.event_indicator_ctx.ndim != 1 or self.event_indicator_ctx.shape[0] != n:
                raise ValueError("RMST study requires 1D event_indicator_ctx of length n_ctx")
            if not np.all(np.isfinite(self.event_indicator_ctx)) or not set(
                np.unique(self.event_indicator_ctx)
            ).issubset({0, 1}):
                raise ValueError("RMST event_indicator_ctx must contain only {0, 1}")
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
        """SHA-256 over all factual inputs (for deterministic audit trails)."""
        h = hashlib.sha256()
        h.update(f"{self.study_id}|{self.outcome_type}|{self.modality}|{self.n_q}".encode())
        h.update(np.ascontiguousarray(self.A_ctx, dtype="<i1").tobytes())
        h.update(np.ascontiguousarray(self.Y_ctx, dtype="<f8").tobytes())
        if self.X_manual_ctx is not None and self.X_manual_q is not None:
            h.update(np.ascontiguousarray(self.X_manual_ctx, dtype="<f8").tobytes())
            h.update(np.ascontiguousarray(self.X_manual_q, dtype="<f8").tobytes())
        if self.histories_ctx is not None and self.histories_q is not None:
            for split_name, hs in (("ctx", self.histories_ctx), ("q", self.histories_q)):
                h.update(split_name.encode())
                for pat in hs:
                    for n_item in pat.notes:
                        h.update(f"{n_item.day:.3f}|{n_item.note_type}|{n_item.text}\n".encode())
        if self.outcome_type == "rmst":
            assert self.event_time_ctx is not None and self.event_indicator_ctx is not None
            h.update(f"|rmst_H={self.rmst_horizon:.17g}".encode())
            h.update(np.ascontiguousarray(self.event_time_ctx, dtype="<f8").tobytes())
            h.update(np.ascontiguousarray(self.event_indicator_ctx, dtype="<i1").tobytes())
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
        for name in ("mu0", "mu1", "cate"):
            arr = getattr(self, name)
            if arr.shape != (n_q,):
                raise ValueError(f"{name} shape {arr.shape} != ({n_q},)")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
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
        return h.hexdigest()


@dataclass(frozen=True)
class OracleTruth:
    """Evaluator-only oracle ground truth and theoretical bounds for one study.

    NEVER passed to any estimator. Loaded strictly after prediction freezing.
    """

    study_id: str
    tier: str
    regime: str
    outcome_type: OutcomeType
    modality: ModalityType
    n_ctx: int
    n_q: int
    mu0_q: np.ndarray
    mu1_q: np.ndarray
    cate_q: np.ndarray
    prop_q: np.ndarray
    sigma0_sq_q: np.ndarray
    sigma1_sq_q: np.ndarray
    ate_pop: float
    ate_query: float
    eif_var_pop: float
    eif_se_n: float
    kappa_ess: float
    ess_n: float
    outcome_scale: float = 1.0
    horizon: float | None = None
    censor_rate_ctx: float | None = None
    is_null_cate: bool = False
    is_exact_zero_effect: bool = False
    cramer_rao_pehe: float | None = None
    mu0_full_q: np.ndarray | None = None
    mu1_full_q: np.ndarray | None = None
    cate_full_q: np.ndarray | None = None
    active_manual_cols: tuple[int, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


class CausalEstimator(Protocol):
    """Protocol implemented by all candidate causal pipelines."""

    name: str

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        ...
