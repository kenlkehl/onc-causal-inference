"""Pure-data fitted state containers and row-independent inference engine for OCI pipelines.

Provides first-class ``.fit()`` -> ``.predict(new_patients)`` evaluation with:
- Exact row-independent inference (``predict(single_i) == predict(batch)[i]``),
- Exact parity with ``fit_predict()`` across ``binary``, ``continuous``, and ``rmst`` outcomes,
- Zero pickle / joblib / dill / PyTorch dependency during inference from saved state,
- Strict separation of context-only cohort summaries from query-time evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import expit, logit

from .arm_calibration import (
    _BIN_EPS,
    _LOGIT_CLIP,
    _apply_beta_cal_binary,
    _apply_logit_cal,
    _apply_monotone_spline_binary,
    _smooth_interior_prob,
    _solve_1d_logit_moment_shift,
)
from .encounter_features import EncounterFeatureMap
from .modality_presence import (
    MODALITY_STREAMS,
    ModalityPresenceMap,
    ModalityPresenceView,
    _summarize_split,
    _two_proportion_pvalue,
)
from .schema import CausalPrediction, QueryCohort

_EPS = 1e-6


# ---------------------------------------------------------------------------
# 1. Row-independent linear algebra & math primitives (0.0 single vs batch)
# ---------------------------------------------------------------------------


def _row_matvec(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact row-independent matrix-vector dot product (zero BLAS DGEMM stride drift)."""
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    w_c = np.ascontiguousarray(w, dtype=np.float64).reshape(-1)
    n = int(X_c.shape[0])
    out = np.zeros(n, dtype=np.float64)
    if n == 0 or w_c.size == 0:
        return out
    for i in range(n):
        out[i] = float(np.dot(X_c[i], w_c))
    return out


def _row_matmul(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Exact row-independent matrix-matrix product (zero BLAS DGEMM stride drift)."""
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    W_c = np.ascontiguousarray(W, dtype=np.float64)
    n = int(X_c.shape[0])
    m = int(W_c.shape[1]) if W_c.ndim == 2 else 0
    out = np.zeros((n, m), dtype=np.float64)
    if n == 0 or m == 0 or X_c.shape[1] == 0:
        return out
    W_t = np.ascontiguousarray(W_c.T, dtype=np.float64)
    for i in range(n):
        row_i = X_c[i]
        out[i] = np.sum(W_t * row_i[None, :], axis=1)
    return out


def _row_matmul_f32(X: np.ndarray, W: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Exact row-independent float32 affine layer matching PyTorch nn.Linear row-by-row."""
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    W_c = np.ascontiguousarray(W, dtype=np.float32)
    n = int(X_c.shape[0])
    d_out = int(W_c.shape[0])
    out = np.zeros((n, d_out), dtype=np.float32)
    if n == 0 or d_out == 0:
        return out
    b_c = np.ascontiguousarray(b, dtype=np.float32).reshape(-1) if b is not None else None
    for i in range(n):
        # Single-row dot product avoids GEMM tile-size dependence across batch sizes
        y_i = np.sum(W_c * X_c[i][None, :], axis=1, dtype=np.float32)
        if b_c is not None:
            y_i = y_i + b_c
        out[i] = y_i
    return out


def _layernorm_f32(X: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Row-independent float32 LayerNorm matching torch.nn.LayerNorm."""
    X_c = np.ascontiguousarray(X, dtype=np.float32)
    w_c = np.ascontiguousarray(weight, dtype=np.float32)
    b_c = np.ascontiguousarray(bias, dtype=np.float32)
    if X_c.shape[0] == 0:
        return X_c.copy()
    mu = np.mean(X_c, axis=1, keepdims=True, dtype=np.float32)
    diff = X_c - mu
    var = np.mean(diff * diff, axis=1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return (diff * inv) * w_c[None, :] + b_c[None, :]


def _silu_f32(X: np.ndarray) -> np.ndarray:
    """Exact SiLU matching PyTorch nn.SiLU() in float32."""
    x32 = np.asarray(X, dtype=np.float32)
    sig = (1.0 / (1.0 + np.exp(-np.clip(x32.astype(np.float64), -80.0, 80.0)))).astype(np.float32)
    return (x32 * sig).astype(np.float32)


def _slog1p(v: float) -> float:
    return math.copysign(math.log1p(abs(v)), v)


# ---------------------------------------------------------------------------
# 2. Pure-data Bundle & Canonical Adapter
# ---------------------------------------------------------------------------


_V3_BLOCK_ORDER: tuple[str, ...] = (
    "manual",
    "longitudinal_ts",
    "encounter",
    "modality_presence",
    "text_numeric",
    "text_num_neural",
    "text_embed_sem",
    "text_embed_drift",
    "text_svd",
    "text_splade_sparse",
    "text_temporal",
    "text_lexical",
    "cadence",
)
_BLOCK_PRIORITY: Mapping[str, int] = {nm: i for i, nm in enumerate(_V3_BLOCK_ORDER)}
_COMPACT_SET: frozenset[str] = frozenset(
    {
        "manual",
        "longitudinal_ts",
        "text_numeric",
        "text_embed_sem",
        "text_embed_drift",
        "text_svd",
        "text_num_neural",
        "neural_mil",
        "encounter",
        "modality_presence",
        "r10_prop_xmodal",
    }
)
_CADENCE_NAME_TOKENS: tuple[str, ...] = (
    "cadence",
    "burst",
    "days_since",
    "recency",
    "visit_count",
    "note_count",
    "n_obs",
    "n_notes",
    "time_span",
    "__count",
    "__missing",
    "__span",
    "__rate",
    "_miss",
    "_cnt",
)


@dataclass
class EvalBlockBundle:
    """Lightweight evaluation-time block container mirroring unified_v3._BlockBundle."""

    blocks: dict[str, np.ndarray]
    feature_names: dict[str, list[str]]
    block_order: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        for k in self.block_order:
            arr = self.blocks.get(k)
            if arr is not None:
                return int(arr.shape[0])
        return 0

    def concat(self, keys: Sequence[str] | None = None) -> np.ndarray:
        use = self.block_order if keys is None else tuple(k for k in keys if k in self.blocks)
        parts = [self.blocks[k] for k in use if k in self.blocks and self.blocks[k].shape[1] > 0]
        if not parts:
            return np.zeros((self.n_rows, 0), dtype=np.float64)
        return np.ascontiguousarray(parts[0] if len(parts) == 1 else np.hstack(parts), dtype=np.float64)

    def compact_matrix(self) -> np.ndarray:
        c_keys = tuple(k for k in self.block_order if k in _COMPACT_SET)
        if c_keys:
            return self.concat(c_keys)
        non_cad = tuple(k for k in self.block_order if k != "cadence")
        return self.concat(non_cad if non_cad else self.block_order)

    def with_scaled_block(self, name: str, weights: np.ndarray) -> EvalBlockBundle:
        if name not in self.blocks:
            return self
        w = np.asarray(weights, dtype=np.float64)
        keep = w > 1e-8
        nb = dict(self.blocks)
        nn = dict(self.feature_names)
        if not np.any(keep):
            nb.pop(name, None)
            nn.pop(name, None)
            no = tuple(k for k in self.block_order if k != name)
            return EvalBlockBundle(nb, nn, no) if no else self
        nb[name] = np.ascontiguousarray(self.blocks[name][:, keep] * w[None, keep], dtype=np.float64)
        nn[name] = [nm for nm, m in zip(self.feature_names[name], keep) if m]
        return EvalBlockBundle(nb, nn, self.block_order)

    def with_extra_block(self, name: str, mat: np.ndarray, names: Sequence[str]) -> EvalBlockBundle:
        nb = dict(self.blocks)
        nn = dict(self.feature_names)
        nb[name] = np.ascontiguousarray(mat, dtype=np.float64)
        nn[name] = list(names)
        order = self.block_order if name in self.block_order else (*self.block_order, name)
        return EvalBlockBundle(nb, nn, order)

    def without_blocks(self, drop_names: frozenset[str]) -> EvalBlockBundle:
        if not any(k in drop_names for k in self.blocks):
            return self
        nb = {k: v for k, v in self.blocks.items() if k not in drop_names}
        nn = {k: v for k, v in self.feature_names.items() if k not in drop_names}
        ord_n = tuple(k for k in self.block_order if k not in drop_names)
        return EvalBlockBundle(nb, nn, ord_n)


def _sanitize_eval_blocks(bf_raw: Any, n_rows: int) -> EvalBlockBundle:
    raw_b: Mapping[str, np.ndarray] = bf_raw.blocks
    raw_n: Mapping[str, list[str]] = getattr(bf_raw, "feature_names", {})
    raw_o: Sequence[str] = getattr(bf_raw, "block_order", tuple(raw_b.keys()))
    raw_o_list = list(raw_o)
    order = sorted(
        [k for k in raw_o_list if k in raw_b and raw_b[k].shape[1] > 0],
        key=lambda k: (_BLOCK_PRIORITY.get(k, 50), raw_o_list.index(k)),
    )
    blocks: dict[str, np.ndarray] = {}
    fnames: dict[str, list[str]] = {}
    for k in order:
        arr = np.asarray(raw_b[k], dtype=np.float64)
        blocks[k] = np.ascontiguousarray(np.where(np.isfinite(arr), arr, 0.0), dtype=np.float64)
        nm = list(raw_n.get(k, []))
        fnames[k] = nm if len(nm) == arr.shape[1] else [f"{k}__{j}" for j in range(arr.shape[1])]
    if not order:
        blocks["manual"] = np.zeros((n_rows, 0), dtype=np.float64)
        fnames["manual"] = []
        order = ["manual"]
    return EvalBlockBundle(blocks, fnames, tuple(order))


def _strip_cadence_eval_bundle(bf: EvalBlockBundle) -> EvalBlockBundle:
    """Exact mirror of unified_v3._strip_cadence_from_bundle."""
    nb: dict[str, np.ndarray] = {}
    nn: dict[str, list[str]] = {}
    order: list[str] = []
    for k in bf.block_order:
        if k in ("cadence", "modality_presence", "text_temporal"):
            continue
        arr = bf.blocks[k]
        names = list(bf.feature_names.get(k, [f"{k}__{j}" for j in range(arr.shape[1])]))
        keep = [
            j
            for j, nm in enumerate(names)
            if not any(tok in nm.lower() for tok in _CADENCE_NAME_TOKENS)
        ]
        if keep:
            nb[k] = np.ascontiguousarray(arr[:, keep], dtype=np.float64)
            nn[k] = [names[j] for j in keep]
            order.append(k)
    if not order:
        return EvalBlockBundle({"manual": np.zeros((bf.n_rows, 0), dtype=np.float64)}, {"manual": []}, ("manual",))
    return EvalBlockBundle(nb, nn, tuple(order))


@dataclass
class CanonicalAdapterSpec:
    """Exact pure-data mirror of unified_v3._CanonicalFeatureAdapter."""

    keep_idx: np.ndarray
    col_order: np.ndarray
    flip_mask: np.ndarray
    max_cols: int = 48

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        n = int(X_arr.shape[0])
        if self.keep_idx.size == 0 or self.col_order.size == 0 or X_arr.shape[1] == 0:
            return np.zeros((n, 0), dtype=np.float64)
        X_clean = np.where(np.isfinite(X_arr), X_arr, 0.0)
        X_k = X_clean[:, self.keep_idx]
        if self.flip_mask.size == X_k.shape[1]:
            if self.flip_mask.dtype == np.bool_:
                if np.any(self.flip_mask):
                    X_k = X_k.copy()
                    X_k[:, self.flip_mask] *= -1.0
            else:
                X_k = X_k * self.flip_mask[None, :]
        return np.ascontiguousarray(X_k[:, self.col_order], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Pure-data Base-Learner Predictors
# ---------------------------------------------------------------------------


@dataclass
class ConstPredictor:
    value: float
    kind: str = "const"

    def predict(self, n_rows: int) -> np.ndarray:
        return np.full(int(n_rows), float(self.value), dtype=np.float64)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        return self.predict(int(X.shape[0]))

    def predict_bundle(self, bf: EvalBlockBundle) -> np.ndarray:
        return self.predict(bf.n_rows)

    def predict_arm(self, bf: EvalBlockBundle, arm: int, sent_split: Any = None) -> np.ndarray:
        del arm, sent_split
        return self.predict(bf.n_rows)


@dataclass
class LinearPredictor:
    """Linear or logistic predictor with optional col_idx, adapter, standardization, and swap pair."""

    w: np.ndarray
    b0: float
    is_binary: bool = False
    clip_eps: float = _EPS
    col_idx: np.ndarray | None = None
    adapter: CanonicalAdapterSpec | None = None
    center: np.ndarray | None = None
    scale: np.ndarray | None = None
    clip_val: float | None = None
    w_sym: np.ndarray | None = None
    b0_sym: float | None = None
    anti_sym: bool = False
    input_source: str = "matrix"
    kind: str = "linear"

    def _prep(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if Xm.shape[0] == 0:
            return np.zeros((0, int(self.w.size)), dtype=np.float64)
        if self.adapter is not None:
            Xm = self.adapter.transform(Xm)
        elif self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        else:
            Xm = np.where(np.isfinite(Xm), Xm, 0.0)
        if self.center is not None and self.scale is not None:
            Xm = np.where(np.isfinite(Xm), Xm - self.center[None, :], 0.0) / self.scale[None, :]
        else:
            Xm = np.where(np.isfinite(Xm), Xm, 0.0)
        if self.clip_val is not None:
            Xm = np.clip(Xm, -float(self.clip_val), float(self.clip_val))
        return np.ascontiguousarray(Xm, dtype=np.float64)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = self._prep(X)
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.w.size == 0:
            val = float(np.clip(expit(np.clip(self.b0, -30.0, 30.0)), self.clip_eps, 1.0 - self.clip_eps)) if self.is_binary else float(self.b0)
            return np.full(n, val, dtype=np.float64)
        lin1 = self.b0 + _row_matvec(Xm, self.w)
        if self.is_binary:
            p1 = np.clip(expit(np.clip(lin1, -30.0, 30.0)), self.clip_eps, 1.0 - self.clip_eps)
            if self.w_sym is not None and self.b0_sym is not None:
                lin0 = self.b0_sym + _row_matvec(Xm, self.w_sym)
                p0 = np.clip(expit(np.clip(lin0, -30.0, 30.0)), self.clip_eps, 1.0 - self.clip_eps)
                return 0.5 * (p1 + (1.0 - p0))
            return p1
        if self.w_sym is not None and self.b0_sym is not None:
            lin2 = self.b0_sym + _row_matvec(Xm, self.w_sym)
            return 0.5 * (lin1 - lin2) if self.anti_sym else 0.5 * (lin1 + lin2)
        return lin1


@dataclass
class BlockLinearPredictor:
    """Exact pure-data mirror of ExactJointBlockRidgeModel and _fit_joint_block_logistic."""

    block_order: tuple[str, ...]
    means: dict[str, np.ndarray]
    lambdas: dict[str, float]
    coef: np.ndarray
    intercept: float
    scales: dict[str, np.ndarray] = field(default_factory=dict)
    clip_val: float | None = None
    is_binary: bool = False
    use_scaled_w: bool = False
    coef_sym: np.ndarray | None = None
    intercept_sym: float | None = None
    clip_eps: float = _EPS
    kind: str = "block_linear"

    def _centered_blocks(self, bf: EvalBlockBundle) -> list[np.ndarray]:
        n = bf.n_rows
        out: list[np.ndarray] = []
        for k in self.block_order:
            arr = bf.blocks.get(k)
            mu = self.means[k]
            if arr is None or arr.shape[1] != mu.size:
                Z = np.zeros((n, mu.size), dtype=np.float64)
            else:
                Z = np.asarray(arr, dtype=np.float64) - mu[None, :]
                sc = self.scales.get(k)
                if sc is not None and sc.size == mu.size:
                    Z = Z / sc[None, :]
                if self.clip_val is not None:
                    Z = np.clip(Z, -float(self.clip_val), float(self.clip_val))
            out.append(Z)
        return out

    def build_scaled_matrix(self, bf: EvalBlockBundle) -> np.ndarray:
        n = bf.n_rows
        cent = self._centered_blocks(bf)
        if not cent:
            return np.zeros((n, 0), dtype=np.float64)
        active = [
            float(self.lambdas[k])
            for k in self.block_order
            if math.isfinite(float(self.lambdas[k])) and float(self.lambdas[k]) > 0.0
        ]
        if not active:
            return np.ascontiguousarray(cent[0], dtype=np.float64)
        lam_ref = min(active)
        parts = [
            Bm_c * math.sqrt(max(lam_ref / max(float(self.lambdas[k]), 1e-8), 1e-6))
            for k, Bm_c in zip(self.block_order, cent, strict=True)
            if math.isfinite(float(self.lambdas[k])) and Bm_c.shape[1] > 0
        ]
        if not parts:
            return np.zeros((n, 0), dtype=np.float64)
        return np.ascontiguousarray(parts[0] if len(parts) == 1 else np.hstack(parts), dtype=np.float64)

    def predict_bundle(self, bf: EvalBlockBundle) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if not self.block_order or self.coef.size == 0:
            if self.is_binary:
                val = float(np.clip(expit(np.clip(self.intercept, -30.0, 30.0)), self.clip_eps, 1.0 - self.clip_eps))
                return np.full(n, val, dtype=np.float64)
            return np.full(n, float(self.intercept), dtype=np.float64)
        if self.use_scaled_w:
            Xs = self.build_scaled_matrix(bf)
            lin1 = self.intercept + _row_matvec(Xs, self.coef)
            if self.is_binary:
                p1 = np.clip(expit(np.clip(lin1, -30.0, 30.0)), self.clip_eps, 1.0 - self.clip_eps)
                if self.coef_sym is not None and self.intercept_sym is not None:
                    lin0 = self.intercept_sym + _row_matvec(Xs, self.coef_sym)
                    p0 = np.clip(expit(np.clip(lin0, -30.0, 30.0)), self.clip_eps, 1.0 - self.clip_eps)
                    return 0.5 * (p1 + (1.0 - p0))
                return p1
            return lin1
        # ExactJointBlockRidgeModel.predict path (exact block-by-block summation)
        cent = self._centered_blocks(bf)
        pred = np.full(n, float(self.intercept), dtype=np.float64)
        tot_all = sum(int(Bm_c.shape[1]) for Bm_c in cent)
        if int(self.coef.size) == tot_all:
            off = 0
            for k, Bm_c in zip(self.block_order, cent, strict=True):
                d_m = int(Bm_c.shape[1])
                c_m = self.coef[off : off + d_m]
                off += d_m
                if math.isfinite(float(self.lambdas[k])) and d_m > 0:
                    pred = pred + _row_matvec(Bm_c, c_m)
            return pred
        off = 0
        for k, Bm_c in zip(self.block_order, cent, strict=True):
            d_m = int(Bm_c.shape[1])
            if math.isfinite(float(self.lambdas[k])) and d_m > 0:
                c_m = self.coef[off : off + d_m]
                off += d_m
                pred = pred + _row_matvec(Bm_c, c_m)
        return pred


@dataclass
class PureLGBMPredictor:
    """LightGBM native text-model predictor (zero pickle, 0.0 exact vs LGBMClassifier/Regressor)."""

    model_str: str
    is_binary: bool = False
    sym_model_str: str | None = None
    sym_mode: str = "none"  # "none" | "swap_prob" | "anti_sym"
    y_loc: float = 0.0
    y_scale: float = 1.0
    clip_eps: float = _EPS
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    kind: str = "lgbm"
    _booster_cache: Any = field(default=None, init=False, repr=False)
    _sym_booster_cache: Any = field(default=None, init=False, repr=False)

    def _get_boosters(self) -> tuple[Any, Any]:
        import lightgbm as lgb

        if self._booster_cache is None and self.model_str:
            self._booster_cache = lgb.Booster(model_str=self.model_str)
        if self._sym_booster_cache is None and self.sym_model_str:
            self._sym_booster_cache = lgb.Booster(model_str=self.sym_model_str)
        return self._booster_cache, self._sym_booster_cache

    def _prep(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        if self.adapter is not None:
            Xm = self.adapter.transform(Xm)
        return np.ascontiguousarray(Xm, dtype=np.float64)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = self._prep(X)
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        b1, b2 = self._get_boosters()
        if b1 is None:
            return np.full(n, float(self.y_loc), dtype=np.float64)
        p1 = np.asarray(b1.predict(Xm, num_threads=1), dtype=np.float64).reshape(-1)
        if self.is_binary:
            p1 = np.clip(p1, self.clip_eps, 1.0 - self.clip_eps)
            if self.sym_mode == "swap_prob" and b2 is not None:
                p0 = np.clip(np.asarray(b2.predict(Xm, num_threads=1), dtype=np.float64).reshape(-1), self.clip_eps, 1.0 - self.clip_eps)
                return 0.5 * (p1 + (1.0 - p0))
            return p1
        if self.sym_mode == "anti_sym" and b2 is not None:
            p2 = np.asarray(b2.predict(Xm, num_threads=1), dtype=np.float64).reshape(-1)
            return self.y_loc + self.y_scale * (0.5 * (p1 - p2))
        return self.y_loc + self.y_scale * p1


@dataclass
class PureTreeForestPredictor:
    """Packed pure-NumPy CART / ExtraTrees walker (0.0 exact vs sklearn, zero pickle)."""

    children_left: np.ndarray    # int32 (N_nodes,)
    children_right: np.ndarray   # int32 (N_nodes,)
    feature: np.ndarray          # int32 (N_nodes,)
    threshold: np.ndarray        # float64 (N_nodes,)
    value: np.ndarray            # float64 (N_nodes,) — prob[1] for binary, mean for reg
    tree_offsets: np.ndarray     # int32 (n_trees + 1,)
    is_binary: bool = False
    clip_eps: float = _EPS
    anti_sym_forest: PureTreeForestPredictor | None = None
    y_mean: float = 0.0
    y_scale: float = 1.0
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    kind: str = "tree_forest"

    @classmethod
    def from_sklearn_estimators(
        cls,
        estimators: Sequence[Any],
        *,
        is_binary: bool = False,
        anti_sym_forest: PureTreeForestPredictor | None = None,
        y_mean: float = 0.0,
        y_scale: float = 1.0,
        adapter: CanonicalAdapterSpec | None = None,
        col_idx: np.ndarray | None = None,
    ) -> PureTreeForestPredictor:
        cl_list: list[np.ndarray] = []
        cr_list: list[np.ndarray] = []
        ft_list: list[np.ndarray] = []
        th_list: list[np.ndarray] = []
        vl_list: list[np.ndarray] = []
        offsets: list[int] = [0]
        for est in estimators:
            t = est.tree_
            cl_list.append(np.asarray(t.children_left, dtype=np.int32))
            cr_list.append(np.asarray(t.children_right, dtype=np.int32))
            ft_list.append(np.asarray(t.feature, dtype=np.int32))
            th_list.append(np.asarray(t.threshold, dtype=np.float64))
            raw_v = np.asarray(t.value, dtype=np.float64)
            if is_binary:
                if raw_v.ndim == 3 and raw_v.shape[2] >= 2:
                    v2 = raw_v[:, 0, :]
                    denom = np.maximum(v2[:, 0] + v2[:, 1], 1e-12)
                    vl_list.append(v2[:, 1] / denom)
                else:
                    vl_list.append(raw_v.reshape(-1))
            else:
                vl_list.append(raw_v.reshape(-1))
            offsets.append(offsets[-1] + int(t.node_count))
        if not cl_list:
            return cls(
                children_left=np.zeros(0, dtype=np.int32),
                children_right=np.zeros(0, dtype=np.int32),
                feature=np.zeros(0, dtype=np.int32),
                threshold=np.zeros(0, dtype=np.float64),
                value=np.zeros(0, dtype=np.float64),
                tree_offsets=np.zeros(1, dtype=np.int32),
                is_binary=is_binary,
                anti_sym_forest=anti_sym_forest,
                y_mean=y_mean,
                y_scale=y_scale,
                adapter=adapter,
                col_idx=col_idx,
            )
        return cls(
            children_left=np.concatenate(cl_list),
            children_right=np.concatenate(cr_list),
            feature=np.concatenate(ft_list),
            threshold=np.concatenate(th_list),
            value=np.concatenate(vl_list),
            tree_offsets=np.asarray(offsets, dtype=np.int32),
            is_binary=is_binary,
            anti_sym_forest=anti_sym_forest,
            y_mean=y_mean,
            y_scale=y_scale,
            adapter=adapter,
            col_idx=col_idx,
        )

    def _walk_raw(self, X: np.ndarray) -> np.ndarray:
        n = int(X.shape[0])
        n_trees = max(int(self.tree_offsets.size) - 1, 0)
        if n == 0 or n_trees == 0:
            return np.zeros(n, dtype=np.float64)
        # sklearn CART casts inputs to float32 before comparing against float64 threshold
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        acc = np.zeros(n, dtype=np.float64)
        cl = self.children_left
        cr = self.children_right
        ft = self.feature
        th = self.threshold
        vl = self.value
        offs = self.tree_offsets
        for t_i in range(n_trees):
            base = int(offs[t_i])
            end = int(offs[t_i + 1])
            cl_t = cl[base:end]
            cr_t = cr[base:end]
            ft_t = ft[base:end]
            th_t = th[base:end]
            vl_t = vl[base:end]
            nodes = np.zeros(n, dtype=np.int32)
            while True:
                left = cl_t[nodes]
                active = left >= 0
                if not np.any(active):
                    break
                idx_a = np.flatnonzero(active)
                nd_a = nodes[idx_a]
                go_l = X32[idx_a, ft_t[nd_a]] <= th_t[nd_a]
                nodes[idx_a] = np.where(go_l, left[idx_a], cr_t[nd_a])
            acc += vl_t[nodes]
        return acc / float(n_trees)

    def apply_single_tree_leaf_ids(self, X: np.ndarray) -> np.ndarray:
        """Return exact sklearn DecisionTreeClassifier.apply(X) leaf node IDs (tree 0)."""
        n = int(X.shape[0])
        if n == 0 or self.tree_offsets.size < 2:
            return np.zeros(n, dtype=np.int64)
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        base = int(self.tree_offsets[0])
        end = int(self.tree_offsets[1])
        cl_t = self.children_left[base:end]
        cr_t = self.children_right[base:end]
        ft_t = self.feature[base:end]
        th_t = self.threshold[base:end]
        nodes = np.zeros(n, dtype=np.int64)
        while True:
            left = cl_t[nodes]
            active = left >= 0
            if not np.any(active):
                break
            idx_a = np.flatnonzero(active)
            nd_a = nodes[idx_a]
            go_l = X32[idx_a, ft_t[nd_a]] <= th_t[nd_a]
            nodes[idx_a] = np.where(go_l, left[idx_a], cr_t[nd_a])
        return nodes

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        if self.adapter is not None:
            Xm = self.adapter.transform(Xm)
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.tree_offsets.size < 2:
            return np.full(n, float(self.y_mean), dtype=np.float64)
        p1 = self._walk_raw(Xm)
        if self.is_binary:
            return np.clip(p1, self.clip_eps, 1.0 - self.clip_eps)
        if self.anti_sym_forest is not None:
            p2 = self.anti_sym_forest._walk_raw(Xm)
            return self.y_mean + self.y_scale * (0.5 * (p1 - p2))
        return p1


@dataclass
class PackedGRFForest:
    """Packed pure-NumPy econml.grf.CausalForest walker (0.0 exact vs econml, zero pickle)."""

    children_left: np.ndarray    # int32 (N_nodes,)
    children_right: np.ndarray   # int32 (N_nodes,)
    feature: np.ndarray          # int32 (N_nodes,)
    threshold: np.ndarray        # float64 (N_nodes,)
    precond: np.ndarray          # float64 (N_nodes, 2)
    jac: np.ndarray              # float64 (N_nodes, 2, 2)
    tree_offsets: np.ndarray     # int32 (n_trees + 1,)

    @classmethod
    def from_econml_cf(cls, cf: Any) -> PackedGRFForest:
        cl_l: list[np.ndarray] = []
        cr_l: list[np.ndarray] = []
        ft_l: list[np.ndarray] = []
        th_l: list[np.ndarray] = []
        pr_l: list[np.ndarray] = []
        jc_l: list[np.ndarray] = []
        offs: list[int] = [0]
        for est in cf.estimators_:
            t = est.tree_
            cl_l.append(np.asarray(t.children_left, dtype=np.int32))
            cr_l.append(np.asarray(t.children_right, dtype=np.int32))
            ft_l.append(np.asarray(t.feature, dtype=np.int32))
            th_l.append(np.asarray(t.threshold, dtype=np.float64))
            pr_l.append(np.asarray(t.precond, dtype=np.float64))
            jc_l.append(np.asarray(t.jac, dtype=np.float64).reshape(-1, 2, 2))
            offs.append(offs[-1] + int(t.node_count))
        return cls(
            children_left=np.concatenate(cl_l),
            children_right=np.concatenate(cr_l),
            feature=np.concatenate(ft_l),
            threshold=np.concatenate(th_l),
            precond=np.concatenate(pr_l, axis=0),
            jac=np.concatenate(jc_l, axis=0),
            tree_offsets=np.asarray(offs, dtype=np.int32),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        X64 = np.ascontiguousarray(X, dtype=np.float64)
        n = int(X64.shape[0])
        n_trees = max(int(self.tree_offsets.size) - 1, 0)
        if n == 0 or n_trees == 0:
            return np.zeros(n, dtype=np.float64)
        alpha = np.zeros((n, 2), dtype=np.float64)
        jac_acc = np.zeros((n, 2, 2), dtype=np.float64)
        cl = self.children_left
        cr = self.children_right
        ft = self.feature
        th = self.threshold
        pr = self.precond
        jc = self.jac
        offs = self.tree_offsets
        for t_i in range(n_trees):
            base = int(offs[t_i])
            end = int(offs[t_i + 1])
            cl_t = cl[base:end]
            cr_t = cr[base:end]
            ft_t = ft[base:end]
            th_t = th[base:end]
            pr_t = pr[base:end]
            jc_t = jc[base:end]
            nodes = np.zeros(n, dtype=np.int32)
            while True:
                left = cl_t[nodes]
                active = left >= 0
                if not np.any(active):
                    break
                idx_a = np.flatnonzero(active)
                nd_a = nodes[idx_a]
                # econml GRF splits using float64 X directly
                go_l = X64[idx_a, ft_t[nd_a]] <= th_t[nd_a]
                nodes[idx_a] = np.where(go_l, left[idx_a], cr_t[nd_a])
            alpha += pr_t[nodes]
            jac_acc += jc_t[nodes]
        alpha /= float(n_trees)
        jac_acc /= float(n_trees)
        # Row-wise pinv for exact single vs batch invariance and singular-Jacobian safety
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            inv_j = np.linalg.pinv(jac_acc[i])
            out[i] = float((inv_j @ alpha[i])[0])
        return out


@dataclass
class PureCausalForestPredictor:
    """Anti-symmetrized pair of PackedGRFForests (exact 0.0 vs econml)."""

    cf_pos: PackedGRFForest
    cf_neg: PackedGRFForest
    y_scale: float = 1.0
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    kind: str = "causal_forest"

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        if self.adapter is not None:
            Xm = self.adapter.transform(Xm)
        if Xm.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        return 0.5 * float(self.y_scale) * (self.cf_pos.predict(Xm) - self.cf_neg.predict(Xm))


@dataclass
class PureResMLPPredictor:
    """Pure-NumPy float32 forward pass for _ResMLP (ZERO PyTorch at inference, 0.0 single vs batch)."""

    weights: dict[str, np.ndarray]
    is_binary: bool = False
    y_loc: float = 0.0
    y_scale: float = 1.0
    clip_eps: float = _EPS
    sym_weights: dict[str, np.ndarray] | None = None
    sym_mode: str = "none"  # "none" | "swap_prob" | "anti_sym"
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    kind: str = "resmlp"

    @staticmethod
    def extract_weights_from_torch(net: Any) -> dict[str, np.ndarray]:
        sd = net.state_dict()
        keys = (
            "in_proj.weight", "in_proj.bias",
            "in_ln.weight", "in_ln.bias",
            "b1_fc1.weight", "b1_fc1.bias", "b1_fc2.weight", "b1_fc2.bias", "b1_ln.weight", "b1_ln.bias",
            "b2_fc1.weight", "b2_fc1.bias", "b2_fc2.weight", "b2_fc2.bias", "b2_ln.weight", "b2_ln.bias",
            "head.weight", "head.bias",
        )
        return {k: np.ascontiguousarray(sd[k].detach().cpu().numpy(), dtype=np.float32) for k in keys if k in sd}

    @staticmethod
    def _forward_one(X: np.ndarray, w: Mapping[str, np.ndarray]) -> np.ndarray:
        n = int(X.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        X32 = np.ascontiguousarray(np.clip(np.where(np.isfinite(X), X, 0.0), -10.0, 10.0), dtype=np.float32)
        h = _row_matmul_f32(X32, w["in_proj.weight"], w["in_proj.bias"])
        h = _layernorm_f32(h, w["in_ln.weight"], w["in_ln.bias"])
        h = _silu_f32(h)
        # Residual block 1 (Pre-LN + SiLU, matching unified_v3._ResMLP)
        r1 = _layernorm_f32(h, w["b1_ln.weight"], w["b1_ln.bias"])
        r1 = _silu_f32(_row_matmul_f32(r1, w["b1_fc1.weight"], w["b1_fc1.bias"]))
        r1 = _row_matmul_f32(r1, w["b1_fc2.weight"], w["b1_fc2.bias"])
        h = h + r1
        # Residual block 2 (Pre-LN + SiLU, matching unified_v3._ResMLP)
        r2 = _layernorm_f32(h, w["b2_ln.weight"], w["b2_ln.bias"])
        r2 = _silu_f32(_row_matmul_f32(r2, w["b2_fc1.weight"], w["b2_fc1.bias"]))
        r2 = _row_matmul_f32(r2, w["b2_fc2.weight"], w["b2_fc2.bias"])
        h = h + r2
        # Head
        out = _row_matmul_f32(h, w["head.weight"], w["head.bias"]).reshape(-1)
        return out.astype(np.float64)

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        if self.adapter is not None:
            Xm = self.adapter.transform(Xm)
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if not self.weights:
            return np.full(n, float(self.y_loc), dtype=np.float64)
        z1 = self._forward_one(Xm, self.weights)
        if self.is_binary:
            p1 = np.clip(expit(np.clip(z1, -25.0, 25.0)), self.clip_eps, 1.0 - self.clip_eps)
            if self.sym_mode == "swap_prob" and self.sym_weights is not None:
                z0 = self._forward_one(Xm, self.sym_weights)
                p0 = np.clip(expit(np.clip(z0, -25.0, 25.0)), self.clip_eps, 1.0 - self.clip_eps)
                return 0.5 * (p1 + (1.0 - p0))
            return p1
        if self.sym_mode == "anti_sym" and self.sym_weights is not None:
            z2 = self._forward_one(Xm, self.sym_weights)
            return self.y_loc + self.y_scale * (0.5 * (z1 - z2))
        return self.y_loc + self.y_scale * z1


@dataclass
class Spline1DRBFSpec:
    """Per-column quantile-RBF 1D spline block matching _build_pair_spline_blocks."""

    col_in_scan: int
    qs: np.ndarray      # (k,)
    hs: np.ndarray      # (k,)
    mu: np.ndarray      # (k,)
    sd: np.ndarray      # (k,)


@dataclass
class PairSplinePredictorV2:
    """Exact pure-data mirror of _fit_pair_spline_model & _build_pair_spline_blocks."""

    scan_idx: np.ndarray
    lin_idx: np.ndarray
    sp_specs: list[tuple[int, int, float, float, float]]          # ordered (col_in_scan, kind:0=x^2/1=|x|/2=max(|x|-q67,0), mu, sd, q67)
    pair_specs: list[tuple[int, int, float, float]]               # (i_in_scan, j_in_scan, mu, sd)
    tri_mode: str                                                 # "none" | "s3" | "dedup"
    tri_s3_idx: np.ndarray | None
    tri_m3: np.ndarray | None
    tri_sd3: np.ndarray | None
    tri_dedup: np.ndarray | None
    tri_flips: np.ndarray | None
    tri_specs: list[tuple[int, int, int, float, float]]
    spline1d_specs: list[Spline1DRBFSpec]
    head: BlockLinearPredictor
    col_idx: np.ndarray | None = None
    kind: str = "pair_spline_v2"

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        X_clean = np.where(np.isfinite(Xm), Xm, 0.0)
        X_sc = X_clean[:, self.scan_idx] if self.scan_idx.size > 0 else np.zeros((n, 0), dtype=np.float64)

        main_parts: list[np.ndarray] = [X_sc[:, self.lin_idx]]
        if self.sp_specs:
            sp_cols: list[np.ndarray] = []
            for c_i, kind_s, mu_s, sd_s, q67 in self.sp_specs:
                xv = X_sc[:, c_i]
                if kind_s == 0:
                    raw = xv * xv
                elif kind_s == 1:
                    raw = np.abs(xv)
                else:
                    raw = np.maximum(np.abs(xv) - q67, 0.0)
                sp_cols.append(np.clip((raw - mu_s) / sd_s, -8.0, 8.0))
            main_parts.append(np.column_stack(sp_cols))
        main_mat = np.ascontiguousarray(np.hstack(main_parts) if len(main_parts) > 1 else main_parts[0], dtype=np.float64)

        blocks: dict[str, np.ndarray] = {"main": main_mat}
        fnames: dict[str, list[str]] = {"main": []}
        order: list[str] = ["main"]

        if self.spline1d_specs:
            s1_parts: list[np.ndarray] = []
            for sp1 in self.spline1d_specs:
                xq = X_sc[:, sp1.col_in_scan]
                bq = np.exp(-0.5 * ((xq[:, None] - sp1.qs[None, :]) / sp1.hs[None, :]) ** 2)
                s1_parts.append(np.clip((bq - sp1.mu[None, :]) / sp1.sd[None, :], -8.0, 8.0))
            if s1_parts:
                blocks["spline1d"] = np.ascontiguousarray(np.hstack(s1_parts), dtype=np.float64)
                fnames["spline1d"] = []
                order.append("spline1d")

        inter_cols: list[np.ndarray] = []
        for ii, jj, mu_p, sd_p in self.pair_specs:
            inter_cols.append(np.clip((X_sc[:, ii] * X_sc[:, jj] - mu_p) / sd_p, -8.0, 8.0))
        if self.tri_specs and self.tri_mode != "none":
            if self.tri_mode == "s3" and self.tri_s3_idx is not None and self.tri_m3 is not None and self.tri_sd3 is not None:
                Z3 = np.tanh((X_clean[:, self.tri_s3_idx] - self.tri_m3[None, :]) / self.tri_sd3[None, :])
            elif self.tri_mode == "dedup" and self.tri_dedup is not None and self.tri_flips is not None:
                Z3 = np.tanh(X_sc[:, self.tri_dedup] * self.tri_flips[None, :])
            else:
                Z3 = np.zeros((n, 0), dtype=np.float64)
            if Z3.shape[1] > 0:
                for ii, jj, kk, mu_t, sd_t in self.tri_specs:
                    inter_cols.append(np.clip((Z3[:, ii] * Z3[:, jj] * Z3[:, kk] - mu_t) / sd_t, -8.0, 8.0))
        if inter_cols:
            blocks["inter"] = np.ascontiguousarray(np.column_stack(inter_cols), dtype=np.float64)
            fnames["inter"] = []
            order.append("inter")

        bf_ps = EvalBlockBundle(blocks, fnames, tuple(order))
        return self.head.predict_bundle(bf_ps)


@dataclass
class NystromKernelMapSpec:
    """Exact pure-data mirror of _ScalableNystromKernelMap."""

    kind: str                  # "rbf" | "laplacian" | "poly2"
    gamma: float
    sqrt_w: np.ndarray | None
    landmarks: np.ndarray      # (m, d)
    proj: np.ndarray           # (m, r)
    rms: float

    def transform(self, X: np.ndarray) -> np.ndarray:
        n = int(X.shape[0])
        r = int(self.proj.shape[1]) if self.proj.ndim == 2 else 0
        if n == 0 or r == 0 or self.landmarks.shape[0] == 0:
            return np.zeros((n, r), dtype=np.float64)
        Xc = np.ascontiguousarray(X, dtype=np.float64)
        if self.sqrt_w is not None:
            Xc = Xc * self.sqrt_w[None, :]
        L = self.landmarks
        l2 = np.sum(L * L, axis=1)
        out = np.zeros((n, r), dtype=np.float64)
        proj_t = np.ascontiguousarray(self.proj.T, dtype=np.float64)
        inv_rms = 1.0 / max(float(self.rms), 1e-8)
        for i in range(n):
            xi = Xc[i]
            dot_i = np.sum(L * xi[None, :], axis=1)
            if self.kind == "poly2":
                k_row = (1.0 + dot_i) ** 2
            else:
                d2 = np.maximum(float(np.sum(xi * xi)) + l2 - 2.0 * dot_i, 0.0)
                if self.kind == "laplacian":
                    k_row = np.exp(-self.gamma * np.sqrt(d2))
                else:
                    k_row = np.exp(-self.gamma * d2)
            out[i] = np.sum(proj_t * k_row[None, :], axis=1) * inv_rms
        return out


@dataclass
class KernelBlockPredictor:
    """Handles _fit_nystrom_kernel_model and _fit_multiscale_rbf_laplacian_model."""

    adapter: CanonicalAdapterSpec | None
    mu_x: np.ndarray | None
    scale_x: np.ndarray | None
    maps: list[tuple[str, NystromKernelMapSpec]]
    head: BlockLinearPredictor
    include_lin_block: bool = False
    col_idx: np.ndarray | None = None
    kind: str = "kernel_block"

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.adapter is not None:
            Xz = self.adapter.transform(Xm)
        else:
            Xz = np.where(np.isfinite(Xm), Xm, 0.0)
        if self.mu_x is not None and self.scale_x is not None:
            Xz = (Xz - self.mu_x[None, :]) / self.scale_x[None, :]
        blocks: dict[str, np.ndarray] = {}
        fnames: dict[str, list[str]] = {}
        order: list[str] = []
        if self.include_lin_block and Xz.shape[1] > 0:
            blocks["lin"] = Xz
            fnames["lin"] = [f"lin_{j}" for j in range(Xz.shape[1])]
            order.append("lin")
        for bnm, kmap in self.maps:
            Z_k = kmap.transform(Xz)
            if Z_k.shape[1] > 0:
                blocks[bnm] = Z_k
                fnames[bnm] = [f"{bnm}_{j}" for j in range(Z_k.shape[1])]
                order.append(bnm)
        bf_k = EvalBlockBundle(blocks, fnames, tuple(order))
        return self.head.predict_bundle(bf_k)


@dataclass
class Additive1DGridSpec:
    """Single 1D RKHS feature map inside _fit_additive_multiscale_1d_rkhs_model."""

    col_loc: int
    bw: float
    grid: np.ndarray      # (m,)
    W_g: np.ndarray       # (m, r)
    mu_p: np.ndarray      # (r,)
    rms: float


@dataclass
class Additive1DRKHSPredictor:
    """Exact pure-data mirror of _fit_additive_multiscale_1d_rkhs_model."""

    sel_cols: np.ndarray
    mu_j: np.ndarray
    sd_j: np.ndarray
    blocks: list[tuple[str, float, list[Additive1DGridSpec]]]
    head: BlockLinearPredictor
    anti_sym_head: BlockLinearPredictor | None = None
    col_idx: np.ndarray | None = None
    kind: str = "additive_1d_rkhs"

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        if self.col_idx is not None:
            Xm = Xm[:, self.col_idx]
        n = int(Xm.shape[0])
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        X_clean = np.where(np.isfinite(Xm), Xm, 0.0)
        Xs = X_clean[:, self.sel_cols]
        Zs = np.clip((Xs - self.mu_j[None, :]) / self.sd_j[None, :], -6.0, 6.0)
        b_dict: dict[str, np.ndarray] = {"main": Zs}
        f_dict: dict[str, list[str]] = {"main": []}
        order: list[str] = ["main"]
        for bnm, blk_rms, grids in self.blocks:
            parts: list[np.ndarray] = []
            for gs in grids:
                v = Zs[:, gs.col_loc]
                inv_2bw2 = 0.5 / (float(gs.bw) * float(gs.bw))
                dq = v[:, None] - gs.grid[None, :]
                K_g = np.exp(-inv_2bw2 * (dq * dq))
                P_g = _row_matmul(K_g, gs.W_g) - gs.mu_p[None, :]
                parts.append(P_g / max(float(gs.rms), 1e-8))
            if parts:
                M_b = np.hstack(parts) / max(float(blk_rms), 1e-8)
                b_dict[bnm] = np.ascontiguousarray(M_b, dtype=np.float64)
                f_dict[bnm] = []
                order.append(bnm)
        bf_a = EvalBlockBundle(b_dict, f_dict, tuple(order))
        p1 = self.head.predict_bundle(bf_a)
        if self.anti_sym_head is not None:
            p2 = self.anti_sym_head.predict_bundle(bf_a)
            return 0.5 * (p1 - p2)
        return p1


@dataclass
class MeanRecenterHuberPredictor:
    """Exact pure-data mirror of _fit_mr_huber_linear and _fit_mr_huber_lgb."""

    base_block: BlockLinearPredictor | None
    base_lgb: PureLGBMPredictor | None
    d0: float
    med_r: float
    d_aux: int
    b0_s: float
    w_s: np.ndarray | None
    b0_d: float
    w_d: np.ndarray | None
    huber_coef: np.ndarray | None = None
    huber_intercept: float = 0.0
    use_huber_linear: bool = False
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    kind: str = "mr_huber"

    def predict(self, bf: EvalBlockBundle, X_mat: np.ndarray | None = None) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        if self.base_lgb is not None and X_mat is not None:
            Xa = X_mat[:, self.col_idx] if self.col_idx is not None else X_mat
            p0 = self.base_lgb.predict_matrix(Xa)
        elif self.use_huber_linear and self.base_block is not None and self.huber_coef is not None:
            Xs = self.base_block.build_scaled_matrix(bf)
            Xa = self.adapter.transform(Xs) if self.adapter is not None else Xs
            p0 = float(self.huber_intercept) + _row_matvec(Xa, self.huber_coef)
        elif self.base_block is not None:
            return self.base_block.predict_bundle(bf)
        else:
            return np.full(n, float(self.d0), dtype=np.float64)
        if self.w_s is not None and self.w_d is not None:
            d_a = int(self.d_aux)
            S = np.column_stack([np.abs(p0)] + ([Xa[:, :d_a] ** 2] if d_a > 0 else []))
            s_q = np.maximum(float(self.b0_s) + _row_matvec(S, self.w_s), 0.1 * float(self.med_r))
            return p0 + float(self.b0_d) + s_q * float(self.w_d[0])
        return p0 + float(self.d0)


@dataclass
class HuberRLearnerPredictor:
    """Exact pure-data mirror of _fit_huber_r_learner."""

    jb: BlockLinearPredictor
    adapter: CanonicalAdapterSpec | None
    psi_r: float
    coef: np.ndarray
    kind: str = "huber_r"

    def predict_bundle(self, bf: EvalBlockBundle) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        Xs = self.jb.build_scaled_matrix(bf)
        if self.adapter is not None:
            Xs = self.adapter.transform(Xs)
        if Xs.shape[1] == 0 or self.coef.size == 0:
            return np.full(n, float(self.psi_r), dtype=np.float64)
        return self.psi_r + _row_matvec(Xs, self.coef)


@dataclass
class XLearnerPredictor:
    """Evaluates (1 - e) * x1(bf) + e * x0(bf)."""

    x0: BlockLinearPredictor
    x1: BlockLinearPredictor
    kind: str = "x_learner"

    def predict_bundle(self, bf: EvalBlockBundle, e_eval: np.ndarray) -> np.ndarray:
        if bf.n_rows == 0:
            return np.zeros(0, dtype=np.float64)
        return (1.0 - e_eval) * self.x1.predict_bundle(bf) + e_eval * self.x0.predict_bundle(bf)


@dataclass
class DinaLogitPredictor:
    """Pure-data predictor for dina_bin, dina_spline_bin, and dina_gbdt_bin."""

    mode: str                         # "linear" | "spline" | "gbdt"
    jb: BlockLinearPredictor | None = None
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    w: np.ndarray | None = None
    b0: float = 0.0
    w_neg: np.ndarray | None = None
    b0_neg: float = 0.0
    # Spline mode fields
    top_ds: np.ndarray | None = None
    mu_ds: np.ndarray | None = None
    sd_ds: np.ndarray | None = None
    ecdf_specs: list[tuple[int, np.ndarray, np.ndarray, list[tuple[int, float, float]]]] = field(default_factory=list)
    pair_specs: list[tuple[int, int, float, float]] = field(default_factory=list)
    # GBDT mode fields
    th0: float = 0.0
    n_steps: int = 0
    eta: float = 0.5
    gbdt_steps: list[PureLGBMPredictor] = field(default_factory=list)
    kind: str = "dina_logit"

    def predict_tau(
        self,
        bf: EvalBlockBundle,
        Xc: np.ndarray,
        Xt: np.ndarray,
        e_eval: np.ndarray,
        mu0_eval: np.ndarray,
        mu1_eval: np.ndarray,
    ) -> np.ndarray:
        from oci.models import dina as dina_mod

        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        dn = dina_mod.nuisances(e_eval, mu0_eval, mu1_eval)
        if self.mode == "linear":
            assert self.jb is not None and self.w is not None
            Xd = self.jb.build_scaled_matrix(bf)
            if self.adapter is not None:
                Xd = self.adapter.transform(Xd)
            th = _row_matvec(Xd, self.w) + float(self.b0)
        elif self.mode == "spline":
            assert self.top_ds is not None and self.mu_ds is not None and self.sd_ds is not None
            assert self.w is not None and self.w_neg is not None
            Xds = Xc[:, self.top_ds]
            Zds = np.clip((Xds - self.mu_ds[None, :]) / self.sd_ds[None, :], -6.0, 6.0)
            cols: list[np.ndarray] = [Zds]
            for j_loc, u_vals, cdf_v, norm_specs in self.ecdf_specs:
                u = 2.0 * np.interp(Xds[:, j_loc], u_vals, cdf_v, left=0.0, right=1.0) - 1.0
                raws = (u, np.maximum(u + 0.5, 0.0), np.maximum(u, 0.0), np.maximum(u - 0.5, 0.0))
                for idx_h, m_b, s_b in norm_specs:
                    cols.append(np.clip((raws[idx_h] - m_b) / s_b, -6.0, 6.0)[:, None])
            for ii, jj, m_p, s_p in self.pair_specs:
                pr = Zds[:, ii] * Zds[:, jj]
                cols.append(np.clip((pr - m_p) / s_p, -6.0, 6.0)[:, None])
            Phi = np.ascontiguousarray(np.hstack(cols), dtype=np.float64)
            th_p = _row_matvec(Phi, self.w) + float(self.b0)
            th_n = _row_matvec(Phi, self.w_neg) + float(self.b0_neg)
            th = 0.5 * (th_p - th_n)
        else:
            # GBDT Newton IRLS mode
            if self.n_steps == 0 or not self.gbdt_steps:
                th = np.full(n, float(self.th0), dtype=np.float64)
            elif self.n_steps == 1:
                d1 = self.gbdt_steps[0].predict_matrix(Xt)
                th = np.clip(self.th0 + self.eta * d1, -12.0, 12.0)
            else:
                d1 = self.gbdt_steps[0].predict_matrix(Xt)
                d2 = self.gbdt_steps[1].predict_matrix(Xt)
                th = np.clip(self.th0 + 0.5 * d1 + self.eta * d2, -12.0, 12.0)
        p0, p1 = dina_mod.counterfactuals(th, dn["a"], dn["nu"])
        return p1 - p0


# ---------------------------------------------------------------------------
# 4. Cross-Modal Bilinear, Sentence-Set, MKL-Tensor, and NumKM Feature Specs
# ---------------------------------------------------------------------------


@dataclass
class CrossModalBilinearSpec:
    """Exact pure-data mirror of round3_components.CrossModalBilinearModel (ZERO tr arrays)."""

    pool_block_map: dict[str, list[str]]
    # lin_specs: nm -> (mu_raw, rms_row, mu_z, W_proj, out_dim, top_r2)
    lin_specs: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray, int, int]]
    # quad_specs: nm -> (r2, W_orth, mu_q, rms_q, mu_qc, W_proj, out_dim)
    quad_specs: dict[str, tuple[int, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, int]]
    # sp_specs: nm -> (keep_mask, mu0, sd_k, ord_sp)
    sp_specs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]]
    hit_specs: list[tuple[Any, ...]]
    parent_specs: list[tuple[str, np.ndarray, float, float, float]]
    sent_pool_spec: FittedSentenceSetSpec | None = None
    kind: str = "xmodal_bilin"

    @classmethod
    def from_model(
        cls,
        model: Any,
        pool_block_map: Mapping[str, Sequence[str]],
        sent_pool_spec: FittedSentenceSetSpec | None = None,
    ) -> CrossModalBilinearSpec:
        lin_s = {
            str(nm): (
                np.ascontiguousarray(sp.mu_raw, dtype=np.float64),
                float(sp.rms_row),
                np.ascontiguousarray(sp.mu_z, dtype=np.float64),
                np.ascontiguousarray(sp.W_proj, dtype=np.float64),
                int(sp.out_dim),
                int(sp.top_r2),
            )
            for nm, sp in model.lin_specs.items()
        }
        quad_s = {
            str(nm): (
                int(sp.r2),
                np.ascontiguousarray(sp.W_orth, dtype=np.float64),
                np.ascontiguousarray(sp.mu_q, dtype=np.float64),
                float(sp.rms_q),
                np.ascontiguousarray(sp.mu_qc, dtype=np.float64),
                np.ascontiguousarray(sp.W_proj, dtype=np.float64),
                int(sp.out_dim),
            )
            for nm, sp in model.quad_specs.items()
        }
        sp_s = {
            str(nm): (
                np.ascontiguousarray(sp.keep_mask, dtype=bool),
                np.ascontiguousarray(sp.mu0, dtype=np.float64),
                np.ascontiguousarray(sp.sd_k, dtype=np.float64),
                [int(j) for j in sp.ord_sp],
            )
            for nm, sp in model.sp_specs.items()
        }
        return cls(
            pool_block_map={str(k): [str(b) for b in v] for k, v in pool_block_map.items()},
            lin_specs=lin_s,
            quad_specs=quad_s,
            sp_specs=sp_s,
            hit_specs=list(model.hit_specs),
            parent_specs=[
                (str(nm), np.ascontiguousarray(u, dtype=np.float64), float(mu), float(sd), float(sgn))
                for nm, u, mu, sd, sgn in model.parent_specs
            ],
            sent_pool_spec=sent_pool_spec,
        )

    def _to_live_model(self) -> Any:
        from .round3_components import (
            CrossModalBilinearModel,
            _R10LinearPoolSpec,
            _R10QuadPoolSpec,
            _R10SparsePoolSpec,
        )

        lin_m = {
            nm: _R10LinearPoolSpec(mu_raw=a, rms_row=b, mu_z=c, W_proj=d, out_dim=e, top_r2=f)
            for nm, (a, b, c, d, e, f) in self.lin_specs.items()
        }
        quad_m = {
            nm: _R10QuadPoolSpec(r2=a, W_orth=b, mu_q=c, rms_q=d, mu_qc=e, W_proj=f, out_dim=g)
            for nm, (a, b, c, d, e, f, g) in self.quad_specs.items()
        }
        sp_m = {
            nm: _R10SparsePoolSpec(keep_mask=a, mu0=b, sd_k=c, ord_sp=d)
            for nm, (a, b, c, d) in self.sp_specs.items()
        }
        z0 = np.zeros((0, 0), dtype=np.float64)
        return CrossModalBilinearModel(
            lin_specs=lin_m,
            quad_specs=quad_m,
            sp_specs=sp_m,
            hit_specs=self.hit_specs,
            parent_specs=self.parent_specs,
            Z_tr_cf=z0,
            P_tr_cf=z0,
        )

    def transform_bundle(
        self,
        bf: EvalBlockBundle,
        sent_split: Any = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = bf.n_rows
        if (not self.hit_specs and not self.parent_specs) or n == 0:
            return np.zeros((n, len(self.hit_specs)), dtype=np.float64), np.zeros((n, len(self.parent_specs)), dtype=np.float64)
        pools_ev: list[tuple[str, np.ndarray]] = []
        for pnm, bkeys in self.pool_block_map.items():
            mats: list[np.ndarray] = []
            for bk in bkeys:
                if bk == "__sent_set__" and self.sent_pool_spec is not None:
                    z_ss, _ = self.sent_pool_spec.transform(sent_split, n)
                    if z_ss.shape[1] > 0:
                        mats.append(z_ss)
                elif "::" in bk:
                    blk_nm, pfx = bk.split("::", 1)
                    if blk_nm in bf.blocks and bf.blocks[blk_nm].ndim == 2 and bf.blocks[blk_nm].shape[1] > 0:
                        arr_b = bf.blocks[blk_nm]
                        nms_b = bf.feature_names.get(blk_nm, [])
                        if pfx == "__other__":
                            idx_b = [
                                j for j in range(arr_b.shape[1])
                                if not (
                                    j < len(nms_b)
                                    and (
                                        nms_b[j].startswith("ts__labs__")
                                        or nms_b[j].startswith("ts__vitals__")
                                        or nms_b[j].startswith("ts__pros__")
                                    )
                                )
                            ]
                        else:
                            idx_b = [j for j in range(min(arr_b.shape[1], len(nms_b))) if nms_b[j].startswith(pfx)]
                        if idx_b:
                            mats.append(np.ascontiguousarray(arr_b[:, idx_b], dtype=np.float64))
                elif bk in bf.blocks and bf.blocks[bk].ndim == 2 and bf.blocks[bk].shape[1] > 0:
                    mats.append(bf.blocks[bk])
            if mats:
                pools_ev.append((pnm, np.hstack(mats) if len(mats) > 1 else mats[0]))
        return self._to_live_model().transform(pools_ev)


@dataclass
class SentenceSetAxisSpec:
    """Collapsed linear sentence-set RBF kernel projection (ZERO patient lists on disk!)."""

    use_novel: bool
    use_late_intra: bool
    gammas: tuple[float, ...]
    med_u: float
    tr_unique_embeds: np.ndarray     # (m_tr, d) float32/float64
    W_sent: np.ndarray               # (m_tr, r) float64 = P_tr_valid^T @ inv_sq_valid
    w_tr_mean: np.ndarray            # (m_tr,) float64 = mean over valid tr rows of P_tr
    offset_vec: np.ndarray           # (r,) float64 = (col_m - tot_m) @ inv_sq_valid
    sum_inv_sq: np.ndarray           # (r,) float64 = sum(inv_sq_valid, axis=0)
    s_fac: float
    tied_blocks: list[tuple[int, int]]
    feat_names: list[str]
    # Optional Nystrom sentence landmarks (when m_tr > max_exact_sentences)
    nystrom_mode: bool = False
    ny_landmarks: np.ndarray | None = None   # (L, d)
    ny_W_L: np.ndarray | None = None         # (L, r_L)
    ny_W_phi: np.ndarray | None = None       # (r_L, r) = Z_pat_tr_valid^T @ inv_sq_valid
    ny_phi_mean: np.ndarray | None = None    # (r_L,) = mean(Z_pat_tr_valid, axis=0)

    def _cap(self, feats: np.ndarray) -> np.ndarray:
        capped = np.clip(feats, -8.0, 8.0)
        for lo, hi in self.tied_blocks:
            blk = feats[:, lo:hi]
            norm = np.linalg.norm(blk, axis=1, keepdims=True)
            capped[:, lo:hi] = blk * (8.0 / np.maximum(norm, 8.0))
        return capped

    def transform(self, sent_split: Any, n_rows: int) -> np.ndarray:
        r = len(self.feat_names)
        if n_rows == 0 or r == 0:
            return np.zeros((n_rows, r), dtype=np.float64)
        if sent_split is None or not getattr(sent_split, "active", False):
            return np.zeros((n_rows, r), dtype=np.float64)
        if self.use_late_intra:
            pats = sent_split.pat_late_intra
            p_wts = sent_split.pat_late_intra_weights
        elif self.use_novel:
            pats = sent_split.pat_novel
            p_wts = sent_split.pat_novel_weights
        else:
            pats = sent_split.pat_all
            p_wts = None
        if pats is None:
            return np.zeros((n_rows, r), dtype=np.float64)
        Ue = np.asarray(sent_split.unique_embeds, dtype=np.float64)
        out = np.zeros((n_rows, r), dtype=np.float64)
        if Ue.shape[0] == 0:
            return out
        inv_g = 1.0 / float(max(len(self.gammas), 1))
        inv_med = 1.0 / max(float(self.med_u), 1e-12)
        if (
            self.nystrom_mode
            and self.ny_landmarks is not None
            and self.ny_W_L is not None
            and self.ny_W_phi is not None
            and self.ny_phi_mean is not None
        ):
            E_L = np.asarray(self.ny_landmarks, dtype=np.float64)
            a2_L = np.sum(E_L * E_L, axis=1)
            W_L = np.asarray(self.ny_W_L, dtype=np.float64)
            W_phi_t = np.ascontiguousarray(self.ny_W_phi.T, dtype=np.float64)
            for i in range(n_rows):
                ids = pats[i]
                if not ids:
                    continue
                idx_arr = np.asarray(ids, dtype=np.int64)
                Eq = Ue[idx_arr]
                a2_q = np.sum(Eq * Eq, axis=1)
                d2 = np.maximum(a2_q[:, None] + a2_L[None, :] - 2.0 * (Eq @ E_L.T), 0.0)
                K_eL = np.zeros_like(d2)
                for g in self.gammas:
                    K_eL += np.exp(-float(g) * d2 * inv_med) * inv_g
                Phi_q = K_eL @ W_L
                if p_wts is not None and i < len(p_wts) and p_wts[i] is not None and len(p_wts[i]) == len(ids):
                    wq = np.asarray(p_wts[i], dtype=np.float64)
                    z_i = np.sum(Phi_q * wq[:, None], axis=0)
                else:
                    z_i = np.mean(Phi_q, axis=0)
                mean_q_col = float(np.dot(z_i, self.ny_phi_mean))
                raw_r = np.sum(W_phi_t * z_i[None, :], axis=1)
                out[i] = (raw_r - self.offset_vec - mean_q_col * self.sum_inv_sq) * self.s_fac
            return self._cap(out)

        Utr = np.asarray(self.tr_unique_embeds, dtype=np.float64)
        if Utr.shape[0] == 0:
            return out
        a2_tr = np.sum(Utr * Utr, axis=1)
        W_sent_t = np.ascontiguousarray(self.W_sent.T, dtype=np.float64)
        for i in range(n_rows):
            ids = pats[i]
            if not ids:
                continue
            idx_arr = np.asarray(ids, dtype=np.int64)
            Eq = Ue[idx_arr]
            a2_q = np.sum(Eq * Eq, axis=1)
            d2 = np.maximum(a2_q[:, None] + a2_tr[None, :] - 2.0 * (Eq @ Utr.T), 0.0)
            K_sent = np.zeros_like(d2)
            for g in self.gammas:
                K_sent += np.exp(-float(g) * d2 * inv_med) * inv_g
            if p_wts is not None and i < len(p_wts) and p_wts[i] is not None and len(p_wts[i]) == len(ids):
                wq = np.asarray(p_wts[i], dtype=np.float64)
                k_sent = np.sum(K_sent * wq[:, None], axis=0)
            else:
                k_sent = np.mean(K_sent, axis=0)
            mean_q_col = float(np.dot(k_sent, self.w_tr_mean))
            raw_r = np.sum(W_sent_t * k_sent[None, :], axis=1)
            out[i] = (raw_r - self.offset_vec - mean_q_col * self.sum_inv_sq) * self.s_fac
        return self._cap(out)


@dataclass
class FittedSentenceSetSpec:
    """Collection of sentence-set spectral axes (all / novel / late_intra)."""

    axes: list[SentenceSetAxisSpec] = field(default_factory=list)

    def transform(self, sent_split: Any, n_rows: int) -> tuple[np.ndarray, list[str]]:
        if not self.axes:
            return np.zeros((n_rows, 0), dtype=np.float64), []
        parts: list[np.ndarray] = []
        names: list[str] = []
        for ax in self.axes:
            parts.append(ax.transform(sent_split, n_rows))
            names.extend(ax.feat_names)
        return np.ascontiguousarray(np.hstack(parts), dtype=np.float64), names


@dataclass
class MKLStructKernelSpec:
    """Per-modality structured kernel params for MKL-Tensor (only saved if MKL weight > 0)."""

    block_name: str
    keep_mask: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    Xt: np.ndarray           # (n_tr, p_keep) standardized clipped training landmarks
    a2_t: np.ndarray         # (n_tr,)
    med_d2: float
    med_d: float
    # Optional R10 ridge-whitened SVD preprocess for text_lexical
    lex_mu_raw: np.ndarray | None = None
    lex_rms_row: float = 1.0
    lex_mu_z: np.ndarray | None = None
    lex_W_proj: np.ndarray | None = None

    def eval_kernels(self, X_ev: np.ndarray | None, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        n_t = int(self.Xt.shape[0])
        if X_ev is None or n_rows == 0 or X_ev.shape[1] == 0:
            return np.zeros((n_rows, n_t), dtype=np.float64), np.zeros((n_rows, n_t), dtype=np.float64)
        X_in = np.where(np.isfinite(X_ev), np.asarray(X_ev, dtype=np.float64), 0.0)
        if self.lex_mu_raw is not None and self.lex_mu_z is not None and self.lex_W_proj is not None:
            xec = (X_in - self.lex_mu_raw) / max(float(self.lex_rms_row), 1e-12)
            rn_e = np.sqrt(np.sum(xec * xec, axis=1, keepdims=True))
            xec = xec * (6.0 / np.maximum(rn_e, 6.0))
            zec = np.ascontiguousarray(xec - self.lex_mu_z, dtype=np.float64)
            X_in = _row_matmul(zec, self.lex_W_proj)
        Xe_c = X_in[:, self.keep_mask]
        Xe = np.ascontiguousarray(np.clip((Xe_c - self.mu[None, :]) / self.sd[None, :], -6.0, 6.0), dtype=np.float64)
        p = max(float(self.Xt.shape[1]), 1.0)
        K_le = np.zeros((n_rows, n_t), dtype=np.float64)
        K_ne = np.zeros((n_rows, n_t), dtype=np.float64)
        for i in range(n_rows):
            xi = Xe[i]
            dot_i = np.sum(self.Xt * xi[None, :], axis=1)
            K_le[i] = dot_i / p
            d2_i = np.maximum(float(np.sum(xi * xi)) + self.a2_t - 2.0 * dot_i, 0.0)
            d1_i = np.sqrt(d2_i)
            K_ne[i] = 0.25 * (
                np.exp(-0.5 * d2_i / self.med_d2)
                + np.exp(-2.0 * d2_i / self.med_d2)
                + np.exp(-0.5 * d1_i / self.med_d)
                + np.exp(-2.0 * d1_i / self.med_d)
            )
        return K_le, K_ne


@dataclass
class MKLGramProjSpec:
    """Double-centering + spectral projection params for one MKL kernel block."""

    name: str
    src_kind: str
    src_a: str
    src_b: str = ""
    use_centered_left: bool = False
    use_has_mask: bool = False
    tr_col_mean: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    tr_grand_mean: float = 0.0
    h_tr: np.ndarray | None = None
    lm_idx: np.ndarray | None = None
    inv_sq: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    s_fac: float = 1.0
    tied_blocks: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class MKLSentenceKernelSpec:
    """Per-kind sentence kernel spec needed ONLY when MKL-Tensor Schur product has weight > 0."""

    kind: str                  # "all" | "nov"
    gammas: tuple[float, ...]
    med_u: float
    tr_unique_embeds: np.ndarray
    tr_row_sent_weights: np.ndarray   # (n_tr, m_tr) exact weights OR (0, 0) in nystrom_mode
    h_tr: np.ndarray
    nystrom_mode: bool = False
    ny_landmarks: np.ndarray | None = None
    ny_W_L: np.ndarray | None = None
    ny_Z_pat_tr: np.ndarray | None = None

    def eval_gram(self, sent_split: Any, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
        n_t = int(self.h_tr.size)
        if n_rows == 0 or sent_split is None or not getattr(sent_split, "active", False):
            return np.zeros((n_rows, n_t), dtype=np.float64), np.zeros(n_rows, dtype=bool)
        pats = sent_split.pat_novel if self.kind == "nov" else sent_split.pat_all
        p_wts = sent_split.pat_novel_weights if self.kind == "nov" else None
        Ue = np.asarray(sent_split.unique_embeds, dtype=np.float64)
        K_ev = np.zeros((n_rows, n_t), dtype=np.float64)
        h_ev = np.zeros(n_rows, dtype=bool)
        if Ue.shape[0] == 0:
            return K_ev, h_ev
        inv_g = 1.0 / float(max(len(self.gammas), 1))
        inv_med = 1.0 / max(float(self.med_u), 1e-12)
        if self.nystrom_mode and self.ny_landmarks is not None and self.ny_W_L is not None and self.ny_Z_pat_tr is not None:
            E_L = np.asarray(self.ny_landmarks, dtype=np.float64)
            a2_L = np.sum(E_L * E_L, axis=1)
            W_L = np.asarray(self.ny_W_L, dtype=np.float64)
            Z_tr = np.asarray(self.ny_Z_pat_tr, dtype=np.float64)
            for i in range(n_rows):
                ids = pats[i]
                if not ids:
                    continue
                h_ev[i] = True
                idx_arr = np.asarray(ids, dtype=np.int64)
                Eq = Ue[idx_arr]
                a2_q = np.sum(Eq * Eq, axis=1)
                d2 = np.maximum(a2_q[:, None] + a2_L[None, :] - 2.0 * (Eq @ E_L.T), 0.0)
                K_eL = np.zeros_like(d2)
                for g in self.gammas:
                    K_eL += np.exp(-float(g) * d2 * inv_med) * inv_g
                Phi_q = K_eL @ W_L
                if p_wts is not None and i < len(p_wts) and p_wts[i] is not None and len(p_wts[i]) == len(ids):
                    wq = np.asarray(p_wts[i], dtype=np.float64)
                    z_i = np.sum(Phi_q * wq[:, None], axis=0)
                else:
                    z_i = np.mean(Phi_q, axis=0)
                K_ev[i] = np.sum(Z_tr * z_i[None, :], axis=1)
            return K_ev, h_ev

        Utr = np.asarray(self.tr_unique_embeds, dtype=np.float64)
        if Utr.shape[0] == 0:
            return K_ev, h_ev
        a2_tr = np.sum(Utr * Utr, axis=1)
        W_tr = np.asarray(self.tr_row_sent_weights, dtype=np.float64)
        for i in range(n_rows):
            ids = pats[i]
            if not ids:
                continue
            h_ev[i] = True
            idx_arr = np.asarray(ids, dtype=np.int64)
            Eq = Ue[idx_arr]
            a2_q = np.sum(Eq * Eq, axis=1)
            d2 = np.maximum(a2_q[:, None] + a2_tr[None, :] - 2.0 * (Eq @ Utr.T), 0.0)
            K_sent = np.zeros_like(d2)
            for g in self.gammas:
                K_sent += np.exp(-float(g) * d2 * inv_med) * inv_g
            if p_wts is not None and i < len(p_wts) and p_wts[i] is not None and len(p_wts[i]) == len(ids):
                wq = np.asarray(p_wts[i], dtype=np.float64)
                ks = np.sum(K_sent * wq[:, None], axis=0)
            else:
                ks = np.mean(K_sent, axis=0)
            K_ev[i] = np.sum(W_tr * ks[None, :], axis=1)
        return K_ev, h_ev


@dataclass
class MKLTransformSpec:
    """Exact pure-data mirror of build_mkl_tensor_feature_dicts (retained ONLY when MKL weight > 0)."""

    struct_specs: dict[str, MKLStructKernelSpec]
    text_struct_specs: dict[str, MKLStructKernelSpec]
    sent_specs: dict[str, MKLSentenceKernelSpec]
    gram_projs: list[MKLGramProjSpec]
    block_order: tuple[str, ...]
    kind: str = "mkl_transform"

    def transform(self, bf: EvalBlockBundle, sent_split: Any = None) -> EvalBlockBundle:
        n = bf.n_rows
        if not self.gram_projs:
            return EvalBlockBundle({}, {}, ())
        raw_lin: dict[str, np.ndarray] = {}
        raw_nl: dict[str, np.ndarray] = {}
        for mnm, sp in self.struct_specs.items():
            kl, kn = sp.eval_kernels(bf.blocks.get(mnm), n)
            raw_lin[mnm] = kl
            raw_nl[mnm] = kn
        raw_text_nl: dict[str, np.ndarray] = {}
        for ttag, sp in self.text_struct_specs.items():
            _, kn = sp.eval_kernels(bf.blocks.get(sp.block_name), n)
            raw_text_nl[ttag] = kn
        raw_sent: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sk, ssp in self.sent_specs.items():
            raw_sent[sk] = ssp.eval_gram(sent_split, n)

        def _double_center_ev(K_ev: np.ndarray, col_mean: np.ndarray, grand: float, h_tr: np.ndarray | None, h_ev: np.ndarray | None) -> np.ndarray:
            if K_ev.shape[0] == 0:
                return K_ev.copy()
            if h_tr is None:
                row_m = np.mean(K_ev, axis=1, keepdims=True)
                return K_ev - row_m - col_mean[None, :] + grand
            v_idx = np.flatnonzero(h_tr)
            if v_idx.size == 0:
                return np.zeros_like(K_ev)
            row_m = np.mean(K_ev[:, v_idx], axis=1, keepdims=True)
            Kc = K_ev - row_m - col_mean[None, :] + grand
            Kc[:, ~h_tr] = 0.0
            if h_ev is not None:
                Kc[~h_ev] = 0.0
            return Kc

        def _project(Kc: np.ndarray, gp: MKLGramProjSpec) -> np.ndarray:
            r = int(gp.inv_sq.shape[1]) if gp.inv_sq.ndim == 2 else 0
            if n == 0 or r == 0:
                return np.zeros((n, r), dtype=np.float64)
            Kp = Kc[:, gp.lm_idx] if gp.lm_idx is not None else Kc
            P_e = _row_matmul(Kp, gp.inv_sq) * gp.s_fac
            capped = np.clip(P_e, -8.0, 8.0)
            for lo, hi in gp.tied_blocks:
                blk = P_e[:, lo:hi]
                nrm = np.linalg.norm(blk, axis=1, keepdims=True)
                capped[:, lo:hi] = blk * (8.0 / np.maximum(nrm, 8.0))
            return capped

        centered_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        out_blocks: dict[str, np.ndarray] = {}
        out_names: dict[str, list[str]] = {}
        for gp in self.gram_projs:
            if gp.src_kind == "struct_lin":
                K_ev = raw_lin[gp.src_a]
                Kc = _double_center_ev(K_ev, gp.tr_col_mean, gp.tr_grand_mean, None, None)
                centered_cache[gp.name] = (Kc, None)
            elif gp.src_kind == "struct_nl":
                K_ev = raw_nl[gp.src_a]
                Kc = _double_center_ev(K_ev, gp.tr_col_mean, gp.tr_grand_mean, None, None)
                centered_cache[gp.name] = (Kc, None)
            elif gp.src_kind == "text_nl":
                K_ev = raw_text_nl[gp.src_a]
                Kc = _double_center_ev(K_ev, gp.tr_col_mean, gp.tr_grand_mean, None, None)
                centered_cache[gp.name] = (Kc, None)
            elif gp.src_kind == "tset":
                K_ev, h_ev = raw_sent[gp.src_a]
                Kc = _double_center_ev(K_ev, gp.tr_col_mean, gp.tr_grand_mean, gp.h_tr, h_ev)
                centered_cache[gp.name] = (Kc, h_ev)
            elif gp.src_kind == "schur_tset":
                # left = struct_nl[src_a] (optionally centered on h_tr), right = centered_cache[src_b]
                K_right, h_ev = centered_cache[gp.src_b]
                K_left_raw = raw_nl[gp.src_a]
                if gp.use_centered_left:
                    # src_left_col_mean/grand stored via pre-centered cache key if needed
                    K_left = centered_cache[f"_c_{gp.src_a}_{gp.src_b}"][0] if f"_c_{gp.src_a}_{gp.src_b}" in centered_cache else K_left_raw
                else:
                    K_left = K_left_raw
                Kc = _double_center_ev(K_left * K_right, gp.tr_col_mean, gp.tr_grand_mean, gp.h_tr, h_ev)
            elif gp.src_kind == "pre_center_struct":
                K_left_raw = raw_nl[gp.src_a]
                _, h_ev = centered_cache[gp.src_b]
                Kc = _double_center_ev(K_left_raw, gp.tr_col_mean, gp.tr_grand_mean, gp.h_tr, h_ev)
                centered_cache[gp.name] = (Kc, h_ev)
                continue
            else:
                # schur_centered: product of two already-centered kernels
                Ka, _ = centered_cache[gp.src_a]
                Kb, _ = centered_cache[gp.src_b]
                Kc = _double_center_ev(Ka * Kb, gp.tr_col_mean, gp.tr_grand_mean, None, None)
            feat = _project(Kc, gp)
            if feat.shape[1] > 0:
                out_blocks[gp.name] = feat
                out_names[gp.name] = [f"{gp.name}__{j:02d}" for j in range(feat.shape[1])]
        ord_out = tuple(k for k in self.block_order if k in out_blocks)
        return EvalBlockBundle(out_blocks, out_names, ord_out)


@dataclass
class FoldScalerSpec:
    """Exact pure-data mirror of neural_numeric._FoldNumericScaler."""

    n_in: int
    clip_value: float
    medians: np.ndarray
    loc1: np.ndarray
    scale1: np.ndarray
    loc2: np.ndarray
    scale2: np.ndarray
    keep_mask: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xm = np.asarray(X, dtype=np.float64)
        n, p = Xm.shape
        if p == 0 or not np.any(self.keep_mask):
            return np.zeros((n, 0), dtype=np.float64)
        bad = ~np.isfinite(Xm)
        X_imp = np.where(bad, self.medians[None, :], Xm)
        c = self.clip_value
        u = np.clip((X_imp - self.loc1[None, :]) / self.scale1[None, :], -c, c)
        Z = np.clip((u - self.loc2[None, :]) / self.scale2[None, :], -c, c)
        return np.ascontiguousarray(Z[:, self.keep_mask], dtype=np.float64)


@dataclass
class FittedNumKMSpec:
    """Exact pure-data mirror of one fold's fit_transform_fold_num_km state."""

    active: bool
    center_mu: np.ndarray | None
    embs: np.ndarray                             # (K, d)
    unit_families: list[str]
    slog_meds: np.ndarray
    slog_iqrs: np.ndarray
    is_tight: list[bool]
    priors: np.ndarray | None
    eff_sim_threshold: float
    use_vmf_bipartite: bool
    use_copy_forward_dedup: bool
    use_wide_unit_scale: bool
    use_r10_tight_scale: bool
    cand_clusters: list[int]
    kept_multi: list[bool]
    kept_bounds: list[tuple[float, float, bool]]
    kept_pos_log_bounds: list[tuple[float, float] | None]
    val_scaler: FoldScalerSpec
    cad_scaler: FoldScalerSpec
    # Optional R10 scale-aware multi-prototype, constant-sink, positive-log, ECDF & 1D-RBF specs
    r10_scale_aware: bool = False
    r11_hier_dual_stats: bool = False
    is_pos_scale: list[bool] = field(default_factory=list)
    is_const_sink: list[bool] = field(default_factory=list)
    proto_embs: np.ndarray | None = None
    proto_cluster_ids: np.ndarray | None = None
    coarse_ecdf_specs: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)
    coarse_ec_scaler: FoldScalerSpec | None = None
    coarse_rbf_specs: list[tuple[int, np.ndarray, np.ndarray, list[float], list[float]]] = field(default_factory=list)
    coarse_rbf_scaler: FoldScalerSpec | None = None
    fine_embs: np.ndarray | None = None
    fine_unit_families: list[str] = field(default_factory=list)
    fine_slog_meds: np.ndarray | None = None
    fine_slog_iqrs: np.ndarray | None = None
    fine_is_tight: list[bool] = field(default_factory=list)
    fine_priors: np.ndarray | None = None
    fine_cand: list[int] = field(default_factory=list)
    fine_bounds: list[tuple[float, float, bool]] = field(default_factory=list)
    fine_val_scaler: FoldScalerSpec | None = None
    fine_ecdf_specs: list[tuple[int, np.ndarray, np.ndarray]] = field(default_factory=list)
    fine_ec_scaler: FoldScalerSpec | None = None
    keep_cols: list[int] = field(default_factory=list)
    val_names: list[str] = field(default_factory=list)
    cad_names: list[str] = field(default_factory=list)
    include_cadence: bool = True

    def __post_init__(self) -> None:
        if (
            isinstance(self.eff_sim_threshold, (bool, np.bool_))
            or not isinstance(self.eff_sim_threshold, (int, float, np.integer, np.floating))
            or not math.isfinite(float(self.eff_sim_threshold))
            or not (-1.0 <= float(self.eff_sim_threshold) <= 1.0)
        ):
            raise ValueError(
                f"FittedNumKMSpec.eff_sim_threshold must be a finite number in [-1, 1], "
                f"got {self.eff_sim_threshold!r}"
            )
        self.eff_sim_threshold = float(self.eff_sim_threshold)

    def transform(self, q_mentions: Any, n_rows: int) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
        if not self.active or n_rows == 0 or self.embs.shape[0] == 0:
            return (
                np.zeros((n_rows, len(self.val_names)), dtype=np.float64),
                list(self.val_names),
                np.zeros((n_rows, len(self.cad_names)), dtype=np.float64),
                list(self.cad_names),
            )
        from .neural_numeric import (
            _TypedCentroidSet,
            _center_encoded_mention_set,
            _extract_split_matrices,
            _route_and_collect_mentions,
        )

        qm = _center_encoded_mention_set(q_mentions, self.center_mu)
        tcent = _TypedCentroidSet(
            embs=self.embs,
            unit_families=self.unit_families,
            slog_meds=self.slog_meds,
            slog_iqrs=self.slog_iqrs,
            is_tight=self.is_tight,
            priors=self.priors,
            is_pos_scale=(self.is_pos_scale if self.is_pos_scale else None),
            is_const_sink=(self.is_const_sink if self.is_const_sink else None),
            proto_embs=self.proto_embs,
            proto_cluster_ids=self.proto_cluster_ids,
        )
        agg_q = _route_and_collect_mentions(
            qm,
            tcent,
            sim_threshold=self.eff_sim_threshold,
            use_vmf_bipartite=self.use_vmf_bipartite,
            use_copy_forward_dedup=self.use_copy_forward_dedup,
            use_wide_unit_scale=self.use_wide_unit_scale,
            use_r10_tight_scale=self.use_r10_tight_scale,
            safe_pos_fallback=self.r11_hier_dual_stats,
        )
        V_q, C_q = _extract_split_matrices(
            agg_q,
            self.cand_clusters,
            self.kept_multi,
            self.kept_bounds,
            pos_log_bounds=self.kept_pos_log_bounds,
            use_r10_log_stats=self.r10_scale_aware,
            r11_hier_dual_stats=self.r11_hier_dual_stats,
        )
        Z_q = self.val_scaler.transform(V_q)

        if self.r10_scale_aware:
            extra_parts: list[np.ndarray] = []
            if self.coarse_ecdf_specs and self.coarse_ec_scaler is not None:
                e_cols: list[np.ndarray] = []
                for j_col, u_vals, cdf_vals in self.coarse_ecdf_specs:
                    vec = V_q[:, j_col]
                    f_hat = np.where(
                        np.isfinite(vec),
                        np.interp(np.where(np.isfinite(vec), vec, 0.0), u_vals, cdf_vals, left=0.0, right=1.0),
                        0.5,
                    )
                    u = 2.0 * f_hat - 1.0
                    e_cols.extend((u, np.maximum(u + 0.5, 0.0), np.maximum(u, 0.0), np.maximum(u - 0.5, 0.0)))
                E_q = np.ascontiguousarray(np.column_stack(e_cols), dtype=np.float64)
                Ze_q = self.coarse_ec_scaler.transform(E_q)
                if Ze_q.shape[1] > 0:
                    extra_parts.append(Ze_q)

            if self.coarse_rbf_specs and self.coarse_rbf_scaler is not None:
                r_cols: list[np.ndarray] = []
                for j_col, u_vals, cdf_vals, knots, bws in self.coarse_rbf_specs:
                    vec = V_q[:, j_col]
                    fin_m = np.isfinite(vec)
                    u_f = np.interp(np.where(fin_m, vec, 0.0), u_vals, cdf_vals, left=0.0, right=1.0)
                    for bw in bws:
                        inv_2s2 = 0.5 / (float(bw) * float(bw))
                        for kt in knots:
                            diff = u_f - float(kt)
                            r_cols.append(np.ascontiguousarray(np.where(fin_m, np.exp(-(diff * diff) * inv_2s2), np.nan), dtype=np.float64))
                R_q = np.ascontiguousarray(np.column_stack(r_cols), dtype=np.float64)
                Zr_q = self.coarse_rbf_scaler.transform(R_q)
                if Zr_q.shape[1] > 0:
                    extra_parts.append(Zr_q)

            if self.fine_embs is not None and self.fine_cand and self.fine_val_scaler is not None:
                fcent = _TypedCentroidSet(
                    embs=self.fine_embs,
                    unit_families=self.fine_unit_families,
                    slog_meds=self.fine_slog_meds if self.fine_slog_meds is not None else np.zeros(self.fine_embs.shape[0]),
                    slog_iqrs=self.fine_slog_iqrs if self.fine_slog_iqrs is not None else np.ones(self.fine_embs.shape[0]),
                    is_tight=self.fine_is_tight,
                    priors=self.fine_priors,
                )
                agg_fq = _route_and_collect_mentions(
                    qm,
                    fcent,
                    sim_threshold=self.eff_sim_threshold,
                    use_vmf_bipartite=self.use_vmf_bipartite,
                    use_copy_forward_dedup=self.use_copy_forward_dedup,
                    use_wide_unit_scale=self.use_wide_unit_scale,
                    use_r10_tight_scale=True,
                )
                Vf_q, _ = _extract_split_matrices(
                    agg_fq, self.fine_cand, [False] * len(self.fine_cand), self.fine_bounds
                )
                Zf_q = self.fine_val_scaler.transform(Vf_q)
                if Zf_q.shape[1] > 0:
                    extra_parts.append(Zf_q)
                if self.fine_ecdf_specs and self.fine_ec_scaler is not None:
                    ef_cols: list[np.ndarray] = []
                    for j_col, u_vals, cdf_vals in self.fine_ecdf_specs:
                        vec = Vf_q[:, j_col]
                        f_hat = np.where(
                            np.isfinite(vec),
                            np.interp(np.where(np.isfinite(vec), vec, 0.0), u_vals, cdf_vals, left=0.0, right=1.0),
                            0.5,
                        )
                        u = 2.0 * f_hat - 1.0
                        ef_cols.extend((u, np.maximum(u + 0.5, 0.0), np.maximum(u, 0.0), np.maximum(u - 0.5, 0.0)))
                    Ef_q = np.ascontiguousarray(np.column_stack(ef_cols), dtype=np.float64)
                    Zef_q = self.fine_ec_scaler.transform(Ef_q)
                    if Zef_q.shape[1] > 0:
                        extra_parts.append(Zef_q)
            if extra_parts:
                Z_q = np.ascontiguousarray(np.hstack([Z_q, *extra_parts]), dtype=np.float64)

        if self.keep_cols:
            Z_q = np.ascontiguousarray(Z_q[:, self.keep_cols], dtype=np.float64)
        else:
            Z_q = np.zeros((n_rows, 0), dtype=np.float64)
        cad_q = self.cad_scaler.transform(C_q)
        return Z_q, list(self.val_names), cad_q, list(self.cad_names)


# ---------------------------------------------------------------------------
# 5. Pooled S-Learner & RMST Arm Predictors
# ---------------------------------------------------------------------------


@dataclass
class PooledSBlockPredictor:
    """Evaluates m_block_pool and m_xmodal_bilin_pool at s=-1 and s=+1."""

    int_cols: np.ndarray
    mu_i: np.ndarray
    sd_i: np.ndarray
    head: BlockLinearPredictor
    xmodal_spec: CrossModalBilinearSpec | None = None
    kind: str = "pooled_s_block"

    def predict_arm(self, bf: EvalBlockBundle, arm: int, sent_split: Any = None) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        Xc = bf.compact_matrix()
        if self.int_cols.size > 0 and Xc.shape[1] > 0:
            Zi = np.clip((Xc[:, self.int_cols] - self.mu_i[None, :]) / self.sd_i[None, :], -6.0, 6.0)
        else:
            Zi = np.zeros((n, 0), dtype=np.float64)
        bf_use = bf
        if self.xmodal_spec is not None:
            Zx, Px = self.xmodal_spec.transform_bundle(bf, sent_split=sent_split)
            if Zx.shape[1] > 0:
                bf_use = bf_use.with_extra_block("r10_xmodal_bilin", Zx, [f"r10_xb__{j:02d}" for j in range(Zx.shape[1])])
                if Px.shape[1] > 0:
                    bf_use = bf_use.with_extra_block("r10_xmodal_parents", Px, [f"r10_xp__{j:02d}" for j in range(Px.shape[1])])
                Zi = np.hstack([Zi, Zx]) if Zi.shape[1] > 0 else Zx
        s_vec = np.full(n, 1.0 if arm == 1 else -1.0, dtype=np.float64)
        bf_s = bf_use.with_extra_block("s_arm_main", s_vec[:, None], ["s_arm_main__0"])
        if Zi.shape[1] > 0:
            bf_s = bf_s.with_extra_block("s_arm_inter", s_vec[:, None] * Zi, [f"s_arm_inter__{j:02d}" for j in range(Zi.shape[1])])
        return self.head.predict_bundle(bf_s)


@dataclass
class PooledSWrapperPredictor:
    """Evaluates (+s, -s) symmetrized pooled nonlinear S-learners (lgb/kernel/ps/et/ard)."""

    pos_model: Any
    neg_model: Any
    adapter: CanonicalAdapterSpec | None = None
    col_idx: np.ndarray | None = None
    xmodal_spec: CrossModalBilinearSpec | None = None
    append_xmodal_parents: bool = True
    kind: str = "pooled_s_wrapper"

    def predict_arm(self, bf: EvalBlockBundle, arm: int, sent_split: Any = None) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        Xc = bf.compact_matrix()
        if self.col_idx is not None:
            Xc = Xc[:, self.col_idx]
        if self.adapter is not None:
            Xt = self.adapter.transform(Xc)
        else:
            Xt = Xc
        if self.xmodal_spec is not None:
            Zx, Px = self.xmodal_spec.transform_bundle(bf, sent_split=sent_split)
            if Zx.shape[1] > 0:
                aug = np.hstack([Zx, Px]) if (self.append_xmodal_parents and Px.shape[1] > 0) else Zx
                Xt = np.hstack([Xt, aug]) if Xt.shape[1] > 0 else aug
        s_val = 1.0 if arm == 1 else -1.0
        s_pos = np.full((n, 1), s_val, dtype=np.float64)
        s_neg = np.full((n, 1), -s_val, dtype=np.float64)
        X_pos = np.hstack([Xt, s_pos])
        X_neg = np.hstack([Xt, s_neg])
        p_pos = self.pos_model.predict_matrix(X_pos)
        p_neg = self.neg_model.predict_matrix(X_neg)
        return 0.5 * (p_pos + p_neg)


@dataclass
class PooledSMKLPredictor:
    """Evaluates m_mkl_tensor_pool at s=-1 and s=+1."""

    mkl_spec: MKLTransformSpec
    int_cols: np.ndarray
    mu_i: np.ndarray
    sd_i: np.ndarray
    signed_axes: list[tuple[str, int]]
    head: BlockLinearPredictor
    kind: str = "pooled_s_mkl"

    def predict_arm(self, bf: EvalBlockBundle, arm: int, sent_split: Any = None) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        Xc = bf.compact_matrix()
        bf_mkl = self.mkl_spec.transform(bf, sent_split=sent_split)
        s_vec = np.full(n, 1.0 if arm == 1 else -1.0, dtype=np.float64)
        bf_s = bf_mkl.with_extra_block("s_arm_main", s_vec[:, None], ["s_arm_main__0"])
        if self.int_cols.size > 0 and Xc.shape[1] > 0:
            Zi = np.clip((Xc[:, self.int_cols] - self.mu_i[None, :]) / self.sd_i[None, :], -6.0, 6.0)
            bf_s = bf_s.with_extra_block(
                "s_arm_inter", s_vec[:, None] * Zi, [f"s_arm_inter__{j:02d}" for j in range(Zi.shape[1])]
            )
        if self.signed_axes:
            mkl_cols = [
                bf_mkl.blocks[bnm][:, int(j_ax)]
                for bnm, j_ax in self.signed_axes
                if bnm in bf_mkl.blocks and int(j_ax) < bf_mkl.blocks[bnm].shape[1]
            ]
            if mkl_cols:
                Zm = np.column_stack(mkl_cols)
                bf_s = bf_s.with_extra_block(
                    "s_arm_mkl", s_vec[:, None] * Zm, [f"s_arm_mkl__{j:02d}" for j in range(Zm.shape[1])]
                )
        return self.head.predict_bundle(bf_s)


def _smooth_time_basis_eval(u: np.ndarray) -> np.ndarray:
    """Exact mirror of unified_v3._smooth_time_basis_v33."""
    t = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    b1 = t - 0.5
    b2 = b1 * b1 - 1.0 / 12.0
    b3 = np.log1p(t) - 0.3862943611198906
    b4 = np.sqrt(t) - (2.0 / 3.0)
    return np.column_stack([b1, b2, b3, b4])


@dataclass
class BreslowCoefSpec:
    """Pure-data mirror of raw (d+1, r) or _ClippedBreslowCoefficients in _ExactTimeRMSTArmModel."""

    is_clipped: bool
    coef: np.ndarray                  # (r, d) if is_clipped else (d + 1, r)
    center: np.ndarray | None = None  # (1, d) if is_clipped
    scale: np.ndarray | None = None   # (1, d) if is_clipped

    def predict_linear(self, Z: np.ndarray) -> np.ndarray:
        if self.is_clipped:
            assert self.center is not None and self.scale is not None
            Zs = np.clip((Z - self.center) / self.scale, -8.0, 8.0)
            return _row_matmul(Zs, self.coef.T)
        return self.coef[0:1, :] + _row_matmul(Z, self.coef[1:, :])


@dataclass
class CoxInterSpec:
    """Pure-data mirror of _ExactTimeRMSTArmModel._apply_cox_inter_spec."""

    cols: np.ndarray
    flips: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    def apply(self, Z: np.ndarray) -> np.ndarray:
        if Z.shape[0] == 0:
            return Z
        Zs = np.clip(((Z[:, self.cols] * self.flips[None, :]) - self.mu[None, :]) / self.sd[None, :], -6.0, 6.0)
        k = int(Zs.shape[1])
        parts: list[np.ndarray] = [Z]
        for i in range(k):
            for j in range(i + 1, k):
                parts.append(np.clip(Zs[:, i] * Zs[:, j], -8.0, 8.0)[:, None])
        for i in range(k):
            parts.append(np.clip(Zs[:, i] * Zs[:, i] - 1.0, -8.0, 8.0)[:, None])
        return np.hstack(parts)


@dataclass
class ExactLGBHazardSpec:
    """Pure-data mirror of _ExactTimeRMSTArmModel piecewise-exponential Poisson/binary LGB bundle."""

    edges: np.ndarray
    is_poisson: bool
    base_rate: float
    bin_rates: np.ndarray | None
    model_str: str
    _booster_cache: Any = field(default=None, init=False, repr=False)

    def _get_booster(self) -> Any:
        import lightgbm as lgb

        if self._booster_cache is None and self.model_str:
            self._booster_cache = lgb.Booster(model_str=self.model_str)
        return self._booster_cache

    def _eval_rates(self, Z: np.ndarray) -> np.ndarray:
        n = int(Z.shape[0])
        B = max(int(self.edges.size) - 1, 0)
        if n == 0 or B <= 0:
            return np.zeros((n, B), dtype=np.float64)
        widths_all = np.maximum(np.diff(self.edges), 1e-6)
        mids = 0.5 * (self.edges[:-1] + self.edges[1:])
        log_dts = np.log(widths_all)
        Z_rep = np.repeat(Z, B, axis=0)
        tb_rep = np.tile(np.column_stack([mids, log_dts]), (n, 1))
        X_eval = np.ascontiguousarray(np.hstack([Z_rep, tb_rep]), dtype=np.float64)
        b = self._get_booster()
        if self.is_poisson:
            br = self.bin_rates if self.bin_rates is not None else np.full(B, float(self.base_rate), dtype=np.float64)
            mult_b = np.asarray(b.predict(X_eval, num_threads=1), dtype=np.float64).reshape(n, B)
            return np.clip(mult_b * br[None, :], 1e-8, 100.0)
        h_flat = np.clip(np.asarray(b.predict(X_eval, num_threads=1), dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
        return np.clip(-np.log1p(-h_flat.reshape(n, B)) / widths_all[None, :], 1e-8, 100.0)

    def eval_rmst(self, Z: np.ndarray) -> np.ndarray:
        n = int(Z.shape[0])
        B = max(int(self.edges.size) - 1, 0)
        if n == 0 or B <= 0:
            return np.ones(n, dtype=np.float64)
        widths_all = np.maximum(np.diff(self.edges), 1e-6)
        rate_b = self._eval_rates(Z)
        x_bins = rate_b * widths_all[None, :]
        cum_H = np.zeros((n, B + 1), dtype=np.float64)
        cum_H[:, 1:] = np.cumsum(x_bins, axis=1)
        S_edges = np.exp(-cum_H)
        fac = np.where(x_bins > 1e-7, -np.expm1(-x_bins) / np.maximum(x_bins, 1e-12), 1.0 - 0.5 * x_bins + (x_bins * x_bins) / 6.0)
        seg_areas = S_edges[:, :-1] * widths_all[None, :] * fac
        return np.sum(seg_areas, axis=1)


def _pred_breslow_h_eval(
    Z: np.ndarray,
    grid: np.ndarray,
    lam0: np.ndarray,
    coef: BreslowCoefSpec,
    use_time_basis: bool,
) -> np.ndarray:
    n = int(Z.shape[0])
    K = int(grid.size)
    if K == 0 or n == 0:
        return np.zeros((n, K), dtype=np.float64)
    Phi = np.column_stack([np.ones(K), _smooth_time_basis_eval(grid)]) if use_time_basis else np.ones((K, 1))
    eta_r = coef.predict_linear(Z)
    eta = np.clip(_row_matmul(eta_r, Phi.T), -8.0, 8.0)
    h = 1.0 - np.exp(-lam0[None, :] * np.exp(eta))
    return np.clip(h, 0.0, 1.0 - 1e-6)


@dataclass
class PooledRMSTEvSpec:
    """Pure-data mirror of _PooledRMSTCensorModel (event-survival RMST prediction)."""

    jb_t: BlockLinearPredictor
    jb_ev: BlockLinearPredictor
    adapter: CanonicalAdapterSpec
    xmodal_spec: CrossModalBilinearSpec | None
    z_keep_cols: np.ndarray | None
    int_cols: np.ndarray
    int_mu: np.ndarray
    int_sd: np.ndarray
    ce_grid: np.ndarray
    pooled_sign: float
    cox_pos_l0: np.ndarray | None = None
    cox_pos_c: BreslowCoefSpec | None = None
    cox_neg_l0: np.ndarray | None = None
    cox_neg_c: BreslowCoefSpec | None = None
    lgb_pos: ExactLGBHazardSpec | None = None
    lgb_neg: ExactLGBHazardSpec | None = None
    gam_t: Additive1DRKHSPredictor | None = None
    gam_ev: Additive1DRKHSPredictor | None = None

    def _build_z(self, bf: EvalBlockBundle, sent_split: Any = None) -> np.ndarray:
        Xc = bf.compact_matrix()
        Zc = self.adapter.transform(Xc)
        s_t = self.jb_t.predict_bundle(bf)[:, None]
        s_e = self.jb_ev.predict_bundle(bf)[:, None]
        parts: list[np.ndarray] = [s_t, s_e]
        if Zc.shape[1] > 0:
            parts.append(Zc)
        if self.xmodal_spec is not None and self.xmodal_spec.hit_specs:
            z_xb, _ = self.xmodal_spec.transform_bundle(bf, sent_split=sent_split)
            if z_xb.shape[1] > 0:
                parts.append(z_xb)
        if self.gam_t is not None:
            parts.append(self.gam_t.predict_matrix(Xc)[:, None])
        if self.gam_ev is not None:
            parts.append(self.gam_ev.predict_matrix(Xc)[:, None])
        Z = np.hstack(parts)
        if self.z_keep_cols is not None:
            Z = Z[:, self.z_keep_cols]
        return Z

    def _make_design(self, Z: np.ndarray, s_val: float) -> np.ndarray:
        s_col = np.full((Z.shape[0], 1), float(s_val), dtype=np.float64)
        if self.int_cols.size > 0:
            Zi = np.clip((Z[:, self.int_cols] - self.int_mu[None, :]) / self.int_sd[None, :], -6.0, 6.0)
            return np.hstack([Z, s_col, s_col * Zi])
        return np.hstack([Z, s_col])

    def predict_rmst_pair(self, bf: EvalBlockBundle, sent_split: Any = None) -> tuple[np.ndarray | None, np.ndarray | None]:
        n = bf.n_rows
        if n == 0:
            z0 = np.zeros(0, dtype=np.float64)
            return (z0 if self.cox_pos_c is not None else None), (z0 if self.lgb_pos is not None else None)
        Z = self._build_z(bf, sent_split=sent_split)
        X_pos = self._make_design(Z, self.pooled_sign)
        X_neg = self._make_design(Z, -self.pooled_sign)

        rmst_cox: np.ndarray | None = None
        if self.cox_pos_l0 is not None and self.cox_pos_c is not None:
            K = int(self.ce_grid.size)
            if K == 0:
                rmst_cox = np.ones(n, dtype=np.float64)
            else:
                S_all = np.ones((n, K + 1), dtype=np.float64)
                h1 = _pred_breslow_h_eval(X_pos, self.ce_grid, self.cox_pos_l0, self.cox_pos_c, False)
                S1 = np.cumprod(1.0 - h1, axis=1)
                if self.cox_neg_l0 is not None and self.cox_neg_c is not None:
                    h2 = _pred_breslow_h_eval(X_neg, self.ce_grid, self.cox_neg_l0, self.cox_neg_c, False)
                    S_all[:, 1:] = 0.5 * (S1 + np.cumprod(1.0 - h2, axis=1))
                else:
                    S_all[:, 1:] = S1
                pts = np.concatenate([[0.0], self.ce_grid, [1.0]])
                dt = np.diff(pts)
                rmst_cox = np.sum(S_all * dt[None, :], axis=1)

        rmst_lgb: np.ndarray | None = None
        if self.lgb_pos is not None and self.lgb_neg is not None:
            r1 = self.lgb_pos.eval_rmst(X_pos)
            r2 = self.lgb_neg.eval_rmst(X_neg)
            rmst_lgb = 0.5 * (r1 + r2)

        return rmst_cox, rmst_lgb


@dataclass
class BinnedRMSTArmPredictor:
    """Exact pure-data mirror of _RMSTArmModel.predict_mu_and_pseudo(bf, None, None) -> mu."""

    jb_t: BlockLinearPredictor
    jb_ev: BlockLinearPredictor
    adapter: CanonicalAdapterSpec
    bin_locs: np.ndarray
    ev_mode: str                  # "km" | "stacked"
    km: np.ndarray
    b0: float = 0.0
    w: np.ndarray | None = None
    lgb_model_str: str = ""
    ws: np.ndarray | None = None
    kind: str = "rmst_binned"
    _booster_cache: Any = field(default=None, init=False, repr=False)

    def predict_mu(self, bf: EvalBlockBundle, sent_split: Any = None) -> np.ndarray:
        del sent_split
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        M = int(self.bin_locs.size)
        Zc = self.adapter.transform(bf.compact_matrix())
        s_t = self.jb_t.predict_bundle(bf)[:, None]
        s_e = self.jb_ev.predict_bundle(bf)[:, None]
        Z = np.hstack([s_t, s_e, Zc]) if Zc.shape[1] else np.hstack([s_t, s_e])
        H_km = np.broadcast_to(self.km[None, :], (n, M)).copy()
        if self.ev_mode == "km" or self.w is None or self.ws is None:
            h_ev = H_km
        else:
            b_all = np.repeat(np.arange(M, dtype=np.int64), n)
            p_all = np.tile(np.arange(n, dtype=np.int64), M)
            oh = np.zeros((len(b_all), M), dtype=np.float64)
            oh[np.arange(len(b_all)), b_all] = 1.0
            tm = self.bin_locs[b_all] - 0.5
            Zp = Z[p_all]
            X_pp = np.hstack([oh, Zp, Zp * tm[:, None], Zp * (tm * tm - 1.0 / 12.0)[:, None]])
            h_log = expit(np.clip(float(self.b0) + _row_matvec(X_pp, self.w), -25.0, 25.0)).reshape(M, n).T
            ws = self.ws
            if len(ws) >= 3:
                if self.lgb_model_str:
                    import lightgbm as lgb

                    if self._booster_cache is None:
                        self._booster_cache = lgb.Booster(model_str=self.lgb_model_str)
                    X_g = np.ascontiguousarray(np.column_stack([self.bin_locs[b_all], Zp]), dtype=np.float64)
                    h_lgb = np.clip(
                        np.asarray(self._booster_cache.predict(X_g, num_threads=1), dtype=np.float64).reshape(-1),
                        _EPS,
                        1.0 - _EPS,
                    ).reshape(M, n).T
                else:
                    h_lgb = H_km
                h_ev = np.clip(ws[0] * H_km + ws[1] * h_log + ws[2] * h_lgb, 0.0, 1.0 - 1e-6)
            else:
                h_ev = np.clip(ws[0] * H_km + ws[1] * h_log, 0.0, 1.0 - 1e-6)
        L_vals = np.concatenate([self.bin_locs, [1.0]])
        S = np.ones((n, M + 1), dtype=np.float64)
        S[:, 1:] = np.cumprod(1.0 - h_ev, axis=1)
        p_T = np.zeros((n, M + 1), dtype=np.float64)
        p_T[:, :M] = S[:, :M] * h_ev
        p_T[:, M] = S[:, M]
        return np.clip(_row_matvec(p_T, L_vals), 1e-6, 1.0 - 1e-6)


@dataclass
class ExactRMSTArmPredictor:
    """Exact pure-data mirror of _ExactTimeRMSTArmModel.predict_mu_and_pseudo(bf, None, None) -> mu."""

    jb_t: BlockLinearPredictor
    jb_ev: BlockLinearPredictor
    adapter: CanonicalAdapterSpec
    xmodal_spec: CrossModalBilinearSpec | None
    ev_grid: np.ndarray
    v34_exact_rmst: bool
    mix_survival: bool
    ev_mode: str                        # "empty" | "km" | "stacked"
    ws: np.ndarray
    km: np.ndarray
    ph_cols: np.ndarray | None = None
    l0_ph: np.ndarray | None = None
    c_ph: BreslowCoefSpec | None = None
    l0_nph: np.ndarray | None = None
    c_nph: BreslowCoefSpec | None = None
    inter_spec: CoxInterSpec | None = None
    l0_inter: np.ndarray | None = None
    c_inter: BreslowCoefSpec | None = None
    lgb_spec: ExactLGBHazardSpec | None = None
    pooled_ev: PooledRMSTEvSpec | None = None
    gam_t: Additive1DRKHSPredictor | None = None
    gam_ev: Additive1DRKHSPredictor | None = None
    lowdof_cols: np.ndarray | None = None
    l0_lowdof: np.ndarray | None = None
    c_lowdof: BreslowCoefSpec | None = None
    l0_nph_lowdof: np.ndarray | None = None
    c_nph_lowdof: BreslowCoefSpec | None = None
    ipcw_gam: Additive1DRKHSPredictor | None = None
    ipcw_gam_w: float = 0.0
    kind: str = "rmst_exact"

    def _build_z_ev(self, bf: EvalBlockBundle, sent_split: Any = None) -> np.ndarray:
        Xc = bf.compact_matrix()
        Zc = self.adapter.transform(Xc)
        s_t = self.jb_t.predict_bundle(bf)[:, None]
        s_e = self.jb_ev.predict_bundle(bf)[:, None]
        parts: list[np.ndarray] = [s_t, s_e]
        if Zc.shape[1] > 0:
            parts.append(Zc)
        if self.xmodal_spec is not None and self.xmodal_spec.hit_specs:
            z_xb, _ = self.xmodal_spec.transform_bundle(bf, sent_split=sent_split)
            if z_xb.shape[1] > 0:
                parts.append(z_xb)
        if self.gam_t is not None:
            parts.append(self.gam_t.predict_matrix(Xc)[:, None])
        if self.gam_ev is not None:
            parts.append(self.gam_ev.predict_matrix(Xc)[:, None])
        return np.hstack(parts)

    def _step_rmst_from_h(self, h_ev: np.ndarray) -> np.ndarray:
        n = int(h_ev.shape[0])
        K = int(self.ev_grid.size)
        if K == 0:
            return np.ones(n, dtype=np.float64)
        S_all = np.ones((n, K + 1), dtype=np.float64)
        S_all[:, 1:] = np.cumprod(1.0 - h_ev, axis=1)
        pts = np.concatenate([[0.0], self.ev_grid, [1.0]])
        dt = np.diff(pts)
        return np.clip(np.sum(S_all * dt[None, :], axis=1), 1e-6, 1.0 - 1e-6)

    def predict_mu(self, bf: EvalBlockBundle, sent_split: Any = None) -> np.ndarray:
        n = bf.n_rows
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        K = int(self.ev_grid.size)
        if self.ev_mode == "empty":
            return np.ones(n, dtype=np.float64)
        Z_ev = self._build_z_ev(bf, sent_split=sent_split)

        if (not self.v34_exact_rmst) or (not self.mix_survival) or self.ev_mode == "km":
            H_km = np.broadcast_to(self.km[None, :], (n, K)).copy()
            if self.ev_mode == "km":
                rmst_out = self._step_rmst_from_h(H_km)
            else:
                ws = self.ws
                h_out = float(ws[0]) * H_km
                if len(ws) > 1 and float(ws[1]) > 1e-6 and self.l0_ph is not None and self.c_ph is not None:
                    Z_ph = Z_ev[:, self.ph_cols] if self.ph_cols is not None else Z_ev
                    h_out = h_out + float(ws[1]) * _pred_breslow_h_eval(Z_ph, self.ev_grid, self.l0_ph, self.c_ph, False)
                if len(ws) > 2 and float(ws[2]) > 1e-6 and self.l0_nph is not None and self.c_nph is not None:
                    h_out = h_out + float(ws[2]) * _pred_breslow_h_eval(Z_ev, self.ev_grid, self.l0_nph, self.c_nph, True)
                rmst_out = self._step_rmst_from_h(np.clip(h_out, 0.0, 1.0 - 1e-6))
            if self.ipcw_gam is not None and self.ipcw_gam_w > 1e-8:
                mu_g = np.clip(self.ipcw_gam.predict_matrix(bf.compact_matrix()), 1e-6, 1.0 - 1e-6)
                rmst_out = np.clip((1.0 - self.ipcw_gam_w) * rmst_out + self.ipcw_gam_w * mu_g, 1e-6, 1.0 - 1e-6)
            return rmst_out

        # Exact V3.4+ linear-mixture component-law RMST(x) (matches _eval_ev_mix_survival_and_m)
        ws = self.ws
        rmst_mix = np.zeros(n, dtype=np.float64)
        w_step = 0.0
        S_step_all = np.zeros((n, K + 1), dtype=np.float64)
        if len(ws) > 0 and float(ws[0]) > 1e-6:
            w0 = float(ws[0])
            w_step += w0
            S_step_all[:, 0] += w0
            if K > 0:
                S_step_all[:, 1:] += w0 * np.cumprod(1.0 - np.clip(self.km, 0.0, 1.0 - 1e-6))[None, :]
        if len(ws) > 1 and float(ws[1]) > 1e-6 and self.l0_ph is not None and self.c_ph is not None:
            w1 = float(ws[1])
            w_step += w1
            S_step_all[:, 0] += w1
            if K > 0:
                Z_ph = Z_ev[:, self.ph_cols] if self.ph_cols is not None else Z_ev
                h_ph = _pred_breslow_h_eval(Z_ph, self.ev_grid, self.l0_ph, self.c_ph, False)
                S_step_all[:, 1:] += w1 * np.cumprod(1.0 - h_ph, axis=1)
        if len(ws) > 2 and float(ws[2]) > 1e-6 and self.l0_nph is not None and self.c_nph is not None:
            w2 = float(ws[2])
            w_step += w2
            S_step_all[:, 0] += w2
            if K > 0:
                h_nph = _pred_breslow_h_eval(Z_ev, self.ev_grid, self.l0_nph, self.c_nph, True)
                S_step_all[:, 1:] += w2 * np.cumprod(1.0 - h_nph, axis=1)
        if (
            len(ws) > 4
            and float(ws[4]) > 1e-6
            and self.inter_spec is not None
            and self.l0_inter is not None
            and self.c_inter is not None
        ):
            w4 = float(ws[4])
            w_step += w4
            S_step_all[:, 0] += w4
            if K > 0:
                Zi = self.inter_spec.apply(Z_ev)
                h_in = _pred_breslow_h_eval(Zi, self.ev_grid, self.l0_inter, self.c_inter, False)
                S_step_all[:, 1:] += w4 * np.cumprod(1.0 - h_in, axis=1)
        if (
            len(ws) > 7
            and float(ws[7]) > 1e-6
            and self.lowdof_cols is not None
            and self.l0_lowdof is not None
            and self.c_lowdof is not None
        ):
            w7 = float(ws[7])
            w_step += w7
            S_step_all[:, 0] += w7
            if K > 0:
                h_ld = _pred_breslow_h_eval(Z_ev[:, self.lowdof_cols], self.ev_grid, self.l0_lowdof, self.c_lowdof, False)
                S_step_all[:, 1:] += w7 * np.cumprod(1.0 - h_ld, axis=1)
        if (
            len(ws) > 8
            and float(ws[8]) > 1e-6
            and self.lowdof_cols is not None
            and self.l0_nph_lowdof is not None
            and self.c_nph_lowdof is not None
        ):
            w8 = float(ws[8])
            w_step += w8
            S_step_all[:, 0] += w8
            if K > 0:
                h_ldn = _pred_breslow_h_eval(Z_ev[:, self.lowdof_cols], self.ev_grid, self.l0_nph_lowdof, self.c_nph_lowdof, True)
                S_step_all[:, 1:] += w8 * np.cumprod(1.0 - h_ldn, axis=1)

        if w_step > 0.0:
            if K == 0:
                rmst_mix += w_step
            else:
                pts = np.concatenate([[0.0], self.ev_grid, [1.0]])
                dt = np.diff(pts)
                rmst_mix += np.sum(S_step_all * dt[None, :], axis=1)

        if len(ws) > 3 and float(ws[3]) > 1e-6 and self.lgb_spec is not None:
            rmst_mix += float(ws[3]) * self.lgb_spec.eval_rmst(Z_ev)

        if len(ws) > 6 and (float(ws[5]) > 1e-6 or float(ws[6]) > 1e-6) and self.pooled_ev is not None:
            pc_r, pl_r = self.pooled_ev.predict_rmst_pair(bf, sent_split=sent_split)
            if float(ws[5]) > 1e-6 and pc_r is not None:
                rmst_mix += float(ws[5]) * pc_r
            if float(ws[6]) > 1e-6 and pl_r is not None:
                rmst_mix += float(ws[6]) * pl_r

        rmst_out = np.clip(rmst_mix, 1e-6, 1.0 - 1e-6)
        if self.ipcw_gam is not None and self.ipcw_gam_w > 1e-8:
            mu_g = np.clip(self.ipcw_gam.predict_matrix(bf.compact_matrix()), 1e-6, 1.0 - 1e-6)
            rmst_out = np.clip((1.0 - self.ipcw_gam_w) * rmst_out + self.ipcw_gam_w * mu_g, 1e-6, 1.0 - 1e-6)
        return rmst_out


# ---------------------------------------------------------------------------
# 6. 1D Calibrators & Stage-4 / Stage-6 ProjectionParams (0.0 exact!)
# ---------------------------------------------------------------------------


@dataclass
class CalibratorSpec:
    """Unified pure-data 1D calibrator covering Platt, Stage-A (incl. beta/logodds_stack), midpoint, and monotone recalibration."""

    kind: str = "identity"
    # Parameters (only relevant fields populated per kind)
    a: float = 0.0
    b: float = 1.0
    b2: float = 1.0
    z_center: float = 0.0
    loc: float = 0.0
    scale: float = 1.0
    clip_lo: float | None = None
    clip_hi: float | None = None
    logit_eps: float = 1e-4
    logit_cap: float = 25.0
    x_thresholds: np.ndarray | None = None
    y_thresholds: np.ndarray | None = None
    # For binary Stage-A logodds_stack: list of (weight, sub_kind, params_tuple)
    logodds_terms: list[tuple[float, str, list[float]]] = field(default_factory=list)

    def apply(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.size == 0:
            return arr.copy()
        k = self.kind
        if k == "identity":
            out = arr.copy()
        elif k == "const":
            out = np.full(arr.shape, float(self.a), dtype=np.float64)
        elif k == "linear":
            out = self.a + self.b * arr
        elif k == "scaled_affine":
            u = (arr - self.loc) / max(self.scale, 1e-12)
            out = self.loc + self.scale * (self.a + self.b * u)
        elif k == "isotonic":
            assert self.x_thresholds is not None and self.y_thresholds is not None
            out = np.interp(arr, self.x_thresholds, self.y_thresholds)
        elif k == "scaled_isotonic":
            assert self.x_thresholds is not None and self.y_thresholds is not None
            u = (arr - self.loc) / max(self.scale, 1e-12)
            out = self.loc + self.scale * np.interp(u, self.x_thresholds, self.y_thresholds)
        elif k == "clipped_isotonic":
            assert self.x_thresholds is not None and self.y_thresholds is not None
            in_c = np.clip(arr, self.logit_eps, 1.0 - self.logit_eps)
            out = np.interp(in_c, self.x_thresholds, self.y_thresholds)
        elif k == "logit_affine":
            zc = logit(np.clip(arr, self.logit_eps, 1.0 - self.logit_eps))
            out = _apply_logit_cal(zc, self.a, self.b, self.z_center, self.logit_eps)
        elif k == "smooth_identity":
            out = _smooth_interior_prob(arr, eps=self.logit_eps)
        elif k == "smooth_logit_affine":
            zc = logit(_smooth_interior_prob(arr, eps=self.logit_eps))
            out = np.clip(
                expit(np.clip(self.a + self.b * zc, -self.logit_cap, self.logit_cap)),
                self.logit_eps,
                1.0 - self.logit_eps,
            )
        elif k == "logit_platt":
            if self.logit_eps > 2e-4:
                zc = logit(np.clip(_smooth_interior_prob(arr, eps=self.logit_eps), self.logit_eps, 1.0 - self.logit_eps))
            else:
                zc = logit(np.clip(arr, self.logit_eps, 1.0 - self.logit_eps))
            out = expit(np.clip(self.a + self.b * (zc - self.z_center), -self.logit_cap, self.logit_cap))
        elif k == "beta_cal":
            if self.logit_eps > 2e-4:
                out = _apply_beta_cal_binary(arr, self.a, self.b, self.b2, eps=self.logit_eps)
            else:
                out = _apply_beta_cal_binary(arr, self.a, self.b, self.b2)
        elif k == "monotone_spline":
            assert self.x_thresholds is not None and self.y_thresholds is not None
            out = _apply_monotone_spline_binary(
                arr,
                self.a,
                self.b,
                self.z_center,
                self.scale,
                self.x_thresholds,
                self.y_thresholds,
                eps=self.logit_eps,
                logit_cap=self.logit_cap,
            )
        elif k == "logodds_stack":
            ec = np.clip(arr, _BIN_EPS, 1.0 - _BIN_EPS)
            el = logit(ec)
            acc = np.zeros_like(arr, dtype=np.float64)
            for wc, sk, ps in self.logodds_terms:
                if wc <= 0.0:
                    continue
                if sk == "identity":
                    acc += wc * el
                elif sk in ("temperature", "platt"):
                    p_c = _apply_logit_cal(el, ps[0], ps[1], ps[2], _BIN_EPS)
                    acc += wc * logit(p_c)
                elif sk == "beta_cal":
                    p_c = _apply_beta_cal_binary(ec, ps[0], ps[1], ps[2])
                    acc += wc * logit(p_c)
                elif sk == "monotone_spline":
                    p_c = _apply_monotone_spline_binary(
                        ec,
                        ps[0],
                        ps[1],
                        ps[2],
                        ps[3],
                        np.asarray(ps[4:8], dtype=np.float64),
                        np.asarray(ps[8:12], dtype=np.float64),
                        eps=_BIN_EPS,
                        logit_cap=_LOGIT_CLIP,
                    )
                    acc += wc * logit(p_c)
            out = np.clip(expit(np.clip(acc, -_LOGIT_CLIP, _LOGIT_CLIP)), _BIN_EPS, 1.0 - _BIN_EPS)
        else:
            raise ValueError(f"Unknown CalibratorSpec.kind={k!r}")
        if self.clip_lo is not None or self.clip_hi is not None:
            lo = -math.inf if self.clip_lo is None else float(self.clip_lo)
            hi = math.inf if self.clip_hi is None else float(self.clip_hi)
            out = np.clip(out, lo, hi)
        return np.ascontiguousarray(out, dtype=np.float64)


@dataclass
class ProjectionParams:
    """Scalar dual multipliers for Stage-4 / Stage-6 box+moment projections (ZERO ref arrays!)."""

    mode: str                 # "joint_box" | "constant_contrast_box" | "midpoint_preserving" | "logit_moment"
    is_bounded: bool
    lo: float = 0.0
    hi: float = 1.0
    psi0: float = 0.0
    psi1: float = 0.0
    lam0: float = 0.0
    lam1: float = 0.0
    c0_override: float | None = None
    c1_override: float | None = None
    lam_const: float = 0.0
    tau_c: float = 0.0
    upper_const: float = 1.0
    flat: bool = False
    shift_unbounded: float = 0.0
    lam_d: float = 0.0
    logit_eps: float = 1e-4
    # Optional fold-local binary recal before projection (V3 legacy skip_binary_recal=False)
    pre_bin_recal: CalibratorSpec | None = None
    # Optional Round 11 arm-1 Stage-4 binary recal when arm-differential dispersion fires on S3
    pre_bin_recal_arm1: CalibratorSpec | None = None
    # Optional residual-midpoint shift center (fold-local Stage-6)
    residual_mid_center: float | None = None

    def apply(self, u0_eval: np.ndarray, u1_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u0_e = np.asarray(u0_eval, dtype=np.float64)
        u1_e = np.asarray(u1_eval, dtype=np.float64)
        if self.mode == "joint_box":
            if not self.is_bounded:
                mu0 = u0_e + self.lam0
                mu1 = u1_e + self.lam1
                return mu0, mu1, mu1 - mu0
            mu0 = np.clip(u0_e + self.lam0, self.lo, self.hi)
            mu1 = np.clip(u1_e + self.lam1, self.lo, self.hi)
            return mu0, mu1, mu1 - mu0

        if self.mode == "constant_contrast_box":
            if not self.is_bounded:
                m_e = 0.5 * (u0_e + u1_e - self.tau_c)
                mu0 = m_e + self.lam_const
                mu1 = mu0 + self.tau_c
                return mu0, mu1, np.full(len(mu0), self.tau_c, dtype=np.float64)
            gap = abs(self.tau_c)
            m_e = 0.5 * (u0_e + u1_e - gap)
            lower_arm = np.clip(m_e + self.lam_const, self.lo, self.upper_const)
            upper_arm = lower_arm + gap
            mu0, mu1 = (lower_arm, upper_arm) if self.tau_c >= 0.0 else (upper_arm, lower_arm)
            return mu0, mu1, np.full(len(mu0), self.tau_c, dtype=np.float64)

        if self.mode == "logit_moment":
            e = float(self.logit_eps)
            eta0_e = logit(_smooth_interior_prob(u0_e, eps=e))
            eta1_e = logit(_smooth_interior_prob(u1_e, eps=e))
            if self.c0_override is not None:
                mu0 = np.full(len(eta0_e), float(self.c0_override), dtype=np.float64)
            else:
                lin0 = eta0_e + self.lam0
                tail0 = np.exp(-np.logaddexp(0.0, np.abs(lin0)))
                mu0 = np.where(lin0 > 0.0, 1.0 - tail0, tail0)
            if self.c1_override is not None:
                mu1 = np.full(len(eta1_e), float(self.c1_override), dtype=np.float64)
            else:
                lin1 = eta1_e + self.lam1
                tail1 = np.exp(-np.logaddexp(0.0, np.abs(lin1)))
                mu1 = np.where(lin1 > 0.0, 1.0 - tail1, tail1)
            return mu0, mu1, mu1 - mu0

        if self.mode == "midpoint_preserving":
            # Step 1: constant-contrast baseline
            if not self.is_bounded:
                m_e = 0.5 * (u0_e + u1_e - self.tau_c)
                m0_e = m_e + self.lam_const
                m1_e = m0_e + self.tau_c
            else:
                gap = abs(self.tau_c)
                m_e = 0.5 * (u0_e + u1_e - gap)
                lower_arm = np.clip(m_e + self.lam_const, self.lo, self.upper_const)
                upper_arm = lower_arm + gap
                m0_e, m1_e = (lower_arm, upper_arm) if self.tau_c >= 0.0 else (upper_arm, lower_arm)
            if self.flat:
                return m0_e, m1_e, np.full(len(m0_e), self.tau_c, dtype=np.float64)
            d_raw_e = (u1_e - u0_e) - self.tau_c
            if not self.is_bounded:
                d_e = d_raw_e + self.shift_unbounded
                mu0 = m0_e - 0.5 * d_e
                mu1 = m1_e + 0.5 * d_e
                return mu0, mu1, mu1 - mu0
            d_lo_e = np.minimum(0.0, -2.0 * np.minimum(self.hi - m0_e, m1_e - self.lo))
            d_hi_e = np.maximum(0.0, 2.0 * np.minimum(m0_e - self.lo, self.hi - m1_e))
            d_e = np.clip(d_raw_e + self.lam_d, d_lo_e, d_hi_e)
            mu0 = np.clip(m0_e - 0.5 * d_e, self.lo, self.hi)
            mu1 = np.clip(m1_e + 0.5 * d_e, self.lo, self.hi)
            return mu0, mu1, mu1 - mu0

        raise ValueError(f"Unknown ProjectionParams.mode={self.mode!r}")


def _solve_1d_box_shift_local(u: np.ndarray, target: float, lo: float, hi: float) -> float:
    u_arr = np.asarray(u, dtype=np.float64)
    if u_arr.size == 0:
        return 0.0
    t = float(np.clip(target, lo, hi))
    if t <= lo + 1e-15:
        return float(lo - float(np.max(u_arr)) - 1.0)
    if t >= hi - 1e-15:
        return float(hi - float(np.min(u_arr)) + 1.0)
    lam_lo = float(lo - float(np.max(u_arr)) - 1.0)
    lam_hi = float(hi - float(np.min(u_arr)) + 1.0)
    for _ in range(72):
        mid = 0.5 * (lam_lo + lam_hi)
        if float(np.mean(np.clip(u_arr + mid, lo, hi))) < t:
            lam_lo = mid
        else:
            lam_hi = mid
    return 0.5 * (lam_lo + lam_hi)


def fit_projection_params(
    u0_ref: np.ndarray,
    u1_ref: np.ndarray,
    psi0: float,
    psi1: float,
    *,
    mode: str,
    is_bounded: bool,
    lo: float = 0.0,
    hi: float = 1.0,
    relative_continuous: bool = False,
    logit_eps: float = 1e-4,
) -> ProjectionParams:
    """Solve scalar dual multipliers strictly on reference arrays (0.0 exact vs unified_v3)."""
    u0_r = np.asarray(u0_ref, dtype=np.float64)
    u1_r = np.asarray(u1_ref, dtype=np.float64)
    if mode == "joint_box":
        if not is_bounded:
            lam0 = float(psi0 - float(np.mean(u0_r)))
            lam1 = float(psi1 - float(np.mean(u1_r)))
        else:
            lam0 = _solve_1d_box_shift_local(u0_r, psi0, lo, hi)
            lam1 = _solve_1d_box_shift_local(u1_r, psi1, lo, hi)
        return ProjectionParams(
            mode="joint_box", is_bounded=is_bounded, lo=lo, hi=hi,
            psi0=float(psi0), psi1=float(psi1), lam0=lam0, lam1=lam1,
        )

    if mode == "logit_moment":
        e = float(logit_eps)
        eta0 = logit(_smooth_interior_prob(u0_r, eps=e))
        eta1 = logit(_smooth_interior_prob(u1_r, eps=e))
        lam0, c0 = _solve_1d_logit_moment_shift(eta0, float(psi0))
        lam1, c1 = _solve_1d_logit_moment_shift(eta1, float(psi1))
        return ProjectionParams(
            mode="logit_moment", is_bounded=True, lo=0.0, hi=1.0,
            psi0=float(psi0), psi1=float(psi1), lam0=lam0, lam1=lam1,
            c0_override=c0, c1_override=c1, logit_eps=e,
        )

    # Shared constant-contrast solve for both constant_contrast_box and midpoint_preserving
    if not is_bounded:
        tau_c = float(psi1 - psi0)
        m_r = 0.5 * (u0_r + u1_r - tau_c)
        lam_c = float(psi0 - float(np.mean(m_r)))
        upper_c = hi
    else:
        p0 = float(np.clip(psi0, lo, hi))
        p1 = float(np.clip(psi1, lo, hi))
        tau_c = float(p1 - p0)
        gap = abs(tau_c)
        upper_c = float(hi) - gap
        if upper_c + gap > hi:
            upper_c = math.nextafter(upper_c, -math.inf)
        upper_c = max(float(lo), upper_c)
        m_r = 0.5 * (u0_r + u1_r - gap)
        lam_c = _solve_1d_box_shift_local(m_r, min(p0, p1), lo, upper_c)

    if mode == "constant_contrast_box":
        return ProjectionParams(
            mode="constant_contrast_box", is_bounded=is_bounded, lo=lo, hi=hi,
            psi0=float(psi0), psi1=float(psi1), lam_const=lam_c, tau_c=tau_c, upper_const=upper_c,
        )

    if mode == "midpoint_preserving":
        d_raw_r = (u1_r - u0_r) - tau_c
        flat = len(u0_r) == 0
        if not flat:
            if relative_continuous and not is_bounded:
                flat = bool(np.ptp(d_raw_r) == 0.0)
            else:
                flat = float(np.std(d_raw_r)) <= 1e-15
        if flat:
            return ProjectionParams(
                mode="midpoint_preserving", is_bounded=is_bounded, lo=lo, hi=hi,
                psi0=float(psi0), psi1=float(psi1), lam_const=lam_c, tau_c=tau_c,
                upper_const=upper_c, flat=True,
            )
        if not is_bounded:
            return ProjectionParams(
                mode="midpoint_preserving", is_bounded=False, lo=lo, hi=hi,
                psi0=float(psi0), psi1=float(psi1), lam_const=lam_c, tau_c=tau_c,
                upper_const=upper_c, flat=False, shift_unbounded=-float(np.mean(d_raw_r)),
            )
        gap = abs(tau_c)
        lower_r = np.clip(m_r + lam_c, lo, upper_c)
        upper_r = lower_r + gap
        m0_r, m1_r = (lower_r, upper_r) if tau_c >= 0.0 else (upper_r, lower_r)
        d_lo_r = np.minimum(0.0, -2.0 * np.minimum(hi - m0_r, m1_r - lo))
        d_hi_r = np.maximum(0.0, 2.0 * np.minimum(m0_r - lo, hi - m1_r))
        at_zero = float(np.mean(np.clip(d_raw_r, d_lo_r, d_hi_r)))
        tol = 8.0 * np.finfo(np.float64).eps * (hi - lo)
        lam_d = 0.0
        if abs(at_zero) > tol:
            direction = -1.0 if at_zero > 0.0 else 1.0
            near = 0.0
            far = float(np.max(d_raw_r - d_lo_r if direction < 0 else d_hi_r - d_raw_r))
            for _ in range(72):
                mid = 0.5 * (near + far)
                residual = float(np.mean(np.clip(d_raw_r + direction * mid, d_lo_r, d_hi_r)))
                if direction * residual < -tol:
                    near = mid
                else:
                    far = mid
            lam_d = direction * (0.5 * (near + far))
        return ProjectionParams(
            mode="midpoint_preserving", is_bounded=True, lo=lo, hi=hi,
            psi0=float(psi0), psi1=float(psi1), lam_const=lam_c, tau_c=tau_c,
            upper_const=upper_c, flat=False, lam_d=lam_d,
        )

    raise ValueError(f"Unknown projection mode {mode!r}")


# ---------------------------------------------------------------------------
# 7. Stage-Level Ensemble Containers & Fold State
# ---------------------------------------------------------------------------


@dataclass
class CandidateStackSpec:
    """Weighted simplex stack of base learners (zero-weight learners pruned at fit time)."""

    names: list[str]
    weights: np.ndarray
    models: dict[str, Any]                   # name -> pure-data predictor (only weight > 0)
    # Optional per-stage shared preprocessors
    cadence_weights: np.ndarray | None = None
    sent_set_spec: FittedSentenceSetSpec | None = None
    xmodal_spec: CrossModalBilinearSpec | None = None
    mkl_spec: MKLTransformSpec | None = None
    hd_cols: np.ndarray | None = None
    hd_wide: np.ndarray | None = None
    adapter: CanonicalAdapterSpec | None = None
    adapter_wide: CanonicalAdapterSpec | None = None
    # For CATE stack
    cate_centers: dict[str, float] = field(default_factory=dict)
    # For continuous midpoint stack
    loc_m: float = 0.0
    sc_m: float = 1.0
    # Optional Platt / Stage-A / midpoint calibrator applied after stacking
    calibrator: CalibratorSpec | None = None
    clip_lo: float | None = None
    clip_hi: float | None = None
    clip_cand_lo: float | None = None
    clip_cand_hi: float | None = None
    flip_prob_output: bool = False           # for propensity physical-arm orientation
    use_logit_pool: bool = False             # R10 binary log-odds pooling (_combine_arm_stack)


@dataclass
class FittedFoldState:
    """Complete pure-data state for one outer fold k."""

    fold_k: int
    # Feature-stage transforms
    featurizer_state: dict[str, Any]
    exclude_cadence: bool
    num_km_spec: FittedNumKMSpec | None = None
    encounter_map: EncounterFeatureMap | None = None
    modality_presence_map: ModalityPresenceMap | None = None
    wide_keep_mask: np.ndarray | None = None
    wide_feature_names: list[str] = field(default_factory=list)
    # Outcome scaling (fold k)
    y_loc_k: float = 0.0
    y_scale_k: float = 1.0
    eta_clip_k: float = 0.01
    # Propensity stack & optional (X, A)-only propensity cross-modal bilinear factors propagated to outcomes
    prop_stack: CandidateStackSpec | None = None
    prop_xmodal_spec: CrossModalBilinearSpec | None = None
    # Outcome stacks (non-RMST) or RMST predictors (RMST)
    arm0_stack: CandidateStackSpec | None = None
    arm1_stack: CandidateStackSpec | None = None
    arm0_pool_models: dict[str, Any] = field(default_factory=dict)
    arm1_pool_models: dict[str, Any] = field(default_factory=dict)
    pooled_s_sent_set_spec: FittedSentenceSetSpec | None = None
    rmst_arm0: Any = None
    rmst_arm1: Any = None
    arm0_cal: CalibratorSpec | None = None
    arm1_cal: CalibratorSpec | None = None
    # CATE experts stack (only populated if alpha_star > 0 and not abstained)
    cate_stack: CandidateStackSpec | None = None
    gamma_eb_in: float = 0.0
    has_het_dir: bool = False
    ate_in: float = 0.0
    # Midpoint stack & calibrator (Stage 6)
    use_fixed_midpoint_v33: bool = True
    use_binary_arm_mid_direct: bool = False
    mid_const_stack: CandidateStackSpec | None = None
    mid_const_recal: CalibratorSpec | None = None
    mid_const_post_cal: CalibratorSpec | None = None
    mid_het_stack: CandidateStackSpec | None = None
    mid_het_recal: CalibratorSpec | None = None
    # Fold-local Stage-6 ProjectionParams keyed by float(alpha) (only selected alpha + 0.0 if needed)
    stage6_projections: dict[float, ProjectionParams] = field(default_factory=dict)
    use_residual_midpoint: bool = False
    is_rmst: bool = False
    is_binary: bool = False
    # Wide 2-tier CATE manual subset if active
    wide_cate_keep_mask: np.ndarray | None = None


# ---------------------------------------------------------------------------
# 8. Context-Only Query Support / Capture / Encounter / Followup Rule Specs
# ---------------------------------------------------------------------------


@dataclass
class OOFPosTreeRuleSpec:
    """Single OOF positivity decision-tree rule converted to PureTreeForestPredictor."""

    forests: list[PureTreeForestPredictor]
    sel_cols: list[np.ndarray | None]
    otsu_thrs: list[np.ndarray | None]
    target_lids: list[list[int]]
    keep_pos_mask: np.ndarray

    def __post_init__(self) -> None:
        if (
            not isinstance(self.forests, list)
            or not isinstance(self.sel_cols, list)
            or not isinstance(self.otsu_thrs, list)
            or not isinstance(self.target_lids, list)
        ):
            raise ValueError("OOFPosTreeRuleSpec parallel fields (forests, sel_cols, otsu_thrs, target_lids) must be lists")
        n_f = len(self.forests)
        if not (len(self.sel_cols) == n_f and len(self.otsu_thrs) == n_f and len(self.target_lids) == n_f):
            raise ValueError(
                "OOFPosTreeRuleSpec parallel lists must have equal lengths, got "
                f"forests={n_f}, sel_cols={len(self.sel_cols)}, "
                f"otsu_thrs={len(self.otsu_thrs)}, target_lids={len(self.target_lids)}"
            )
        if not isinstance(self.keep_pos_mask, np.ndarray) or self.keep_pos_mask.ndim != 1 or self.keep_pos_mask.dtype != np.bool_:
            raise ValueError(
                "OOFPosTreeRuleSpec.keep_pos_mask must be a 1D boolean ndarray, got "
                f"type={type(self.keep_pos_mask).__name__}, "
                f"ndim={getattr(self.keep_pos_mask, 'ndim', None)}, "
                f"dtype={getattr(self.keep_pos_mask, 'dtype', None)}"
            )
        n_kept = int(np.sum(self.keep_pos_mask))
        if n_f > 0 and n_kept <= 0:
            raise ValueError("OOFPosTreeRuleSpec.keep_pos_mask must select at least one feature when forests is non-empty")

        for i in range(n_f):
            f_tree = self.forests[i]
            sel_p = self.sel_cols[i]
            otsu_t = self.otsu_thrs[i]
            lids = self.target_lids[i]

            if not isinstance(f_tree, PureTreeForestPredictor):
                raise ValueError(
                    f"OOFPosTreeRuleSpec.forests[{i}] must be a PureTreeForestPredictor, got {type(f_tree).__name__}"
                )
            if f_tree.col_idx is not None or f_tree.adapter is not None:
                raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}] must not attach col_idx or adapter")

            if sel_p is None:
                sel_width = n_kept
            else:
                if not isinstance(sel_p, np.ndarray) or sel_p.ndim != 1:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.sel_cols[{i}] must be a 1D ndarray or None, got "
                        f"type={type(sel_p).__name__}, ndim={getattr(sel_p, 'ndim', None)}"
                    )
                if sel_p.dtype == np.bool_:
                    if int(sel_p.size) != n_kept:
                        raise ValueError(
                            f"OOFPosTreeRuleSpec.sel_cols[{i}] boolean mask length ({sel_p.size}) "
                            f"does not match keep_pos_mask selected width ({n_kept})"
                        )
                    sel_width = int(np.sum(sel_p))
                elif np.issubdtype(sel_p.dtype, np.integer):
                    if int(sel_p.size) == 0:
                        raise ValueError(f"OOFPosTreeRuleSpec.sel_cols[{i}] integer selector must be non-empty")
                    min_idx = int(np.min(sel_p))
                    max_idx = int(np.max(sel_p))
                    if min_idx < 0 or max_idx >= n_kept:
                        raise ValueError(
                            f"OOFPosTreeRuleSpec.sel_cols[{i}] indices [{min_idx}, {max_idx}] out of bounds for width {n_kept}"
                        )
                    sel_width = int(sel_p.size)
                else:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.sel_cols[{i}] must have integer or boolean dtype, got {sel_p.dtype}"
                    )
                if sel_width <= 0:
                    raise ValueError(f"OOFPosTreeRuleSpec.sel_cols[{i}] must select at least one feature")

            if otsu_t is not None:
                if not isinstance(otsu_t, np.ndarray) or otsu_t.ndim != 1:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.otsu_thrs[{i}] must be a 1D ndarray or None, got "
                        f"type={type(otsu_t).__name__}, ndim={getattr(otsu_t, 'ndim', None)}"
                    )
                if otsu_t.dtype == np.bool_ or not (
                    np.issubdtype(otsu_t.dtype, np.floating) or np.issubdtype(otsu_t.dtype, np.integer)
                ):
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.otsu_thrs[{i}] must have real numeric dtype, got {otsu_t.dtype}"
                    )
                if not np.all(np.isfinite(otsu_t)):
                    raise ValueError(f"OOFPosTreeRuleSpec.otsu_thrs[{i}] must contain only finite values")
                if int(otsu_t.size) != sel_width:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.otsu_thrs[{i}] length ({otsu_t.size}) does not match "
                        f"selected feature width ({sel_width})"
                    )

            cl = f_tree.children_left
            cr = f_tree.children_right
            ft = f_tree.feature
            th = f_tree.threshold
            vl = f_tree.value
            offs = f_tree.tree_offsets
            for nm_a, arr_a, req_int in (
                ("children_left", cl, True),
                ("children_right", cr, True),
                ("feature", ft, True),
                ("threshold", th, False),
                ("value", vl, False),
                ("tree_offsets", offs, True),
            ):
                if not isinstance(arr_a, np.ndarray) or arr_a.ndim != 1:
                    raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}].{nm_a} must be a 1D ndarray")
                if req_int:
                    if arr_a.dtype == np.bool_ or not np.issubdtype(arr_a.dtype, np.integer):
                        raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}].{nm_a} must have integer dtype, got {arr_a.dtype}")
                else:
                    if arr_a.dtype == np.bool_ or not (
                        np.issubdtype(arr_a.dtype, np.floating) or np.issubdtype(arr_a.dtype, np.integer)
                    ):
                        raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}].{nm_a} must have numeric dtype, got {arr_a.dtype}")
                    if not np.all(np.isfinite(arr_a)):
                        raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}].{nm_a} must contain only finite values")
            n_nodes = int(cl.size)
            if not (int(cr.size) == n_nodes and int(ft.size) == n_nodes and int(th.size) == n_nodes and int(vl.size) == n_nodes):
                raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}] node array lengths are inconsistent")
            if int(offs.size) < 2:
                raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}].tree_offsets must have length >= 2")
            if int(offs[0]) != 0 or int(offs[-1]) != n_nodes or bool(np.any(np.diff(offs) < 0)):
                raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}].tree_offsets are malformed")
            base = int(offs[0])
            end = int(offs[1])
            n_t = end - base
            if n_t < 1:
                raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}] tree 0 must have >= 1 node")
            cl_t = cl[base:end]
            cr_t = cr[base:end]
            ft_t = ft[base:end]
            for u in range(n_t):
                lu = int(cl_t[u])
                ru = int(cr_t[u])
                if lu < 0 and ru < 0:
                    continue
                if lu < 0 or ru < 0 or lu >= n_t or ru >= n_t or lu == u or ru == u:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.forests[{i}] node {u} has invalid children ({lu}, {ru}) for n_nodes={n_t}"
                    )
                fu = int(ft_t[u])
                if fu < 0 or fu >= sel_width:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.forests[{i}] node {u} split feature {fu} out of bounds for width {sel_width}"
                    )
            # Iterative 3-color DFS from root 0 ensures tree 0 is acyclic so traversal terminates.
            vis = np.zeros(n_t, dtype=np.int8)
            stack: list[tuple[int, int]] = [(0, 0)]
            while stack:
                nd, st_c = stack.pop()
                if st_c == 0:
                    if vis[nd] == 2:
                        continue
                    vis[nd] = 1
                    stack.append((nd, 1))
                    lu = int(cl_t[nd])
                    ru = int(cr_t[nd])
                    if lu >= 0:
                        for ch in (lu, ru):
                            if vis[ch] == 1:
                                raise ValueError(f"OOFPosTreeRuleSpec.forests[{i}] tree 0 contains a cycle at node {ch}")
                            if vis[ch] == 0:
                                stack.append((ch, 0))
                else:
                    vis[nd] = 2

            if not isinstance(lids, list):
                raise ValueError(f"OOFPosTreeRuleSpec.target_lids[{i}] must be a list")
            for xi, lid in enumerate(lids):
                if isinstance(lid, bool) or not isinstance(lid, (int, np.integer)):
                    raise ValueError(f"OOFPosTreeRuleSpec.target_lids[{i}][{xi}] must be an integer")
                lid_i = int(lid)
                if lid_i < 0 or lid_i >= n_t:
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.target_lids[{i}][{xi}]={lid_i} out of bounds for tree 0 n_nodes={n_t}"
                    )
                if not (int(cl_t[lid_i]) < 0 and int(cr_t[lid_i]) < 0):
                    raise ValueError(
                        f"OOFPosTreeRuleSpec.target_lids[{i}][{xi}]={lid_i} does not reference a leaf node of tree 0"
                    )


@dataclass
class DirectSupportColMapSpec:
    """Maps raw query manual/encounter column values to context discrete codes."""

    col_idx: int
    source: str                 # "manual" | "encounter"
    raw_idx: int
    unique_vals: np.ndarray     # sorted finite unique values observed in ctx
    has_nan_code: bool
    nan_code: float


@dataclass
class EmptyPairRuleSpec:
    """Context-detected empty 2-way discrete pair rule."""

    col_j: int
    col_k: int
    val_j: float
    val_k: float


@dataclass
class QueryPositivitySpec:
    """Context-only query positivity / support screening rules (ZERO ctx rows stored)."""

    active: bool = False
    eta_clip_eff: float = 0.01
    pos_q_thr_hi: float | None = None
    pos_q_thr_lo: float | None = None
    v35_enhanced: bool = True
    use_feas_gates: bool = False
    force_regime_a: bool = False
    # Prespecified strata observed in BOTH arms of context (None if no prespecified_strata_ctx)
    prespecified_both_arms: list[str] | None = None
    # Discrete zero-cell specs: (col_orig_tuple, val_tuple, ((cmin, span), ...))
    detected_discrete_cell_specs: list[tuple[list[int], list[float], list[tuple[float, float]]]] = field(default_factory=list)
    direct_col_maps: dict[int, DirectSupportColMapSpec] = field(default_factory=dict)
    # OOF tree positivity rules
    oof_tree_rules: list[OOFPosTreeRuleSpec] = field(default_factory=list)
    # Lexical zero-arm tokens (exact context symbol strings)
    detected_lexical_tokens: list[str] = field(default_factory=list)
    # Empty pair warning rules
    empty_pair_rules: list[EmptyPairRuleSpec] = field(default_factory=list)
    # Support encounter feature map (context-level) if encounter support was used
    encounter_support_map: EncounterFeatureMap | None = None
    # Context-level univariate monotone rules from joint_assignment_screen
    joint_univariate_rules: list[dict[str, Any]] = field(default_factory=list)
    joint_lexical_rules: list[dict[str, Any]] = field(default_factory=list)

    def evaluate(
        self,
        e_eval: np.ndarray,
        X_manual_eval: np.ndarray | None,
        histories_eval: Sequence[Any] | None,
        prespecified_strata: np.ndarray | None = None,
        n_rows: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (query_positivity_supported_mask, empty_pair_warning_mask)."""
        if n_rows == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
        if not self.active:
            return np.ones(n_rows, dtype=bool), np.zeros(n_rows, dtype=bool)

        unsup = (e_eval <= self.eta_clip_eff + 1e-9) | (e_eval >= 1.0 - self.eta_clip_eff - 1e-9)
        if self.pos_q_thr_hi is not None:
            unsup |= e_eval >= self.pos_q_thr_hi - 1e-12
        if self.pos_q_thr_lo is not None:
            unsup |= e_eval <= self.pos_q_thr_lo + 1e-12

        if prespecified_strata is not None and self.prespecified_both_arms is not None:
            both_set = set(self.prespecified_both_arms)
            ps_str = [str(v) for v in np.asarray(prespecified_strata).reshape(-1)]
            unsup |= np.asarray([s not in both_set for s in ps_str], dtype=bool)

        # Evaluate direct discrete column codes if needed
        enc_sup_vals: np.ndarray | None = None
        if self.encounter_support_map is not None and histories_eval is not None and self.encounter_support_map.names:
            enc_sup_vals = self.encounter_support_map.support_values(histories_eval)

        discrete_eval: dict[int, np.ndarray] = {}
        for j_col, cmap in self.direct_col_maps.items():
            if cmap.source == "manual" and X_manual_eval is not None and cmap.raw_idx < X_manual_eval.shape[1]:
                raw_v = np.asarray(X_manual_eval[:, cmap.raw_idx], dtype=np.float64)
            elif cmap.source == "encounter" and enc_sup_vals is not None and cmap.raw_idx < enc_sup_vals.shape[1]:
                raw_v = np.asarray(enc_sup_vals[:, cmap.raw_idx], dtype=np.float64)
            else:
                continue
            codes = np.full(n_rows, -1.0, dtype=np.float64)
            fin = np.isfinite(raw_v)
            if cmap.has_nan_code:
                codes[~fin] = cmap.nan_code
            if np.any(fin) and cmap.unique_vals.size > 0:
                u = cmap.unique_vals
                fvals = raw_v[fin]
                pos = np.searchsorted(u, fvals)
                pos_hi = np.clip(pos, 0, u.size - 1)
                pos_lo = np.clip(pos - 1, 0, u.size - 1)
                d_hi = np.abs(u[pos_hi] - fvals)
                d_lo = np.abs(u[pos_lo] - fvals)
                use_lo = d_lo < d_hi
                best_pos = np.where(use_lo, pos_lo, pos_hi)
                best_d = np.where(use_lo, d_lo, d_hi)
                tol = 1e-9 * np.maximum(np.abs(u[best_pos]), 1.0)
                c_fin = np.where(best_d <= tol, best_pos.astype(np.float64), -1.0)
                codes[fin] = c_fin
            discrete_eval[j_col] = codes

        pair_warn = np.zeros(n_rows, dtype=bool)
        for pr in self.empty_pair_rules:
            if pr.col_j in discrete_eval and pr.col_k in discrete_eval:
                pair_warn |= (discrete_eval[pr.col_j] == pr.val_j) & (discrete_eval[pr.col_k] == pr.val_k)
        unsup |= pair_warn

        X_bal_eval: np.ndarray | None = X_manual_eval
        if enc_sup_vals is not None:
            X_bal_eval = (
                np.column_stack((X_manual_eval, enc_sup_vals))
                if X_manual_eval is not None
                else enc_sup_vals
            )
        X_pos_clean = (
            np.where(np.isfinite(X_bal_eval), np.asarray(X_bal_eval, dtype=np.float64), 0.0)
            if X_bal_eval is not None and X_bal_eval.shape[0] == n_rows
            else None
        )
        for cols_t, vals_t, scales_t in self.detected_discrete_cell_specs:
            in_cell = np.ones(n_rows, dtype=bool)
            for c_idx, uv, (cmin, span) in zip(cols_t, vals_t, scales_t, strict=True):
                if self.v35_enhanced and c_idx in discrete_eval:
                    in_cell &= discrete_eval[c_idx] == uv
                elif X_pos_clean is not None and c_idx < X_pos_clean.shape[1] and span > 0.0:
                    in_cell &= np.round((X_pos_clean[:, c_idx] - cmin) / span, 6) == uv
                else:
                    in_cell[:] = False
            unsup |= in_cell

        if self.oof_tree_rules and X_pos_clean is not None:
            for rule in self.oof_tree_rules:
                if X_pos_clean.shape[1] != rule.keep_pos_mask.size or not rule.forests:
                    continue
                Xq_u = X_pos_clean[:, rule.keep_pos_mask]
                votes = np.zeros(n_rows, dtype=np.int64)
                for f_tree, sel_p, otsu_t, lids in zip(rule.forests, rule.sel_cols, rule.otsu_thrs, rule.target_lids, strict=True):
                    if not lids:
                        continue
                    Xq_in = Xq_u[:, sel_p] if sel_p is not None else Xq_u
                    if otsu_t is not None:
                        Xq_in = (Xq_in > otsu_t[None, :]).astype(np.float64)
                    q_lids = f_tree.apply_single_tree_leaf_ids(Xq_in)
                    votes += np.isin(q_lids, lids).astype(np.int64)
                min_v = max(1, (len(rule.forests) + 1) // 2)
                unsup |= votes >= min_v

        if self.detected_lexical_tokens and histories_eval is not None:
            from .featurizer_v2 import _parse_patient_v2

            tok_set = set(self.detected_lexical_tokens)
            for i, h in enumerate(histories_eval):
                p = _parse_patient_v2(h, recency_taus=(30.0, 180.0), include_prefix_tokens=False)
                for d_cnt in p.note_token_counts:
                    if tok_set.intersection(d_cnt.keys()):
                        unsup[i] = True
                        break

        if self.joint_univariate_rules:
            for ur in self.joint_univariate_rules:
                m_list = ur.get("members") if isinstance(ur.get("members"), list) else [ur]
                if not m_list:
                    continue
                rule_hit = np.ones(n_rows, dtype=bool)
                valid_rule = True
                for m_spec in m_list:
                    src_u = m_spec.get("source")
                    j_col = int(m_spec["col_idx"])
                    if src_u == "manual" and X_manual_eval is not None and j_col < X_manual_eval.shape[1]:
                        xv = np.asarray(X_manual_eval[:, j_col], dtype=np.float64)
                    elif src_u == "encounter" and enc_sup_vals is not None and j_col < enc_sup_vals.shape[1]:
                        xv = np.asarray(enc_sup_vals[:, j_col], dtype=np.float64)
                    else:
                        valid_rule = False
                        break
                    if m_spec.get("finite_present", False):
                        pv = np.isfinite(xv).astype(np.float64)
                        s_g = float(m_spec["sign"])
                        thr = float(m_spec["thr"])
                        rule_hit &= (s_g * pv) <= thr
                    else:
                        fin = np.isfinite(xv)
                        if m_spec.get("all_fin", False):
                            rule_hit &= fin
                        else:
                            s_g = float(m_spec["sign"])
                            thr = float(m_spec["thr"])
                            rule_hit &= fin & ((s_g * xv) <= thr)
                if valid_rule:
                    unsup |= rule_hit

        return ~unsup, pair_warn


@dataclass
class CaptureShiftSpec:
    """Context-only 6-stream modality presence summary mirroring compute_capture_state_shift."""

    active: bool = False
    n_ctx: int = 0
    ctx_stream_state_counts: list[dict[str, int]] = field(default_factory=list)
    ctx_joint_states: list[tuple[str, ...]] = field(default_factory=list)

    @classmethod
    def from_cache(cls, cache: Any) -> CaptureShiftSpec:
        if cache is None:
            return cls(active=False)
        ctx_sigs = [r.stream_states() for r in cache.ctx]
        n_s = len(MODALITY_STREAMS)
        counts: list[dict[str, int]] = [{} for _ in range(n_s)]
        for sig in ctx_sigs:
            for s_idx, st_val in enumerate(sig):
                counts[s_idx][str(st_val)] = counts[s_idx].get(str(st_val), 0) + 1
        joint = sorted({tuple(str(x) for x in sig) for sig in ctx_sigs})
        return cls(
            active=True,
            n_ctx=len(cache.ctx),
            ctx_stream_state_counts=counts,
            ctx_joint_states=joint,
        )

    def evaluate(
        self, X_manual_eval: np.ndarray | None, histories_eval: Sequence[Any] | None, n_rows: int
    ) -> dict[str, Any]:
        if not self.active:
            return {}
        q_pres = _summarize_split(X_manual_eval, histories_eval, n_rows)
        q_sigs = [r.stream_states() for r in q_pres]
        n_ctx = int(self.n_ctx)
        n_q = int(n_rows)
        ctx_joint_set = frozenset(self.ctx_joint_states)
        n_s = len(MODALITY_STREAMS)
        sc = self.ctx_stream_state_counts if len(self.ctx_stream_state_counts) == n_s else [{} for _ in range(n_s)]

        unseen_marginal = [False] * n_q
        unseen_joint = [False] * n_q
        unseen_by_stream = [0] * n_s
        for qi, q_sig in enumerate(q_sigs):
            if q_sig not in ctx_joint_set:
                unseen_joint[qi] = True
            row_unseen = False
            for s_idx, st_val in enumerate(q_sig):
                if int(sc[s_idx].get(str(st_val), 0)) == 0:
                    row_unseen = True
                    unseen_by_stream[s_idx] += 1
            unseen_marginal[qi] = row_unseen

        per_stream: dict[str, dict[str, Any]] = {}
        rate_shift_flag = False
        for s_idx, s_name in enumerate(MODALITY_STREAMS):
            if s_name == "encounters":
                k_ctx = sum(int(v) for k_st, v in sc[s_idx].items() if k_st != "missing")
                k_q = sum(1 for sig in q_sigs if sig[s_idx] != "missing")
            else:
                k_ctx = int(sc[s_idx].get("present", 0))
                k_q = sum(1 for sig in q_sigs if sig[s_idx] == "present")
            ctx_rate = float(k_ctx) / float(max(n_ctx, 1))
            q_rate = float(k_q) / float(max(n_q, 1))
            abs_shift = abs(q_rate - ctx_rate)
            if n_q >= 20 and abs_shift >= 0.15 and _two_proportion_pvalue(k_ctx, n_ctx, k_q, n_q) < 0.01:
                rate_shift_flag = True
            per_stream[s_name] = {
                "ctx_rate": ctx_rate,
                "q_rate": q_rate,
                "abs_shift": abs_shift,
                "unseen_q_count": int(unseen_by_stream[s_idx]),
            }

        any_unseen = any(unseen_marginal)
        return {
            "per_stream": per_stream,
            "unseen_modality_capture_query_mask": unseen_marginal,
            "unseen_joint_pattern_query_mask": unseen_joint,
            "any_unseen_query_capture_state": bool(any_unseen),
            "cohort_shift_warning": bool(any_unseen or rate_shift_flag),
        }


@dataclass
class EncounterFeedSpec:
    """Context-only encounter feed state summary for query unseen-feed mask."""

    encounter_mode: str = "off"
    ctx_seen_has_enc: list[bool] = field(default_factory=list)
    ctx_seen_populated: list[bool] = field(default_factory=list)

    def evaluate_unseen_mask(self, histories_eval: Sequence[Any] | None, n_rows: int) -> list[bool]:
        if self.encounter_mode == "off" or n_rows == 0:
            return [False] * n_rows
        seen_states = set(zip(self.ctx_seen_has_enc, self.ctx_seen_populated, strict=True))
        if not seen_states:
            return [False] * n_rows
        out: list[bool] = []
        for i in range(n_rows):
            h = None if histories_eval is None else histories_eval[i]
            enc = None if h is None else getattr(h, "encounters", None)
            has_e = enc is not None
            pop_e = bool(enc) if enc is not None else False
            out.append((has_e, pop_e) not in seen_states)
        return out


@dataclass
class RMSTFollowupQuerySpec:
    """Context-only RMST follow-up support query rule evaluator."""

    active: bool = False
    marginal_failed: bool = False
    conditional_failed: bool = False
    # Prespecified strata seen in context and those that failed follow-up support
    failed_prespecified_strata: list[str] = field(default_factory=list)
    seen_prespecified_strata: list[str] = field(default_factory=list)
    # Manual column discrete/box rules
    failed_manual_rules: list[dict[str, Any]] = field(default_factory=list)
    # Exported zero-n_ctx fold-local followup_support linear/GBDT wall classifiers
    followup_screen_spec: dict[str, Any] | None = None
    followup_tnum_specs: list[FittedNumKMSpec | None] = field(default_factory=list)

    def uses_neural_numeric(self) -> bool:
        return bool(
            self.active
            and self.followup_screen_spec is not None
            and any(nk is not None and nk.active for nk in self.followup_tnum_specs)
        )

    @staticmethod
    def _eval_manual_rule(rule: Mapping[str, Any], X_manual_eval: np.ndarray, n_rows: int) -> np.ndarray:
        rtype = str(rule.get("kind", "le"))
        if rtype == "joint_and":
            sub_rules = rule.get("rules") or ()
            if not sub_rules:
                return np.zeros(n_rows, dtype=bool)
            acc = np.ones(n_rows, dtype=bool)
            for sr in sub_rules:
                acc &= RMSTFollowupQuerySpec._eval_manual_rule(sr, X_manual_eval, n_rows)
            return acc
        c_idx = int(rule["col_idx"])
        if c_idx < 0 or c_idx >= X_manual_eval.shape[1]:
            return np.zeros(n_rows, dtype=bool)
        v = np.asarray(X_manual_eval[:, c_idx], dtype=np.float64)
        fin = np.isfinite(v)
        if rtype == "le":
            return fin & (v <= float(rule["thr"]))
        if rtype == "gt":
            return fin & (v > float(rule["thr"]))
        if rtype == "eq":
            return fin & (np.abs(v - float(rule["val"])) <= 1e-9)
        if rtype == "direct_code":
            fin_lvls = np.asarray(rule.get("finite_levels", ()), dtype=np.float64)
            has_nan = bool(rule.get("has_nan_level", False))
            t_code = int(rule["target_code"])
            if has_nan and t_code == int(fin_lvls.size):
                return np.isnan(v)
            if 0 <= t_code < int(fin_lvls.size):
                from .followup_support import _match_levels

                codes = _match_levels(v, fin_lvls)
                return codes == t_code
            return np.zeros(n_rows, dtype=bool)
        if rtype == "norm_eq":
            v_c = np.where(fin, v, 0.0)
            span = float(rule["span"])
            cmin = float(rule["cmin"])
            t_val = float(rule["val"])
            if span > 0.0:
                return np.round((v_c - cmin) / span, 6) == t_val
            return np.zeros(n_rows, dtype=bool)
        return np.zeros(n_rows, dtype=bool)

    def evaluate_unsupported_mask(
        self,
        X_manual_eval: np.ndarray | None,
        prespecified_strata: np.ndarray | None,
        n_rows: int,
        *,
        histories_eval: Sequence[Any] | None = None,
        q_mentions: Any | None = None,
    ) -> np.ndarray:
        if n_rows == 0:
            return np.zeros(0, dtype=bool)
        if not self.active:
            return np.zeros(n_rows, dtype=bool)
        if self.marginal_failed:
            return np.ones(n_rows, dtype=bool)
        mask = np.zeros(n_rows, dtype=bool)
        if prespecified_strata is not None:
            ps_str = [str(v) for v in np.asarray(prespecified_strata).reshape(-1)]
            if self.seen_prespecified_strata:
                s_set = set(self.seen_prespecified_strata)
                mask |= np.asarray([s not in s_set for s in ps_str], dtype=bool)
            if self.failed_prespecified_strata:
                fset = set(self.failed_prespecified_strata)
                mask |= np.asarray([s in fset for s in ps_str], dtype=bool)
        if X_manual_eval is not None and self.failed_manual_rules:
            for rule in self.failed_manual_rules:
                mask |= self._eval_manual_rule(rule, X_manual_eval, n_rows)
        if self.followup_screen_spec is not None:
            from .followup_support import evaluate_followup_query_spec

            mask |= evaluate_followup_query_spec(
                self.followup_screen_spec,
                X_manual_eval,
                histories_eval,
                n_rows,
                tnum_specs=self.followup_tnum_specs,
                q_mentions=q_mentions,
            )
        return mask


# ---------------------------------------------------------------------------
# 9. Top-Level Fitted Cohort State & Neural Encoder Provenance
# ---------------------------------------------------------------------------


@dataclass
class NeuralEncoderProvenance:
    """Explicit offline neural encoder identity & dual R9-02 SHA-256 checksums."""

    active: bool = False
    role: str = "note"              # "note" | "numeric" | "mil"
    model_path: str | None = None
    weights_sha256: str | None = None
    tokenizer_bundle_sha256: str | None = None
    tokenizer_json_sha256: str | None = None
    pooling: str | None = None
    max_length: int | None = None
    chunk_overlap: int | None = None
    external_custom: bool = False


@dataclass
class FittedCohortState:
    """Complete fitted pipeline state for row-independent .predict() and .save()/.load()."""

    estimator_class: str
    method_name: str
    estimator_config: dict[str, Any]
    outcome_type: str
    rmst_horizon: float | None
    modality: str
    d_manual: int
    manual_feature_names: tuple[str, ...]
    has_manual: bool
    has_histories: bool
    study_id: str
    seed: int
    exclude_cadence: bool
    use_copy_forward_dedup: bool
    use_neural_numeric: bool
    r9_num_syntax: bool
    # Decision state
    abstained: bool
    abstention_reason: str | None
    cate_abstained: bool
    cate_abstention_reason: str | None
    selected_alpha: float
    gamma_bag_deploy: float
    out_scale: float
    is_bounded: bool
    v35_enhanced: bool
    use_feasibility_gates: bool
    eta_clip_eff: float
    # Cohort estimates
    ate: float
    ate_se: float
    ate_ci_low: float
    ate_ci_high: float
    psi0: float
    psi1: float
    pi_hat_const: float
    v34_hardened: bool = True
    # Cohort-level Stage-4 projection params (None if abstained)
    stage4_projection: ProjectionParams | None = None
    # Outer fold models (empty if pre-fit / RMST-followup abstained)
    folds: list[FittedFoldState] = field(default_factory=list)
    # Query support / diagnostic specs
    positivity_spec: QueryPositivitySpec = field(default_factory=QueryPositivitySpec)
    capture_shift_spec: CaptureShiftSpec = field(default_factory=CaptureShiftSpec)
    encounter_feed_spec: EncounterFeedSpec = field(default_factory=EncounterFeedSpec)
    rmst_followup_spec: RMSTFollowupQuerySpec = field(default_factory=RMSTFollowupQuerySpec)
    # Neural encoder provenance
    note_encoder_prov: NeuralEncoderProvenance = field(default_factory=lambda: NeuralEncoderProvenance(role="note"))
    numeric_encoder_prov: NeuralEncoderProvenance = field(default_factory=lambda: NeuralEncoderProvenance(role="numeric"))
    # Context-only extra dict template (full in-memory; stripped of n_ctx arrays on .save())
    base_extra_template: dict[str, Any] = field(default_factory=dict)
    is_loaded_from_disk: bool = False


# ---------------------------------------------------------------------------
# 10. Evaluation Engine: FittedFoldState & FittedCohortState -> CausalPrediction
# ---------------------------------------------------------------------------


def _eval_candidate_model(
    model: Any,
    bf: EvalBlockBundle,
    Xc: np.ndarray,
    Xc_nl: np.ndarray,
    Xc_w: np.ndarray,
    Xt: np.ndarray,
    Xt_w: np.ndarray,
    X_all: np.ndarray,
    bf_xb: EvalBlockBundle | None = None,
    bf_mkl: EvalBlockBundle | None = None,
    Xc_nl_xb: np.ndarray | None = None,
    Xc_w_xb: np.ndarray | None = None,
    Xt_w_xb: np.ndarray | None = None,
    sent_split: Any = None,
    e_eval: np.ndarray | None = None,
    mu0_eval: np.ndarray | None = None,
    mu1_eval: np.ndarray | None = None,
    X_manual_raw: np.ndarray | None = None,
) -> np.ndarray:
    """Dispatch one pure-data base learner against the exact prepared view."""
    n = bf.n_rows
    if model is None:
        return np.zeros(n, dtype=np.float64)
    k = getattr(model, "kind", "")
    if k == "const":
        return model.predict(n)
    if k == "block_linear":
        src = getattr(model, "_input_bundle", "base")
        if src == "xb" and bf_xb is not None:
            return model.predict_bundle(bf_xb)
        if src == "mkl" and bf_mkl is not None:
            return model.predict_bundle(bf_mkl)
        return model.predict_bundle(bf)
    if k == "linear":
        src = model.input_source
        if src == "concat":
            return model.predict_matrix(X_all)
        if src == "xt":
            return model.predict_matrix(Xt)
        if src == "xt_w":
            return model.predict_matrix(Xt_w)
        if src == "xt_w_xb" and Xt_w_xb is not None:
            return model.predict_matrix(Xt_w_xb)
        if src == "manual_raw" and X_manual_raw is not None:
            return model.predict_matrix(X_manual_raw)
        return model.predict_matrix(Xc)
    if k == "lgbm":
        src = getattr(model, "_input_mat", "xt")
        if src == "xt_w_xb" and Xt_w_xb is not None:
            return model.predict_matrix(Xt_w_xb)
        if src == "xt_w":
            return model.predict_matrix(Xt_w)
        return model.predict_matrix(Xt)
    if k == "tree_forest":
        src = getattr(model, "_input_mat", "xc_nl")
        if src == "xc_nl_xb" and Xc_nl_xb is not None:
            return model.predict_matrix(Xc_nl_xb)
        if src == "xt_w_xb" and Xt_w_xb is not None:
            return model.predict_matrix(Xt_w_xb)
        if src == "xt":
            return model.predict_matrix(Xt)
        return model.predict_matrix(Xc_nl)
    if k == "resmlp":
        src = getattr(model, "_input_mat", "xc_nl")
        if src == "xc_nl_xb" and Xc_nl_xb is not None:
            return model.predict_matrix(Xc_nl_xb)
        return model.predict_matrix(Xc_nl)
    if k == "pair_spline_v2":
        src = getattr(model, "_input_mat", "xc_nl")
        if src == "xc_nl_xb" and Xc_nl_xb is not None:
            return model.predict_matrix(Xc_nl_xb)
        if src == "xt_w_xb" and Xt_w_xb is not None:
            return model.predict_matrix(Xt_w_xb)
        return model.predict_matrix(Xc_nl)
    if k == "kernel_block":
        src = getattr(model, "_input_mat", "xc_w")
        if src == "xc_w_xb" and Xc_w_xb is not None:
            return model.predict_matrix(Xc_w_xb)
        if src == "xc_nl_xb" and Xc_nl_xb is not None:
            return model.predict_matrix(Xc_nl_xb)
        if src == "xc_nl":
            return model.predict_matrix(Xc_nl)
        if src == "xc":
            return model.predict_matrix(Xc)
        return model.predict_matrix(Xc_w)
    if k == "additive_1d_rkhs":
        src = getattr(model, "_input_mat", "xc")
        if src == "xc_nl_xb" and Xc_nl_xb is not None:
            return model.predict_matrix(Xc_nl_xb)
        return model.predict_matrix(Xc)
    if k == "mr_huber":
        return model.predict(bf, Xt)
    if k == "huber_r":
        return model.predict_bundle(bf)
    if k == "causal_forest":
        return model.predict_matrix(Xt)
    if k == "x_learner":
        assert e_eval is not None
        return model.predict_bundle(bf, e_eval)
    if k == "dina_logit":
        assert e_eval is not None and mu0_eval is not None and mu1_eval is not None
        return model.predict_tau(bf, Xc, Xt, e_eval, mu0_eval, mu1_eval)
    raise ValueError(f"Unsupported pure-data predictor kind={k!r}")


def _eval_stack_spec(
    stack: CandidateStackSpec,
    bf: EvalBlockBundle,
    *,
    sent_split: Any = None,
    extra_preds: Mapping[str, np.ndarray] | None = None,
    e_eval: np.ndarray | None = None,
    mu0_eval: np.ndarray | None = None,
    mu1_eval: np.ndarray | None = None,
    X_manual_raw: np.ndarray | None = None,
    apply_scale_loc: bool = False,
) -> np.ndarray:
    """Evaluate a CandidateStackSpec row-independently (skipping any 0-weight models)."""
    n = bf.n_rows
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    bf_use = bf
    if stack.cadence_weights is not None:
        bf_use = bf_use.with_scaled_block("cadence", stack.cadence_weights)
    if stack.sent_set_spec is not None:
        z_ss, nms_ss = stack.sent_set_spec.transform(sent_split, n)
        if z_ss.shape[1] > 0:
            bf_use = bf_use.with_extra_block("text_embed_set", z_ss, nms_ss)

    Xc = bf_use.compact_matrix()
    X_all = bf_use.concat()
    if stack.hd_cols is not None and stack.hd_cols.size > 0:
        Xc_nl = Xc[:, stack.hd_cols]
    else:
        Xc_nl = Xc
    if stack.hd_wide is not None and stack.hd_wide.size > 0:
        Xc_w = Xc[:, stack.hd_wide]
    else:
        Xc_w = Xc_nl
    Xt = stack.adapter.transform(Xc_nl) if stack.adapter is not None else Xc_nl
    Xt_w = stack.adapter_wide.transform(Xc_w) if stack.adapter_wide is not None else Xt

    bf_xb: EvalBlockBundle | None = None
    Xc_nl_xb: np.ndarray | None = None
    Xc_w_xb: np.ndarray | None = None
    Xt_w_xb: np.ndarray | None = None
    if stack.xmodal_spec is not None:
        Zx, Px = stack.xmodal_spec.transform_bundle(bf_use, sent_split=sent_split)
        if Zx.shape[1] > 0:
            bf_xb = bf_use.with_extra_block("r10_xmodal_bilin", Zx, [f"r10_xb__{j:02d}" for j in range(Zx.shape[1])])
            aug = Zx
            if Px.shape[1] > 0:
                bf_xb = bf_xb.with_extra_block("r10_xmodal_parents", Px, [f"r10_xp__{j:02d}" for j in range(Px.shape[1])])
                aug = np.hstack([Zx, Px])
            Xt_w_xb = np.hstack([Xt_w, aug]) if Xt_w.shape[1] > 0 else aug
            Xc_w_xb = np.hstack([Xc_w, aug]) if Xc_w.shape[1] > 0 else aug
            Xc_nl_xb = np.hstack([Xc_nl, aug]) if Xc_nl.shape[1] > 0 else aug

    bf_mkl: EvalBlockBundle | None = None
    if stack.mkl_spec is not None:
        bf_mkl = stack.mkl_spec.transform(bf_use, sent_split=sent_split)

    cols: list[np.ndarray] = []
    wts: list[float] = []
    for nm, w_j in zip(stack.names, stack.weights, strict=True):
        wf = float(w_j)
        if abs(wf) <= 0.0:
            continue
        if nm == "null_anchor":
            p_j = np.zeros(n, dtype=np.float64)
        elif extra_preds is not None and nm in extra_preds:
            p_j = np.asarray(extra_preds[nm], dtype=np.float64)
        elif nm in stack.models:
            p_j = _eval_candidate_model(
                stack.models[nm],
                bf_use,
                Xc,
                Xc_nl,
                Xc_w,
                Xt,
                Xt_w,
                X_all,
                bf_xb=bf_xb,
                bf_mkl=bf_mkl,
                Xc_nl_xb=Xc_nl_xb,
                Xc_w_xb=Xc_w_xb,
                Xt_w_xb=Xt_w_xb,
                sent_split=sent_split,
                e_eval=e_eval,
                mu0_eval=mu0_eval,
                mu1_eval=mu1_eval,
                X_manual_raw=X_manual_raw,
            )
            if apply_scale_loc:
                p_j = p_j * stack.sc_m + stack.loc_m
        else:
            p_j = np.zeros(n, dtype=np.float64)
        if nm in stack.cate_centers:
            p_j = p_j - float(stack.cate_centers[nm])
        cols.append(p_j)
        wts.append(wf)

    if not cols:
        out = np.zeros(n, dtype=np.float64)
    else:
        M = np.column_stack(cols)
        if stack.clip_cand_lo is not None or stack.clip_cand_hi is not None:
            clo = -math.inf if stack.clip_cand_lo is None else float(stack.clip_cand_lo)
            chi = math.inf if stack.clip_cand_hi is None else float(stack.clip_cand_hi)
            M = np.clip(M, clo, chi)
        if stack.use_logit_pool:
            M_log = logit(np.clip(M, 1e-4, 1.0 - 1e-4))
            eta_p = _row_matvec(M_log, np.asarray(wts, dtype=np.float64))
            out = np.clip(expit(np.clip(eta_p, -25.0, 25.0)), 1e-5, 1.0 - 1e-5)
        else:
            out = _row_matvec(M, np.asarray(wts, dtype=np.float64))

    if stack.calibrator is not None:
        out = stack.calibrator.apply(out)
    if stack.clip_lo is not None or stack.clip_hi is not None:
        lo = -math.inf if stack.clip_lo is None else float(stack.clip_lo)
        hi = math.inf if stack.clip_hi is None else float(stack.clip_hi)
        out = np.clip(out, lo, hi)
    if stack.flip_prob_output:
        out = 1.0 - out
    return np.ascontiguousarray(out, dtype=np.float64)


def _eval_fold_features(
    fold: FittedFoldState,
    X_manual_eval: np.ndarray | None,
    histories_eval: Sequence[Any] | None,
    *,
    note_embedder: Any = None,
    q_mentions: Any = None,
    n_rows: int = 0,
) -> tuple[EvalBlockBundle, np.ndarray | None]:
    """Reconstruct fold-k query EvalBlockBundle strictly from fitted fold transforms."""
    from .featurizer_v2 import MultimodalLongitudinalFeaturizerV2

    feat = MultimodalLongitudinalFeaturizerV2.from_fitted_state(
        fold.featurizer_state, note_embedder=note_embedder
    )
    bf_raw = feat.transform(X_manual_eval, histories_eval)
    bf = _sanitize_eval_blocks(bf_raw, n_rows)
    if fold.exclude_cadence:
        bf = _strip_cadence_eval_bundle(bf)

    # 1. Wide manual screen selection (matches unified_v3._with_selected_manual)
    full_manual_eval: np.ndarray | None = None
    if fold.wide_keep_mask is not None and "manual" in bf.blocks:
        full_manual_eval = bf.blocks["manual"]
        sel_m = np.ascontiguousarray(full_manual_eval[:, fold.wide_keep_mask], dtype=np.float64)
        nb = dict(bf.blocks)
        nn = dict(bf.feature_names)
        nb["manual"] = sel_m
        nn["manual"] = list(fold.wide_feature_names)
        bf = EvalBlockBundle(nb, nn, bf.block_order)

    # 2. Fold Encounters (matches unified_v3._with_encounters)
    if fold.encounter_map is not None and fold.encounter_map.names and histories_eval is not None:
        enc_m = fold.encounter_map.transform(histories_eval)
        if enc_m.shape[1] > 0:
            nb = dict(bf.blocks)
            nn = dict(bf.feature_names)
            nb["encounter"] = np.ascontiguousarray(enc_m, dtype=np.float64)
            nn["encounter"] = list(fold.encounter_map.names)
            order = tuple(sorted(nb, key=lambda k: _BLOCK_PRIORITY.get(k, 50)))
            bf = EvalBlockBundle(nb, nn, order)

    # 3. Fold Modality Presence (matches unified_v3._with_modality_presence)
    if fold.modality_presence_map is not None and fold.modality_presence_map.names and (not fold.exclude_cadence):
        q_pres = _summarize_split(X_manual_eval, histories_eval, n_rows)
        mp_view = ModalityPresenceView.transform(fold.modality_presence_map, q_pres)
        if mp_view.values.shape[1] > 0:
            nb = dict(bf.blocks)
            nn = dict(bf.feature_names)
            nb["modality_presence"] = np.ascontiguousarray(mp_view.values, dtype=np.float64)
            nn["modality_presence"] = list(mp_view.names)
            order = tuple(sorted(nb, key=lambda k: _BLOCK_PRIORITY.get(k, 50)))
            bf = EvalBlockBundle(nb, nn, order)

    # 4. Fold NumKM (matches unified_v3._attach_single_num_km_block)
    if fold.num_km_spec is not None and fold.num_km_spec.active and q_mentions is not None:
        Z_nk, val_nms, cad_nk, cad_nms = fold.num_km_spec.transform(q_mentions, n_rows)
        has_val = Z_nk.shape[1] > 0
        has_cad = bool(fold.num_km_spec.include_cadence) and (not fold.exclude_cadence) and cad_nk.shape[1] > 0
        if has_val or has_cad:
            nb = dict(bf.blocks)
            nn = {k: list(v) for k, v in bf.feature_names.items()}
            order_list = list(bf.block_order)
            if has_val:
                nb["text_num_neural"] = np.ascontiguousarray(np.where(np.isfinite(Z_nk), Z_nk, 0.0), dtype=np.float64)
                nn["text_num_neural"] = list(val_nms)
                if "text_num_neural" not in order_list:
                    order_list.append("text_num_neural")
            if has_cad:
                cad_clean = np.ascontiguousarray(np.where(np.isfinite(cad_nk), cad_nk, 0.0), dtype=np.float64)
                if "cadence" in nb and nb["cadence"].shape[1] > 0:
                    nb["cadence"] = np.ascontiguousarray(np.hstack([nb["cadence"], cad_clean]), dtype=np.float64)
                    nn["cadence"] = list(nn.get("cadence", [])) + list(cad_nms)
                else:
                    nb["cadence"] = cad_clean
                    nn["cadence"] = list(cad_nms)
                    if "cadence" not in order_list:
                        order_list.append("cadence")
            sorted_order = tuple(
                sorted(
                    [k for k in order_list if k in nb and nb[k].shape[1] > 0],
                    key=lambda k: (_BLOCK_PRIORITY.get(k, 50), order_list.index(k)),
                )
            )
            if sorted_order:
                bf = EvalBlockBundle(nb, nn, sorted_order)

    return bf, full_manual_eval


def _eval_fold_predictions(
    fold: FittedFoldState,
    X_manual_eval: np.ndarray | None,
    histories_eval: Sequence[Any] | None,
    *,
    selected_alpha: float,
    need_alpha0: bool,
    abstained: bool,
    note_embedder: Any = None,
    q_mentions: Any = None,
    sent_split: Any = None,
    n_rows: int = 0,
) -> tuple[np.ndarray, dict[float, tuple[np.ndarray, np.ndarray]]]:
    """Evaluate one outer fold on query cohort, returning (e_q_k, {alpha: (mu0_k, mu1_k)})."""
    bf, full_manual_eval = _eval_fold_features(
        fold,
        X_manual_eval,
        histories_eval,
        note_embedder=note_embedder,
        q_mentions=q_mentions,
        n_rows=n_rows,
    )
    assert fold.prop_stack is not None
    e_k = _eval_stack_spec(fold.prop_stack, bf, sent_split=sent_split)
    if abstained:
        return e_k, {}

    # Arm outcome predictions (receive fold-local (X, A)-only r10_prop_xmodal if present)
    bf_out = bf
    if fold.prop_xmodal_spec is not None and fold.prop_xmodal_spec.hit_specs:
        z_px, _ = fold.prop_xmodal_spec.transform_bundle(bf, sent_split=sent_split)
        if z_px.shape[1] > 0:
            bf_out = bf.with_extra_block(
                "r10_prop_xmodal",
                np.ascontiguousarray(np.where(np.isfinite(z_px), z_px, 0.0), dtype=np.float64),
                [f"r10_pxb__{j:02d}" for j in range(z_px.shape[1])],
            )
    if fold.is_rmst:
        assert fold.rmst_arm0 is not None and fold.rmst_arm1 is not None
        mu0_s = fold.rmst_arm0.predict_mu(bf_out, sent_split=sent_split)
        mu1_s = fold.rmst_arm1.predict_mu(bf_out, sent_split=sent_split)
    else:
        assert fold.arm0_stack is not None and fold.arm1_stack is not None
        # Pooled S-learner predictions (shared across arm0 & arm1)
        bf_pool = bf_out
        if fold.pooled_s_sent_set_spec is not None and (fold.arm0_pool_models or fold.arm1_pool_models):
            z_pss, nms_pss = fold.pooled_s_sent_set_spec.transform(sent_split, n_rows)
            if z_pss.shape[1] > 0:
                bf_pool = bf_pool.with_extra_block("text_embed_set", z_pss, nms_pss)
        pool0_preds = {
            nm: m.predict_arm(bf_pool, 0, sent_split=sent_split) * fold.arm0_stack.sc_m + fold.arm0_stack.loc_m
            for nm, m in fold.arm0_pool_models.items()
        }
        pool1_preds = {
            nm: m.predict_arm(bf_pool, 1, sent_split=sent_split) * fold.arm1_stack.sc_m + fold.arm1_stack.loc_m
            for nm, m in fold.arm1_pool_models.items()
        }
        mu0_s = _eval_stack_spec(fold.arm0_stack, bf_out, sent_split=sent_split, extra_preds=pool0_preds, apply_scale_loc=True)
        mu1_s = _eval_stack_spec(fold.arm1_stack, bf_out, sent_split=sent_split, extra_preds=pool1_preds, apply_scale_loc=True)

    if fold.arm0_cal is not None:
        mu0_s = fold.arm0_cal.apply(mu0_s)
    if fold.arm1_cal is not None:
        mu1_s = fold.arm1_cal.apply(mu1_s)
    if fold.use_fixed_midpoint_v33 and (not fold.is_binary) and (not fold.is_rmst):
        mu0_s = (mu0_s - fold.y_loc_k) / fold.y_scale_k
        mu1_s = (mu1_s - fold.y_loc_k) / fold.y_scale_k

    # CATE delta (only if selected_alpha > 0 and fold has het dir)
    if selected_alpha > 0.0 and fold.has_het_dir and fold.cate_stack is not None:
        t_plug = mu1_s - mu0_s
        extra_c = {"t_plug_stack": t_plug}
        d_raw = _eval_stack_spec(
            fold.cate_stack,
            bf,
            sent_split=sent_split,
            extra_preds=extra_c,
            e_eval=e_k,
            mu0_eval=mu0_s,
            mu1_eval=mu1_s,
            X_manual_raw=full_manual_eval,
        )
        delta_s = float(fold.gamma_eb_in) * d_raw
    else:
        delta_s = np.zeros(n_rows, dtype=np.float64)

    # Stage 6 Midpoint
    arm_mid = 0.5 * (mu0_s + mu1_s)
    if fold.use_binary_arm_mid_direct:
        b0_q = np.clip(arm_mid, 1e-4, 1.0 - 1e-4)
    elif fold.mid_const_stack is not None:
        b0_q = _eval_stack_spec(
            fold.mid_const_stack,
            bf,
            sent_split=sent_split,
            extra_preds={"b_arm_mid": arm_mid},
            apply_scale_loc=True,
        )
        if fold.mid_const_recal is not None:
            b0_q = fold.mid_const_recal.apply(b0_q)
        if fold.is_binary or fold.is_rmst:
            b0_q = np.clip(b0_q, 1e-4, 1.0 - 1e-4)
    else:
        b0_q = arm_mid

    if fold.mid_const_post_cal is not None:
        bc0_q = fold.mid_const_post_cal.apply(b0_q)
    else:
        bc0_q = b0_q

    alphas_needed: list[float] = []
    if need_alpha0 or selected_alpha <= 0.0:
        alphas_needed.append(0.0)
    if selected_alpha > 0.0 and selected_alpha not in alphas_needed:
        alphas_needed.append(float(selected_alpha))

    b1_q: np.ndarray | None = None
    if (not fold.use_fixed_midpoint_v33) and selected_alpha > 0.0:
        if fold.has_het_dir and fold.mid_het_stack is not None:
            b1_q = _eval_stack_spec(
                fold.mid_het_stack,
                bf,
                sent_split=sent_split,
                extra_preds={"b_arm_mid": arm_mid},
                apply_scale_loc=True,
            )
            if fold.mid_het_recal is not None:
                b1_q = fold.mid_het_recal.apply(b1_q)
            if fold.is_binary or fold.is_rmst:
                b1_q = np.clip(b1_q, 1e-4, 1.0 - 1e-4)
        else:
            b1_q = b0_q

    deployed: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    tau_const = np.full(n_rows, float(fold.ate_in), dtype=np.float64)
    for alpha in alphas_needed:
        proj = fold.stage6_projections[alpha]
        if alpha <= 0.0 or not fold.has_het_dir:
            b_use = bc0_q
            tau_use = tau_const
        elif fold.use_fixed_midpoint_v33:
            b_use = bc0_q
            if fold.use_residual_midpoint and (not fold.is_rmst) and proj.residual_mid_center is not None:
                b_use = bc0_q + (0.5 - e_k) * alpha * (delta_s - float(proj.residual_mid_center))
            tau_use = fold.ate_in + alpha * delta_s
        else:
            assert b1_q is not None
            w_b = min(1.0, float(alpha))
            b_use = (1.0 - w_b) * b0_q + w_b * b1_q
            tau_use = fold.ate_in + alpha * delta_s

        if proj.pre_bin_recal is not None:
            b_use = proj.pre_bin_recal.apply(b_use)
        u0_k = b_use - 0.5 * tau_use
        u1_k = b_use + 0.5 * tau_use
        m0_k, m1_k, _ = proj.apply(u0_k, u1_k)
        deployed[alpha] = (
            m0_k * fold.y_scale_k + fold.y_loc_k,
            m1_k * fold.y_scale_k + fold.y_loc_k,
        )
    return e_k, deployed


def _preprocess_query_cohort(
    state: FittedCohortState,
    query: QueryCohort,
) -> tuple[np.ndarray | None, tuple[Any, ...] | None]:
    """Apply exact same context-only cadence stripping + SI unit canonicalization to query."""
    X_m = None if query.X_manual is None else np.asarray(query.X_manual, dtype=np.float64).copy()
    hists = None if query.histories is None else tuple(query.histories)
    if state.exclude_cadence and hists is not None:
        from .unified_v3 import _strip_cadence_from_histories

        hists = _strip_cadence_from_histories(
            hists, strip_embedded_headers=bool(state.v34_hardened)
        )
    if state.use_neural_numeric and hists is not None:
        from .neural_numeric import canonicalize_note_units_text
        from .schema import PatientHistory, PatientNote

        r10_comp_units = bool(
            state.estimator_config.get("use_r10_scale_aware_numkm", False)
            or state.estimator_config.get("use_r11_hier_numkm", False)
        )
        canon_h: list[Any] = []
        for h in hists:
            notes = getattr(h, "notes", None)
            if notes is not None:
                new_notes = tuple(
                    PatientNote(
                        day=float(nt.day),
                        note_type=str(nt.note_type),
                        text=canonicalize_note_units_text(
                            str(nt.text),
                            extended_units=state.r9_num_syntax,
                            allow_kv_ratios=state.r9_num_syntax,
                            compositional_units=r10_comp_units,
                        ),
                    )
                    for nt in notes
                )
            else:
                new_notes = None
            canon_h.append(
                PatientHistory(
                    labs=getattr(h, "labs", None),
                    vitals=getattr(h, "vitals", None),
                    notes=new_notes,
                    pros=getattr(h, "pros", None),
                    encounters=getattr(h, "encounters", None),
                )
            )
        hists = tuple(canon_h)
    return X_m, hists


def predict_from_fitted_state(
    state: FittedCohortState,
    query: QueryCohort,
    *,
    prespecified_strata: np.ndarray | None = None,
    note_embedder: Any = None,
    numeric_embedder: Any = None,
) -> CausalPrediction:
    """Evaluate a fitted pipeline state on a validated QueryCohort (n_new >= 1)."""
    query.validate()
    n_new = query.n_new

    # Fail-closed schema compatibility checks
    if state.has_manual:
        if query.X_manual is None:
            raise ValueError(f"Model was fitted with X_manual (d={state.d_manual}), but query.X_manual is None")
        if int(query.X_manual.shape[1]) != int(state.d_manual):
            raise ValueError(
                f"Query X_manual has {query.X_manual.shape[1]} columns, expected {state.d_manual}"
            )
        if np.isinf(query.X_manual).any():
            raise ValueError("Infinite manual measurement in query X_manual")
    if state.has_histories and query.histories is None:
        raise ValueError("Model was fitted with patient histories, but query.histories is None")

    ps_eval = prespecified_strata if prespecified_strata is not None else query.prespecified_strata
    if ps_eval is not None:
        ps_arr = np.asarray(ps_eval).reshape(-1)
        if ps_arr.size != n_new:
            raise ValueError(f"prespecified_strata length {ps_arr.size} != query n_new {n_new}")
        ps_eval = ps_arr

    # Preprocess query cohort (cadence strip + unit canonicalization)
    X_m_eval, hists_eval = _preprocess_query_cohort(state, query)

    # Encode query numeric mentions and sentence sets once (row-independently) if needed
    q_mentions = None
    if state.use_neural_numeric and hists_eval is not None and (
        any(f.num_km_spec is not None and f.num_km_spec.active for f in state.folds)
        or state.rmst_followup_spec.uses_neural_numeric()
    ):
        if numeric_embedder is None:
            raise RuntimeError("Fitted model uses neural numeric mentions, but no numeric_embedder is loaded")
        q_mentions = numeric_embedder.encode_histories_split(hists_eval)

    def _stack_needs_sent(st: CandidateStackSpec | None) -> bool:
        if st is None:
            return False
        if st.sent_set_spec is not None or st.mkl_spec is not None:
            return True
        if st.xmodal_spec is not None and st.xmodal_spec.sent_pool_spec is not None:
            return True
        return False

    def _rmst_needs_sent(rm: Any) -> bool:
        if rm is None:
            return False
        if getattr(rm, "sent_set_spec", None) is not None:
            return True
        xm = getattr(rm, "xmodal_spec", None)
        if xm is not None and getattr(xm, "sent_pool_spec", None) is not None:
            return True
        pev = getattr(rm, "pooled_ev", None)
        pxm = getattr(pev, "xmodal_spec", None) if pev is not None else None
        if pxm is not None and getattr(pxm, "sent_pool_spec", None) is not None:
            return True
        return False

    sent_split = None
    need_sent = any(
        _stack_needs_sent(f.prop_stack)
        or _stack_needs_sent(f.arm0_stack)
        or _stack_needs_sent(f.arm1_stack)
        or _stack_needs_sent(f.cate_stack)
        or _stack_needs_sent(f.mid_const_stack)
        or _stack_needs_sent(f.mid_het_stack)
        or _rmst_needs_sent(f.rmst_arm0)
        or _rmst_needs_sent(f.rmst_arm1)
        or (f.prop_xmodal_spec is not None and f.prop_xmodal_spec.sent_pool_spec is not None)
        or (f.pooled_s_sent_set_spec is not None)
        or bool(f.arm0_pool_models)
        or bool(f.arm1_pool_models)
        for f in state.folds
    )
    if need_sent and hists_eval is not None and note_embedder is not None:
        from .round3_components import encode_sentence_set_split

        sent_split = encode_sentence_set_split(
            hists_eval, note_embedder, use_copy_forward_dedup=state.use_copy_forward_dedup
        )

    # Evaluate outer folds
    K = len(state.folds)
    need_alpha0 = bool(
        (not state.abstained)
        and (state.selected_alpha <= 0.0 or state.gamma_bag_deploy > 1.0 + 1e-9)
    )
    if K == 0:
        # Pre-fit or RMST-followup abstention path
        e_eval = np.full(n_new, float(state.pi_hat_const), dtype=np.float64)
        withheld_k0 = bool(state.v35_enhanced or math.isnan(state.ate))
        if withheld_k0:
            mu0_out = np.full(n_new, np.nan, dtype=np.float64)
            mu1_out = np.full(n_new, np.nan, dtype=np.float64)
            cate_out = np.full(n_new, np.nan, dtype=np.float64)
        else:
            mu0_out = np.full(n_new, float(state.psi0), dtype=np.float64)
            mu1_out = np.full(n_new, float(state.psi1), dtype=np.float64)
            cate_out = np.full(n_new, float(state.ate), dtype=np.float64)
        fold_disp = 0.0
        final_shift = 0.0
    else:
        e_kf = np.zeros((K, n_new), dtype=np.float64)
        u0_sel_kf = np.zeros((K, n_new), dtype=np.float64)
        u1_sel_kf = np.zeros((K, n_new), dtype=np.float64)
        u0_0_kf = np.zeros((K, n_new), dtype=np.float64)
        u1_0_kf = np.zeros((K, n_new), dtype=np.float64)
        for k_i, fold in enumerate(state.folds):
            e_k, dep_k = _eval_fold_predictions(
                fold,
                X_m_eval,
                hists_eval,
                selected_alpha=state.selected_alpha,
                need_alpha0=need_alpha0,
                abstained=state.abstained,
                note_embedder=note_embedder,
                q_mentions=q_mentions,
                sent_split=sent_split,
                n_rows=n_new,
            )
            e_kf[k_i] = e_k
            if not state.abstained:
                u0_sel_kf[k_i], u1_sel_kf[k_i] = dep_k[state.selected_alpha]
                if need_alpha0:
                    u0_0_kf[k_i], u1_0_kf[k_i] = dep_k[0.0]

        e_eval = np.clip(np.mean(e_kf, axis=0), state.eta_clip_eff, 1.0 - state.eta_clip_eff)
        if state.abstained:
            mu0_out = np.full(n_new, np.nan, dtype=np.float64)
            mu1_out = np.full(n_new, np.nan, dtype=np.float64)
            cate_out = np.full(n_new, np.nan, dtype=np.float64)
            fold_disp = 0.0
            final_shift = 0.0
        else:
            use_lo_pool = bool(
                state.outcome_type == "binary"
                and bool(state.estimator_config.get("use_r10_bin_logodds_cal", False))
            )
            if use_lo_pool:
                u0_sel = expit(np.mean(logit(np.clip(u0_sel_kf, 1e-4, 1.0 - 1e-4)), axis=0))
                u1_sel = expit(np.mean(logit(np.clip(u1_sel_kf, 1e-4, 1.0 - 1e-4)), axis=0))
            else:
                u0_sel = np.mean(u0_sel_kf, axis=0)
                u1_sel = np.mean(u1_sel_kf, axis=0)
            if state.gamma_bag_deploy > 1.0 + 1e-9:
                if use_lo_pool:
                    u0_0 = expit(np.mean(logit(np.clip(u0_0_kf, 1e-4, 1.0 - 1e-4)), axis=0))
                    u1_0 = expit(np.mean(logit(np.clip(u1_0_kf, 1e-4, 1.0 - 1e-4)), axis=0))
                else:
                    u0_0 = np.mean(u0_0_kf, axis=0)
                    u1_0 = np.mean(u1_0_kf, axis=0)
                u0_sel = u0_0 + state.gamma_bag_deploy * (u0_sel - u0_0)
                u1_sel = u1_0 + state.gamma_bag_deploy * (u1_sel - u1_0)
            assert state.stage4_projection is not None
            if state.stage4_projection.pre_bin_recal is not None:
                if state.selected_alpha <= 0.0:
                    b_sel_cal = state.stage4_projection.pre_bin_recal.apply(0.5 * (u0_sel + u1_sel))
                    u0_sel = b_sel_cal
                    u1_sel = b_sel_cal
                else:
                    u0_sel = state.stage4_projection.pre_bin_recal.apply(u0_sel)
                    cal1_s4 = (
                        state.stage4_projection.pre_bin_recal_arm1
                        if state.stage4_projection.pre_bin_recal_arm1 is not None
                        else state.stage4_projection.pre_bin_recal
                    )
                    u1_sel = cal1_s4.apply(u1_sel)
            mu0_p, mu1_p, tau_p = state.stage4_projection.apply(u0_sel, u1_sel)
            fold_disp = float(
                max(
                    float(np.mean(np.std(u0_sel_kf, axis=0))) if u0_sel_kf.size > 0 else 0.0,
                    float(np.mean(np.std(u1_sel_kf, axis=0))) if u1_sel_kf.size > 0 else 0.0,
                )
            )
            final_shift = float(
                max(
                    float(np.max(np.abs(mu0_p - u0_sel))),
                    float(np.max(np.abs(mu1_p - u1_sel))),
                )
            )
            mu0_out = mu0_p * state.out_scale
            mu1_out = mu1_p * state.out_scale
            if state.use_feasibility_gates and state.selected_alpha <= 0.0:
                cate_out = np.full(n_new, float(state.ate), dtype=np.float64)
            else:
                cate_out = tau_p * state.out_scale

    # Assemble extra dict (deep copy safe top-level + recompute ALL query-indexed diagnostics/masks)
    extra = _shallow_copy_extra(state.base_extra_template)

    # Query positivity mask
    q_pos_sup, pair_warn = state.positivity_spec.evaluate(
        e_eval, X_m_eval, hists_eval, prespecified_strata=ps_eval, n_rows=n_new
    )
    if state.positivity_spec.active:
        n_q_unsup = int(np.sum(~q_pos_sup))
        q_unsup_share = float(n_q_unsup) / float(n_new)
        extra["query_positivity_supported"] = q_pos_sup.tolist()
        extra["n_unsupported_queries"] = n_q_unsup
        extra["unsupported_query_share"] = q_unsup_share
        extra["query_empty_pair_warning"] = pair_warn.tolist()
        if isinstance(extra.get("identification_bounds"), dict):
            ib_c = dict(extra["identification_bounds"])
            ib_c["n_unsupported_queries"] = n_q_unsup
            ib_c["unsupported_query_share"] = q_unsup_share
            extra["identification_bounds"] = ib_c
    elif state.use_feasibility_gates:
        extra["query_positivity_supported"] = None

    # RMST followup query mask
    fu_unsup = state.rmst_followup_spec.evaluate_unsupported_mask(
        X_m_eval, ps_eval, n_new, histories_eval=hists_eval, q_mentions=q_mentions
    )
    if state.rmst_followup_spec.active:
        n_fu_u = int(np.sum(fu_unsup))
        fu_share = float(n_fu_u) / float(n_new)
        extra["followup_unsupported_query_mask"] = fu_unsup.tolist()
        extra["n_followup_unsupported_queries"] = n_fu_u
        extra["followup_unsupported_query_share"] = fu_share
        if isinstance(extra.get("conditional_support_diag"), dict):
            csd = dict(extra["conditional_support_diag"])
            csd["n_followup_unsupported_queries"] = n_fu_u
            csd["followup_unsupported_query_share"] = fu_share
            extra["conditional_support_diag"] = csd
    elif state.use_feasibility_gates:
        extra["followup_unsupported_query_mask"] = None

    # Structural support mask (query_structural_supported)
    if state.use_feasibility_gates:
        if state.abstained:
            if state.positivity_spec.force_regime_a or state.rmst_followup_spec.marginal_failed:
                extra["query_structural_supported"] = [False] * n_new
            elif K == 0:
                if state.rmst_followup_spec.active:
                    extra["query_structural_supported"] = (~fu_unsup).tolist()
                else:
                    extra["query_structural_supported"] = [False] * n_new
            else:
                extra["query_structural_supported"] = (q_pos_sup & (~fu_unsup)).tolist()
        else:
            extra["query_structural_supported"] = (q_pos_sup & (~fu_unsup)).tolist()

    # Modality capture-state shift mask
    if state.capture_shift_spec.active:
        cap_diag = state.capture_shift_spec.evaluate(X_m_eval, hists_eval, n_new)
        extra["capture_state_shift"] = cap_diag
        extra["unseen_modality_capture_query_mask"] = cap_diag["unseen_modality_capture_query_mask"]
    elif state.use_feasibility_gates:
        extra["capture_state_shift"] = {
            "per_stream": {
                s: {"ctx_rate": 0.0, "q_rate": 0.0, "abs_shift": 0.0, "unseen_q_count": 0}
                for s in ("manual", "notes", "encounters", "labs", "vitals", "pros")
            },
            "unseen_modality_capture_query_mask": [False] * n_new,
            "unseen_joint_pattern_query_mask": [False] * n_new,
            "any_unseen_query_capture_state": False,
            "cohort_shift_warning": False,
        }

    # Encounter feed mask
    if state.v35_enhanced and state.encounter_feed_spec.encounter_mode != "off":
        extra["unseen_encounter_feed_query_mask"] = state.encounter_feed_spec.evaluate_unseen_mask(
            hists_eval, n_new
        )

    # Refresh query-dependent arm_calibration scalars if present
    if isinstance(extra.get("arm_calibration"), dict) and not state.abstained:
        ac = dict(extra["arm_calibration"])
        ac["stage_b_fold_dispersion"] = fold_disp
        ac["stage_b_final_targeting_shift"] = final_shift
        extra["arm_calibration"] = ac

    if not state.abstained and "cate_nonflat_after_proj" in extra:
        extra["cate_nonflat_after_proj"] = bool(float(np.std(cate_out)) > 1e-8)

    pred = CausalPrediction(
        mu0=np.ascontiguousarray(mu0_out, dtype=np.float64),
        mu1=np.ascontiguousarray(mu1_out, dtype=np.float64),
        cate=np.ascontiguousarray(cate_out, dtype=np.float64),
        ate=float(state.ate),
        ate_se=float(state.ate_se),
        ate_ci_low=float(state.ate_ci_low),
        ate_ci_high=float(state.ate_ci_high),
        propensity_q=np.ascontiguousarray(e_eval, dtype=np.float64),
        extra=extra,
    )
    pred.validate(
        n_q=n_new,
        outcome_type=state.outcome_type,
        horizon=state.rmst_horizon,
        allow_saved_model_summary=bool(state.is_loaded_from_disk),
    )
    return pred


def _shallow_copy_extra(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _shallow_copy_extra(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_shallow_copy_extra(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_shallow_copy_extra(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj.copy()
    return obj


__all__ = [
    "Additive1DGridSpec",
    "Additive1DRKHSPredictor",
    "BinnedRMSTArmPredictor",
    "BlockLinearPredictor",
    "BreslowCoefSpec",
    "CalibratorSpec",
    "CandidateStackSpec",
    "CanonicalAdapterSpec",
    "CaptureShiftSpec",
    "ConstPredictor",
    "CoxInterSpec",
    "CrossModalBilinearSpec",
    "DinaLogitPredictor",
    "DirectSupportColMapSpec",
    "EmptyPairRuleSpec",
    "EncounterFeedSpec",
    "EvalBlockBundle",
    "ExactLGBHazardSpec",
    "ExactRMSTArmPredictor",
    "FittedCohortState",
    "FittedFoldState",
    "FittedNumKMSpec",
    "FittedSentenceSetSpec",
    "FoldScalerSpec",
    "HuberRLearnerPredictor",
    "KernelBlockPredictor",
    "LinearPredictor",
    "MKLGramProjSpec",
    "MKLSentenceKernelSpec",
    "MKLStructKernelSpec",
    "MKLTransformSpec",
    "MeanRecenterHuberPredictor",
    "NeuralEncoderProvenance",
    "NystromKernelMapSpec",
    "OOFPosTreeRuleSpec",
    "PackedGRFForest",
    "PairSplinePredictorV2",
    "PooledRMSTEvSpec",
    "PooledSBlockPredictor",
    "PooledSMKLPredictor",
    "PooledSWrapperPredictor",
    "ProjectionParams",
    "PureCausalForestPredictor",
    "PureLGBMPredictor",
    "PureResMLPPredictor",
    "PureTreeForestPredictor",
    "QueryPositivitySpec",
    "RMSTFollowupQuerySpec",
    "SentenceSetAxisSpec",
    "Spline1DRBFSpec",
    "XLearnerPredictor",
    "fit_projection_params",
    "predict_from_fitted_state",
]
