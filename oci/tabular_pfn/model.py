"""High-dimensional Sparse Tabular CausalPFN (``SparseTabularCausalPFN``).

Study inputs can contain thousands of candidate features and patients.
The mixed preset estimates arm risks, continuous means or restricted mean
survival time as a fraction of the chosen horizon. Its architecture includes
  1. Strictly context-only standardization & O(N * P) observational per-column
     sufficient statistics (separating confounders, prognostics, modifiers,
     pure instruments, and collinear duplicates).
  2. O(P) DeepSets column role encoder & screener (with auxiliary 6-class role
     supervision during synthetic pretraining and interpretable role posteriors
     at inference time).
  3. Round-1 top-K_nuis correlation-biased column self-attention -> soft ARD
     spike-and-slab gates -> closed-form differentiable LOO-CV Ridge nuisances
     (e_loo, m_loo) with instrument suppression.
  4. Round-2 ALL-P adjusted Robinson interaction scan -> promotes subtle effect
     modifiers masked by strong confounders -> top-K_cate correlation-biased
     attention -> closed-form differentiable ARD LOO-CV Robinson R-learner.
  5. Residual two-way study layers over gated slots and arm-specific
     distribution heads, with separate context encoding for censoring.
"""

from dataclasses import dataclass, replace
import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from oci.longitudinal.model import ArmScale, RidgeFit, _predict_ridge, _sinh_grid

from .outcomes import (
    OUTCOME_TYPES,
    breslow_cumulative_hazard,
    cox_working_weights,
    nelson_aalen_cumulative_hazard,
    normalize_outcome_type,
    normalize_role_hints_tensor,
    outcome_type_id,
    rmst_conditional_working_time,
    rmst_support_summary,
    rmst_working_time,
    validate_context_outcome,
)
from .prior import ROLE_NAMES
from .ridge import retained_penalties

CHECKPOINT_FORMAT_VERSION = 1
CATE_LOSS_TYPES = ("mse", "rmse_mse", "huber_mse")
ZERO_INIT_TABULAR_PREFIXES: tuple[str, ...] = (
    "outcome_type_embed.",
    "col_outcome_type_embed.",
    "survival_token_proj.",
    "rmst_token_proj.",
    "rmst_cal_proj.",
    "hint_col_proj.",
    "hint_col2_proj.",
    "hint_gate_bias.",
)
COL_STAT_DIM = 24
COL_STAT_DIM_V3 = 32
ROB_STAT_DIM = 6
ROB_STAT_DIM_V3 = 12
ROB_STAT_DIM_V4 = 16
ROB_STAT_DIM_V5 = 20
NUIS_PAIR_STAT_DIM = 6
CATE_PAIR_STAT_DIM = 4
NUM_ROLES = len(ROLE_NAMES)


LOO_MODES = ("clamp_legacy", "exact")
ATTENTION_PRECISIONS = ("auto", "fp32", "fp32_eval")
ATTENTION_PRECISION_HELP = (
    "Study attention arithmetic. 'auto' uses BF16 on supported CUDA devices. "
    "'fp32' keeps the study layers in FP32. 'fp32_eval' uses auto during training "
    "and FP32 for evaluation and prediction."
)
RIDGE_PRECISIONS = ("original", "mixed")
RIDGE_PRECISION_HELP = (
    "Ridge arithmetic for exact leave-one-out. 'mixed' uses guarded IEEE float32 "
    "products and float64 factorizations. It can change predictions."
)
#: Checkpoint format of a model with any pre-registered numerical fix switched on.
FIXED_FORMAT_VERSION = 2


def checkpoint_format_version(cfg: "TabularModelConfig") -> int:
    """1 for legacy numerics (format 1 behaviour); 2 when ``loo_mode``, ``zero_x2_binary``,
    ``small_p_fixes``, multi-outcome, or role-hint options differ from the legacy defaults."""

    legacy = (
        cfg.loo_mode == "clamp_legacy"
        and not cfg.rare_rate_anchors
        and not cfg.zero_x2_binary
        and not cfg.small_p_fixes
        and not cfg.enable_multi_outcome
        and not cfg.enable_role_hints
        and not cfg.cate_loss_normalize
        and cfg.cate_loss_type == "mse"
        and cfg.ard_cate_loss_weight == 0.0
    )
    return CHECKPOINT_FORMAT_VERSION if legacy else FIXED_FORMAT_VERSION


@dataclass(frozen=True)
class TabularModelConfig:
    col_dim: int = 128
    study_width: int = 128
    study_layers: int = 2
    col_attn_layers: int = 2
    heads: int = 4
    bins: int = 129
    top_k_nuis: int = 64
    top_k_cate: int = 48
    attn_slots: int = 16
    ridge_grid_size: int = 7
    cate_loss_weight: float = 2.0
    propensity_loss_weight: float = 0.5
    role_loss_weight: float = 0.3
    decouple_rlearner_propensity: bool = False
    use_v3_solver_basis: bool = False
    use_v4_interactions: bool = False
    pair_top_k: int = 16
    use_v5_epistasis: bool = False
    epi_pair_k: int = 32
    # Pre-registered fixes (format 2). The defaults reproduce the legacy (format 1) model.
    loo_mode: str = "clamp_legacy"  # "clamp_legacy" | "exact"
    loo_max_leverage: float = 0.98  # used by loo_mode="exact"
    zero_x2_binary: bool = False
    # Small-P fixes (format 2; off reproduces the legacy model bit for bit):
    #   * ``mean_top3_corr`` averages over min(3, P - 1) other columns (not the masked self-zero);
    #   * role calibration (Saerens EM) is skipped when P < ``small_p_em_min_features``;
    #   * a column constant when observed but sometimes missing keeps its missingness channel
    #     ``M_c`` and its presence statistics (it is screened, gated, and attended like any column);
    #   * the saturating channel ``X_sat`` is zeroed on two-valued columns (a duplicate of X there).
    small_p_fixes: bool = False
    small_p_em_min_features: int = 8
    # Multi-outcome (binary / continuous / Cox survival), user role hints, & balanced CATE loss.
    # All default to off/legacy so archived binary checkpoints load with strict=True unchanged.
    enable_multi_outcome: bool = False
    enable_rmst: bool = False
    rare_rate_anchors: bool = False  # preserve historical checkpoint arithmetic
    rmst_full_support: bool = False  # preserve the grid of existing checkpoints
    enable_role_hints: bool = False
    cate_loss_normalize: bool = False
    cate_loss_type: str = "mse"  # "mse" | "rmse_mse" | "huber_mse"
    ard_cate_loss_weight: float = 0.0
    # Preserve the original arithmetic on existing checkpoints and resumes.
    ridge_precision: str = "original"
    attention_precision: str = "auto"

    def __post_init__(self):
        if self.rmst_full_support and not self.enable_rmst:
            raise ValueError("rmst_full_support requires enable_rmst=True")
        if self.enable_rmst and not self.enable_multi_outcome:
            raise ValueError("RMST requires multi-outcome conditioning")
        if (
            min(
                self.col_dim,
                self.study_width,
                self.heads,
                self.study_layers,
                self.col_attn_layers,
                self.top_k_nuis,
                self.top_k_cate,
                self.attn_slots,
            )
            < 1
            or self.pair_top_k < 2
            or self.epi_pair_k < 0
            or self.ridge_grid_size < 2
            or self.bins < 3
            or self.cate_loss_weight < 0
            or self.propensity_loss_weight < 0
            or self.role_loss_weight < 0
            or self.ard_cate_loss_weight < 0
        ):
            raise ValueError("Invalid tabular PFN model configuration")
        if self.col_dim % self.heads or self.study_width % self.heads:
            raise ValueError("col_dim and study_width must be divisible by heads")
        if self.use_v4_interactions and not self.use_v3_solver_basis:
            raise ValueError("use_v4_interactions requires use_v3_solver_basis=True")
        if self.use_v5_epistasis and not self.use_v4_interactions:
            raise ValueError("use_v5_epistasis requires use_v4_interactions=True")
        if self.loo_mode not in LOO_MODES:
            raise ValueError(f"loo_mode must be one of {LOO_MODES}")
        if self.attention_precision not in ATTENTION_PRECISIONS:
            raise ValueError(f"attention_precision must be one of {ATTENTION_PRECISIONS}")
        if self.ridge_precision not in RIDGE_PRECISIONS:
            raise ValueError(f"ridge_precision must be one of {RIDGE_PRECISIONS}")
        if self.ridge_precision == "mixed" and self.loo_mode != "exact":
            raise ValueError("Mixed ridge precision requires loo_mode='exact'")
        if not 0.0 < self.loo_max_leverage <= 1.0:
            raise ValueError("loo_max_leverage must be in (0, 1]")
        if self.small_p_em_min_features < 0:
            raise ValueError("small_p_em_min_features must be >= 0")
        if self.cate_loss_type not in CATE_LOSS_TYPES:
            raise ValueError(f"cate_loss_type must be one of {CATE_LOSS_TYPES}")


@dataclass
class TabularMemory:
    """Context-conditioned memory for zero-shot query scoring & role inspection."""

    col_mean: torch.Tensor  # (1, P)
    col_sd: torch.Tensor  # (1, P)
    x2_mean: torch.Tensor  # (1, P)
    x2_sd: torch.Tensor  # (1, P)
    valid_col: torch.Tensor  # (P,) bool
    col_embs: torch.Tensor  # (P, col_dim)
    role_logits: torch.Tensor  # (P, 6)
    nuis_screen_logits: torch.Tensor  # (P,)
    mod_screen_logits: torch.Tensor  # (P,)
    nuis_idx: torch.Tensor  # (K1,)
    cate_idx: torch.Tensor  # (K2,)
    attn_idx: torch.Tensor  # (K_attn,)
    g_e_lin: torch.Tensor  # (K1,)
    g_e_nl: torch.Tensor  # (K1,)
    g_er_lin: torch.Tensor  # (K1,) outcome-adaptive R-learner propensity gate
    g_er_nl: torch.Tensor  # (K1,)
    g_m_lin: torch.Tensor  # (K1,)
    g_m_nl: torch.Tensor  # (K1,)
    g_tau_lin: torch.Tensor  # (K2,)
    g_tau_nl: torch.Tensor  # (K2,)
    attn_gate_feats: torch.Tensor  # (K_attn, 3)
    propensity_fit: RidgeFit
    rlearner_prop_fit: RidgeFit
    outcome_fit: RidgeFit
    cate_fit: RidgeFit
    attn_memories: list
    n_ctx: int
    n_features: int
    # Optional v3 basis stats & gates (None for v1/v2 checkpoints)
    xsat_mean: torch.Tensor | None = None
    xsat_sd: torch.Tensor | None = None
    miss_mean: torch.Tensor | None = None
    miss_sd: torch.Tensor | None = None
    miss_weight: torch.Tensor | None = None
    g_e_sat: torch.Tensor | None = None
    g_e_miss: torch.Tensor | None = None
    g_er_sat: torch.Tensor | None = None
    g_er_miss: torch.Tensor | None = None
    g_m_sat: torch.Tensor | None = None
    g_m_miss: torch.Tensor | None = None
    g_tau_sat: torch.Tensor | None = None
    g_tau_miss: torch.Tensor | None = None
    # Optional v4 pairwise interaction basis stats & gates (None for v1/v2/v3 checkpoints)
    nuis_pair_a: torch.Tensor | None = None
    nuis_pair_b: torch.Tensor | None = None
    nuis_pair_mean: torch.Tensor | None = None
    nuis_pair_sd: torch.Tensor | None = None
    nuis_pair_weight: torch.Tensor | None = None
    nuis_pair_valid: torch.Tensor | None = None
    g_pe: torch.Tensor | None = None
    g_per: torch.Tensor | None = None
    g_pm: torch.Tensor | None = None
    cate_pair_a: torch.Tensor | None = None
    cate_pair_b: torch.Tensor | None = None
    cate_pair_mean: torch.Tensor | None = None
    cate_pair_sd: torch.Tensor | None = None
    cate_pair_weight: torch.Tensor | None = None
    cate_pair_valid: torch.Tensor | None = None
    g_ptau: torch.Tensor | None = None
    x2_valid: torch.Tensor | None = None  # (P,) bool; set when cfg.zero_x2_binary
    # Set when cfg.small_p_fixes: columns that take part in screening and whose M_c is kept
    # (value-valid or presence-only), and columns whose X_sat channel is kept (> 2 values).
    active_col: torch.Tensor | None = None  # (P,) bool
    xsat_valid: torch.Tensor | None = None  # (P,) bool

    # Inference only. Store the initial context on the host instead of every layer's
    # keys on the device. A query runs through the study layers alongside this context.
    host_context: tuple[torch.Tensor, int] | None = None
    # Multi-outcome & role-hint state
    outcome_type: str = "binary"
    cox_m_mean: torch.Tensor | None = None
    rmst_support: torch.Tensor | None = None
    role_hints: torch.Tensor | None = None
    last_ard_tau: torch.Tensor | None = None

    def max_gate(self, kind: str) -> torch.Tensor:
        if kind == "er":
            parts = [self.g_er_lin, self.g_er_nl, self.g_er_sat, self.g_er_miss]
        elif kind == "m":
            parts = [self.g_m_lin, self.g_m_nl, self.g_m_sat, self.g_m_miss]
        elif kind == "tau":
            parts = [self.g_tau_lin, self.g_tau_nl, self.g_tau_sat, self.g_tau_miss]
        elif kind == "e":
            parts = [self.g_e_lin, self.g_e_nl, self.g_e_sat, self.g_e_miss]
        else:
            raise ValueError(f"Unknown gate kind {kind!r}")
        valid = [t for t in parts if t is not None]
        return torch.stack(valid, dim=-1).max(dim=-1).values


@dataclass(frozen=True)
class _PatientGroups:
    """Distinct context patients in a resample, identified by original row index."""

    first: torch.Tensor
    inverse: torch.Tensor
    sqrt_count: torch.Tensor

    @classmethod
    def from_rows(cls, rows, n, device):
        ids = np.asarray(rows)
        if ids.shape != (n,) or ids.dtype.kind not in "iu" or (ids < 0).any():
            raise ValueError("Expected one nonnegative integer patient index per context row")
        _, first, inverse, counts = np.unique(
            ids, return_index=True, return_inverse=True, return_counts=True
        )
        if len(first) == n:
            return None
        return cls(
            torch.as_tensor(first, dtype=torch.long, device=device),
            torch.as_tensor(inverse, dtype=torch.long, device=device),
            torch.as_tensor(np.sqrt(counts), dtype=torch.float64, device=device),
        )


def _exact_loo_residuals(A_ctx, y_ctx, lambdas, intercept_reg):
    """Exact ridge LOO residuals and leverages in fp64, one row per penalty.

    With the diagonal penalty ``P`` (``lambda`` on every column, ``intercept_reg``
    on column 0) and ``A~ = A P^{-1/2}``, ``I - H = (A~ A~^T + I)^{-1}``, so the LOO
    residual is ``[(A~A~^T + I)^{-1} y]_i / [(A~A~^T + I)^{-1}]_ii`` (used when
    ``D >= N``); otherwise the primal form ``(y - y_hat) / (1 - h)`` with ``h``
    from the fp64 Cholesky factor, without clamping.
    """

    with torch.autocast(device_type=A_ctx.device.type, enabled=False):
        A = A_ctx.double()
        y = y_ctx.double()
        n, d = A.shape
        pen = lambdas.double()[:, None].expand(-1, d).clone()
        pen[:, 0] = intercept_reg
        if d >= n:
            A_t = A.unsqueeze(0) / pen.sqrt().unsqueeze(1)  # (K, N, D)
            eye = torch.eye(n, device=A.device, dtype=A.dtype)
            gram = A_t @ A_t.transpose(1, 2) + eye  # (K, N, N), eigenvalues >= 1
            chol = torch.linalg.cholesky(gram)
            inv = torch.cholesky_solve(eye.expand(len(lambdas), -1, -1), chol)  # (I - H)
            diag = torch.diagonal(inv, dim1=1, dim2=2)
            resid = (inv @ y.unsqueeze(-1)).squeeze(-1) / diag
            return resid, 1.0 - diag
        chol = torch.linalg.cholesky((A.T @ A).unsqueeze(0) + torch.diag_embed(pen))
        w = torch.cholesky_solve((A.T @ y).unsqueeze(0).expand(len(lambdas), -1).unsqueeze(-1), chol).squeeze(-1)
        V = torch.linalg.solve_triangular(chol, A.T.unsqueeze(0).expand(len(lambdas), -1, -1), upper=False)
        h = (V * V).sum(dim=1)
        resid = (y.unsqueeze(0) - (A @ w.T).T) / (1.0 - h)
        return resid, h


def _fit_ard_loo_cv_ridge(A_ctx, y_ctx, lambdas, cv_temp, *, intercept_reg=1e-4, loo_mode="clamp_legacy",
                          max_leverage=None, patient_groups: _PatientGroups | None = None,
                          ridge_precision="original"):
    """Differentiable closed-form batched LOO-CV Ridge via Cholesky with an fp64 retry.

    ``loo_mode="clamp_legacy"`` (format 1) computes the leverage in fp32 and
    clamps ``1 - h`` at 0.01, which understates LOO errors of weakly penalized
    fits when ``D`` approaches or exceeds ``N``. ``loo_mode="exact"`` excludes
    penalties whose largest leverage exceeds ``max_leverage``, keeping all
    if none qualifies. The original solver replays previous checkpoints.
    The mixed solver uses the same deletion and blend rules with guarded
    IEEE float32 products and shared primal factorizations.
    """
    mixed = ridge_precision == "mixed"
    if ridge_precision not in RIDGE_PRECISIONS or (mixed and loo_mode != "exact"):
        raise ValueError("Invalid ridge precision for this leave-one-out mode")
    # The rest of the PFN sees the expanded draw. Its means, attention and
    # risk sets therefore already include each original patient's frequency.
    # A row-wise deletion would leave identical copies inside the ridge fit.
    # Collapse *only* the linear solve to sqrt(m_i) times the design and
    # response. Its ordinary LOO now deletes the whole patient, its leverage
    # is m_i h_i, and each squared residual already has weight m_i.
    original_dtype = A_ctx.dtype
    n_rows = len(A_ctx)
    if patient_groups is not None:
        groups = patient_groups
        if len(groups.inverse) != n_rows:
            raise ValueError("Ridge patient groups do not match the resampled context")
        dtype = original_dtype if mixed else torch.float64
        root = groups.sqrt_count.to(dtype)
        A_ctx = A_ctx[groups.first].to(dtype) * root[:, None]
        y_ctx = y_ctx[groups.first].to(dtype) * root
        lambdas = lambdas.to(dtype)

    def result(fit, predictions):
        restored = predictions if patient_groups is None else (predictions / root)[groups.inverse]
        return RidgeFit(weights=fit.weights.to(original_dtype), chol=fit.chol.to(original_dtype),
                        alpha=fit.alpha.to(original_dtype)), restored.to(original_dtype)

    if mixed:
        from .ridge import factors

        chol, w, loo_resid, h64 = factors(A_ctx, y_ctx, lambdas, intercept_reg, max_leverage)
    else:
        # Original query solve for both checkpoint formats.
        d = A_ctx.shape[1]
        k = len(lambdas)
        G = A_ctx.T @ A_ctx  # (D, D)
        rhs = (A_ctx.T @ y_ctx).unsqueeze(0).expand(k, -1).unsqueeze(-1)  # (K, D, 1)

        eye = torch.eye(d, device=A_ctx.device, dtype=A_ctx.dtype)
        pen = lambdas[:, None, None] * eye[None]
        pen[:, 0, 0] = intercept_reg
        try:
            chol = torch.linalg.cholesky(G.unsqueeze(0) + pen)  # (K, D, D)
        except torch.linalg.LinAlgError:
            # Nearly dependent columns can lose a small positive penalty to fp32
            # roundoff. Rebuild the Gram matrix AND right-hand side from the design
            # in fp64, preserving the penalty grid, intercept and autograd graph.
            # A second failure or nonfinite input must still stop training.
            if A_ctx.dtype != torch.float32 or not all(
                bool(torch.isfinite(x).all()) for x in (A_ctx, y_ctx, lambdas)
            ):
                raise
            fit64, y_loo64 = _fit_ard_loo_cv_ridge(
                A_ctx.double(), y_ctx.double(), lambdas.double(), cv_temp,
                intercept_reg=intercept_reg, loo_mode=loo_mode, max_leverage=max_leverage,
            )
            return RidgeFit(weights=fit64.weights.float(), chol=fit64.chol.float(),
                            alpha=fit64.alpha.float()), y_loo64.float()
        w = torch.cholesky_solve(rhs, chol).squeeze(-1)  # (K, D)
        if loo_mode == "exact":
            resid64, h64 = _exact_loo_residuals(A_ctx, y_ctx, lambdas, intercept_reg)
            loo_resid = resid64.to(A_ctx.dtype)

    if loo_mode == "exact":
        loo_mse = loo_resid.square().sum(dim=1) / n_rows  # (K,)
        y_loo_k = y_ctx.unsqueeze(0) - loo_resid
        keep = retained_penalties(h64, max_leverage)
        kept = loo_mse.detach()[keep]
        scale = kept.std(unbiased=False).clamp_min(1e-5)
        logits = -cv_temp * (loo_mse - kept.min()) / scale
        alpha = F.softmax(torch.where(keep, logits, torch.full_like(logits, float("-inf"))), dim=0)
        w_blend = (alpha[:, None] * w).sum(dim=0)
        y_loo = (alpha[:, None] * y_loo_k).sum(dim=0)
        return result(RidgeFit(weights=w_blend, chol=chol, alpha=alpha), y_loo)
    V = torch.linalg.solve_triangular(
        chol, A_ctx.T.unsqueeze(0).expand(k, -1, -1), upper=False
    )  # (K, D, N)
    h = (V * V).sum(dim=1)  # (K, N)
    y_hat = (A_ctx @ w.T).T  # (K, N)
    denom = (1.0 - h).clamp_min(1e-2)
    loo_resid = (y_ctx.unsqueeze(0) - y_hat) / denom
    loo_mse = loo_resid.square().sum(dim=1) / n_rows  # (K,)
    y_loo_k = y_ctx.unsqueeze(0) - loo_resid

    scale = loo_mse.detach().std(unbiased=False).clamp_min(1e-5)
    alpha = F.softmax(-cv_temp * (loo_mse - loo_mse.min()) / scale, dim=0)
    w_blend = (alpha[:, None] * w).sum(dim=0)
    y_loo = (alpha[:, None] * y_loo_k).sum(dim=0)
    return result(RidgeFit(weights=w_blend, chol=chol, alpha=alpha), y_loo)


@torch.no_grad()
def _standardize_context(X_ctx: torch.Tensor, M_ctx: torch.Tensor | None = None):
    """Fit context-only column mean/std and return standardized (X_s, X2_s, M_s, mean, sd, valid)."""
    X_f = X_ctx.float()
    nan_mask = ~torch.isfinite(X_f)
    if M_ctx is None:
        M_s = nan_mask.float()
    else:
        M_s = torch.maximum(M_ctx.float(), nan_mask.float()).clamp(0.0, 1.0)
    obs = (~nan_mask).float()
    obs_cnt = obs.sum(dim=0, keepdim=True)  # (1, P)
    X_zero = torch.where(nan_mask, torch.zeros_like(X_f), X_f)
    col_mean = X_zero.sum(dim=0, keepdim=True) / obs_cnt.clamp_min(1.0)
    diff = torch.where(nan_mask, torch.zeros_like(X_f), X_f - col_mean)
    var = diff.square().sum(dim=0, keepdim=True) / obs_cnt.clamp_min(1.0)
    valid_col = (obs_cnt.squeeze(0) >= 2.0) & (var.squeeze(0) > 1e-10)
    col_sd = var.sqrt().clamp_min(1e-4)

    X_s = ((X_zero - col_mean) / col_sd) * obs
    X_s = X_s.clamp(-6.0, 6.0)
    X_s = X_s * valid_col.float().unsqueeze(0)

    # Centered nonlinear quadratic feature (zeroed on binary/constant columns where X^2 is collinear)
    X2_raw = (X_s * X_s - 1.0) * obs
    X2_mu = X2_raw.mean(dim=0, keepdim=True)
    X2_c = X2_raw - X2_mu
    X2_sd = X2_c.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
    X2_s = (X2_c / X2_sd).clamp(-6.0, 6.0) * valid_col.float().unsqueeze(0)
    return X_s, X2_s, M_s, col_mean, col_sd, X2_mu, X2_sd, valid_col


@torch.no_grad()
def _x2_valid_columns(X_ctx: torch.Tensor, valid_col: torch.Tensor) -> torch.Tensor:
    """Columns with more than two distinct observed context values (X^2 is affine in X otherwise)."""

    X_f = X_ctx.float()
    finite = torch.isfinite(X_f)
    inf = torch.full_like(X_f, float("inf"))
    col_min = torch.where(finite, X_f, inf).amin(dim=0)
    col_max = torch.where(finite, X_f, -inf).amax(dim=0)
    tol = 1e-6 * torch.maximum(col_min.abs(), col_max.abs()).nan_to_num(0.0, 0.0, 0.0).clamp_min(1.0)
    middle = finite & (X_f > (col_min + tol)) & (X_f < (col_max - tol))
    return valid_col & middle.any(dim=0)


@torch.no_grad()
def _apply_standardize(
    X: torch.Tensor,
    M: torch.Tensor | None,
    col_mean: torch.Tensor,
    col_sd: torch.Tensor,
    x2_mean: torch.Tensor,
    x2_sd: torch.Tensor,
    valid_col: torch.Tensor,
):
    X_f = X.float()
    nan_mask = ~torch.isfinite(X_f)
    if M is None:
        M_s = nan_mask.float()
    else:
        M_s = torch.maximum(M.float(), nan_mask.float()).clamp(0.0, 1.0)
    obs = (~nan_mask).float()
    X_zero = torch.where(nan_mask, col_mean.expand_as(X_f), X_f)
    X_s = (((X_zero - col_mean) / col_sd) * obs).clamp(-6.0, 6.0) * valid_col.float().unsqueeze(0)
    X2_raw = (X_s * X_s - 1.0) * obs
    X2_s = ((X2_raw - x2_mean) / x2_sd).clamp(-6.0, 6.0) * valid_col.float().unsqueeze(0)
    return X_s, X2_s, M_s


@torch.no_grad()
def _compute_v3_basis_context(
    X_s: torch.Tensor,
    M_s: torch.Tensor,
    obs: torch.Tensor,
    valid_col: torch.Tensor,
    *,
    miss_valid: torch.Tensor | None = None,
):
    """Smooth C^inf saturating threshold/outlier basis (X_sat) + variance-gated missingness (M_c).

    ``M_c`` is masked by ``miss_valid`` when given (else by ``valid_col``)."""
    xsat_raw = torch.tanh(1.5 * X_s) * obs
    xsat_mean = xsat_raw.mean(dim=0, keepdim=True)
    xsat_c = xsat_raw - xsat_mean
    xsat_sd = xsat_c.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
    X_sat = (xsat_c / xsat_sd).clamp(-6.0, 6.0) * valid_col.float().unsqueeze(0)

    miss_mean = M_s.mean(dim=0, keepdim=True)
    miss_c = M_s - miss_mean
    miss_var = miss_c.square().mean(dim=0, keepdim=True)
    miss_sd = miss_var.sqrt().clamp_min(1e-3)
    miss_weight = (miss_var / (miss_var + 2e-3)).sqrt()
    m_mask = valid_col if miss_valid is None else miss_valid
    M_c = ((miss_c / miss_sd) * miss_weight).clamp(-6.0, 6.0) * m_mask.float().unsqueeze(0)
    return X_sat, M_c, xsat_mean, xsat_sd, miss_mean, miss_sd, miss_weight


@torch.no_grad()
def _apply_v3_basis(
    X_s: torch.Tensor,
    M_s: torch.Tensor,
    obs: torch.Tensor,
    valid_col: torch.Tensor,
    xsat_mean: torch.Tensor,
    xsat_sd: torch.Tensor,
    miss_mean: torch.Tensor,
    miss_sd: torch.Tensor,
    miss_weight: torch.Tensor,
    *,
    miss_valid: torch.Tensor | None = None,
):
    xsat_raw = torch.tanh(1.5 * X_s) * obs
    X_sat = ((xsat_raw - xsat_mean) / xsat_sd).clamp(-6.0, 6.0) * valid_col.float().unsqueeze(0)
    m_mask = valid_col if miss_valid is None else miss_valid
    M_c = (((M_s - miss_mean) / miss_sd) * miss_weight).clamp(-6.0, 6.0) * m_mask.float().unsqueeze(0)
    return X_sat, M_c


@torch.no_grad()
def _build_pairs_context(
    X_s: torch.Tensor,
    valid_col: torch.Tensor,
    col_a: torch.Tensor,
    col_b: torch.Tensor,
):
    """Build smooth C^inf variance-weighted standardized pairwise products on context."""
    raw = X_s[:, col_a] * X_s[:, col_b]  # (N, M)
    p_mean = raw.mean(dim=0, keepdim=True)
    p_c = raw - p_mean
    p_var = p_c.square().mean(dim=0, keepdim=True)
    p_sd = p_var.sqrt().clamp_min(1e-3)
    # Smoothly zero out degenerate / mutually exclusive one-hot dummy pairs
    p_weight = (p_var / (p_var + 2e-3)).sqrt()
    p_valid = (valid_col[col_a] & valid_col[col_b]).float()
    P_s = ((p_c / p_sd) * p_weight).clamp(-6.0, 6.0) * p_valid.unsqueeze(0)
    return P_s, p_mean, p_sd, p_weight, p_valid


@torch.no_grad()
def _apply_pairs(
    X_s: torch.Tensor,
    col_a: torch.Tensor,
    col_b: torch.Tensor,
    p_mean: torch.Tensor,
    p_sd: torch.Tensor,
    p_weight: torch.Tensor,
    p_valid: torch.Tensor,
) -> torch.Tensor:
    raw = X_s[:, col_a] * X_s[:, col_b]
    return (((raw - p_mean) / p_sd) * p_weight).clamp(-6.0, 6.0) * p_valid.unsqueeze(0)


@torch.no_grad()
def _corr_and_tstat(X: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None):
    """Vectorized column-wise Pearson r and t-statistic against a 1D target."""
    if mask is not None:
        w = mask.float()
        n = w.sum().clamp_min(3.0)
        x_mu = (X * w[:, None]).sum(dim=0, keepdim=True) / n
        y_mu = (target * w).sum() / n
        xc = (X - x_mu) * w[:, None]
        yc = (target - y_mu) * w
    else:
        n = X.new_tensor(float(max(len(target), 3)))
        xc = X - X.mean(dim=0, keepdim=True)
        yc = target - target.mean()
    cov = (xc * yc[:, None]).sum(dim=0)
    denom = (xc.square().sum(dim=0).clamp_min(1e-8) * yc.square().sum().clamp_min(1e-8)).sqrt()
    r = (cov / denom).clamp(-0.995, 0.995)
    t_stat = r * ((n - 2.0) / (1.0 - r * r).clamp_min(1e-4)).sqrt()
    return r, t_stat.clamp(-25.0, 25.0)


@torch.no_grad()
def _column_sufficient_stats(
    X_s: torch.Tensor,
    X2_s: torch.Tensor,
    M_s: torch.Tensor,
    t: torch.Tensor,
    y: torch.Tensor,
    valid_col: torch.Tensor,
    *,
    X_sat: torch.Tensor | None = None,
    M_c: torch.Tensor | None = None,
    small_p_fixes: bool = False,
    value_valid: torch.Tensor | None = None,
):
    """Compute 24-d (v1/v2) or 32-d (v3) strictly observational per-column descriptors in O(N * P).

    ``valid_col`` masks the descriptors and priorities. With ``small_p_fixes``,
    ``mean_top3_corr`` averages over ``min(3, P - 1)`` other columns (0 when P = 1), and the
    value-shape descriptors (endpoint mass, tail fraction) are zeroed where ``value_valid``
    is False (presence-only columns, whose standardized values are all zero)."""
    n, p = X_s.shape
    t_f = t.float()
    y_f = y.float()
    m0 = t_f < 0.5
    m1 = ~m0
    n0 = m0.float().sum().clamp_min(2.0)
    n1 = m1.float().sum().clamp_min(2.0)

    r_t, t_t = _corr_and_tstat(X_s, t_f)
    r_t2, _ = _corr_and_tstat(X2_s, t_f)
    r_y, t_y = _corr_and_tstat(X_s, y_f)
    r_y0, t_y0 = _corr_and_tstat(X_s, y_f, mask=m0)
    r_y1, t_y1 = _corr_and_tstat(X_s, y_f, mask=m1)
    r_y0_2, _ = _corr_and_tstat(X2_s, y_f, mask=m0)
    r_y1_2, _ = _corr_and_tstat(X2_s, y_f, mask=m1)

    # Zero arm stats if an arm is degenerate
    deg0 = int(m0.sum().item()) < 3
    deg1 = int(m1.sum().item()) < 3
    if deg0:
        r_y0.zero_(); t_y0.zero_(); r_y0_2.zero_()
    if deg1:
        r_y1.zero_(); t_y1.zero_(); r_y1_2.zero_()

    abs_t_t = t_t.abs()
    y_cond_t = torch.maximum(t_y0.abs(), t_y1.abs())
    se_diff = (1.0 / (n0 - 1.0).clamp_min(1.0) + 1.0 / (n1 - 1.0).clamp_min(1.0)).sqrt()
    z_inter = ((r_y1 - r_y0) / se_diff).clamp(-25.0, 25.0)
    z_inter2 = ((r_y1_2 - r_y0_2) / se_diff).clamp(-25.0, 25.0)
    abs_z_inter = z_inter.abs()

    # Distributional descriptors
    miss_rate = M_s.mean(dim=0)
    # Binary/endpoint proxy and heavy-tail weight (smooth wrt X_s so floating-point
    # reduction order under row/column permutations cannot flip discrete thresholds)
    col_min = X_s.min(dim=0).values
    col_max = X_s.max(dim=0).values
    span = (col_max - col_min).clamp_min(1e-4)
    d_end = torch.minimum(X_s - col_min, col_max - X_s) / span
    near_end = torch.exp(-((d_end / 0.05).square())).mean(dim=0)
    tail_frac = torch.sigmoid(4.0 * (X_s.abs() - 2.0)).mean(dim=0)
    log_n = X_s.new_full((p,), math.log1p(n))
    log_p = X_s.new_full((p,), math.log1p(p))

    # Fast O(32 * N * P) redundancy proxy against top-32 signal-bearing columns
    raw_sig = (abs_t_t + y_cond_t + abs_z_inter) * valid_col.float()
    k_ref = min(32, p)
    ref_idx = torch.topk(raw_sig, k_ref, largest=True).indices
    X_norm = F.normalize(X_s - X_s.mean(dim=0, keepdim=True), p=2, dim=0)
    corr_ref = (X_norm.T @ X_norm[:, ref_idx]).abs()  # (P, k_ref)
    # Mask self-correlation cleanly
    self_mask = torch.arange(p, device=X_s.device)[:, None] == ref_idx[None, :]
    corr_ref = corr_ref.masked_fill(self_mask, 0.0)
    max_corr = corr_ref.max(dim=1).values
    if small_p_fixes:
        k3 = min(3, p - 1)
        mean_top3_corr = (
            torch.topk(corr_ref, k3, dim=1).values.mean(dim=1) if k3 >= 1 else torch.zeros_like(max_corr)
        )
        if value_valid is not None:
            near_end = near_end * value_valid.float()
            tail_frac = tail_frac * value_valid.float()
    else:
        k3 = min(3, k_ref)
        mean_top3_corr = torch.topk(corr_ref, k3, dim=1).values.mean(dim=1)

    stat_list = [
        r_t,
        t_t / 5.0,
        abs_t_t / 5.0,
        torch.log1p(abs_t_t),
        r_t2,
        r_y,
        t_y / 5.0,
        r_y0,
        t_y0 / 5.0,
        r_y1,
        t_y1 / 5.0,
        y_cond_t / 5.0,
        torch.log1p(y_cond_t),
        z_inter / 5.0,
        abs_z_inter / 5.0,
        torch.log1p(abs_z_inter),
        z_inter2 / 5.0,
        miss_rate,
        near_end,
        tail_frac,
        log_n / 8.0,
        log_p / 8.0,
        max_corr,
        mean_top3_corr,
    ]
    raw_nuis_priority = (
        torch.log1p(y_cond_t) + 0.35 * torch.log1p(abs_t_t) + 0.5 * torch.log1p(abs_z_inter)
    )

    if X_sat is not None and M_c is not None:
        r_t_sat, _ = _corr_and_tstat(X_sat, t_f)
        r_y0_sat, t_y0_sat = _corr_and_tstat(X_sat, y_f, mask=m0)
        r_y1_sat, t_y1_sat = _corr_and_tstat(X_sat, y_f, mask=m1)
        r_t_m, _ = _corr_and_tstat(M_c, t_f)
        r_y0_m, t_y0_m = _corr_and_tstat(M_c, y_f, mask=m0)
        r_y1_m, t_y1_m = _corr_and_tstat(M_c, y_f, mask=m1)
        if deg0:
            r_y0_sat.zero_(); t_y0_sat.zero_(); r_y0_m.zero_(); t_y0_m.zero_()
        if deg1:
            r_y1_sat.zero_(); t_y1_sat.zero_(); r_y1_m.zero_(); t_y1_m.zero_()
        z_inter_sat = ((r_y1_sat - r_y0_sat) / se_diff).clamp(-25.0, 25.0)
        z_inter_m = ((r_y1_m - r_y0_m) / se_diff).clamp(-25.0, 25.0)
        stat_list.extend(
            [
                r_t_sat,
                t_y0_sat / 5.0,
                t_y1_sat / 5.0,
                z_inter_sat / 5.0,
                r_t_m,
                t_y0_m / 5.0,
                t_y1_m / 5.0,
                z_inter_m / 5.0,
            ]
        )
        y_cond_sat = torch.maximum(t_y0_sat.abs(), t_y1_sat.abs())
        y_cond_m = torch.maximum(t_y0_m.abs(), t_y1_m.abs())
        raw_nuis_priority = (
            raw_nuis_priority + 0.25 * torch.log1p(y_cond_sat) + 0.25 * torch.log1p(y_cond_m)
        )

    stats = torch.stack(stat_list, dim=-1) * valid_col.float().unsqueeze(-1)
    raw_nuis_priority = torch.where(valid_col, raw_nuis_priority, raw_nuis_priority.new_full((), -1e4))
    return stats, raw_nuis_priority


@torch.no_grad()
def _robinson_all_p_stats(
    X_s: torch.Tensor,
    X2_s: torch.Tensor,
    t_res: torch.Tensor,
    y_res: torch.Tensor,
    valid_col: torch.Tensor,
    *,
    X_sat: torch.Tensor | None = None,
    M_c: torch.Tensor | None = None,
):
    """Scan ALL P columns against adjusted LOO residuals (t - e_loo, y - m_loo) in O(N * P)."""
    y_var = y_res.square().mean().clamp_min(1e-5)

    def _z_score(Z):
        zt = Z * t_res[:, None]
        num = (zt * y_res[:, None]).sum(dim=0)
        denom = (zt.square().sum(dim=0).clamp_min(1e-6) * y_var).sqrt()
        return (num / denom).clamp(-25.0, 25.0)

    z_lin = _z_score(X_s) * valid_col.float()
    z_nl = _z_score(X2_s) * valid_col.float()
    abs_lin = z_lin.abs()
    abs_nl = z_nl.abs()
    rob_list = [
        z_lin / 5.0,
        abs_lin / 5.0,
        torch.log1p(abs_lin),
        z_nl / 5.0,
        abs_nl / 5.0,
        torch.log1p(abs_nl),
    ]
    raw_mod_priority = torch.log1p(abs_lin) + 0.6 * torch.log1p(abs_nl)
    if X_sat is not None and M_c is not None:
        z_sat = _z_score(X_sat) * valid_col.float()
        z_m = _z_score(M_c) * valid_col.float()
        abs_sat = z_sat.abs()
        abs_m = z_m.abs()
        rob_list.extend(
            [
                z_sat / 5.0,
                abs_sat / 5.0,
                torch.log1p(abs_sat),
                z_m / 5.0,
                abs_m / 5.0,
                torch.log1p(abs_m),
            ]
        )
        raw_mod_priority = raw_mod_priority + 0.45 * torch.log1p(abs_sat) + 0.30 * torch.log1p(abs_m)
    rob_feats = torch.stack(rob_list, dim=-1)
    raw_mod_priority = torch.where(valid_col, raw_mod_priority, raw_mod_priority.new_full((), -1e4))
    return rob_feats, raw_mod_priority


@torch.no_grad()
def _robinson_confounder_mod_stats(
    X_s: torch.Tensor,
    t_res: torch.Tensor,
    y_res: torch.Tensor,
    valid_col: torch.Tensor,
    ref_cols: torch.Tensor,
):
    """O(R * N * P) exact centered confounder-modulated Robinson interaction scan (R <= 8).

    Rescues pure-epistatic confounder x modifier HTE interactions where marginal
    E[tau | X_m] == 0 so standard 1D Robinson scan misses X_m.
    """
    n, p = X_s.shape
    r_cnt = len(ref_cols)
    if r_cnt == 0 or p < 2:
        return X_s.new_zeros((p, 4)), X_s.new_zeros((p,))
    y_var = y_res.square().mean().clamp_min(1e-5)
    X_ref = X_s[:, ref_cols]  # (N, R)
    # Exact product mean mu_{r,j} = (1/N) sum_i X_{i,ref[r]} * X_{i,j}
    mu = (X_ref.T @ X_s) / max(float(n), 1.0)  # (R, P)
    ty = t_res * y_res
    t2 = t_res * t_res
    ty_sum = ty.sum()
    t2_sum = t2.sum()

    # Exact centered numerator & denominator via 3 fast (R, N) @ (N, P) GEMMs (zero (R, N, P) alloc)
    num = (X_ref * ty[:, None]).T @ X_s - mu * ty_sum  # (R, P)
    X_sq = X_s * X_s
    den_sq = (
        (X_ref * t_res[:, None]).square().T @ X_sq
        - 2.0 * mu * ((X_ref * t2[:, None]).T @ X_s)
        + (mu * mu) * t2_sum
    ).clamp_min(1e-6)
    z_abs = (num / (den_sq * y_var).sqrt()).abs().clamp(0.0, 25.0)  # (R, P)
    self_mask = ref_cols[:, None] == torch.arange(p, device=X_s.device)[None, :]
    z_abs = z_abs.masked_fill(self_mask, 0.0)
    z_abs = z_abs * valid_col.float().unsqueeze(0)

    max_z = z_abs.max(dim=0).values
    denom_r = (~self_mask).float().sum(dim=0).clamp_min(1.0)
    rms_z = (z_abs.square().sum(dim=0) / denom_r + 1e-8).sqrt() * valid_col.float()
    cm_feats = torch.stack(
        [max_z / 5.0, torch.log1p(max_z), rms_z / 5.0, torch.log1p(rms_z)], dim=-1
    )
    return cm_feats, 0.45 * torch.log1p(max_z)


@torch.no_grad()
def _robinson_epistasis_all_pairs(
    X_s: torch.Tensor,
    t_res: torch.Tensor,
    y_res: torch.Tensor,
    valid_col: torch.Tensor,
    *,
    top_pairs: int = 64,
    block_size: int = 1024,
):
    """Memory-bounded exact all-pairs symmetric Robinson epistasis scan over all P*(P-1)/2 pairs.

    Detects pure M1 x M2 crossover HTE pairs even when neither variable has any main effect on
    treatment, baseline outcome, or 1D marginal HTE, while using smooth C^inf orthogonal
    deduplication (sqrt(1 - corr^2)) and Bonferroni excess calibration so high-P noise stays quiet.
    """
    n, p = X_s.shape
    device = X_s.device
    empty_idx = torch.empty((0,), device=device, dtype=torch.long)
    if p < 2 or int(valid_col.sum().item()) < 2:
        return X_s.new_zeros((p, 4)), X_s.new_zeros((p,)), empty_idx, empty_idx

    ty = t_res * y_res
    ty_sum = ty.sum()
    t2 = t_res * t_res
    y_var = y_res.square().mean().clamp_min(1e-5)
    inv_n = 1.0 / max(float(n), 1.0)
    row_s = ((X_s * X_s) * t2[:, None]).sum(dim=0).clamp_min(1e-6).sqrt()  # (P,)
    X_ty = X_s * ty[:, None]
    col_arange = torch.arange(p, device=device)

    max_z = X_s.new_zeros((p,))
    second_z = X_s.new_zeros((p,))
    rms_z = X_s.new_zeros((p,))
    best_scores = X_s.new_empty((0,))
    best_a = empty_idx
    best_b = empty_idx

    for r0 in range(0, p, block_size):
        r1 = min(r0 + block_size, p)
        b_len = r1 - r0
        X_blk = X_s[:, r0:r1]
        X_ty_blk = X_ty[:, r0:r1]

        corr_blk = (X_blk.T @ X_s) * inv_n  # (b, P)
        num_blk = X_ty_blk.T @ X_s - ty_sum * corr_blk
        den_blk = (row_s[r0:r1, None] * row_s[None, :] * y_var).clamp_min(1e-8).sqrt()
        w_orth = (1.0 - corr_blk.clamp(-1.0, 1.0).square()).clamp_min(1e-6).sqrt()
        z_blk = (num_blk / den_blk).abs().clamp(0.0, 25.0) * w_orth

        row_ids = torch.arange(r0, r1, device=device)
        diag_mask = row_ids[:, None] == col_arange[None, :]
        valid_mask = (valid_col[r0:r1, None] & valid_col[None, :]) & (~diag_mask)
        z_blk = torch.where(valid_mask, z_blk, z_blk.new_zeros(()))

        k_row = min(2, p)
        top2 = torch.topk(z_blk, k=k_row, dim=1, largest=True).values
        max_z[r0:r1] = top2[:, 0]
        if k_row > 1:
            second_z[r0:r1] = top2[:, 1]
        rms_z[r0:r1] = (z_blk.square().sum(dim=1) / max(float(p - 1), 1.0) + 1e-8).sqrt() * valid_col[
            r0:r1
        ].float()

        if top_pairs > 0:
            upper_mask = (col_arange[None, :] > row_ids[:, None]) & valid_mask
            z_upper = torch.where(upper_mask, z_blk, z_blk.new_full((), -1e5)).reshape(-1)
            k_take = min(top_pairs, int(upper_mask.sum().item()))
            if k_take > 0:
                vals, flat_idx = torch.topk(z_upper, k=k_take, largest=True)
                pos = vals > 0.0
                if pos.any():
                    vals = vals[pos]
                    flat_idx = flat_idx[pos]
                    pa = r0 + torch.div(flat_idx, p, rounding_mode="floor")
                    pb = flat_idx % p
                    if len(best_scores) == 0:
                        best_scores, best_a, best_b = vals, pa, pb
                    else:
                        cat_s = torch.cat([best_scores, vals], dim=0)
                        cat_a = torch.cat([best_a, pa], dim=0)
                        cat_b = torch.cat([best_b, pb], dim=0)
                        k_keep = min(top_pairs, len(cat_s))
                        top_s, keep = torch.topk(cat_s, k=k_keep, largest=True)
                        best_scores, best_a, best_b = top_s, cat_a[keep], cat_b[keep]

    bonf_thr = math.sqrt(4.0 * math.log(max(float(p), 2.0)))
    bonf_z = F.softplus(max_z - bonf_thr) * valid_col.float()
    epi_feats = torch.stack([max_z / 5.0, bonf_z / 3.0, second_z / 5.0, rms_z / 3.0], dim=-1)
    epi_prio = 0.40 * torch.log1p(bonf_z)
    return epi_feats, epi_prio, best_a, best_b


@torch.no_grad()
def _pair_empirical_corr(X_s: torch.Tensor, col_a: torch.Tensor, col_b: torch.Tensor) -> torch.Tensor:
    """Vectorized empirical Pearson correlation for arbitrary column pairs (col_a[m], col_b[m])."""
    if len(col_a) == 0:
        return X_s.new_empty((0,))
    xa = X_s[:, col_a]
    xb = X_s[:, col_b]
    xa_c = xa - xa.mean(dim=0, keepdim=True)
    xb_c = xb - xb.mean(dim=0, keepdim=True)
    num = (xa_c * xb_c).sum(dim=0)
    den = (xa_c.square().sum(dim=0).clamp_min(1e-8) * xb_c.square().sum(dim=0).clamp_min(1e-8)).sqrt()
    return (num / den).clamp(-1.0, 1.0)


class _DeepSetsColumnBlock(nn.Module):
    """O(P) permutation-equivariant global context exchange across all P columns."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(3 * width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        h_mean = hn.mean(dim=0, keepdim=True).expand_as(hn)
        h_max = hn.max(dim=0, keepdim=True).values.expand_as(hn)
        return h + self.mlp(torch.cat([hn, h_mean, h_max], dim=-1))


class _CorrBiasedColumnLayer(nn.Module):
    """Pairwise column self-attention on top-K candidates with empirical correlation bias."""

    def __init__(self, width: int, heads: int, *, corr_in_dim: int = 3):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.corr_in_dim = corr_in_dim
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.corr_bias = nn.Sequential(nn.Linear(corr_in_dim, 16), nn.GELU(), nn.Linear(16, heads))
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, h: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
        # h: (K, D), corr: (K, K) or (K, K, corr_in_dim)
        k, d = h.shape
        hn = self.norm1(h)
        q, kv_k, v = self.qkv(hn).chunk(3, dim=-1)
        q = q.view(k, self.heads, self.head_dim).transpose(0, 1)  # (H, K, Dh)
        kv_k = kv_k.view(k, self.heads, self.head_dim).transpose(0, 1)
        v = v.view(k, self.heads, self.head_dim).transpose(0, 1)
        scores = torch.matmul(q, kv_k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if corr.ndim == 2:
            c_feats = torch.stack([corr, corr.abs(), corr * corr], dim=-1)  # (K, K, 3)
        else:
            c_feats = corr
        bias = self.corr_bias(c_feats).permute(2, 0, 1)  # (H, K, K)
        attn = F.softmax(scores + bias, dim=-1)
        mixed = torch.matmul(attn, v).transpose(0, 1).contiguous().view(k, d)
        h = h + self.out_proj(mixed)
        return h + self.ff(self.norm2(h))


# One FP32 study tile is at most 256 MiB before the feed-forward expansion.
_ATTENTION_TILE = 64 * 1024**2
# Fallback attention kernels may materialize one score per head and patient pair.
_SCORE_TILE = 64 * 1024**2


def _sample_query_rows(q, memory, heads):
    """Keep a single K/V projection per tile when CUDA can fuse the softmax."""
    slots, n, _ = memory.shape
    limit = max(1, _SCORE_TILE // (n * heads * slots))
    if len(q) <= limit or not q.is_cuda:
        return limit
    can_fuse = getattr(torch.backends.cuda, "can_use_efficient_attention", None)
    if can_fuse is not None:
        # Views with the projected head shapes. No mask, dropout or causal
        # restriction is used by _TabularTwoWayLayer.sample_mix.
        query = q.transpose(0, 1).unflatten(-1, (heads, -1)).transpose(1, 2)
        keys = memory.unflatten(-1, (heads, -1)).transpose(1, 2)
        try:
            params = torch.backends.cuda.SDPAParams(query, keys, keys, None, 0.0, False, False)
        except TypeError:  # Older PyTorch versions omit the GQA argument.
            params = torch.backends.cuda.SDPAParams(query, keys, keys, None, 0.0, False)
        if (torch.backends.cuda.mem_efficient_sdp_enabled() and can_fuse(params)) or (
            torch.backends.cuda.flash_sdp_enabled()
            and getattr(torch.backends.cuda, "can_use_flash_attention", lambda _: False)(params)
        ):
            return len(q)
    return limit


class _TabularTwoWayLayer(nn.Module):
    """Lightweight two-way TabPFN layer: feature-slot attention + sample cross-attention."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.slot_norm = nn.LayerNorm(width)
        self.slot_attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.slot_ff_norm = nn.LayerNorm(width)
        self.slot_ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.sample_norm = nn.LayerNorm(width)
        self.sample_attn = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.sample_ff_norm = nn.LayerNorm(width)
        self.sample_ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def slot_mix(self, x: torch.Tensor) -> torch.Tensor:
        y = self.slot_norm(x)
        x = x + self.slot_attn(y, y, y, need_weights=False)[0]
        return x + self.slot_ff(self.slot_ff_norm(x))

    def sample_mix(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = self.sample_norm(x).transpose(0, 1)  # (S, N, D)
        attended = self.sample_attn(q, memory, memory, need_weights=False)[0]
        x = x + attended.transpose(0, 1)
        return x + self.sample_ff(self.sample_ff_norm(x))


class SparseTabularCausalPFN(nn.Module):
    """Predict two conditional arm means with optional role hints and multi-outcome training."""

    def __init__(self, cfg: TabularModelConfig = TabularModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.trained_survival_estimand: str | None = None
        self.trained_outcomes: frozenset[str] | None = None
        c_dim = cfg.col_dim
        s_dim = cfg.study_width
        v3 = bool(cfg.use_v3_solver_basis)
        v4 = bool(cfg.use_v4_interactions)
        v5 = bool(cfg.use_v5_epistasis)
        col_stat_dim = COL_STAT_DIM_V3 if v3 else COL_STAT_DIM
        rob_stat_dim = (
            ROB_STAT_DIM_V5
            if v5
            else (ROB_STAT_DIM_V4 if v4 else (ROB_STAT_DIM_V3 if v3 else ROB_STAT_DIM))
        )
        corr_in_dim = 6 if v3 else 3
        basis_k = 4 if v3 else 2

        # 1. O(P) Round-1 Column Role Encoder & Screener
        self.col_in = nn.Sequential(
            nn.Linear(col_stat_dim, c_dim),
            nn.LayerNorm(c_dim),
            nn.GELU(),
            nn.Linear(c_dim, c_dim),
        )
        self.col_global_blocks = nn.ModuleList(
            [_DeepSetsColumnBlock(c_dim) for _ in range(3 if v3 else 2)]
        )
        self.nuis_screen_head = nn.Linear(c_dim, 1)

        # 2. Top-K_nuis Correlation-Biased Column Attention -> soft ARD nuisance gates
        self.nuis_col_layers = nn.ModuleList(
            [_CorrBiasedColumnLayer(c_dim, cfg.heads, corr_in_dim=corr_in_dim) for _ in range(cfg.col_attn_layers)]
        )
        n_nuis_gates = (3 if cfg.decouple_rlearner_propensity else 2) * basis_k
        self.nuis_gate_head = nn.Sequential(
            nn.LayerNorm(c_dim),
            nn.Linear(c_dim, c_dim // 2),
            nn.GELU(),
            nn.Linear(c_dim // 2, n_nuis_gates),
        )
        # Initialize linear gates moderately open, nonlinear gates slightly shrunk
        nn.init.constant_(self.nuis_gate_head[-1].bias, 0.0)
        if v4:
            n_pair_nuis = 3 if cfg.decouple_rlearner_propensity else 2
            self.nuis_pair_gate_head = nn.Sequential(
                nn.LayerNorm(2 * c_dim + NUIS_PAIR_STAT_DIM),
                nn.Linear(2 * c_dim + NUIS_PAIR_STAT_DIM, c_dim // 2),
                nn.GELU(),
                nn.Linear(c_dim // 2, n_pair_nuis),
            )
            nn.init.constant_(self.nuis_pair_gate_head[-1].bias, -1.5)

        # 3. Round-2 ALL-P Adjusted Robinson Updater -> Final 6-class Role Head + CATE Screener
        self.rob_update = nn.Sequential(
            nn.LayerNorm(c_dim + rob_stat_dim),
            nn.Linear(c_dim + rob_stat_dim, c_dim),
            nn.GELU(),
            nn.Linear(c_dim, c_dim),
        )
        self.rob_global_block = _DeepSetsColumnBlock(c_dim)
        if v3:
            self.rob_global_block2 = _DeepSetsColumnBlock(c_dim)
        self.role_head = nn.Sequential(nn.LayerNorm(c_dim), nn.Linear(c_dim, NUM_ROLES))
        self.mod_screen_head = nn.Linear(c_dim, 1)

        # 4. Top-K_cate Correlation-Biased Column Attention -> soft ARD CATE gates (tau)
        self.cate_col_layers = nn.ModuleList(
            [_CorrBiasedColumnLayer(c_dim, cfg.heads, corr_in_dim=corr_in_dim) for _ in range(cfg.col_attn_layers)]
        )
        self.cate_gate_head = nn.Sequential(
            nn.LayerNorm(c_dim), nn.Linear(c_dim, c_dim // 2), nn.GELU(), nn.Linear(c_dim // 2, basis_k)
        )
        nn.init.constant_(self.cate_gate_head[-1].bias, -0.5)
        if v4:
            self.cate_pair_gate_head = nn.Sequential(
                nn.LayerNorm(2 * c_dim + CATE_PAIR_STAT_DIM),
                nn.Linear(2 * c_dim + CATE_PAIR_STAT_DIM, c_dim // 2),
                nn.GELU(),
                nn.Linear(c_dim // 2, 1),
            )
            nn.init.constant_(self.cate_pair_gate_head[-1].bias, -1.5)

        # 5. Learnable LOO-CV Ridge penalty grids for e, m, tau
        k_grid = cfg.ridge_grid_size
        if v3:
            base_grid = torch.linspace(-0.5, 11.5, k_grid)
            tau_grid = torch.linspace(0.2, 12.0, k_grid)
        else:
            base_grid = torch.linspace(0.2, 0.2 + 1.5 * (k_grid - 1), k_grid)
            tau_grid = torch.linspace(0.8, 0.8 + 1.5 * (k_grid - 1), k_grid)
        self.log_lam_e = nn.Parameter(base_grid.clone())
        if cfg.decouple_rlearner_propensity:
            self.log_lam_er = nn.Parameter(base_grid.clone())
        self.log_lam_m = nn.Parameter(base_grid.clone())
        self.log_lam_tau = nn.Parameter(tau_grid.clone())
        self.log_cv_temp = nn.Parameter(torch.tensor(1.5))

        # 6. Calibration & Epistemic-Uncertainty Heads on ARD R-learner outputs + leverages
        cal_arm_h = 64 if v3 else 32
        cal_prop_h = 32 if v3 else 16
        self.arm_cal = nn.Sequential(nn.Linear(8, cal_arm_h), nn.GELU(), nn.Linear(cal_arm_h, 4))
        self.prop_cal = nn.Sequential(nn.Linear(4, cal_prop_h), nn.GELU(), nn.Linear(cal_prop_h, 1))
        nn.init.normal_(self.arm_cal[-1].weight, std=0.01)
        nn.init.zeros_(self.arm_cal[-1].bias)
        nn.init.normal_(self.prop_cal[-1].weight, std=0.01)
        nn.init.zeros_(self.prop_cal[-1].bias)

        # 7. Compact Residual Two-Way TabPFN Study Layers over top-attn_slots gated features
        cell_in_dim = 8 if v3 else 6
        self.cell_proj = nn.Sequential(
            nn.Linear(cell_in_dim, s_dim), nn.GELU(), nn.Linear(s_dim, s_dim)
        )
        self.col_to_study = nn.Linear(c_dim, s_dim)
        self.outcome_token = nn.Linear(6, s_dim)
        self.study_layers = nn.ModuleList(
            [_TabularTwoWayLayer(s_dim, cfg.heads) for _ in range(cfg.study_layers)]
        )
        self.head = nn.Sequential(nn.LayerNorm(s_dim), nn.Linear(s_dim, cfg.bins))
        self.propensity_head = nn.Sequential(nn.LayerNorm(s_dim), nn.Linear(s_dim, 1))
        self.attn_residual_scale = nn.Parameter(torch.tensor(0.1))
        self.prop_residual_scale = nn.Parameter(torch.tensor(0.1))

        centers = _sinh_grid(cfg.bins)
        spacings = centers[1:] - centers[:-1]
        local_width = torch.cat(
            [spacings[:1], 0.5 * (spacings[:-1] + spacings[1:]), spacings[-1:]]
        )
        self.register_buffer("centers", centers)
        self.register_buffer("bin_widths", local_width)

        # 8. Optional zero-initialized multi-outcome & role-hint modules (created last to
        # preserve RNG init order and strict=True loading of archived binary checkpoints).
        if cfg.enable_multi_outcome:
            self.outcome_type_embed = nn.Embedding(len(OUTCOME_TYPES) if cfg.enable_rmst else 3, s_dim)
            self.col_outcome_type_embed = nn.Embedding(len(OUTCOME_TYPES) if cfg.enable_rmst else 3, c_dim)
            self.survival_token_proj = nn.Linear(2, s_dim)
            nn.init.zeros_(self.outcome_type_embed.weight)
            nn.init.zeros_(self.col_outcome_type_embed.weight)
            nn.init.zeros_(self.survival_token_proj.weight)
            nn.init.zeros_(self.survival_token_proj.bias)
            if cfg.enable_rmst:
                self.rmst_token_proj = nn.Linear(2, s_dim)
                self.rmst_cal_proj = nn.Linear(4, 4)
                for mod in (self.rmst_token_proj, self.rmst_cal_proj):
                    nn.init.zeros_(mod.weight)
                    nn.init.zeros_(mod.bias)

        if cfg.enable_role_hints:
            self.hint_col_proj = nn.Linear(2, c_dim)
            self.hint_col2_proj = nn.Linear(2, c_dim)
            self.hint_gate_bias = nn.Linear(2, 4)
            for mod in (self.hint_col_proj, self.hint_col2_proj, self.hint_gate_bias):
                nn.init.zeros_(mod.weight)
                nn.init.zeros_(mod.bias)

    @staticmethod
    def _append_hinted_indices(
        base_idx: torch.Tensor,
        hint_mask: torch.Tensor,
        score: torch.Tensor,
    ) -> torch.Tensor:
        """Append active hinted column indices not already present in ``base_idx``."""
        if not bool(hint_mask.any().item()):
            return base_idx
        present = torch.zeros(len(hint_mask), device=base_idx.device, dtype=torch.bool)
        present[base_idx] = True
        extra = torch.nonzero(hint_mask & (~present), as_tuple=False).squeeze(-1)
        if len(extra) == 0:
            return base_idx
        order = torch.argsort(score[extra], descending=True, stable=True)
        return torch.cat([base_idx, extra[order]], dim=0)

    def _outcome_token_type_bias(self, scale: ArmScale, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
        if not self.cfg.enable_multi_outcome:
            return None
        tid = torch.tensor(outcome_type_id(scale.outcome_type), device=device, dtype=torch.long)
        return self.outcome_type_embed(tid).to(dtype=dtype)

    def set_inference_precision(
        self, *, ridge_precision: str | None = None, attention_precision: str | None = None
    ) -> None:
        """Set arithmetic before conditioning. The persistent checkpoint stays unchanged."""
        changes = {
            name: value for name, value in (
                ("ridge_precision", ridge_precision), ("attention_precision", attention_precision)
            ) if value is not None and value != getattr(self.cfg, name)
        }
        if changes:
            cfg = replace(self.cfg, **changes)
            warnings.warn(
                f"Overriding checkpoint arithmetic {changes}. Predictions can change.",
                stacklevel=2,
            )
            self.cfg = cfg

    def _fp32_attention(self, *, training: bool | None = None) -> bool:
        # A frozen multimodal head stays in eval mode even while the encoder
        # trains through it. The parent supplies its phase for that forward.
        if training is None:
            training = self.training
        policy = self.cfg.attention_precision
        return policy == "fp32" or (
            policy == "fp32_eval" and (not training or torch.is_inference_mode_enabled())
        )

    def _use_bf16(self, device: torch.device, *, training: bool | None = None) -> bool:
        return (
            not self._fp32_attention(training=training)
            and device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

    def _loo_kwargs(self, bootstrap_rows=None, *, n_ctx=None, device=None) -> dict:
        options = {}
        if self.cfg.loo_mode == "exact":
            options.update(loo_mode="exact", max_leverage=float(self.cfg.loo_max_leverage))
            if self.cfg.ridge_precision != "original":
                options["ridge_precision"] = self.cfg.ridge_precision
        if bootstrap_rows is not None:
            options["patient_groups"] = _PatientGroups.from_rows(bootstrap_rows, n_ctx, device)
        return options

    @staticmethod
    def _empirical_corr(X_sel: torch.Tensor) -> torch.Tensor:
        Xn = F.normalize(X_sel - X_sel.mean(dim=0, keepdim=True), p=2, dim=0)
        return (Xn.T @ Xn).clamp(-1.0, 1.0)

    @staticmethod
    def _pairwise_corr_features(X_sel: torch.Tensor, M_sel: torch.Tensor) -> torch.Tensor:
        """6-d smooth pairwise correlation: zero-imputed + co-observed pairwise-complete + overlap."""
        obs = (1.0 - M_sel).clamp(0.0, 1.0)
        Xn = F.normalize(X_sel - X_sel.mean(dim=0, keepdim=True), p=2, dim=0)
        corr_x = (Xn.T @ Xn).clamp(-1.0, 1.0)
        co_n = obs.T @ obs
        num = X_sel.T @ X_sel
        den_i = (X_sel * X_sel).T @ obs
        den = (den_i * den_i.T).clamp_min(1e-6).sqrt()
        corr_pair = (num / den).clamp(-1.0, 1.0)
        conf = co_n / (co_n + 8.0)
        corr_coobs = corr_pair * conf
        overlap = (co_n / max(float(len(X_sel)), 1.0)).clamp(0.0, 1.0)
        return torch.stack(
            [corr_x, corr_x.abs(), corr_x * corr_x, corr_coobs, corr_coobs.abs(), overlap],
            dim=-1,
        )

    def _build_patient_slots(
        self,
        X_s: torch.Tensor,
        X2_s: torch.Tensor,
        M_s: torch.Tensor,
        mem: TabularMemory,
        *,
        X_sat: torch.Tensor | None = None,
        M_c: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build (N, attn_slots, study_width) cell embeddings on top gated columns."""
        n = len(X_s)
        idx = mem.attn_idx
        k_act = len(idx)
        x_sel = X_s[:, idx]  # (N, k_act)
        x2_sel = X2_s[:, idx]
        m_sel = M_s[:, idx]
        g_feats = mem.attn_gate_feats.unsqueeze(0).expand(n, -1, -1)  # (N, k_act, 3)
        if self.cfg.use_v3_solver_basis and X_sat is not None and M_c is not None:
            cell_in = torch.cat(
                [
                    x_sel.unsqueeze(-1),
                    x2_sel.unsqueeze(-1),
                    X_sat[:, idx].unsqueeze(-1),
                    m_sel.unsqueeze(-1),
                    M_c[:, idx].unsqueeze(-1),
                    g_feats,
                ],
                dim=-1,
            )
        else:
            cell_in = torch.cat(
                [x_sel.unsqueeze(-1), x2_sel.unsqueeze(-1), m_sel.unsqueeze(-1), g_feats], dim=-1
            )
        col_ctx = self.col_to_study(mem.col_embs[idx]).unsqueeze(0)  # (1, k_act, s_dim)
        slots = self.cell_proj(cell_in) + col_ctx
        if k_act < self.cfg.attn_slots:
            pad = slots.new_zeros((n, self.cfg.attn_slots - k_act, self.cfg.study_width))
            slots = torch.cat([slots, pad], dim=1)
        return slots

    def _assemble_context(
        self,
        slots,
        t,
        y,
        scale,
        *,
        surv_feats: torch.Tensor | None = None,
        rmst_feats: torch.Tensor | None = None,
    ):
        arm = t.long()
        if scale.outcome_type == "survival":
            standardized = y / scale.sd[arm].clamp_min(1e-4)
        else:
            standardized = (y - scale.rate[arm]) / scale.sd[arm].clamp_min(1e-4)
        base_offset = scale.base_token_offsets()[arm]
        log_n = torch.log1p(scale.counts[arm])
        ones = torch.ones_like(t)
        token_in = torch.stack([t, standardized, base_offset, log_n, ones, ones], dim=-1)
        tok = self.outcome_token(token_in)
        type_bias = self._outcome_token_type_bias(scale, tok.dtype, tok.device)
        if type_bias is not None:
            tok = tok + type_bias
        if self.cfg.enable_multi_outcome and surv_feats is not None:
            tok = tok + self.survival_token_proj(surv_feats.to(device=tok.device, dtype=tok.dtype))
        if self.cfg.enable_rmst and rmst_feats is not None:
            tok = tok + self.rmst_token_proj(rmst_feats.to(device=tok.device, dtype=tok.dtype))
        return torch.cat([slots, tok.unsqueeze(1)], dim=1)

    def _assemble_arm_queries(self, slots, scale):
        n_q = len(slots)
        s_exp = slots[:, None, :, :].expand(-1, 2, -1, -1)
        arms = slots.new_tensor([0.0, 1.0]).expand(n_q, 2)
        zeros = torch.zeros_like(arms)
        ones = torch.ones_like(arms)
        base_offset = scale.base_token_offsets()[None, :].expand(n_q, 2)
        log_n = torch.log1p(scale.counts)[None, :].expand(n_q, 2)
        token_in = torch.stack([arms, zeros, base_offset, log_n, zeros, ones], dim=-1)
        tok = self.outcome_token(token_in)
        type_bias = self._outcome_token_type_bias(scale, tok.dtype, tok.device)
        if type_bias is not None:
            tok = tok + type_bias
        return torch.cat([s_exp, tok.unsqueeze(2)], dim=2).flatten(0, 1)

    def _assemble_propensity_queries(self, slots, scale):
        n_q = len(slots)
        total_n = scale.counts.sum()
        tx_rate = (scale.counts[1] + 0.5) / (total_n + 1.0)
        half = slots.new_full((n_q,), 0.5)
        zeros = slots.new_zeros((n_q,))
        base_logit = tx_rate.logit().expand(n_q)
        log_n = torch.log1p(total_n).expand(n_q)
        token_in = torch.stack([half, zeros, base_logit, log_n, zeros, zeros], dim=-1)
        tok = self.outcome_token(token_in)
        type_bias = self._outcome_token_type_bias(scale, tok.dtype, tok.device)
        if type_bias is not None:
            tok = tok + type_bias
        return torch.cat([slots, tok.unsqueeze(1)], dim=1)

    def _host_slots(
        self, X, X2, M, mem, X_sat, M_c, scale, batch_size, *, t=None, y=None, surv_feats=None, rmst_feats=None
    ):
        """Build context or query tokens in patient blocks, with fp32 host storage."""
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("streaming requires eval() and disabled gradients")
        if batch_size < 1:
            raise ValueError("inference_batch_size must be positive")
        n = len(X)
        rows = n if t is not None else 3 * n
        out = torch.empty((rows, self.cfg.attn_slots + 1, self.cfg.study_width), device="cpu",
                          dtype=torch.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sl = slice(start, end)
            slots = self._build_patient_slots(
                X[sl], X2[sl], M[sl], mem,
                X_sat=None if X_sat is None else X_sat[sl], M_c=None if M_c is None else M_c[sl],
            )
            if t is not None:
                sf = None if surv_feats is None else surv_feats[sl]
                rf = None if rmst_feats is None else rmst_feats[sl]
                out[sl].copy_(self._assemble_context(slots, t[sl], y[sl], scale, surv_feats=sf, rmst_feats=rf))
            else:
                out[2 * start:2 * end].copy_(self._assemble_arm_queries(slots, scale))
                out[2 * n + start:2 * n + end].copy_(self._assemble_propensity_queries(slots, scale))
        return out

    def _tile_attention(self, tensor, *, training=None):
        return self._fp32_attention(training=training) and tensor.numel() > _ATTENTION_TILE

    def _context_attention(self, context, *, checkpoint_layers, training=None):
        """Build one memory per layer, with bounded FP32 feed-forward workspaces.

        Split slot attention over patients and patient attention over slots.
        Neither split partitions the keys in a softmax. Checkpoint the pieces
        independently so recomputing a layer in backward keeps the same bound.
        """
        def run(fn, *args):
            if checkpoint_layers:
                return checkpoint(fn, *args, use_reentrant=False)
            return fn(*args)

        _, slots, width = context.shape
        tiled = self._tile_attention(context, training=training)
        rows = max(1, _ATTENTION_TILE // (slots * width))
        memories = []
        use_bf16 = self._use_bf16(context.device, training=training)
        fp32 = self._fp32_attention(training=training)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for i, layer in enumerate(self.study_layers):
                if tiled:
                    context = torch.cat([run(layer.slot_mix, part) for part in context.split(rows)])
                else:
                    context = run(layer.slot_mix, context)
                if i + 1 == len(self.study_layers):
                    # Normalize just the outcome token. Slicing after layer norm retains the full storage.
                    memories.append(layer.sample_norm(context[:, -1:]).transpose(0, 1))
                    break
                memory = layer.sample_norm(context).transpose(0, 1)
                memories.append(memory)
                context = self._mix_samples(
                    layer, context, memory, fp32=fp32, checkpoint_layers=checkpoint_layers,
                )
        return memories

    def _stream_study(self, ctx, queries, batch_size):
        """Run one layer at a time, alternating independent patient and slot blocks.

        Slot attention has no cross-patient dependencies. Sample attention has no
        cross-slot dependencies. Only the context supplies keys/values, even for the
        last layer, where only the outcome token of each query is needed.
        """
        dev = self.centers.device
        n = len(ctx)
        state = torch.cat((ctx, queries))
        use_bf16 = self._use_bf16(dev)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for i, layer in enumerate(self.study_layers):
                for rows in state.split(batch_size):
                    rows.copy_(layer.slot_mix(rows.to(dev)))
                last = i == len(self.study_layers) - 1
                # Bound the working set of keys and values, keeping every context
                # row in the same softmax. Tile the query axis as well for backends
                # that materialize an attention matrix.
                slots = max(1, min(8, batch_size * state.shape[1] // n))
                columns = state[:, -1:] if last else state
                for block in columns.split(slots, dim=1):
                    memory = layer.sample_norm(block[:n].contiguous().to(dev)).transpose(0, 1)
                    per_row = n * layer.heads * block.shape[1]
                    limit = max(1, min(batch_size * 16, (64 << 20) // per_row))
                    targets = block[n:] if last else block
                    for rows in targets.split(limit):
                        rows.copy_(layer.sample_mix(rows.contiguous().to(dev), memory))
        return state[n:, -1].contiguous().to(dev)

    def _query_attention(self, X, X2, M, mem, X_sat, M_c, scale, *, training=None):
        n_q = len(X)
        if mem.host_context is not None:
            ctx, size = mem.host_context
            q = self._host_slots(X, X2, M, mem, X_sat, M_c, scale, size)
            pooled = self._stream_study(ctx, q, size)
            arm_pooled, prop_pooled = pooled[:2 * n_q], pooled[2 * n_q:]
        else:
            slots = self._build_patient_slots(X, X2, M, mem, X_sat=X_sat, M_c=M_c)
            memories = mem.attn_memories
            combined_size = 3 * n_q * (slots.shape[1] + 1) * slots.shape[2]
            if (
                memories and self._tile_attention(memories[0], training=training)
                and combined_size <= _ATTENTION_TILE
            ):
                # Query rows only attend to context. Share key/value projections
                # across the two treatments and propensity when the rows fit.
                q = torch.cat((self._assemble_arm_queries(slots, scale),
                               self._assemble_propensity_queries(slots, scale)))
                pooled = self._attend_queries(q, memories, training=training)
                arm_pooled, prop_pooled = pooled[:2 * n_q], pooled[2 * n_q:]
            else:
                arm_pooled = self._attend_queries(
                    self._assemble_arm_queries(slots, scale), memories, training=training,
                )
                prop_pooled = self._attend_queries(
                    self._assemble_propensity_queries(slots, scale), memories, training=training,
                )
        return self.head(arm_pooled).reshape(n_q, 2, -1), self.propensity_head(prop_pooled).squeeze(-1)

    def _attend_queries(self, queries, attn_memories, *, training=None):
        """Run independent query rows through every layer against the full context."""
        use_bf16 = self._use_bf16(queries.device, training=training)
        fp32 = self._fp32_attention(training=training)
        tiled = self._tile_attention(queries, training=training)
        _, slots, width = queries.shape
        rows = max(1, _ATTENTION_TILE // (slots * width))
        batches = queries.split(rows) if tiled else (queries,)
        pooled = []
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for batch in batches:
                layers = zip(self.study_layers, attn_memories, strict=True)
                for i, (layer, memory) in enumerate(layers):
                    if tiled and torch.is_grad_enabled():
                        batch = checkpoint(layer.slot_mix, batch, use_reentrant=False)
                    else:
                        batch = layer.slot_mix(batch)
                    # Only slot_mix couples slots. At the last cross-attention
                    # the outcome token has already received all slot inputs.
                    if i + 1 == len(self.study_layers):
                        batch, memory = batch[:, -1:], memory[-1:]
                    batch = self._mix_samples(
                        layer, batch, memory, fp32=fp32, checkpoint_layers=tiled,
                    )
                pooled.append(batch[:, -1].float())
        return torch.cat(pooled) if tiled else pooled[0]

    @staticmethod
    def _mix_samples(layer, queries, memory, *, fp32, checkpoint_layers):
        # Even if Q and K fit separately, their pairwise scores may not.
        # Keep every context row in the same softmax for each query.
        slots, n, width = memory.shape
        large = fp32 and (
            memory.numel() > _ATTENTION_TILE
            or len(queries) * slots * n * layer.heads > _SCORE_TILE
        )

        def mix(q, m):
            if (checkpoint_layers or large) and torch.is_grad_enabled():
                return checkpoint(layer.sample_mix, q, m, use_reentrant=False)
            return layer.sample_mix(q, m)

        if not large:
            return mix(queries, memory)
        columns = max(1, _ATTENTION_TILE // (n * width))
        parts = zip(queries.split(columns, 1), memory.split(columns), strict=True)
        blocks = []
        for q, m in parts:
            limit = _sample_query_rows(q, m, layer.heads)
            rows = [mix(x, m) for x in q.split(limit)]
            blocks.append(torch.cat(rows) if len(rows) > 1 else rows[0])
        return torch.cat(blocks, dim=1) if len(blocks) > 1 else blocks[0]

    @staticmethod
    @torch.no_grad()
    def _nuis_pair_stats(
        P_nuis: torch.Tensor,
        t_f: torch.Tensor,
        y_f: torch.Tensor,
        corr_ab: torch.Tensor,
        p_valid: torch.Tensor,
    ) -> torch.Tensor:
        """6-d strictly symmetric empirical descriptors for Round-1 nuisance pairs."""
        m0 = t_f < 0.5
        m1 = ~m0
        n0 = m0.float().sum().clamp_min(2.0)
        n1 = m1.float().sum().clamp_min(2.0)
        r_t, t_t = _corr_and_tstat(P_nuis, t_f)
        r_y0, t_y0 = _corr_and_tstat(P_nuis, y_f, mask=m0)
        r_y1, t_y1 = _corr_and_tstat(P_nuis, y_f, mask=m1)
        if int(m0.sum().item()) < 3:
            r_y0.zero_(); t_y0.zero_()
        if int(m1.sum().item()) < 3:
            r_y1.zero_(); t_y1.zero_()
        se_diff = (1.0 / (n0 - 1.0).clamp_min(1.0) + 1.0 / (n1 - 1.0).clamp_min(1.0)).sqrt()
        z_inter = ((r_y1 - r_y0) / se_diff).clamp(-25.0, 25.0)
        stats = torch.stack(
            [r_t, t_t / 5.0, t_y0 / 5.0, t_y1 / 5.0, z_inter / 5.0, corr_ab], dim=-1
        )
        return stats * p_valid.unsqueeze(-1)

    @staticmethod
    @torch.no_grad()
    def _cate_pair_stats(
        P_cate: torch.Tensor,
        t_res: torch.Tensor,
        y_res: torch.Tensor,
        corr_ab: torch.Tensor,
        p_valid: torch.Tensor,
    ) -> torch.Tensor:
        """4-d strictly symmetric Robinson interaction descriptors for Round-2 CATE pairs."""
        y_var = y_res.square().mean().clamp_min(1e-5)
        zt = P_cate * t_res[:, None]
        z_rob = (
            (zt * y_res[:, None]).sum(dim=0) / (zt.square().sum(dim=0).clamp_min(1e-6) * y_var).sqrt()
        ).clamp(-25.0, 25.0) * p_valid
        abs_z = z_rob.abs()
        stats = torch.stack([z_rob / 5.0, abs_z / 5.0, torch.log1p(abs_z), corr_ab], dim=-1)
        return stats * p_valid.unsqueeze(-1)

    @classmethod
    def from_checkpoint(cls, saved: dict, device, *, multimodal: bool = False):
        """Restore the head and the time-to-event target recorded in its training prior."""
        config, weights = ("tabular_model", "tabular_weights") if multimodal else ("model", "weights")
        head = cls(TabularModelConfig(**saved[config])).to(device)
        head.load_state_dict(saved[weights], strict=True)
        # Raw weights and legacy checkpoints may carry no training prior. The
        # size of the embedding alone cannot tell us which endpoint was trained.
        prior = saved.get("prior")
        if isinstance(prior, dict):
            # Absent legacy probabilities are unknown. Explicit zeros are
            # informative even when all embedding tensors are present.
            continuous = prior.get("continuous_outcome_prob")
            survival = prior.get("survival_outcome_prob")
            if continuous is not None or survival is not None:
                trained = set(OUTCOME_TYPES)
                if continuous == 0:
                    trained.discard("continuous")
                if survival == 0:
                    trained.difference_update(("survival", "rmst"))
                elif survival is not None and survival > 0:
                    target = prior.get("survival_estimand") or "log_hr"
                    if target not in ("log_hr", "rmst"):
                        raise ValueError(f"Unknown survival estimand {target!r} in checkpoint")
                    head.trained_survival_estimand = target
                    trained.discard("survival" if target == "rmst" else "rmst")
                if (continuous or 0.0) + (survival or 0.0) >= 1:
                    trained.discard("binary")
                head.trained_outcomes = frozenset(trained)
        return head

    def check_outcome_type(self, otype: str) -> None:
        """Check the requested endpoint, including aliases, before preprocessing."""
        otype = normalize_outcome_type(otype)
        if otype == "survival" and self.trained_survival_estimand == "rmst":
            raise ValueError(
                "This checkpoint was trained for RMST. The survival, tte, time_to_event and "
                "cox options request log hazard ratios. Use --outcome-type rmst with "
                "--horizon-days or supply a checkpoint trained for log hazard ratios."
            )
        if otype == "rmst":
            if self.trained_survival_estimand == "log_hr":
                raise ValueError(
                    "This checkpoint was trained for log hazard ratios. "
                    "RMST requires an RMST checkpoint."
                )
            if not self.cfg.enable_rmst:
                raise ValueError("RMST requires an RMST checkpoint")
        if self.trained_outcomes is not None and otype not in self.trained_outcomes:
            raise ValueError(
                f"The checkpoint's training prior assigned zero probability to {otype}. "
                "Use a checkpoint trained for this endpoint."
            )
        if otype != "binary" and not self.cfg.enable_multi_outcome:
            warnings.warn(
                f"Requested {otype} with multi-outcome conditioning disabled. "
                "A binary checkpoint has no trained endpoint-specific embeddings. "
                "Use a checkpoint trained for this outcome before interpreting the predictions.",
                stacklevel=3,
            )

    def condition(
        self,
        X_ctx: torch.Tensor,
        t_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        *,
        M_ctx: torch.Tensor | None = None,
        inference_batch_size: int | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
        bootstrap_rows: np.ndarray | None = None,
        _attention_training: bool | None = None,
    ) -> tuple[TabularMemory, ArmScale]:
        """Condition on observational context table ``(X_ctx, t_ctx, y_ctx)`` (zero oracle info).

        Supports ``outcome_type`` in ``{"binary", "continuous", "rmst", "survival"}`` (aliases
        ``"time_to_event"``, ``"tte"``, ``"cox"``; for RMST/survival, ``y_ctx`` is positive
        follow-up time—normalized to ``(0, 1]`` for RMST—and ``event_ctx`` is the binary
        absorbing event indicator) and optional user-designated ``role_hints`` of shape ``(P, 2)``
        (``[is_confounder, is_modifier]``).
        """
        device_type = X_ctx.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            otype, t_f, y_raw, ev_f = validate_context_outcome(
                t_ctx, y_ctx, outcome_type=outcome_type, event=event_ctx
            )
            self.check_outcome_type(otype)
            n_ctx, p = X_ctx.shape
            y_km_arm = y_raw
            if otype == "rmst":
                y_km_arm = rmst_working_time(t_f, y_raw, ev_f)
            scale = ArmScale.from_context(t_f, y_km_arm, outcome_type=otype, event=ev_f,
                                          rmst_full_support=self.cfg.rmst_full_support)
            rh = normalize_role_hints_tensor(role_hints, p, device=X_ctx.device) if self.cfg.enable_role_hints else None

            H_na: torch.Tensor | None = None
            surv_feats: torch.Tensor | None = None
            rmst_extra_feats: torch.Tensor | None = None
            rmst_support: torch.Tensor | None = None
            if otype == "binary":
                y_stat = y_tok = y_raw
            elif otype == "rmst":
                # Pooled screening uses no arm-specific imputation. Censoring can
                # still induce associations between predictors and this score.
                y_stat = rmst_working_time(t_f, y_raw, ev_f, pooled=True)
                y_tok = y_km_arm
                surv_feats = torch.stack([ev_f, y_raw], dim=-1)
                rmst_support = rmst_support_summary(t_f, y_raw, ev_f)
            elif otype == "continuous":
                y_stat = (y_raw - scale.global_mean) / scale.global_sd.clamp_min(1e-4)
                y_tok = y_raw
            else:
                H_na = nelson_aalen_cumulative_hazard(y_raw, ev_f)
                mart0 = ev_f - H_na
                y_stat = mart0 / mart0.std(unbiased=False).clamp_min(1e-4)
                y_tok = mart0
                surv_feats = torch.stack([ev_f, torch.log1p(H_na)], dim=-1)

            # 1. Context-only standardization & O(N * P) observational column stats
            v3 = bool(self.cfg.use_v3_solver_basis)
            v4 = bool(self.cfg.use_v4_interactions)
            v5 = bool(self.cfg.use_v5_epistasis)
            X_s, X2_s, M_s, col_mean, col_sd, x2_mean, x2_sd, valid_col = _standardize_context(
                X_ctx, M_ctx
            )
            small_p = bool(self.cfg.small_p_fixes)
            x2_valid = None
            multi_valued = None
            if self.cfg.zero_x2_binary or small_p:
                multi_valued = _x2_valid_columns(X_ctx, valid_col)
            if self.cfg.zero_x2_binary:
                x2_valid = multi_valued
                X2_s = X2_s * x2_valid.float().unsqueeze(0)
            # ``active_col``: columns that are screened, gated, and attended. Legacy: the
            # value-valid columns. Small-P fixes: also presence-only columns (constant when
            # observed, missingness varying), which keep their M_c channel.
            active_col = valid_col
            if small_p:
                miss_var = M_s.var(dim=0, unbiased=False)
                active_col = valid_col | (miss_var > 1e-10)
            X_sat = M_c = xsat_mean = xsat_sd = miss_mean = miss_sd = miss_weight = None
            if v3:
                obs_ctx = torch.isfinite(X_ctx.float()).float()
                X_sat, M_c, xsat_mean, xsat_sd, miss_mean, miss_sd, miss_weight = (
                    _compute_v3_basis_context(
                        X_s, M_s, obs_ctx, valid_col, miss_valid=active_col if small_p else None
                    )
                )
                if small_p:
                    X_sat = X_sat * multi_valued.float().unsqueeze(0)
            if small_p:
                col_stats, raw_nuis_prio = _column_sufficient_stats(
                    X_s, X2_s, M_s, t_f, y_stat, active_col, X_sat=X_sat, M_c=M_c,
                    small_p_fixes=True, value_valid=valid_col,
                )
            else:
                col_stats, raw_nuis_prio = _column_sufficient_stats(
                    X_s, X2_s, M_s, t_f, y_stat, valid_col, X_sat=X_sat, M_c=M_c
                )

            # 2. O(P) Round-1 Column Role Encoder & Nuisance Screening
            h_col = self.col_in(col_stats)
            if self.cfg.enable_multi_outcome:
                tid = torch.tensor(outcome_type_id(otype), device=X_s.device, dtype=torch.long)
                h_col = h_col + self.col_outcome_type_embed(tid).unsqueeze(0)
            if self.cfg.enable_role_hints and rh is not None:
                h_col = h_col + self.hint_col_proj(rh)
            for blk in self.col_global_blocks:
                h_col = blk(h_col)
            nuis_screen_logits = self.nuis_screen_head(h_col).squeeze(-1)
            nuis_score = raw_nuis_prio + 1.5 * nuis_screen_logits
            nuis_score = torch.where(active_col, nuis_score, nuis_score.new_full((), -1e5))

            k1 = min(p, self.cfg.top_k_nuis)
            nuis_idx = torch.topk(nuis_score, k1, largest=True).indices  # canonical score order
            if rh is not None:
                nuis_idx = self._append_hinted_indices(nuis_idx, active_col & (rh[:, 0] > 0.5), nuis_score)
                k1 = len(nuis_idx)

            # 3. Correlation-Biased Column Attention on Top-K1 Nuisance Columns -> ARD Gates
            h_nuis = h_col[nuis_idx]
            X_nuis = X_s[:, nuis_idx]
            X2_nuis = X2_s[:, nuis_idx]
            corr_nuis = (
                self._pairwise_corr_features(X_nuis, M_s[:, nuis_idx])
                if v3
                else self._empirical_corr(X_nuis)
            )
            for layer in self.nuis_col_layers:
                h_nuis = layer(h_nuis, corr_nuis)
            nuis_gate_logits = self.nuis_gate_head(h_nuis)
            if self.cfg.enable_role_hints and rh is not None:
                gb = self.hint_gate_bias(rh[nuis_idx])
                bk = 4 if v3 else 2
                if self.cfg.decouple_rlearner_propensity:
                    g_bias = torch.cat(
                        [
                            gb[:, 0:1].expand(-1, bk),
                            gb[:, 1:2].expand(-1, bk),
                            gb[:, 2:3].expand(-1, bk),
                        ],
                        dim=-1,
                    )
                else:
                    g_bias = torch.cat([gb[:, 0:1].expand(-1, bk), gb[:, 2:3].expand(-1, bk)], dim=-1)
                nuis_gate_logits = nuis_gate_logits + g_bias
            nuis_gates = torch.sigmoid(nuis_gate_logits).clamp(1e-3, 1.0)
            v_nuis = active_col[nuis_idx].float()

            g_e_sat = g_e_miss = g_er_sat = g_er_miss = g_m_sat = g_m_miss = None
            if v3:
                if self.cfg.decouple_rlearner_propensity:
                    (
                        g_e_lin, g_e_nl, g_e_sat, g_e_miss,
                        g_er_lin, g_er_nl, g_er_sat, g_er_miss,
                        g_m_lin, g_m_nl, g_m_sat, g_m_miss,
                    ) = nuis_gates.unbind(dim=-1)
                    g_er_lin = g_er_lin * v_nuis
                    g_er_nl = g_er_nl * v_nuis
                    g_er_sat = g_er_sat * v_nuis
                    g_er_miss = g_er_miss * v_nuis
                else:
                    (
                        g_e_lin, g_e_nl, g_e_sat, g_e_miss,
                        g_m_lin, g_m_nl, g_m_sat, g_m_miss,
                    ) = nuis_gates.unbind(dim=-1)
                g_e_lin = g_e_lin * v_nuis
                g_e_nl = g_e_nl * v_nuis
                g_e_sat = g_e_sat * v_nuis
                g_e_miss = g_e_miss * v_nuis
                g_m_lin = g_m_lin * v_nuis
                g_m_nl = g_m_nl * v_nuis
                g_m_sat = g_m_sat * v_nuis
                g_m_miss = g_m_miss * v_nuis
            else:
                if self.cfg.decouple_rlearner_propensity:
                    g_e_lin, g_e_nl, g_er_lin, g_er_nl, g_m_lin, g_m_nl = nuis_gates.unbind(dim=-1)
                    g_er_lin = g_er_lin * v_nuis
                    g_er_nl = g_er_nl * v_nuis
                else:
                    g_e_lin, g_e_nl, g_m_lin, g_m_nl = nuis_gates.unbind(dim=-1)
                g_e_lin = g_e_lin * v_nuis
                g_e_nl = g_e_nl * v_nuis
                g_m_lin = g_m_lin * v_nuis
                g_m_nl = g_m_nl * v_nuis

            # Optional v4 Round-1 symmetric pairwise interaction basis on top pair_top_k confounders/prognostics
            nuis_pair_a = nuis_pair_b = nuis_pair_mean = nuis_pair_sd = nuis_pair_weight = nuis_pair_valid = None
            g_pe = g_per = g_pm = P_nuis = None
            g_m_r1_max = g_er_r1_max = None
            if v4:
                g_m_r1_max = torch.stack([g_m_lin, g_m_nl, g_m_sat, g_m_miss], dim=-1).max(dim=-1).values
                g_er_r1_max = (
                    torch.stack([g_er_lin, g_er_nl, g_er_sat, g_er_miss], dim=-1).max(dim=-1).values
                    if self.cfg.decouple_rlearner_propensity
                    else torch.stack([g_e_lin, g_e_nl, g_e_sat, g_e_miss], dim=-1).max(dim=-1).values
                )
                if k1 >= 2:
                    r1_pair_prio = (
                        g_m_r1_max.detach()
                        + 0.35 * g_er_r1_max.detach()
                        + 1e-3 * raw_nuis_prio[nuis_idx].clamp(-10.0, 10.0)
                    )
                    if rh is not None:
                        r1_pair_prio = r1_pair_prio + 0.75 * rh[nuis_idx, 0]
                    r1_pair_prio = torch.where(valid_col[nuis_idx], r1_pair_prio, r1_pair_prio.new_full((), -1e5))
                    k_pn = min(k1, self.cfg.pair_top_k)
                    pn_loc = torch.topk(r1_pair_prio, k_pn, largest=True).indices
                    pa_i, pb_i = torch.triu_indices(k_pn, k_pn, offset=1, device=X_s.device)
                    pa_nuis = pn_loc[pa_i]
                    pb_nuis = pn_loc[pb_i]
                    nuis_pair_a = nuis_idx[pa_nuis]
                    nuis_pair_b = nuis_idx[pb_nuis]
                    P_nuis, nuis_pair_mean, nuis_pair_sd, nuis_pair_weight, nuis_pair_valid = (
                        _build_pairs_context(X_s, valid_col, nuis_pair_a, nuis_pair_b)
                    )
                    corr_ab_n = corr_nuis[pa_nuis, pb_nuis, 0]
                    nuis_p_stats = self._nuis_pair_stats(P_nuis, t_f, y_stat, corr_ab_n, nuis_pair_valid)
                    ha = h_nuis[pa_nuis]
                    hb = h_nuis[pb_nuis]
                    nuis_p_in = torch.cat(
                        [ha + hb, ((ha - hb).square() + 1e-6).sqrt(), nuis_p_stats], dim=-1
                    )
                    pair_n_gates = torch.sigmoid(self.nuis_pair_gate_head(nuis_p_in)).clamp(1e-3, 1.0)
                    if self.cfg.decouple_rlearner_propensity:
                        g_pe, g_per, g_pm = pair_n_gates.unbind(dim=-1)
                        g_per = g_per * nuis_pair_valid
                    else:
                        g_pe, g_pm = pair_n_gates.unbind(dim=-1)
                        g_per = g_pe * nuis_pair_valid
                    g_pe = g_pe * nuis_pair_valid
                    g_pm = g_pm * nuis_pair_valid

            # 4. Differentiable ARD Closed-Form LOO-CV Nuisances (e_loo, e_r_loo, m_loo)
            ones = torch.ones((n_ctx, 1), device=X_s.device, dtype=torch.float32)
            lam_hi = 5e5 if v3 else 1e5
            if v3:
                Xsat_nuis = X_sat[:, nuis_idx]
                Mc_nuis = M_c[:, nuis_idx]
                e_parts = [
                    ones,
                    X_nuis * g_e_lin[None, :],
                    X2_nuis * g_e_nl[None, :],
                    Xsat_nuis * g_e_sat[None, :],
                    Mc_nuis * g_e_miss[None, :],
                ]
                m_parts = [
                    ones,
                    X_nuis * g_m_lin[None, :],
                    X2_nuis * g_m_nl[None, :],
                    Xsat_nuis * g_m_sat[None, :],
                    Mc_nuis * g_m_miss[None, :],
                ]
                if P_nuis is not None:
                    e_parts.append(P_nuis * g_pe[None, :])
                    m_parts.append(P_nuis * g_pm[None, :])
                A_e = torch.cat(e_parts, dim=1)
                A_m = torch.cat(m_parts, dim=1)
            else:
                A_e = torch.cat([ones, X_nuis * g_e_lin[None, :], X2_nuis * g_e_nl[None, :]], dim=1)
                A_m = torch.cat([ones, X_nuis * g_m_lin[None, :], X2_nuis * g_m_nl[None, :]], dim=1)
            cv_temp = F.softplus(self.log_cv_temp.float()) + 0.1

            lam_e = self.log_lam_e.float().exp().clamp(0.05, lam_hi)
            loo_kw = self._loo_kwargs(bootstrap_rows, n_ctx=n_ctx, device=X_ctx.device)
            prop_fit, e_loo = _fit_ard_loo_cv_ridge(A_e, t_f, lam_e, cv_temp, **loo_kw)
            e_loo = e_loo.clamp(*((.001, .999) if self.cfg.rare_rate_anchors else (.02, .98)))

            if self.cfg.decouple_rlearner_propensity:
                if v3:
                    er_parts = [
                        ones,
                        X_nuis * g_er_lin[None, :],
                        X2_nuis * g_er_nl[None, :],
                        Xsat_nuis * g_er_sat[None, :],
                        Mc_nuis * g_er_miss[None, :],
                    ]
                    if P_nuis is not None:
                        er_parts.append(P_nuis * g_per[None, :])
                    A_er = torch.cat(er_parts, dim=1)
                else:
                    A_er = torch.cat(
                        [ones, X_nuis * g_er_lin[None, :], X2_nuis * g_er_nl[None, :]], dim=1
                    )
                lam_er = self.log_lam_er.float().exp().clamp(0.05, lam_hi)
                r_prop_fit, e_r_loo = _fit_ard_loo_cv_ridge(A_er, t_f, lam_er, cv_temp, **loo_kw)
                e_r_loo = e_r_loo.clamp(*((.001, .999) if self.cfg.rare_rate_anchors else (.02, .98)))
            else:
                g_er_lin, g_er_nl = g_e_lin, g_e_nl
                g_er_sat, g_er_miss = g_e_sat, g_e_miss
                r_prop_fit, e_r_loo = prop_fit, e_loo

            lam_m = self.log_lam_m.float().exp().clamp(0.05, lam_hi)
            cox_m_mean: torch.Tensor | None = None
            if otype == "survival":
                sqrt_w1, y_m_w, _ = cox_working_weights(ev_f, H_na)
                A_m_w = sqrt_w1.unsqueeze(-1) * A_m
                out_fit, m_loo_w = _fit_ard_loo_cv_ridge(
                    A_m_w, y_m_w, lam_m, cv_temp, **loo_kw
                )
                m_loo_raw = (m_loo_w / sqrt_w1).clamp(-4.0, 4.0)
                cox_m_mean = m_loo_raw.mean().detach()
                m_loo = m_loo_raw - cox_m_mean
                H0_1 = breslow_cumulative_hazard(y_raw, ev_f, m_loo.detach())
                mu_1 = H0_1 * m_loo.detach().exp()
                sqrt_w2, y_res, _ = cox_working_weights(ev_f, mu_1)
                t_res = sqrt_w2 * (t_f - e_r_loo)
            elif otype == "rmst":
                # Covariate-adjusted, arm-stratified Cox/Breslow conditional remaining RMST
                # using LOO-CV prognostic log-hazards on the screened nuisance basis A_m.
                if float(ev_f.sum().item()) >= 1.0:
                    H_na_r = nelson_aalen_cumulative_hazard(y_raw, ev_f)
                    sqrt_w1, y_m_w, _ = cox_working_weights(ev_f, H_na_r)
                    A_m_w = sqrt_w1.unsqueeze(-1) * A_m.detach()
                    _, eta_loo_w = _fit_ard_loo_cv_ridge(
                        A_m_w, y_m_w, lam_m.detach(), cv_temp.detach(), **loo_kw
                    )
                    eta_loo = (eta_loo_w / sqrt_w1).clamp(-4.0, 4.0)
                    eta_loo = eta_loo - eta_loo.mean()
                    y_bj = rmst_conditional_working_time(t_f, y_raw, ev_f, eta_loo.detach())
                else:
                    y_bj = y_km_arm
                y_tok = y_bj
                rmst_extra_feats = torch.stack(
                    [(y_raw >= 1.0).float(), (y_bj - y_raw).clamp(0.0, 1.0)], dim=-1
                )
                out_fit, m_loo = _fit_ard_loo_cv_ridge(A_m, y_bj, lam_m, cv_temp, **loo_kw)
                t_res = t_f - e_r_loo
                y_res = y_bj - m_loo
            else:
                out_fit, m_loo = _fit_ard_loo_cv_ridge(A_m, y_stat, lam_m, cv_temp, **loo_kw)
                t_res = t_f - e_r_loo
                y_res = y_stat - m_loo

            # 5. Round-2 ALL-P Adjusted Robinson Interaction Scan -> Role Posteriors & CATE Set
            rob_feats, raw_mod_prio = _robinson_all_p_stats(
                X_s, X2_s, t_res, y_res, active_col, X_sat=X_sat, M_c=M_c
            )
            epi_cand_a = epi_cand_b = None
            if v4:
                r_ref = min(8, k1)
                ref_score = (
                    g_m_r1_max.detach()
                    + 0.5 * g_er_r1_max.detach()
                    + 1e-3 * raw_nuis_prio[nuis_idx].clamp(-10.0, 10.0)
                )
                if rh is not None:
                    ref_score = ref_score + 0.75 * rh[nuis_idx, 0]
                ref_score = torch.where(valid_col[nuis_idx], ref_score, ref_score.new_full((), -1e5))
                ref_cols = nuis_idx[torch.topk(ref_score, r_ref, largest=True).indices]
                cm_feats, cm_prio = _robinson_confounder_mod_stats(
                    X_s, t_res, y_res, valid_col, ref_cols
                )
                rob_feats = torch.cat([rob_feats, cm_feats], dim=-1)
                raw_mod_prio = torch.where(
                    active_col, raw_mod_prio + cm_prio, raw_mod_prio.new_full((), -1e4)
                )
                if v5:
                    k_cand = (
                        self.cfg.epi_pair_k + self.cfg.pair_top_k * (self.cfg.pair_top_k - 1) // 2
                        if self.cfg.epi_pair_k > 0
                        else 0
                    )
                    epi_feats, epi_prio, epi_cand_a, epi_cand_b = _robinson_epistasis_all_pairs(
                        X_s, t_res, y_res, valid_col, top_pairs=k_cand
                    )
                    rob_feats = torch.cat([rob_feats, epi_feats], dim=-1)
                    raw_mod_prio = torch.where(
                        active_col, raw_mod_prio + epi_prio, raw_mod_prio.new_full((), -1e4)
                    )
            h_col2 = h_col + self.rob_update(torch.cat([h_col, rob_feats], dim=-1))
            if self.cfg.enable_role_hints and rh is not None:
                h_col2 = h_col2 + self.hint_col2_proj(rh)
            h_col2 = self.rob_global_block(h_col2)
            if v3:
                h_col2 = self.rob_global_block2(h_col2)
            role_logits = self.role_head(h_col2)  # (P, 6)

            mod_screen_logits = self.mod_screen_head(h_col2).squeeze(-1)
            mod_score = raw_mod_prio + 1.5 * mod_screen_logits
            mod_score = torch.where(active_col, mod_score, mod_score.new_full((), -1e5))
            k2 = min(p, self.cfg.top_k_cate)
            cate_idx = torch.topk(mod_score, k2, largest=True).indices
            if rh is not None:
                cate_idx = self._append_hinted_indices(cate_idx, active_col & (rh[:, 1] > 0.5), mod_score)

            # 6. Correlation-Biased Attention on Top-K2 CATE Columns -> ARD Robinson R-Learner
            h_cate = h_col2[cate_idx]
            X_cate = X_s[:, cate_idx]
            X2_cate = X2_s[:, cate_idx]
            corr_cate = (
                self._pairwise_corr_features(X_cate, M_s[:, cate_idx])
                if v3
                else self._empirical_corr(X_cate)
            )
            for layer in self.cate_col_layers:
                h_cate = layer(h_cate, corr_cate)
            cate_gate_logits = self.cate_gate_head(h_cate)
            if self.cfg.enable_role_hints and rh is not None:
                cate_gate_logits = cate_gate_logits + self.hint_gate_bias(rh[cate_idx])[:, 3:4]
            cate_gates = torch.sigmoid(cate_gate_logits).clamp(1e-3, 1.0)
            v_cate = active_col[cate_idx].float()
            g_tau_sat = g_tau_miss = None
            cate_pair_a = cate_pair_b = cate_pair_mean = cate_pair_sd = cate_pair_weight = cate_pair_valid = None
            g_ptau = P_cate = None

            full_ge = torch.zeros(p, device=X_s.device, dtype=torch.float32)
            full_gm = torch.zeros(p, device=X_s.device, dtype=torch.float32)
            full_gt = torch.zeros(p, device=X_s.device, dtype=torch.float32)
            if v3:
                g_tau_lin, g_tau_nl, g_tau_sat, g_tau_miss = cate_gates.unbind(dim=-1)
                g_tau_lin = g_tau_lin * v_cate
                g_tau_nl = g_tau_nl * v_cate
                g_tau_sat = g_tau_sat * v_cate
                g_tau_miss = g_tau_miss * v_cate
                full_ge[nuis_idx] = torch.stack([g_er_lin, g_er_nl, g_er_sat, g_er_miss], dim=-1).max(dim=-1).values
                full_gm[nuis_idx] = torch.stack([g_m_lin, g_m_nl, g_m_sat, g_m_miss], dim=-1).max(dim=-1).values
                full_gt[cate_idx] = torch.stack([g_tau_lin, g_tau_nl, g_tau_sat, g_tau_miss], dim=-1).max(dim=-1).values
                tau_parts = [
                    ones,
                    X_cate * g_tau_lin[None, :],
                    X2_cate * g_tau_nl[None, :],
                    X_sat[:, cate_idx] * g_tau_sat[None, :],
                    M_c[:, cate_idx] * g_tau_miss[None, :],
                ]
                if v4 and p >= 2:
                    # Select top pair_top_k across modifiers, dual_role, confounders, & prognostics
                    pair_tau_prio = (
                        1.5 * full_gt.detach()
                        + 0.9 * full_gm.detach()
                        + 0.5 * full_ge.detach()
                        + 1e-3 * (raw_nuis_prio.clamp(-10.0, 10.0) + raw_mod_prio.clamp(-10.0, 10.0))
                    )
                    if rh is not None:
                        pair_tau_prio = pair_tau_prio + 0.75 * rh[:, 1] + 0.35 * rh[:, 0]
                    pair_tau_prio = torch.where(valid_col, pair_tau_prio, pair_tau_prio.new_full((), -1e5))
                    k_pc = min(p, self.cfg.pair_top_k)
                    cp_nodes = torch.topk(pair_tau_prio, k_pc, largest=True).indices
                    ca_i, cb_i = torch.triu_indices(k_pc, k_pc, offset=1, device=X_s.device)
                    cate_pair_a = cp_nodes[ca_i]
                    cate_pair_b = cp_nodes[cb_i]
                    if (
                        v5
                        and self.cfg.epi_pair_k > 0
                        and epi_cand_a is not None
                        and len(epi_cand_a) > 0
                    ):
                        in_cp = torch.zeros(p, device=X_s.device, dtype=torch.bool)
                        in_cp[cp_nodes] = True
                        novel = ~(in_cp[epi_cand_a] & in_cp[epi_cand_b])
                        ea = epi_cand_a[novel][: self.cfg.epi_pair_k]
                        eb = epi_cand_b[novel][: self.cfg.epi_pair_k]
                        if len(ea) > 0:
                            cate_pair_a = torch.cat([cate_pair_a, ea], dim=0)
                            cate_pair_b = torch.cat([cate_pair_b, eb], dim=0)
                    P_cate, cate_pair_mean, cate_pair_sd, cate_pair_weight, cate_pair_valid = (
                        _build_pairs_context(X_s, valid_col, cate_pair_a, cate_pair_b)
                    )
                    if v5:
                        corr_ab_c = _pair_empirical_corr(X_s, cate_pair_a, cate_pair_b)
                    else:
                        corr_cp = self._empirical_corr(X_s[:, cp_nodes])
                        corr_ab_c = corr_cp[ca_i, cb_i]
                    cate_p_stats = self._cate_pair_stats(
                        P_cate, t_res, y_res, corr_ab_c, cate_pair_valid
                    )
                    h2a = h_col2[cate_pair_a]
                    h2b = h_col2[cate_pair_b]
                    cate_p_in = torch.cat(
                        [h2a + h2b, ((h2a - h2b).square() + 1e-6).sqrt(), cate_p_stats], dim=-1
                    )
                    g_ptau = self._context_pair_multiplier(
                        cate_p_in, X_s, M_s, t_f, t_res, y_res, P_cate, cate_pair_a, cate_pair_b
                    ) * cate_pair_valid
                    tau_parts.append(P_cate * g_ptau[None, :])
                A_tau = torch.cat(tau_parts, dim=1)
            else:
                g_tau_lin, g_tau_nl = cate_gates.unbind(dim=-1)
                g_tau_lin = g_tau_lin * v_cate
                g_tau_nl = g_tau_nl * v_cate
                full_ge[nuis_idx] = torch.maximum(g_er_lin, g_er_nl)
                full_gm[nuis_idx] = torch.maximum(g_m_lin, g_m_nl)
                full_gt[cate_idx] = torch.maximum(g_tau_lin, g_tau_nl)
                A_tau = torch.cat(
                    [ones, X_cate * g_tau_lin[None, :], X2_cate * g_tau_nl[None, :]], dim=1
                )
            B_ctx = t_res.unsqueeze(-1) * A_tau
            lam_tau = self.log_lam_tau.float().exp().clamp(0.05, lam_hi)
            cate_fit, _ = _fit_ard_loo_cv_ridge(
                B_ctx, y_res, lam_tau, cv_temp, intercept_reg=0.05, **loo_kw
            )

            # 7. Select top attn_slots columns across (e_r, m, tau) gates for residual Two-Way TabPFN
            if v4 and g_ptau is not None and len(g_ptau) > 0:
                pair_gt_node = torch.zeros(p, device=X_s.device, dtype=torch.float32)
                pair_gt_node.scatter_reduce_(0, cate_pair_a, g_ptau.detach(), reduce="amax", include_self=True)
                pair_gt_node.scatter_reduce_(0, cate_pair_b, g_ptau.detach(), reduce="amax", include_self=True)
                full_gt = torch.maximum(full_gt, pair_gt_node)
            attn_prio = (
                full_gm + 1.5 * full_gt + 0.5 * full_ge + 1e-3 * (raw_nuis_prio.clamp(-10, 10) + raw_mod_prio.clamp(-10, 10))
            )
            if v5 and v3:
                full_ge_prop = torch.zeros(p, device=X_s.device, dtype=torch.float32)
                full_ge_prop[nuis_idx] = (
                    torch.stack([g_e_lin, g_e_nl, g_e_sat, g_e_miss], dim=-1).max(dim=-1).values.detach()
                )
                attn_prio = attn_prio + 0.35 * full_ge_prop
            if rh is not None:
                attn_prio = attn_prio + 0.75 * torch.maximum(rh[:, 0], rh[:, 1])
            attn_prio = torch.where(active_col, attn_prio, attn_prio.new_full((), -1e5))
            k_attn = min(p, self.cfg.attn_slots)
            attn_idx = torch.topk(attn_prio, k_attn, largest=True).indices
            attn_gate_feats = torch.stack(
                [full_ge[attn_idx], full_gm[attn_idx], full_gt[attn_idx]], dim=-1
            )
            if self.cfg.decouple_rlearner_propensity:
                # Keep prop_loss (via attn_prop) completely decoupled from g_er
                attn_gate_feats = attn_gate_feats.detach()

            tmp_mem = TabularMemory(
                col_mean=col_mean,
                col_sd=col_sd,
                x2_mean=x2_mean,
                x2_sd=x2_sd,
                valid_col=valid_col,
                x2_valid=x2_valid,
                active_col=active_col if small_p else None,
                xsat_valid=multi_valued if small_p else None,
                col_embs=h_col2,
                role_logits=role_logits,
                nuis_screen_logits=nuis_screen_logits,
                mod_screen_logits=mod_screen_logits,
                nuis_idx=nuis_idx,
                cate_idx=cate_idx,
                attn_idx=attn_idx,
                g_e_lin=g_e_lin,
                g_e_nl=g_e_nl,
                g_er_lin=g_er_lin,
                g_er_nl=g_er_nl,
                g_m_lin=g_m_lin,
                g_m_nl=g_m_nl,
                g_tau_lin=g_tau_lin,
                g_tau_nl=g_tau_nl,
                attn_gate_feats=attn_gate_feats,
                propensity_fit=prop_fit,
                rlearner_prop_fit=r_prop_fit,
                outcome_fit=out_fit,
                cate_fit=cate_fit,
                attn_memories=[],
                n_ctx=n_ctx,
                n_features=p,
                xsat_mean=xsat_mean,
                xsat_sd=xsat_sd,
                miss_mean=miss_mean,
                miss_sd=miss_sd,
                miss_weight=miss_weight,
                g_e_sat=g_e_sat,
                g_e_miss=g_e_miss,
                g_er_sat=g_er_sat,
                g_er_miss=g_er_miss,
                g_m_sat=g_m_sat,
                g_m_miss=g_m_miss,
                g_tau_sat=g_tau_sat,
                g_tau_miss=g_tau_miss,
                nuis_pair_a=nuis_pair_a,
                nuis_pair_b=nuis_pair_b,
                nuis_pair_mean=nuis_pair_mean,
                nuis_pair_sd=nuis_pair_sd,
                nuis_pair_weight=nuis_pair_weight,
                nuis_pair_valid=nuis_pair_valid,
                g_pe=g_pe,
                g_per=g_per,
                g_pm=g_pm,
                cate_pair_a=cate_pair_a,
                cate_pair_b=cate_pair_b,
                cate_pair_mean=cate_pair_mean,
                cate_pair_sd=cate_pair_sd,
                cate_pair_weight=cate_pair_weight,
                cate_pair_valid=cate_pair_valid,
                g_ptau=g_ptau,
                outcome_type=otype,
                cox_m_mean=cox_m_mean,
                rmst_support=rmst_support,
                role_hints=None if rh is None else rh.detach(),
            )

            if inference_batch_size is not None:
                tmp_mem.host_context = (self._host_slots(
                    X_s, X2_s, M_s, tmp_mem, X_sat, M_c, scale, inference_batch_size,
                    t=t_f, y=y_tok, surv_feats=surv_feats, rmst_feats=rmst_extra_feats,
                ), inference_batch_size)
                return tmp_mem, scale

            ctx_slots = self._build_patient_slots(X_s, X2_s, M_s, tmp_mem, X_sat=X_sat, M_c=M_c)
            context = self._assemble_context(
                ctx_slots, t_f, y_tok, scale, surv_feats=surv_feats, rmst_feats=rmst_extra_feats
            )
            training = self.training if _attention_training is None else _attention_training
            use_ckpt = (
                training
                and torch.is_grad_enabled()
                and (self.training or context.requires_grad)
                and ((v5 and n_ctx > 1200) or (v4 and n_ctx > 4000))
            )
            tmp_mem.attn_memories = self._context_attention(
                context, checkpoint_layers=use_ckpt, training=training,
            )
            return tmp_mem, scale

    def _query_solver_stats(
        self, X_q: torch.Tensor, M_q: torch.Tensor | None, mem: TabularMemory
    ):
        v3 = bool(self.cfg.use_v3_solver_basis)
        X_s, X2_s, M_s = _apply_standardize(
            X_q, M_q, mem.col_mean, mem.col_sd, mem.x2_mean, mem.x2_sd, mem.valid_col
        )
        if mem.x2_valid is not None:
            X2_s = X2_s * mem.x2_valid.float().unsqueeze(0)
        X_sat = M_c = None
        if v3:
            obs_q = torch.isfinite(X_q.float()).float()
            X_sat, M_c = _apply_v3_basis(
                X_s,
                M_s,
                obs_q,
                mem.valid_col,
                mem.xsat_mean,
                mem.xsat_sd,
                mem.miss_mean,
                mem.miss_sd,
                mem.miss_weight,
                miss_valid=mem.active_col,
            )
            if mem.xsat_valid is not None:
                X_sat = X_sat * mem.xsat_valid.float().unsqueeze(0)
        n_q = len(X_s)
        ones_q = torch.ones((n_q, 1), device=X_s.device, dtype=torch.float32)

        X_n = X_s[:, mem.nuis_idx]
        X2_n = X2_s[:, mem.nuis_idx]
        X_c = X_s[:, mem.cate_idx]
        X2_c = X2_s[:, mem.cate_idx]
        P_nuis_q = P_cate_q = None
        if mem.nuis_pair_a is not None:
            P_nuis_q = _apply_pairs(
                X_s,
                mem.nuis_pair_a,
                mem.nuis_pair_b,
                mem.nuis_pair_mean,
                mem.nuis_pair_sd,
                mem.nuis_pair_weight,
                mem.nuis_pair_valid,
            )
        if mem.cate_pair_a is not None:
            P_cate_q = _apply_pairs(
                X_s,
                mem.cate_pair_a,
                mem.cate_pair_b,
                mem.cate_pair_mean,
                mem.cate_pair_sd,
                mem.cate_pair_weight,
                mem.cate_pair_valid,
            )
        if v3:
            Xsat_n = X_sat[:, mem.nuis_idx]
            Mc_n = M_c[:, mem.nuis_idx]
            e_parts_q = [
                ones_q,
                X_n * mem.g_e_lin[None, :],
                X2_n * mem.g_e_nl[None, :],
                Xsat_n * mem.g_e_sat[None, :],
                Mc_n * mem.g_e_miss[None, :],
            ]
            m_parts_q = [
                ones_q,
                X_n * mem.g_m_lin[None, :],
                X2_n * mem.g_m_nl[None, :],
                Xsat_n * mem.g_m_sat[None, :],
                Mc_n * mem.g_m_miss[None, :],
            ]
            t_parts_q = [
                ones_q,
                X_c * mem.g_tau_lin[None, :],
                X2_c * mem.g_tau_nl[None, :],
                X_sat[:, mem.cate_idx] * mem.g_tau_sat[None, :],
                M_c[:, mem.cate_idx] * mem.g_tau_miss[None, :],
            ]
            if P_nuis_q is not None:
                e_parts_q.append(P_nuis_q * mem.g_pe[None, :])
                m_parts_q.append(P_nuis_q * mem.g_pm[None, :])
            if P_cate_q is not None:
                t_parts_q.append(P_cate_q * mem.g_ptau[None, :])
            A_e_q = torch.cat(e_parts_q, dim=1)
            A_m_q = torch.cat(m_parts_q, dim=1)
            A_t_q = torch.cat(t_parts_q, dim=1)
        else:
            A_e_q = torch.cat([ones_q, X_n * mem.g_e_lin[None, :], X2_n * mem.g_e_nl[None, :]], dim=1)
            A_m_q = torch.cat([ones_q, X_n * mem.g_m_lin[None, :], X2_n * mem.g_m_nl[None, :]], dim=1)
            A_t_q = torch.cat(
                [ones_q, X_c * mem.g_tau_lin[None, :], X2_c * mem.g_tau_nl[None, :]], dim=1
            )

        e_q, h_e = _predict_ridge(mem.propensity_fit, A_e_q)
        m_q, h_m = _predict_ridge(mem.outcome_fit, A_m_q)
        tau_q, h_tau = _predict_ridge(mem.cate_fit, A_t_q)
        e_prob = e_q.clamp(*((.001, .999) if self.cfg.rare_rate_anchors else (.01, .99)))
        if self.cfg.decouple_rlearner_propensity:
            if v3:
                er_parts_q = [
                    ones_q,
                    X_n * mem.g_er_lin[None, :],
                    X2_n * mem.g_er_nl[None, :],
                    Xsat_n * mem.g_er_sat[None, :],
                    Mc_n * mem.g_er_miss[None, :],
                ]
                if P_nuis_q is not None:
                    er_parts_q.append(P_nuis_q * mem.g_per[None, :])
                A_er_q = torch.cat(er_parts_q, dim=1)
            else:
                A_er_q = torch.cat(
                    [ones_q, X_n * mem.g_er_lin[None, :], X2_n * mem.g_er_nl[None, :]], dim=1
                )
            e_r_q, _ = _predict_ridge(mem.rlearner_prop_fit, A_er_q)
            e_r_prob = e_r_q.clamp(*((.001, .999) if self.cfg.rare_rate_anchors else (.01, .99)))
        else:
            e_r_prob = e_prob
        if mem.outcome_type == "binary":
            y0_raw = (m_q - e_r_prob * tau_q).clamp(*((.001, .999) if self.cfg.rare_rate_anchors else (.01, .99)))
            y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(*((.001, .999) if self.cfg.rare_rate_anchors else (.01, .99)))
        elif mem.outcome_type == "rmst":
            y0_raw = (m_q - e_r_prob * tau_q).clamp(1e-3, 1.0 - 1e-3)
            y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(1e-3, 1.0 - 1e-3)
        elif mem.outcome_type == "continuous":
            y0_raw = (m_q - e_r_prob * tau_q).clamp(-6.0, 6.0)
            y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(-6.0, 6.0)
        else:
            if mem.cox_m_mean is not None:
                m_q = m_q - mem.cox_m_mean
            m_q = m_q.clamp(-5.5, 5.5)
            tau_q = tau_q.clamp(-5.5, 5.5)
            y0_raw = (m_q - e_r_prob * tau_q).clamp(-5.5, 5.5)
            y1_raw = (m_q + (1.0 - e_r_prob) * tau_q).clamp(-5.5, 5.5)
        return X_s, X2_s, M_s, X_sat, M_c, y0_raw, y1_raw, m_q, e_prob, e_r_prob, tau_q, h_m, h_tau, h_e

    def _pair_multiplier(self, inputs, width):
        return torch.sigmoid(self.cate_pair_gate_head(inputs)).squeeze(-1).clamp(1e-3, 1.0)

    def _context_pair_multiplier(self, inputs, x, mask, treatment, t_res, y_res, pairs, a, b):
        return self._pair_multiplier(inputs, x.shape[1])

    def _arm_histogram(self, base_delta, delta_shift, sigma, scale):
        center_delta = (base_delta + delta_shift).clamp(self.centers[0], self.centers[-1])
        return -0.5 * (
            (self.centers[None, None, :] - center_delta[..., None]) / sigma[..., None]
        ).square()

    def _final_arm_logits(self, logits, scale, base_delta, delta_shift):
        return logits

    def query(
        self,
        X_q: torch.Tensor,
        mem: TabularMemory,
        scale: ArmScale,
        *,
        M_q: torch.Tensor | None = None,
        _attention_training: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict arm outcome histogram logits ``(N_q, 2, bins)`` and propensity logits ``(N_q,)``."""
        device_type = X_q.device.type
        with torch.amp.autocast(device_type=device_type, enabled=False):
            X_s, X2_s, M_s, X_sat, M_c, y0_raw, y1_raw, m_q, e_prob, e_r_prob, tau_q, h_m, h_tau, h_e = (
                self._query_solver_stats(X_q, M_q, mem)
            )
            if torch.is_grad_enabled() and self.cfg.ard_cate_loss_weight > 0.0:
                if scale.outcome_type == "continuous" and scale.grid_scale is not None:
                    mem.last_ard_tau = tau_q * scale.grid_scale
                else:
                    mem.last_ard_tau = tau_q
            else:
                mem.last_ard_tau = None
            n_q = len(X_s)
            log_n = y0_raw.new_full((n_q,), math.log1p(mem.n_ctx))
            arm_feats = torch.stack(
                [y0_raw, y1_raw, m_q, e_r_prob, tau_q, h_m.sqrt(), h_tau.sqrt(), log_n], dim=-1
            )
            cal = self.arm_cal(arm_feats)
            if self.cfg.enable_rmst and mem.rmst_support is not None:
                cal = cal + self.rmst_cal_proj(
                    mem.rmst_support.to(device=cal.device, dtype=cal.dtype)
                ).unsqueeze(0)
            delta_shift = cal[:, :2]
            log_sigma = cal[:, 2:]
            if scale.outcome_type in ("binary", "rmst"):
                base_delta = scale.logit_offsets(torch.stack([y0_raw, y1_raw], dim=1))
            elif scale.outcome_type == "continuous":
                base_delta = torch.stack([y0_raw, y1_raw], dim=1) - scale.base_token_offsets()[None, :]
            else:
                base_delta = scale.to_grid_offsets(torch.stack([y0_raw, y1_raw], dim=1))
            sigma = F.softplus(log_sigma + 0.5) + 0.15
            solver_bin_logits = self._arm_histogram(base_delta, delta_shift, sigma, scale)

            e_logit = e_prob.logit()
            prop_feats = torch.stack([e_prob, e_logit, h_e.sqrt(), log_n], dim=-1)
            base_prop_logit = e_logit + self.prop_cal(prop_feats).squeeze(-1)

            attn_logits, attn_prop = self._query_attention(
                X_s, X2_s, M_s, mem, X_sat, M_c, scale, training=_attention_training,
            )

            outcome_logits = solver_bin_logits + self.attn_residual_scale.float() * attn_logits
            outcome_logits = self._final_arm_logits(outcome_logits, scale, base_delta, delta_shift)
            prop_logits = base_prop_logit + self.prop_residual_scale.float() * attn_prop
            return outcome_logits, prop_logits

    def forward(
        self,
        X_ctx: torch.Tensor,
        t_ctx: torch.Tensor,
        y_ctx: torch.Tensor,
        X_q: torch.Tensor,
        *,
        M_ctx: torch.Tensor | None = None,
        M_q: torch.Tensor | None = None,
        outcome_type: str = "binary",
        event_ctx: torch.Tensor | None = None,
        role_hints: torch.Tensor | np.ndarray | None = None,
        bootstrap_rows: np.ndarray | None = None,
        _attention_training: bool | None = None,
    ):
        mem, scale = self.condition(
            X_ctx,
            t_ctx,
            y_ctx,
            M_ctx=M_ctx,
            outcome_type=outcome_type,
            event_ctx=event_ctx,
            role_hints=role_hints,
            bootstrap_rows=bootstrap_rows,
            _attention_training=_attention_training,
        )
        outcome_logits, prop_logits = self.query(
            X_q, mem, scale, M_q=M_q, _attention_training=_attention_training,
        )
        return outcome_logits, prop_logits, scale, mem

    def risk_stats(self, logits: torch.Tensor, scale: ArmScale):
        probs = logits.float().softmax(dim=-1)
        if scale.outcome_type == "continuous":
            # A nearly constant response can have a large absolute level.
            # Average on the centered grid so rounding the probability sum
            # cannot amplify that level into an apparent treatment contrast.
            centers = self.centers.float()
            offset = (probs * centers).sum(dim=-1)
            var = (probs * (centers - offset[..., None]).square()).sum(dim=-1)
            center = scale.rate if scale.center is None else scale.center
            unit = 1.0 if scale.grid_scale is None else scale.grid_scale
            return center + unit * offset, unit * var.sqrt()
        values = scale.bin_values(self.centers).float()
        mean = (probs * values).sum(dim=-1)
        var = (probs * (values - mean[..., None]).square()).sum(dim=-1).clamp_min(0.0)
        return mean, var.sqrt()

    def predict_stats(self, logits: torch.Tensor, scale: ArmScale):
        """Return ``(mean (N_q, 2), sd (N_q, 2))`` in model units (risk, continuous mean, RMST fraction or legacy log hazard)."""
        return self.risk_stats(logits, scale)

    def risks(self, logits: torch.Tensor, scale: ArmScale):
        mean, _ = self.risk_stats(logits, scale)
        return mean

    def _arm_targets(self, oracle, scale):
        delta = scale.to_grid_offsets(oracle).clamp(self.centers[0], self.centers[-1])
        nearest = (self.centers - delta[..., None]).abs().argmin(dim=-1)
        sigma = self.bin_widths[nearest].unsqueeze(-1)
        return (-0.5 * ((self.centers - delta[..., None]) / sigma).square()).softmax(dim=-1)

    def loss_components(
        self,
        outcome_logits: torch.Tensor,
        prop_logits: torch.Tensor,
        scale: ArmScale,
        oracle_risks: torch.Tensor,
        true_propensity: torch.Tensor,
        *,
        role_logits: torch.Tensor | None = None,
        nuis_screen_logits: torch.Tensor | None = None,
        mod_screen_logits: torch.Tensor | None = None,
        true_roles: torch.Tensor | None = None,
        ard_tau: torch.Tensor | None = None,
        return_attached: bool = False,
    ):
        """Histogram NLL + (scale-normalized) CATE loss + optional ARD CATE + propensity + role loss."""
        logits = outcome_logits.float()
        oracle = oracle_risks.float()
        targets = self._arm_targets(oracle, scale)
        outcome_loss = -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        target_entropy = -(targets * targets.clamp_min(1e-12).log()).sum(dim=-1).mean().detach()
        outcome_kl = (outcome_loss.detach() - target_entropy).clamp_min(0.0)

        pred_vals = self.risks(logits, scale)
        pred_ite = pred_vals[:, 1] - pred_vals[:, 0]
        true_ite = oracle[:, 1] - oracle[:, 0]
        diff = pred_ite - true_ite
        cate_mse_raw = diff.square().mean()

        norm_scale = scale.outcome_norm_scale().float()
        diff_norm = diff / norm_scale
        cate_mse_norm = diff_norm.square().mean()
        cate_rmse_norm = cate_mse_norm.detach().clamp_min(0.0).sqrt()

        use_norm = bool(self.cfg.cate_loss_normalize)
        active_diff = diff_norm if use_norm else diff
        active_mse = cate_mse_norm if use_norm else cate_mse_raw
        if self.cfg.cate_loss_type == "mse":
            cate_loss = active_mse
        elif self.cfg.cate_loss_type == "rmse_mse":
            eps = 1e-4 if use_norm else 1e-5
            cate_loss = active_mse + 0.5 * torch.sqrt(active_mse + eps)
        else:  # "huber_mse"
            beta = 0.25 if use_norm else 0.1
            cate_loss = 0.5 * active_mse + F.smooth_l1_loss(
                active_diff, torch.zeros_like(active_diff), beta=beta
            )

        ard_cate_loss = logits.new_zeros(())
        if ard_tau is not None and self.cfg.ard_cate_loss_weight > 0.0:
            ard_diff = (ard_tau.float() - true_ite) / (norm_scale if use_norm else 1.0)
            ard_mse = ard_diff.square().mean()
            if self.cfg.cate_loss_type == "rmse_mse":
                eps = 1e-4 if use_norm else 1e-5
                ard_cate_loss = ard_mse + 0.5 * torch.sqrt(ard_mse + eps)
            elif self.cfg.cate_loss_type == "huber_mse":
                beta = 0.25 if use_norm else 0.1
                ard_cate_loss = 0.5 * ard_mse + F.smooth_l1_loss(
                    ard_diff, torch.zeros_like(ard_diff), beta=beta
                )
            else:
                ard_cate_loss = ard_mse

        prop_loss = F.binary_cross_entropy_with_logits(
            prop_logits.float(), true_propensity.float()
        )
        w_out = outcome_loss
        w_cate = self.cfg.cate_loss_weight * cate_loss
        w_ard_cate = self.cfg.ard_cate_loss_weight * ard_cate_loss
        w_prop = self.cfg.propensity_loss_weight * prop_loss
        total = w_out + w_cate + w_prop
        if self.cfg.ard_cate_loss_weight > 0.0 and ard_tau is not None:
            total = total + w_ard_cate

        def _balanced_bce(sc_logits: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
            per = F.binary_cross_entropy_with_logits(
                sc_logits.float(), pos_mask.float(), reduction="none"
            )
            has_pos = bool(pos_mask.any().item())
            has_neg = bool((~pos_mask).any().item())
            if has_pos and has_neg:
                return 0.5 * (per[pos_mask].mean() + per[~pos_mask].mean())
            return per.mean()

        role_loss = logits.new_zeros(())
        w_role = logits.new_zeros(())
        if (role_logits is not None and true_roles is not None
                and self.cfg.role_loss_weight > 0 and (true_roles >= 0).any()):
            # Measurement substitutes have no unambiguous structural class.
            valid = true_roles >= 0
            # Upweight rare non-noise roles cleanly so 99% noise doesn't collapse role logits to noise
            r_logits = role_logits[valid].float()
            r_tgt = true_roles[valid].long()
            is_noise = r_tgt == 0
            per_col = F.cross_entropy(r_logits, r_tgt, reduction="none")
            noise_loss = per_col[is_noise].mean() if bool(is_noise.any().item()) else logits.new_zeros(())
            sig_loss = per_col[~is_noise].mean() if bool((~is_noise).any().item()) else logits.new_zeros(())
            role_loss = (0.5 * (noise_loss + sig_loss) if is_noise.any() and (~is_noise).any() else per_col.mean())
            # Direct supervision for Round-1 nuisance screener (keeps confounders/prognostics/modifiers,
            # filters noise & pure instruments!) and Round-2 modifier screener (modifiers + dual_role).
            if nuis_screen_logits is not None:
                role_loss = role_loss + 0.35 * _balanced_bce(nuis_screen_logits[valid], r_tgt >= 2)
            if mod_screen_logits is not None:
                is_mod = (r_tgt == 4) | (r_tgt == 5)
                role_loss = role_loss + 0.35 * _balanced_bce(mod_screen_logits[valid], is_mod)
            w_role = self.cfg.role_loss_weight * role_loss
            total = total + w_role

        total_det = total.detach().clamp_min(1e-8)
        cate_share = (w_cate.detach() + w_ard_cate.detach()) / total_det
        out = {
            "outcome_loss": outcome_loss.detach(),
            "cate_loss": cate_loss.detach(),
            "propensity_loss": prop_loss.detach(),
            "role_loss": role_loss.detach(),
            "ard_cate_loss": ard_cate_loss.detach(),
            "outcome_kl": outcome_kl,
            "cate_mse_raw": cate_mse_raw.detach(),
            # Replacing all query predictions by their own mean leaves
            # the mean error unchanged. Only centered squared error changes.
            "gain_vs_constant_raw": (
                true_ite.detach().var(unbiased=False) - diff.detach().var(unbiased=False)
            ),
            "cate_rmse_norm": cate_rmse_norm,
            "weighted_outcome": w_out.detach(),
            "weighted_cate": w_cate.detach(),
            "weighted_ard_cate": w_ard_cate.detach(),
            "weighted_propensity": w_prop.detach(),
            "weighted_role": w_role.detach(),
            "cate_loss_share": cate_share,
        }
        if return_attached:
            out["attached"] = {
                "outcome": w_out,
                "cate": w_cate,
                "ard_cate": w_ard_cate,
                "propensity": w_prop,
                "role": w_role,
            }
        return total, out

    @torch.no_grad()
    def column_role_report(
        self,
        mem: TabularMemory,
        feature_names: list[str] | None = None,
        *,
        calibrated: bool = True,
    ) -> list[dict]:
        """Return interpretable per-column Bayesian role posteriors and ARD gate weights.

        When ``calibrated=True`` (default), applies Normalized Saerens EM
        (:func:`calibrate_role_probabilities`) so probabilities reflect the cohort's
        empirical sparsity instead of the 50/50 balanced training prior while preserving
        exact column ranking.
        """
        p = mem.n_features
        names = feature_names if feature_names is not None else [f"x_{i}" for i in range(p)]
        raw_probs = F.softmax(mem.role_logits.float(), dim=-1).cpu().numpy()
        if calibrated:
            min_p = int(self.cfg.small_p_em_min_features) if self.cfg.small_p_fixes else 0
            probs, _, _ = calibrate_role_probabilities(mem.role_logits, min_features=min_p)
        else:
            probs = raw_probs.astype(np.float64)
        ge = torch.zeros(p, device=mem.col_mean.device)
        gm = torch.zeros(p, device=mem.col_mean.device)
        gt = torch.zeros(p, device=mem.col_mean.device)
        ge[mem.nuis_idx] = mem.max_gate("er")
        gm[mem.nuis_idx] = mem.max_gate("m")
        gt[mem.cate_idx] = mem.max_gate("tau")
        if mem.nuis_pair_a is not None and mem.g_per is not None and mem.g_pm is not None:
            ge.scatter_reduce_(0, mem.nuis_pair_a, mem.g_per, reduce="amax", include_self=True)
            ge.scatter_reduce_(0, mem.nuis_pair_b, mem.g_per, reduce="amax", include_self=True)
            gm.scatter_reduce_(0, mem.nuis_pair_a, mem.g_pm, reduce="amax", include_self=True)
            gm.scatter_reduce_(0, mem.nuis_pair_b, mem.g_pm, reduce="amax", include_self=True)
        if mem.cate_pair_a is not None and mem.g_ptau is not None:
            gt.scatter_reduce_(0, mem.cate_pair_a, mem.g_ptau, reduce="amax", include_self=True)
            gt.scatter_reduce_(0, mem.cate_pair_b, mem.g_ptau, reduce="amax", include_self=True)
        ge_np, gm_np, gt_np = ge.cpu().numpy(), gm.cpu().numpy(), gt.cpu().numpy()
        rh_np = None if mem.role_hints is None else mem.role_hints.detach().cpu().numpy()
        rows = []
        for j in range(p):
            p_sig = float(1.0 - probs[j, 0])
            pred_role = (
                ROLE_NAMES[1 + int(probs[j, 1:].argmax())] if p_sig >= 0.5 else "noise"
            )
            p_conf = float(probs[j, ROLE_NAMES.index("confounder")])
            p_mod = float(probs[j, ROLE_NAMES.index("modifier")])
            p_dual = float(probs[j, ROLE_NAMES.index("dual_role")])
            row = {
                "feature": names[j],
                "predicted_role": pred_role,
                "p_signal": p_sig,
                "p_any_confounder": p_conf + p_dual,
                "p_any_modifier": p_mod + p_dual,
                "gate_propensity": float(ge_np[j]),
                "gate_outcome": float(gm_np[j]),
                "gate_cate": float(gt_np[j]),
                "raw_signal_score": float(1.0 - raw_probs[j, 0]),
            }
            if rh_np is not None:
                row["hinted_confounder"] = bool(rh_np[j, 0] > 0.5)
                row["hinted_modifier"] = bool(rh_np[j, 1] > 0.5)
            for r_i, r_name in enumerate(ROLE_NAMES):
                row[f"p_{r_name}"] = float(probs[j, r_i])
            rows.append(row)
        rows.sort(
            key=lambda r: (r["p_signal"], max(r["gate_outcome"], r["gate_cate"])),
            reverse=True,
        )
        return rows


def calibrate_role_probabilities(
    role_logits: torch.Tensor | np.ndarray, *, max_iter: int = 50, min_features: int = 0
) -> tuple[np.ndarray, float, float]:
    """Calibrate balanced-loss 6-class ``role_logits`` to empirical cohort sparsity.

    Because training balances noise and non-noise columns 50/50 so 99% noise does not
    collapse logits to all-noise, raw softmax probabilities over-call non-noise at large P.
    This uses Normalized Saerens EM (enforcing the exact likelihood-ratio identity
    ``E[LR | noise] == 1`` with zero Gaussian assumption on the null tail) to recover
    cohort-calibrated posterior probabilities while preserving exact column ranking.

    With fewer than ``min_features`` columns the cohort carries too little information about
    its sparsity, so the raw softmax probabilities are returned uncalibrated (with their mean
    signal probability as the prior and ``c_null = 1``); ``SparseTabularCausalPFN`` passes
    ``small_p_em_min_features`` under ``small_p_fixes``.

    Returns ``(probs (P, 6), estimated_signal_prior, c_null)``.
    """
    logits_np = (
        role_logits.detach().float().cpu().numpy()
        if isinstance(role_logits, torch.Tensor)
        else np.asarray(role_logits, dtype=np.float64)
    )
    p = len(logits_np)
    if p == 0:
        return np.empty((0, NUM_ROLES), dtype=np.float64), 0.0, 1.0
    if p < int(min_features):
        z = logits_np.astype(np.float64)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        raw = z / z.sum(axis=1, keepdims=True)
        return raw, float((1.0 - raw[:, 0]).mean()), 1.0

    l0 = logits_np[:, 0].astype(np.float64)
    ls_max = logits_np[:, 1:].max(axis=1).astype(np.float64)
    l_sig = ls_max + np.log(
        np.exp(logits_np[:, 1:].astype(np.float64) - ls_max[:, None]).sum(axis=1)
    )
    log_lr = np.clip(l_sig - l0, -25.0, 25.0)
    lr_raw = np.exp(log_lr)

    pi = min(0.25, max(10.0 / max(p, 1), 1.0 / max(p, 1)))
    c_null = 1.0
    for _ in range(max_iter):
        lr = lr_raw / max(c_null, 1e-4)
        num = pi * lr
        p_sig = num / (1.0 - pi + num)
        w0 = float((1.0 - p_sig).sum())
        if w0 > 1.0:
            c_new = float(np.clip(((1.0 - p_sig) * lr_raw).sum() / w0, 0.25, 2.0))
            c_null = 0.7 * c_new + 0.3 * c_null
        pi_new = float(np.clip((p_sig.sum() + 0.5) / (p + 1.0), 0.25 / p, 0.75))
        if abs(pi_new - pi) < 1e-6:
            pi = pi_new
            break
        pi = pi_new

    lr = lr_raw / max(c_null, 1e-4)
    p_sig = (pi * lr) / (1.0 - pi + pi * lr)
    cond = np.exp(logits_np[:, 1:].astype(np.float64) - l_sig[:, None])
    probs = np.empty((p, NUM_ROLES), dtype=np.float64)
    probs[:, 0] = 1.0 - p_sig
    probs[:, 1:] = p_sig[:, None] * cond
    return probs, float(pi), float(c_null)


def format_role_summary(report: list[dict], *, top_k: int = 15) -> str:
    """Format a compact stdout summary of top confounders, modifiers, and instruments."""
    p_total = len(report)
    if p_total == 0:
        return "No candidate features in role report."
    est_active = sum(float(r.get("p_signal", 1.0 - r.get("p_noise", 1.0))) for r in report)
    n_called = sum(1 for r in report if r.get("predicted_role") != "noise")
    lines = [
        f"=== SparseTabularCausalPFN Feature Role Summary (P={p_total}) ===",
        f"Estimated active features: ~{est_active:.1f} / {p_total} "
        f"({100.0 * (1.0 - est_active / max(p_total, 1)):.1f}% noise) | "
        f"features with p_signal >= 0.50: {n_called}",
    ]

    def _section(title: str, rows: list[dict], cols: list[tuple[str, str]]):
        lines.append("")
        lines.append(title)
        hdr = f"  {'Feature':<36s}" + "".join(f" {lbl:>9s}" for lbl, _ in cols) + "  Role"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        for r in rows[:top_k]:
            fname = str(r["feature"])
            if len(fname) > 36:
                fname = fname[:33] + "..."
            vals = "".join(f" {float(r.get(key, 0.0)):9.3f}" for _, key in cols)
            lines.append(f"  {fname:<36s}{vals}  {r.get('predicted_role', 'noise')}")

    conf_rows = sorted(
        report,
        key=lambda r: (
            float(r.get("p_any_confounder", r.get("p_confounder", 0.0) + r.get("p_dual_role", 0.0))),
            float(r.get("gate_outcome", 0.0)) + float(r.get("gate_propensity", 0.0)),
        ),
        reverse=True,
    )
    _section(
        f"Top {min(top_k, p_total)} Suspected Confounders (ranked by p_confounder + p_dual_role):",
        conf_rows,
        [
            ("p_any_c", "p_any_confounder"),
            ("p_conf", "p_confounder"),
            ("p_dual", "p_dual_role"),
            ("gate_e", "gate_propensity"),
            ("gate_m", "gate_outcome"),
        ],
    )

    mod_rows = sorted(
        report,
        key=lambda r: (
            float(r.get("p_any_modifier", r.get("p_modifier", 0.0) + r.get("p_dual_role", 0.0))),
            float(r.get("gate_cate", 0.0)),
        ),
        reverse=True,
    )
    _section(
        f"Top {min(top_k, p_total)} Suspected Effect Modifiers (ranked by p_modifier + p_dual_role):",
        mod_rows,
        [
            ("p_any_m", "p_any_modifier"),
            ("p_mod", "p_modifier"),
            ("p_dual", "p_dual_role"),
            ("gate_tau", "gate_cate"),
            ("p_sig", "p_signal"),
        ],
    )

    inst_rows = sorted(
        report,
        key=lambda r: float(r.get("p_instrument", 0.0)),
        reverse=True,
    )
    _section(
        f"Top {min(min(top_k, 10), p_total)} Suspected Pure Instruments (suppressed in nuisance gates):",
        inst_rows[: min(top_k, 10)],
        [
            ("p_inst", "p_instrument"),
            ("gate_e", "gate_propensity"),
            ("gate_m", "gate_outcome"),
            ("p_sig", "p_signal"),
        ],
    )
    return "\n".join(lines)
