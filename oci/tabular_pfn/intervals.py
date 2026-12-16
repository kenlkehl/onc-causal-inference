"""Patient-level sampling-variability intervals from paired context resampling.

The unit is an independent context patient. The query and pretrained weights
stay fixed. No knowledge of query outcomes or counterfactuals is needed.
These intervals measure sampling variability, with no correction for model
bias, confounding, censoring assumptions, or extrapolation.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import tempfile
import warnings
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pyarrow as pa


@dataclass(frozen=True)
class BootstrapCI:
    """Resample whole patients within each treatment arm, preserving arm sizes."""

    resamples: int = 1000
    level: float = 0.95
    seed: int = 42
    simultaneous: bool = False

    def __post_init__(self):
        if type(self.resamples) is not int or self.resamples < 2:
            raise ValueError("Use at least two bootstrap resamples")
        if not (0 < self.level < 1):
            raise ValueError("Confidence level must be strictly between 0 and 1")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Use a nonnegative 63-bit bootstrap seed")
        if self.resamples * (1 - self.level) / 2 < 10 - 1e-10:
            warnings.warn(
                "Fewer than 10 expected bootstrap draws in each tail. "
                "Use more resamples for stable endpoints.",
                stacklevel=2,
            )

    @staticmethod
    def validate(treatment: np.ndarray, fold: int = 0):
        if not isinstance(fold, (int, np.integer)) or isinstance(fold, (bool, np.bool_)) or fold < 0:
            raise ValueError("Expected a nonnegative integer fold")
        t = np.asarray(treatment)
        if t.ndim != 1 or not np.isin(t, [0, 1]).all():
            raise ValueError(
                "Bootstrap requires a binary treatment per context patient"
            )
        arms = [np.flatnonzero(t == a) for a in (0, 1)]
        if min(map(len, arms)) < 2:
            raise ValueError(
                "Bootstrap requires at least two context patients per arm in every split"
            )
        return arms

    def indices(self, treatment: np.ndarray, fold: int):
        arms = self.validate(treatment, fold)
        # Use a stream separate from cohort selection and fold assignment.
        rng = np.random.default_rng(
            np.random.SeedSequence(self.seed, spawn_key=(fold,))
        )
        for _ in range(self.resamples):
            index = np.empty(len(treatment), dtype=np.int64)
            for rows in arms:
                index[rows] = rng.choice(rows, len(rows), replace=True)
            yield index


def add_ci_arguments(parser: argparse.ArgumentParser, *, curves: bool = False):
    group = parser.add_argument_group("Patient-level uncertainty")
    group.add_argument(
        "--ci-resamples",
        type=int,
        help="Estimate sampling variability by paired context resampling (e.g. 1000). No correction for bias or guarantee of causal coverage.",
    )
    group.add_argument(
        "--ci-level", type=float, help="Nominal confidence level (default 0.95)"
    )
    group.add_argument("--ci-seed", type=int, help="Bootstrap RNG seed (default 42)")
    if curves:
        group.add_argument(
            "--ci-simultaneous",
            action="store_true",
            help="Also compute approximate bands over the requested supported landmarks per curve",
        )


def ci_from_args(args) -> BootstrapCI | None:
    # Keep programmatically constructed prediction namespaces backwards compatible.
    n = getattr(args, "ci_resamples", None)
    level = getattr(args, "ci_level", None)
    seed = getattr(args, "ci_seed", None)
    simultaneous = getattr(args, "ci_simultaneous", False)
    if n is None:
        if level is not None or seed is not None or simultaneous:
            raise ValueError("Specify --ci-resamples to enable interval estimation")
        return None
    return BootstrapCI(
        n, 0.95 if level is None else level, 42 if seed is None else seed, simultaneous
    )


def patient_id_key(value):
    """Comparison key only. Keep the original Arrow identifier in the output."""
    text = str(value).strip()
    if value is None or not text or text.lower() in {"nan", "nat", "none", "<na>"}:
        raise ValueError("Patient IDs must be present, unique and nonempty")
    # Unify Arrow integer and floating-point IDs and mixed CSV/Parquet types.
    # Text IDs with leading zeroes retain their spelling.
    if not (isinstance(value, str) and len(text) > 1 and text[0] == "0" and text[1].isdigit()):
        try:
            number = Decimal(text)
        except InvalidOperation:
            pass
        else:
            if not number.is_finite():
                raise ValueError("Patient IDs must be finite")
            return number
    return text


def arm_support(treatment, followup, horizon):
    """Numbers observed and event-free immediately before a direct RMST horizon."""
    return np.array(
        [[np.sum((treatment == a) & (followup >= horizon))] for a in (0, 1)]
    )


def append_intervals(table: pa.Table, ci: BootstrapCI, columns: dict[str, np.ndarray]):
    """Retain prediction columns and encode unsupported bounds as actual nulls."""
    method = "patient_lopo_stratified_percentile_sampling_variability"
    for name, value, dtype in [
        ("ci_method", method, pa.string()),
        ("ci_level", ci.level, pa.float64()),
        ("ci_resamples", ci.resamples, pa.int64()),
        ("ci_seed", ci.seed, pa.int64()),
    ]:
        table = table.append_column(
            name, pa.repeat(pa.scalar(value, type=dtype), len(table))
        )
    if ci.simultaneous:
        table = table.append_column(
            "band_method",
            pa.repeat(
                pa.scalar("two_sided_standardized_percentile_extrema"), len(table)
            ),
        )
    for name, values in columns.items():
        a = values.ravel()
        if a.dtype.kind == "f":
            table = table.append_column(name, pa.array(a, mask=np.isnan(a)))
        else:
            table = table.append_column(name, pa.array(a))
    return table


# Draws are stored by arm, never by marginal quantiles alone. Bound RAM when
# scoring many patients by backing large arrays with an anonymous temporary file.
_WORK_BYTES = 128 * 1024**2


@contextmanager
def _workspace(shape):
    if int(np.prod(shape)) * 8 <= _WORK_BYTES:
        yield np.empty(shape, dtype=np.float64)
    else:
        with tempfile.TemporaryFile() as f:
            data = np.memmap(f, mode="w+", dtype=np.float64, shape=shape)
            try:
                yield data
            finally:
                # The contents are scratch space. No views escape this context.
                data._mmap.close()


def _limits(draws, original, support, low, high, ci):
    """One estimate at a time, with shape (replicates, patients, landmarks)."""
    tail = (1.0 - ci.level) / 2.0
    lo, hi = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    good = np.broadcast_to(support, lo.shape) & (hi > lo)
    bounds = {"ci_lower": lo, "ci_upper": hi}
    if ci.simultaneous:
        sd = draws.std(axis=0, ddof=1)
        good &= sd > 0
        # Use the same two percentile tails for each point and the extrema
        # over time. A draw's minimum (maximum) is at most (at least) each
        # included coordinate, even for asymmetric or shifted distributions.
        scaled = (draws - original) / np.where(good, sd, 1.0)
        valid = good.any(axis=-1)
        minimum = np.where(good, scaled, np.inf).min(axis=-1)
        maximum = np.where(good, scaled, -np.inf).max(axis=-1)
        lower = np.quantile(np.where(valid, minimum, 0.0), tail, axis=0)
        upper = np.quantile(np.where(valid, maximum, 0.0), 1.0 - tail, axis=0)
        bounds.update(
            band_lower=np.minimum(lo, original + lower[:, None] * sd),
            band_upper=np.maximum(hi, original + upper[:, None] * sd),
        )
    return {k: np.where(good, np.clip(v, low, high), np.nan) for k, v in bounds.items()}


def paired_intervals(
    treatment: np.ndarray,
    point: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    ci: BootstrapCI,
    *,
    outcome: str,
    days: np.ndarray | None = None,
    at_risk: np.ndarray | None = None,
    fold: int = 0,
) -> dict[str, np.ndarray]:
    """Return a vector per column in query-major, then landmark order.

    For scalar endpoints, point and predict(indices) are (patients, 2) arm
    means in natural units. For curves they are (patients, 2, times, 2)
    with survival probability and restricted mean days as the last axis.
    Every call must recondition the model on the indexed *context* only.
    """
    ci.validate(treatment, fold)
    if outcome == "binary":
        specs = [(("risk_control", "risk_treated", "risk_difference"), 1.0, 1.0)]
    elif outcome == "continuous":
        specs = [
            (("outcome_control", "outcome_treated", "treatment_effect"), None, 1.0)
        ]
    elif outcome in ("curve", "rmst"):
        days = np.asarray(days, float)
        if (
            days.ndim != 1
            or not len(days)
            or not np.all(np.isfinite(days) & (days > 0))
        ):
            raise ValueError("Supply positive finite horizons in days")
        at_risk = np.asarray(at_risk)
        if (at_risk.shape != (2, len(days)) or at_risk.dtype.kind not in "ifu"
                or not np.all(np.isfinite(at_risk) & (at_risk >= 0) & (at_risk == np.floor(at_risk)))):
            raise ValueError("Supply arm-specific at-risk counts for each horizon")
        if outcome == "curve":
            specs = [
                (("survival_0", "survival_1", "survival_difference_pp"), 1.0, 100.0),
                (("rmst_0_days", "rmst_1_days", "rmst_difference_days"), days, 1.0),
            ]
        else:
            if len(days) != 1:
                raise ValueError("Direct RMST takes a single horizon")
            specs = [
                (
                    ("rmst_control_days", "rmst_treated_days", "rmst_difference_days"),
                    days,
                    1.0,
                )
            ]
    else:
        raise ValueError(f"Patient-level bootstrap unavailable for {outcome!r}")
    if ci.simultaneous and outcome != "curve":
        raise ValueError("Simultaneous bands require a survival curve")
    if outcome in ("binary", "continuous") and (
        days is not None or at_risk is not None
    ):
        raise ValueError("Follow-up is only meaningful for RMST and survival curves")
    point = np.asarray(point, float)
    if point.ndim == 0:
        raise ValueError("Expected an array of treatment-specific means")
    h = len(days) if outcome == "curve" else 1
    shape = (len(point), 2, h, len(specs)) if outcome == "curve" else (len(point), 2)
    if point.shape != shape or not len(point) or not np.isfinite(point).all():
        raise ValueError(f"Expected finite arm predictions with shape {shape}")
    support = np.ones((2, h), bool) if at_risk is None else np.asarray(at_risk) > 0
    n = len(point)
    output = {
        "ci_degenerate": np.zeros((n, h), dtype=bool),
        "ci_context_size": np.full((n, h), len(treatment), dtype=np.int64),
    }
    if outcome == "rmst":
        for i, arm in enumerate(("control", "treated")):
            output["ci_at_risk_" + arm] = np.full(n, at_risk[i, 0], dtype=np.int64)
    sides = ("ci_lower", "ci_upper") + (("band_lower", "band_upper") if ci.simultaneous else ())
    for names, _, _ in specs:
        for name in names:
            for side in sides:
                output[f"{name}_{side}"] = np.full((n, h), np.nan)
    if not support.any():
        return {key: values.ravel() for key, values in output.items()}

    # Keep the replicates for a tile of patients together on disk. Each
    # prediction still writes one contiguous slice per tile, once per draw.
    block = min(n, max(1, _WORK_BYTES // (8 * ci.resamples * h * 2 * len(specs) * 5)))
    tiles = (n + block - 1) // block
    block = (n + tiles - 1) // tiles
    with _workspace((tiles, ci.resamples, block, 2, h, len(specs))) as raw:
        for b, index in enumerate(ci.indices(treatment, fold)):
            try:
                row = np.asarray(predict(index))
                if row.shape != shape or not np.isfinite(row).all():
                    raise ValueError(
                        f"Expected finite bootstrap predictions with shape {shape}"
                    )
            except (ValueError, FloatingPointError) as exc:
                raise ValueError(
                    f"Context bootstrap failed on draw {b + 1} of {ci.resamples}: {exc}"
                ) from exc
            values = row.reshape(n, 2, h, len(specs))
            for tile, start in enumerate(range(0, n, block)):
                part = values[start:start + block]
                raw[tile, b, :len(part)] = part

        point = point.reshape(n, 2, h, len(specs))
        for tile, start in enumerate(range(0, n, block)):
            sl = slice(start, start + block)
            draws = raw[tile, :, :min(block, n - start)]
            for j, (names, cap, multiplier) in enumerate(specs):
                v, p = draws[:, :, :, :, j], point[sl, :, :, j]
                for a, name in enumerate(names):
                    if a < 2:
                        samples, estimate = v[:, :, a], p[:, a]
                        available = support[a]
                        low, high = (-np.inf, np.inf) if cap is None else (0.0, cap)
                    else:
                        samples = multiplier * (v[:, :, 1] - v[:, :, 0])
                        estimate = multiplier * (p[:, 1] - p[:, 0])
                        available = support.all(axis=0)
                        high = np.inf if cap is None else cap * multiplier
                        low = -high
                    bounds = _limits(samples, estimate, available, low, high, ci)
                    output["ci_degenerate"][sl] |= available & np.isnan(
                        bounds["ci_lower"]
                    )
                    for suffix, values in bounds.items():
                        key = f"{name}_{suffix}"
                        output[key][sl] = values
    return {k: v.ravel() for k, v in output.items()}
