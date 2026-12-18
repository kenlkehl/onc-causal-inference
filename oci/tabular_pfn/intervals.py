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


def add_ci_arguments(parser: argparse.ArgumentParser):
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


def ci_from_args(args) -> BootstrapCI | None:
    # Keep programmatically constructed prediction namespaces backwards compatible.
    n = getattr(args, "ci_resamples", None)
    level = getattr(args, "ci_level", None)
    seed = getattr(args, "ci_seed", None)
    if n is None:
        if level is not None or seed is not None:
            raise ValueError("Specify --ci-resamples to enable interval estimation")
        return None
    return BootstrapCI(
        n, 0.95 if level is None else level, 42 if seed is None else seed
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


def paired_intervals(
    treatment: np.ndarray,
    point: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    ci: BootstrapCI,
    *,
    outcome: str,
    days: np.ndarray | None = None,
    at_risk: np.ndarray | None = None,
    followup: np.ndarray | None = None,
    fold: int = 0,
) -> dict[str, np.ndarray]:
    """Estimate paired arm and treatment-effect intervals for each query patient.

    Both point and predict(indices) supply (patients, 2) arm means in natural
    units. Each draw reconditions on the indexed context patients alone.
    """
    ci.validate(treatment, fold)
    support = np.ones(2, dtype=bool)
    if outcome == "binary":
        names = ("risk_control", "risk_treated", "risk_difference")
        cap = 1.0
    elif outcome == "continuous":
        names = ("outcome_control", "outcome_treated", "treatment_effect")
        cap = None
    elif outcome == "rmst":
        days = np.asarray(days, float)
        if days.shape != (1,) or not np.isfinite(days[0]) or days[0] <= 0:
            raise ValueError("Direct RMST takes a single positive finite horizon in days")
        at_risk = np.asarray(at_risk)
        if (
            at_risk.shape != (2, 1)
            or at_risk.dtype.kind not in "ifu"
            or not np.all(np.isfinite(at_risk) & (at_risk >= 0) & (at_risk == np.floor(at_risk)))
        ):
            raise ValueError("Supply arm-specific at-risk counts for the RMST horizon")
        support = at_risk[:, 0] > 0
        names = ("rmst_control_days", "rmst_treated_days", "rmst_difference_days")
        cap = days[0]
    else:
        raise ValueError(f"Patient-level bootstrap unavailable for {outcome!r}")
    if outcome != "rmst" and (days is not None or at_risk is not None):
        raise ValueError("Follow-up is only meaningful for RMST")
    point = np.asarray(point, float)
    if point.ndim == 0:
        raise ValueError("Expected an array of treatment-specific means")
    n = len(point)
    shape = (n, 2)
    if point.shape != shape or not n or not np.isfinite(point).all():
        raise ValueError(f"Expected finite arm predictions with shape {shape}")
    output = {
        "ci_degenerate": np.zeros(n, dtype=bool),
        "ci_context_size": np.full(n, len(treatment), dtype=np.int64),
    }
    if outcome == "rmst":
        for i, arm in enumerate(("control", "treated")):
            output["ci_at_risk_" + arm] = np.full(n, at_risk[i, 0], dtype=np.int64)
    for name in names:
        for side in ("lower", "upper"):
            output[f"{name}_ci_{side}"] = np.full(n, np.nan)
    valid = np.ones((ci.resamples, 2), dtype=bool)
    if outcome == "rmst" and support.any() and followup is None:
        raise ValueError("RMST bootstrap requires per-patient follow-up to assess resampled support")
    if followup is not None:
        followup = np.asarray(followup, float)
        if (outcome != "rmst" or followup.shape != treatment.shape or not np.isfinite(followup).all()
                or not np.array_equal(arm_support(treatment, followup, cap), at_risk)):
            raise ValueError("Expected aligned RMST follow-up matching arm support")
    if not support.any():
        return output

    # Keep the replicates for a tile of patients together on disk. Each
    # prediction still writes one contiguous slice per tile, once per draw.
    block = min(n, max(1, _WORK_BYTES // (8 * ci.resamples * 2 * 5)))
    tiles = (n + block - 1) // block
    block = (n + tiles - 1) // tiles
    tail = (1.0 - ci.level) / 2.0
    with _workspace((tiles, ci.resamples, block, 2)) as raw:
        for b, index in enumerate(ci.indices(treatment, fold)):
            if followup is not None:
                valid[b] = arm_support(treatment[index], followup[index], cap)[:, 0] > 0
                if not valid[b].any():
                    continue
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
            for tile, start in enumerate(range(0, n, block)):
                part = row[start:start + block]
                raw[tile, b, :len(part)] = part

        for tile, start in enumerate(range(0, n, block)):
            sl = slice(start, start + block)
            draws = raw[tile, :, :min(block, n - start)]
            for a, name in enumerate(names):
                if a < 2:
                    if not support[a]:
                        continue
                    samples = draws[:, :, a]
                else:
                    if not support.all():
                        continue
                    # Use the two arm predictions from the same resample.
                    samples = draws[:, :, 1] - draws[:, :, 0]
                if followup is not None:
                    keep = valid[:, a] if a < 2 else valid.all(1)
                    # Withhold limits if unsupported draws could fill a whole percentile tail.
                    if not keep.any() or (~keep).mean() >= tail - 1e-12:
                        output["ci_degenerate"][sl] = True
                        continue
                    samples = samples[keep]
                lo, hi = np.quantile(samples, [tail, 1.0 - tail], axis=0)
                if cap is not None:
                    low = 0.0 if a < 2 else -cap
                    lo, hi = np.clip(lo, low, cap), np.clip(hi, low, cap)
                good = hi > lo
                output["ci_degenerate"][sl] |= ~good
                output[f"{name}_ci_lower"][sl] = np.where(good, lo, np.nan)
                output[f"{name}_ci_upper"][sl] = np.where(good, hi, np.nan)
    return output
