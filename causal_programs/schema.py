"""Shared vocabulary of the causal program language.

Everything a program may name (column types and roles, missingness mechanisms,
links, effect regimes, target parameters) and every quantized parameter
(:class:`ParamSpec`: kind, allowed range, quantization step, default) is
declared here once, so the validator, the simulator, the grammar, and the
catalog read the same definitions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

PROGRAM_SCHEMA = "causal_program_v1"
GRAMMAR_SCHEMA = "causal_grammar_v1"

KINDS = ("tabular", "record")
CELLS = ("primary", "secondary_latent", "secondary_positivity")
BINARY_LINKS = ("logit", "cloglog", "probit", "rd")
CONTINUOUS_LINKS = ("identity",)
SURVIVAL_LINKS = ("cox",)
LINKS = (*BINARY_LINKS, *CONTINUOUS_LINKS, *SURVIVAL_LINKS)
REGIMES = ("benefit", "harm", "crossover", "null")
SLOTS = ("treatment", "outcome", "effect")


def link_outcome_type(link: str) -> str:
    if link in CONTINUOUS_LINKS:
        return "continuous"
    if link in SURVIVAL_LINKS:
        return "survival"
    return "binary"

#: Declared column roles, in canonical column order.
ROLES = ("confounder", "dual", "modifier", "prognostic", "instrument", "noise", "latent")
#: Roles a grammar draws counts for (latent columns exist only in secondary cells).
GRAMMAR_ROLES = ROLES[:-1]
#: Output role codes, matching ``oci.tabular_pfn.prior.ROLE_NAMES``.
ROLE_CODES = {"noise": 0, "instrument": 1, "prognostic": 2, "confounder": 3, "modifier": 4, "dual": 5}
#: Declared roles each mechanism slot may read in a tabular program (latent columns may
#: additionally be read by every slot in secondary cells).
SLOT_ELIGIBLE_ROLES = {
    "treatment": ("confounder", "dual", "instrument"),
    "outcome": ("confounder", "dual", "prognostic"),
    "effect": ("modifier", "dual"),
}

MISSING_MECHANISMS = ("none", "mcar", "mar", "mnar")

PROPENSITY_CLIP = (0.03, 0.97)
RD_CLIP = (0.01, 0.99)
WINSOR_PERCENTILES = (5.0, 95.0)
#: Effect sizes are probabilities on the ``rd`` link, so they are capped there.
RD_MAX_EFFECT_SIZE = 0.5

MAX_DEPTH = 12
MAX_NODES = 4096
MAX_COLUMNS = 10000

NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")


class ProgramError(ValueError):
    """A program (or one of its parts) is not valid in the language."""


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class ParamSpec:
    """One quantized parameter: ``kind`` is ``"float"`` or ``"int"``.

    Floats must be multiples of ``step`` (within 1e-6 steps of float noise) and are
    normalized to ``round(k * step, 10)``; ints must be integral. Both must lie in
    ``[lo, hi]``; ``nonzero`` excludes 0.
    """

    name: str
    kind: str
    lo: float
    hi: float
    step: float = 1.0
    default: Any = None
    nonzero: bool = False
    description: str = ""

    def quantize(self, value: Any, where: str) -> int | float:
        label = f"{where}: {self.name}"
        if not is_number(value) or not math.isfinite(float(value)):
            raise ProgramError(f"{label} must be a finite number, got {value!r}")
        if self.kind == "int":
            if abs(float(value) - round(float(value))) > 1e-9:
                raise ProgramError(f"{label} must be an integer, got {value!r}")
            out: int | float = round(float(value))
        else:
            ratio = float(value) / self.step
            k = round(ratio)
            if abs(ratio - k) > 1e-6:
                raise ProgramError(f"{label}={value!r} is not a multiple of {self.step:g}")
            out = float(round(k * self.step, 10)) + 0.0
        if out < self.lo - 1e-12 or out > self.hi + 1e-12:
            raise ProgramError(f"{label}={value!r} is outside [{self.lo:g}, {self.hi:g}]")
        if self.nonzero and out == 0:
            raise ProgramError(f"{label} must be nonzero")
        return out

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "min": self.lo, "max": self.hi}
        if self.kind == "float":
            out["step"] = self.step
        if self.default is not None:
            out["default"] = self.default
        if self.nonzero:
            out["nonzero"] = True
        if self.description:
            out["description"] = self.description
        return out


def quantile_param(name: str, description: str = "") -> ParamSpec:
    return ParamSpec(name, "float", 0.01, 0.99, 0.01, description=description or
                     f"{name}: a quantile of the argument's empirical distribution in the sample")


@dataclass(frozen=True)
class ColumnType:
    """A tabular column type: its parameters and how expressions scale it."""

    name: str
    params: tuple[ParamSpec, ...]
    description: str
    generation: str
    #: Always ``log1p``-scaled when read by an expression (counts).
    log1p: bool = False
    #: The ``heavy_tailed`` flag (``log1p``-scaling) changes how expressions read it.
    heavy_eligible: bool = False


_RATE = ParamSpec("rate", "float", 0.05, 20.0, 0.05, default=1.0, description="mean count multiplier")

COLUMN_TYPES: dict[str, ColumnType] = {
    "continuous_gaussian": ColumnType(
        "continuous_gaussian", (), "Gaussian measurement", "x = z", heavy_eligible=True),
    "continuous_lognormal": ColumnType(
        "continuous_lognormal",
        (ParamSpec("sigma", "float", 0.1, 2.0, 0.05, default=0.5, description="log-scale SD"),),
        "right-skewed positive measurement", "x = exp(sigma * z)", heavy_eligible=True),
    "continuous_t": ColumnType(
        "continuous_t",
        (ParamSpec("df", "int", 2, 30, default=5, description="degrees of freedom"),),
        "heavy-tailed measurement (lab outliers)",
        "x = z * sqrt(df / c), c ~ chi-square(df) drawn per row", heavy_eligible=True),
    "bimodal": ColumnType(
        "bimodal",
        (ParamSpec("sep", "float", 0.5, 6.0, 0.25, default=2.0, description="gap between modes"),
         ParamSpec("weight", "float", 0.05, 0.95, 0.05, default=0.5,
                   description="fraction of rows in the upper mode")),
        "two-population measurement",
        "x = 0.6 * z + sep * [z > Phi^-1(1 - weight)]", heavy_eligible=True),
    "binary": ColumnType(
        "binary",
        (ParamSpec("prevalence", "float", 0.01, 0.99, 0.01, default=0.3,
                   description="expected fraction of ones"),),
        "0/1 indicator", "x = [z > Phi^-1(1 - prevalence)]"),
    "ordinal": ColumnType(
        "ordinal",
        (ParamSpec("levels", "int", 3, 7, default=4, description="number of levels 0..levels-1"),),
        "ordered score (ECOG, grade, stage)",
        "x = number of cut points below z; level j has probability proportional to 0.6^j",
        heavy_eligible=True),
    "categorical": ColumnType(
        "categorical",
        (ParamSpec("levels", "int", 3, 8, default=3, description="number of levels k"),),
        "unordered category; output as k-1 indicator columns name=1..name=k-1 (level 0 is the "
        "reference); expressions read one level's indicator with col(name, level)",
        "level probabilities ~ Dirichlet(2,...,2) per dataset (clipped to [0.04, 0.9]); "
        "level = cut of z at their cumulative normal quantiles"),
    "count": ColumnType(
        "count", (_RATE,), "event count (visits, metastatic sites)",
        "x ~ Poisson(rate * exp(0.6 z - 0.18)), capped at 1000", log1p=True),
    "zero_inflated_count": ColumnType(
        "zero_inflated_count",
        (_RATE, ParamSpec("zero_frac", "float", 0.05, 0.95, 0.05, default=0.5,
                          description="fraction of structural zeros")),
        "count with structural zeros (ED visits, hospitalizations)",
        "x = 0 if z < Phi^-1(zero_frac) else Poisson(rate * exp(0.6 z - 0.18)), capped at 1000",
        log1p=True),
}

FACTOR_PARAMS = {
    "factors": ParamSpec("factors", "int", 0, 8, default=0, description="number of shared latent factors"),
    "loading_scale": ParamSpec("loading_scale", "float", 0.05, 4.0, 0.05, default=1.0,
                               description="SD of the random factor loadings"),
}

MISSING_PARAMS = {
    "rate": ParamSpec("rate", "float", 0.01, 0.95, 0.01, description="expected missing fraction"),
    "strength": ParamSpec("strength", "float", -4.0, 4.0, 0.05, default=1.0, nonzero=True,
                          description="logit slope of missingness per SD of the driver"),
}

TARGET_PARAMS = {
    "treat_rate": ParamSpec("treat_rate", "float", 0.05, 0.95, 0.01,
                            description="mean propensity (intercept calibrated in sample)"),
    "control_risk": ParamSpec("control_risk", "float", 0.02, 0.95, 0.01,
                              description="mean control-arm risk p0 (intercept calibrated in sample)"),
    "treat_strength": ParamSpec("treat_strength", "float", 0.05, 8.0, 0.05, default=1.0,
                                description="logit-scale SD of the treatment term"),
    "outcome_strength": ParamSpec("outcome_strength", "float", 0.05, 8.0, 0.05, default=1.0,
                                  description="link-scale SD of the outcome term"),
    "effect_size": ParamSpec("effect_size", "float", 0.01, 3.0, 0.01,
                             description=f"effect scale on the link (a probability, at most "
                                         f"{RD_MAX_EFFECT_SIZE:g}, for link rd)"),
    "hte_ratio": ParamSpec("hte_ratio", "float", 0.05, 3.0, 0.05, default=0.5,
                           description="heterogeneity SD relative to the mean effect (benefit/harm)"),
    "control_mean": ParamSpec("control_mean", "float", -100.0, 100.0, 0.1, default=0.0,
                              description="mean control-arm outcome for link identity"),
    "noise_sd": ParamSpec("noise_sd", "float", 0.1, 10.0, 0.05, default=1.0,
                          description="residual outcome noise SD for link identity"),
    "event_rate": ParamSpec("event_rate", "float", 0.15, 0.90, 0.01, default=0.55,
                            description="target marginal observed event fraction for link cox"),
    "weibull_shape": ParamSpec("weibull_shape", "float", 0.5, 3.0, 0.05, default=1.2,
                               description="Weibull baseline hazard shape k for link cox"),
    "censor_dependence": ParamSpec("censor_dependence", "float", 0.0, 1.0, 0.05, default=0.0,
                                   description="covariate-dependent right-censoring strength for link cox"),
}

WEIGHT_PARAM = ParamSpec("w", "float", -5.0, 5.0, 0.05, nonzero=True, description="term weight")
CONST_PARAM = ParamSpec("value", "float", -10.0, 10.0, 0.05, description="constant value")
LEVEL_PARAM = ParamSpec("level", "int", 0, 63, description="categorical level whose indicator is read")
QUANTILE_PARAM = quantile_param("q")
