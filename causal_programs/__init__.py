"""causal_programs: a small numpy-only language for causal data-generating programs.

Overview
--------
A *causal program* (JSON, schema ``causal_program_v1``) describes a distribution over
datasets with a binary treatment, a binary adverse-event outcome, and covariates:

* ``kind: "tabular"`` programs declare their columns (type, role, shared latent
  factors, missingness) and :func:`simulate` returns a study in the tabular causal
  PFN prior's format (``X``, ``M``, ``t``, ``y``, ``true_propensity``, ``true_y0``,
  ``true_y1``, ``true_ite``, ``roles``, ``meta``).
* ``kind: "record"`` programs name the documented record columns they read
  (``requires``) and :func:`simulate_on_records` evaluates their mechanism over
  existing patient records.

Three expression trees (:mod:`causal_programs.expr`) define the mechanism: treatment
(propensity), outcome (control risk), and effect (heterogeneity), with a link
(logit, cloglog, probit, rd), an effect regime (benefit, harm, crossover, null), and
targets (treatment rate, control risk, effect size) calibrated in sample. Knots and
thresholds are quantiles, and every column is robustly scaled, so programs are
scale-free. The formulas are in :mod:`causal_programs.program`.

A grammar (JSON, schema ``causal_grammar_v1``; :mod:`causal_programs.grammar`) is a
hierarchical, simplicity-weighted prior over programs: a mixture of complexity
regimes, beta-geometric role counts, Dirichlet-multinomial column types, missingness
mechanisms, and expression productions, quantized parameter grids, and top-level
macros (external generators or named programs). :func:`sample_program` draws from it
and :func:`description_length` gives the exact ``-log2`` probability of any program,
used to score novelty.

Modules
-------
* :mod:`~causal_programs.schema`: vocabulary and quantized parameter specs.
* :mod:`~causal_programs.expr`: expression nodes, the operator registry ``OPS``,
  :func:`evaluate`.
* :mod:`~causal_programs.covariates`: tabular column generation and missingness.
* :mod:`~causal_programs.program`: :func:`validate`, :func:`canonicalize`,
  :func:`canonical_json`, :func:`program_sha256`, :func:`simulate`,
  :func:`simulate_on_records`.
* :mod:`~causal_programs.grammar`: :class:`Grammar`, :func:`sample_program`,
  :func:`sample`, :func:`description_length`, :func:`mechanism_description_length`,
  :func:`dl_quantiles`.
* :mod:`~causal_programs.plugins`: :func:`load_plugins` (explicit only).
* :mod:`~causal_programs.catalog`: the language reference printed by
  ``python -m causal_programs catalog``.

Command line::

    python -m causal_programs catalog [--json]
    python -m causal_programs validate FILE [--observed-columns a,b] [--plugins DIR]
    python -m causal_programs dl FILE --grammar GRAMMAR.json [--plugins DIR] [--json]

Examples ship in ``causal_programs/examples/``: ``default_grammar.json`` (three
regimes, all base operators, no macros) and ``one_confounder_one_modifier.json``.

The package imports only the standard library and numpy; it never imports ``oci``,
``heldout_bench``, or ``synthetic_data``.
"""

from __future__ import annotations

from pathlib import Path

from .expr import OPS, OpSpec, evaluate
from .grammar import (
    DLResult,
    Grammar,
    GrammarError,
    description_length,
    dl_quantiles,
    grammar_sha256,
    mechanism_description_length,
    sample,
    sample_program,
)
from .numeric import robust_scale
from .plugins import load_plugins, unload_plugins
from .program import (
    canonical_json,
    canonicalize,
    program_sha256,
    regime_deltas,
    simulate,
    simulate_on_records,
    validate,
)
from .schema import GRAMMAR_SCHEMA, PROGRAM_SCHEMA, ROLE_CODES, ParamSpec, ProgramError

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
DEFAULT_GRAMMAR_PATH = EXAMPLES_DIR / "default_grammar.json"

__all__ = [
    "DEFAULT_GRAMMAR_PATH",
    "EXAMPLES_DIR",
    "GRAMMAR_SCHEMA",
    "OPS",
    "PROGRAM_SCHEMA",
    "ROLE_CODES",
    "DLResult",
    "Grammar",
    "GrammarError",
    "OpSpec",
    "ParamSpec",
    "ProgramError",
    "canonical_json",
    "canonicalize",
    "description_length",
    "dl_quantiles",
    "evaluate",
    "grammar_sha256",
    "load_plugins",
    "mechanism_description_length",
    "program_sha256",
    "regime_deltas",
    "robust_scale",
    "sample",
    "sample_program",
    "simulate",
    "simulate_on_records",
    "unload_plugins",
    "validate",
]
