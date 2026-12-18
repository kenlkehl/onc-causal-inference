"""Library profiler: what a prior library's training draws actually contain (``library profile``).

``python -m oci.rounds library profile --round N`` measures a ``prior_library_v1`` file the way
training samples it and writes a private JSON result and a short Markdown summary (designer
material: they hold expression structures and named-program results) under
``artifacts/prior_rounds/library_profiles/round_NN/``; ``--against M`` adds a comparison with round
M's library and ``--library [LABEL=]PATH`` profiles drafts and candidates
(``docs/pfn_prior_rounds_plan.md``, section 3). The console prints aggregates, hashes, and paths
only. Layers:

* **Structure** (grammar draws): declared roles, eligible columns and empty pools per equation,
  distinct inputs per equation and their union, treatment-outcome overlap, unused declared
  columns, repeated leaves, depth, operator kinds, branch use, and P before padding.
* **Effective inputs** (a subsample): each base column is permuted together with its
  missingness mask and level indicators, and the mechanism is recomputed with every sample
  statistic of the original evaluation fixed (standardizations, quantile thresholds and knots,
  the final slot standardization, and the treatment and outcome intercepts). The RMS changes in
  propensity, control risk, slot scores, and the risk difference (through the effect equation
  alone, and in total) are compared with prespecified tolerances; an effect input moves the
  effect score and the risk difference through the effect equation, so baseline-risk curvature
  under a nonlinear link never makes an outcome input an effect input (total risk-difference
  sensitivity is a separate measure). This is functional sensitivity: correlated inputs make
  some permutations unrealistic.
* **Realized behavior**: the intended effect regime against zero, constant nonzero, one-sign,
  and sign-changing risk differences ``D = true_y1 - true_y0``; the spread and tails of ``D``,
  propensity spread, clipping, overlap, sign prevalence, substantial crossover, and whether a
  flat effect comes from an empty modifier pool, a constant expression, or a flat nonconstant
  expression (a constant logit shift still varies ``D`` through baseline risk).
* **Repetition**: the most common expression structures after consistent renaming across the
  three equations (repeated-variable identity, roles, and operator order kept), top-ten share
  and collision rate, with exact canonical hashes reported separately.
* **Confounding bias**: ``B = sum(e*p1)/sum(e) - sum((1-e)*p0)/sum(1-e) - mean(p1-p0)``.
* **Training mixture**: whole-library draws through the training prior (the round's preset, or a
  labelled fallback that is not definitive): P after padding, and realized behavior at the
  training context sizes by source, family, and P stratum (expression measures only for program
  draws, with their own denominators).
* **Stream B**: library mechanisms bound to simulated longitudinal records
  (``synthetic_data.longitudinal._library_presence_mechanism``): attempted, bound, and fallback
  episodes, binding success by program complexity and by source (grammar or named draw),
  presence reads, and realized diversity; the training share uses the Stream-B library
  probability training uses (the round's multimodal preset's, else the library's
  ``stream_b.library_prob``, as ``scripts/train_programs_round.sh`` passes it).
* **Stream C**: library mechanisms assigned to rich-records patients as Stage-3 training
  assigns them, on the training split of the rich cache the round's multimodal preset names
  (``rich_cache_dir``, or ``--rich-cache-dir``): patients chosen as
  :meth:`~oci.longitudinal.rich_cache.RichRecordsEpisodeStore.sample_episode` chooses them
  (one cohort, one cancer, or the split) at log-uniform context sizes over the preset's
  ``rich_min_context``..``rich_max_context`` plus ``rich_query_size`` query patients, and the
  mechanism from ``RichRecordsEpisodeStore.episode_mechanism`` (the same generators and calls
  as training, with the library sampler training passes and the library's ``stream_c`` record
  programs and probability). Bound share (one minus the skip rate), attempts, record against
  bound grammar or named programs, scope, reads per bound program, distinct programs and
  collisions, realized behavior, the training share (the preset's ``rich_prob`` times the
  bound share), and effective inputs on a subsample of bound draws (the frozen-statistics
  permutations above, applied to the bound program on the episode's documented table). The
  cache's ``manifest.json`` SHA-256 is recorded; without a cache, or when the library's record
  programs read a column the cache does not document (training refuses such a library), the
  layer is recorded as missing with the reason.

Sampling is deterministic and separate from training. The grammar stream follows the plan's
recipe (one generator alternating :func:`causal_programs.sample_program` and
:func:`causal_programs.simulate`); effective inputs and the frozen-statistics evaluation use
generators of their own; the training mixture calls
:func:`oci.tabular_pfn.program_prior.sample_library_study` on fixed seeds; Streams B and C wrap
the library sampler in a recorder that passes the generator through unchanged, and Stream C's
episode seeds and sizes come from generators of their own. Nothing here modifies a sampler, so
no training RNG stream changes. Shares carry Wilson 95% intervals and comparisons Newcombe
intervals for differences of independent shares.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np

import causal_programs as cp
from causal_programs.covariates import generate_columns, uses_log1p
from causal_programs.expr import OPS, iter_refs
from causal_programs.grammar import _categorical
from causal_programs.numeric import (
    expit,
    inverse_link,
    rd_base,
    robust_scale,
    solve_intercept,
)
from causal_programs.schema import (
    GRAMMAR_ROLES,
    PROPENSITY_CLIP,
    RD_CLIP,
    SLOT_ELIGIBLE_ROLES,
    SLOTS,
)

PROFILE_SCHEMA = "oci_library_profile_v2"
COMPARISON_SCHEMA = "oci_library_profile_comparison_v2"
POLICY_SCHEMA = "oci_prior_update_policy_v1"
POLICY_PATH = "benchmarks/prior_rounds/update_policy.json"
PROFILE_DIR = "artifacts/prior_rounds/library_profiles"
TABULAR_PRESET_PREFIX = "SparseTabularCausalPFN_programs_round"
MULTIMODAL_PRESET_PREFIX = "MultimodalTabularPFN_programs_round"
LAYERS = ("effective", "mixture", "realized", "stream_b", "stream_c")
#: Files whose code decides a profile (hashed into ``code.source_sha256``).
SOURCE_FILES = (
    "oci/rounds/profile.py", "oci/tabular_pfn/program_prior.py", "oci/tabular_pfn/prior.py",
    "oci/tabular_pfn/presets.py", "oci/longitudinal/multimodal_pfn_presets.py", "synthetic_data/longitudinal.py",
    "synthetic_data/longitudinal_history.py", "synthetic_data/structured_data.py",
    "synthetic_data/study_designs.py", "synthetic_data/paraphrase_bank.py", "synthetic_data/pro_ctcae.py",
    "synthetic_data/rich_records/contract.py", "synthetic_data/rich_records/documented.py",
    "synthetic_data/rich_records/vocab.py", "oci/longitudinal/events.py", "oci/longitudinal/note_types.py",
    "oci/longitudinal/rich_cache.py", "oci/longitudinal/rich_cache_io.py", "oci/longitudinal/rich_cache_vocab.py",
    "oci/longitudinal/record_capture.py",
    "oci/longitudinal/captured_documented.py", "oci/tabular_pfn/outcomes.py",
    "causal_programs/rmst.py", "causal_programs/continuous.py",
    "causal_programs/unified.py", "oci/tabular_pfn/unified_prior.py",
    "oci/rounds/unified.py", "oci/tabular_pfn/unified_audit.py", "oci/tabular_pfn/unified_challenge.py",
    "oci/tabular_pfn/historical_families.py", "oci/tabular_pfn/historical_programs.py",
    "causal_programs/binding.py", "causal_programs/covariates.py", "causal_programs/expr.py",
    "causal_programs/grammar.py", "causal_programs/numeric.py", "causal_programs/plugins.py",
    "causal_programs/program.py", "causal_programs/schema.py",
)
REPO_ROOT = Path(__file__).resolve().parents[2]
_Z95 = 1.959963984540054
_EFFECTIVE_TAG = 4701
_NAMED_TAG = 4702
_STREAM_C_EFFECTIVE_TAG = 4703
_STREAM_B_SIZE_TAG = 7919
_STREAM_C_SIZE_TAG = 7927
_DESIGN_TAG = 721
#: Stream C program kinds (``RichRecordsEpisodeStore``) and episode scopes.
STREAM_C_KINDS = ("record", "tabular_bound")
STREAM_C_SCOPES = ("cohort", "cancer", "split")
#: Effective-input measures reported per Stream C program kind.
STREAM_C_EFFECTIVE_BY_KIND = ("t_ge1", "d_ge1", "d_ge2", "conf_ge2", "any_ge4", "read_inert_any")
_ROLE_ABBR = {"confounder": "C", "dual": "D", "modifier": "M", "prognostic": "P", "instrument": "I",
              "noise": "N", "latent": "L"}
#: Operators whose function uses sample statistics of its argument; the frozen evaluator
#: records and replays them. The other builtins are elementwise.
FROZEN_OPS = ("quad", "hinge_pos", "hinge_neg", "step", "band", "saturating", "rbf")
STATELESS_OPS = ("linear", "tanh", "log1p", "abs", "add", "mul", "min", "max", "ratio")
_INTERACTION_OPS = frozenset({"mul", "min", "max", "ratio"})
_THRESHOLD_OPS = frozenset({"step", "band", "hinge_pos", "hinge_neg"})
_NONMONOTONE_OPS = frozenset({"quad", "abs", "rbf", "band"})
D_CLASSES = ("zero", "constant", "one_sign", "sign_changing")
EFFECT_STATUSES = ("forced_null", "pool_empty", "const_root", "flat", "varying")
EFFECT_REGIMES = ("benefit", "harm", "crossover", "null")


class ProfileError(ValueError):
    """A profile cannot be computed or compared as asked."""


@dataclass(frozen=True)
class ProfileSettings:
    """Sample sizes, seeds, and measurement definitions of a profile (recorded in its JSON).

    The defaults follow ``docs/pfn_prior_rounds_plan.md``: 5,000 grammar draws at 928 rows on
    seed 81256, whole-library P on seeds 0-1,999 at 48 rows, constant propensity below SD 1e-6,
    nearly constant ``D`` at SD 1e-4 or less, zero ``D`` below 1e-6 everywhere, substantial
    crossover at 5% of rows below -0.01 and 5% above +0.01, and bias shares at +-0.01. The update
    policy (``events``, ``effective_inputs``, ``seeds``) overrides the matching fields.
    ``context_sizes`` empty means the preset's minimum, geometric middle, and maximum;
    ``stream_b_max_patients`` 0 means the multimodal preset's maximum. Stream C draws
    ``stream_c_episodes`` episodes, with effective inputs for the bound ones among the first
    ``stream_c_effective_episodes``; ``stream_c_max_patients`` caps the context size (0: the
    preset's ``rich_max_context``).
    """

    seed: int = 81256
    grammar_draws: int = 5000
    rows: int = 928
    effective_draws: int = 500
    permutations: int = 1
    mixture_seed: int = 0
    mixture_draws: int = 2000
    mixture_rows: int = 48
    realized_seed: int = 817165200
    realized_seed_step: int = 2
    realized_draws: int = 500
    context_sizes: tuple[int, ...] = ()
    stream_b_episodes: int = 100
    stream_b_max_patients: int = 0
    stream_c_episodes: int = 100
    stream_c_effective_episodes: int = 50
    stream_c_max_patients: int = 0
    const_propensity_sd: float = 1e-6
    near_const_d_sd: float = 1e-4
    zero_d_max: float = 1e-6
    sign_tol: float = 1e-6
    crossover_threshold: float = 0.01
    crossover_min_share: float = 0.05
    bias_threshold: float = 0.01
    overlap_low: float = 0.05
    overlap_high: float = 0.95
    tol_propensity: float = 0.01
    tol_control_risk: float = 0.01
    tol_effect: float = 0.005
    tol_score: float = 0.05

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProfileSettings:
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        if "context_sizes" in values:
            values["context_sizes"] = tuple(int(x) for x in values["context_sizes"])
        return cls(**values)

    def with_policy(self, policy: Mapping[str, Any] | None, seed_set: str = "exploration") -> ProfileSettings:
        """These settings with the policy's event definitions, tolerances, and seeds (``seed_set``
        ``exploration`` or ``confirmation:K``, the K-th confirmation set counting from 1)."""

        if not policy:
            if seed_set != "exploration":
                raise ProfileError(f"seed set {seed_set!r} needs an update policy")
            return self
        over: dict[str, Any] = {}
        crossing = (policy.get("events") or {}).get("substantial_crossover") or {}
        if "threshold" in crossing:
            over["crossover_threshold"] = float(crossing["threshold"])
        if "min_row_share_each_side" in crossing:
            over["crossover_min_share"] = float(crossing["min_row_share_each_side"])
        bias = (policy.get("events") or {}).get("confounding_bias") or {}
        if "threshold" in bias:
            over["bias_threshold"] = float(bias["threshold"])
        tolerances = (policy.get("effective_inputs") or {}).get("tolerances") or {}
        for key, name in (("propensity", "tol_propensity"), ("control_risk", "tol_control_risk"),
                          ("effect", "tol_effect"), ("score", "tol_score")):
            if key in tolerances:
                over[name] = float(tolerances[key])
        over.update(policy_seeds(policy, seed_set))
        return replace(self, **over)


def policy_seeds(policy: Mapping[str, Any], seed_set: str) -> dict[str, int]:
    """The ``seed``, ``mixture_seed``, and ``realized_seed`` of a policy seed set."""

    seeds = policy.get("seeds") or {}
    if seed_set == "exploration":
        chosen = seeds.get("exploration")
    elif seed_set.startswith("confirmation:") and seed_set.split(":", 1)[1].isdigit():
        k = int(seed_set.split(":", 1)[1])
        sets = seeds.get("confirmation") or []
        if not 1 <= k <= len(sets):
            raise ProfileError(f"seed set {seed_set!r}: the policy lists {len(sets)} confirmation sets")
        chosen = sets[k - 1]
    else:
        raise ProfileError(f"seed set {seed_set!r}: use 'exploration' or 'confirmation:K'")
    if chosen is None:
        return {}
    if not isinstance(chosen, Mapping):
        return {"seed": int(chosen)}
    return {k: int(chosen[k]) for k in ("seed", "mixture_seed", "realized_seed") if k in chosen}


# ---------------------------------------------------------------------------
# Intervals and small summaries


def wilson(k: int, n: int, z: float = _Z95) -> list[float] | None:
    """Wilson score interval of ``k`` successes in ``n`` trials (None when ``n`` is 0)."""

    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def share(k: int, n: int) -> dict[str, Any]:
    """``{"k", "n", "share", "ci"}`` with a Wilson 95% interval."""

    return {"k": int(k), "n": int(n), "share": (k / n) if n else None, "ci": wilson(int(k), int(n))}


def newcombe(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any] | None:
    """Difference ``a - b`` of two independent shares with Newcombe's hybrid score interval."""

    if not a.get("n") or not b.get("n"):
        return None
    p1, p2 = a["share"], b["share"]
    l1, u1 = a["ci"]
    l2, u2 = b["ci"]
    d = p1 - p2
    return {"diff": d, "ci": [d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
                              d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)]}


def _quantiles(values: Iterable[float], qs: Sequence[float] = (10, 25, 50, 75, 90)) -> dict[str, float] | None:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return None
    out = {f"p{q:g}": float(np.percentile(arr, q)) for q in qs}
    out["mean"] = float(arr.mean())
    return out


def _counts(values: Iterable[Any]) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(Counter(values).items(), key=lambda kv: str(kv[0]))}


def collision_rate(counter: Mapping[Any, int]) -> float | None:
    """Unbiased probability that two distinct draws share a key: ``sum c(c-1) / (n(n-1))``."""

    n = sum(counter.values())
    if n < 2:
        return None
    return float(sum(c * (c - 1) for c in counter.values()) / (n * (n - 1)))


def p_stratum(p: int, buckets: Sequence[Sequence[Any]]) -> str:
    for lo, hi in buckets:
        if p >= int(lo) and (hi is None or p <= int(hi)):
            return f"{lo}" if hi == lo else (f"{lo}+" if hi is None else f"{lo}-{hi}")
    return "other"


def _p_ordered(table: Mapping[str, Any], buckets: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """``table`` keyed by P stratum, in bucket order."""

    order = [p_stratum(int(lo), buckets) for lo, _ in buckets] + ["other"]
    return {k: table[k] for k in sorted(table, key=lambda k: order.index(k) if k in order else len(order))}


# ---------------------------------------------------------------------------
# Draws with their complexity regime (identical to causal_programs.sample_program and sample)


def sample_program_with_regime(grammar: cp.Grammar, rng: np.random.Generator) -> tuple[str, dict[str, Any]]:
    """:func:`causal_programs.sample_program` that also returns the generating regime's name
    (the same draws from ``rng``)."""

    weights = np.array([r.weight for r in grammar.regimes])
    regime = grammar.regimes[_categorical(weights / weights.sum(), rng)]
    return regime.name, regime.sample(rng)


def sample_with_regime(grammar: cp.Grammar, rng: np.random.Generator) -> tuple[str, Any, str | None]:
    """:func:`causal_programs.sample` plus the regime of a grammar-branch draw (None otherwise)."""

    weights = np.array([grammar.grammar_weight] + [m.weight for m in grammar.macros])
    idx = _categorical(weights / weights.sum(), rng)
    if idx == 0:
        regime, program = sample_program_with_regime(grammar, rng)
        return "program", program, regime
    macro = grammar.macros[idx - 1]
    if macro.program is not None:
        return "program", copy.deepcopy(macro.program), None
    return "macro", macro.name, None


# ---------------------------------------------------------------------------
# Structure


def program_feature_count(program: Mapping[str, Any]) -> int:
    """Output columns of a tabular program (as :func:`oci.tabular_pfn.program_prior.program_feature_count`)."""

    total = 0
    for col in program.get("columns") or []:
        if col.get("role") == "latent":
            continue
        total += int(col.get("levels", 3)) - 1 if col.get("type") == "categorical" else 1
    return total


def _expr_stats(e: Mapping[str, Any]) -> dict[str, Any]:
    stats: dict[str, Any] = {"nodes": 0, "leaves": 0, "const": 0, "unary": 0, "binary": 0, "wsum": 0,
                             "wsum_terms": 0, "if": 0, "cond": 0, "ops": Counter()}

    def height(node: Mapping[str, Any]) -> int:
        op = node["op"]
        stats["nodes"] += 1
        if op in ("col", "missing"):
            stats["leaves"] += 1
            return 0
        if op == "const":
            stats["const"] += 1
            return 0
        stats["ops"][op] += 1
        if op == "wsum":
            stats["wsum"] += 1
            stats["wsum_terms"] += len(node["terms"])
            return 1 + max(height(t["e"]) for t in node["terms"])
        if op == "if":
            stats["if"] += 1
            return 1 + max(cond_height(node["cond"]), height(node["then"]), height(node["else"]))
        if "arg" in node:
            stats["unary"] += 1
            return 1 + height(node["arg"])
        stats["binary"] += 1
        return 1 + max(height(a) for a in node["args"])

    def cond_height(c: Mapping[str, Any]) -> int:
        stats["cond"] += 1
        stats["nodes"] += 1
        stats["ops"][c["op"]] += 1
        if c["op"] in ("gt", "lt"):
            return height(c["arg"])
        return max(cond_height(a) for a in c["args"])

    stats["depth"] = height(e)
    return stats


def structure_key(program: Mapping[str, Any]) -> str:
    """The program's expression structure: column references renamed in order of first use
    across treatment, outcome, and effect (``c1C`` is the first column read, a confounder;
    ``m`` marks a missingness indicator, ``L`` a level read), with roles, repeated-variable
    identity, and operator order kept and numeric parameters dropped."""

    roles = {c["name"]: c["role"] for c in program.get("columns") or []}
    index: dict[str, int] = {}

    def ref(name: str) -> str:
        if name not in index:
            index[name] = len(index) + 1
        return f"{index[name]}{_ROLE_ABBR.get(roles.get(name, ''), 'R')}"

    def fmt(e: Mapping[str, Any]) -> str:
        op = e["op"]
        if op == "col":
            return f"c{ref(e['name'])}" + ("L" if "level" in e else "")
        if op == "missing":
            return f"m{ref(e['name'])}"
        if op == "const":
            return "k"
        if op == "wsum":
            return "wsum(" + ",".join(fmt(t["e"]) for t in e["terms"]) + ")"
        if op == "if":
            return f"if({fmt_cond(e['cond'])};{fmt(e['then'])};{fmt(e['else'])})"
        if "arg" in e:
            return f"{op}({fmt(e['arg'])})"
        return f"{op}(" + ",".join(fmt(a) for a in e["args"]) + ")"

    def fmt_cond(c: Mapping[str, Any]) -> str:
        if c["op"] in ("gt", "lt"):
            return f"{c['op']}({fmt(c['arg'])})"
        return f"{c['op']}(" + ",".join(fmt_cond(a) for a in c["args"]) + ")"

    return " | ".join(fmt(program[slot]) for slot in SLOTS)


def program_structure(program: Mapping[str, Any]) -> dict[str, Any]:
    """Structure measures of a canonical tabular program (no data needed)."""

    columns = list(program.get("columns") or [])
    by_name = {c["name"]: c for c in columns}
    role_counts = Counter(c["role"] for c in columns)
    eligible = {slot: sum(1 for c in columns if c["role"] in SLOT_ELIGIBLE_ROLES[slot]) for slot in SLOTS}
    reads = {slot: sorted({name for _, name in iter_refs(program[slot])}) for slot in SLOTS}
    union = set().union(*map(set, reads.values()))
    stats = {slot: _expr_stats(program[slot]) for slot in SLOTS}
    active = [c["name"] for c in columns if c["role"] not in ("noise", "latent")]
    ops = Counter()
    for slot in SLOTS:
        ops.update(stats[slot]["ops"])
    t, y = program["treatment"], program["outcome"]
    read_cols = [by_name[n] for n in union if n in by_name]
    missing_leaf = any(op == "missing" for slot in SLOTS for op, _ in iter_refs(program[slot]))
    effect_ops = set(stats["effect"]["ops"])
    totals = {k: sum(stats[s][k] for s in SLOTS) for k in ("nodes", "unary", "binary", "wsum", "wsum_terms",
                                                           "if", "cond", "const")}
    return {
        "p_program": program_feature_count(program),
        "roles": {r: int(role_counts.get(r, 0)) for r in GRAMMAR_ROLES},
        "declared_active": len(active),
        "eligible": eligible,
        "empty_pool": {slot: eligible[slot] == 0 for slot in SLOTS},
        "reads": {slot: len(reads[slot]) for slot in SLOTS},
        "union": len(union),
        "ty_overlap": len(set(reads["treatment"]) & set(reads["outcome"])),
        "unused": sum(1 for name in active if name not in union),
        "leaves": {slot: stats[slot]["leaves"] for slot in SLOTS},
        "repeated": {slot: stats[slot]["leaves"] - len(reads[slot]) for slot in SLOTS},
        "depth": {slot: stats[slot]["depth"] for slot in SLOTS},
        **totals,
        "same_bare_column": t["op"] == "col" and t == y,
        "same_single_input": len(reads["treatment"]) == 1 and reads["treatment"] == reads["outcome"],
        "structure": structure_key(program),
        "events": {
            "interaction_op": bool(set(ops) & _INTERACTION_OPS) or bool(ops.get("and") or ops.get("or")),
            "threshold": bool(set(ops) & _THRESHOLD_OPS) or bool(ops.get("if")),
            "nonmonotone_effect": bool(effect_ops & _NONMONOTONE_OPS),
            "missing_read": missing_leaf or any(c["missing"]["mechanism"] in ("mar", "mnar") for c in read_cols),
            "heavy_tail_read": any(uses_log1p(c) for c in read_cols),
            "correlated_confounders": int((program.get("factors") or {}).get("factors", 0)) > 0
            and len(set(reads["treatment"]) & set(reads["outcome"])) >= 2,
            "nonlogit_link": program["link"] != "logit",
        },
    }


def effect_status(program: Mapping[str, Any], is_null_hte: bool) -> str:
    """Why an effect is or is not heterogeneous: ``forced_null`` (null regime), ``pool_empty``
    (no modifier or dual column), ``const_root`` (a constant effect expression), ``flat`` (a
    nonconstant expression whose standardized value is constant in the sample), ``varying``."""

    if program["targets"]["regime"] == "null":
        return "forced_null"
    if not any(c["role"] in SLOT_ELIGIBLE_ROLES["effect"] for c in program.get("columns") or []):
        return "pool_empty"
    if program["effect"]["op"] == "const":
        return "const_root"
    return "flat" if is_null_hte else "varying"


# ---------------------------------------------------------------------------
# Realized behavior


def realized_behavior(e: Any, p0: Any, p1: Any, s: ProfileSettings) -> dict[str, Any]:
    """Propensity, control-risk, and risk-difference measures of one study (float64 copies)."""

    e = np.asarray(e, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    d = p1 - p0
    sd_e, sd_d = float(e.std()), float(d.std())
    max_abs = float(np.max(np.abs(d)))
    if max_abs < s.zero_d_max:
        d_class = "zero"
    elif sd_d <= s.near_const_d_sd:
        d_class = "constant"
    elif float(d.min()) < -s.sign_tol and float(d.max()) > s.sign_tol:
        d_class = "sign_changing"
    else:
        d_class = "one_sign"
    thr = s.crossover_threshold
    neg, pos = float(np.mean(d < -thr)), float(np.mean(d > thr))
    lo, hi = (float(np.float32(b)) for b in PROPENSITY_CLIP)
    bias = float(np.sum(e * p1) / np.sum(e) - np.sum((1 - e) * p0) / np.sum(1 - e) - np.mean(d))
    overlap = (e < s.overlap_low) | (e > s.overlap_high)
    q = np.percentile(d, (1, 5, 50, 95, 99))
    return {
        "const_propensity": sd_e < s.const_propensity_sd,
        "near_const_d": sd_d <= s.near_const_d_sd,
        "zero_d": d_class == "zero",
        "d_class": d_class,
        "sd_d": sd_d, "mean_d": float(d.mean()), "max_abs_d": max_abs,
        "d_q": {"p1": float(q[0]), "p5": float(q[1]), "p50": float(q[2]), "p95": float(q[3]), "p99": float(q[4])},
        "sd_e": sd_e, "e_p5": float(np.percentile(e, 5)), "e_p95": float(np.percentile(e, 95)),
        "clip_rows": float(np.mean((e <= lo + 1e-7) | (e >= hi - 1e-7))),
        "overlap_rows": float(overlap.mean()), "overlap_any": bool(overlap.any()),
        "neg_rows": neg, "pos_rows": pos, "flat_rows": float(np.mean(np.abs(d) <= thr)),
        "substantial_crossover": neg >= s.crossover_min_share and pos >= s.crossover_min_share,
        "bias": bias,
        "control_mean": float(p0.mean()), "treat_mean": float(e.mean()),
    }


# ---------------------------------------------------------------------------
# Frozen-statistics evaluation (effective inputs and branch use)


class FrozenEvaluator:
    """Evaluate expressions as :func:`causal_programs.evaluate` does while recording every sample
    statistic (``stats=None``), or replay them from ``stats`` on other leaf values.

    ``leaves`` maps ``("col", name, level)`` and ``("missing", name, None)`` to the leaf arrays
    (robustly scaled columns, level indicators, missingness indicators). Recorded statistics, in
    evaluation order: each standardization's mean and SD, each operator's quantiles (and
    ``quad``'s mean square), and each threshold's quantile. Operators outside
    :data:`FROZEN_OPS` and :data:`STATELESS_OPS` (plugins) run unchanged and are counted in
    ``unfrozen_ops``.
    """

    def __init__(self, leaves: Mapping[tuple[str, str, Any], np.ndarray], n: int,
                 stats: list[Any] | None = None):
        self.leaves = leaves
        self.n = int(n)
        self.recording = stats is None
        self.stats: list[Any] = [] if stats is None else stats
        self.pos = 0
        self.if_fracs: list[float] = []
        self.flat_args = 0
        self.unfrozen_ops = 0

    def _stat(self, compute: Callable[[], Any]) -> Any:
        if self.recording:
            value = compute()
            self.stats.append(value)
            return value
        value = self.stats[self.pos]
        self.pos += 1
        return value

    def standardize(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, dtype=np.float64)

        def compute() -> tuple[float, float]:
            mu = float(v.mean())
            centered = v - mu
            return mu, float(np.sqrt(np.mean(centered * centered)))

        mu, sd = self._stat(compute)
        if not math.isfinite(sd) or sd <= 1e-10:
            if self.recording:
                self.flat_args += 1
            return np.zeros_like(v)
        return (v - mu) / sd

    def slot(self, e: Mapping[str, Any]) -> np.ndarray:
        return self.standardize(self.node(e))

    def node(self, e: Mapping[str, Any]) -> np.ndarray:
        op = e["op"]
        if op == "col":
            level = e.get("level")
            return self.leaves[("col", e["name"], None if level is None else int(level))]
        if op == "missing":
            return self.leaves[("missing", e["name"], None)]
        if op == "const":
            return np.full(self.n, float(e["value"]))
        if op == "wsum":
            out = np.zeros(self.n)
            for term in e["terms"]:
                out = out + float(term["w"]) * self.standardize(self.node(term["e"]))
            return out
        if op == "if":
            mask = self.cond(e["cond"])
            if self.recording:
                self.if_fracs.append(float(mask.mean()))
            return np.where(mask, self.node(e["then"]), self.node(e["else"]))
        spec = OPS[op]
        params = {p.name: e[p.name] for p in spec.params}
        if spec.arity == 1:
            args = [self.standardize(self.node(e["arg"]))]
        else:
            args = [self.standardize(self.node(a)) for a in e["args"]]
        out = np.asarray(self._apply(op, spec, args, params), dtype=np.float64)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _apply(self, op: str, spec: Any, args: list[np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
        z = args[0]
        if op == "quad":
            m = self._stat(lambda: float(np.mean(z * z)))
            return z * z - m
        if op in ("hinge_pos", "hinge_neg", "step"):
            q = self._stat(lambda: float(np.quantile(z, params["q"])))
            if op == "hinge_pos":
                return np.maximum(z - q, 0.0)
            if op == "hinge_neg":
                return np.maximum(q - z, 0.0)
            return (z > q).astype(np.float64)
        if op == "band":
            lo = self._stat(lambda: float(np.quantile(z, params["q_lo"])))
            hi = self._stat(lambda: float(np.quantile(z, params["q_hi"])))
            return ((z >= lo) & (z <= hi)).astype(np.float64)
        if op == "saturating":
            q = self._stat(lambda: float(np.quantile(z, 0.05)))
            return 1.0 - np.exp(-params["rate"] * np.maximum(z - q, 0.0))
        if op == "rbf":
            q = self._stat(lambda: float(np.quantile(z, params["q"])))
            return np.exp(-0.5 * ((z - q) / params["width"]) ** 2)
        if op not in STATELESS_OPS and self.recording:
            self.unfrozen_ops += 1
        return spec.fn(*args, **params)

    def cond(self, c: Mapping[str, Any]) -> np.ndarray:
        op = c["op"]
        if op in ("gt", "lt"):
            v = self.node(c["arg"])
            thr = self._stat(lambda: float(np.quantile(v, float(c["q"]))))
            return v > thr if op == "gt" else v < thr
        parts = [self.cond(a) for a in c["args"]]
        return np.logical_and.reduce(parts) if op == "and" else np.logical_or.reduce(parts)


def _leaf_keys(e: Any, out: set[tuple[str, str, Any]]) -> None:
    if not isinstance(e, Mapping):
        return
    op = e.get("op")
    if op == "col":
        level = e.get("level")
        out.add(("col", e["name"], None if level is None else int(level)))
        return
    if op == "missing":
        out.add(("missing", e["name"], None))
        return
    for key in ("arg", "cond", "then", "else"):
        if key in e:
            _leaf_keys(e[key], out)
    for a in e.get("args", ()) or ():
        _leaf_keys(a, out)
    for term in e.get("terms", ()) or ():
        _leaf_keys(term["e"], out)


def leaf_arrays(program: Mapping[str, Any], columns: Mapping[str, np.ndarray],
                log1p: Iterable[str]) -> dict[tuple[str, str, Any], np.ndarray]:
    """Every leaf array the program reads, scaled as :func:`causal_programs.evaluate` scales it."""

    log1p = frozenset(log1p)
    keys: set[tuple[str, str, Any]] = set()
    for slot in SLOTS:
        _leaf_keys(program[slot], keys)
    out = {}
    for kind, name, level in sorted(keys, key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2])):
        raw = np.asarray(columns[name], dtype=np.float64).reshape(-1)
        if kind == "missing":
            out[(kind, name, level)] = (~np.isfinite(raw)).astype(np.float64)
        elif level is None:
            out[(kind, name, level)] = robust_scale(raw, log1p=name in log1p)
        else:
            ind = np.where(np.isfinite(raw), (raw == level).astype(np.float64), np.nan)
            out[(kind, name, level)] = robust_scale(ind)
    return out


def _mechanism_outputs(program: Mapping[str, Any], s_values: Mapping[str, np.ndarray], alpha: float,
                       beta: float) -> dict[str, np.ndarray]:
    tg = program["targets"]
    lo, hi = (0.0, 1.0) if program["cell"] == "secondary_positivity" else PROPENSITY_CLIP
    link = program["link"]
    e = np.clip(expit(float(tg.get("treat_strength", 1.0)) * s_values["treatment"] + alpha), lo, hi)
    lin_y = float(tg.get("outcome_strength", 1.0)) * s_values["outcome"]
    p0 = rd_base(lin_y + beta) if link == "rd" else inverse_link(link, lin_y + beta)
    if tg["regime"] == "null":
        tau = np.zeros_like(lin_y)
    else:
        d0, d1 = cp.regime_deltas(tg["regime"], float(tg.get("hte_ratio", 0.0)))
        tau = float(tg.get("effect_size", 0.0)) * (d0 + d1 * s_values["effect"])
    p1 = np.clip(p0 + tau, *RD_CLIP) if link == "rd" else inverse_link(link, lin_y + beta + tau)
    return {"e": e, "p0": p0, "p1": p1, "d": p1 - p0}


def record_mechanism(program: Mapping[str, Any], leaves: Mapping[tuple[str, str, Any], np.ndarray],
                     n: int) -> dict[str, Any]:
    """Evaluate the mechanism once, recording its statistics and calibrated intercepts."""

    ev = FrozenEvaluator(leaves, n)
    s_values = {slot: ev.slot(program[slot]) for slot in SLOTS}
    tg = program["targets"]
    lo, hi = (0.0, 1.0) if program["cell"] == "secondary_positivity" else PROPENSITY_CLIP
    lin_t = float(tg.get("treat_strength", 1.0)) * s_values["treatment"]
    alpha = solve_intercept(lambda b: float(np.clip(expit(lin_t + b), lo, hi).mean()), float(tg["treat_rate"]))
    link = program["link"]
    lin_y = float(tg.get("outcome_strength", 1.0)) * s_values["outcome"]

    def control(b: float) -> np.ndarray:
        return rd_base(lin_y + b) if link == "rd" else inverse_link(link, lin_y + b)

    beta = solve_intercept(lambda b: float(control(b).mean()), float(tg["control_risk"]))
    return {"stats": ev.stats, "alpha": float(alpha), "beta": float(beta), "s": s_values,
            "out": _mechanism_outputs(program, s_values, alpha, beta), "if_fracs": ev.if_fracs,
            "flat_args": ev.flat_args, "unfrozen_ops": ev.unfrozen_ops}


def replay_mechanism(program: Mapping[str, Any], leaves: Mapping[tuple[str, str, Any], np.ndarray], n: int,
                     base: Mapping[str, Any]) -> dict[str, Any]:
    """The mechanism on other leaf values with ``base``'s statistics and intercepts fixed."""

    ev = FrozenEvaluator(leaves, n, stats=base["stats"])
    s_values = {slot: ev.slot(program[slot]) for slot in SLOTS}
    if ev.pos != len(base["stats"]):
        raise ProfileError("the replay consumed a different number of statistics than the recording")
    return {"s": s_values, "out": _mechanism_outputs(program, s_values, base["alpha"], base["beta"])}


def _rms(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


#: RMS changes recorded per permuted column: propensity, control risk, total risk difference,
#: risk difference through the effect equation alone, and the three standardized slot scores.
RMS_KEYS = ("propensity", "control_risk", "effect", "effect_path", "s_treatment", "s_outcome", "s_effect")


def _functional(v: Mapping[str, Any]) -> bool:
    """A permuted column changes propensity, control risk, or the risk difference (any path)."""

    return bool(v["eff_t"] or v["eff_y"] or v["eff_d"] or v["eff_rd"])


def mechanism_sensitivity(program: Mapping[str, Any], n: int, rng: np.random.Generator, s: ProfileSettings, *,
                          permute: bool) -> dict[str, Any]:
    """Branch use and flat arguments of a canonical tabular program on a fresh sample, plus (with
    ``permute``) each base column's functional sensitivity with frozen statistics.

    Every column (with its mask and level indicators) is permuted ``s.permutations`` times; the
    RMS changes pool the permutations. A column is effective for treatment or control risk when
    the RMS change in propensity or control risk exceeds ``s.tol_propensity`` or
    ``s.tol_control_risk``, and a confounder by function when it is effective for both. It is
    effective for the effect when it moves the effect equation: the RMS change in the
    standardized effect score exceeds ``s.tol_score`` and the RMS change in the risk difference
    through the effect equation alone (``effect_path``: the permuted effect score with the
    treatment and outcome scores at their original values) exceeds ``s.tol_effect``. The total
    risk-difference change (``effect``) also moves through baseline risk under a nonlinear link,
    so a pure outcome input can change it; it is reported separately (``eff_rd``) and never
    counts as an effect input. ``replay_ok`` is False when the recorded evaluation differs from
    :func:`causal_programs.evaluate` (counted, never expected).
    """

    gen = generate_columns(program["columns"], program["factors"], n, rng)
    cols: dict[str, np.ndarray] = dict(gen.observed)
    for c in program["columns"]:
        if c["role"] == "latent":
            cols[c["name"]] = gen.complete[c["name"]]
    log1p = {c["name"] for c in program["columns"] if uses_log1p(c)}
    leaves = leaf_arrays(program, cols, log1p)
    base = record_mechanism(program, leaves, n)
    replay_ok = all(np.array_equal(base["s"][slot], cp.evaluate(program[slot], cols, n=n, log1p_columns=log1p))
                    for slot in SLOTS)
    out = _mechanism_header(base, replay_ok)
    if not permute:
        return out
    out.update(_permutation_sensitivity(program, leaves, base, n, rng, s,
                                        [(c["name"], c["role"]) for c in program["columns"]]))
    return out


def _mechanism_header(base: Mapping[str, Any], replay_ok: bool) -> dict[str, Any]:
    return {
        "if_nodes": len(base["if_fracs"]),
        "if_inactive": sum(1 for f in base["if_fracs"] if f <= 0.0 or f >= 1.0),
        "flat_args": base["flat_args"],
        "unfrozen_ops": base["unfrozen_ops"],
        "replay_ok": bool(replay_ok),
        "effect_flat": not np.any(base["s"]["effect"]),
    }


def _permutation_sensitivity(program: Mapping[str, Any], leaves: Mapping[tuple[str, str, Any], np.ndarray],
                             base: Mapping[str, Any], n: int, rng: np.random.Generator, s: ProfileSettings,
                             variables: Sequence[tuple[str, str | None]]) -> dict[str, Any]:
    """Each ``(name, role)`` variable permuted (with its mask and level indicators) against the
    recorded evaluation ``base``, in order, ``s.permutations`` times (see
    :func:`mechanism_sensitivity`), and the per-mechanism counts."""

    reads = {slot: {name for _, name in iter_refs(program[slot])} for slot in SLOTS}
    read_any = set().union(*reads.values())
    out: dict[str, Any] = {}
    rows = []
    for name, role in variables:
        sq = dict.fromkeys(RMS_KEYS, 0.0)
        for _ in range(max(1, int(s.permutations))):
            perm = rng.permutation(n)
            moved = {k: (v[perm] if k[1] == name else v) for k, v in leaves.items()}
            rep = replay_mechanism(program, moved, n, base)
            path = _mechanism_outputs(program, {**base["s"], "effect": rep["s"]["effect"]}, base["alpha"],
                                      base["beta"])
            pairs = (("propensity", rep["out"]["e"], base["out"]["e"]),
                     ("control_risk", rep["out"]["p0"], base["out"]["p0"]),
                     ("effect", rep["out"]["d"], base["out"]["d"]),
                     ("effect_path", path["d"], base["out"]["d"]),
                     ("s_treatment", rep["s"]["treatment"], base["s"]["treatment"]),
                     ("s_outcome", rep["s"]["outcome"], base["s"]["outcome"]),
                     ("s_effect", rep["s"]["effect"], base["s"]["effect"]))
            for key, a, b in pairs:
                sq[key] += _rms(a, b) ** 2
        rms = {k: math.sqrt(v / max(1, int(s.permutations))) for k, v in sq.items()}
        eff_t = rms["propensity"] > s.tol_propensity
        eff_y = rms["control_risk"] > s.tol_control_risk
        eff_d = rms["s_effect"] > s.tol_score and rms["effect_path"] > s.tol_effect
        eff_rd = rms["effect"] > s.tol_effect
        rows.append({"role": role, "read": name in read_any,
                     "read_slots": [slot for slot in SLOTS if name in reads[slot]],
                     "rms": rms, "eff_t": eff_t, "eff_y": eff_y, "eff_d": eff_d, "eff_rd": eff_rd,
                     "zero": all(v == 0.0 for v in rms.values())})
    out["variables"] = rows
    out["eff_t"] = sum(v["eff_t"] for v in rows)
    out["eff_y"] = sum(v["eff_y"] for v in rows)
    out["eff_d"] = sum(v["eff_d"] for v in rows)
    out["eff_rd"] = sum(v["eff_rd"] for v in rows)
    out["eff_conf"] = sum(v["eff_t"] and v["eff_y"] for v in rows)
    out["eff_any"] = sum(_functional(v) for v in rows)
    out["read_inert"] = sum(v["read"] and not _functional(v) for v in rows)
    out["read_zero"] = sum(v["read"] and v["zero"] for v in rows)
    out["unread_changed"] = sum((not v["read"]) and not v["zero"] for v in rows)
    return out


def record_mechanism_sensitivity(program: Mapping[str, Any], table: Mapping[str, Any], n: int,
                                 rng: np.random.Generator, s: ProfileSettings, *,
                                 outcomes: Mapping[str, Any] | None = None,
                                 roles: Mapping[str, str] | None = None) -> dict[str, Any]:
    """:func:`mechanism_sensitivity` for a canonical ``kind: "record"`` program on the documented
    table it was simulated on (a Stream C episode's patients), its ``requires`` columns being the
    variables.

    Leaves are scaled as :func:`causal_programs.simulate_on_records` scales them (heavy-tailed
    ``requires`` entries on the ``log1p`` scale, level indicators, missingness indicators).
    ``replay_ok`` compares the recorded slot scores with :func:`causal_programs.evaluate`;
    ``episode_ok`` (with ``outcomes``, the episode's ``true_prop``, ``p0``, and ``p1``) compares
    the recorded propensity and risks with the episode's own. ``roles`` maps a column to the
    declared role of the program column bound to it (bound tabular programs)."""

    names = [r if isinstance(r, str) else r["name"] for r in program.get("requires") or []]
    log1p = {r["name"] for r in program.get("requires") or [] if not isinstance(r, str)}
    cols = {name: np.asarray(table[name], dtype=np.float64).reshape(-1) for name in names}
    leaves = leaf_arrays(program, cols, log1p)
    base = record_mechanism(program, leaves, n)
    replay_ok = all(np.array_equal(base["s"][slot], cp.evaluate(program[slot], cols, n=n, log1p_columns=log1p))
                    for slot in SLOTS)
    out = _mechanism_header(base, replay_ok)
    out["episode_ok"] = None if outcomes is None else all(
        np.array_equal(base["out"][mine], np.asarray(outcomes[theirs], dtype=np.float64))
        for mine, theirs in (("e", "true_prop"), ("p0", "p0"), ("p1", "p1")))
    out.update(_permutation_sensitivity(program, leaves, base, n, rng, s,
                                        [(name, (roles or {}).get(name)) for name in names]))
    return out


# ---------------------------------------------------------------------------
# One draw


def draw_record(program: Mapping[str, Any], study: Mapping[str, Any], s: ProfileSettings, *, source: str,
                complexity: str | None) -> dict[str, Any]:
    """Structure and realized behavior of one simulated program study (``program`` canonical)."""

    rec: dict[str, Any] = {"source": source, "complexity": complexity,
                           "effect_regime": program["targets"]["regime"], "link": program["link"]}
    rec.update(program_structure(program))
    rec.update(realized_behavior(study["true_propensity"], study["true_y0"], study["true_y1"], s))
    rec["effect_status"] = effect_status(program, bool(study["meta"].get("is_null_hte")))
    rec["program_sha256"] = study["meta"].get("program_sha256") or cp.program_sha256(program)
    return rec


# ---------------------------------------------------------------------------
# Summaries

#: Grammar headline measures: name -> (predicate, denominator filter or None).
HEADLINE: dict[str, tuple[Callable[[Mapping[str, Any]], bool], Callable[[Mapping[str, Any]], bool] | None]] = {
    "zero_inputs": (lambda r: r["union"] == 0, None),
    "one_input": (lambda r: r["union"] == 1, None),
    "le1_each": (lambda r: max(r["reads"].values()) <= 1, None),
    "ge4_inputs": (lambda r: r["union"] >= 4, None),
    "treatment_ge2": (lambda r: r["reads"]["treatment"] >= 2, None),
    "outcome_ge2": (lambda r: r["reads"]["outcome"] >= 2, None),
    "effect_ge2": (lambda r: r["reads"]["effect"] >= 2, None),
    "const_propensity": (lambda r: r["const_propensity"], None),
    "near_const_d": (lambda r: r["near_const_d"], None),
    "intended_null": (lambda r: r["effect_regime"] == "null", None),
    "zero_d": (lambda r: r["zero_d"], None),
    "zero_among_crossover": (lambda r: r["zero_d"], lambda r: r["effect_regime"] == "crossover"),
    "substantial_crossover": (lambda r: r["substantial_crossover"], None),
    "substantial_among_crossover": (lambda r: r["substantial_crossover"],
                                    lambda r: r["effect_regime"] == "crossover"),
    "declared_ge5_read_le1": (lambda r: r["union"] <= 1, lambda r: r["declared_active"] >= 5),
    "bias_pos": (lambda r: r["bias"] > r["_bias_thr"], None),
    "bias_neg": (lambda r: r["bias"] < -r["_bias_thr"], None),
    "same_bare_column": (lambda r: r["same_bare_column"], None),
    "same_single_input": (lambda r: r["same_single_input"], None),
    "ty_overlap_ge1": (lambda r: r["ty_overlap"] >= 1, None),
    "ty_overlap_ge2": (lambda r: r["ty_overlap"] >= 2, None),
    "unused_any": (lambda r: r["unused"] >= 1, None),
    "repeated_any": (lambda r: sum(r["repeated"].values()) >= 1, None),
    "empty_effect_pool": (lambda r: r["empty_pool"]["effect"], None),
    "empty_treatment_pool": (lambda r: r["empty_pool"]["treatment"], None),
    "empty_outcome_pool": (lambda r: r["empty_pool"]["outcome"], None),
    "overlap_any": (lambda r: r["overlap_any"], None),
    "d_varies_effect_flat": (lambda r: r["d_class"] in ("one_sign", "sign_changing"),
                             lambda r: r["effect_status"] in ("pool_empty", "const_root", "flat")),
}
#: Headline measures repeated in every stratum table.
STRATUM_MEASURES = ("zero_inputs", "one_input", "ge4_inputs", "effect_ge2", "const_propensity", "near_const_d",
                    "zero_d", "substantial_crossover", "bias_pos", "bias_neg")
EVENTS = ("interaction_op", "threshold", "nonmonotone_effect", "missing_read", "heavy_tail_read",
          "correlated_confounders", "nonlogit_link")
EFFECTIVE: dict[str, Callable[[Mapping[str, Any]], bool]] = {
    "t_ge1": lambda m: m["eff_t"] >= 1,
    "t_ge2": lambda m: m["eff_t"] >= 2,
    "y_ge2": lambda m: m["eff_y"] >= 2,
    "d_ge1": lambda m: m["eff_d"] >= 1,
    "d_ge2": lambda m: m["eff_d"] >= 2,
    "rd_ge1": lambda m: m["eff_rd"] >= 1,
    "rd_ge2": lambda m: m["eff_rd"] >= 2,
    "conf_ge1": lambda m: m["eff_conf"] >= 1,
    "conf_ge2": lambda m: m["eff_conf"] >= 2,
    "conf_ge4": lambda m: m["eff_conf"] >= 4,
    "any_ge4": lambda m: m["eff_any"] >= 4,
    "read_inert_any": lambda m: m["read_inert"] >= 1,
    "read_zero_any": lambda m: m["read_zero"] >= 1,
    "unread_changed_any": lambda m: m["unread_changed"] >= 1,
}


def headline(records: Sequence[Mapping[str, Any]], names: Iterable[str] | None = None) -> dict[str, Any]:
    out = {}
    for name in names or HEADLINE:
        pred, denom = HEADLINE[name]
        pool = [r for r in records if denom is None or denom(r)]
        out[name] = share(sum(1 for r in pool if pred(r)), len(pool))
    return out


def _strata(records: Sequence[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str],
            measures: Iterable[str] = STRATUM_MEASURES) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        groups.setdefault(key(r), []).append(r)
    return {k: {"n": len(v), **headline(v, measures)} for k, v in sorted(groups.items())}


def _crosstab(records: Sequence[Mapping[str, Any]], row: str, col: str) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for r in records:
        table.setdefault(str(r[row]), Counter())[str(r[col])] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(table.items())}


def repetition(records: Sequence[Mapping[str, Any]], top: int = 10) -> dict[str, Any]:
    """Structure and exact-hash repetition at this draw count (compare at equal counts)."""

    n = len(records)
    out: dict[str, Any] = {"n": n}
    for name, key in (("structure", "structure"), ("exact", "program_sha256")):
        counter = Counter(r[key] for r in records)
        common = counter.most_common(top)
        out[name] = {"distinct": len(counter), "top10_share": (sum(c for _, c in common) / n) if n else None,
                     "collision": collision_rate(counter),
                     "top": [{"key": k, "count": c} for k, c in common] if name == "structure" else
                     [{"sha256_16": k[:16], "count": c} for k, c in common]}
    return out


def realized_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    out: dict[str, Any] = {"n": n}
    for name in ("const_propensity", "near_const_d", "zero_d", "substantial_crossover", "overlap_any"):
        out[name] = share(sum(1 for r in records if r[name]), n)
    out["d_class"] = {c: share(sum(1 for r in records if r["d_class"] == c), n) for c in D_CLASSES}
    out["bias_pos"] = share(sum(1 for r in records if r["bias"] > r["_bias_thr"]), n)
    out["bias_neg"] = share(sum(1 for r in records if r["bias"] < -r["_bias_thr"]), n)
    for name in ("sd_d", "max_abs_d", "sd_e", "clip_rows", "overlap_rows", "neg_rows", "pos_rows", "flat_rows",
                 "bias"):
        out[name] = _quantiles(r[name] for r in records)
    out["d_p1"] = _quantiles(r["d_q"]["p1"] for r in records)
    out["d_p99"] = _quantiles(r["d_q"]["p99"] for r in records)
    return out


def structure_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(records)}
    out["union_reads"] = _counts(min(r["union"], 10) for r in records)
    for slot in SLOTS:
        out[f"{slot}_reads"] = _counts(min(r["reads"][slot], 6) for r in records)
        out[f"{slot}_depth"] = _counts(r["depth"][slot] for r in records)
        out[f"{slot}_eligible"] = _quantiles(r["eligible"][slot] for r in records)
        out[f"{slot}_repeated"] = _quantiles(r["repeated"][slot] for r in records)
    out["roles"] = {role: _quantiles(r["roles"][role] for r in records) for role in GRAMMAR_ROLES}
    for name in ("p_program", "nodes", "unary", "binary", "wsum", "wsum_terms", "if", "cond", "unused",
                 "ty_overlap"):
        out[name] = _quantiles(r[name] for r in records)
    out["nodes_mean"] = float(np.mean([r["nodes"] for r in records])) if records else None
    return out


def mechanism_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    mech = [r["mechanism"] for r in records if "mechanism" in r]
    n = len(mech)
    out: dict[str, Any] = {"n": n}
    out["if_any"] = share(sum(1 for m in mech if m["if_nodes"] > 0), n)
    with_if = [m for m in mech if m["if_nodes"] > 0]
    out["if_inactive_any"] = share(sum(1 for m in with_if if m["if_inactive"] > 0), len(with_if))
    out["flat_args_any"] = share(sum(1 for m in mech if m["flat_args"] > 0), n)
    out["unfrozen_ops_any"] = share(sum(1 for m in mech if m["unfrozen_ops"] > 0), n)
    out["replay_mismatches"] = sum(1 for m in mech if not m["replay_ok"])
    return out


def effective_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pool = [r for r in records if "variables" in r.get("mechanism", {})]
    mech = [r["mechanism"] for r in pool]
    n = len(mech)
    out: dict[str, Any] = {"n": n, "headline": {k: share(sum(1 for m in mech if f(m)), n) for k, f in EFFECTIVE.items()}}
    out["mean_counts"] = {
        "treatment_reads": float(np.mean([r["reads"]["treatment"] for r in pool])) if n else None,
        "outcome_reads": float(np.mean([r["reads"]["outcome"] for r in pool])) if n else None,
        "effect_reads": float(np.mean([r["reads"]["effect"] for r in pool])) if n else None,
        "ty_overlap": float(np.mean([r["ty_overlap"] for r in pool])) if n else None,
        "eff_t": float(np.mean([m["eff_t"] for m in mech])) if n else None,
        "eff_y": float(np.mean([m["eff_y"] for m in mech])) if n else None,
        "eff_d": float(np.mean([m["eff_d"] for m in mech])) if n else None,
        "eff_rd": float(np.mean([m["eff_rd"] for m in mech])) if n else None,
        "eff_conf": float(np.mean([m["eff_conf"] for m in mech])) if n else None,
        "eff_any": float(np.mean([m["eff_any"] for m in mech])) if n else None,
    }
    out["fewer_effective_than_read"] = {
        "treatment": share(sum(1 for r in pool if r["mechanism"]["eff_t"] < r["reads"]["treatment"]), n),
        "outcome": share(sum(1 for r in pool if r["mechanism"]["eff_y"] < r["reads"]["outcome"]), n),
        "effect": share(sum(1 for r in pool if r["mechanism"]["eff_d"] < r["reads"]["effect"]), n),
    }
    rms_read = [v["rms"] for m in mech for v in m["variables"] if v["read"]]
    out["rms_read"] = {k: _quantiles(x[k] for x in rms_read) for k in RMS_KEYS}
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in pool:
        groups.setdefault(str(r.get("complexity")), []).append(r["mechanism"])
    out["by_complexity"] = {k: {"n": len(v), **{name: share(sum(1 for m in v if EFFECTIVE[name](m)), len(v))
                                                for name in ("conf_ge2", "d_ge1", "d_ge2", "rd_ge1",
                                                             "read_inert_any")}}
                            for k, v in sorted(groups.items())}
    return out


def program_summary(records: Sequence[Mapping[str, Any]], p_buckets: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Every grammar-layer table for a set of program-draw records."""

    out: dict[str, Any] = {"n": len(records), "headline": headline(records)}
    out["by_complexity"] = _strata(records, lambda r: str(r.get("complexity")))
    out["by_effect_regime"] = _strata(records, lambda r: r["effect_regime"])
    out["by_p"] = _p_ordered(_strata(records, lambda r: p_stratum(r["p_program"], p_buckets)), p_buckets)
    out["by_link"] = _strata(records, lambda r: r["link"], ("near_const_d", "zero_d", "substantial_crossover"))
    out["crosstab"] = {
        "effect_regime_by_d_class": _crosstab(records, "effect_regime", "d_class"),
        "effect_status_by_d_class": _crosstab(records, "effect_status", "d_class"),
        "effect_regime_by_effect_status": _crosstab(records, "effect_regime", "effect_status"),
        "complexity_by_d_class": _crosstab(records, "complexity", "d_class"),
    }
    non_null = [r for r in records if r["effect_regime"] != "null"]
    out["effect_status_non_null"] = {st: share(sum(1 for r in non_null if r["effect_status"] == st), len(non_null))
                                     for st in EFFECT_STATUSES if st != "forced_null"}
    out["structure"] = structure_summary(records)
    out["realized"] = realized_summary(records)
    out["mechanism"] = mechanism_summary(records)
    out["effective"] = effective_summary(records)
    out["repetition"] = repetition(records)
    out["events"] = {name: share(sum(1 for r in records if r["events"][name]), len(records)) for name in EVENTS}
    return out


# ---------------------------------------------------------------------------
# Presets


def tabular_preset(round_number: int, explicit: str | None = None) -> dict[str, Any]:
    """The training preset a round's library is profiled under.

    The round's own ``SparseTabularCausalPFN_programs_roundNN`` preset is definitive. Without one,
    the latest earlier round preset (with the profiled library swapped in) or, before any,
    ``PriorConfig`` defaults are a labelled fallback that is not definitive.
    """

    from oci.tabular_pfn.presets import PRESETS, get_preset, preset_sha256
    from oci.tabular_pfn.prior import PriorConfig

    intended = f"{TABULAR_PRESET_PREFIX}{int(round_number):02d}"
    if explicit is not None:
        if explicit not in PRESETS:
            raise ProfileError(f"unknown preset {explicit!r}")
        name = explicit
        kind = "round" if explicit == intended else "explicit"
    elif intended in PRESETS:
        name, kind = intended, "round"
    else:
        earlier = sorted(n for n in PRESETS if n.startswith(TABULAR_PRESET_PREFIX)
                         and n[len(TABULAR_PRESET_PREFIX):].isdigit()
                         and int(n[len(TABULAR_PRESET_PREFIX):]) < int(round_number))
        name, kind = (earlier[-1] if earlier else None), "fallback"
    if name is None:
        prior = {f.name: getattr(PriorConfig(), f.name) for f in fields(PriorConfig)}
        run = {"min_context_size": 80, "context_size": 3000, "query_size": 64}
        sha = hashlib.sha256(json.dumps(_jsonable(prior), sort_keys=True).encode()).hexdigest()
        label = "PriorConfig_defaults"
    else:
        resolved = get_preset(name)
        prior = dict(PRESETS[name]["prior"])
        run = {k: PRESETS[name]["run"][k] for k in ("min_context_size", "context_size", "query_size")}
        sha = preset_sha256(resolved)
        label = name
    return {"name": label, "kind": kind, "definitive": kind == "round", "intended": intended,
            "sha256": sha, "prior": _jsonable(prior), "run": run}


#: Stage-3 ``train`` settings the Stream B and Stream C layers read, with ``train``'s defaults.
MULTIMODAL_DEFAULTS: dict[str, Any] = {
    "min_context_size": 100, "context_size": 5000, "simulated_max_context": None,
    "query_size": 64, "stream_b_library_prob": 0.0, "stream_b_tabular_prob": 0.0,
    "paraphrase_bank": None, "rich_cache_dir": None, "rich_prob": 0.0, "rich_train_split": "train",
    "rich_min_context": 120, "rich_max_context": 4000, "rich_query_size": 128, "rich_within_cohort_prob": 0.65,
    "rich_note_presence_prob": 0.35, "rich_capture_prob": 0.0,
    "rich_notes_only_prob": 0.40, "rich_longitudinal_prob": 0.40, "rich_longitudinal_documented_prob": 0.0,
}


def multimodal_preset(round_number: int, explicit: str | None = None) -> dict[str, Any]:
    """The Stage-3 preset whose Streams B and C a round's library feeds (same fallback rule)."""

    from oci.longitudinal.multimodal_pfn_presets import PRESETS

    intended = f"{MULTIMODAL_PRESET_PREFIX}{int(round_number):02d}"
    if explicit is not None:
        if explicit not in PRESETS:
            raise ProfileError(f"unknown multimodal preset {explicit!r}")
        name, kind = explicit, "round" if explicit == intended else "explicit"
    elif intended in PRESETS:
        name, kind = intended, "round"
    else:
        earlier = sorted(n for n in PRESETS if n.startswith(MULTIMODAL_PRESET_PREFIX)
                         and n[len(MULTIMODAL_PRESET_PREFIX):].isdigit()
                         and int(n[len(MULTIMODAL_PRESET_PREFIX):]) < int(round_number))
        name, kind = (earlier[-1] if earlier else None), "fallback"
    train = dict(PRESETS[name]["train"]) if name else {}
    settings = {k: train.get(k, default) for k, default in MULTIMODAL_DEFAULTS.items()}
    sha = hashlib.sha256(json.dumps(_jsonable(train), sort_keys=True).encode()).hexdigest() if name else None
    return {"name": name or "defaults", "kind": kind, "definitive": kind == "round", "intended": intended,
            "sha256": sha, **settings}


def context_sizes(preset: Mapping[str, Any], s: ProfileSettings) -> list[int]:
    """Training context sizes to profile: the settings' list, else the preset's minimum,
    geometric middle (rounded to a multiple of 10), and maximum."""

    if s.context_sizes:
        return [int(x) for x in s.context_sizes]
    lo, hi = int(preset["run"]["min_context_size"]), int(preset["run"]["context_size"])
    mid = int(round(math.sqrt(lo * hi) / 10.0) * 10)
    return sorted({lo, mid, hi})


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# Layers


def profile_grammar(grammar: cp.Grammar, s: ProfileSettings, p_buckets: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """The grammar branch: ``s.grammar_draws`` programs alternating with their simulations on one
    generator seeded ``s.seed`` (the plan's recipe), each also evaluated with frozen statistics on
    a sample of its own (permutations for the first ``s.effective_draws``)."""

    rng = np.random.default_rng(int(s.seed))
    records = []
    t0 = time.perf_counter()
    for i in range(int(s.grammar_draws)):
        complexity, program = sample_program_with_regime(grammar, rng)
        study = cp.simulate(program, int(s.rows), rng)
        rec = draw_record(program, study, s, source="grammar", complexity=complexity)
        rec["_bias_thr"] = s.bias_threshold
        mrng = np.random.default_rng([int(s.seed), _EFFECTIVE_TAG, i])
        rec["mechanism"] = mechanism_sensitivity(program, int(s.rows), mrng, s, permute=i < int(s.effective_draws))
        records.append(rec)
    summary = program_summary(records, p_buckets)
    summary["runtime_s"] = time.perf_counter() - t0
    summary["seed"] = int(s.seed)
    summary["rows"] = int(s.rows)
    return summary


def profile_named(library: Any, s: ProfileSettings) -> dict[str, Any]:
    """Each named program once: structure, realized behavior, and effective inputs (designer material)."""

    out = {}
    for idx, (name, program) in enumerate(sorted(library.named_programs.items())):
        canon = cp.canonicalize(program)
        rng = np.random.default_rng([int(s.seed), _NAMED_TAG, idx])
        study = cp.simulate(program, int(s.rows), rng)
        rec = draw_record(canon, study, s, source="named", complexity=None)
        mech = mechanism_sensitivity(canon, int(s.rows), rng, s, permute=True)
        mech.pop("variables", None)
        rec["mechanism"] = mech
        rec["weight"] = float(library.top_level_probabilities().get(name, 0.0))
        out[name] = {k: v for k, v in rec.items() if not k.startswith("_")}
    return out


_WORKER_LIBRARIES: dict[str, Any] = {}


def _worker_library(path: str) -> Any:
    from oci.tabular_pfn.program_prior import load_library

    if path not in _WORKER_LIBRARIES:
        _WORKER_LIBRARIES[path] = load_library(path, use_cache=False)
    return _WORKER_LIBRARIES[path]


def _prior_config(prior: Mapping[str, Any], library_path: str) -> Any:
    from oci.tabular_pfn.prior import PriorConfig

    known = {f.name for f in fields(PriorConfig)}
    values = {k: (tuple(v) if isinstance(v, list) else v) for k, v in prior.items() if k in known}
    values["library_path"] = str(library_path)
    return PriorConfig(**values)


def _endpoint_draw(study: Mapping[str, Any], n_ctx: int) -> dict[str, Any]:
    """Effect spread within this study on the endpoint's reporting scale."""
    meta = study["meta"]
    outcome = meta.get("outcome_type", "binary")
    tau = np.asarray(study["true_ite"], dtype=np.float64)
    record = {"outcome": outcome, "exact_zero": not np.any(tau)}
    if outcome == "rmst":
        if meta["scale"] == "fraction_of_horizon":
            tau = tau * meta["horizon_days"]
        elif meta["scale"] != "days":
            raise ProfileError("Unknown RMST reporting scale")
        law = meta["rmst"]
        structure = law["effect_structure"]
        across_patients = "common" if structure == "homogeneous" else "patient-specific"
        over_time = "constant" if law["early"] == law["late"] else "time-varying"
        hazard_effect = "no treatment effect" if structure == "zero" else f"{across_patients} {over_time} HR"
        record.update(horizon_days=meta["horizon_days"], effect_structure=structure, hazard_effect=hazard_effect)
    elif outcome == "continuous":
        tau = tau / max(float(np.std(study["y"][:n_ctx], dtype=np.float64)), 1e-4)
    record["ite_sd"] = float(meta["ite_sd_days"] if outcome == "rmst" else np.std(tau))
    record["mean_effect"] = float(tau.mean())
    return record


def _endpoint_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    units = {"binary": "risk difference", "continuous": "context SD", "rmst": "days", "survival": "log HR"}

    def summarize(group):
        return {"n": len(group), "exact_zero": sum(int(r["exact_zero"]) for r in group),
                "ite_sd": _quantiles(r["ite_sd"] for r in group),
                "mean_effect": _quantiles(r["mean_effect"] for r in group)}

    result = {}
    for outcome in sorted({r["outcome"] for r in records}):
        selected = [r for r in records if r["outcome"] == outcome]
        entry = {"unit": units[outcome], **summarize(selected)}
        if outcome == "rmst":
            for key in ("horizon_days", "effect_structure", "hazard_effect"):
                entry[f"by_{key}"] = {str(value): summarize([r for r in selected if r[key] == value])
                                     for value in sorted({r[key] for r in selected})}
        result[outcome] = entry
    return result


def mixture_draw(task: tuple[str, dict[str, Any], int, int, dict[str, Any], int | None]) -> dict[str, Any]:
    """One whole-library study through the training prior (``sample_library_study``), with the
    program's structure for grammar and named draws (worker-safe)."""

    from oci.tabular_pfn.program_prior import sample_library_study

    path, prior, seed, n_total, settings, n_ctx = task
    library = _worker_library(path)
    s = ProfileSettings.from_dict(settings)
    kind, obj, complexity = sample_with_regime(library.grammar, np.random.default_rng(int(seed)))
    study = sample_library_study(int(seed), int(n_total), library=library, prior=_prior_config(prior, path))
    meta = study["meta"]
    source = str(meta.get("source"))
    rec: dict[str, Any] = {"source": source, "family": str(meta.get("family")), "p": int(study["X"].shape[1]),
                           "p_program": meta.get("p_program"), "n_padding": int(meta.get("n_padding", 0)),
                           "replicated": (kind == "macro") == (source == "legacy")}
    if n_ctx is None:
        return rec
    rec["endpoint"] = _endpoint_draw(study, n_ctx)
    # Absolute risk thresholds in the binary adjustment policy have no
    # meaning in the units of a continuous or time-to-event response.
    if rec["endpoint"]["outcome"] != "binary":
        return rec
    if kind == "program":
        canon = cp.canonicalize(obj)
        rec.update(draw_record(canon, study, s, source=source, complexity=complexity))
        rec["family"] = str(meta.get("family"))
        rec["p"] = int(study["X"].shape[1])
    else:
        rec.update(realized_behavior(study["true_propensity"], study["true_y0"], study["true_y1"], s))
    rec["_bias_thr"] = s.bias_threshold
    return rec


def _realized_groups(records: Sequence[Mapping[str, Any]], key: Callable[[Mapping[str, Any]], str],
                     measures: Sequence[str]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(key(r)), []).append(r)
    out = {}
    for name, sub in sorted(groups.items()):
        summary = realized_summary(sub)
        out[name] = {"n": len(sub), **{m: summary[m] for m in measures}}
    return out


def _map(fn: Callable[[Any], Any], tasks: Sequence[Any], jobs: int) -> list[Any]:
    if int(jobs) <= 1 or len(tasks) < 2:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=int(jobs)) as pool:
        return list(pool.map(fn, tasks, chunksize=max(1, len(tasks) // (int(jobs) * 8))))


def profile_mixture(library_path: str, preset: Mapping[str, Any], s: ProfileSettings,
                    p_buckets: Sequence[Sequence[Any]], *, jobs: int = 1, realized: bool = True) -> dict[str, Any]:
    """Whole-library draws through the training prior: P (seeds ``s.mixture_seed + i`` at
    ``s.mixture_rows`` rows, as ``library_small_p_fractions``) and realized behavior at each
    training context size (``s.realized_seed + s.realized_seed_step * i``, context plus query rows)."""

    settings = _jsonable(asdict(s))
    out: dict[str, Any] = {}
    t0 = time.perf_counter()
    tasks = [(library_path, preset["prior"], int(s.mixture_seed) + i, int(s.mixture_rows), settings, None)
             for i in range(int(s.mixture_draws))]
    rows = _map(mixture_draw, tasks, jobs)
    n = len(rows)
    ps = np.asarray([r["p"] for r in rows], dtype=np.int64)
    p_out: dict[str, Any] = {"n": n, "seed": int(s.mixture_seed), "rows": int(s.mixture_rows),
                             "p_le_5": share(int((ps <= 5).sum()), n), "p_le_10": share(int((ps <= 10).sum()), n),
                             "p": _quantiles(ps.tolist(), (5, 10, 25, 50, 75, 90, 95)),
                             "by_p": _p_ordered(_counts(p_stratum(int(p), p_buckets) for p in ps), p_buckets),
                             "replication_mismatches": sum(1 for r in rows if not r["replicated"])}
    by_source: dict[str, Any] = {}
    for src in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == src]
        sp = np.asarray([r["p"] for r in sub])
        by_source[src] = {"share": share(len(sub), n), "p_le_5": share(int((sp <= 5).sum()), len(sub)),
                          "p_le_10": share(int((sp <= 10).sum()), len(sub)),
                          "p": _quantiles(sp.tolist(), (10, 50, 90))}
        if src != "legacy":
            by_source[src]["padded"] = share(sum(1 for r in sub if r["n_padding"] > 0), len(sub))
            by_source[src]["p_program"] = _quantiles(r["p_program"] for r in sub)
    p_out["by_source"] = by_source
    p_out["runtime_s"] = time.perf_counter() - t0
    out["p"] = p_out
    if not realized:
        return out
    sizes = context_sizes(preset, s)
    query = int(preset["run"]["query_size"])
    out["realized"] = {}
    for n_ctx in sizes:
        t1 = time.perf_counter()
        tasks = [(library_path, preset["prior"], int(s.realized_seed) + int(s.realized_seed_step) * i, n_ctx + query,
                  settings, n_ctx) for i in range(int(s.realized_draws))]
        draws = _map(mixture_draw, tasks, jobs)
        recs = [r for r in draws if r["endpoint"]["outcome"] == "binary"]
        # Keep the observed endpoint mixture intact. For the binary policy,
        # replay converted seeds through the same source sampler, disabling
        # conversion only. A natively non-binary program remains ineligible.
        prior = preset["prior"]
        conversion_prob = sum(float(prior.get(k, 0.)) for k in ("continuous_outcome_prob", "survival_outcome_prob"))
        observed_binary = len(recs)
        replays = []
        if 0. < conversion_prob < 1.:
            binary_prior = dict(prior, continuous_outcome_prob=0., survival_outcome_prob=0.)
            replay_tasks = [(path, binary_prior, *args) for (path, _, *args), draw in zip(tasks, draws, strict=True)
                            if draw["endpoint"]["outcome"] != "binary"]
            if replay_tasks:
                replays = _map(mixture_draw, replay_tasks, jobs)
                recs.extend(r for r in replays if r["endpoint"]["outcome"] == "binary")
        programs = [r for r in recs if r["source"] != "legacy"]
        block: dict[str, Any] = {
            "n_ctx": n_ctx, "n_total": n_ctx + query, "draws": len(draws),
            "by_outcome": _endpoint_summary([r["endpoint"] for r in draws]),
            "risk_difference_subset": "binary_sources" if replays else "binary",
            "observed_binary": observed_binary, "replayed_binary": len(recs) - observed_binary,
            "all": realized_summary(recs),
        }
        block["by_source"] = {src: realized_summary([r for r in recs if r["source"] == src])
                              for src in sorted({r["source"] for r in recs})}
        block["by_family"] = _realized_groups(recs, lambda r: r["family"],
                                              ("near_const_d", "zero_d", "substantial_crossover", "bias_pos",
                                               "bias_neg", "const_propensity"))
        block["by_p"] = _p_ordered(_realized_groups(recs, lambda r: p_stratum(r["p"], p_buckets),
                                                    ("near_const_d", "zero_d", "substantial_crossover")), p_buckets)
        block["programs"] = {"n": len(programs), "headline": headline(programs) if programs else {},
                             "note": "expression measures over grammar and named draws only"}
        grammar_draws = [r for r in programs if r["source"] == "grammar"]
        block["grammar_by_complexity"] = _strata(grammar_draws, lambda r: str(r.get("complexity")))
        block["replication_mismatches"] = sum(1 for r in (*draws, *replays) if not r["replicated"])
        block["runtime_s"] = time.perf_counter() - t1
        out["realized"][f"n_ctx={n_ctx}"] = block
    return out


class RecordingSampler:
    """Wrap an ``rng -> program`` sampler and keep every program it returns (the generator is
    passed through unchanged, so the episode's draws are those of the wrapped sampler)."""

    def __init__(self, inner: Callable[[np.random.Generator], dict[str, Any]]):
        self.inner = inner
        self.drawn: list[dict[str, Any]] = []

    def __call__(self, rng: np.random.Generator) -> dict[str, Any]:
        program = self.inner(rng)
        self.drawn.append(program)
        return program


def stream_b_episode(sampler: Callable[[np.random.Generator], dict[str, Any]], design: Any, paraphrase_bank: Any,
                     seed: int, step: int, n_patients: int, s: ProfileSettings,
                     named_label: Callable[[Mapping[str, Any]], str | None] | None = None,
                     *, tabular_prob: float = 0.0) -> dict[str, Any]:
    """One Stream-B training episode with every episode drawing its mechanism from the library
    (``library_prob=1``; the episode's own generators are unchanged), and what happened.
    ``named_label`` (the library's :meth:`~oci.tabular_pfn.program_prior.Library.named_label`)
    tells a named draw from a grammar draw as training does, by the drawn program itself."""

    from synthetic_data.longitudinal import sample_informative_presence_episode

    recorder = RecordingSampler(sampler)
    # First micro-step, using the same independent inclusion draw as training.
    inc_tab = tabular_prob > 0 and np.random.default_rng([int(seed), int(step), 0, 0x544142]).random() < tabular_prob
    rows, prov = sample_informative_presence_episode(design, int(seed), int(step), int(n_patients),
                                                     paraphrase_bank=paraphrase_bank, micro_step=1, held_out=False,
                                                     library=recorder, library_prob=1.0, include_extra_tabular=inc_tab)
    bound = prov.get("mechanism_source") == "library"
    draws = []
    for i, program in enumerate(recorder.drawn):
        canon = cp.canonicalize(program)
        st = program_structure(canon)
        named = named_label is not None and named_label(program) is not None
        draws.append({"source": "named" if named else "grammar",
                      "union": st["union"], "p_program": st["p_program"], "nodes": st["nodes"],
                      "bound": bound and i == len(recorder.drawn) - 1})
    rec: dict[str, Any] = {"n_patients": int(n_patients), "attempts": len(recorder.drawn), "bound": bound,
                           "extra_tabular": "extra_tabular" in prov,
                           "fallback": bool(prov.get("library_fallback", False)),
                           "modalities": len(prov.get("active_modalities") or []), "draws": draws}
    if bound:
        reads = list(prov.get("program_columns") or [])
        rec.update(reads=len(reads), reads_presence=bool(prov.get("program_reads_presence")),
                   program_sha256=prov.get("program_sha256"), bound_sha256=prov.get("bound_program_sha256"),
                   structure=structure_key(cp.canonicalize(recorder.drawn[-1])))
    e = [r["true_treatment_prob"] for r in rows]
    rec.update(realized_behavior(e, [r["true_y0"] for r in rows], [r["true_y1"] for r in rows], s))
    rec["_bias_thr"] = s.bias_threshold
    return rec


_WORKER_STREAM_B: dict[str, Any] = {}


def _stream_b_inputs(paraphrase_bank: str | None) -> tuple[list[Any] | None, Any]:
    key = f"designs|{paraphrase_bank}"
    if key not in _WORKER_STREAM_B:
        from synthetic_data.paraphrase_bank import load_paraphrase_bank
        from synthetic_data.study_designs import DEFAULT_BANK, load_bank

        designs = None
        if Path(DEFAULT_BANK).is_file():
            designs = [d for d in load_bank(DEFAULT_BANK)["designs"] if d["question"]["split"] == "train"]
        bank = None
        if paraphrase_bank:
            path = Path(paraphrase_bank)
            path = path if path.is_absolute() else REPO_ROOT / path
            bank = load_paraphrase_bank(path) if path.is_file() else None
        _WORKER_STREAM_B[key] = (designs, bank)
    return _WORKER_STREAM_B[key]


def stream_b_task(task: tuple[str, int, int, int, str | None, dict[str, Any], float]) -> dict[str, Any]:
    """Worker-safe :func:`stream_b_episode` on the training design bank (train split; the design
    is chosen as Stage-3 training chooses it) with the library's sampler."""

    from functools import partial

    from oci.tabular_pfn.program_prior import sample_library_program

    path, seed, step, n_patients, paraphrase_bank, settings, tabular_prob = task
    library = _worker_library(path)
    designs, bank = _stream_b_inputs(paraphrase_bank)
    design = None
    if designs:
        design = designs[int(np.random.default_rng([int(seed), int(step), 1, _DESIGN_TAG]).integers(len(designs)))]
    rec = stream_b_episode(partial(sample_library_program, library), design, bank, seed, step, n_patients,
                           ProfileSettings.from_dict(settings), library.named_label, tabular_prob=tabular_prob)
    rec["design"] = design is not None
    rec["paraphrase_bank"] = bank is not None
    return rec


def stream_b_sizes(mm: Mapping[str, Any], s: ProfileSettings) -> list[int]:
    lo = int(mm["min_context_size"])
    hi = int(mm["context_size"])
    if mm.get("simulated_max_context") is not None:
        hi = min(hi, int(mm["simulated_max_context"]))
    if s.stream_b_max_patients:
        hi = max(lo, min(hi, int(s.stream_b_max_patients)))
    sizes = []
    for k in range(int(s.stream_b_episodes)):
        r = np.random.default_rng([int(s.seed), k + 1, _STREAM_B_SIZE_TAG])
        sizes.append(int(max(lo, min(hi, round(math.exp(r.uniform(math.log(lo), math.log(hi))))))) + int(mm["query_size"]))
    return sizes


def stream_b_summary(episodes: Sequence[Mapping[str, Any]], *, library_prob: float | None) -> dict[str, Any]:
    n = len(episodes)
    bound = [e for e in episodes if e["bound"]]
    out: dict[str, Any] = {"episodes": n, "attempted": n, "bound": share(len(bound), n),
                           "fallback": share(sum(1 for e in episodes if e["fallback"]), n),
                           "no_columns": share(sum(1 for e in episodes if e["fallback"] and e["attempts"] == 0), n),
                           "attempts": _counts(e["attempts"] for e in episodes)}
    draws = [d for e in episodes for d in e["draws"]]
    out["draws"] = len(draws)
    out["draw_bound"] = share(sum(1 for d in draws if d["bound"]), len(draws))

    def bucket(u: int) -> str:
        return str(u) if u < 4 else "4+"

    out["draw_bound_by_union"] = {k: share(sum(1 for d in draws if bucket(d["union"]) == k and d["bound"]),
                                           sum(1 for d in draws if bucket(d["union"]) == k))
                                  for k in sorted({bucket(d["union"]) for d in draws})}
    out["draw_bound_by_source"] = {k: share(sum(1 for d in draws if d["source"] == k and d["bound"]),
                                            sum(1 for d in draws if d["source"] == k))
                                   for k in sorted({d["source"] for d in draws})}
    first = [e["draws"][0] for e in episodes if e["draws"]]
    out["first_draw_union_mean"] = float(np.mean([d["union"] for d in first])) if first else None
    final = [e["draws"][-1] for e in bound]
    out["bound_draw_union_mean"] = float(np.mean([d["union"] for d in final])) if final else None
    out["presence_reads"] = share(sum(1 for e in bound if e.get("reads_presence")), len(bound))
    out["reads"] = _quantiles(e.get("reads", 0) for e in bound)
    out["distinct_programs"] = len({e.get("program_sha256") for e in bound})
    out["distinct_bound"] = len({e.get("bound_sha256") for e in bound})
    out["program_collision"] = collision_rate(Counter(e.get("program_sha256") for e in bound))
    out["structure_collision"] = collision_rate(Counter(e.get("structure") for e in bound))
    out["realized_bound"] = realized_summary(bound) if bound else {"n": 0}
    out["realized_fallback"] = realized_summary([e for e in episodes if not e["bound"]]) if n > len(bound) else {"n": 0}
    out["library_prob"] = library_prob
    if library_prob is not None and n:
        out["training_library_share"] = float(library_prob) * len(bound) / n
    out["design_bank"] = all(e.get("design", True) for e in episodes)
    out["paraphrase_bank"] = all(e.get("paraphrase_bank", True) for e in episodes)
    return out


def stream_b_library_prob(mm: Mapping[str, Any], library: Any) -> tuple[float, str]:
    """The Stream-B library probability training uses, and where it comes from: the round's own
    multimodal preset's ``stream_b_library_prob`` (``multimodal_preset``); for a round without
    one, the library file's ``stream_b.library_prob`` (``library``), or 0.5 when the file has no
    such value (``default``), as ``scripts/train_programs_round.sh`` passes it with
    ``--stream-b-library-prob``."""

    if mm.get("kind") in ("round", "explicit"):
        return float(mm.get("stream_b_library_prob") or 0.0), "multimodal_preset"
    value = (library.raw.get("stream_b") or {}).get("library_prob")
    if value is None:
        return 0.5, "default"
    return float(value), "library"


def profile_stream_b(library_path: str, mm: Mapping[str, Any], s: ProfileSettings, *, library_prob: float,
                     jobs: int = 1) -> dict[str, Any]:
    t0 = time.perf_counter()
    settings = _jsonable(asdict(s))
    tab_prob = float(mm.get("stream_b_tabular_prob", 0.))
    tasks = [(library_path, int(s.seed), k + 1, n, mm.get("paraphrase_bank"), settings, tab_prob)
             for k, n in enumerate(stream_b_sizes(mm, s))]
    episodes = _map(stream_b_task, tasks, jobs)
    out = stream_b_summary(episodes, library_prob=float(library_prob))
    out.update(profile_scope="binary_source_mechanisms", stream_b_tabular_prob=tab_prob,
               extra_tabular=share(sum(int(r["extra_tabular"]) for r in episodes), len(episodes)))
    out["runtime_s"] = time.perf_counter() - t0
    out["sizes"] = _quantiles(t[3] for t in tasks)
    return out


def stream_c_cache_dir(mm: Mapping[str, Any], override: str | Path | None = None,
                       root: Path = REPO_ROOT) -> tuple[Path | None, str]:
    """The rich cache Stream C reads and where it comes from: ``override`` (``--rich-cache-dir``),
    else the multimodal preset's ``rich_cache_dir``, a relative path under the repository root
    as Stage-3 training resolves it. The source is ``multimodal_preset`` when the directory is
    the preset's, else ``override``."""

    raw = mm.get("rich_cache_dir")
    preset_dir = None if not raw else (Path(raw) if Path(raw).is_absolute() else Path(root) / raw).resolve()
    if override is None:
        return preset_dir, "multimodal_preset"
    path = Path(override).expanduser().resolve()
    return path, ("multimodal_preset" if preset_dir is not None and path == preset_dir else "override")


def rich_manifest_sha256(cache_dir: str | Path | None) -> str | None:
    """SHA-256 of a rich cache's ``manifest.json`` (None without one)."""

    if not cache_dir:
        return None
    path = Path(cache_dir) / "manifest.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def stream_c_sizes(mm: Mapping[str, Any], s: ProfileSettings) -> list[tuple[int, int]]:
    """``(seed, n_ctx)`` of each Stream C episode: context sizes log-uniform over the preset's
    ``rich_min_context``..``rich_max_context`` (capped by ``s.stream_c_max_patients``) as
    ``multimodal_pfn._sample_log_uniform_int`` draws them, and even episode seeds (as
    training's), both from a generator of the profile's own."""

    lo, hi = int(mm["rich_min_context"]), int(mm["rich_max_context"])
    if s.stream_c_max_patients:
        hi = max(lo, min(hi, int(s.stream_c_max_patients)))
    out = []
    for k in range(int(s.stream_c_episodes)):
        r = np.random.default_rng([int(s.seed), k + 1, _STREAM_C_SIZE_TAG])
        n_ctx = lo if lo >= hi else int(max(lo, min(hi, round(math.exp(r.uniform(math.log(lo), math.log(hi)))))))
        out.append((2 * int(r.integers(1 << 40)), n_ctx))
    return out


def stream_c_episode(store: Any, seed: int, n_ctx: int, n_q: int, s: ProfileSettings, *,
                     sampler: Callable[[np.random.Generator], dict[str, Any]] | None,
                     record_programs: Sequence[Mapping[str, Any]], record_program_prob: float,
                     within_cohort_prob: float, named_label: Callable[[Mapping[str, Any]], str | None] | None = None,
                     effective_rng: np.random.Generator | None = None,
                     note_presence_prob: float = 0.0, capture_prob: float = 0.0,
                     notes_only_prob: float = 0.4, longitudinal_prob: float = 0.4,
                     longitudinal_documented_prob: float = 0.0) -> dict[str, Any]:
    """One Stream-C training episode's patients and mechanism
    (:meth:`~oci.longitudinal.rich_cache.RichRecordsEpisodeStore.episode_mechanism`, the
    sampler wrapped in a recorder), and what happened; with ``effective_rng``, a bound
    episode's effective inputs (:func:`record_mechanism_sensitivity`)."""

    from causal_programs.unified import UnifiedPrior
    native = isinstance(sampler, UnifiedPrior)
    recorder = RecordingSampler(sampler) if sampler is not None and not native else None
    trace: dict[str, Any] = {}
    mech = store.episode_mechanism(int(seed), int(n_ctx), int(n_q), tabular_sampler=sampler if native else recorder,
                                   record_programs=record_programs, record_program_prob=float(record_program_prob),
                                   within_cohort_prob=float(within_cohort_prob),
                                   note_presence_prob=float(note_presence_prob), capture_prob=capture_prob,
                                   notes_only_prob=notes_only_prob, longitudinal_prob=longitudinal_prob,
                                   longitudinal_documented_prob=longitudinal_documented_prob, trace=trace)
    sel, dgp = mech["sel"], mech["dgp"]
    rec: dict[str, Any] = {
        "n_requested": int(n_ctx) + int(n_q), "n_patients": len(sel), "scope": str(mech["scope"]).split(":", 1)[0],
        # Thinned episodes read fewer columns, so the store says whether the patients share one cohort.
        "captured": mech["captured"], "one_cohort": bool(mech["one_cohort"]), "thin_mode": str(mech.get("thin_mode") or "none"),
        "columns": len(mech["col_idx"]), "bindable_columns": int(trace.get("bindable_columns", 0)),
        # The record path as drawn: an episode no record program can read falls back to a tabular one.
        "use_record": bool(trace.get("use_record") or trace.get("record_fallback")),
        "record_fallback": bool(trace.get("record_fallback")),
        "attempts": int(trace.get("attempts", 0)), "reason": trace.get("reason"),
        "failures": {k: int(v) for k, v in sorted((trace.get("failures") or {}).items())},
        "tabular_draws": len(recorder.drawn) if recorder is not None else 0, "bound": dgp is not None,
    }
    if dgp is None:
        return rec
    kind = str(dgp["program_kind"])
    if kind == "unified":
        m = dgp["_unified"].meta
        rec.update(kind=kind, source=kind, reads=len(dgp["program_columns"]),
                   program_sha256=dgp["program_sha256"], bound_sha256=dgp["bound_program_sha256"],
                   structure=json.dumps(dgp["role_names"], sort_keys=True),
                   is_null_hte=bool(dgp["is_null_hte"]), permutation=m["permutation_sensitivity"])
        rec.update(realized_behavior(dgp["true_prop"], dgp["p0"], dgp["p1"], s))
        rec["_bias_thr"] = s.bias_threshold
        return rec
    canon = cp.canonicalize(dgp["bound_program"])
    if kind == "record":
        source = "record"
    else:
        named = named_label is not None and recorder is not None and named_label(recorder.drawn[-1]) is not None
        source = "named" if named else "grammar"
    rec.update(kind=kind, source=source, reads=len(dgp["program_columns"]), program_sha256=dgp["program_sha256"],
               bound_sha256=dgp["bound_program_sha256"], structure=structure_key(canon),
               is_null_hte=bool(dgp["is_null_hte"]))
    rec.update(realized_behavior(dgp["true_prop"], dgp["p0"], dgp["p1"], s))
    rec["_bias_thr"] = s.bias_threshold
    if effective_rng is not None:
        names = [r if isinstance(r, str) else r["name"] for r in canon.get("requires") or []]
        index = {name: j for j, name in enumerate(store.documented_columns)}
        table = {name: np.asarray(store.documented[sel, index[name]], dtype=np.float64) for name in names}
        roles = {b["column"]: b["declared_role"] for b in (dgp["bound_program"].get("meta") or {}).get("binding") or []}
        rec["mechanism"] = record_mechanism_sensitivity(canon, table, len(sel), effective_rng, s, outcomes=dgp,
                                                        roles=roles)
    return rec


_WORKER_STREAM_C: dict[tuple[str, str, str | None], Any] = {}


def _stream_c_store(cache_dir: str, split: str, manifest_sha256: str | None) -> Any:
    from oci.longitudinal.rich_cache import RichRecordsEpisodeStore

    key = (str(cache_dir), str(split), manifest_sha256)
    if key not in _WORKER_STREAM_C:
        _WORKER_STREAM_C.clear()
        _WORKER_STREAM_C[key] = RichRecordsEpisodeStore(cache_dir, split=split)
    return _WORKER_STREAM_C[key]


def _note_presence_prob(mm: Mapping[str, Any]) -> float:
    """The probability that a Stream C episode thins its notes (``rich_note_presence_prob``)."""

    return float(mm.get("rich_note_presence_prob", MULTIMODAL_DEFAULTS["rich_note_presence_prob"]))


def stream_c_task(task: tuple[str, str, str, str | None, int, int, int, float, dict[str, float], dict[str, Any], bool, int]
                  ) -> dict[str, Any]:
    """Worker-safe :func:`stream_c_episode` with the library's sampler and ``stream_c`` record
    programs, as Stage-3 training passes them (``multimodal_pfn.train``)."""

    from oci.tabular_pfn.program_prior import library_record_programs, record_sampler

    path, cache_dir, split, manifest_sha, seed, n_ctx, n_q, within, observation, settings, effective, k = task
    library = _worker_library(path)
    store = _stream_c_store(cache_dir, split, manifest_sha)
    s = ProfileSettings.from_dict(settings)
    eff_rng = np.random.default_rng([int(s.seed), _STREAM_C_EFFECTIVE_TAG, int(k)]) if effective else None
    return stream_c_episode(store, seed, n_ctx, n_q, s, sampler=record_sampler(library),
                            record_programs=library_record_programs(library),
                            record_program_prob=float(getattr(library, "stream_c", {}).get("record_program_prob", 0)),
                            within_cohort_prob=within, named_label=getattr(library, "named_label", None), effective_rng=eff_rng,
                            **observation)


def stream_c_effective_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Effective inputs of the bound Stream C draws that carry them, overall and by program kind."""

    pool = [r for r in records if "variables" in (r.get("mechanism") or {})]
    mech = [r["mechanism"] for r in pool]
    n = len(mech)
    out: dict[str, Any] = {"n": n, "headline": {k: share(sum(1 for m in mech if f(m)), n) for k, f in EFFECTIVE.items()}}
    out["by_kind"] = {}
    for kind in STREAM_C_KINDS:
        sub = [r["mechanism"] for r in pool if r["kind"] == kind]
        out["by_kind"][kind] = {"n": len(sub), **{name: share(sum(1 for m in sub if EFFECTIVE[name](m)), len(sub))
                                                  for name in STREAM_C_EFFECTIVE_BY_KIND}}
    out["mean_counts"] = {key: (float(np.mean([m[key] for m in mech])) if n else None)
                          for key in ("eff_t", "eff_y", "eff_d", "eff_rd", "eff_conf", "eff_any", "read_inert")}
    out["mean_counts"]["reads"] = float(np.mean([r["reads"] for r in pool])) if n else None
    out["replay_mismatches"] = sum(1 for m in mech if not m["replay_ok"])
    out["episode_mismatches"] = sum(1 for m in mech if m.get("episode_ok") is False)
    out["unfrozen_ops_any"] = share(sum(1 for m in mech if m["unfrozen_ops"] > 0), n)
    return out


def stream_c_summary(episodes: Sequence[Mapping[str, Any]], *, rich_prob: float,
                     record_program_prob: float) -> dict[str, Any]:
    """Binding, scope, diversity, realized behavior, and effective inputs of Stream C episodes;
    the training share is ``rich_prob`` times the bound share (skipped episodes train nothing)."""

    n = len(episodes)
    bound = [e for e in episodes if e["bound"]]
    record_path = [e for e in episodes if e["use_record"]]
    tabular_path = [e for e in episodes if not e["use_record"]]
    out: dict[str, Any] = {"episodes": n, "bound": share(len(bound), n), "skipped": share(n - len(bound), n),
                           "attempts": _counts(e["attempts"] for e in episodes),
                           "attempts_bound": _quantiles(e["attempts"] for e in bound),
                           "no_columns": share(sum(1 for e in episodes if e["reason"] == "no_columns"), n),
                           "record_path": share(len(record_path), n), "record_program_prob": float(record_program_prob)}
    out["bound_by_path"] = {"record": share(sum(1 for e in record_path if e["bound"]), len(record_path)),
                            "tabular": share(sum(1 for e in tabular_path if e["bound"]), len(tabular_path))}
    out["record_fallback"] = share(sum(1 for e in record_path if e.get("record_fallback")), len(record_path))
    out["kind"] = {k: share(sum(1 for e in bound if e["kind"] == k), len(bound)) for k in STREAM_C_KINDS}
    out["source"] = {k: share(sum(1 for e in bound if e["source"] == k), len(bound))
                     for k in ("record", "grammar", "named")}
    failures: Counter = Counter()
    for e in episodes:
        failures.update(e["failures"])
    out["failures"] = {k: int(v) for k, v in sorted(failures.items())}
    out["scope"] = {k: share(sum(1 for e in episodes if e["scope"] == k), n) for k in STREAM_C_SCOPES}
    out["bound_by_scope"] = {k: share(sum(1 for e in episodes if e["scope"] == k and e["bound"]),
                                      sum(1 for e in episodes if e["scope"] == k)) for k in STREAM_C_SCOPES}
    out["one_cohort"] = share(sum(1 for e in episodes if e["one_cohort"]), n)
    out["captured"] = share(sum(1 for e in episodes if e.get("captured")), n)
    out["thinned"] = share(sum(1 for e in episodes if e.get("thin_mode", "none") != "none"), n)
    out["patients"] = _quantiles(e["n_patients"] for e in episodes)
    out["bindable_columns"] = _quantiles(e["bindable_columns"] for e in episodes)
    out["reads"] = _quantiles(e["reads"] for e in bound)
    out["distinct_programs"] = len({e["program_sha256"] for e in bound})
    out["distinct_bound"] = len({e["bound_sha256"] for e in bound})
    out["program_collision"] = collision_rate(Counter(e["program_sha256"] for e in bound))
    out["bound_collision"] = collision_rate(Counter(e["bound_sha256"] for e in bound))
    out["structure_collision"] = collision_rate(Counter(e["structure"] for e in bound))
    out["realized_bound"] = realized_summary(bound) if bound else {"n": 0}
    out["null_hte"] = share(sum(1 for e in bound if e["is_null_hte"]), len(bound))
    out["rich_prob"] = float(rich_prob)
    out["training_share"] = float(rich_prob) * len(bound) / n if n else None
    out["effective"] = stream_c_effective_summary(bound)
    return out


def profile_stream_c(library_path: str, library: Any, mm: Mapping[str, Any], s: ProfileSettings, *,
                     cache_dir: Path | None, cache_source: str, jobs: int = 1) -> dict[str, Any]:
    """Stream C episodes on the rich cache's training split (see the module docstring); a layer
    with ``status: "missing"`` and ``missing_reason`` when it cannot be measured."""

    from causal_programs.binding import record_requires
    from oci.tabular_pfn.program_prior import library_record_programs

    t0 = time.perf_counter()
    split = str(mm.get("rich_train_split") or "train")
    sha = rich_manifest_sha256(cache_dir)
    out: dict[str, Any] = {
        "profile_scope": "binary_source_mechanisms",
        "cache": {"dir": None if cache_dir is None else str(cache_dir), "source": cache_source, "split": split,
                  "manifest_sha256": sha},
        "rich_prob": float(mm.get("rich_prob") or 0.0),
        "context": {"min": int(mm["rich_min_context"]), "max": int(mm["rich_max_context"]),
                    "query": int(mm["rich_query_size"]), "within_cohort_prob": float(mm["rich_within_cohort_prob"]),
                    "note_presence_prob": _note_presence_prob(mm),
                    "capture_prob": float(mm.get("rich_capture_prob", 0.0)),
                    "notes_only_prob": float(mm.get("rich_notes_only_prob", 0.4)),
                    "longitudinal_prob": float(mm.get("rich_longitudinal_prob", 0.4)),
                    "longitudinal_documented_prob": float(mm.get("rich_longitudinal_documented_prob", 0.0))},
        "record_programs": len(library_record_programs(library)),
        "record_program_prob": float(getattr(library, "stream_c", {}).get("record_program_prob", 0)),
    }

    def missing(reason: str, **extra: Any) -> dict[str, Any]:
        return {**out, **extra, "status": "missing", "missing_reason": reason, "episodes": 0,
                "runtime_s": time.perf_counter() - t0}

    if cache_dir is None:
        return missing("no_rich_cache_dir")
    if sha is None:
        return missing("no_cache_manifest")
    try:
        store = _stream_c_store(str(cache_dir), split, sha)
    except (OSError, ValueError, KeyError) as exc:
        return missing("cache_unreadable", error=type(exc).__name__)
    documented = set(store.manifest["documented_columns"])
    unreadable = [r for r in library_record_programs(library) if set(record_requires(r["program"])) - documented]
    if unreadable:
        # Stage-3 training refuses a library whose record programs read undocumented columns.
        return missing("record_programs_read_undocumented_columns", record_programs_unreadable=len(unreadable))
    settings = _jsonable(asdict(s))
    n_q = int(mm["rich_query_size"])
    within = float(mm["rich_within_cohort_prob"])
    observation = {key: out["context"][key] for key in (
        "note_presence_prob", "capture_prob", "notes_only_prob", "longitudinal_prob", "longitudinal_documented_prob"
    )}
    tasks = [(library_path, str(cache_dir), split, sha, seed, n_ctx, n_q, within, observation, settings,
              k < int(s.stream_c_effective_episodes), k) for k, (seed, n_ctx) in enumerate(stream_c_sizes(mm, s))]
    episodes = _map(stream_c_task, tasks, jobs)
    out.update(stream_c_summary(episodes, rich_prob=out["rich_prob"], record_program_prob=out["record_program_prob"]))
    if any(e.get("kind") == "unified" for e in episodes):
        out["source"] = out["kind"] = {"unified": share(sum(e["bound"] for e in episodes), len(episodes))}
        values = [v for e in episodes for axis in e.get("permutation", {}).values() for v in axis.values()]
        out["effective"] = {"checks": len(values), "inert": sum(v <= 1e-6 for v in values)}
    out["status"] = "measured"
    out["split_patients"] = int(store.num_patients)
    out["split_cohorts"] = len(store.cohort_to_indices)
    out["sizes"] = _quantiles(t[5] for t in tasks)
    out["runtime_s"] = time.perf_counter() - t0
    return out


# ---------------------------------------------------------------------------
# Hashes, code version, staleness


def source_hashes(root: Path = REPO_ROOT) -> dict[str, str]:
    out = {}
    for rel in SOURCE_FILES:
        path = root / rel
        out[rel] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    return out


def source_sha256(hashes: Mapping[str, str]) -> str:
    return hashlib.sha256(json.dumps(dict(sorted(hashes.items())), sort_keys=True).encode()).hexdigest()


def git_head(root: Path = REPO_ROOT) -> dict[str, Any]:
    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True,
                                    timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no", "--", *SOURCE_FILES)
    return {"commit": commit, "sources_dirty": None if status is None else bool(status)}


def library_identity(library: Any) -> dict[str, Any]:
    """Hashes of a loaded library and of every declared plugin file."""

    plugins = []
    for entry in library.raw.get("plugins") or []:
        directory = (library.path.parent / entry["dir"]).resolve()
        plugins.append({"dir": entry["dir"], "sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                                        if (directory / name).is_file() else "missing"
                                                        for name in sorted(entry["sha256"])}})
    probs = library.top_level_probabilities()
    return {
        "sha256": library.sha256, "name": library.name, "round": library.round,
        "grammar_sha256": cp.grammar_sha256(library.grammar), "plugins": plugins, "plugin_ops": len(library.plugin_ops),
        "top_level": {"grammar": probs["grammar"],
                      "named": sum(probs[m] for m in library.named_programs),
                      "legacy": sum(probs[m] for m in library.legacy_macros)},
        "named_programs": len(library.named_programs), "legacy_macros": len(library.legacy_macros),
        "regimes": len(library.grammar.regimes), "small_p_targets": dict(library.small_p),
        "stream_b_library_prob": library.stream_b.get("library_prob"),
    }


def profile_status(profile: Mapping[str, Any], library_path: Path, *, round_number: int | None = None,
                   policy_sha256: str | None = None, root: Path = REPO_ROOT) -> list[str]:
    """Why a saved profile no longer describes the library as training would load it (empty when
    current): the library bytes, a declared plugin file, the rich cache its Stream C layer read
    (``rich_cache``: the cache's ``manifest.json`` changed, appeared, or disappeared), the
    profiler and sampler code, with ``round_number`` the tabular and multimodal presets the
    round resolves to, and with ``policy_sha256`` the update policy its targets were evaluated
    under."""

    reasons = []
    path = Path(library_path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != profile["library"]["sha256"]:
        reasons.append("library_sha256")
    for entry in profile["library"].get("plugins") or []:
        directory = (path.parent / entry["dir"]).resolve()
        for name, sha in entry["sha256"].items():
            file = directory / name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != sha:
                reasons.append(f"plugin:{entry['dir']}/{name}")
    if round_number is not None:
        if _preset_key(profile.get("preset")) != _preset_key(tabular_preset(round_number)):
            reasons.append("preset")
        if _preset_key(profile.get("multimodal_preset")) != _preset_key(multimodal_preset(round_number)):
            reasons.append("multimodal_preset")
    cache = (profile.get("stream_c") or {}).get("cache")
    if isinstance(cache, Mapping) and rich_manifest_sha256(cache.get("dir")) != cache.get("manifest_sha256"):
        reasons.append("rich_cache")
    if policy_sha256 is not None and (profile.get("policy") or {}).get("sha256") != policy_sha256:
        reasons.append("policy_sha256")
    if profile.get("code", {}).get("source_sha256") != source_sha256(source_hashes(root)):
        reasons.append("source_sha256")
    return reasons


def standard_settings(policy: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The settings a freeze audit accepts: the default draw counts and rows, the policy's event
    definitions and tolerances, the preset's context sizes, and one of the policy's seed sets
    (exploration or a confirmation set)."""

    sets = ["exploration"] + [f"confirmation:{k}" for k in range(1, len((policy.get("seeds") or {})
                                                                     .get("confirmation") or []) + 1)]
    return [_jsonable(asdict(ProfileSettings().with_policy(policy, seed_set=name))) for name in sets]


def settings_problems(settings: Mapping[str, Any], policy: Mapping[str, Any]) -> list[str]:
    """Settings keys that keep a profile from being a freeze audit (empty for standard settings)."""

    standard = standard_settings(policy)
    if any(dict(settings) == st for st in standard):
        return []
    seeds = ("seed", "mixture_seed", "realized_seed")
    ref = standard[0]
    out = [k for k in _settings_order(settings, ref) if k not in seeds and settings.get(k) != ref.get(k)]
    if not any(all(settings.get(k) == st.get(k) for k in seeds) for st in standard):
        out.append("seed_set")
    return out


def stream_c_required(profile: Mapping[str, Any]) -> bool:
    """Whether the profile's multimodal preset trains on Stream C (``rich_prob > 0``)."""

    return float((profile.get("multimodal_preset") or {}).get("rich_prob") or 0.0) > 0.0


def inapplicable_layers(profile: Mapping[str, Any]) -> tuple[str, ...]:
    """Layers the profile's training presets never draw, whose guardrails do not apply
    (``requires_layer``): ``stream_c`` unless :func:`stream_c_required`."""

    return () if stream_c_required(profile) else ("stream_c",)


def audit_problems(profile: Mapping[str, Any], policy: Mapping[str, Any] | None) -> list[str]:
    """Why a current profile is not a complete audit for a library freeze (empty when it is): a
    skipped or absent layer (the Stream C layer only when the multimodal preset trains on it,
    :func:`stream_c_required`; then also a cache other than the preset's), a tabular preset that
    is not the round's own (``definitive``), or settings other than :func:`standard_settings`
    (needs the update policy). Tokens only."""

    problems = []
    skipped = set(profile.get("skipped") or ())
    if skipped:
        problems.append("skipped:" + ",".join(sorted(skipped)))
    absent = [layer for layer in ("grammar", "mixture", "stream_b") if not profile.get(layer)]
    if profile.get("mixture") and not profile["mixture"].get("realized"):
        absent.append("realized")
    if profile.get("grammar") and not ((profile["grammar"].get("effective") or {}).get("n")):
        absent.append("effective")
    stream_c = profile.get("stream_c") or {}
    stream_c_note = None
    if stream_c_required(profile) and "stream_c" not in skipped:
        if not stream_c.get("episodes"):
            absent.append("stream_c")
            stream_c_note = f"stream_c_missing:{stream_c.get('missing_reason') or 'not_measured'}"
        elif (stream_c.get("cache") or {}).get("source") != "multimodal_preset":
            stream_c_note = "stream_c_cache_override"
    absent = [layer for layer in absent if layer not in skipped]
    if absent:
        problems.append("layers_missing:" + ",".join(absent))
    if stream_c_note:
        problems.append(stream_c_note)
    preset = profile.get("preset") or {}
    if preset.get("definitive") is not True:
        problems.append(f"preset_not_definitive:{preset.get('name')}")
    if policy is None:
        problems.append("no_update_policy")
    else:
        bad = settings_problems(profile.get("settings") or {}, policy)
        if bad:
            problems.append("settings:" + ",".join(bad))
    return problems


def comparison_problems(comparison: Mapping[str, Any], *, library_sha256: str, profile: Mapping[str, Any] | None,
                        policy: Mapping[str, Any] | None, policy_sha256: str | None,
                        root: Path = REPO_ROOT) -> list[str]:
    """Why a saved comparison cannot audit a library freeze, beyond its baseline (checked by the
    caller against the ledger): its schema, whether it includes the library and does not reject
    it, the update policy it was ranked under, its settings, layers, presets, and code against the
    library's profile and the current sources. Human-readable."""

    problems = []
    if comparison.get("schema") != COMPARISON_SCHEMA:
        problems.append(f"comparison schema is not {COMPARISON_SCHEMA}")
    labels = [c.get("label") for c in comparison.get("candidates") or [] if c.get("sha256") == library_sha256]
    if not labels:
        problems.append("comparison does not include this library")
    if policy_sha256 is None or comparison.get("policy_sha256") != policy_sha256:
        problems.append("comparison was not ranked under the current update policy")
    if comparison.get("skipped") != []:
        problems.append("comparison skipped layers")
    settings = comparison.get("settings")
    if not isinstance(settings, Mapping) or (policy is not None and settings_problems(settings, policy)):
        problems.append("comparison settings are not the update policy's standard settings")
    elif profile is not None and dict(settings) != profile.get("settings"):
        problems.append("comparison settings differ from the profile's")
    preset = comparison.get("preset") or {}
    if preset.get("definitive") is not True or (profile is not None and _preset_key(preset)
                                                != _preset_key(profile.get("preset"))):
        problems.append("comparison preset is not the profile's definitive preset")
    if profile is not None and _preset_key(comparison.get("multimodal_preset")) != _preset_key(
            profile.get("multimodal_preset")):
        problems.append("comparison multimodal preset differs from the profile's")
    if profile is not None and comparison.get("rich_cache_manifest_sha256") != _rich_cache_key(profile):
        problems.append("comparison rich cache differs from the profile's")
    if comparison.get("code_source_sha256") != source_sha256(source_hashes(root)):
        problems.append("comparison is stale (source_sha256)")
    ranking = comparison.get("ranking")
    if not isinstance(ranking, Mapping):
        problems.append("comparison has no update-rule ranking")
    else:
        for label in labels:
            why = (ranking.get("rejected") or {}).get(label)
            if why:
                problems.append(f"comparison rejects this library ({label}: {','.join(why)})")
    return problems


# ---------------------------------------------------------------------------
# Metrics, policy, comparison


def flat_metrics(profile: Mapping[str, Any]) -> dict[str, float | None]:
    """The scalar measures the update policy names (``grammar.ge4_inputs``, ``mixture.p_le_10``, ...)."""

    out: dict[str, float | None] = {}
    g = profile.get("grammar") or {}
    for name, entry in (g.get("headline") or {}).items():
        out[f"grammar.{name}"] = entry["share"]
    for stratum, block in (g.get("by_complexity") or {}).items():
        for name in STRATUM_MEASURES:
            if name in block:
                out[f"grammar.{stratum}.{name}"] = block[name]["share"]
    for name, entry in ((g.get("effective") or {}).get("headline") or {}).items():
        out[f"effective.{name}"] = entry["share"]
    for name, entry in (g.get("events") or {}).items():
        out[f"events.{name}"] = entry["share"]
    rep = g.get("repetition") or {}
    for kind in ("structure", "exact"):
        if kind in rep:
            out[f"repetition.{kind}_top10_share"] = rep[kind]["top10_share"]
            out[f"repetition.{kind}_collision"] = rep[kind]["collision"]
    if g.get("realized"):
        out["realized.overlap_rows_mean"] = (g["realized"].get("overlap_rows") or {}).get("mean")
    if g.get("structure"):
        out["cost.mean_nodes"] = g["structure"].get("nodes_mean")
    if g.get("mechanism"):
        with_if = g["mechanism"].get("if_inactive_any") or {}
        out["grammar.if_inactive_any"] = with_if.get("share")
    for name, value in ((profile.get("library") or {}).get("top_level") or {}).items():
        out[f"library.top_level.{name}"] = value
    mix = profile.get("mixture") or {}
    if mix.get("p"):
        out["mixture.p_le_5"] = mix["p"]["p_le_5"]["share"]
        out["mixture.p_le_10"] = mix["p"]["p_le_10"]["share"]
    for key, block in (mix.get("realized") or {}).items():
        tag = key.replace("n_ctx=", "n")
        for name in ("near_const_d", "zero_d", "substantial_crossover", "const_propensity"):
            out[f"realized.{tag}.{name}"] = block["all"][name]["share"]
    sb = profile.get("stream_b") or {}
    if sb.get("episodes"):
        out["stream_b.bound_rate"] = sb["bound"]["share"]
        out["stream_b.presence_reads"] = sb["presence_reads"]["share"]
        out["stream_b.training_library_share"] = sb.get("training_library_share")
    sc = profile.get("stream_c") or {}
    if sc.get("episodes"):
        out["stream_c.bound_rate"] = sc["bound"]["share"]
        out["stream_c.record_share"] = sc["kind"]["record"]["share"]
        out["stream_c.training_share"] = sc.get("training_share")
        for name, entry in ((sc.get("effective") or {}).get("headline") or {}).items():
            out[f"stream_c.effective.{name}"] = entry["share"]
    return out


#: Expected sign of a functional counterpart's change relative to its target's change.
FUNCTIONAL_DIRECTIONS = {"same": 1.0, "opposite": -1.0}


def load_policy(path: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    """The update policy and the SHA-256 of its bytes (``(None, None)`` without a file). Every
    target with a ``functional`` counterpart must give its ``direction`` (``same`` or
    ``opposite``) and a non-negative ``functional_slack`` when it has one; an ``optimizer``
    block must pass :func:`validate_optimizer`."""

    if path is None or not Path(path).is_file():
        return None, None
    raw = Path(path).read_bytes()
    policy = json.loads(raw.decode("utf-8"))
    if policy.get("schema_version") != POLICY_SCHEMA:
        raise ProfileError(f"{Path(path).name}: schema_version must be {POLICY_SCHEMA!r}")
    for key, spec in (policy.get("targets") or {}).items():
        _functional_direction(key, spec)
    if "optimizer" in policy:
        validate_optimizer(policy)
    return policy, hashlib.sha256(raw).hexdigest()


def _functional_direction(key: str, spec: Mapping[str, Any]) -> float | None:
    if not spec.get("functional"):
        return None
    direction = spec.get("direction")
    if direction not in FUNCTIONAL_DIRECTIONS:
        raise ProfileError(f"update policy target {key!r}: a functional counterpart needs direction "
                           f"'same' or 'opposite' (got {direction!r})")
    if float(spec.get("functional_slack", 0.0)) < 0:
        raise ProfileError(f"update policy target {key!r}: functional_slack must be non-negative")
    return FUNCTIONAL_DIRECTIONS[direction]


def _bounds(spec: Mapping[str, Any]) -> tuple[float, float]:
    if "band" in spec:
        return float(spec["band"][0]), float(spec["band"][1])
    return float(spec.get("min", -math.inf)), float(spec.get("max", math.inf))


def evaluate_targets(metrics: Mapping[str, float | None], policy: Mapping[str, Any] | None,
                     baseline: Mapping[str, float | None] | None = None, *,
                     inapplicable_layers: Iterable[str] = ()) -> dict[str, Any]:
    """Distances outside the policy's target bands (scaled by tolerance), the functional
    counterparts of moved targets, and the guardrails (including the top-level mass moved)
    against ``baseline`` (the previous frozen library's measures).

    A target that moves toward its band needs its functional counterpart to move in the expected
    direction: the policy's ``direction`` (``same`` or ``opposite``) times the sign of the
    target's change, so a two-sided band entered from above expects the counterpart to fall. The
    gain must be strictly positive when ``functional_slack`` is 0 and at least ``-slack``
    otherwise. ``missing`` lists every target, guardrail, top-level mass, or needed counterpart
    without a value (a skipped layer, an empty denominator, or a measure absent from the
    baseline); such a candidate is incomplete, its summed distance is None, and
    :func:`rank_candidates` rejects it. A guardrail whose ``requires_layer`` is in
    ``inapplicable_layers`` (a layer training does not draw, :func:`inapplicable_layers`) is
    recorded as not applicable and never counts as missing.
    """

    if not policy:
        return {"targets": [], "sum_scaled_distance": None, "change_from_baseline": None, "guardrails": [],
                "guardrails_ok": None, "functional": [], "functional_ok": None, "missing": [], "complete": None}
    targets, functional, missing = [], [], []
    total, change = 0.0, 0.0
    for key, spec in (policy.get("targets") or {}).items():
        value = metrics.get(key)
        lo, hi = _bounds(spec)
        tol = float(spec["tolerance"])
        dist = None if value is None else max(0.0, lo - value, value - hi) / tol
        if dist is None:
            missing.append(key)
        else:
            total += dist
        prev = None if baseline is None else baseline.get(key)
        if baseline is not None and prev is None:
            missing.append(f"baseline:{key}")
        if value is not None and prev is not None:
            change += abs(value - prev) / tol
        targets.append({"metric": key, "value": value, "baseline": prev, "low": None if math.isinf(lo) else lo,
                        "high": None if math.isinf(hi) else hi, "tolerance": tol, "scaled_distance": dist})
        counterpart = spec.get("functional")
        direction = _functional_direction(key, spec)
        if counterpart and value is not None and prev is not None and value != prev:
            prev_dist = max(0.0, lo - prev, prev - hi) / tol
            toward = dist < prev_dist
            c_value, c_prev = metrics.get(counterpart), baseline.get(counterpart) if baseline else None
            expected = direction * (1.0 if value > prev else -1.0)
            ok = gain = None
            if toward:
                if c_value is None or c_prev is None:
                    missing.append(f"functional:{counterpart}")
                else:
                    gain = expected * (c_value - c_prev)
                    slack = float(spec.get("functional_slack", 0.0))
                    ok = gain > 0.0 if slack == 0.0 else gain >= -slack
            functional.append({"metric": key, "counterpart": counterpart, "direction": spec["direction"],
                               "toward_band": toward, "expected_sign": int(expected), "gain": gain,
                               "value": c_value, "baseline": c_prev, "ok": ok})
    guards = []
    skip_layers = frozenset(inapplicable_layers)
    for key, spec in (policy.get("guardrails") or {}).items():
        value = metrics.get(key)
        prev = None if baseline is None else baseline.get(key)
        ok = None
        if spec.get("requires_layer") in skip_layers:
            guards.append({"metric": key, "value": value, "baseline": prev, "rule": dict(spec), "ok": None,
                           "not_applicable": True})
            continue
        if value is not None and prev is not None:
            ok = True
            if "max_abs_change" in spec:
                ok = ok and abs(value - prev) <= float(spec["max_abs_change"])
            if "max_decrease" in spec:
                ok = ok and prev - value <= float(spec["max_decrease"])
            if "max_increase" in spec:
                ok = ok and value - prev <= float(spec["max_increase"])
            if "max_ratio" in spec and prev > 0:
                ok = ok and value / prev <= float(spec["max_ratio"])
        elif baseline is not None:
            missing.append(f"guardrail:{key}")
        guards.append({"metric": key, "value": value, "baseline": prev, "rule": dict(spec), "ok": ok})
    cap = policy.get("max_top_level_mass_moved")
    if cap is not None:
        moved = top_level_mass_moved(metrics, baseline)
        if moved is None and baseline is not None:
            missing.append("guardrail:library.top_level_mass_moved")
        guards.append({"metric": "library.top_level_mass_moved", "value": moved, "baseline": 0.0 if moved is not None
                       else None, "rule": {"max": float(cap)},
                       "ok": None if moved is None else moved <= float(cap) + 1e-12})
    checked = [g["ok"] for g in guards if g["ok"] is not None]
    f_checked = [f["ok"] for f in functional if f["ok"] is not None]
    complete = not missing
    return {"targets": targets, "sum_scaled_distance": total if not any(t["value"] is None for t in targets) else None,
            "change_from_baseline": change if baseline is not None else None, "guardrails": guards,
            "guardrails_ok": all(checked) if checked else None, "functional": functional,
            "functional_ok": all(f_checked) if f_checked else None, "missing": missing, "complete": complete}


def top_level_mass_moved(metrics: Mapping[str, float | None],
                         baseline: Mapping[str, float | None] | None) -> float | None:
    """Total variation between the top-level branch groups (grammar, named, legacy) of two libraries."""

    if baseline is None:
        return None
    keys = sorted({k for k in (*metrics, *baseline) if k.startswith("library.top_level.")})
    if not keys or any(metrics.get(k) is None or baseline.get(k) is None for k in keys):
        return None
    return 0.5 * sum(abs(float(metrics[k]) - float(baseline[k])) for k in keys)


def rank_candidates(evaluations: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The update rule's order: candidates that are incomplete (a target, guardrail, or needed
    functional counterpart without a value) or fail a guardrail or a functional counterpart are
    rejected; the rest are ordered by summed scaled distance outside the target bands, then by
    the scaled change from the baseline."""

    rejected = {}
    for lab, ev in evaluations.items():
        why = [f"incomplete:{m}" for m in ev.get("missing") or ()]
        if not why and ev.get("sum_scaled_distance") is None:
            why.append("incomplete:sum_scaled_distance")
        why += [f"guardrail:{g['metric']}" for g in ev["guardrails"] if g["ok"] is False]
        why += [f"functional:{f['metric']}" for f in ev["functional"] if f["ok"] is False]
        if why:
            rejected[lab] = why
    kept = [lab for lab in evaluations if lab not in rejected]
    order = sorted(kept, key=lambda lab: (float(evaluations[lab]["sum_scaled_distance"]),
                                          evaluations[lab].get("change_from_baseline") or 0.0, lab))
    return {"order": order, "rejected": rejected}


#: Shares compared between libraries (profile path -> label).
COMPARED = (
    ("grammar", "headline", "zero_inputs"), ("grammar", "headline", "one_input"), ("grammar", "headline", "le1_each"),
    ("grammar", "headline", "ge4_inputs"), ("grammar", "headline", "treatment_ge2"),
    ("grammar", "headline", "outcome_ge2"), ("grammar", "headline", "effect_ge2"),
    ("grammar", "headline", "const_propensity"), ("grammar", "headline", "near_const_d"),
    ("grammar", "headline", "intended_null"), ("grammar", "headline", "zero_d"),
    ("grammar", "headline", "zero_among_crossover"), ("grammar", "headline", "substantial_crossover"),
    ("grammar", "headline", "bias_pos"), ("grammar", "headline", "bias_neg"),
    ("grammar", "headline", "same_bare_column"), ("grammar", "headline", "d_varies_effect_flat"),
    ("effective", "headline", "conf_ge2"), ("effective", "headline", "conf_ge4"), ("effective", "headline", "any_ge4"),
    ("effective", "headline", "d_ge1"), ("effective", "headline", "d_ge2"),
    ("effective", "headline", "rd_ge1"), ("effective", "headline", "read_inert_any"),
    ("mixture", "p", "p_le_5"), ("mixture", "p", "p_le_10"),
    ("stream_c", "", "bound"), ("stream_c", "effective", "t_ge1"), ("stream_c", "effective", "d_ge1"),
    ("stream_c", "effective", "conf_ge2"),
)


def _share_at(profile: Mapping[str, Any], path: tuple[str, str, str]) -> dict[str, Any] | None:
    top, mid, name = path
    if top == "effective":
        block = ((profile.get("grammar") or {}).get("effective") or {}).get("headline") or {}
    elif top == "grammar":
        block = (profile.get("grammar") or {}).get(mid) or {}
    elif top == "stream_c":
        block = profile.get("stream_c") or {}
        block = ((block.get("effective") or {}).get("headline") or {}) if mid == "effective" else block
    else:
        block = (profile.get(top) or {}).get(mid) or {}
    return block.get(name)


def _compared_label(path: tuple[str, str, str]) -> str:
    return ".".join(p for p in path if p) if path[0] == "stream_c" else f"{path[0]}.{path[2]}"


def _rich_cache_key(profile: Mapping[str, Any]) -> str | None:
    """The SHA-256 of the rich cache manifest a profile's Stream C layer read (None without one)."""

    return (((profile.get("stream_c") or {}).get("cache")) or {}).get("manifest_sha256")


def _settings_order(*settings: Mapping[str, Any]) -> list[str]:
    known = [f.name for f in fields(ProfileSettings)]
    extra = sorted({k for st in settings for k in st} - set(known))
    return known + extra


def _preset_key(preset: Mapping[str, Any] | None) -> tuple[Any, ...]:
    preset = preset or {}
    return preset.get("name"), preset.get("sha256")


def comparability_problem(a: Mapping[str, Any], b: Mapping[str, Any]) -> str | None:
    """Why two profiles cannot be compared (None when they can): different settings (draw counts,
    seeds, or measurement definitions), skipped layers, training presets (and so context sizes),
    multimodal presets, rich caches (Stream C), or profiler and sampler code."""

    sa, sb = a.get("settings") or {}, b.get("settings") or {}
    for key in _settings_order(sa, sb):
        if sa.get(key) != sb.get(key):
            return f"profiles differ in {key}; compare at equal draw counts, seeds, and definitions"
    if sorted(a.get("skipped") or ()) != sorted(b.get("skipped") or ()):
        return "profiles skip different layers; compare profiles of the same layers"
    pa, pb = a.get("preset") or {}, b.get("preset") or {}
    if _preset_key(pa) != _preset_key(pb) or pa.get("run") != pb.get("run"):
        return "profiles use different training presets; compare under one preset"
    if _preset_key(a.get("multimodal_preset")) != _preset_key(b.get("multimodal_preset")):
        return "profiles use different multimodal presets; compare under one preset"
    if _rich_cache_key(a) != _rich_cache_key(b):
        return "profiles use different rich caches (Stream C); compare on one cache"
    if (a.get("code") or {}).get("source_sha256") != (b.get("code") or {}).get("source_sha256"):
        return "profiles come from different profiler or sampler code (source_sha256); recompute with --fresh"
    return None


def compare(baseline: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
            policy: Mapping[str, Any] | None, *,
            event_goals: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Each candidate against the baseline: share differences with Newcombe intervals, target
    distances, and guardrails. Refuses profiles that :func:`comparability_problem` rejects; the
    shared settings, skipped layers, presets, and code hash are recorded. With ``event_goals`` (and
    a policy with an ``optimizer`` block) each candidate's and the baseline's
    :func:`objective_score` is added under ``objective``."""

    for cand in candidates:
        problem = comparability_problem(baseline, cand)
        if problem:
            raise ProfileError(problem)
    base_metrics = flat_metrics(baseline)
    evaluations = {c["label"]: evaluate_targets(flat_metrics(c), policy, base_metrics,
                                                inapplicable_layers=inapplicable_layers(c)) for c in candidates}
    rows = []
    for path in COMPARED:
        b = _share_at(baseline, path)
        row: dict[str, Any] = {"metric": _compared_label(path), "baseline": b, "candidates": {}}
        for cand in candidates:
            c = _share_at(cand, path)
            row["candidates"][cand["label"]] = {"value": c, "diff": newcombe(c, b) if (b and c) else None}
        rows.append(row)
    preset, mm = baseline.get("preset") or {}, baseline.get("multimodal_preset") or {}
    return {
        "schema": COMPARISON_SCHEMA, "baseline": {"label": baseline["label"], "sha256": baseline["library"]["sha256"]},
        "candidates": [{"label": c["label"], "sha256": c["library"]["sha256"], "preset": c["preset"]["name"],
                        "definitive": c["preset"]["definitive"]} for c in candidates],
        "settings": baseline.get("settings"), "skipped": sorted(baseline.get("skipped") or ()),
        "preset": {k: preset.get(k) for k in ("name", "kind", "definitive", "sha256")},
        "multimodal_preset": {k: mm.get(k) for k in ("name", "kind", "definitive", "sha256")},
        "rich_cache_manifest_sha256": _rich_cache_key(baseline),
        "code_source_sha256": (baseline.get("code") or {}).get("source_sha256"),
        "rows": rows,
        "policy": evaluations,
        "baseline_targets": evaluate_targets(base_metrics, policy, None),
        "ranking": rank_candidates(evaluations) if policy else None,
        **({"objective": {"baseline": objective_score(base_metrics, policy, event_goals),
                          "candidates": {c["label"]: objective_score(flat_metrics(c), policy, event_goals)
                                         for c in candidates}}}
           if event_goals is not None and policy and policy.get("optimizer") else {}),
    }


# ---------------------------------------------------------------------------
# The optimizer block of the update policy, share entries, and the common-goal objective

OPTIMIZER_VERSION = "oci_prior_optimizer_v1"
OBJECTIVE_VERSION = "common_goal_v1"
PROBE_SCHEMA = "oci_prior_probe_results_v1"
#: Kinds of grammar parameters the optimizer may scale (``optimizer.parameter_groups``).
PARAMETER_KINDS = ("weight", "beta", "probability", "scalar_probability", "regime_weight")
#: Probe metrics a policy may give tolerances for (``optimizer.probes.tolerances``).
PROBE_METRICS = ("cate_rmse", "ate_abs_error", "calibration_slope")
#: Feedback sources (``oci.rounds.report.SOURCES``) an event spec may name.
EVENT_SOURCES = ("tabular", "heldout")
VARIANT_TRANSFORMS = ("target_grid_step", "effect_sign")
REPLAY_SPLIT_KEYS = ("original_named", "exact_replay", "fresh_variants")
_OPTIMIZER_KEYS = {"version", "status", "note", "applies_from_round", "objective", "event_specs",
                   "target_parameter_groups", "parameter_groups", "bounds", "search", "confirmation", "probes"}
_OBJECTIVE_KEYS = {"version", "standing_weight", "event_weight", "min_gain", "practical_tie", "max_standing_increase",
                   "note"}
_EVENT_SPEC_KEYS = {"sources", "direction", "saturation", "tolerance", "functional", "functional_direction",
                    "parameter_groups", "note"}
#: The confirmation event rule: a Newcombe interval on the confirmation sets' pooled draws.
CONFIRMATION_EVENT_RULE = "pooled_newcombe_lower_bound_positive"
_SEARCH_KEYS = {"factors", "max_proposals_per_step", "shortlist", "joint_top", "screen", "note"}
_SCREEN_KEYS = {"grammar_draws", "effective_draws"}
_CONFIRMATION_KEYS = {"seed_sets", "event_rule", "note"}
_PROBES_KEYS = {"schema", "tolerances", "note"}
_REPLAY_OPTIMIZER_KEYS = ("split", "variant_transforms", "variants_per_program", "record_program_prob")
_METRIC_LAYERS = {
    "repetition": {f"{kind}_{name}" for kind in ("structure", "exact") for name in ("top10_share", "collision")},
    "library": {"top_level.grammar", "top_level.named", "top_level.legacy", "top_level_mass_moved"},
    "mixture": {"p_le_5", "p_le_10"},
    "stream_b": {"bound_rate", "presence_reads", "training_library_share"},
    "cost": {"mean_nodes"},
}


def known_metric(name: str) -> bool:
    """Whether ``name`` is a measure :func:`flat_metrics` can report (``grammar.ge4_inputs``,
    ``events.threshold``, ``realized.n80.zero_d``, ...); the optimizer block names no other."""

    if not isinstance(name, str) or "." not in name:
        return False
    layer, rest = name.split(".", 1)
    if layer == "grammar":
        if rest in HEADLINE or rest == "if_inactive_any":
            return True
        stratum, _, measure = rest.rpartition(".")
        return bool(stratum) and measure in STRATUM_MEASURES
    if layer == "effective":
        return rest in EFFECTIVE
    if layer == "events":
        return rest in EVENTS
    if layer == "realized":
        if rest == "overlap_rows_mean":
            return True
        size, _, measure = rest.partition(".")
        return size[:1] == "n" and size[1:].isdigit() and measure in ("near_const_d", "zero_d",
                                                                        "substantial_crossover", "const_propensity")
    if layer == "stream_c":
        if rest in ("bound_rate", "record_share", "training_share"):
            return True
        return rest.startswith("effective.") and rest[len("effective."):] in EFFECTIVE
    return rest in _METRIC_LAYERS.get(layer, set())


def _fail(where: str, message: str) -> None:
    raise ProfileError(f"update policy optimizer{where}: {message}")


def _known_keys(block: Any, allowed: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(block, Mapping):
        _fail(where, "must be an object")
    unknown = sorted(set(block) - allowed)
    if unknown:
        _fail(where, f"unknown key(s) {unknown}")
    return block


def _number(value: Any, where: str, *, lo: float | None = None, hi: float | None = None, lo_open: bool = False,
            integer: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail(where, f"must be a finite number (got {value!r})")
    if integer and int(value) != value:
        _fail(where, f"must be an integer (got {value!r})")
    if lo is not None and (value < lo or (lo_open and value == lo)):
        _fail(where, f"must be {'>' if lo_open else '>='} {lo:g} (got {value!r})")
    if hi is not None and value > hi:
        _fail(where, f"must be <= {hi:g} (got {value!r})")
    return float(value)


def tag_event_map(policy: Mapping[str, Any]) -> dict[str, str | None]:
    """The policy's ``tag_events`` (tag -> measured event metric, or None when no event is measured
    on grammar draws), without its ``notes``. Raises :class:`ProfileError` for a value that is
    neither a string nor null."""

    out: dict[str, str | None] = {}
    for tag, metric in (policy.get("tag_events") or {}).items():
        if tag == "notes":
            continue
        if metric is not None and not isinstance(metric, str):
            raise ProfileError(f"update policy tag_events.{tag}: expected a metric name or null")
        out[str(tag)] = metric
    return out


def parse_parameter_path(path: Any) -> tuple[str | None, list[str]]:
    """``(regime, keys)`` of a grammar parameter path: ``base.roles.confounder.a`` is ``(None,
    ["roles", "confounder", "a"])`` and ``regimes.medium.expressions.leaf_prior.a`` is
    ``("medium", ["expressions", "leaf_prior", "a"])``; ``regimes.NAME.weight`` addresses a regime's
    weight. Raises :class:`ProfileError` for any other form."""

    if not isinstance(path, str) or not path:
        raise ProfileError(f"parameter path {path!r}: expected a dotted string")
    parts = path.split(".")
    if any(not p for p in parts):
        raise ProfileError(f"parameter path {path!r}: empty component")
    if parts[0] == "base" and len(parts) >= 2:
        return None, parts[1:]
    if parts[0] == "regimes" and len(parts) >= 3:
        return parts[1], parts[2:]
    raise ProfileError(f"parameter path {path!r}: must start with 'base.' or 'regimes.NAME.'")


def validate_optimizer(policy: Mapping[str, Any]) -> None:
    """Check the update policy's ``optimizer`` block (``oci_prior_optimizer_v1``) and the replay
    fields it uses: no unknown keys, metrics :func:`known_metric` knows, an event spec for every
    measured ``tag_events`` event and none for anything else, parameter paths with one kind each,
    positive bounds and factors, confirmation seed sets, and a replay split that sums to one.
    Raises :class:`ProfileError`."""

    opt = _known_keys(policy.get("optimizer"), _OPTIMIZER_KEYS, "")
    if opt.get("version") != OPTIMIZER_VERSION:
        _fail(".version", f"must be {OPTIMIZER_VERSION!r}")
    _number(opt.get("applies_from_round"), ".applies_from_round", lo=2, integer=True)
    obj = _known_keys(opt.get("objective"), _OBJECTIVE_KEYS, ".objective")
    if obj.get("version") != OBJECTIVE_VERSION:
        _fail(".objective.version", f"must be {OBJECTIVE_VERSION!r}")
    for key in ("standing_weight", "event_weight"):
        _number(obj.get(key), f".objective.{key}", lo=0.0, lo_open=True)
    for key in ("min_gain", "practical_tie", "max_standing_increase"):
        _number(obj.get(key), f".objective.{key}", lo=0.0)
    groups = opt.get("parameter_groups")
    if not isinstance(groups, Mapping) or not groups:
        _fail(".parameter_groups", "must map group names to parameter lists")
    kinds: dict[str, str] = {}
    holds: dict[str, list[str]] = {}
    for name, entries in groups.items():
        where = f".parameter_groups.{name}"
        if not isinstance(entries, list) or not entries:
            _fail(where, "must be a non-empty list")
        for i, entry in enumerate(entries):
            entry = _known_keys(entry, {"path", "kind", "hold_fixed"}, f"{where}[{i}]")
            path, kind = entry.get("path"), entry.get("kind")
            hold = entry.get("hold_fixed")
            if hold is not None:
                if kind != "probability":
                    _fail(f"{where}[{i}].hold_fixed", "applies only to a probability-vector entry")
                if not isinstance(hold, list) or not hold or not all(isinstance(h, str) and h for h in hold) \
                        or len(set(hold)) != len(hold):
                    _fail(f"{where}[{i}].hold_fixed", "must list distinct sibling keys of the vector")
                if isinstance(path, str) and path.rsplit(".", 1)[-1] in hold:
                    _fail(f"{where}[{i}].hold_fixed", "cannot hold the parameter's own entry")
            if holds.setdefault(str(path), sorted(hold or [])) != sorted(hold or []):
                _fail(f"{where}[{i}]", f"{path} is listed with different hold_fixed entries")
            if kind not in PARAMETER_KINDS:
                _fail(f"{where}[{i}].kind", f"must be one of {PARAMETER_KINDS}")
            try:
                regime, keys = parse_parameter_path(path)
            except ProfileError as exc:
                _fail(f"{where}[{i}]", str(exc))
            if kind == "regime_weight" and (regime is None or keys != ["weight"]):
                _fail(f"{where}[{i}]", "a regime_weight path is regimes.NAME.weight")
            if kind != "regime_weight" and keys == ["weight"] and regime is not None:
                _fail(f"{where}[{i}]", "regimes.NAME.weight needs kind regime_weight")
            if kind == "beta" and keys[-1] not in ("a", "b"):
                _fail(f"{where}[{i}]", "a beta parameter path ends in .a or .b (max stays fixed)")
            if kinds.setdefault(path, kind) != kind:
                _fail(f"{where}[{i}]", f"{path} is listed with kinds {kinds[path]!r} and {kind!r}")
    tag_events = {v for v in tag_event_map(policy).values() if v is not None}
    specs = opt.get("event_specs")
    if not isinstance(specs, Mapping):
        _fail(".event_specs", "must be an object")
    missing = sorted(tag_events - set(specs))
    if missing:
        _fail(".event_specs", f"no spec for the measured tag event(s) {missing}")
    for metric, spec in specs.items():
        where = f".event_specs.{metric}"
        if metric not in tag_events or not known_metric(metric):
            _fail(where, "is not a measured tag_events metric")
        spec = _known_keys(spec, _EVENT_SPEC_KEYS, where)
        sources = spec.get("sources")
        if not isinstance(sources, list) or not sources or set(sources) - set(EVENT_SOURCES) \
                or len(set(sources)) != len(sources):
            _fail(f"{where}.sources", f"must list distinct sources from {EVENT_SOURCES}")
        if spec.get("direction") not in ("increase", "decrease"):
            _fail(f"{where}.direction", "must be 'increase' or 'decrease'")
        _number(spec.get("saturation"), f"{where}.saturation", lo=0.0, hi=1.0)
        _number(spec.get("tolerance"), f"{where}.tolerance", lo=0.0, lo_open=True)
        if "functional" in spec:
            if not known_metric(spec["functional"]):
                _fail(f"{where}.functional", f"unknown metric {spec['functional']!r}")
            if spec.get("functional_direction") not in FUNCTIONAL_DIRECTIONS:
                _fail(f"{where}.functional_direction", "a functional counterpart needs 'same' or 'opposite'")
        elif "functional_direction" in spec:
            _fail(f"{where}.functional_direction", "given without a functional counterpart")
        if not isinstance(spec.get("parameter_groups"), list):
            _fail(f"{where}.parameter_groups", "must be a list (empty when no parameter applies)")
        for group in spec["parameter_groups"]:
            if group not in groups:
                _fail(f"{where}.parameter_groups", f"unknown group {group!r}")
    tpg = opt.get("target_parameter_groups")
    if not isinstance(tpg, Mapping):
        _fail(".target_parameter_groups", "must be an object")
    for metric, names in tpg.items():
        if not known_metric(metric):
            _fail(f".target_parameter_groups.{metric}", "unknown metric")
        if not isinstance(names, list) or any(n not in groups for n in names):
            _fail(f".target_parameter_groups.{metric}", "must list known parameter groups")
    bounds = _known_keys(opt.get("bounds"), {"min_factor", "max_factor", "note"}, ".bounds")
    lo = _number(bounds.get("min_factor"), ".bounds.min_factor", lo=0.0, hi=1.0, lo_open=True)
    hi = _number(bounds.get("max_factor"), ".bounds.max_factor", lo=1.0)
    search = _known_keys(opt.get("search"), _SEARCH_KEYS, ".search")
    factors = search.get("factors")
    if not isinstance(factors, list) or not factors:
        _fail(".search.factors", "must be a non-empty list")
    for f in factors:
        _number(f, ".search.factors", lo=lo, hi=hi)
        if f == 1.0:
            _fail(".search.factors", "a factor of 1 is no proposal")
    if len(set(factors)) != len(factors):
        _fail(".search.factors", "factors repeat")
    _number(search.get("max_proposals_per_step"), ".search.max_proposals_per_step", lo=1, integer=True)
    _number(search.get("shortlist"), ".search.shortlist", lo=1, integer=True)
    _number(search.get("joint_top"), ".search.joint_top", lo=2, integer=True)
    screen = _known_keys(search.get("screen"), _SCREEN_KEYS, ".search.screen")
    _number(screen.get("grammar_draws"), ".search.screen.grammar_draws", lo=1, integer=True)
    _number(screen.get("effective_draws"), ".search.screen.effective_draws", lo=0, integer=True)
    conf = _known_keys(opt.get("confirmation"), _CONFIRMATION_KEYS, ".confirmation")
    if conf.get("seed_sets") != "all":
        _fail(".confirmation.seed_sets", "must be 'all' (every confirmation set of the policy's seeds)")
    if conf.get("event_rule") != CONFIRMATION_EVENT_RULE:
        _fail(".confirmation.event_rule", f"must be {CONFIRMATION_EVENT_RULE!r}")
    if not (policy.get("seeds") or {}).get("confirmation"):
        _fail(".confirmation", "the policy lists no confirmation seed sets")
    names = ["exploration"] + [f"confirmation:{k}" for k in range(1, len(policy["seeds"]["confirmation"]) + 1)]
    try:
        seed_sets = [policy_seeds(policy, name) for name in names]
    except (ProfileError, TypeError, ValueError, KeyError) as exc:
        _fail(" seeds", f"malformed seed set ({exc})")
    for key in ("seed", "mixture_seed", "realized_seed"):
        values = [st[key] for st in seed_sets if key in st]
        if len(set(values)) != len(values):
            _fail(f" seeds.*.{key}", "the exploration and confirmation seed sets must be pairwise distinct")
    probes = _known_keys(opt.get("probes"), _PROBES_KEYS, ".probes")
    if probes.get("schema") != PROBE_SCHEMA:
        _fail(".probes.schema", f"must be {PROBE_SCHEMA!r}")
    tolerances = probes.get("tolerances")
    if tolerances is not None:
        if not isinstance(tolerances, Mapping) or not tolerances:
            _fail(".probes.tolerances", "must be null or map probe metrics to {min, max}")
        for metric, rule in tolerances.items():
            if metric not in PROBE_METRICS:
                _fail(f".probes.tolerances.{metric}", f"unknown probe metric; use {PROBE_METRICS}")
            rule = _known_keys(rule, {"min", "max"}, f".probes.tolerances.{metric}")
            if not rule:
                _fail(f".probes.tolerances.{metric}", "needs min or max")
            for key, value in rule.items():
                _number(value, f".probes.tolerances.{metric}.{key}")
            if "min" in rule and "max" in rule and float(rule["min"]) > float(rule["max"]):
                _fail(f".probes.tolerances.{metric}", "min exceeds max")
    replay = policy.get("replay")
    if not isinstance(replay, Mapping):
        _fail("", "the policy needs a replay block")
    for key in _REPLAY_OPTIMIZER_KEYS:
        if key not in replay:
            _fail("", f"replay.{key} is required")
    if _number(replay.get("total_mass"), " replay.total_mass", lo=0.0, hi=1.0) >= 1.0:
        _fail(" replay.total_mass", "must be below 1 (the grammar and legacy weights stay)")
    split = replay["split"]
    if not isinstance(split, Mapping) or sorted(split) != sorted(REPLAY_SPLIT_KEYS):
        _fail(" replay.split", f"must give exactly {REPLAY_SPLIT_KEYS}")
    for key, value in split.items():
        _number(value, f" replay.split.{key}", lo=0.0, hi=1.0)
    if abs(sum(float(v) for v in split.values()) - 1.0) > 1e-9:
        _fail(" replay.split", "must sum to 1")
    transforms = replay["variant_transforms"]
    if not isinstance(transforms, list) or set(transforms) - set(VARIANT_TRANSFORMS) \
            or len(set(transforms)) != len(transforms):
        _fail(" replay.variant_transforms", f"must list distinct transforms from {VARIANT_TRANSFORMS}")
    _number(replay["variants_per_program"], " replay.variants_per_program", lo=0, hi=len(transforms), integer=True)
    cap = (policy.get("record_specs") or {}).get("record_program_prob_max")
    _number(replay["record_program_prob"], " replay.record_program_prob", lo=0.0,
            hi=1.0 if cap is None else float(cap))


def flat_entries(profile: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The share entries (``k``, ``n``, ``share``, ``ci``) behind the proportions of
    :func:`flat_metrics`, for intervals on differences (conditional events keep their own
    denominators)."""

    out: dict[str, Any] = {}
    g = profile.get("grammar") or {}
    for name, entry in (g.get("headline") or {}).items():
        out[f"grammar.{name}"] = entry
    for stratum, block in (g.get("by_complexity") or {}).items():
        for name in STRATUM_MEASURES:
            if name in block:
                out[f"grammar.{stratum}.{name}"] = block[name]
    for name, entry in ((g.get("effective") or {}).get("headline") or {}).items():
        out[f"effective.{name}"] = entry
    for name, entry in (g.get("events") or {}).items():
        out[f"events.{name}"] = entry
    mix = profile.get("mixture") or {}
    if mix.get("p"):
        out["mixture.p_le_5"] = mix["p"]["p_le_5"]
        out["mixture.p_le_10"] = mix["p"]["p_le_10"]
    sb = profile.get("stream_b") or {}
    if sb.get("episodes"):
        out["stream_b.bound_rate"] = sb["bound"]
    sc = profile.get("stream_c") or {}
    if sc.get("episodes"):
        out["stream_c.bound_rate"] = sc["bound"]
    return {k: v for k, v in out.items() if isinstance(v, Mapping) and "n" in v}


def objective_score(metrics: Mapping[str, float | None], policy: Mapping[str, Any],
                    event_goals: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The optimizer's common-goal objective (``common_goal_v1``): the standing score (the summed
    distance outside the policy's target bands scaled by each tolerance, as
    :func:`evaluate_targets`) times ``standing_weight`` plus, for each selected event
    (``event_goals``: metric -> ``{"goal", "direction", "tolerance"}``), its remaining shortfall from
    the common goal divided by its tolerance (floored at zero) times ``event_weight``. A target
    that is also a selected event counts once, as the event. ``total`` is None when a measure is
    missing."""

    weights = policy["optimizer"]["objective"]
    goals = dict(event_goals or {})
    standing, missing = 0.0, []
    terms: dict[str, float] = {}
    for key, spec in (policy.get("targets") or {}).items():
        if key in goals:
            continue
        value = metrics.get(key)
        if value is None:
            missing.append(key)
            continue
        lo, hi = _bounds(spec)
        dist = max(0.0, lo - value, value - hi) / float(spec["tolerance"])
        terms[key] = dist
        standing += dist
    events: dict[str, float] = {}
    for metric, goal in sorted(goals.items()):
        value = metrics.get(metric)
        if value is None:
            missing.append(metric)
            continue
        short = (float(goal["goal"]) - value) if goal["direction"] == "increase" else (value - float(goal["goal"]))
        events[metric] = max(0.0, short) / float(goal["tolerance"])
    total = None if missing else (float(weights["standing_weight"]) * standing
                                  + float(weights["event_weight"]) * sum(events.values()))
    return {"version": OBJECTIVE_VERSION, "standing": standing, "standing_terms": terms, "events": events,
            "total": total, "missing": missing}


def supported_change(candidate: Mapping[str, Any] | None, control: Mapping[str, Any] | None,
                     direction: str) -> dict[str, Any]:
    """Whether a share moved in ``direction`` against the control: the Newcombe 95% interval of
    the difference excludes zero on that side (independent draws: identical seeds do not pair
    programs once the grammar's branches differ)."""

    diff = newcombe(candidate, control) if candidate and control else None
    if diff is None:
        return {"diff": None, "ci": None, "supported": False}
    lo, hi = diff["ci"]
    ok = lo > 0.0 if direction == "increase" else hi < 0.0
    return {"diff": diff["diff"], "ci": diff["ci"], "supported": bool(ok)}


# ---------------------------------------------------------------------------
# One library, end to end


def profile_library(library_path: str | Path, *, round_number: int, label: str, settings: ProfileSettings,
                    p_buckets: Sequence[Sequence[Any]], preset: Mapping[str, Any] | None = None,
                    mm_preset: Mapping[str, Any] | None = None, policy: Mapping[str, Any] | None = None,
                    policy_sha256: str | None = None, skip: Iterable[str] = (), jobs: int = 1,
                    rich_cache_dir: str | Path | None = None, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Profile one library file as training loads it (only its declared plugins registered).
    ``rich_cache_dir`` overrides the multimodal preset's rich cache for the Stream C layer."""

    from oci.tabular_pfn.program_prior import LibraryError, load_library

    skip = set(skip)
    unknown = sorted(skip - set(LAYERS))
    if unknown:
        raise ProfileError(f"unknown layer(s) {unknown}; choose from {LAYERS}")
    t0 = time.perf_counter()
    path = Path(library_path).resolve()
    try:
        library = load_library(path, use_cache=False)
    except LibraryError as exc:
        raise ProfileError(f"the training prior rejects {path.name}: {exc}") from None
    from causal_programs.unified import UnifiedPrior

    if isinstance(library, UnifiedPrior):
        from . import unified
        return unified.profile(library, label, settings, library.round, policy_sha256, skip=skip,
                               rich_cache_dir=rich_cache_dir, jobs=jobs)
    preset = dict(preset or tabular_preset(round_number))
    mm_preset = dict(mm_preset or multimodal_preset(round_number))
    s = settings if "effective" not in skip else replace(settings, effective_draws=0, stream_c_effective_episodes=0)
    hashes = source_hashes(root)
    profile: dict[str, Any] = {
        "schema": PROFILE_SCHEMA, "label": label, "round": int(round_number),
        "library": {"path": str(path), **library_identity(library)},
        "preset": preset, "multimodal_preset": mm_preset,
        "policy": {"sha256": policy_sha256} if policy_sha256 else None,
        "code": {**git_head(root), "source_sha256": source_sha256(hashes), "sources": hashes},
        "settings": _jsonable(asdict(s)), "skipped": sorted(skip),
    }
    runtime: dict[str, float] = {}
    t = time.perf_counter()
    profile["grammar"] = profile_grammar(library.grammar, s, p_buckets)
    runtime["grammar"] = time.perf_counter() - t
    t = time.perf_counter()
    profile["named"] = profile_named(library, s)
    runtime["named"] = time.perf_counter() - t
    if "mixture" not in skip:
        t = time.perf_counter()
        profile["mixture"] = profile_mixture(str(path), preset, s, p_buckets, jobs=jobs,
                                             realized="realized" not in skip)
        runtime["mixture"] = time.perf_counter() - t
    if "stream_b" not in skip:
        t = time.perf_counter()
        prob, source = stream_b_library_prob(mm_preset, library)
        profile["stream_b"] = profile_stream_b(str(path), mm_preset, s, library_prob=prob, jobs=jobs)
        profile["stream_b"]["library_prob_source"] = source
        profile["stream_b"]["library_file_prob"] = library.stream_b.get("library_prob")
        runtime["stream_b"] = time.perf_counter() - t
    if "stream_c" not in skip:
        t = time.perf_counter()
        cache_dir, cache_source = stream_c_cache_dir(mm_preset, rich_cache_dir, root)
        profile["stream_c"] = profile_stream_c(str(path), library, mm_preset, s, cache_dir=cache_dir,
                                               cache_source=cache_source, jobs=jobs)
        runtime["stream_c"] = time.perf_counter() - t
    runtime["total"] = time.perf_counter() - t0
    profile["runtime_s"] = runtime
    profile["metrics"] = flat_metrics(profile)
    profile["targets"] = evaluate_targets(profile["metrics"], policy, None,
                                          inapplicable_layers=inapplicable_layers(profile))
    return _jsonable(profile)


# ---------------------------------------------------------------------------
# Markdown and console


def _fmt(entry: Mapping[str, Any] | None) -> str:
    if not entry or entry.get("share") is None:
        return "-"
    lo, hi = entry["ci"]
    return f"{100 * entry['share']:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.2f}"


def profile_markdown(profile: Mapping[str, Any]) -> str:
    """Short Markdown summary of one profile (aggregates only; still designer material)."""

    lib, preset, g = profile["library"], profile["preset"], profile["grammar"]
    settings = profile["settings"]
    status = "definitive" if preset["definitive"] else "NOT definitive"
    lines = [f"# Library profile: {profile['label']} (round {profile['round']})", "",
             (f"- Library SHA-256 `{lib['sha256']}`, grammar `{lib['grammar_sha256'][:16]}`, "
              f"{len(lib['plugins'])} plugin directories"),
             f"- Preset `{preset['name']}` ({preset['kind']}; {status}), SHA-256 `{str(preset['sha256'])[:16]}`",
             (f"- Code `{profile['code'].get('commit')}` (sources dirty: {profile['code'].get('sources_dirty')}), "
              f"source SHA-256 `{profile['code']['source_sha256'][:16]}`"),
             (f"- Seeds: grammar {g['seed']}, mixture {settings['mixture_seed']}, realized "
              f"{settings['realized_seed']} (step {settings['realized_seed_step']}); "
              f"runtime {profile['runtime_s']['total']:.0f} s"), "",
             f"## Grammar draws (n = {g['n']}, {g['rows']} rows; % with Wilson 95% intervals)", "",
             "| Measure | All |" + "".join(f" {k} |" for k in g["by_complexity"]),
             "|---|---:|" + "---:|" * len(g["by_complexity"])]
    for name in HEADLINE:
        cells = "".join(f" {_fmt(block.get(name))} |" for block in g["by_complexity"].values())
        lines.append(f"| {name} | {_fmt(g['headline'][name])} |{cells}")
    p_measures = ("one_input", "ge4_inputs", "near_const_d", "zero_d", "substantial_crossover")
    lines += ["", "By P before padding:", "", "| P | n |" + "".join(f" {m} |" for m in p_measures),
              "|---|---:|" + "---:|" * len(p_measures)]
    for stratum, block in g["by_p"].items():
        lines.append(f"| {stratum} | {block['n']} |" + "".join(f" {_fmt(block.get(m))} |" for m in p_measures))
    lines += ["", "Intended effect regime by realized risk difference (counts):", "",
              "| Regime | " + " | ".join(D_CLASSES) + " |", "|---|" + "---:|" * len(D_CLASSES)]
    for regime, row in g["crosstab"]["effect_regime_by_d_class"].items():
        lines.append(f"| {regime} | " + " | ".join(str(row.get(c, 0)) for c in D_CLASSES) + " |")
    lines += ["", "Effect status by realized risk difference (counts):", "",
              "| Status | " + " | ".join(D_CLASSES) + " |", "|---|" + "---:|" * len(D_CLASSES)]
    for status, row in g["crosstab"]["effect_status_by_d_class"].items():
        lines.append(f"| {status} | " + " | ".join(str(row.get(c, 0)) for c in D_CLASSES) + " |")
    eff = g["effective"]
    lines += ["", (f"## Effective inputs (n = {eff['n']}; tolerances: propensity {settings['tol_propensity']}, "
                   f"control risk {settings['tol_control_risk']}, effect score {settings['tol_score']} and risk "
                   f"difference through the effect equation {settings['tol_effect']})"), "",
              ("`d_*` count effect inputs (the effect score and the risk difference through the effect equation "
               "move); `rd_*` count inputs that move the total risk difference, including baseline-risk "
               "curvature under a nonlinear link."), "", "| Measure | % |", "|---|---:|"]
    lines += [f"| {k} | {_fmt(v)} |" for k, v in eff["headline"].items()]
    lines += [f"| fewer effective than read: {k} | {_fmt(v)} |" for k, v in eff["fewer_effective_than_read"].items()]
    mech = g["mechanism"]
    lines += ["", (f"Branch use: {_fmt(mech['if_any'])} with an if; {_fmt(mech['if_inactive_any'])} of those with "
                   f"an inactive branch; replay mismatches {mech['replay_mismatches']}."), ""]
    rep = g["repetition"]
    lines += [f"## Repetition (n = {rep['n']})", "",
              (f"- Structures: {rep['structure']['distinct']} distinct, top-ten share "
               f"{_pct(rep['structure']['top10_share'])}%, collision {_pct(rep['structure']['collision'])}%"),
              (f"- Exact hashes: {rep['exact']['distinct']} distinct, top-ten share "
               f"{_pct(rep['exact']['top10_share'])}%, collision {_pct(rep['exact']['collision'])}%"), "",
              "| Count | Structure (renamed consistently across the three equations) |", "|---:|---|"]
    lines += [f"| {row['count']} | `{row['key'].replace('|', chr(92) + '|')}` |" for row in rep["structure"]["top"]]
    lines.append("")
    mix = profile.get("mixture")
    if mix:
        p = mix["p"]
        lines += [f"## Training mixture (P: n = {p['n']}, {p['rows']} rows)", "",
                  f"- P <= 5: {_fmt(p['p_le_5'])}; P <= 10: {_fmt(p['p_le_10'])} (targets {lib['small_p_targets']})",
                  ""]
        lines += ["| Source | Share | P <= 5 | P <= 10 | padded |", "|---|---:|---:|---:|---:|"]
        for src, r in p["by_source"].items():
            lines.append(f"| {src} | {_fmt(r['share'])} | {_fmt(r['p_le_5'])} | {_fmt(r['p_le_10'])} | "
                         f"{_fmt(r.get('padded'))} |")
        lines.append("")
        if mix.get("realized"):
            if any(block.get("by_outcome") for block in mix["realized"].values()):
                lines += ["Within-study treatment effect variation across complete simulated studies.", "",
                          "| Context | Outcome | Unit | Studies | Exact zero | Median effect SD |",
                          "|---|---|---|---:|---:|---:|"]
                for key, block in mix["realized"].items():
                    for outcome, row in block.get("by_outcome", {}).items():
                        lines.append(f"| {key} | {outcome} | {row['unit']} | {row['n']} | {row['exact_zero']} | "
                                     f"{_num(row['ite_sd']['p50'])} |")
                hazard_rows = [
                    (key, effect, stats) for key, block in mix["realized"].items()
                    for effect, stats in block.get("by_outcome", {}).get("rmst", {}).get("by_hazard_effect", {}).items()
                ]
                if hazard_rows:
                    lines += ["", "These labels describe the simulated event process. A common hazard ratio "
                              "applies across patients. A constant hazard ratio holds over time. The PFN predicts "
                              "days gained directly, which can vary even when both hold.", "",
                              "| Context | Hazard ratio (HR) | Studies | Median within-study RMST effect SD (days) |",
                              "|---|---|---:|---:|"]
                    for key, effect, stats in hazard_rows:
                        lines.append(f"| {key} | {effect} | {stats['n']} | {_num(stats['ite_sd']['p50'])} |")
                if any(b.get("replayed_binary") for b in mix["realized"].values()):
                    lines += ["", "The risk-difference checks reuse the same study seeds. For converted outcomes "
                              "they replay the binary source law. Counts in the endpoint table above reflect the "
                              "training mixture.", ""]
                else:
                    lines += ["", "The risk-difference summaries use the binary studies.", ""]
            lines += ["| Context | Source | n | near-constant D | zero D | substantial crossover | B > thr | B < -thr |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"]
            for key, block in mix["realized"].items():
                for src, r in [("all", block["all"]), *block["by_source"].items()]:
                    lines.append(f"| {key} | {src} | {r['n']} | {_fmt(r['near_const_d'])} | {_fmt(r['zero_d'])} | "
                                 f"{_fmt(r['substantial_crossover'])} | {_fmt(r['bias_pos'])} | {_fmt(r['bias_neg'])} |")
            lines += ["", "By family (legacy families and program sources, each its own denominator):", "",
                      "| Context | Family | n | near-constant D | zero D | substantial crossover |",
                      "|---|---|---:|---:|---:|---:|"]
            for key, block in mix["realized"].items():
                for fam, r in block["by_family"].items():
                    lines.append(f"| {key} | {fam} | {r['n']} | {_fmt(r['near_const_d'])} | {_fmt(r['zero_d'])} | "
                                 f"{_fmt(r['substantial_crossover'])} |")
            lines += ["", "By P after padding:", "",
                      "| Context | P | n | near-constant D | zero D | substantial crossover |",
                      "|---|---|---:|---:|---:|---:|"]
            for key, block in mix["realized"].items():
                for stratum, r in block["by_p"].items():
                    lines.append(f"| {key} | {stratum} | {r['n']} | {_fmt(r['near_const_d'])} | {_fmt(r['zero_d'])} | "
                                 f"{_fmt(r['substantial_crossover'])} |")
            lines.append("")
    sb = profile.get("stream_b")
    if sb:
        by_union = ", ".join(f"{k}: {_fmt(v)}" for k, v in sb["draw_bound_by_union"].items())
        lines += [f"## Stream B (episodes = {sb['episodes']}, every episode drawing from the library)", "",
                  "This check measures library binding and binary source mechanisms before outcome conversion.", "",
                  f"- Episodes with structured covariates {_fmt(sb.get('extra_tabular'))}",
                  (f"- Bound {_fmt(sb['bound'])}; fallback {_fmt(sb['fallback'])}; draws {sb['draws']}, bound per "
                   f"draw {_fmt(sb['draw_bound'])}"),
                  f"- Bound per draw by distinct inputs: {by_union}",
                  (f"- Presence reads among bound {_fmt(sb['presence_reads'])}; distinct programs "
                   f"{sb['distinct_programs']} of {sb['bound']['k']}; training share "
                   f"{_pct(sb.get('training_library_share'))}%"), ""]
    lines += _stream_c_markdown(profile.get("stream_c"))
    tg = profile.get("targets") or {}
    if tg.get("targets"):
        lines += ["## Policy targets", "", "| Metric | Value | Band | Scaled distance |", "|---|---:|---|---:|"]
        for row in tg["targets"]:
            dist = "-" if row["scaled_distance"] is None else f"{row['scaled_distance']:.2f}"
            lines.append(f"| {row['metric']} | {_pct(row['value'])} | [{_pct(row['low'])}, {_pct(row['high'])}] | "
                         f"{dist} |")
        lines += ["", f"Sum of scaled distances: {_num(tg['sum_scaled_distance'])}"
                  + (f" (incomplete: {', '.join(tg['missing'])})" if tg.get("missing") else ""), ""]
    return "\n".join(lines).rstrip() + "\n"


def _stream_c_markdown(sc: Mapping[str, Any] | None) -> list[str]:
    """The Stream C section of a profile's Markdown (nothing for profiles without the layer)."""

    if not sc:
        return []
    cache = sc.get("cache") or {}
    where = (f"rich cache `{str(cache.get('manifest_sha256'))[:16]}` ({cache.get('source')}), split "
             f"`{cache.get('split')}`")
    if not sc.get("episodes"):
        return [f"## Stream C: not measured ({sc.get('missing_reason', 'no episodes')})", "",
                f"- {where}; training probability {_pct(sc.get('rich_prob'))}%", ""]
    lines = [(f"## Stream C (episodes = {sc['episodes']} on {sc['split_patients']} patients in "
              f"{sc['split_cohorts']} cohorts, {where})"), "",
             "This check measures library binding and binary source mechanisms before outcome conversion.", "",
             (f"- Bound {_fmt(sc['bound'])} (skipped {_fmt(sc['skipped'])}); attempts {sc['attempts']}; "
              f"failures {sc['failures'] or '-'}"),
             (f"- Record-program path {_fmt(sc['record_path'])} of episodes (record_program_prob "
              f"{sc['record_program_prob']}, {sc['record_programs']} record programs), bound there "
              f"{_fmt(sc['bound_by_path']['record'])}"
              + (f" (no record program could read the episode, so a tabular program bound, in "
                 f"{_fmt(sc['record_fallback'])})" if sc.get("record_fallback") else "")
              + f"; tabular path bound {_fmt(sc['bound_by_path']['tabular'])}"),
             ("- Bound by kind: " + ", ".join(f"{k} {_fmt(v)}" for k, v in sc["kind"].items())
              + "; by source: " + ", ".join(f"{k} {_fmt(v)}" for k, v in sc["source"].items())),
             ("- Scope: " + ", ".join(f"{k} {_fmt(v)} (bound {_fmt(sc['bound_by_scope'][k])})"
                                      for k, v in sc["scope"].items())
              + f"; one cohort {_fmt(sc['one_cohort'])}"),
             (f"- Reads per bound program p50 {_num((sc.get('reads') or {}).get('p50'))}, mean "
              f"{_num((sc.get('reads') or {}).get('mean'))}; bindable columns p50 "
              f"{_num((sc.get('bindable_columns') or {}).get('p50'))}; distinct programs {sc['distinct_programs']} "
              f"of {sc['bound']['k']} (collision {_pct(sc['program_collision'])}%, structures "
              f"{_pct(sc['structure_collision'])}%)"),
             (f"- Training share {_pct(sc.get('training_share'))}% (rich_prob {_pct(sc.get('rich_prob'))}% times the "
              f"bound share)")]
    lines.append(f"- Notes thinned {_fmt(sc.get('thinned'))}, partial chart capture {_fmt(sc.get('captured'))}")
    rb = sc.get("realized_bound") or {}
    if rb.get("n"):
        lines.append(f"- Realized (bound): near-constant D {_fmt(rb['near_const_d'])}, zero D {_fmt(rb['zero_d'])}, "
                     f"substantial crossover {_fmt(rb['substantial_crossover'])}, B > thr {_fmt(rb['bias_pos'])}, "
                     f"B < -thr {_fmt(rb['bias_neg'])}")
    eff = sc.get("effective") or {}
    lines += ["", (f"Effective inputs on bound Stream C draws (n = {eff.get('n', 0)}; replay mismatches "
                   f"{eff.get('replay_mismatches', 0)}, episode mismatches {eff.get('episode_mismatches', 0)}):"), "",
              "| Measure | All |" + "".join(f" {k} |" for k in STREAM_C_KINDS),
              "|---|---:|" + "---:|" * len(STREAM_C_KINDS)]
    for name in STREAM_C_EFFECTIVE_BY_KIND:
        cells = "".join(f" {_fmt(((eff.get('by_kind') or {}).get(k) or {}).get(name))} |" for k in STREAM_C_KINDS)
        lines.append(f"| {name} | {_fmt((eff.get('headline') or {}).get(name))} |{cells}")
    lines.append("")
    return lines


def comparison_markdown(result: Mapping[str, Any]) -> str:
    labels = [c["label"] for c in result["candidates"]]
    lines = [f"# Library comparison against {result['baseline']['label']}", "",
             f"Baseline SHA-256 `{result['baseline']['sha256'][:16]}`; candidates: "
             + ", ".join(f"{c['label']} `{c['sha256'][:16]}` ({'definitive' if c['definitive'] else 'NOT definitive'} "
                         f"preset `{c['preset']}`)" for c in result["candidates"]), "",
             "Shares in %, differences in percentage points with Newcombe 95% intervals.", "",
             "| Measure | Baseline |" + "".join(f" {lab} | Δ {lab} |" for lab in labels),
             "|---|---:|" + "---:|---:|" * len(labels)]
    for row in result["rows"]:
        cells = ""
        for lab in labels:
            c = row["candidates"][lab]
            d = c["diff"]
            cells += f" {_fmt(c['value'])} | " + ("-" if d is None else
                                                f"{100 * d['diff']:+.2f} [{100 * d['ci'][0]:+.2f}, {100 * d['ci'][1]:+.2f}]") + " |"
        lines.append(f"| {row['metric']} | {_fmt(row['baseline'])} |{cells}")
    lines.append("")
    for lab in labels:
        ev = result["policy"][lab]
        if not ev["targets"]:
            continue
        lines += [f"## {lab}: targets and guardrails", "", "| Metric | Value | Band | Scaled distance |",
                  "|---|---:|---|---:|"]
        for row in ev["targets"]:
            dist = "-" if row["scaled_distance"] is None else f"{row['scaled_distance']:.2f}"
            lines.append(f"| {row['metric']} | {_pct(row['value'])} | [{_pct(row['low'])}, {_pct(row['high'])}] | {dist} |")
        lines += ["", (f"Sum of scaled distances: {_num(ev['sum_scaled_distance'])}; scaled change from the "
                       f"baseline: {_num(ev['change_from_baseline'])}"
                       + (f"; incomplete: {', '.join(ev['missing'])}" if ev.get("missing") else "")), "",
                  "| Guardrail | Value | Baseline | Rule | OK |", "|---|---:|---:|---|---|"]
        for gr in ev["guardrails"]:
            rule = ", ".join(f"{k} {v}" for k, v in gr["rule"].items() if k not in ("note", "requires_layer"))
            ok = "not applicable" if gr.get("not_applicable") else gr["ok"]
            lines.append(f"| {gr['metric']} | {_num(gr['value'])} | {_num(gr['baseline'])} | {rule} | {ok} |")
        if ev["functional"]:
            lines += ["", ("| Moved target | Functional counterpart | Direction | Toward band | Expected sign | "
                           "Value | Baseline | OK |"), "|---|---|---|---|---:|---:|---:|---|"]
            for f in ev["functional"]:
                lines.append(f"| {f['metric']} | {f['counterpart']} | {f['direction']} | {f['toward_band']} | "
                             f"{f['expected_sign']:+d} | {_num(f['value'])} | {_num(f['baseline'])} | {f['ok']} |")
        lines.append("")
    ranking = result.get("ranking")
    if ranking:
        lines += ["## Update-rule order", "", "Kept, best first: " + (", ".join(ranking["order"]) or "none"), ""]
        lines += [f"- Rejected {lab}: {', '.join(why)}" for lab, why in ranking["rejected"].items()]
        lines += ["", ("The order is the policy's arithmetic only; differences inside their intervals, infeasible "
                       "targets, and the confirmation seeds decide whether the baseline is kept.")]
    return "\n".join(lines).rstrip() + "\n"


CONSOLE_GROUPS = (
    ("inputs", ("zero_inputs", "one_input", "le1_each", "ge4_inputs", "treatment_ge2", "outcome_ge2", "effect_ge2",
                "declared_ge5_read_le1")),
    ("realized", ("const_propensity", "near_const_d", "intended_null", "zero_d", "zero_among_crossover",
                  "substantial_crossover", "d_varies_effect_flat")),
    ("bias", ("bias_pos", "bias_neg", "same_bare_column")),
)


def console_lines(profile: Mapping[str, Any]) -> list[str]:
    """Aggregates, hashes, and settings only (no structures, names, or program contents)."""

    lib, preset, g = profile["library"], profile["preset"], profile["grammar"]
    code = profile["code"]
    status = "yes" if preset["definitive"] else f"NO ({preset['kind']})"
    out = [(f"library profile label={profile['label']} round={profile['round']} sha256={lib['sha256']} "
            f"grammar_sha256={lib['grammar_sha256'][:16]} plugin_dirs={len(lib['plugins'])} "
            f"preset={preset['name']} definitive={status} "
            f"commit={str(code.get('commit'))[:12]} sources_dirty={code.get('sources_dirty')} "
            f"source_sha256={code['source_sha256'][:16]}")]
    for name, keys in CONSOLE_GROUPS:
        out.append(f"grammar {name} n={g['n']} seed={g['seed']} rows={g['rows']} "
                   + " ".join(f"{k}={_share_txt(g['headline'][k])}" for k in keys))
    eff = g["effective"]
    out.append(f"effective n={eff['n']} " + " ".join(f"{k}={_share_txt(v)}" for k, v in eff["headline"].items()))
    mech = g["mechanism"]
    out.append(f"branches if_any={_share_txt(mech['if_any'])} if_inactive_any={_share_txt(mech['if_inactive_any'])} "
               f"replay_mismatches={mech['replay_mismatches']}")
    rep = g["repetition"]
    out.append(f"repetition n={rep['n']} structure_distinct={rep['structure']['distinct']} "
               f"structure_top10={_num(rep['structure']['top10_share'])} "
               f"structure_collision={_num(rep['structure']['collision'])} exact_distinct={rep['exact']['distinct']} "
               f"exact_top10={_num(rep['exact']['top10_share'])} exact_collision={_num(rep['exact']['collision'])}")
    mix = profile.get("mixture")
    if mix:
        p = mix["p"]
        out.append(f"mixture p n={p['n']} seed={p['seed']} rows={p['rows']} p_le_5={_share_txt(p['p_le_5'])} "
                   f"p_le_10={_share_txt(p['p_le_10'])} replication_mismatches={p['replication_mismatches']}")
        for key, block in (mix.get("realized") or {}).items():
            a = block["all"]
            for outcome, row in block.get("by_outcome", {}).items():
                out.append(f"mixture {key} outcome={outcome} n={row['n']} unit={row['unit']} "
                           f"exact_zero={row['exact_zero']} median_ite_sd={_num(row['ite_sd']['p50'])}")
            out.append(f"mixture realized {key} n={a['n']} near_const_d={_share_txt(a['near_const_d'])} "
                       f"zero_d={_share_txt(a['zero_d'])} substantial_crossover={_share_txt(a['substantial_crossover'])} "
                       f"const_propensity={_share_txt(a['const_propensity'])} bias_pos={_share_txt(a['bias_pos'])} "
                       f"bias_neg={_share_txt(a['bias_neg'])} program_draws={block['programs']['n']} "
                       f"replication_mismatches={block['replication_mismatches']}")
    sb = profile.get("stream_b")
    if sb:
        out.append(f"stream_b episodes={sb['episodes']} scope=binary_source_mechanisms "
                   f"extra_tabular={_share_txt(sb.get('extra_tabular'))} bound={_share_txt(sb['bound'])} "
                   f"fallback={_share_txt(sb['fallback'])} draws={sb['draws']} draw_bound={_share_txt(sb['draw_bound'])} "
                   f"first_draw_union_mean={_num(sb['first_draw_union_mean'])} "
                   f"bound_draw_union_mean={_num(sb['bound_draw_union_mean'])} "
                   f"presence_reads={_share_txt(sb['presence_reads'])} distinct_programs={sb['distinct_programs']} "
                   f"training_library_share={_num(sb.get('training_library_share'))} "
                   f"design_bank={sb['design_bank']} paraphrase_bank={sb['paraphrase_bank']}")
    out += _stream_c_console(profile.get("stream_c"))
    tg = profile.get("targets") or {}
    if tg.get("targets"):
        out.append("targets sum_scaled_distance=" + _num(tg["sum_scaled_distance"]) + " "
                   + " ".join(f"{r['metric']}={_num(r['value'])}:{_num(r['scaled_distance'])}" for r in tg["targets"]))
    out.append("runtime_s " + " ".join(f"{k}={v:.1f}" for k, v in profile["runtime_s"].items()))
    return out


def _stream_c_console(sc: Mapping[str, Any] | None) -> list[str]:
    """Stream C console lines: aggregates, the cache hash and source only."""

    if not sc:
        return []
    cache = sc.get("cache") or {}
    head = (f"stream_c cache_sha256={str(cache.get('manifest_sha256') or '-')[:16]} source={cache.get('source')} "
            f"split={cache.get('split')} rich_prob={_num(sc.get('rich_prob'))} scope=binary_source_mechanisms")
    if not sc.get("episodes"):
        return [f"{head} status=missing reason={sc.get('missing_reason', 'no_episodes')}"]
    eff = sc.get("effective") or {}
    by_kind = eff.get("by_kind") or {}
    return [
        (f"{head} episodes={sc['episodes']} bound={_share_txt(sc['bound'])} "
         f"attempts_bound_mean={_num((sc.get('attempts_bound') or {}).get('mean'))} "
         f"record_path={_share_txt(sc['record_path'])} record_program_prob={_num(sc['record_program_prob'])} "
         f"thinned={_share_txt(sc.get('thinned'))} captured={_share_txt(sc.get('captured'))} "
         f"kind_record={_share_txt(sc['kind']['record'])} source_named={_share_txt(sc['source']['named'])} "
         + " ".join(f"scope_{k}={_share_txt(v)}" for k, v in sc["scope"].items())
         + f" reads_p50={_num((sc.get('reads') or {}).get('p50'))} distinct_programs={sc['distinct_programs']} "
         f"program_collision={_num(sc['program_collision'])} structure_collision={_num(sc['structure_collision'])} "
         f"training_share={_num(sc.get('training_share'))}"),
        (f"stream_c effective n={eff.get('n', 0)} "
         + " ".join(f"{k}={_share_txt((eff.get('headline') or {}).get(k))}" for k in STREAM_C_EFFECTIVE_BY_KIND)
         + " " + " ".join(f"{kind}_n={(by_kind.get(kind) or {}).get('n', 0)}" for kind in STREAM_C_KINDS)
         + f" replay_mismatches={eff.get('replay_mismatches', 0)} "
         f"episode_mismatches={eff.get('episode_mismatches', 0)}"),
    ]


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.4f}"


def _share_txt(entry: Mapping[str, Any] | None) -> str:
    if not entry or entry.get("share") is None:
        return "-"
    lo, hi = entry["ci"]
    return f"{entry['share']:.4f}[{lo:.4f},{hi:.4f}]"


def comparison_console(result: Mapping[str, Any]) -> list[str]:
    out = []
    for cand in result["candidates"]:
        ev = result["policy"][cand["label"]]
        guards = [g for g in ev["guardrails"] if g["ok"] is False]
        out.append(f"compare {cand['label']} vs {result['baseline']['label']} definitive="
                   f"{'yes' if cand['definitive'] else 'NO'} sum_scaled_distance={_num(ev['sum_scaled_distance'])} "
                   f"change_from_baseline={_num(ev['change_from_baseline'])} guardrails_ok={ev['guardrails_ok']} "
                   f"functional_ok={ev['functional_ok']} complete={ev.get('complete')} failed="
                   + (",".join(g["metric"] for g in guards) or "-")
                   + " missing=" + (",".join(ev.get("missing") or ()) or "-"))
    ranking = result.get("ranking")
    if ranking:
        out.append("compare order=" + (",".join(ranking["order"]) or "-") + " rejected="
                   + (",".join(sorted(ranking["rejected"])) or "-"))
    return out


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _clean(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become None (``allow_nan=False``)."""

    if isinstance(value, Mapping):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_profile(profile: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    json_path = out_dir / f"{profile['label']}.json"
    md_path = out_dir / f"{profile['label']}.md"
    write_json(json_path, _clean(profile))
    write_text(md_path, profile_markdown(profile))
    return json_path, md_path


__all__ = [
    "COMPARISON_SCHEMA",
    "CONFIRMATION_EVENT_RULE",
    "FROZEN_OPS",
    "LAYERS",
    "POLICY_PATH",
    "POLICY_SCHEMA",
    "PROFILE_DIR",
    "PROFILE_SCHEMA",
    "STATELESS_OPS",
    "FUNCTIONAL_DIRECTIONS",
    "RMS_KEYS",
    "FrozenEvaluator",
    "ProfileError",
    "ProfileSettings",
    "RecordingSampler",
    "audit_problems",
    "collision_rate",
    "comparability_problem",
    "compare",
    "comparison_markdown",
    "comparison_problems",
    "console_lines",
    "draw_record",
    "effect_status",
    "evaluate_targets",
    "flat_metrics",
    "inapplicable_layers",
    "load_policy",
    "mechanism_sensitivity",
    "newcombe",
    "policy_seeds",
    "profile_grammar",
    "profile_library",
    "profile_markdown",
    "profile_mixture",
    "profile_status",
    "profile_stream_b",
    "profile_stream_c",
    "program_structure",
    "rank_candidates",
    "realized_behavior",
    "record_mechanism",
    "record_mechanism_sensitivity",
    "repetition",
    "replay_mechanism",
    "rich_manifest_sha256",
    "sample_program_with_regime",
    "sample_with_regime",
    "save_profile",
    "settings_problems",
    "share",
    "source_hashes",
    "standard_settings",
    "stream_b_episode",
    "stream_b_library_prob",
    "stream_b_summary",
    "stream_c_cache_dir",
    "stream_c_episode",
    "stream_c_required",
    "stream_c_sizes",
    "stream_c_summary",
    "structure_key",
    "tabular_preset",
    "top_level_mass_moved",
    "wilson",
    "EVENT_SOURCES",
    "OBJECTIVE_VERSION",
    "OPTIMIZER_VERSION",
    "PARAMETER_KINDS",
    "PROBE_METRICS",
    "PROBE_SCHEMA",
    "REPLAY_SPLIT_KEYS",
    "VARIANT_TRANSFORMS",
    "flat_entries",
    "known_metric",
    "objective_score",
    "parse_parameter_path",
    "supported_change",
    "tag_event_map",
    "validate_optimizer",
]
