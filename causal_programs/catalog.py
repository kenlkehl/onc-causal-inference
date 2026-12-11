"""Self-contained language reference: ``python -m causal_programs catalog [--json]``.

The catalog documents the operators, column types, missingness mechanisms, the program
schema and semantics, the canonical form, the validation rules, and a worked example.
It describes the language only and never reads or prints a grammar.
"""

from __future__ import annotations

import json
from typing import Any

from .expr import OPS, STRUCTURAL_DOCS
from .schema import (
    CELLS,
    COLUMN_TYPES,
    CONST_PARAM,
    FACTOR_PARAMS,
    LEVEL_PARAM,
    LINKS,
    MAX_COLUMNS,
    MAX_DEPTH,
    MAX_NODES,
    MISSING_PARAMS,
    NAME_PATTERN,
    PROGRAM_SCHEMA,
    PROPENSITY_CLIP,
    QUANTILE_PARAM,
    RD_CLIP,
    RD_MAX_EFFECT_SIZE,
    ROLE_CODES,
    SLOT_ELIGIBLE_ROLES,
    TARGET_PARAMS,
    WEIGHT_PARAM,
)

#: The worked example (also ``causal_programs/examples/one_confounder_one_modifier.json``).
EXAMPLE_PROGRAM: dict[str, Any] = {
    "schema": PROGRAM_SCHEMA,
    "kind": "tabular",
    "cell": "primary",
    "columns": [
        {"name": "ecog", "type": "ordinal", "role": "confounder", "levels": 4,
         "missing": {"mechanism": "mcar", "rate": 0.1}},
        {"name": "egfr_mutation", "type": "binary", "role": "modifier", "prevalence": 0.2},
    ],
    "factors": {"factors": 0},
    "treatment": {"op": "hinge_neg", "q": 0.5, "arg": {"op": "col", "name": "ecog"}},
    "outcome": {"op": "col", "name": "ecog"},
    "effect": {"op": "col", "name": "egfr_mutation"},
    "link": "logit",
    "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": "benefit", "effect_size": 0.5,
                "hte_ratio": 0.5, "treat_strength": 1.0, "outcome_strength": 1.0},
    "meta": {"tag": "example_one_confounder_one_modifier", "author": "causal_programs",
             "notes": ("Patients with better ECOG (lower) are treated more often and have lower risk; "
                       "treatment lowers risk, more so with an EGFR mutation.")},
}

EXAMPLE_EXPLANATION = [
    ("ecog: ordinal 0..3 (level j has probability proportional to 0.6^j), 10% missing completely at "
     "random; read by treatment and outcome, so it confounds."),
    "egfr_mutation: binary with prevalence 0.2; read only by the effect slot, so it modifies the effect.",
    ("treatment = hinge_neg(ecog, q=0.5): propensity rises as ECOG falls below its median; "
     "e = clip(expit(1.0 * s_T + alpha), 0.03, 0.97) with mean(e) = 0.4."),
    "outcome = ecog: lp0 = 1.0 * s_Y + beta with mean(expit(lp0)) = 0.3.",
    ("effect = egfr_mutation under benefit: tau = -0.5 * (1 + 0.5 * s_E) on the log-odds scale, "
     "more negative (larger benefit) for mutation carriers."),
    ("Output X has 2 columns (ecog with NaN where missing, egfr_mutation); roles are confounder (3) "
     "and modifier (4)."),
]

OVERVIEW = [
    ("A causal program is a JSON object describing a distribution over datasets with a binary "
     "treatment T, a binary adverse-event outcome Y, and covariates."),
    ("kind 'tabular' programs declare their own columns (types, roles, correlation, missingness); "
     "kind 'record' programs read documented columns of existing patient records."),
    ("Three expressions define the mechanism: treatment (propensity), outcome (control-arm risk), and "
     "effect (treatment-effect heterogeneity). A link, an effect regime, and targets fix the scale."),
    "Each simulation draws new latent values, loadings, and noise, so one program yields many datasets.",
]

PROGRAM_KEYS = {
    "schema": f'"{PROGRAM_SCHEMA}" (required)',
    "kind": '"tabular" or "record" (required)',
    "cell": (f"one of {list(CELLS)} (required). primary: identified (no latent columns, propensity "
             f"clipped to {list(PROPENSITY_CLIP)}); secondary_latent: latent (unmeasured) columns allowed; "
             "secondary_positivity: latent columns allowed and propensity not clipped"),
    "columns": "tabular only: list of column specs (see column_types)",
    "factors": 'tabular only, optional: {"factors": r, "loading_scale": s}; default {"factors": 0}',
    "requires": ('record only: list of documented record column names, or {"name": NAME, "heavy_tailed": true} '
                 "for columns read on the log1p scale"),
    "treatment": "expression (required)",
    "outcome": "expression (required)",
    "effect": "expression (required; ignored and stored as const 0 under the null regime)",
    "link": f"one of {list(LINKS)} (required)",
    "targets": "object (required): treat_rate, control_risk, regime, and the parameters in targets",
    "meta": 'optional free-form object, e.g. {"tag", "author", "notes"}; not part of the canonical form',
}

ROLE_DOCS = {
    "confounder": "may be read by treatment and outcome",
    "dual": "may be read by treatment, outcome, and effect",
    "modifier": "may be read by effect",
    "prognostic": "may be read by outcome",
    "instrument": "may be read by treatment",
    "noise": "never read by the mechanism",
    "latent": "secondary cells only: generated but not output in X; may be read by every slot; no missingness",
}

FACTOR_DOC = [
    ("Latent normals: with r factors and loading scale s, z_j = (F L_j + E_j) / sqrt(1 + |L_j|^2), where "
     "F ~ N(0,1)^(n x r), loadings L ~ N(0, s^2)^(r x B) drawn per dataset, E ~ N(0,1)^(n x B); every z_j "
     "is marginally N(0,1). Column types turn z_j into values."),
]

MISSING_DOCS = {
    "none": '{"mechanism": "none"} (default): always observed',
    "mcar": '{"mechanism": "mcar", "rate": q}: each row missing with probability q',
    "mar": ('{"mechanism": "mar", "rate": q, "driver": NAME, "strength": k}: P(missing) = expit(b + k * d), '
            "d = robustly scaled complete value of another observed column; b calibrated so the mean is q"),
    "mnar": '{"mechanism": "mnar", "rate": q, "strength": k}: as mar with the column\'s own complete value',
}
MISSING_NOTES = [
    "X holds NaN where missing and M = 1 there; a categorical column's indicators are missing together.",
    ("The mechanism reads the observed value (missing -> observed median) and, through "
     '{"op": "missing", "name": NAME}, the 0/1 missingness indicator, so T and Y depend only on observed '
     "data and primary cells stay identified."),
]

SCALING = [
    ("col leaves: missing values -> median of observed values; count and zero_inflated_count columns, "
     "heavy_tailed columns, and heavy-tailed requires entries -> sign(x) * log1p(|x|); winsorize at the "
     "5th and 95th percentiles of observed values (skipped when they coincide); standardize to mean 0, SD 1."),
    ("Every operator (unary, binary, wsum) standardizes each argument (mean 0, SD 1 over the sample; a "
     "constant becomes 0) before applying its function. if uses its then/else branches unstandardized."),
    ("Quantile parameters (q, q_lo, q_hi, condition q) are quantiles of the argument's empirical "
     "distribution in the sample (Q_v(q), linearly interpolated between order statistics), so programs "
     "are scale-free."),
    "Each slot's final value s_T, s_Y, s_E is standardized (a constant slot gives 0).",
]

MECHANISM = [
    ("propensity: e = clip(expit(a * s_T + alpha), 0.03, 0.97); no clip in secondary_positivity; "
     "a = treat_strength; alpha solves mean(e) = treat_rate."),
    ("control risk: lp0 = b * s_Y + beta, p0 = inv_link(lp0); for rd, p0 = clip(expit(lp0), 0.01, 0.99); "
     "b = outcome_strength; beta solves mean(p0) = control_risk."),
    "effect: tau = effect_size * (delta0 + delta1 * s_E) on the link scale (a probability difference for rd).",
    "treated risk: p1 = inv_link(lp0 + tau); for rd, p1 = clip(p0 + tau, 0.01, 0.99).",
    "true_ite = p1 - p0; T ~ Bernoulli(e); Y ~ Bernoulli(p1 if T else p0).",
]

LINK_DOCS = {
    "logit": "inv_link(x) = 1 / (1 + exp(-x)); tau is a log odds ratio",
    "cloglog": "inv_link(x) = 1 - exp(-exp(x)); tau is a log hazard ratio",
    "probit": "inv_link(x) = Phi(x)",
    "rd": (f"p0 uses logit; tau is a risk difference (effect_size at most {RD_MAX_EFFECT_SIZE:g}); "
           f"probabilities clipped to {list(RD_CLIP)}"),
}

REGIME_DOCS = {
    "benefit": "(delta0, delta1) = (-1, -hte_ratio): treatment lowers risk on average (Y is adverse)",
    "harm": "(delta0, delta1) = (+1, +hte_ratio): treatment raises risk on average",
    "crossover": "(delta0, delta1) = (0, 1): mean link-scale effect 0, sign changes across patients",
    "null": "(delta0, delta1) = (0, 0): tau = 0 exactly, true_ite = 0; the effect slot is ignored",
}

TARGET_NOTES = [
    "treat_rate, control_risk, regime are required.",
    "effect_size is required for benefit and harm, and for crossover unless the effect slot is a bare const.",
    ("treat_strength, outcome_strength, hte_ratio default to their defaults; hte_ratio applies to "
     "benefit and harm only."),
    ("Parameters that cannot affect the data are dropped by the canonical form (treat_strength when "
     "the treatment slot is a bare const, outcome_strength likewise, effect_size and hte_ratio when unused)."),
]

OUTPUT = [
    ("tabular simulate(program, n, seed) returns X (n, P) float32 with NaN where missing, M (n, P) "
     "missing mask, t, y, true_propensity, true_y0, true_y1, true_ite (float32), roles (P,) int64, meta."),
    ("A categorical column with k levels becomes k - 1 indicator columns NAME=1..NAME=k-1 (level 0 is "
     "the reference). Columns are randomly permuted; meta.column_names gives their order."),
    (f"roles are structural, with codes {ROLE_CODES}: read by effect and treatment -> dual; by effect "
     "(and maybe outcome) -> modifier; by treatment and outcome -> confounder; by outcome only -> "
     "prognostic; by treatment only -> instrument; unread -> noise. A slot whose value is constant reads nothing."),
    ("record simulate_on_records(program, records, seed) returns t, y (int8), true_propensity, true_y0, "
     "true_y1, true_ite (float64), and meta, with intercepts calibrated on those records."),
]

CANONICAL = [
    ("Defaults are filled, floats are rounded to their quantization step, unused targets are dropped, "
     "non-branch consts store 0, a null regime's effect slot becomes const 0, requires is sorted, and "
     "meta is dropped."),
    ("Tabular columns are stably sorted by declared role (confounder, dual, modifier, prognostic, "
     "instrument, noise, latent) and renamed x1..xP with all references rewritten, so names do not matter."),
    "program_sha256 is the SHA-256 of the canonical JSON (sorted keys, compact separators).",
    ("Novelty is scored by the exact description length (bits) of the canonical program under a fixed "
     "grammar; programs using values off its grids or constructs it does not generate are out of support."),
]

VALIDATION_RULES = [
    (f'schema is "{PROGRAM_SCHEMA}"; no unknown keys anywhere (top level, columns, missing, factors, '
     "targets, expression nodes)."),
    (f"kind tabular: columns is a non-empty list (at most {MAX_COLUMNS}) with unique names matching "
     f"{NAME_PATTERN.pattern} and at least one non-latent column; no requires."),
    "kind record: requires lists unique names (or {name, heavy_tailed}); no columns or factors.",
    "latent columns appear only in secondary cells and have no missingness.",
    "Every parameter is a number within its range and on its quantization step (ints integral).",
    "Every col and missing leaf names a declared column (tabular) or a requires entry (record).",
    ("Tabular slots read only eligible declared roles: "
     + ", ".join(f"{slot} {'/'.join(roles)}" for slot, roles in SLOT_ELIGIBLE_ROLES.items())
     + "; latent (secondary cells) any slot; noise never."),
    "col on a categorical column needs level in 0..levels-1; level is not allowed on other tabular columns.",
    "mar needs driver = another non-latent column; mcar and mnar take no driver; none takes no other keys.",
    ("Unary ops have arg; binary ops have args of length 2; wsum has at least one term with nonzero w; "
     "and/or have at least two conditions; band needs q_lo < q_hi."),
    (f"Expression depth at most {MAX_DEPTH} (root 0; children, if branches, and condition arguments one "
     f"deeper than their parent; and/or add no depth); at most {MAX_NODES} expression and condition "
     "nodes per program."),
    (f"targets: treat_rate, control_risk, regime required; effect_size as described; rd effect_size at most "
     f"{RD_MAX_EFFECT_SIZE:g}."),
    ("Primary-cell record programs read only observed columns: requires must be a subset of the columns "
     "the caller declares observed."),
    "meta must be JSON-serializable.",
]


def catalog() -> dict[str, Any]:
    """The language reference as a JSON-serializable dict."""
    return {
        "language": PROGRAM_SCHEMA,
        "overview": OVERVIEW,
        "program_keys": PROGRAM_KEYS,
        "column_spec": ('{"name": NAME, "type": TYPE, "role": ROLE, <type params>, "heavy_tailed": bool '
                        '(optional), "missing": {...} (optional)}'),
        "column_types": [
            {"name": t.name, "description": t.description, "generation": t.generation,
             "params": [p.describe() for p in t.params],
             "expression_scale": "log1p" if t.log1p else ("log1p when heavy_tailed" if t.heavy_eligible
                                                          else "as is")}
            for t in COLUMN_TYPES.values()
        ],
        "roles": ROLE_DOCS,
        "factors": {"doc": FACTOR_DOC, "params": [p.describe() for p in FACTOR_PARAMS.values()]},
        "missingness": {"mechanisms": MISSING_DOCS, "params": [p.describe() for p in MISSING_PARAMS.values()],
                        "notes": MISSING_NOTES},
        "expressions": {
            "scaling_and_standardization": SCALING,
            "nodes": {name: {"form": form, "meaning": meaning} for name, (form, meaning) in STRUCTURAL_DOCS.items()},
            "node_params": [QUANTILE_PARAM.describe(), WEIGHT_PARAM.describe(), CONST_PARAM.describe(),
                            LEVEL_PARAM.describe()],
            "operators": [spec.describe() for spec in OPS.values()],
        },
        "mechanism": MECHANISM,
        "links": LINK_DOCS,
        "regimes": REGIME_DOCS,
        "targets": {"params": [p.describe() for p in TARGET_PARAMS.values()], "notes": TARGET_NOTES},
        "output": OUTPUT,
        "canonical_form": CANONICAL,
        "validation_rules": VALIDATION_RULES,
        "limits": {"max_depth": MAX_DEPTH, "max_nodes": MAX_NODES, "max_columns": MAX_COLUMNS},
        "example": {"program": EXAMPLE_PROGRAM, "explanation": EXAMPLE_EXPLANATION},
    }


def _param_text(p: dict[str, Any]) -> str:
    parts = [f"{p['name']} ({p['kind']} in [{p['min']:g}, {p['max']:g}]"]
    if "step" in p:
        parts.append(f", step {p['step']:g}")
    if "default" in p:
        parts.append(f", default {p['default']}")
    if p.get("nonzero"):
        parts.append(", nonzero")
    parts.append(")")
    if p.get("description"):
        parts.append(f": {p['description']}")
    return "".join(parts)


def render_text(cat: dict[str, Any] | None = None) -> str:
    """Plain-text rendering of :func:`catalog`."""
    c = cat or catalog()
    out: list[str] = []

    def section(title: str) -> None:
        out.extend(["", title, "=" * len(title)])

    out.append(f"Causal program language ({c['language']})")
    out.extend(f"  {line}" for line in c["overview"])
    section("Program schema")
    out.extend(f"  {k}: {v}" for k, v in c["program_keys"].items())
    section("Columns (tabular)")
    out.append(f"  spec: {c['column_spec']}")
    out.append("  types:")
    for t in c["column_types"]:
        out.append(f"    {t['name']}: {t['description']}")
        out.append(f"      generation: {t['generation']}; expressions read it {t['expression_scale']}")
        out.extend(f"      param {_param_text(p)}" for p in t["params"])
    out.append("  roles:")
    out.extend(f"    {k}: {v}" for k, v in c["roles"].items())
    out.append("  factors:")
    out.extend(f"    {line}" for line in c["factors"]["doc"])
    out.extend(f"    param {_param_text(p)}" for p in c["factors"]["params"])
    section("Missingness")
    out.extend(f"  {k}: {v}" for k, v in c["missingness"]["mechanisms"].items())
    out.extend(f"  param {_param_text(p)}" for p in c["missingness"]["params"])
    out.extend(f"  {line}" for line in c["missingness"]["notes"])
    section("Expressions")
    out.extend(f"  {line}" for line in c["expressions"]["scaling_and_standardization"])
    out.append("  nodes:")
    for name, node in c["expressions"]["nodes"].items():
        out.append(f"    {name}: {node['form']}")
        out.append(f"      {node['meaning']}")
    out.extend(f"  node param {_param_text(p)}" for p in c["expressions"]["node_params"])
    out.append("  operators (arguments are standardized first):")
    for op in c["expressions"]["operators"]:
        out.append(f"    {op['name']} (arity {op['arity']}): {op['form']}")
        out.append(f"      = {op['formula']}  -- {op['description']}")
        out.extend(f"      param {_param_text(p)}" for p in op["params"])
    section("Mechanism")
    out.extend(f"  {line}" for line in c["mechanism"])
    out.append("  links:")
    out.extend(f"    {k}: {v}" for k, v in c["links"].items())
    out.append("  regimes:")
    out.extend(f"    {k}: {v}" for k, v in c["regimes"].items())
    out.append("  targets:")
    out.extend(f"    param {_param_text(p)}" for p in c["targets"]["params"])
    out.extend(f"    {line}" for line in c["targets"]["notes"])
    section("Output")
    out.extend(f"  {line}" for line in c["output"])
    section("Canonical form and novelty")
    out.extend(f"  {line}" for line in c["canonical_form"])
    section("Validation rules")
    out.extend(f"  {i}. {rule}" for i, rule in enumerate(c["validation_rules"], 1))
    out.append(f"  limits: {c['limits']}")
    section("Worked example")
    out.extend(f"  {line}" for line in json.dumps(c["example"]["program"], indent=2).splitlines())
    out.extend(f"  - {line}" for line in c["example"]["explanation"])
    return "\n".join(out) + "\n"


__all__ = ["EXAMPLE_PROGRAM", "catalog", "render_text"]
