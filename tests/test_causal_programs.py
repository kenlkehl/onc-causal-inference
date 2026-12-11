"""Tests for the numpy-only causal program language (``causal_programs``)."""

from __future__ import annotations

import ast
import copy
import itertools
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import causal_programs as cp
from causal_programs.covariates import generate_columns
from causal_programs.expr import BUILTIN_OP_NAMES, OPS
from causal_programs.grammar import COMPONENTS, MECHANISM_COMPONENTS
from causal_programs.numeric import expit, robust_scale, standardize
from causal_programs.plugins import check_plugin_source

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "causal_programs"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def col(name, **kw):
    return {"op": "col", "name": name, **kw}


def program(columns, treatment, outcome, effect, *, link="logit", regime="benefit", cell="primary",
            factors=None, **targets):
    tg = {"treat_rate": 0.3, "control_risk": 0.2, "regime": regime, "effect_size": 0.5}
    tg.update(targets)
    out = {"schema": "causal_program_v1", "kind": "tabular", "cell": cell, "columns": columns,
           "treatment": treatment, "outcome": outcome, "effect": effect, "link": link, "targets": tg}
    if factors is not None:
        out["factors"] = factors
    return out


def basic_program(**kw):
    columns = [
        {"name": "age", "type": "continuous_gaussian", "role": "confounder"},
        {"name": "mut", "type": "binary", "role": "modifier", "prevalence": 0.3},
    ]
    return program(columns, col("age"), col("age"), col("mut"), **kw)


def example_program():
    return json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())


def default_grammar():
    return cp.Grammar.from_json(cp.DEFAULT_GRAMMAR_PATH)


def n_output_columns(prog):
    return sum((c["levels"] - 1) if c["type"] == "categorical" else 1
               for c in prog["columns"] if c["role"] != "latent")


# --------------------------------------------------------------------------
# Import boundary
# --------------------------------------------------------------------------


FORBIDDEN = ("oci", "heldout_bench", "synthetic_data")


def test_import_boundary_ast():
    allowed = set(sys.stdlib_module_names) | {"numpy", "causal_programs"}
    files = sorted(PKG.rglob("*.py"))
    assert files
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            else:
                continue
            for root in roots:
                assert root not in FORBIDDEN, f"{path.name} imports {root}"
                assert root in allowed, f"{path.name} imports non-stdlib module {root}"


def test_import_boundary_subprocess():
    code = ("import sys, causal_programs, causal_programs.__main__, causal_programs.catalog; "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in "
            "('oci', 'heldout_bench', 'synthetic_data', 'scipy', 'pandas', 'torch')); print(bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


# --------------------------------------------------------------------------
# Expressions
# --------------------------------------------------------------------------


Z = standardize(np.linspace(-2.0, 3.0, 201) ** 3)
W = standardize(np.cos(np.linspace(0.0, 7.0, 201)))


def _q(v, q):
    return float(np.quantile(v, q))


OP_CASES = {
    "linear": ({}, lambda z: z),
    "quad": ({}, lambda z: z * z - np.mean(z * z)),
    "tanh": ({}, np.tanh),
    "hinge_pos": ({"q": 0.3}, lambda z: np.maximum(z - _q(z, 0.3), 0.0)),
    "hinge_neg": ({"q": 0.3}, lambda z: np.maximum(_q(z, 0.3) - z, 0.0)),
    "step": ({"q": 0.6}, lambda z: (z > _q(z, 0.6)).astype(float)),
    "band": ({"q_lo": 0.2, "q_hi": 0.7}, lambda z: ((z >= _q(z, 0.2)) & (z <= _q(z, 0.7))).astype(float)),
    "saturating": ({"rate": 1.5}, lambda z: 1.0 - np.exp(-1.5 * np.maximum(z - _q(z, 0.05), 0.0))),
    "log1p": ({}, lambda z: np.log1p(np.maximum(z, 0.0))),
    "abs": ({}, np.abs),
    "rbf": ({"q": 0.5, "width": 0.5}, lambda z: np.exp(-0.5 * ((z - _q(z, 0.5)) / 0.5) ** 2)),
    "add": ({}, lambda a, b: a + b),
    "mul": ({}, lambda a, b: a * b),
    "min": ({}, np.minimum),
    "max": ({}, np.maximum),
    "ratio": ({}, lambda a, b: np.tanh(np.log(np.log1p(np.exp(a))) - np.log(np.log1p(np.exp(b))))),
}


def test_every_builtin_op_has_a_semantics_case():
    assert set(OP_CASES) == set(BUILTIN_OP_NAMES)


@pytest.mark.parametrize("name", sorted(OP_CASES))
def test_op_semantics(name):
    params, ref = OP_CASES[name]
    spec = OPS[name]
    args = (Z,) if spec.arity == 1 else (Z, W)
    np.testing.assert_allclose(spec.fn(*args, **params), ref(*args), rtol=1e-12, atol=1e-12)
    # Through evaluate: arguments are robustly scaled leaves, standardized before the op.
    cols = {"a": np.exp(Z), "b": W * 3.0 + 1.0}
    node = {"op": name, **params}
    if spec.arity == 1:
        node["arg"] = col("a")
        expected = ref(standardize(robust_scale(cols["a"])))
    else:
        node["args"] = [col("a"), col("b")]
        expected = ref(robust_scale(cols["a"]), robust_scale(cols["b"]))
    raw = cp.evaluate(node, cols, standardize_output=False)
    np.testing.assert_allclose(raw, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(cp.evaluate(node, cols), standardize(expected), rtol=1e-8, atol=1e-8)


def test_structural_nodes():
    rng = np.random.default_rng(0)
    x = rng.lognormal(size=500)
    m = rng.standard_normal(500)
    m[rng.random(500) < 0.2] = np.nan
    cat = rng.integers(0, 4, size=500).astype(float)
    cols = {"x": x, "m": m, "cat": cat}
    # col leaf: median imputation, winsorization, standardization
    filled = np.where(np.isnan(m), np.nanmedian(m), m)
    lo, hi = np.percentile(m[~np.isnan(m)], [5, 95])
    np.testing.assert_allclose(cp.evaluate(col("m"), cols, standardize_output=False),
                               standardize(np.clip(filled, lo, hi)))
    # log1p sources
    np.testing.assert_allclose(cp.evaluate(col("x"), cols, log1p_columns={"x"}, standardize_output=False),
                               robust_scale(np.log1p(x)))
    # missing leaf and categorical level indicator
    np.testing.assert_array_equal(cp.evaluate({"op": "missing", "name": "m"}, cols, standardize_output=False),
                                  np.isnan(m).astype(float))
    np.testing.assert_allclose(cp.evaluate(col("cat", level=2), cols), standardize((cat == 2).astype(float)))
    # const: raw value, standardized to zeros at the top
    assert np.all(cp.evaluate({"op": "const", "value": 1.5}, cols, standardize_output=False) == 1.5)
    assert np.all(cp.evaluate({"op": "const", "value": 1.5}, cols) == 0.0)
    # wsum standardizes each term
    ws = {"op": "wsum", "terms": [{"w": 2.0, "e": col("x")}, {"w": -0.5, "e": {"op": "missing", "name": "m"}}]}
    expected = 2.0 * robust_scale(x) - 0.5 * standardize(np.isnan(m).astype(float))
    np.testing.assert_allclose(cp.evaluate(ws, cols, standardize_output=False), expected)
    # if uses raw branches; gt/lt thresholds are quantiles; and/or combine
    zx = robust_scale(x)
    cond = {"op": "gt", "arg": col("x"), "q": 0.75}
    node = {"op": "if", "cond": cond, "then": {"op": "const", "value": 2.0}, "else": col("x")}
    np.testing.assert_allclose(cp.evaluate(node, cols, standardize_output=False),
                               np.where(zx > np.quantile(zx, 0.75), 2.0, zx))
    both = {"op": "and", "args": [cond, {"op": "lt", "arg": col("cat", level=1), "q": 0.5}]}
    node = {"op": "if", "cond": both, "then": {"op": "const", "value": 1.0}, "else": {"op": "const", "value": 0.0}}
    z1 = robust_scale((cat == 1).astype(float))
    expected = ((zx > np.quantile(zx, 0.75)) & (z1 < np.quantile(z1, 0.5))).astype(float)
    np.testing.assert_allclose(cp.evaluate(node, cols, standardize_output=False), expected)
    either = {"op": "or", "args": both["args"]}
    node["cond"] = either
    expected = ((zx > np.quantile(zx, 0.75)) | (z1 < np.quantile(z1, 0.5))).astype(float)
    np.testing.assert_allclose(cp.evaluate(node, cols, standardize_output=False), expected)


def test_rare_binary_survives_winsorization():
    v = np.zeros(1000)
    v[:30] = 1.0
    out = robust_scale(v)
    assert out.std() > 0.99 and np.unique(out).size == 2


@pytest.mark.parametrize("expr", [
    {"op": "hinge_pos", "q": 0.7, "arg": col("x")},
    {"op": "step", "q": 0.35, "arg": col("x")},
    {"op": "band", "q_lo": 0.1, "q_hi": 0.6, "arg": col("x")},
    {"op": "rbf", "q": 0.4, "width": 0.8, "arg": col("x")},
    {"op": "if", "cond": {"op": "lt", "arg": col("x"), "q": 0.2}, "then": col("x"),
     "else": {"op": "const", "value": -1.0}},
])
def test_quantile_knots_are_scale_invariant(expr):
    x = np.random.default_rng(3).gamma(2.0, size=3000)
    np.testing.assert_allclose(cp.evaluate(expr, {"x": x}), cp.evaluate(expr, {"x": 1000.0 * x + 7.0}),
                               atol=1e-8)


def _top_share(v):
    s = (v - v.mean()) ** 2
    return np.sort(s)[::-1][: len(v) // 100].sum() / s.sum()


@pytest.mark.parametrize("op", [{"op": "quad"}, {"op": "hinge_pos", "q": 0.5}])
def test_robust_scaling_bounds_heavy_tails(op):
    x = np.exp(1.5 * np.random.default_rng(0).standard_normal(20000))
    v = cp.evaluate({**op, "arg": col("x")}, {"x": x})
    assert _top_share(v) < 0.3
    # Without robust scaling the top 1% would hold most of the variance.
    z = standardize(x)
    raw = OPS[op["op"]].fn(z, **{k: v for k, v in op.items() if k != "op"})
    assert _top_share(raw) > 0.5


# --------------------------------------------------------------------------
# Validation and canonical form
# --------------------------------------------------------------------------


def _bad(mutator, match, **kw):
    prog = basic_program()
    mutator(prog)
    with pytest.raises(cp.ProgramError, match=match):
        cp.validate(prog, **kw)


def test_validator_accepts_examples():
    cp.validate(basic_program())
    cp.validate(example_program())


def test_validator_rejections():
    _bad(lambda p: p.update(treatment={"op": "cube", "arg": col("age")}), "unknown op")
    _bad(lambda p: p["columns"].append({"name": "u", "type": "continuous_gaussian", "role": "latent"}),
         "latent")
    _bad(lambda p: p.update(outcome=col("nope")), "unknown column")
    _bad(lambda p: p.update(outcome={"op": "hinge_pos", "q": 1.5, "arg": col("age")}), "outside")
    _bad(lambda p: p.update(outcome={"op": "hinge_pos", "q": 0.123, "arg": col("age")}), "multiple")
    _bad(lambda p: p.update(outcome={"op": "band", "q_lo": 0.6, "q_hi": 0.4, "arg": col("age")}), "q_lo < q_hi")
    _bad(lambda p: p.update(effect=col("age")), "reads only modifier/dual")
    _bad(lambda p: p["columns"].append({"name": "z", "type": "binary", "role": "noise"}) or
         p.update(outcome=col("z")), "noise")
    _bad(lambda p: p["columns"][0].update(missing={"mechanism": "mar", "rate": 0.2, "driver": "age"}), "another")
    _bad(lambda p: p.update(extra=1), "unknown top-level")
    _bad(lambda p: p["targets"].update(regime="sometimes"), "regime")
    _bad(lambda p: p.update(link="rd") or p["targets"].update(effect_size=0.8), "rd link")
    _bad(lambda p: p["targets"].pop("effect_size"), "effect_size is required")
    _bad(lambda p: p.update(outcome={"op": "wsum", "terms": [{"w": 0.0, "e": col("age")}]}), "nonzero")
    cat = {"name": "stage", "type": "categorical", "role": "confounder", "levels": 4}
    _bad(lambda p: p["columns"].append(cat) or p.update(outcome=col("stage")), "needs a level")
    _bad(lambda p: p["columns"].append(cat) or p.update(outcome=col("stage", level=4)), "level 4")
    _bad(lambda p: p.update(outcome=col("age", level=1)), "only for categorical")
    deep = col("age")
    for _ in range(14):
        deep = {"op": "tanh", "arg": deep}
    _bad(lambda p: p.update(outcome=deep), "deeper")
    secondary = basic_program(cell="secondary_latent")
    secondary["columns"].append({"name": "u", "type": "continuous_gaussian", "role": "latent"})
    secondary["outcome"] = {"op": "add", "args": [col("age"), col("u")]}
    cp.validate(secondary)


def test_record_requires_must_be_observed_in_primary():
    prog = {"schema": "causal_program_v1", "kind": "record", "cell": "primary", "requires": ["a", "b"],
            "treatment": col("a"), "outcome": col("b"), "effect": col("a"), "link": "logit",
            "targets": {"treat_rate": 0.5, "control_risk": 0.3, "regime": "harm", "effect_size": 0.4}}
    cp.validate(prog, observed_columns=["a", "b", "c"])
    with pytest.raises(cp.ProgramError, match="not observed"):
        cp.validate(prog, observed_columns=["a"])
    with pytest.raises(cp.ProgramError, match="not listed in requires"):
        cp.validate({**prog, "outcome": col("c")})
    with pytest.raises(cp.ProgramError, match="only for kind 'tabular'"):
        cp.validate({**prog, "columns": []})
    cp.validate({**prog, "cell": "secondary_latent"}, observed_columns=["a"])


def _reorder(obj):
    if isinstance(obj, dict):
        return {k: _reorder(obj[k]) for k in reversed(list(obj))}
    if isinstance(obj, list):
        return [_reorder(v) for v in obj]
    return obj


def _noise(obj):
    if isinstance(obj, dict):
        return {k: _noise(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_noise(v) for v in obj]
    if isinstance(obj, float):
        return obj + 1e-12
    return obj


def test_canonical_hash_stability():
    prog = example_program()
    h = cp.program_sha256(prog)
    assert cp.program_sha256(_reorder(prog)) == h
    assert cp.program_sha256(_noise(prog)) == h
    renamed = json.loads(json.dumps(prog).replace('"ecog"', '"perf"').replace('"egfr_mutation"', '"m1"'))
    assert cp.program_sha256(renamed) == h
    swapped = copy.deepcopy(prog)
    swapped["columns"] = swapped["columns"][::-1]
    assert cp.program_sha256(swapped) == h
    meta = copy.deepcopy(prog)
    meta["meta"] = {"tag": "other"}
    assert cp.program_sha256(meta) == h
    defaults = copy.deepcopy(prog)
    del defaults["targets"]["treat_strength"], defaults["factors"]
    assert cp.program_sha256(defaults) == h
    changed = copy.deepcopy(prog)
    changed["treatment"]["q"] = 0.55
    assert cp.program_sha256(changed) != h
    canon = cp.canonicalize(prog)
    assert cp.canonicalize(canon) == canon
    assert [c["name"] for c in canon["columns"]] == ["x1", "x2"]


def test_canonical_form_drops_unused_parts():
    prog = basic_program(regime="null", hte_ratio=1.0)
    prog["treatment"] = {"op": "const", "value": 3.0}
    canon = cp.canonicalize(prog)
    assert canon["effect"] == {"op": "const", "value": 0.0}
    assert canon["treatment"] == {"op": "const", "value": 0.0}
    assert set(canon["targets"]) == {"treat_rate", "control_risk", "regime", "outcome_strength"}
    branch = {"op": "if", "cond": {"op": "gt", "arg": col("age"), "q": 0.5},
              "then": {"op": "const", "value": 1.5}, "else": {"op": "tanh", "arg": {"op": "const", "value": 2.0}}}
    canon = cp.canonicalize(basic_program() | {"outcome": branch})
    assert canon["outcome"]["then"]["value"] == 1.5
    assert canon["outcome"]["else"]["arg"]["value"] == 0.0


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------


STUDY_KEYS = ("X", "M", "t", "y", "true_propensity", "true_y0", "true_y1", "true_ite", "roles", "meta")


def test_simulate_determinism_and_shapes():
    prog = example_program()
    a = cp.simulate(prog, 400, 11)
    b = cp.simulate(prog, 400, np.random.default_rng(11))
    c = cp.simulate(prog, 400, 12)
    assert tuple(a) == STUDY_KEYS
    for key in STUDY_KEYS[:-1]:
        np.testing.assert_array_equal(a[key], b[key])
    assert not np.array_equal(a["true_propensity"], c["true_propensity"])
    assert a["meta"] == b["meta"]
    for key in STUDY_KEYS[:8]:
        assert a[key].dtype == np.float32
    assert a["roles"].dtype == np.int64
    assert a["X"].shape == a["M"].shape == (400, 2)
    assert a["roles"].shape == (2,)
    for key in ("t", "y", "true_propensity", "true_ite"):
        assert a[key].shape == (400,)
    assert set(np.unique(a["t"])) <= {0.0, 1.0} and set(np.unique(a["y"])) <= {0.0, 1.0}
    np.testing.assert_array_equal(a["true_ite"], a["true_y1"] - a["true_y0"])
    np.testing.assert_array_equal(np.isnan(a["X"]), a["M"] == 1.0)
    meta = a["meta"]
    assert meta["family"] == "program" and meta["program_sha256"] == cp.program_sha256(prog)
    assert meta["p"] == 2 and meta["n_active"] == 2 and meta["is_null_hte"] is False
    assert meta["tag"] == "example_one_confounder_one_modifier"


def test_roles_mapping_dual_and_categorical():
    columns = [
        {"name": "stage", "type": "categorical", "role": "confounder", "levels": 4},
        {"name": "ps", "type": "ordinal", "role": "dual", "levels": 3},
        {"name": "mut", "type": "binary", "role": "modifier", "prevalence": 0.4},
        {"name": "lab", "type": "continuous_lognormal", "role": "prognostic"},
        {"name": "site", "type": "binary", "role": "instrument"},
        {"name": "junk", "type": "count", "role": "noise"},
        {"name": "unused", "type": "continuous_gaussian", "role": "confounder"},
    ]
    treatment = {"op": "wsum", "terms": [{"w": 1.0, "e": col("stage", level=2)}, {"w": 1.0, "e": col("ps")},
                                         {"w": 0.5, "e": col("site")}]}
    outcome = {"op": "add", "args": [col("stage", level=3), {"op": "mul", "args": [col("ps"), col("lab")]}]}
    effect = {"op": "add", "args": [col("mut"), col("ps")]}
    prog = program(columns, treatment, outcome, effect)
    expected = {"stage=1": 3, "stage=2": 3, "stage=3": 3, "ps": 5, "mut": 4, "lab": 2, "site": 1,
                "junk": 0, "unused": 0}
    study = cp.simulate(prog, 300, 0, permute_columns=False)
    assert study["meta"]["column_names"] == list(expected)
    assert study["roles"].tolist() == list(expected.values())
    permuted = cp.simulate(prog, 300, 1)
    assert dict(zip(permuted["meta"]["column_names"], permuted["roles"].tolist())) == expected
    meta = study["meta"]
    assert (meta["n_conf"], meta["n_dual"], meta["n_mod"], meta["n_prog"], meta["n_inst"]) == (3, 1, 1, 1, 1)
    assert meta["n_active"] == 6
    # Indicator columns of one categorical column are mutually exclusive.
    stage = study["X"][:, :3]
    assert np.all(stage.sum(axis=1) <= 1.0)
    # A confounder read only by the effect and treatment slots is reported dual.
    prog2 = program(columns[:3], col("ps"), col("stage", level=1), col("ps"))
    study2 = cp.simulate(prog2, 200, 0, permute_columns=False)
    roles2 = dict(zip(study2["meta"]["column_names"], study2["roles"].tolist()))
    assert roles2["ps"] == 5 and roles2["stage=1"] == 2 and roles2["mut"] == 0


@pytest.mark.parametrize("link", ["logit", "cloglog", "probit", "rd"])
def test_calibration_targets(link):
    prog = basic_program(link=link, effect_size=0.1 if link == "rd" else 0.5, treat_strength=1.5)
    prog["columns"][0]["missing"] = {"mechanism": "mcar", "rate": 0.2}
    study = cp.simulate(prog, 20000, 5)
    assert abs(float(study["true_propensity"].mean()) - 0.3) < 1e-5
    assert abs(float(study["true_y0"].mean()) - 0.2) < 1e-5
    assert abs(float(study["t"].mean()) - 0.3) < 0.01
    control = study["t"] == 0
    assert abs(float(study["y"][control].mean()) - float(study["true_y0"][control].mean())) < 0.01
    assert study["true_propensity"].min() >= 0.03 - 1e-6 and study["true_propensity"].max() <= 0.97 + 1e-6


@pytest.mark.parametrize("link", ["logit", "cloglog", "rd"])
def test_null_regime_gives_zero_effect(link):
    prog = basic_program(link=link, regime="null")
    study = cp.simulate(prog, 2000, 3, permute_columns=False)
    assert np.all(study["true_ite"] == 0.0)
    np.testing.assert_array_equal(study["true_y1"], study["true_y0"])
    assert study["meta"]["is_null_hte"] is True
    assert study["roles"].tolist() == [3, 0]  # the modifier is unread under null


def test_homogeneous_effect_is_constant_on_the_logit_scale():
    prog = basic_program()
    prog["effect"] = {"op": "const", "value": 0.0}
    study = cp.simulate(prog, 2000, 3, permute_columns=False)
    y0 = study["true_y0"].astype(np.float64)
    y1 = study["true_y1"].astype(np.float64)
    lor = np.log(y1 / (1 - y1)) - np.log(y0 / (1 - y0))
    np.testing.assert_allclose(lor, -0.5, atol=1e-4)
    assert study["meta"]["is_null_hte"] is True


def test_regimes_set_effect_sign():
    for regime, sign in (("benefit", -1), ("harm", 1)):
        study = cp.simulate(basic_program(regime=regime), 5000, 0)
        assert np.sign(study["true_ite"].mean()) == sign
    cross = cp.simulate(basic_program(regime="crossover"), 5000, 0)
    assert (cross["true_ite"] > 0).any() and (cross["true_ite"] < 0).any()
    assert abs(float(cross["true_ite"].mean())) < 0.03


def test_rd_link_bounds():
    prog = basic_program(link="rd", regime="harm", effect_size=0.5, hte_ratio=2.0, control_risk=0.6,
                         outcome_strength=3.0)
    study = cp.simulate(prog, 5000, 2)
    for key in ("true_y0", "true_y1"):
        assert study[key].min() >= np.float32(0.01) and study[key].max() <= np.float32(0.99)
    assert (study["true_y1"] == np.float32(0.99)).any()
    np.testing.assert_array_equal(study["true_ite"], study["true_y1"] - study["true_y0"])


def test_missingness_mechanisms():
    rng = np.random.default_rng(0)
    columns = [
        {"name": "a", "type": "continuous_gaussian", "role": "confounder",
         "missing": {"mechanism": "mcar", "rate": 0.3}},
        {"name": "b", "type": "continuous_gaussian", "role": "confounder",
         "missing": {"mechanism": "mar", "rate": 0.25, "driver": "c", "strength": 1.5}},
        {"name": "c", "type": "continuous_gaussian", "role": "confounder", "missing": {"mechanism": "none"}},
        {"name": "d", "type": "continuous_lognormal", "role": "confounder", "sigma": 0.5,
         "missing": {"mechanism": "mnar", "rate": 0.2, "strength": 1.5}},
    ]
    norm = cp.canonicalize(program(columns, col("a"), col("a"), {"op": "const", "value": 0.0}), keep_meta=True)
    names = {"x1": "a", "x2": "b", "x3": "c", "x4": "d"}
    for c in norm["columns"]:
        c["name"] = names[c["name"]]
        if "driver" in c["missing"]:
            c["missing"]["driver"] = names[c["missing"]["driver"]]
    gen = generate_columns(norm["columns"], {"factors": 0}, 20000, rng)
    m = gen.missing

    def corr(u, v):
        return float(np.corrcoef(u.astype(float), v)[0, 1])

    assert abs(m["a"].mean() - 0.3) < 0.01
    assert abs(corr(m["a"], gen.complete["a"])) < 0.05
    assert abs(m["b"].mean() - 0.25) < 0.01
    assert corr(m["b"], gen.complete["c"]) > 0.2
    assert abs(corr(m["b"], gen.complete["b"])) < 0.05
    assert not m["c"].any()
    assert abs(m["d"].mean() - 0.2) < 0.01
    assert corr(m["d"], np.log(gen.complete["d"])) > 0.2
    for name in "abcd":
        np.testing.assert_array_equal(np.isnan(gen.observed[name]), m[name])


def test_missing_leaf_drives_the_mechanism():
    columns = [{"name": "lab", "type": "continuous_gaussian", "role": "confounder",
                "missing": {"mechanism": "mcar", "rate": 0.3}}]
    prog = program(columns, {"op": "missing", "name": "lab"}, col("lab"), {"op": "const", "value": 0.0},
                   treat_strength=2.0)
    study = cp.simulate(prog, 4000, 1)
    miss = study["M"][:, 0] == 1.0
    assert abs(miss.mean() - 0.3) < 0.03
    e = study["true_propensity"]
    assert np.unique(e).size == 2
    assert e[miss].min() > e[~miss].max()
    assert study["roles"].tolist() == [3]


def test_latent_columns_are_not_output():
    columns = [{"name": "obs", "type": "continuous_gaussian", "role": "confounder"},
               {"name": "u", "type": "continuous_gaussian", "role": "latent"}]
    add = {"op": "add", "args": [col("obs"), col("u")]}
    prog = program(columns, add, add, {"op": "const", "value": 0.0}, cell="secondary_latent",
                   factors={"factors": 1, "loading_scale": 1.0})
    study = cp.simulate(prog, 500, 0)
    assert study["X"].shape == (500, 1) and study["meta"]["n_latent"] == 1


def test_positivity_cell_is_not_clipped():
    prog = basic_program(cell="secondary_positivity", treat_strength=8.0, treat_rate=0.5)
    prog["treatment"] = {"op": "step", "q": 0.5, "arg": col("age")}
    study = cp.simulate(prog, 2000, 0)
    assert study["true_propensity"].min() < 0.03 and study["true_propensity"].max() > 0.97


def test_simulate_on_records():
    rng = np.random.default_rng(4)
    n = 5000
    records = {"age": rng.normal(65, 9, n), "ldh": rng.lognormal(5, 1, n), "ecog": rng.integers(0, 4, n).astype(float),
             "unused": rng.normal(size=n)}
    records["ldh"][rng.random(n) < 0.1] = np.nan
    prog = {"schema": "causal_program_v1", "kind": "record", "cell": "primary",
            "requires": ["age", {"name": "ldh", "heavy_tailed": True}, "ecog"],
            "treatment": {"op": "add", "args": [col("age"), {"op": "missing", "name": "ldh"}]},
            "outcome": {"op": "hinge_pos", "q": 0.6, "arg": col("ldh")},
            "effect": col("ecog", level=0), "link": "cloglog",
            "targets": {"treat_rate": 0.45, "control_risk": 0.25, "regime": "benefit", "effect_size": 0.6}}
    out = cp.simulate_on_records(prog, records, 9, observed_columns=list(records))
    again = cp.simulate_on_records(prog, records, 9)
    assert set(out) == {"t", "y", "true_propensity", "true_y0", "true_y1", "true_ite", "meta"}
    for key in ("t", "y", "true_propensity", "true_ite"):
        np.testing.assert_array_equal(out[key], again[key])
    assert out["t"].dtype == np.int8 and out["true_propensity"].dtype == np.float64
    assert abs(out["true_propensity"].mean() - 0.45) < 1e-9
    assert abs(out["true_y0"].mean() - 0.25) < 1e-9
    np.testing.assert_array_equal(out["true_ite"], out["true_y1"] - out["true_y0"])
    assert out["true_ite"].mean() < 0
    assert out["meta"]["program_sha256"] == cp.program_sha256(prog)
    with pytest.raises(cp.ProgramError, match="lack required"):
        cp.simulate_on_records(prog, {"age": records["age"]})
    with pytest.raises(cp.ProgramError, match="not observed"):
        cp.simulate_on_records(prog, records, observed_columns=["age", "ecog"])
    with pytest.raises(cp.ProgramError, match="tabular program"):
        cp.simulate(prog, 10)


# --------------------------------------------------------------------------
# Grammar
# --------------------------------------------------------------------------


def test_default_grammar_sampler_produces_valid_canonical_programs():
    g = default_grammar()
    rng = np.random.default_rng(0)
    regimes = Counter()
    for _ in range(300):
        prog = cp.sample_program(g, rng)
        cp.validate(prog)
        assert cp.canonicalize(prog) == prog
        res = cp.description_length(prog, g)
        assert not res.out_of_support and math.isfinite(res.bits)
        regimes[res.details["mode_regime"]] += 1
    assert len(regimes) == 3


def test_default_grammar_has_mass_at_small_p():
    g = default_grammar()
    rng = np.random.default_rng(1)
    ps = np.array([n_output_columns(cp.sample_program(g, rng)) for _ in range(1000)])
    assert ps.min() >= 1
    assert (ps <= 5).mean() > 0.35
    assert (ps == 1).mean() > 0.05
    assert ps.max() > 20


def test_sampled_programs_simulate():
    g = default_grammar()
    rng = np.random.default_rng(2)
    for i in range(40):
        prog = cp.sample_program(g, rng)
        study = cp.simulate(prog, 300, i)
        assert study["X"].shape == (300, n_output_columns(prog))
        assert np.isfinite(study["true_ite"]).all()


def _toy_base(**over):
    zero = {"a": 1.0, "b": 1.0, "max": 0}
    base = {
        "roles": {r: dict(zero) for r in ("confounder", "dual", "modifier", "prognostic", "instrument", "noise")},
        "types": {"alpha": {"binary": 1.0}, "params": {"binary": {"prevalence": {"grid": [0.3]}}}},
        "factors": {"rank": dict(zero)},
        "missingness": {"alpha": {"none": 1.0}},
        "link": {"logit": 1.0},
        "effect_regime": {"benefit": 0.6, "null": 0.4},
        "targets": {"treat_rate": {"grid": [0.3]}, "control_risk": {"grid": [0.2]},
                    "treat_strength": {"grid": [1.0]}, "outcome_strength": {"grid": [1.0]},
                    "effect_size": {"grid": [0.5]}, "effect_size_rd": {"grid": [0.1]},
                    "hte_ratio": {"grid": [0.5]}},
        "expressions": {"max_depth": 0, "leaf_alpha": {"col": 2.0, "const": 1.0}},
    }
    for key, value in over.items():
        base[key] = value
    return base


TOY_A = {
    "schema": "causal_grammar_v1", "name": "toy_columns",
    "base": _toy_base(
        roles={"confounder": {"a": 1.0, "b": 1.0, "max": 1}, "dual": {"a": 1.0, "b": 1.0, "max": 0},
               "modifier": {"a": 2.0, "b": 1.0, "max": 1}, "prognostic": {"a": 1.0, "b": 1.0, "max": 0},
               "instrument": {"a": 1.0, "b": 1.0, "max": 0}, "noise": {"a": 1.0, "b": 1.0, "max": 0}},
        types={"alpha": {"binary": 1.0, "continuous_gaussian": 0.7},
               "params": {"binary": {"prevalence": {"grid": [0.2, 0.5], "probs": [0.3, 0.7]}}},
               "heavy_tailed_prob": 0.25},
        factors={"rank": {"a": 1.0, "b": 1.0, "max": 1}, "loading_scale": {"grid": [1.0]}},
        missingness={"alpha": {"none": 1.5, "mcar": 0.5, "mar": 0.8}, "rate": {"grid": [0.2]},
                     "strength": {"grid": [1.0]}},
        link={"logit": 0.6, "rd": 0.4},
        effect_regime={"benefit": 0.5, "crossover": 0.2, "null": 0.3},
    ),
    "regimes": [{"name": "r1", "weight": 0.7},
                {"name": "r2", "weight": 0.3, "types": {"alpha": {"binary": 3.0}},
                 "missingness": {"alpha": {"mcar": 2.0}}}],
}

TOY_B = {
    "schema": "causal_grammar_v1", "name": "toy_expressions",
    "base": _toy_base(
        roles={"confounder": {"a": 1.0, "b": 1.0, "max": 0}, "dual": {"a": 1.0, "b": 1.0, "max": 0},
               "modifier": {"a": 1.0, "b": 1.0, "max": 0}, "prognostic": {"a": 1.0, "b": 1.0, "max": 1},
               "instrument": {"a": 1.0, "b": 1.0, "max": 0}, "noise": {"a": 1.0, "b": 2.0, "max": 1}},
        missingness={"alpha": {"none": 1.0, "mcar": 0.5}, "rate": {"grid": [0.2]}},
        expressions={
            "max_depth": 1,
            "leaf_alpha": {"col": 2.0, "missing": 0.5, "const": 1.0},
            "op_alpha": {"tanh": 1.0, "hinge_pos": 0.5, "add": 0.7, "wsum": 0.4, "if": 0.6},
            "params": {"hinge_pos": {"q": {"grid": [0.25, 0.75], "probs": [0.4, 0.6]}}},
            "wsum": {"min_terms": 2, "extra_terms": {"a": 2.0, "b": 1.0, "max": 0}, "weight": {"grid": [1.0]}},
            "const": {"grid": [0.0, 1.0]},
            "cond": {"alpha": {"threshold": 1.0, "and": 0.3}, "direction_alpha": {"gt": 1.0, "lt": 2.0},
                     "q": {"grid": [0.5]}, "extra_children": {"a": 1.0, "b": 1.0, "max": 0}},
        },
    ),
    "regimes": [{"name": "deep", "weight": 0.6},
                {"name": "flat", "weight": 0.4,
                 "expressions": {"max_depth": 0, "leaf_alpha": {"missing": 1.5}}}],
}

TARGETS = {"treat_rate": 0.3, "control_risk": 0.2, "treat_strength": 1.0, "outcome_strength": 1.0,
           "hte_ratio": 0.5}


def _tabular(columns, factors, link, regime, exprs):
    tg = dict(TARGETS, regime=regime, effect_size=0.1 if link == "rd" else 0.5)
    return {"schema": "causal_program_v1", "kind": "tabular", "cell": "primary", "columns": columns,
            "factors": factors, **exprs, "link": link, "targets": tg}


def _leaves(names, branch, kinds=("col", "const")):
    out = []
    if "col" in kinds:
        out += [col(n) for n in names]
    if "missing" in kinds:
        out += [{"op": "missing", "name": n} for n in names]
    out += [{"op": "const", "value": v} for v in ((0.0, 1.0) if branch else (0.0,))]
    return out


def enumerate_toy_a():
    type_options = [{"type": "binary", "prevalence": 0.2}, {"type": "binary", "prevalence": 0.5},
                    {"type": "continuous_gaussian"}, {"type": "continuous_gaussian", "heavy_tailed": True}]
    for roles in (("confounder",), ("modifier",), ("confounder", "modifier")):
        for types in itertools.product(type_options, repeat=len(roles)):
            base = [{"name": f"x{i + 1}", "role": r, **t} for i, (r, t) in enumerate(zip(roles, types))]
            miss_options = []
            for i in range(len(base)):
                opts = [{"mechanism": "none"}, {"mechanism": "mcar", "rate": 0.2}]
                if len(base) > 1:
                    opts.append({"mechanism": "mar", "rate": 0.2, "strength": 1.0, "driver": f"x{2 - i}"})
                miss_options.append(opts)
            for misses in itertools.product(*miss_options):
                columns = [dict(c, missing=m) for c, m in zip(base, misses)]
                for factors in ({"factors": 0}, {"factors": 1, "loading_scale": 1.0}):
                    for link in ("logit", "rd"):
                        for regime in ("benefit", "crossover", "null"):
                            slots = []
                            for slot, eligible in (("treatment", ("confounder",)), ("outcome", ("confounder",)),
                                                   ("effect", ("modifier",))):
                                names = [c["name"] for c in columns if c["role"] in eligible]
                                if slot == "effect" and regime == "null":
                                    names = []
                                slots.append(_leaves(names, False) if names else [{"op": "const", "value": 0.0}])
                            for t, o, e in itertools.product(*slots):
                                yield _tabular(columns, factors, link, regime,
                                               {"treatment": t, "outcome": o, "effect": e})


def _toy_b_trees(depth, max_depth, branch):
    kinds = ("col", "missing", "const")
    out = _leaves(["x1"], branch, kinds)
    if depth < max_depth:
        kids = _toy_b_trees(depth + 1, max_depth, False)
        bkids = _toy_b_trees(depth + 1, max_depth, True)
        out += [{"op": "tanh", "arg": k} for k in kids]
        out += [{"op": "hinge_pos", "q": q, "arg": k} for q in (0.25, 0.75) for k in kids]
        out += [{"op": "add", "args": [a, b]} for a in kids for b in kids]
        out += [{"op": "wsum", "terms": [{"w": 1.0, "e": a}, {"w": 1.0, "e": b}]} for a in kids for b in kids]
        thresholds = [{"op": d, "arg": k, "q": 0.5} for d in ("gt", "lt") for k in kids]
        conds = thresholds + [{"op": "and", "args": [a, b]} for a in thresholds for b in thresholds]
        out += [{"op": "if", "cond": c, "then": t, "else": e} for c in conds for t in bkids for e in bkids]
    return out


def enumerate_toy_b():
    trees = _toy_b_trees(0, 1, False)
    const = {"op": "const", "value": 0.0}
    for n_noise in (0, 1):
        base = [{"name": "x1", "type": "binary", "role": "prognostic", "prevalence": 0.3}]
        if n_noise:
            base.append({"name": "x2", "type": "binary", "role": "noise", "prevalence": 0.3})
        for misses in itertools.product([{"mechanism": "none"}, {"mechanism": "mcar", "rate": 0.2}],
                                        repeat=len(base)):
            columns = [dict(c, missing=m) for c, m in zip(base, misses)]
            for regime in ("benefit", "null"):
                for tree in trees:
                    yield _tabular(columns, {"factors": 0}, "logit", regime,
                                   {"treatment": const, "outcome": tree, "effect": const})


@pytest.mark.parametrize("manifest,enumerate_programs", [(TOY_A, enumerate_toy_a), (TOY_B, enumerate_toy_b)])
def test_exact_dl_sums_to_one_by_enumeration(manifest, enumerate_programs):
    g = cp.Grammar(manifest)
    seen: set[str] = set()
    total = 0.0
    n_support = 0
    for prog in enumerate_programs():
        key = cp.canonical_json(prog)
        assert key not in seen, "enumeration produced a duplicate canonical program"
        seen.add(key)
        res = cp.description_length(prog, g)
        if not res.out_of_support:
            total += 2.0 ** (-res.bits)
            n_support += 1
            assert abs(sum(res.breakdown.values()) - res.bits) < 1e-9
    assert n_support > 1000
    assert abs(total - 1.0) < 1e-9


@pytest.mark.parametrize("manifest", [TOY_A, TOY_B])
def test_sampling_frequencies_match_exact_dl(manifest):
    g = cp.Grammar(manifest)
    rng = np.random.default_rng(20261210)
    n = 20000
    counts = Counter(cp.canonical_json(cp.sample_program(g, rng)) for _ in range(n))
    frequent = [key for key, _ in counts.most_common(60)]
    probs = {key: 2.0 ** (-cp.description_length(json.loads(key), g).bits) for key in frequent}
    top = sorted(probs, key=probs.get, reverse=True)[:25]
    assert probs[top[-1]] * n > 20
    chi2 = 0.0
    for key in top:
        p = probs[key]
        expected = n * p
        assert abs(counts[key] - expected) < 5.0 * math.sqrt(expected * (1 - p)) + 1.0
        chi2 += (counts[key] - expected) ** 2 / expected
    rest_p = 1.0 - sum(probs[k] for k in top)
    rest_obs = n - sum(counts[k] for k in top)
    chi2 += (rest_obs - n * rest_p) ** 2 / (n * rest_p)
    df = len(top)
    assert chi2 < df + 6.0 * math.sqrt(2.0 * df)


def test_beta_geometric_pmf_matches_hierarchical_draws():
    from causal_programs.grammar import _BetaGeom

    bg = _BetaGeom({"a": 2.5, "b": 1.5}, "test")
    rng = np.random.default_rng(7)
    n = 40000
    draws = Counter(bg.sample(rng) for _ in range(n))
    for k in range(6):
        p = math.exp(bg.logp(k))
        assert abs(draws[k] - n * p) < 5.0 * math.sqrt(n * p * (1 - p))
    assert math.isclose(sum(math.exp(bg.logp(k)) for k in range(5000)), 1.0, rel_tol=1e-3)
    capped = _BetaGeom({"a": 2.5, "b": 1.5, "max": 3}, "test")
    assert math.isclose(sum(math.exp(capped.logp(k)) for k in range(4)), 1.0, rel_tol=1e-12)
    assert capped.logp(4) is None
    for k in range(4):
        assert math.isclose(capped.logp(k) - capped.logp(0), bg.logp(k) - bg.logp(0), rel_tol=1e-12)


def test_mar_is_excluded_exactly_for_single_columns():
    g = cp.Grammar(TOY_A)
    single = _tabular([{"name": "x1", "type": "binary", "role": "confounder", "prevalence": 0.5,
                        "missing": {"mechanism": "none"}}], {"factors": 0}, "logit", "null",
                      {"treatment": col("x1"), "outcome": col("x1"), "effect": {"op": "const", "value": 0.0}})
    mcar = copy.deepcopy(single)
    mcar["columns"][0]["missing"] = {"mechanism": "mcar", "rate": 0.2}
    r1 = g.regimes[0]
    lp_none = r1.logp(cp.canonicalize(single))[0]["missingness"]
    lp_mcar = r1.logp(cp.canonicalize(mcar))[0]["missingness"]
    assert math.isclose(math.exp(lp_none) + math.exp(lp_mcar), 1.0, rel_tol=1e-12)


def _grammar_with(**expr_over):
    manifest = copy.deepcopy(default_grammar().to_json())
    for key, value in expr_over.items():
        manifest["base"]["expressions"][key] = value
    return manifest


def test_out_of_support_detection(tmp_path):
    g = default_grammar()
    prog = example_program()
    assert not cp.description_length(prog, g).out_of_support
    # Disabled op.
    no_mul = _grammar_with(op_alpha={k: v for k, v in g.to_json()["base"]["expressions"]["op_alpha"].items()
                                     if k != "mul"})
    with_mul = copy.deepcopy(prog)
    with_mul["outcome"] = {"op": "mul", "args": [col("ecog"), col("ecog")]}
    assert not cp.description_length(with_mul, g).out_of_support
    res = cp.description_length(with_mul, no_mul)
    assert res.out_of_support and res.bits is None and any("'mul' not enabled" in r for r in res.reasons)
    # Values off a grid but within its range score at the nearest grid value; values outside
    # the range are out of support.
    def with_q(q):
        out = copy.deepcopy(prog)
        out["treatment"]["q"] = q
        return out

    near = cp.description_length(with_q(0.35), g)
    assert not near.out_of_support
    assert math.isclose(cp.description_length(with_q(0.37), g).bits, near.bits, rel_tol=1e-12)
    assert math.isclose(cp.description_length(with_q(0.38), g).bits,
                        cp.description_length(with_q(0.4), g).bits, rel_tol=1e-12)
    res = cp.description_length(with_q(0.02), g)
    assert res.out_of_support and any("outside the grammar grids' ranges" in r for r in res.reasons)
    res = cp.description_length({**prog, "targets": {**prog["targets"], "control_risk": 0.8}}, g)
    assert res.out_of_support and any("outside the grammar grid's range" in r for r in res.reasons)
    assert cp.description_length(with_q(0.98), g).out_of_support
    off_target = copy.deepcopy(prog)
    off_target["targets"]["treat_rate"] = 0.42
    on_target = copy.deepcopy(prog)
    on_target["targets"]["treat_rate"] = 0.4
    assert math.isclose(cp.description_length(off_target, g).bits, cp.description_length(on_target, g).bits,
                        rel_tol=1e-12)
    off_target["targets"]["treat_rate"] = 0.9
    assert cp.description_length(off_target, g).out_of_support
    mech = cp.mechanism_description_length(with_q(0.37), g)
    assert math.isclose(mech.bits, cp.mechanism_description_length(with_q(0.35), g).bits, rel_tol=1e-12)
    # A joint parameter that snaps to an invalid combination is out of support.
    banded = copy.deepcopy(prog)
    banded["treatment"] = {"op": "band", "q_lo": 0.47, "q_hi": 0.48, "arg": col("ecog")}
    assert not cp.description_length(banded, g).out_of_support
    banded["treatment"] = {"op": "band", "q_lo": 0.41, "q_hi": 0.42, "arg": col("ecog")}
    res = cp.description_length(banded, g)
    assert res.out_of_support and any("invalid combination" in r for r in res.reasons)
    # Kind record, latent cells, and counts above a maximum.
    record_prog = {"schema": "causal_program_v1", "kind": "record", "cell": "primary", "requires": ["a"],
             "treatment": col("a"), "outcome": col("a"), "effect": {"op": "const", "value": 0.0},
             "link": "logit", "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": "null"}}
    assert cp.description_length(record_prog, g).out_of_support
    many = copy.deepcopy(prog)
    many["columns"] += [{"name": f"n{i}", "type": "binary", "role": "instrument", "prevalence": 0.2}
                        for i in range(7)]
    res = cp.description_length(many, g)
    assert res.out_of_support and any("instrument" in r for r in res.reasons)
    # Plugin ops are out of support unless the grammar enables the namespaced op.
    plugin_dir = tmp_path / "plugins_oos"
    plugin_dir.mkdir()
    (plugin_dir / "oosplug.py").write_text(
        "from causal_programs.expr import OpSpec\n"
        "OPS_EXTRA = {'cube': OpSpec('cube', 1, (), lambda z: z ** 3, 'cube')}\n")
    names = cp.load_plugins(plugin_dir)
    try:
        assert names == ["plugin.oosplug.cube"]
        cubed = copy.deepcopy(prog)
        cubed["outcome"] = {"op": "plugin.oosplug.cube", "arg": col("ecog")}
        res = cp.description_length(cubed, g)
        assert res.out_of_support and any("plugin op" in r for r in res.reasons)
        alphas = dict(g.to_json()["base"]["expressions"]["op_alpha"], **{"plugin.oosplug.cube": 0.1})
        res = cp.description_length(cubed, _grammar_with(op_alpha=alphas))
        assert not res.out_of_support
    finally:
        cp.unload_plugins(names)


def test_named_program_mass():
    plain = default_grammar()
    prog = example_program()
    p_grammar = 2.0 ** (-cp.description_length(prog, plain).bits)
    manifest = plain.to_json()
    manifest["grammar_weight"] = 1.0
    manifest["macros"] = [{"name": "burned_example", "weight": 0.25, "program": prog},
                          {"name": "sparse_oci", "weight": 0.25}]
    g = cp.Grammar(manifest)
    res = cp.description_length(prog, g)
    expected = -math.log2(p_grammar / 1.5 + 0.25 / 1.5)
    assert math.isclose(res.bits, expected, rel_tol=1e-12)
    assert res.details["named_matches"] == ["burned_example"]
    assert res.breakdown["named"] < 0
    assert math.isclose(sum(res.breakdown.values()), res.bits, rel_tol=1e-12)
    renamed = json.loads(json.dumps(prog).replace('"ecog"', '"perf"'))
    assert math.isclose(cp.description_length(renamed, g).bits, expected, rel_tol=1e-12)
    # A named program outside the grammar's support still has finite length.
    record_prog = {"schema": "causal_program_v1", "kind": "record", "cell": "primary", "requires": ["a"],
             "treatment": col("a"), "outcome": col("a"), "effect": {"op": "const", "value": 0.0},
             "link": "logit", "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": "null"}}
    manifest["macros"].append({"name": "record_spec", "weight": 0.5, "program": record_prog})
    g2 = cp.Grammar(manifest)
    res = cp.description_length(record_prog, g2)
    assert not res.out_of_support and math.isclose(res.bits, -math.log2(0.5 / 2.0))
    assert res.breakdown["named"] == res.bits
    # Top-level sampling returns grammar programs, named programs, and external macros.
    rng = np.random.default_rng(0)
    kinds = Counter()
    for _ in range(400):
        kind, value = cp.sample(g2, rng)
        kinds[kind if kind == "macro" else ("named" if value.get("meta", {}).get("tag") else "grammar")] += 1
        if kind == "macro":
            assert value == "sparse_oci"
    assert set(kinds) == {"macro", "named", "grammar"}


def test_breakdown_sums_to_total():
    g = default_grammar()
    rng = np.random.default_rng(5)
    for _ in range(100):
        res = cp.description_length(cp.sample_program(g, rng), g)
        assert set(res.breakdown) == set(COMPONENTS)
        assert abs(sum(res.breakdown.values()) - res.bits) < 1e-9
        assert math.isclose(sum(res.details["regime_posterior"].values()), 1.0, rel_tol=1e-9)


def test_simpler_programs_are_shorter():
    g = default_grammar()
    simple = example_program()
    complex_ = copy.deepcopy(simple)
    complex_["outcome"] = {"op": "mul", "args": [{"op": "tanh", "arg": col("ecog")},
                                                 {"op": "hinge_pos", "q": 0.7, "arg": col("ecog")}]}
    assert cp.description_length(simple, g).bits < cp.description_length(complex_, g).bits


def test_dl_quantiles():
    q = cp.dl_quantiles(default_grammar(), np.random.default_rng(0), n=60)
    assert q["n"] == 60
    keys = ["min", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
    values = [q[k] for k in keys]
    assert values == sorted(values) and values[0] > 0


def test_grammar_roundtrip_and_validation():
    g = default_grammar()
    assert cp.Grammar(g.to_json()).sha256 == g.sha256 == cp.grammar_sha256(g.to_json())
    bad = g.to_json()
    bad["schema"] = "other"
    with pytest.raises(cp.GrammarError, match="schema"):
        cp.Grammar(bad)
    with pytest.raises(cp.GrammarError, match="unknown op"):
        cp.Grammar(_grammar_with(op_alpha={"cube": 1.0}))
    with pytest.raises(cp.GrammarError, match="expression nodes"):
        cp.Grammar(_grammar_with(max_depth=6))
    bad = g.to_json()
    bad["base"]["targets"]["treat_rate"] = {"grid": [0.333]}
    with pytest.raises(cp.GrammarError, match="multiple"):
        cp.Grammar(bad)
    bad = g.to_json()
    for role in bad["base"]["roles"]:
        if role != "noise":
            bad["base"]["roles"][role]["max"] = 0
    bad["regimes"] = [{"name": "only", "weight": 1.0}]
    with pytest.raises(cp.GrammarError, match="non-noise"):
        cp.Grammar(bad)


# --------------------------------------------------------------------------
# Plugins, examples, CLI
# --------------------------------------------------------------------------


@pytest.mark.parametrize("source", [
    'import numpy as np\nX = "{0.__globals__[sys].modules[os].environ}".format(np.pad)\n',
    'import numpy as np\nX = "{0.x}".format_map({"x": np.pad})\n',
    'import numpy as np\nF = str.format\n',
    'X = "a.__class__"\n',
    'X = b"__globals__"\n',
    'import os\n',
    'X = getattr(1, "real")\n',
    'import numpy as np\nX = np.pad.__globals__\n',
])
def test_plugin_allowlist_rejects_escapes(source):
    with pytest.raises(ValueError, match="not allowed"):
        check_plugin_source(source, "escape.py")


def test_plugin_allowlist_accepts_plain_numpy():
    check_plugin_source('"""A plugin."""\nfrom __future__ import annotations\nimport numpy as np\n'
                           'def f(z):\n    return np.tanh(z) * 2.0\n', "plain.py")


def test_plugin_loading(tmp_path):
    d = tmp_path / "plugdir"
    d.mkdir()
    (d / "shapes.py").write_text(
        "import numpy as np\n"
        "from causal_programs.expr import OpSpec\n"
        "from causal_programs.schema import ParamSpec\n"
        "OPS_EXTRA = {\n"
        "  'cube': OpSpec('cube', 1, (), lambda z: z ** 3, 'cube'),\n"
        "  'scaled_diff': OpSpec('scaled_diff', 2, (ParamSpec('k', 'float', 0.5, 2.0, 0.5),),\n"
        "                        lambda a, b, k: k * (a - b), 'scaled difference'),\n"
        "}\n")
    names = cp.load_plugins(d)
    try:
        assert names == ["plugin.shapes.cube", "plugin.shapes.scaled_diff"]
        x = np.random.default_rng(0).normal(size=200)
        cube = cp.evaluate({"op": "plugin.shapes.cube", "arg": col("x")}, {"x": x}, standardize_output=False)
        np.testing.assert_allclose(cube, robust_scale(x) ** 3)
        prog = basic_program()
        prog["outcome"] = {"op": "plugin.shapes.scaled_diff", "k": 1.5, "args": [col("age"), col("age")]}
        cp.validate(prog)
        bad = copy.deepcopy(prog)
        bad["outcome"]["k"] = 3.0
        with pytest.raises(cp.ProgramError, match="outside"):
            cp.validate(bad)
        # The same source again is held once more and released separately.
        assert cp.load_plugins(d) == names
        cp.unload_plugins(names)
        assert "plugin.shapes.cube" in OPS
        other = tmp_path / "other"
        other.mkdir()
        (other / "shapes.py").write_text((d / "shapes.py").read_text().replace("z ** 3", "z ** 5"))
        with pytest.raises(ValueError, match="already registered"):
            cp.load_plugins(other)
    finally:
        cp.unload_plugins(names)
    assert "plugin.shapes.cube" not in OPS
    with pytest.raises(cp.ProgramError, match="unknown op"):
        cp.validate(prog)


def test_example_file_matches_catalog():
    from causal_programs.catalog import EXAMPLE_PROGRAM

    assert example_program() == EXAMPLE_PROGRAM


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "causal_programs", *args], cwd=REPO, capture_output=True,
                          text=True, check=False)


def test_cli_smoke(tmp_path):
    out = _cli("catalog")
    assert out.returncode == 0
    text = out.stdout
    for needle in ("Validation rules", "hinge_pos", "zero_inflated_count", "mnar", "Worked example",
                   "causal_program_v1", "benefit"):
        assert needle in text
    for forbidden in ("leaf_alpha", "op_alpha", "beta-geometric", "heavy_tailed_prob"):
        assert forbidden not in text
    cat = json.loads(_cli("catalog", "--json").stdout)
    assert {op["name"] for op in cat["expressions"]["operators"]} >= set(BUILTIN_OP_NAMES)
    example = str(cp.EXAMPLES_DIR / "one_confounder_one_modifier.json")
    out = _cli("validate", example)
    assert out.returncode == 0 and out.stdout.startswith("valid: sha256 ")
    bad = tmp_path / "bad.json"
    prog = example_program()
    prog["outcome"] = {"op": "nope", "arg": col("ecog")}
    bad.write_text(json.dumps(prog))
    out = _cli("validate", str(bad))
    assert out.returncode == 1 and "unknown op" in out.stdout
    out = _cli("dl", example, "--grammar", str(cp.DEFAULT_GRAMMAR_PATH))
    assert out.returncode == 0 and out.stdout.startswith("bits: ")
    assert "params:" in out.stdout
    res = json.loads(_cli("dl", example, "--grammar", str(cp.DEFAULT_GRAMMAR_PATH), "--json").stdout)
    assert math.isclose(res["bits"], cp.description_length(example_program(), default_grammar()).bits)
    off = tmp_path / "off.json"
    prog = example_program()
    prog["treatment"]["q"] = 0.02
    off.write_text(json.dumps(prog))
    out = _cli("dl", str(off), "--grammar", str(cp.DEFAULT_GRAMMAR_PATH))
    assert out.returncode == 0 and out.stdout.startswith("out_of_support")


def test_expit_matches_reference():
    x = np.linspace(-5, 5, 11)
    np.testing.assert_allclose(expit(x), 1 / (1 + np.exp(-x)))


# --------------------------------------------------------------------------
# Mechanism description length (novelty of record programs)
# --------------------------------------------------------------------------


def _record_program(requires, treatment, outcome, effect, *, regime="benefit", cell="primary"):
    return {"schema": "causal_program_v1", "kind": "record", "cell": cell, "requires": list(requires),
            "treatment": treatment, "outcome": outcome, "effect": effect, "link": "logit",
            "targets": {"treat_rate": 0.3, "control_risk": 0.2, "regime": regime, "effect_size": 0.5}}


def test_mechanism_dl_is_consistent_with_the_full_dl_on_tabular_programs():
    g = default_grammar()
    rng = np.random.default_rng(11)
    for _ in range(80):
        prog = cp.canonicalize(cp.sample_program(g, rng))
        full = cp.description_length(prog, g)
        mech = cp.mechanism_description_length(prog, g)
        assert not full.out_of_support and not mech.out_of_support
        # The mechanism is part of the full code, so it never costs more.
        assert mech.bits <= full.bits + 1e-9
        assert set(mech.breakdown) == set(MECHANISM_COMPONENTS)
        assert abs(sum(mech.breakdown.values()) - mech.bits) < 1e-9
        for regime in g.regimes:
            comp_full, _ = regime.logp(prog)
            comp_mech, _ = regime.mechanism_logp(prog)
            if comp_full is None:  # outside this regime's support (another regime covers it)
                continue
            assert comp_mech is not None
            for key in ("link", "effect_regime", "expressions"):
                assert math.isclose(comp_full[key], comp_mech[key], rel_tol=1e-12, abs_tol=1e-12)
            # Target and expression parameters are shared; the full code adds covariate ones.
            assert comp_mech["params"] >= comp_full["params"] - 1e-12
    # A program whose columns carry no covariate parameters codes its parameters identically.
    columns = [{"name": "x", "type": "continuous_gaussian", "role": "confounder"},
               {"name": "m", "type": "continuous_gaussian", "role": "modifier"}]
    prog = cp.canonicalize(program(columns, col("x"), col("x"), col("m")))
    for regime in g.regimes:
        comp_full, _ = regime.logp(prog)
        comp_mech, _ = regime.mechanism_logp(prog)
        if comp_full is not None:
            assert math.isclose(comp_full["params"], comp_mech["params"], rel_tol=1e-12, abs_tol=1e-12)


def test_mechanism_dl_is_finite_for_record_programs():
    g = default_grammar()
    simple = _record_program(["a", "b"], col("a"), col("a"), col("b"))
    complex_ = _record_program(["a", "b"], col("a"), {"op": "tanh", "arg": col("a")},
                              {"op": "mul", "args": [col("a"), col("b")]})
    res = cp.mechanism_description_length(simple, g)
    assert not res.out_of_support and math.isfinite(res.bits) and res.bits > 0
    assert res.details["kind"] == "record"
    assert math.isclose(sum(res.breakdown.values()), res.bits, rel_tol=1e-12)
    assert cp.mechanism_description_length(complex_, g).bits > res.bits
    # The full description length has no support for record programs.
    assert cp.description_length(simple, g).out_of_support
    # Unused requires entries make every leaf cost more (callers prune them).
    padded = _record_program(["a", "b", *[f"pad{i}" for i in range(30)]], col("a"), col("a"), col("b"))
    assert cp.mechanism_description_length(padded, g).bits > res.bits


def test_grid_snap_rule():
    from causal_programs.grammar import _Grid
    from causal_programs.schema import QUANTILE_PARAM

    grid = _Grid({"grid": [0.2, 0.4, 0.5], "probs": [0.5, 0.25, 0.25]}, QUANTILE_PARAM, "t")
    assert grid.snap(0.2) == 0.2 and grid.snap(0.5) == 0.5
    assert grid.snap(0.3) == 0.2  # a tie goes to the lower value
    assert grid.snap(0.31) == 0.4 and grid.snap(0.45) == 0.4 and grid.snap(0.46) == 0.5
    assert grid.snap(0.19) is None and grid.snap(0.51) is None
    assert grid.snap(True) is None and grid.snap(None) is None and grid.snap(float("nan")) is None
    assert math.isclose(grid.logp(0.29), math.log(0.5)) and grid.logp(0.6) is None


def test_record_mechanism_dl_uses_documented_level_counts():
    g = default_grammar()
    record_prog = {"schema": "causal_program_v1", "kind": "record", "cell": "primary", "requires": ["site", "age"],
             "treatment": col("site", level=2), "outcome": col("age"), "effect": {"op": "const", "value": 0.0},
             "link": "logit", "targets": {"treat_rate": 0.4, "control_risk": 0.3, "regime": "null"}}
    default = cp.mechanism_description_length(record_prog, g)
    known = cp.mechanism_description_length(record_prog, g, column_levels={"site": 4})
    assert not default.out_of_support and not known.out_of_support
    assert math.isclose(default.bits - known.bits, math.log2(64 / 4), rel_tol=1e-9)
    beyond = cp.mechanism_description_length(record_prog, g, column_levels={"site": 2})
    assert beyond.out_of_support and any("not below its 2 levels" in r for r in beyond.reasons)
    # Tabular programs declare their level counts; the mapping is ignored for them.
    prog = example_program()
    assert math.isclose(cp.mechanism_description_length(prog, g, column_levels={"ecog": 2}).bits,
                        cp.mechanism_description_length(prog, g).bits, rel_tol=1e-12)


def test_mechanism_dl_out_of_support(tmp_path):
    g = default_grammar()
    with_mul = _record_program(["a", "b"], col("a"), col("a"), {"op": "mul", "args": [col("a"), col("b")]})
    assert not cp.mechanism_description_length(with_mul, g).out_of_support
    no_mul = _grammar_with(op_alpha={k: v for k, v in g.to_json()["base"]["expressions"]["op_alpha"].items()
                                     if k != "mul"})
    res = cp.mechanism_description_length(with_mul, no_mul)
    assert res.out_of_support and res.bits is None and any("'mul' not enabled" in r for r in res.reasons)
    latent = _record_program(["a"], col("a"), col("a"), col("a"), cell="secondary_latent")
    assert cp.mechanism_description_length(latent, g).out_of_support
    plugin_dir = tmp_path / "plugins_mech"
    plugin_dir.mkdir()
    (plugin_dir / "mechplug.py").write_text(
        "from causal_programs.expr import OpSpec\n"
        "OPS_EXTRA = {'cube': OpSpec('cube', 1, (), lambda z: z ** 3, 'cube')}\n")
    names = cp.load_plugins(plugin_dir)
    try:
        cubed = _record_program(["a"], col("a"), {"op": "plugin.mechplug.cube", "arg": col("a")}, col("a"))
        res = cp.mechanism_description_length(cubed, g)
        assert res.out_of_support and any("plugin op" in r for r in res.reasons)
        alphas = dict(g.to_json()["base"]["expressions"]["op_alpha"], **{"plugin.mechplug.cube": 0.1})
        assert not cp.mechanism_description_length(cubed, _grammar_with(op_alpha=alphas)).out_of_support
    finally:
        cp.unload_plugins(names)
