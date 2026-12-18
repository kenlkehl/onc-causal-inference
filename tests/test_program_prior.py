"""The program-library prior (``oci.tabular_pfn.program_prior``) and its wiring.

``PriorConfig.library_path`` switches ``sample_tabular_study`` to the library's hierarchy
(grammar programs, named programs, and ``legacy:<family>`` macros); the default (None)
keeps the legacy family mixture bit for bit, and an explicit ``family`` always runs the
legacy sampler. The round-1 library must meet its small-P calibration targets, the
archived presets keep their hashes, and a resumed run refuses a changed library file.
"""

from __future__ import annotations

import collections
import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

import causal_programs as cp
from oci.tabular_pfn import prior as prior_mod
from oci.tabular_pfn.presets import PRESETS, get_preset, preset_sha256
from oci.tabular_pfn.prior import DGP_FAMILIES, PriorConfig, sample_tabular_study
from oci.tabular_pfn.program_prior import (
    LibraryError,
    library_sha256,
    library_small_p_fractions,
    load_library,
    program_feature_count,
    sample_library_program,
    sample_library_study,
    sample_small_p_monitor_study,
)

ROOT = Path(__file__).resolve().parents[1]
ROUND01 = ROOT / "benchmarks" / "prior_rounds" / "library" / "round_01.json"
ROUND01_REL = "benchmarks/prior_rounds/library/round_01.json"
STUDY_KEYS = {"X", "M", "t", "y", "true_propensity", "true_y0", "true_y1", "true_ite", "roles", "meta"}
NAMED = {
    "one_confounder", "one_confounder_one_modifier", "two_confounders_two_modifiers",
    "three_confounders_three_modifiers", "single_binary_confounder", "single_mnar_confounder", "one_dual",
}


def _preset_prior(name: str = "SparseTabularCausalPFN_2026-12-09", **overrides) -> PriorConfig:
    raw = get_preset(name)["prior"]
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items()}
    return PriorConfig(**{**kwargs, **overrides})


@pytest.fixture(scope="module")
def lib():
    return load_library(ROUND01)


@pytest.fixture(scope="module")
def prior():
    return _preset_prior()


def _raw() -> dict:
    return json.loads(ROUND01.read_text())


def _write(tmp_path: Path, raw: dict, name: str = "lib.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(raw))
    return path


# --- loading and validation ---------------------------------------------------------------------

def test_round01_library_loads_with_the_designed_weights(lib):
    assert (lib.round, lib.name) == (1, "programs_round01")
    assert lib.sha256 == library_sha256(ROUND01) and len(lib.sha256) == 64
    assert set(lib.legacy_macros.values()) == set(DGP_FAMILIES)
    assert set(lib.legacy_macros) == {f"legacy:{f}" for f in DGP_FAMILIES}
    assert set(lib.named_programs) == NAMED
    probs = lib.top_level_probabilities()
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs["grammar"] == pytest.approx(0.40, abs=0.005)
    assert sum(probs[m] for m in lib.legacy_macros) == pytest.approx(0.50, abs=0.005)
    assert sum(probs[m] for m in NAMED) == pytest.approx(0.10, abs=0.005)
    # Legacy macros follow the 2026-12-09 family weights.
    fw = dict(zip(DGP_FAMILIES, get_preset("SparseTabularCausalPFN_2026-12-09")["prior"]["family_weights"]))
    for macro, fam in lib.legacy_macros.items():
        assert probs[macro] / 0.5 == pytest.approx(fw[fam] / sum(fw.values()), abs=0.002)
    assert [r.name for r in lib.grammar.regimes] == ["simple", "medium", "complex"]
    assert lib.small_p == {"p_le_5": 0.15, "p_le_10": 0.30}
    assert lib.stream_b == {"library_prob": 0.5}
    sizes = {name: program_feature_count(p) for name, p in lib.named_programs.items()}
    assert sizes == {"one_confounder": 1, "one_confounder_one_modifier": 2, "two_confounders_two_modifiers": 4,
                     "three_confounders_three_modifiers": 6, "single_binary_confounder": 1,
                     "single_mnar_confounder": 1, "one_dual": 1}
    for program in lib.named_programs.values():
        cp.validate(program)


def test_relative_paths_resolve_against_the_repository_root(lib, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_library(ROUND01_REL).sha256 == lib.sha256
    with pytest.raises(FileNotFoundError):
        load_library("benchmarks/prior_rounds/library/no_such_round.json")


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r.update(schema="prior_library_v0"), "schema"),
    (lambda r: r.update(extra=1), "unknown key"),
    (lambda r: r.update(round=0), "round"),
    (lambda r: r["grammar"]["macros"].append({"name": "sparse_oci", "weight": 0.1}), "legacy:<family>"),
    (lambda r: r["grammar"]["macros"].append({"name": "legacy:no_family", "weight": 0.1}), "legacy:<family>"),
    (lambda r: r["padding"].update(none_prob=1.5), "none_prob"),
    (lambda r: r["padding"].update(spare=1), "unknown key"),
    (lambda r: r.update(small_p={"p_le_5": 0.4, "p_le_10": 0.3}), "small_p"),
    (lambda r: r.update(stream_b={"library_prob": 2.0}), "library_prob"),
])
def test_invalid_libraries_are_refused(tmp_path, mutate, match):
    raw = _raw()
    mutate(raw)
    with pytest.raises(LibraryError, match=match):
        load_library(_write(tmp_path, raw), use_cache=False)


def _plugin_library(tmp_path: Path) -> tuple[dict, Path, Path]:
    """A library (default grammar) with a named program that uses a plugin operator."""
    import hashlib

    plugins = tmp_path / "burned" / "round_01" / "plugins" / "abc"
    plugins.mkdir(parents=True)
    source = ("from causal_programs.expr import OpSpec\n"
              "OPS_EXTRA = {'cubed': OpSpec('cubed', 1, (), lambda z: z ** 3, 'cube')}\n")
    (plugins / "libtest_ops.py").write_text(source)
    grammar = json.loads(cp.DEFAULT_GRAMMAR_PATH.read_text())
    program = json.loads((cp.EXAMPLES_DIR / "one_confounder_one_modifier.json").read_text())
    program["outcome"] = {"op": "plugin.libtest_ops.cubed", "arg": program["outcome"]}
    program["meta"] = {"tag": "nonlinear"}
    grammar["macros"].append({"name": "cubed_outcome", "weight": 0.1, "program": program})
    raw = {"schema": "prior_library_v1", "round": 2, "name": "plugin_test", "grammar": grammar,
           "small_p": {"p_le_5": 0.1, "p_le_10": 0.2},
           "plugins": [{"dir": "../burned/round_01/plugins/abc",
                        "sha256": {"libtest_ops.py": hashlib.sha256(source.encode()).hexdigest()}}]}
    (tmp_path / "library").mkdir()
    return raw, tmp_path / "library", plugins


def test_library_plugins_are_checked_and_registered(tmp_path, monkeypatch):
    from oci.tabular_pfn import program_prior

    monkeypatch.setattr(program_prior, "_LIBRARY_PLUGINS", {})
    raw, libdir, plugins = _plugin_library(tmp_path)
    assert "plugin.libtest_ops.cubed" not in cp.OPS
    undeclared = json.loads(json.dumps(raw))
    del undeclared["plugins"]
    with pytest.raises(LibraryError, match="unknown op"):
        load_library(_write(libdir, undeclared, "undeclared.json"), use_cache=False)
    wrong = json.loads(json.dumps(raw))
    wrong["plugins"][0]["sha256"]["libtest_ops.py"] = "0" * 64
    with pytest.raises(LibraryError, match="SHA-256"):
        load_library(_write(libdir, wrong, "wrong.json"), use_cache=False)
    absolute = json.loads(json.dumps(raw))
    absolute["plugins"][0]["dir"] = str(plugins)
    with pytest.raises(LibraryError, match="relative"):
        load_library(_write(libdir, absolute, "absolute.json"), use_cache=False)
    assert "plugin.libtest_ops.cubed" not in cp.OPS
    try:
        lib = load_library(_write(libdir, raw), use_cache=False)
        assert lib.plugin_ops == ("plugin.libtest_ops.cubed",)
        assert "cubed_outcome" in lib.named_programs
        again = load_library(_write(libdir, raw, "again.json"), use_cache=False)  # same plugin: no re-registration
        assert again.plugin_ops == lib.plugin_ops
        study = cp.simulate(lib.named_programs["cubed_outcome"], 64, 3)
        assert len(study["t"]) == 64
        (plugins / "extra.py").write_text("OPS_EXTRA = {}\n")
        with pytest.raises(LibraryError, match="differ from the listed files"):
            load_library(_write(libdir, raw, "extra.json"), use_cache=False)
    finally:
        cp.unload_plugins([op for op in ("plugin.libtest_ops.cubed",) if op in cp.OPS])
    assert "plugin.libtest_ops.cubed" not in cp.OPS


def test_named_programs_need_a_tag_and_must_be_distinct(tmp_path):
    raw = _raw()
    named = next(m for m in raw["grammar"]["macros"] if m["name"] == "one_dual")
    dup = json.loads(json.dumps(named))
    dup["name"] = "one_dual_again"
    raw["grammar"]["macros"].append(dup)
    with pytest.raises(LibraryError, match="same canonical program"):
        load_library(_write(tmp_path, raw, "dup.json"), use_cache=False)
    raw = _raw()
    named = next(m for m in raw["grammar"]["macros"] if m["name"] == "one_dual")
    del named["program"]["meta"]
    with pytest.raises(LibraryError, match="meta.tag"):
        load_library(_write(tmp_path, raw, "untagged.json"), use_cache=False)


# --- sampling -----------------------------------------------------------------------------------

def test_library_studies_have_the_prior_format_and_are_deterministic(lib, prior):
    seen = set()
    for seed in range(40):
        st = sample_library_study(seed, 64, library=lib, prior=prior)
        assert set(st) == STUDY_KEYS
        X, M, roles, meta = st["X"], st["M"], st["roles"], st["meta"]
        n, p = X.shape
        assert n == 64 and M.shape == (n, p) and roles.shape == (p,) and meta["p"] == p
        assert X.dtype == M.dtype == np.float32 and roles.dtype == np.int64
        for key in ("t", "y", "true_propensity", "true_y0", "true_y1", "true_ite"):
            assert st[key].shape == (n,) and st[key].dtype == np.float32 and np.isfinite(st[key]).all()
        assert np.allclose(st["true_ite"], st["true_y1"] - st["true_y0"], atol=1e-6)
        assert set(np.unique(st["t"])) <= {0.0, 1.0} and set(np.unique(st["y"])) <= {0.0, 1.0}
        assert ((roles >= 0) & (roles <= 5)).all()
        assert np.array_equal(np.isnan(X), M > 0.5)
        assert meta["library_sha256"] == lib.sha256 and isinstance(meta["is_null_hte"], bool)
        assert meta["source"] in {"grammar", "named", "legacy"}
        if meta["source"] == "legacy":
            assert meta["family"] in DGP_FAMILIES and meta["macro"] == f"legacy:{meta['family']}"
            assert p >= 6
        else:
            assert len(meta["program_sha256"]) == 64
            assert meta["family"] == ("program" if meta["source"] == "grammar" else f"named:{meta['macro']}")
            assert meta["p"] == meta["p_program"] + meta["n_padding"]
            assert int((roles == 0).sum()) >= meta["n_padding"]
            assert len(meta["column_names"]) == p
        seen.add(meta["source"])
        again = sample_library_study(seed, 64, library=lib, prior=prior)
        for key in STUDY_KEYS - {"meta"}:
            assert np.array_equal(st[key], again[key], equal_nan=True), (seed, key)
    assert seen == {"grammar", "named", "legacy"}


def test_top_level_draws_follow_the_weights_and_every_named_program_appears(lib, prior):
    rng = np.random.default_rng(7)
    counts: collections.Counter = collections.Counter()
    n = 6000
    for _ in range(n):
        kind, obj = cp.sample(lib.grammar, rng)
        counts[obj if kind == "macro" else (lib.named_label(obj) or "grammar")] += 1
    probs = lib.top_level_probabilities()
    for key, p in probs.items():
        se = (p * (1 - p) / n) ** 0.5
        assert abs(counts[key] / n - p) < 5 * se + 1e-3, (key, counts[key] / n, p)
    # sample_library_study reports the same branch as the top-level draw of its seed.
    named_seen = set()
    for seed in range(400):
        kind, obj = cp.sample(lib.grammar, np.random.default_rng(seed))
        label = None if kind == "macro" else lib.named_label(obj)
        if label is None:
            continue
        st = sample_library_study(seed, 32, library=lib, prior=prior)
        assert st["meta"]["family"] == f"named:{label}" and st["meta"]["p_program"] == program_feature_count(obj)
        named_seen.add(label)
    assert len(named_seen) >= 5


def test_padding_reaches_exactly_num_features_and_keeps_larger_programs(lib, prior):
    for seed in range(30):
        st = sample_library_study(seed, 48, library=lib, prior=prior, num_features=40)
        meta = st["meta"]
        if meta["source"] == "legacy":
            assert st["X"].shape[1] >= 40
        elif meta["p_program"] <= 40:
            assert st["X"].shape[1] == 40 and meta["n_padding"] == 40 - meta["p_program"]
        one = sample_library_study(seed, 48, library=lib, prior=prior, num_features=1)
        if one["meta"]["source"] != "legacy":
            assert one["X"].shape[1] == one["meta"]["p_program"] and one["meta"]["n_padding"] == 0


def test_padding_columns_are_noise_with_realistic_missingness(lib, prior):
    padded = 0
    for seed in range(200):
        st = sample_library_study(seed, 200, library=lib, prior=prior)
        meta = st["meta"]
        if meta["source"] == "legacy" or meta["n_padding"] < 20:
            continue
        padded += 1
        pad = np.array([name.startswith("pad") for name in meta["column_names"]])
        assert pad.sum() == meta["n_padding"] and (st["roles"][pad] == 0).all()
        assert meta["padding_types"] in ("legacy", "grammar")
        observed = (st["M"][:, pad] < 0.5).sum(axis=0)
        assert observed.min() >= 6
    assert padded >= 10


def test_round01_small_p_fractions_meet_the_targets(lib, prior):
    fr = library_small_p_fractions(lib, prior, n=1500, seed=0)
    assert abs(fr["p_le_5"] - 0.15) <= 0.05, fr
    assert abs(fr["p_le_10"] - 0.30) <= 0.07, fr
    assert fr["p_quantiles"]["p90"] > 500  # large-P coverage stays


def test_library_programs_are_never_legacy_macros(lib):
    rng = np.random.default_rng(3)
    named = 0
    for _ in range(300):
        program = sample_library_program(lib, rng)
        assert program["kind"] == "tabular"
        cp.validate(program)
        named += lib.named_label(program) is not None
    assert 0 < named < 150
    a = sample_library_program(lib, np.random.default_rng(11))
    b = sample_library_program(lib, np.random.default_rng(11))
    assert a == b


def test_small_p_monitor_studies_are_small_and_unpadded(lib):
    families = collections.Counter()
    for seed in range(1, 80, 2):
        st = sample_small_p_monitor_study(seed, 60, library=lib)
        assert 1 <= st["X"].shape[1] <= 5 and st["meta"]["n_padding"] == 0
        assert st["meta"]["monitor"] == "small_p"
        families[st["meta"]["family"]] += 1
    assert families["program"] > 5 and sum(v for k, v in families.items() if k.startswith("named:")) > 5


# --- legacy path --------------------------------------------------------------------------------

def _reference_legacy(seed: int, n_total: int, *, num_features, prior: PriorConfig, family):
    """The legacy ``sample_tabular_study`` body, written out independently of the library code."""
    rng = np.random.default_rng(seed)
    if num_features is None:
        log_p = rng.uniform(np.log(prior.min_features), np.log(prior.max_features))
        p = round(float(np.exp(log_p)))
    else:
        p = int(num_features)
    p = max(p, 6)
    designs = prior_mod._load_design_split(prior.design_bank_path, prior.design_split)
    if family is not None:
        chosen = family if (family != "nemotron_design" or designs) else "sparse_oci"
    else:
        w = np.asarray(prior.family_weights, dtype=np.float64)
        if not designs:
            w[2] = 0.0
        w /= w.sum()
        chosen = str(rng.choice(DGP_FAMILIES, p=w))
    fn = {
        "reequation_calc": prior_mod._sample_reequation_calc,
        "tree_subgroup": prior_mod._sample_tree_subgroup,
        "causal_scm": prior_mod._sample_causal_scm,
        "interacting_clinical": prior_mod._sample_interacting_clinical,
        "universal_nonparametric": prior_mod._sample_universal_nonparametric,
        "informative_presence_ehr": prior_mod._sample_informative_presence_ehr,
        "sparse_oci": prior_mod._sample_sparse_oci,
    }
    if chosen == "nemotron_design":
        return prior_mod._sample_nemotron_design(n_total, p, prior, rng, designs)
    return fn[chosen](n_total, p, prior, rng)


def _same(a: dict, b: dict) -> bool:
    return all(np.array_equal(a[k], b[k], equal_nan=True) for k in STUDY_KEYS - {"meta"}) and a["meta"] == b["meta"]


def test_legacy_path_is_unchanged_without_a_library():
    assert PriorConfig() == PriorConfig(library_path=None)
    prior = _preset_prior()
    assert prior.library_path is None
    for seed in range(24):
        num = None if seed % 2 else (30, 80)[seed % 4 // 2]
        ref = _reference_legacy(seed, 90, num_features=num, prior=prior, family=None)
        assert _same(sample_tabular_study(seed, 90, num_features=num, prior=prior), ref), seed
    for i, fam in enumerate(DGP_FAMILIES):
        ref = _reference_legacy(500 + i, 80, num_features=40, prior=prior, family=fam)
        assert _same(sample_tabular_study(500 + i, 80, num_features=40, prior=prior, family=fam), ref), fam


def test_an_explicit_family_ignores_the_library():
    with_lib = _preset_prior(library_path=ROUND01_REL)
    without = _preset_prior()
    for i, fam in enumerate(DGP_FAMILIES):
        a = sample_tabular_study(900 + i, 70, num_features=30, prior=with_lib, family=fam)
        b = sample_tabular_study(900 + i, 70, num_features=30, prior=without, family=fam)
        assert _same(a, b), fam


def test_sample_tabular_study_delegates_to_the_library(lib):
    prior = _preset_prior(library_path=ROUND01_REL)
    small = 0
    for seed in range(60):
        st = sample_tabular_study(seed, 40, prior=prior)
        ref = sample_library_study(seed, 40, library=lib, prior=prior)
        assert _same(st, ref)
        small += st["X"].shape[1] < 6
    assert small > 0  # no P floor on the library path


# --- presets, train_args, resume ----------------------------------------------------------------

#: Resolved-preset hashes. The archived presets keep the hashes they had before the program
#: library and the small-P fixes existed (fields added since are left out at their defaults).
PRESET_HASHES = {
    "SparseTabularCausalPFN_2026-12-09": "eb794cd3587c246dce128025536552688f2c89598c4eaa54adc08b29e298e9bc",
    "SparseTabularCausalPFN_2026-12-08": "413fe9d7090434af8099570606d80e4ec19ac5ba0cfab01a4641ac3bf7494249",
    "SparseTabularCausalPFN_2026-11-29": "94e80110b2344d8932187e2a4052f82e1569c2f6764cf723c0a758e0cf801489",
}


def test_archived_preset_hashes_are_unchanged():
    for name, expected in PRESET_HASHES.items():
        assert preset_sha256(get_preset(name)) == expected, name
    assert set(PRESETS) == set(PRESET_HASHES) | {
        "SparseTabularCausalPFN",
        "SparseTabularCausalPFN_programs_round01",
        "SparseTabularCausalPFN_unified",
        "SparseTabularCausalPFN_round01_control",
    }


def test_round01_preset_is_the_production_recipe_plus_the_library_small_p_fixes_and_20k_contexts():
    new, base = get_preset("SparseTabularCausalPFN_programs_round01"), get_preset("SparseTabularCausalPFN_2026-12-09")
    assert new["run"]["steps"] == 45_000 and new["run"]["seed"] == 42
    assert {k: v for k, v in new["run"].items() if base["run"].get(k) != v} == {
        "context_size": 20_000, "eval_large_context_size": 20_000, "eval_large_studies": 8}
    assert new["run"]["min_context_size"] == 80
    assert {k for k in new["prior"] if new["prior"][k] != base["prior"][k]} == {"library_path"}
    assert new["prior"]["library_path"] == ROUND01_REL
    assert {k for k in new["model"] if new["model"][k] != base["model"][k]} == {"small_p_fixes"}
    assert new["model"]["small_p_fixes"] is True and new["prior"]["presence_modality_blocks"] is True


def _capture_training(monkeypatch) -> list[dict]:
    from oci.tabular_pfn import cli

    calls: list[dict] = []
    monkeypatch.setattr(cli, "run_tabular_training", lambda run_dir, steps, device, **kw: calls.append(
        {"run_dir": run_dir, "steps": steps, **kw}))
    return calls


def test_round01_preset_records_the_library_hash(monkeypatch, tmp_path, lib):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    main(["train", "--run-dir", str(tmp_path), "--preset", "SparseTabularCausalPFN_programs_round01",
          "--device", "cpu"])
    (call,) = calls
    assert call["prior"].library_path == ROUND01_REL and call["cfg"].small_p_fixes is True
    record = json.loads((tmp_path / "train_args.json").read_text())
    assert record["prior_library_sha256"] == lib.sha256
    assert record["prior"]["library_path"] == ROUND01_REL and record["differences_from_preset"] == {}
    assert record["prior_library"]["round"] == 1


def test_resume_refuses_a_changed_library(monkeypatch, tmp_path):
    from oci.tabular_pfn.cli import main

    lib_path = tmp_path / "round_x.json"
    shutil.copy(ROUND01, lib_path)
    calls = _capture_training(monkeypatch)
    run = tmp_path / "run"
    main(["train", "--run-dir", str(run), "--steps", "10", "--device", "cpu", "--prior-library", str(lib_path),
          "--col-dim", "32", "--study-width", "32", "--heads", "4"])
    assert calls[0]["prior"].library_path == str(lib_path)
    main(["resume", "--run-dir", str(run), "--steps", "10", "--device", "cpu"])
    assert calls[-1]["resume"]
    raw = json.loads(lib_path.read_text())
    raw["notes"] = raw["notes"] + " (edited)"
    lib_path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="refusing to resume"):
        main(["resume", "--run-dir", str(run), "--steps", "10", "--device", "cpu"])


def test_training_resume_refuses_a_checkpoint_with_another_library_hash(tmp_path):
    from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
    from oci.tabular_pfn.training import run_tabular_training, save_tabular_checkpoint

    lib_path = tmp_path / "lib.json"
    shutil.copy(ROUND01, lib_path)
    cfg = TabularModelConfig(col_dim=16, study_width=16, heads=2, study_layers=1, col_attn_layers=1, bins=9)
    prior = replace(PriorConfig(), library_path=str(lib_path))
    run = tmp_path / "run"
    save_tabular_checkpoint(run / "checkpoint.pt", SparseTabularCausalPFN(cfg), None, 3,
                            {"prior_library_sha256": "0" * 64}, prior)
    with pytest.raises(ValueError, match="refusing to resume"):
        run_tabular_training(run, 5, "cpu", resume=True, eval_every=0, save_every=0)
    saved = torch.load(run / "checkpoint.pt", weights_only=False)
    assert asdict(prior)["library_path"] == saved["prior"]["library_path"]


def test_round01_preset_passes_the_large_context_monitor(monkeypatch, tmp_path, lib):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    main(["train", "--run-dir", str(tmp_path), "--preset", "SparseTabularCausalPFN_programs_round01",
          "--device", "cpu"])
    (call,) = calls
    assert call["context_size"] == 20_000 and call["min_context_size"] == 80
    assert call["eval_large_context_size"] == 20_000 and call["eval_large_studies"] == 8


def test_resume_accepts_a_run_recorded_before_the_large_context_keys(monkeypatch, tmp_path):
    from oci.tabular_pfn.cli import main

    calls = _capture_training(monkeypatch)
    run = tmp_path / "run"
    main(["train", "--run-dir", str(run), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu"])
    path = run / "train_args.json"
    record = json.loads(path.read_text())
    for key in ("eval_large_context_size", "eval_large_studies"):
        del record["run"][key]
    path.write_text(json.dumps(record))
    main(["resume", "--run-dir", str(run), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu"])
    assert calls[-1]["resume"] and calls[-1]["eval_large_studies"] == 0
    with pytest.raises(SystemExit, match="resume settings differ"):
        main(["resume", "--run-dir", str(run), "--preset", "SparseTabularCausalPFN_2026-12-09", "--device", "cpu",
              "--eval-large-context-size", "5000", "--eval-large-studies", "2"])


def test_large_context_monitor_seeds_are_disjoint_selection_seeds():
    from oci.tabular_pfn.training import (
        SMALL_P_MONITOR_STUDIES,
        large_context_monitor_seeds,
        selection_episode_seeds,
        small_p_monitor_seeds,
    )

    large = large_context_monitor_seeds(8)
    assert len(large) == 8 and all(s % 2 == 1 for s in large)
    assert not set(large) & set(selection_episode_seeds(64))
    assert not set(large) & set(small_p_monitor_seeds(SMALL_P_MONITOR_STUDIES))
    with pytest.raises(ValueError):
        large_context_monitor_seeds(0)
    with pytest.raises(ValueError):
        large_context_monitor_seeds(129)


def test_large_context_monitor_must_be_set_with_both_keys(tmp_path):
    from oci.tabular_pfn.training import run_tabular_training

    with pytest.raises(ValueError, match="set together"):
        run_tabular_training(tmp_path / "run", 1, "cpu", eval_large_context_size=1000)
