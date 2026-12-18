"""Program-prior integration in Stage 3 (MultimodalTabularPFN) and Stream-B.

* ``causal_programs.binding.bind_to_records``: compatible, distinct, validated bindings, and a
  clear error when the records cannot host the program;
* Stream-B library mechanisms (``sample_informative_presence_episode(library=...)``): valid
  episodes with ``true_ite = p1 - p0``, recorded ``mechanism_source``/``program_sha256``, and a
  built-in path that is bit-identical with and without a library;
* tabular replay drawing from the round's library (``PriorConfig.library_path``);
* ``--init-from`` full Stage-3 warm starts (weights loaded, fresh optimizer, shape refusals);
* Stage 3's conditioning under the tabular head's ``small_p_fixes`` (equal to
  ``SparseTabularCausalPFN.condition``/``query`` at P = 1-3; unchanged when the flag is off);
* the ``MultimodalTabularPFN_programs_round01`` preset and unchanged archived preset hashes;
* refusal to resume with a changed library file;
* ``scripts/train_programs_round.sh`` syntax and argument checks.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

import causal_programs as cp
from causal_programs.binding import BindingError, bind_to_records, record_requires
from oci.longitudinal import multimodal_pfn
from oci.longitudinal.multimodal_pfn import (
    ExplicitFeatureConfig,
    MultimodalPFNConfig,
    MultimodalTabularPFN,
    _mixed_episode_worker,
    load_multimodal_pfn_run,
    save_multimodal_pfn_checkpoint,
    train_multimodal_pfn,
)
from oci.longitudinal.multimodal_pfn_presets import PRESETS, get_preset, preset_sha256
from oci.tabular_pfn.model import SparseTabularCausalPFN, TabularModelConfig
from oci.tabular_pfn.presets import get_preset as get_tabular_preset
from oci.tabular_pfn.prior import PriorConfig
from oci.tabular_pfn.training import save_tabular_checkpoint
from synthetic_data.longitudinal import (
    library_record_columns,
    sample_informative_presence_episode,
)
from tests.test_multimodal_pfn import _make_tiny_bert, _tiny_v4_config

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = REPO_ROOT / "scripts" / "train_programs_round.sh"
DEFAULT_GRAMMAR = cp.Grammar.from_json(cp.DEFAULT_GRAMMAR_PATH)


# --------------------------------------------------------------------------
# Binding
# --------------------------------------------------------------------------


def _program(columns, treatment, outcome, effect, *, regime="benefit", cell="primary"):
    targets = {"treat_rate": 0.4, "control_risk": 0.3, "regime": regime}
    if regime != "null":
        targets["effect_size"] = 0.5
    return {
        "schema": "causal_program_v1",
        "kind": "tabular",
        "cell": cell,
        "columns": columns,
        "treatment": treatment,
        "outcome": outcome,
        "effect": effect,
        "link": "logit",
        "targets": targets,
        "meta": {"tag": "binding_test"},
    }


def _col(name, level=None):
    node = {"op": "col", "name": name}
    if level is not None:
        node["level"] = level
    return node


MIXED_PROGRAM = _program(
    [
        {"name": "age", "type": "continuous_gaussian", "role": "confounder"},
        {"name": "visits", "type": "count", "role": "confounder"},
        {"name": "ecog", "type": "ordinal", "role": "prognostic", "levels": 4},
        {"name": "egfr", "type": "binary", "role": "modifier", "prevalence": 0.2},
        {"name": "site", "type": "categorical", "role": "dual", "levels": 4},
        {"name": "junk", "type": "binary", "role": "noise"},
    ],
    {"op": "wsum", "terms": [{"w": 1.0, "e": _col("age")}, {"w": -0.5, "e": _col("visits")},
                             {"w": 0.5, "e": _col("site", 2)}]},
    {"op": "wsum", "terms": [{"w": 1.0, "e": _col("age")}, {"w": 1.0, "e": _col("visits")},
                             {"w": 0.5, "e": {"op": "missing", "name": "ecog"}},
                             {"w": 0.5, "e": _col("site", 2)}]},
    {"op": "add", "args": [_col("egfr"), {"op": "step", "q": 0.5, "arg": _col("site", 1)}]},
)

RECORD_COLUMNS = {
    **{f"c{i}": {"type": "continuous", "heavy_tailed": i == 0} for i in range(3)},
    "n0": {"type": "count", "heavy_tailed": True},
    "o0": {"type": "ordinal", "heavy_tailed": False},
    **{f"b{i}": {"type": "binary", "heavy_tailed": False} for i in range(4)},
}


def _records(n=200, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, spec in RECORD_COLUMNS.items():
        if spec["type"] == "binary":
            out[name] = (rng.random(n) < 0.35).astype(float)
        elif spec["type"] == "count":
            out[name] = rng.poisson(2.0, n).astype(float)
        elif spec["type"] == "ordinal":
            out[name] = rng.integers(0, 5, n).astype(float)
        else:
            out[name] = rng.lognormal(0.0, 1.0, n) if spec["heavy_tailed"] else rng.standard_normal(n)
    out["o0"][rng.random(n) < 0.2] = np.nan
    return out


def test_binding_maps_compatible_distinct_columns_and_validates():
    bound = bind_to_records(MIXED_PROGRAM, RECORD_COLUMNS, np.random.default_rng(3))
    cp.validate(bound, observed_columns=list(RECORD_COLUMNS))
    assert bound["kind"] == "record" and bound["cell"] == "primary"
    assert bound["link"] == "logit" and bound["targets"]["regime"] == "benefit"
    records = bound["meta"]["binding"]
    # Read units: age, visits, ecog, egfr, site=1, site=2; the unread noise column is not bound.
    assert [(r["source"], r["level"]) for r in records] == [
        ("age", None), ("visits", None), ("ecog", None), ("egfr", None), ("site", 1), ("site", 2)
    ]
    targets = [r["column"] for r in records]
    assert len(set(targets)) == len(targets)
    for rec in records:
        ttype = RECORD_COLUMNS[rec["column"]]["type"]
        if rec["declared_type"] in ("binary", "categorical"):
            assert ttype == "binary"
        else:
            assert ttype in ("continuous", "count", "ordinal")
    assert bound["meta"]["source_program_sha256"] == cp.program_sha256(MIXED_PROGRAM)
    assert bound["meta"]["tag"] == "binding_test"
    # Expressions read only bound names; categorical level reads became plain binary reads.
    reads = {name for slot in ("treatment", "outcome", "effect")
             for _, name in cp.expr.iter_refs(bound[slot])}
    assert reads == set(targets)
    assert "level" not in json.dumps(bound["treatment"])
    # requires carries the records' heavy-tailed flags.
    for entry in bound["requires"]:
        name = entry if isinstance(entry, str) else entry["name"]
        assert (not isinstance(entry, str)) == RECORD_COLUMNS[name]["heavy_tailed"]
    assert sorted(record_requires(bound)) == sorted(targets)
    # The ecog missingness read follows ecog's binding.
    ecog_col = next(r["column"] for r in records if r["source"] == "ecog")
    assert {"op": "missing", "name": ecog_col} in [t["e"] for t in bound["outcome"]["terms"]]


def test_binding_is_deterministic_and_simulates_on_the_records():
    a = bind_to_records(MIXED_PROGRAM, RECORD_COLUMNS, np.random.default_rng(11))
    b = bind_to_records(MIXED_PROGRAM, RECORD_COLUMNS, np.random.default_rng(11))
    assert a == b
    sim = cp.simulate_on_records(a, _records(), np.random.default_rng(5), observed_columns=list(RECORD_COLUMNS))
    assert np.allclose(sim["true_ite"], sim["true_y1"] - sim["true_y0"])
    assert sim["t"].shape == sim["y"].shape == (200,)
    assert ((sim["true_propensity"] >= 0.03 - 1e-12) & (sim["true_propensity"] <= 0.97 + 1e-12)).all()
    seen = {tuple(r["column"] for r in bind_to_records(MIXED_PROGRAM, RECORD_COLUMNS,
                                                       np.random.default_rng(s))["meta"]["binding"])
            for s in range(12)}
    assert len(seen) > 1  # the generator chooses among compatible columns


def test_binding_unreferenced_columns_and_null_regime():
    full = bind_to_records(MIXED_PROGRAM, RECORD_COLUMNS, np.random.default_rng(0), bind_unreferenced=True)
    assert "junk" in [r["source"] for r in full["meta"]["binding"]]
    assert len(full["requires"]) == 7
    null = copy.deepcopy(MIXED_PROGRAM)
    null["targets"] = {"treat_rate": 0.4, "control_risk": 0.3, "regime": "null"}
    bound = bind_to_records(null, RECORD_COLUMNS, np.random.default_rng(0))
    assert bound["effect"] == {"op": "const", "value": 0.0}
    assert "egfr" not in [r["source"] for r in bound["meta"]["binding"]]


def test_binding_refuses_infeasible_latent_and_record_programs():
    few = {"c0": {"type": "continuous", "heavy_tailed": False}, "b0": {"type": "binary", "heavy_tailed": False}}
    with pytest.raises(BindingError, match="not enough compatible record columns"):
        bind_to_records(MIXED_PROGRAM, few, np.random.default_rng(0))
    assert issubclass(BindingError, cp.ProgramError)
    latent = _program(
        [{"name": "u", "type": "continuous_gaussian", "role": "latent"},
         {"name": "x", "type": "continuous_gaussian", "role": "confounder"}],
        {"op": "add", "args": [_col("u"), _col("x")]}, _col("x"), {"op": "const", "value": 0.0},
        cell="secondary_latent",
    )
    with pytest.raises(BindingError, match="latent"):
        bind_to_records(latent, RECORD_COLUMNS, np.random.default_rng(0))
    table_kind = bind_to_records(MIXED_PROGRAM, RECORD_COLUMNS, np.random.default_rng(0))
    with pytest.raises(cp.ProgramError, match="kind 'tabular'"):
        bind_to_records(table_kind, RECORD_COLUMNS, np.random.default_rng(0))
    with pytest.raises(cp.ProgramError, match="type must be one of"):
        bind_to_records(MIXED_PROGRAM, {"c0": {"type": "float"}}, np.random.default_rng(0))


def test_binding_module_stays_numpy_only():
    src = (REPO_ROOT / "causal_programs" / "binding.py").read_text(encoding="utf-8")
    for banned in ("import oci", "from oci", "heldout_bench", "synthetic_data", "import torch", "pandas"):
        assert banned not in src


# --------------------------------------------------------------------------
# Stream-B library mechanisms
# --------------------------------------------------------------------------


def _rows_digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


# Digests of episodes generated before library mechanisms existed (60 patients, no design).
_BUILTIN_GOLDEN = {
    (42, 1, 1, False): "8c9249a0cff96c04511c48485809f4b7f8f9a5a106109674413a7d1ec196027a",
    (13, 4, 4, True): "d634359838b74ad7e938582ac12c0baa5f792bd14e82bf3225a5f3cd19920ef8",
}


def _grammar_sampler(record=None):
    def sampler(rng):
        prog = cp.sample_program(DEFAULT_GRAMMAR, rng)
        if record is not None:
            record.append(prog)
        return prog

    return sampler


@pytest.mark.parametrize("key", sorted(_BUILTIN_GOLDEN))
def test_builtin_stream_b_is_bit_identical_with_and_without_a_library(key):
    seed, step, micro, held_out = key
    base_rows, base_prov = sample_informative_presence_episode(None, seed, step, 60, micro_step=micro,
                                                               held_out=held_out)
    assert _rows_digest(base_rows) == _BUILTIN_GOLDEN[key]
    assert base_prov["mechanism_source"] == "builtin" and base_prov["program_sha256"] is None
    # A library whose per-episode draw says built-in leaves every draw unchanged.
    rows, prov = sample_informative_presence_episode(None, seed, step, 60, micro_step=micro, held_out=held_out,
                                                     library=_grammar_sampler(), library_prob=1e-12)
    assert _rows_digest(rows) == _BUILTIN_GOLDEN[key]
    assert prov == base_prov
    assert prov["patient_seed"] % 2 == (1 if held_out else 0)


@pytest.mark.parametrize("modalities", [None, ("labs",), ("notes", "pros")])
def test_library_stream_b_episode_is_valid_and_recorded(modalities):
    drawn: list[dict] = []
    n = 80
    rows, prov = sample_informative_presence_episode(None, 5, 2, n, micro_step=1, active_modalities=modalities,
                                                     library=_grammar_sampler(drawn), library_prob=1.0)
    builtin_rows, _ = sample_informative_presence_episode(None, 5, 2, n, micro_step=1, active_modalities=modalities)
    assert prov["mechanism_source"] == "library"
    assert prov["presence_role_mode"] == "library"
    assert prov["program_sha256"] == cp.program_sha256(drawn[prov["library_attempts"] - 1])
    assert len(prov["bound_program_sha256"]) == 64
    assert len(rows) == n
    t = np.array([r["treatment_indicator"] for r in rows])
    y = np.array([r["outcome_indicator"] for r in rows])
    e = np.array([r["true_treatment_prob"] for r in rows])
    y0 = np.array([r["true_y0"] for r in rows])
    y1 = np.array([r["true_y1"] for r in rows])
    ite = np.array([r["true_ite"] for r in rows])
    assert set(np.unique(t)) <= {0, 1} and set(np.unique(y)) <= {0, 1}
    assert np.allclose(ite, y1 - y0) and np.allclose(ite, [r["true_ite_prob"] for r in rows])
    assert np.allclose([r["true_outcome_prob"] for r in rows], np.where(t == 1, y1, y0))
    assert ((e >= 0.03 - 1e-9) & (e <= 0.97 + 1e-9)).all()
    assert ((y0 >= 0) & (y0 <= 1) & (y1 >= 0) & (y1 <= 1)).all()
    # Patients and modalities are the built-in episode's; only T, Y, and true_* differ.
    for a, b in zip(rows, builtin_rows):
        for k in ("notes", "labs", "vitals", "encounters", "pros", "clinical_text", "patient_id"):
            assert a.get(k) == b.get(k)
    # Bound columns come from the active modalities only.
    active = set(modalities) if modalities else set(prov["active_modalities"])
    prefixes = {"labs": ("lab.", "pres.lab_"), "vitals": ("vital.", "pres.vital_"),
                "pros": ("pro.", "pres.pro_", "pres.has_pro_modality"),
                "encounters": ("enc.", "pres.enc_", "pres.ed_", "pres.inpatient_"),
                "notes": ("note.", "finding.", "pres.note_")}
    allowed = tuple(p for s in active for p in prefixes[s]) + (("pres.cross_modal", "pres.n_modalities")
                                                              if len(active) >= 2 else ())
    assert all(c.startswith(allowed) for c in prov["program_columns"]), prov["program_columns"]


def test_library_record_columns_types_and_missingness():
    clin = [{"lab.hgb.last": 10.5 + 0.37 * i, "finding.x": float(i % 2), "note.latest_ecog": float(i % 3)}
            for i in range(20)]
    for d in clin[:5]:
        del d["lab.hgb.last"]
    pres = [{"pres.lab_count_180": float(i * 3), "pres.const": 1.0} for i in range(20)]
    records, cols = library_record_columns(clin, pres)
    assert "pres.const" not in cols
    assert cols["finding.x"]["type"] == "binary"
    assert cols["note.latest_ecog"]["type"] == "ordinal"
    assert cols["pres.lab_count_180"] == {"type": "count", "heavy_tailed": True}
    assert cols["lab.hgb.last"]["type"] == "continuous"
    assert np.isnan(records["lab.hgb.last"][:5]).all() and np.isfinite(records["lab.hgb.last"][5:]).all()


def test_unbindable_library_programs_fall_back_to_builtin():
    wide = _program([{"name": f"b{i}", "type": "binary", "role": "confounder"} for i in range(400)],
                    {"op": "wsum", "terms": [{"w": 1.0, "e": _col(f"b{i}")} for i in range(400)]},
                    _col("b0"), {"op": "const", "value": 0.0}, regime="harm")
    calls = []

    def sampler(rng):
        calls.append(1)
        return wide

    rows, prov = sample_informative_presence_episode(None, 42, 1, 60, micro_step=1, library=sampler, library_prob=1.0)
    assert len(calls) == 8
    assert prov["mechanism_source"] == "builtin" and prov["library_fallback"] is True
    assert _rows_digest(rows) == _BUILTIN_GOLDEN[(42, 1, 1, False)]


def test_library_arguments_are_checked():
    with pytest.raises(ValueError, match="library_prob"):
        sample_informative_presence_episode(None, 1, 1, 10, library=_grammar_sampler(), library_prob=1.5)
    with pytest.raises(ValueError, match="needs a library"):
        sample_informative_presence_episode(None, 1, 1, 10, library_prob=0.5)
    with pytest.raises(TypeError, match="library must be"):
        sample_informative_presence_episode(None, 1, 1, 10, library="not a sampler", library_prob=0.5)
    _, prov = sample_informative_presence_episode(None, 3, 1, 40, library=DEFAULT_GRAMMAR, library_prob=1.0)
    assert prov["mechanism_source"] == "library"


# --------------------------------------------------------------------------
# Library files and Stage-3 wiring
# --------------------------------------------------------------------------


def _write_library(path: Path, *, stream_b: float = 0.5, notes: str = "test library") -> Path:
    grammar = json.loads(Path(cp.DEFAULT_GRAMMAR_PATH).read_text(encoding="utf-8"))
    payload = {
        "schema": "prior_library_v1",
        "round": 1,
        "name": "programs_test",
        "grammar": grammar,
        "small_p": {"p_le_5": 0.15, "p_le_10": 0.30},
        "stream_b": {"library_prob": stream_b},
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


def test_worker_passes_the_library_to_stream_b_and_tabular_replay(tmp_path, monkeypatch):
    program_prior = pytest.importorskip("oci.tabular_pfn.program_prior")
    lib_path = _write_library(tmp_path / "round_01.json")
    sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
    _, rows, prov = _mixed_episode_worker(
        ("multimodal_presence", None, 9, 3, 50, 1, None, False, (str(lib_path), sha), 1.0)
    )
    assert prov["mechanism_source"] == "library" and len(rows) == 50
    _, rows0, prov0 = _mixed_episode_worker(("multimodal_presence", None, 9, 3, 50, 1, None, False, None, 0.0))
    _, rows_legacy, _ = _mixed_episode_worker(("multimodal_presence", None, 9, 3, 50, 1, None))
    assert prov0["mechanism_source"] == "builtin" and _rows_digest(rows0) == _rows_digest(rows_legacy)
    with pytest.raises(RuntimeError, match="SHA-256"):
        _mixed_episode_worker(("multimodal_presence", None, 9, 3, 50, 1, None, False, (str(lib_path), "0" * 64), 1.0))

    seen = []
    real = multimodal_pfn.sample_tabular_study

    def spy(seed, n, *, num_features=None, prior=None, **kw):
        seen.append(prior.library_path)
        return real(seed, n, num_features=num_features, prior=prior, **kw)

    monkeypatch.setattr(multimodal_pfn, "sample_tabular_study", spy)
    prior_dict = {**dataclasses.asdict(PriorConfig(design_split="train")), "library_path": str(lib_path)}
    kind, ep, _ = _mixed_episode_worker(("tabular", 2, 40, 8, 12, prior_dict))
    assert kind == "tabular" and seen == [str(lib_path)]
    assert ep["X"].shape[0] == 48 and np.isfinite(ep["true_ite"]).all()
    assert program_prior.load_library(lib_path).sha256 == sha


def _tiny_mm_cfg(**over):
    base = {
        "learned_temporal_dim": 6,
        "event_width": 32,
        "event_layers": 1,
        "event_heads": 4,
        "enable_note_numeric_stream": True,
        "note_hidden_dim": 32,
        "note_numeric_queries": 4,
        "enable_text_adapter": True,
        "text_adapter_bottleneck": 16,
    }
    base.update(over)
    return MultimodalPFNConfig(**base)


_TINY_FEAT = ExplicitFeatureConfig(sent_km_k=6, num_km_k=6, lex_svd_dim=0, lex_tfidf_dim=12,
                                   use_balanced_sentences=True, sent_batch_size=16, sent_max_length=48)


def _tiny_setup(tmp_path, *, with_backbone=False):
    backbone, tok, b_dir = _make_tiny_bert(tmp_path)
    tab_dir = tmp_path / "tab_init"
    torch.manual_seed(5)
    save_tabular_checkpoint(tab_dir / "checkpoint.pt", SparseTabularCausalPFN(_tiny_v4_config()), None, 10,
                            {"mock": True}, PriorConfig(design_split="train"))
    return (backbone, tok, b_dir, tab_dir) if with_backbone else (b_dir, tab_dir)


def _common_kwargs(run_dir, tab_dir, b_dir, **over):
    kw = {
        "run_dir": run_dir,
        "tabular_init_dir": tab_dir,
        "backbone_path": b_dir,
        "design_bank_path": None,
        "model_cfg": _tiny_mm_cfg(),
        "feature_cfg": _TINY_FEAT,
        "steps": 1,
        "grad_accum_steps": 2,
        "multimodal_prob": 0.0,
        "min_context_size": 16,
        "context_size": 20,
        "query_size": 6,
        "tabular_min_context": 16,
        "tabular_max_context": 20,
        "tabular_query_size": 6,
        "tabular_min_features": 8,
        "tabular_max_features": 12,
        "temporal_lr": 0.0,
        "tabular_lr": 0.0,
        "anchor_weight": 1e-4,
        "warmup_steps": 1,
        "save_every": 1,
        "eval_every": 0,
        "eval_studies": 0,
        "tabular_eval_studies": 0,
        "eval_step_zero": False,
        "seed": 7,
        "precision": "fp32",
        "num_workers": 0,
        "device": "cpu",
        "resume": False,
    }
    kw.update(over)
    return kw


def test_training_jobs_carry_the_library(tmp_path, monkeypatch):
    pytest.importorskip("oci.tabular_pfn.program_prior")
    b_dir, tab_dir = _tiny_setup(tmp_path)
    lib_path = _write_library(tmp_path / "lib" / "round_01.json")
    sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
    captured = []

    class _Stop(Exception):
        pass

    class _Capture:
        def __init__(self, jobs, **kw):
            self._jobs = jobs

        def __enter__(self):
            for _ in range(8):
                captured.append(next(self._jobs))
            raise _Stop

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(multimodal_pfn, "_MixedEpisodePrefetcher", _Capture)
    with pytest.raises(_Stop):
        train_multimodal_pfn(**_common_kwargs(
            tmp_path / "run", tab_dir, b_dir, steps=4, grad_accum_steps=4, multimodal_prob=0.5,
            use_informative_presence_stream=True, prior_library=lib_path, stream_b_library_prob=0.5,
        ))
    tab_jobs = [job for _, job in captured if job[0] == "tabular"]
    mm_jobs = [job for _, job in captured if job[0] == "multimodal_presence"]
    assert tab_jobs and mm_jobs
    assert all(job[5]["library_path"] == str(lib_path.resolve()) for job in tab_jobs)
    # The job carries the clinical input switches, the actual context
    # count (six further query patients) and the preselected endpoint.
    assert all(job[7:] == (False, (str(lib_path.resolve()), sha), 0.5,
                           False, 0.0, job[4] - 6, "binary") for job in mm_jobs)
    with pytest.raises(ValueError, match="requires prior_library"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "run2", tab_dir, b_dir, use_informative_presence_stream=True,
                                              stream_b_library_prob=0.5))
    with pytest.raises(ValueError, match="use_informative_presence_stream"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "run3", tab_dir, b_dir, prior_library=lib_path,
                                              stream_b_library_prob=0.5))



def test_simulated_max_context_caps_stream_b_contexts(tmp_path, monkeypatch):
    b_dir, tab_dir = _tiny_setup(tmp_path)

    class _Stop(Exception):
        pass

    def capture(cap):
        captured = []

        class _Capture:
            def __init__(self, jobs, **kw):
                self._jobs = jobs

            def __enter__(self):
                for _ in range(16):
                    captured.append(next(self._jobs))
                raise _Stop

            def __exit__(self, *exc):
                return False

        monkeypatch.setattr(multimodal_pfn, "_MixedEpisodePrefetcher", _Capture)
        with pytest.raises(_Stop):
            train_multimodal_pfn(**_common_kwargs(
                tmp_path / f"run_{cap}", tab_dir, b_dir, steps=8, grad_accum_steps=2, multimodal_prob=1.0,
                min_context_size=16, context_size=400, use_informative_presence_stream=True,
                simulated_max_context=cap,
            ))
        return [meta[2] for meta, job in captured if job[0] == "multimodal_presence"]

    uncapped, capped = capture(None), capture(20)
    assert len(uncapped) == len(capped) == 16
    assert max(uncapped) > 20 and all(16 <= n <= 20 for n in capped)

def test_resume_refuses_a_changed_library(tmp_path):
    pytest.importorskip("oci.tabular_pfn.program_prior")
    b_dir, tab_dir = _tiny_setup(tmp_path)
    lib_path = _write_library(tmp_path / "lib" / "round_01.json")
    run = tmp_path / "run"
    train_multimodal_pfn(**_common_kwargs(run, tab_dir, b_dir, prior_library=lib_path))
    _, saved = load_multimodal_pfn_run(run, device="cpu")
    assert saved["settings"]["prior_library_sha256"] == hashlib.sha256(lib_path.read_bytes()).hexdigest()
    assert saved["prior"]["library_path"] == str(lib_path.resolve())
    _write_library(lib_path, notes="edited after the freeze")
    with pytest.raises(ValueError, match="prior_library_sha256"):
        train_multimodal_pfn(**_common_kwargs(run, tab_dir, b_dir, prior_library=lib_path, steps=2, resume=True))
    with pytest.raises(ValueError, match="prior_library_sha256"):
        train_multimodal_pfn(**_common_kwargs(run, tab_dir, b_dir, steps=2, resume=True))


def test_init_from_warm_starts_every_weight_with_a_fresh_optimizer(tmp_path):
    backbone, tok, b_dir, tab_dir = _tiny_setup(tmp_path, with_backbone=True)
    torch.manual_seed(17)
    src_model = MultimodalTabularPFN(backbone, tok, SparseTabularCausalPFN(_tiny_v4_config()), _tiny_mm_cfg(),
                                     _TINY_FEAT, backbone_path=str(b_dir))
    with torch.no_grad():
        for p in src_model.temporal_encoder.parameters():
            p.add_(0.01)
        for p in src_model.tabular_head.parameters():
            p.add_(0.02)
    params = [p for p in src_model.tabular_head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    sum(p.sum() for p in params).backward()
    for _ in range(3):
        opt.step()
    src_dir = tmp_path / "source_stage3"
    save_multimodal_pfn_checkpoint(src_dir / "checkpoint.pt", src_model, opt, None, 77, {"mock": True},
                                   PriorConfig(design_split="train"))
    src_tab = {k: v.clone() for k, v in src_model.tabular_head.state_dict().items()}
    src_temp = {k: v.clone() for k, v in src_model.temporal_encoder.state_dict().items()}

    run = tmp_path / "warm"
    train_multimodal_pfn(**_common_kwargs(run, tab_dir, b_dir, init_from=src_dir))
    model, saved = load_multimodal_pfn_run(run, device="cpu")
    for k, v in src_tab.items():
        assert torch.equal(model.tabular_head.state_dict()[k], v), k
    for k, v in src_temp.items():
        assert torch.equal(model.temporal_encoder.state_dict()[k], v), k
    info = saved["settings"]["init_info"]
    assert info["init_from"] == str(src_dir / "checkpoint.pt") and info["init_from_step"] == 77
    assert info["init_from_sha256"] == hashlib.sha256((src_dir / "checkpoint.pt").read_bytes()).hexdigest()
    steps_seen = {int(s["step"]) for s in saved["optimizer"]["state"].values()}
    assert steps_seen == {1}  # fresh optimizer: one step, not the source's 3 + 1
    assert saved["step"] == 1

    # Without --tabular-init-dir the head configuration comes from the source checkpoint.
    run_b = tmp_path / "warm_no_tab"
    train_multimodal_pfn(**_common_kwargs(run_b, None, b_dir, init_from=src_dir / "checkpoint.pt"))
    model_b, saved_b = load_multimodal_pfn_run(run_b, device="cpu")
    assert saved_b["settings"]["init_info"]["tabular_init_dir"] is None
    assert all(torch.equal(model_b.tabular_head.state_dict()[k], v) for k, v in src_tab.items())

    # New head, old encoder: the head (and its anchor) from tabular_init_dir, the temporal
    # encoder from the source.
    from oci.tabular_pfn.training import load_tabular_run

    new_head, _ = load_tabular_run(tab_dir, device="cpu", prefer_best=False)
    new_tab = {k: v.clone() for k, v in new_head.state_dict().items()}
    assert any(not torch.equal(new_tab[k], v) for k, v in src_tab.items())
    run_c = tmp_path / "new_head_old_encoder"
    train_multimodal_pfn(**_common_kwargs(run_c, tab_dir, b_dir, init_from=src_dir, init_from_head="tabular_init_dir"))
    model_c, saved_c = load_multimodal_pfn_run(run_c, device="cpu")
    assert all(torch.equal(model_c.tabular_head.state_dict()[k], v) for k, v in new_tab.items())
    assert all(torch.equal(model_c.temporal_encoder.state_dict()[k], v) for k, v in src_temp.items())
    assert saved_c["settings"]["init_info"]["init_from_head"] == "tabular_init_dir"
    with pytest.raises(ValueError, match="needs both init_from and tabular_init_dir"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "w", None, b_dir, init_from=src_dir,
                                              init_from_head="tabular_init_dir"))
    with pytest.raises(ValueError, match="init_from_head must be"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "v", tab_dir, b_dir, init_from=src_dir, init_from_head="x"))

    # Resume needs the same source; another one is refused.
    train_multimodal_pfn(**_common_kwargs(run, tab_dir, b_dir, init_from=src_dir, steps=2, resume=True))
    with pytest.raises(ValueError, match="init_from_sha256"):
        train_multimodal_pfn(**_common_kwargs(run, tab_dir, b_dir, steps=3, resume=True))

    # Shape-incompatible sources are refused clearly.
    with pytest.raises(ValueError, match="temporal encoder weights do not fit"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "bad_temp", tab_dir, b_dir, init_from=src_dir,
                                              model_cfg=_tiny_mm_cfg(learned_temporal_dim=8)))
    wide_tab = tmp_path / "tab_wide"
    save_tabular_checkpoint(wide_tab / "checkpoint.pt",
                            SparseTabularCausalPFN(dataclasses.replace(_tiny_v4_config(), col_dim=48)),
                            None, 1, {}, PriorConfig(design_split="train"))
    with pytest.raises(ValueError, match="tabular head weights do not fit"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "bad_tab", wide_tab, b_dir, init_from=src_dir))
    with pytest.raises(ValueError, match="mutually exclusive"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "x", tab_dir, b_dir, init_from=src_dir,
                                              structured_init_dir=tmp_path))
    with pytest.raises(FileNotFoundError, match="no Stage-3 checkpoint"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "y", tab_dir, b_dir, init_from=tmp_path / "missing"))
    with pytest.raises(ValueError, match="needs tabular_init_dir or init_from"):
        train_multimodal_pfn(**_common_kwargs(tmp_path / "z", None, b_dir))


# --------------------------------------------------------------------------
# Small-P fixes in Stage 3's conditioning
# --------------------------------------------------------------------------


def _small_p_head_config(small_p: bool) -> TabularModelConfig:
    """The round-1 tabular recipe (v3/v4/v5, exact LOO, X^2 fix) at a CPU-test width."""
    model = get_tabular_preset("SparseTabularCausalPFN_programs_round01")["model"]
    return TabularModelConfig(**{
        **model,
        "col_dim": 32, "study_width": 32, "study_layers": 2, "col_attn_layers": 1, "heads": 4,
        "bins": 17, "top_k_nuis": 24, "top_k_cate": 16, "attn_slots": 12, "pair_top_k": 8,
        "epi_pair_k": 10, "ridge_grid_size": 5, "small_p_fixes": small_p,
    })


def _small_p_inputs(p_exp: int, d_l: int, *, seed: int = 5, n_ctx: int = 48, n_q: int = 10):
    """Columns: constant when observed but sometimes missing, binary, continuous (first ``p_exp``)."""
    rng = np.random.default_rng(seed)

    def table(n):
        present = rng.random(n) > 0.35
        cols = [np.where(present, 1.0, np.nan), rng.integers(0, 2, n).astype(float), rng.normal(size=n)]
        return np.stack(cols[:p_exp], axis=1), present

    X_ctx, present = table(n_ctx)
    X_q, _ = table(n_q)
    t = rng.integers(0, 2, n_ctx)
    t[:2], t[2:4] = 0, 1
    y = (rng.random(n_ctx) < np.where(present, 0.7, 0.25)).astype(float)
    def as_t(a, **kw):
        return torch.tensor(a, dtype=torch.float32, **kw)

    return (as_t(X_ctx), as_t(rng.normal(size=(n_ctx, d_l)), requires_grad=True), as_t(t), as_t(y),
            as_t(X_q), as_t(rng.normal(size=(n_q, d_l)), requires_grad=True))


def _small_p_model(tmp_path, head_cfg, state=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    backbone, tok, _ = _make_tiny_bert(tmp_path)
    torch.manual_seed(11)
    head = SparseTabularCausalPFN(head_cfg).eval()
    if state is not None:
        head.load_state_dict(state)
    mm_cfg = MultimodalPFNConfig(learned_temporal_dim=4, event_width=32, event_layers=1, event_heads=4,
                                 always_screen_learned_cols=False)
    return MultimodalTabularPFN(backbone, tok, head, mm_cfg, multimodal_pfn.EXPLICIT_FEATURE_PRESETS["struct_only"]).eval()


def _memory_tensors(mem):
    out = {}
    for f in dataclasses.fields(mem):
        v = getattr(mem, f.name)
        if isinstance(v, torch.Tensor):
            out[f.name] = v.detach()
        elif f.name == "attn_memories":
            out.update({f"attn_memories[{i}]": m.detach() for i, m in enumerate(v)})
        elif f.name in ("n_ctx", "n_features"):
            out[f.name] = torch.tensor(v)
    return out


@pytest.mark.parametrize("p_exp", [1, 2, 3])
def test_stage3_conditioning_matches_the_tabular_head_with_small_p_fixes(tmp_path, p_exp):
    model = _small_p_model(tmp_path, _small_p_head_config(True))
    Xc, Zc, t, y, Xq, Zq = _small_p_inputs(p_exp, d_l=0)
    with torch.no_grad():
        ol, pl, _, mem = model._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)
        mem_ref, scale = model.tabular_head.condition(Xc, t, y)
        ol_ref, pl_ref = model.tabular_head.query(Xq, mem_ref, scale)
    got, ref = _memory_tensors(mem), _memory_tensors(mem_ref)
    assert got.keys() == ref.keys()
    for name in ref:
        assert torch.equal(got[name], ref[name]), name
    assert torch.equal(ol, ol_ref) and torch.equal(pl, pl_ref)
    # With autograd on (training), the conditioning is unchanged; only the study transformer's
    # attention kernels may differ in the last float bits
    ol_g, _, _, mem_g = model._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)
    got_g = _memory_tensors(mem_g)
    for name in ref:
        if not name.startswith("attn_memories"):
            assert torch.equal(got_g[name], ref[name]), name
    assert torch.allclose(ol_g.detach(), ol_ref, atol=1e-5)
    # The fixes are exercised: the presence-only column stays active, a binary column has no X_sat
    assert not mem.valid_col[0] and mem.active_col[0]
    if p_exp >= 2:
        assert not mem.xsat_valid[1]
    if p_exp == 3:
        assert mem.xsat_valid[2]
    # A head that queries the hybrid memory reproduces the hybrid predictions
    with torch.no_grad():
        ol_q, pl_q = model.tabular_head.query(Xq, mem, scale)
    assert torch.equal(ol_q, ol_ref) and torch.equal(pl_q, pl_ref)


def test_stage3_conditioning_with_learned_columns_matches_the_tabular_head_with_small_p_fixes(tmp_path):
    model = _small_p_model(tmp_path, _small_p_head_config(True))
    Xc, Zc, t, y, Xq, Zq = _small_p_inputs(3, d_l=2)
    ol, pl, _, mem = model._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)
    with torch.no_grad():
        ol_ref, pl_ref, _, mem_ref = model.tabular_head(
            torch.cat([Xc, Zc.detach()], dim=1), t, y, torch.cat([Xq, Zq.detach()], dim=1)
        )
    for name in ("valid_col", "active_col", "xsat_valid", "x2_valid", "nuis_idx", "cate_idx", "attn_idx"):
        assert torch.equal(getattr(mem, name), getattr(mem_ref, name)), name
    assert torch.allclose(mem.role_logits, mem_ref.role_logits, atol=1e-4)
    assert torch.allclose(ol, ol_ref, atol=1e-4) and torch.allclose(pl, pl_ref, atol=1e-4)
    assert mem.active_col[3:].all() and mem.xsat_valid[3:].all()  # learned columns
    ol.sum().backward()
    assert Zc.grad is not None and torch.isfinite(Zc.grad).all() and Zc.grad.abs().sum() > 0


def test_small_p_fixes_off_keeps_the_legacy_stage3_conditioning(tmp_path):
    fixed = _small_p_model(tmp_path / "a", _small_p_head_config(True))
    legacy = _small_p_model(tmp_path / "b", _small_p_head_config(False),
                            state=fixed.tabular_head.state_dict())
    Xc, Zc, t, y, Xq, Zq = _small_p_inputs(1, d_l=0)
    with torch.no_grad():
        out_fixed = fixed._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)
        out_legacy = legacy._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)
        ref_legacy = legacy.tabular_head(Xc, t, y, Xq)
    mem = out_legacy[3]
    assert mem.active_col is None and mem.xsat_valid is None
    assert torch.equal(out_legacy[0], ref_legacy[0]) and torch.equal(out_legacy[1], ref_legacy[1])
    assert not torch.allclose(out_legacy[0], out_fixed[0], atol=1e-5)


# --------------------------------------------------------------------------
# Presets and CLI
# --------------------------------------------------------------------------


def test_archived_preset_hashes_are_unchanged():
    assert preset_sha256(get_preset("MultimodalTabularPFN_2026-12-09")) == (
        "4d1e44671579b5344e2615efcd8ef1f37eb45c08a7b7beb03364472d099424e4"
    )
    assert preset_sha256(get_preset("MultimodalTabularPFN_2026-12-03")) == (
        "bd5c58ea0e0a90fd2fd22efae851baf659b6ee48de5cb57f06fa7221cd20560d"
    )


def test_programs_round01_presets_are_the_2026_12_09_recipe_with_the_library():
    base = get_preset("MultimodalTabularPFN_2026-12-09")["train"]
    v23 = get_preset("MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10")["train"]
    diff = {k: v23[k] for k in v23 if base.get(k) != v23[k]}
    assert diff == {
        "tabular_init_dir": "artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01",
        "prior_library": "benchmarks/prior_rounds/library/round_01.json",
        "stream_b_library_prob": 0.5,
        "feature_preset": "multimodal_presence_chunks64_2026-12-10",
        "v23_cache_dir": "artifacts/mmai_v23_multimodal_cache_chunks64",
    }
    # The round-1 recipe: the earlier one on long records (Stream C and the rich feature preset)
    r1 = get_preset("MultimodalTabularPFN_programs_round01")["train"]
    rich = {k: r1[k] for k in r1 if v23.get(k) != r1[k]}
    assert rich == {
        "feature_preset": "multimodal_presence_chunks64_rich_2026-12-11",
        "note_chunk_pooling": True,
        "note_type_embedding": True,
        "v23_prob": 0.125,
        "v23_note_day_shift": True,
        "rich_cache_dir": "artifacts/rich_records_cache_chunks64_2026-12-11",
        "rich_prob": 0.25,
        "rich_train_split": "train",
        "rich_eval_split": "monitor",
        "rich_eval_studies": 32,
        "rich_eval_context": 800,
        "rich_min_context": 120,
        "rich_max_context": 20000,
        "rich_query_size": 128,
        "rich_notes_only_prob": 0.40,
        "rich_longitudinal_prob": 0.40,
        "rich_within_cohort_prob": 0.65,
        "rich_note_presence_prob": 0.35,
        "rich_capture_prob": 0.15,
        # contexts up to 20,000 patients (Stream B, encoded live, up to 5,000)
        "context_size": 20000,
        "simulated_max_context": 5000,
        "tabular_max_context": 20000,
        "v23_max_context": 20000,
        "host_note_stream": True,
        "eval_large_context_size": 20000,
        "eval_large_studies": 4,
    }
    for preset in (v23, r1):
        assert set(base) <= set(preset) and preset["tabular_init_checkpoint"] == "final"
        assert preset["use_informative_presence_stream"] is True and preset["select_best_checkpoint"] is False
        assert "init_from" not in preset
    assert set(PRESETS) >= {"MultimodalTabularPFN_2026-12-09", "MultimodalTabularPFN_2026-12-03",
                            "MultimodalTabularPFN_programs_round01",
                            "MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10"}


def test_cli_records_library_and_init_hashes_and_refuses_a_changed_library(tmp_path, monkeypatch):
    pytest.importorskip("oci.tabular_pfn.program_prior")
    calls = []
    monkeypatch.setattr(multimodal_pfn, "train_multimodal_pfn", lambda **kw: calls.append(kw) or {"ok": True})
    lib_path = _write_library(tmp_path / "round_02.json")
    src = tmp_path / "src"
    src.mkdir()
    (src / "checkpoint.pt").write_bytes(b"stage3 checkpoint bytes")
    run = tmp_path / "run"
    argv = ["train", "--run-dir", str(run), "--preset", "MultimodalTabularPFN_programs_round01",
            "--prior-library", str(lib_path), "--init-from", str(src), "--steps", "3", "--device", "cpu"]
    multimodal_pfn.main(argv)
    record = json.loads((run / multimodal_pfn.TRAIN_ARGS_FILE).read_text())
    assert record["prior_library_sha256"] == hashlib.sha256(lib_path.read_bytes()).hexdigest()
    assert record["init_from_sha256"] == hashlib.sha256(b"stage3 checkpoint bytes").hexdigest()
    assert record["args"]["stream_b_library_prob"] == 0.5 and record["args"]["init_from"] == str(src)
    assert set(record["differences_from_preset"]) == {"prior_library", "init_from", "steps"}
    kw = calls[0]
    assert kw["prior_library"] == lib_path and kw["stream_b_library_prob"] == 0.5 and kw["init_from"] == src
    assert str(kw["tabular_init_dir"]).endswith(
        "artifacts/prior_rounds/round_01/SparseTabularCausalPFN_programs_round01")
    (run / "checkpoint.pt").write_bytes(b"")  # a started run
    multimodal_pfn.main(argv)  # same library: resumes
    _write_library(lib_path, notes="edited")
    with pytest.raises(SystemExit, match="prior library SHA-256"):
        multimodal_pfn.main(argv)
    # --init-from may replace --tabular-init-dir without a preset; neither is an error.
    args, _ = multimodal_pfn.parse_train_args(
        ["train", "--run-dir", "r", "--backbone-path", "b", "--init-from", str(src)])
    assert args.tabular_init_dir is None and args.init_from == src
    with pytest.raises(SystemExit):
        multimodal_pfn.parse_train_args(["train", "--run-dir", "r", "--backbone-path", "b"])


def test_cli_resumes_runs_recorded_before_the_library_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(multimodal_pfn, "train_multimodal_pfn", lambda **kw: {"ok": True})
    run = tmp_path / "run"
    argv = ["train", "--run-dir", str(run), "--preset", "MultimodalTabularPFN_2026-12-09", "--device", "cpu"]
    multimodal_pfn.main(argv)
    path = run / multimodal_pfn.TRAIN_ARGS_FILE
    record = json.loads(path.read_text())
    for key in ("prior_library", "stream_b_library_prob", "init_from"):
        record["args"].pop(key)
    path.write_text(json.dumps(record))
    (run / "checkpoint.pt").write_bytes(b"")
    multimodal_pfn.main(argv)


# --------------------------------------------------------------------------
# Launcher
# --------------------------------------------------------------------------


def test_launcher_syntax_and_argument_checks(tmp_path):
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    text = LAUNCHER.read_text(encoding="utf-8")
    for needle in ("MultimodalTabularPFN_programs_round", "SparseTabularCausalPFN_programs_round",
                   "--init-from", "--init-from-head", "--prior-library", "--stream-b-library-prob",
                   "prepare_mmai_v23_cache_h200.sh",
                   "artifacts/prior_rounds/round_${ROUND}", "status --porcelain", "thisenv/bin/python"):
        assert needle in text, needle
    assert os.access(LAUNCHER, os.X_OK)
    env = {**os.environ, "PYTHON": "/bin/false"}
    bad_round = subprocess.run(["bash", str(LAUNCHER)], env={**env, "ROUND": "1"}, capture_output=True, text=True, check=False)
    assert bad_round.returncode == 2 and "two-digit" in bad_round.stderr
    bad_stage = subprocess.run(["bash", str(LAUNCHER)], env={**env, "ROUND": "01", "STAGE": "x"},
                               capture_output=True, text=True, check=False)
    assert bad_stage.returncode == 2
    no_lib = subprocess.run(["bash", str(LAUNCHER)],
                            env={**env, "ROUND": "97", "LIBRARY": str(tmp_path / "missing.json")},
                            capture_output=True, text=True, check=False)
    assert no_lib.returncode == 1 and "not found" in no_lib.stderr
