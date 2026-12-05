"""Pre-registered Stage-3 fixes (Part A4 of ``docs/design_notes/pfn_sealed_preregistration.md``).

* The hybrid head's copy of the tabular solver applies F1 (exact leave-one-out
  ridge residuals) and F2 (no squared channel on two-valued columns) from the
  head's configuration, and still equals ``SparseTabularCausalPFN`` on the
  concatenated columns under both settings (v4 and v5 solvers).
* F3: the Stream-A unmeasured confounder's signs come from a dedicated random
  stream, so legacy episodes are unchanged.
* The ``coadapt_s1200_legacy`` preset reproduces the launcher, and
  ``coadapt_fixed`` differs only in the pre-registered settings.
* The checkpoint-selection subset of the ``heldout_bench`` validation arm.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from oci.longitudinal import option_b
from oci.longitudinal.option_b import (
    OPTION_A_PRESETS,
    MultimodalTabularPFN,
    OptionBConfig,
)
from oci.longitudinal.option_b_presets import PRESETS, get_preset
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.prior import PriorConfig
from tests.test_longitudinal_option_b import _make_tiny_bert, _tiny_v4_config

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# F1/F2 in the hybrid head


def _head_config(*, v5: bool, fixed: bool):
    cfg = replace(_tiny_v4_config(), use_v5_epistasis=v5, epi_pair_k=6)
    if fixed:
        cfg = replace(cfg, loo_mode="exact", loo_max_leverage=0.98, zero_x2_binary=True)
    return cfg


def _hybrid_inputs(seed: int = 19, n_ctx: int = 40, n_q: int = 12, p_exp: int = 20, d_l: int = 4):
    rng = np.random.default_rng(seed)
    X_ctx = rng.normal(size=(n_ctx, p_exp))
    X_q = rng.normal(size=(n_q, p_exp))
    X_ctx[:, :3] = rng.integers(0, 2, size=(n_ctx, 3))  # binary
    X_q[:, :3] = rng.integers(0, 2, size=(n_q, 3))
    X_ctx[:, 3] = np.where(rng.random(n_ctx) < 0.4, 2.5, -1.0)  # two values
    X_q[:, 3] = 0.7  # a third value on the query side only: the mask is context-only
    X_ctx[[0, 5], 6] = np.nan
    X_q[1, 6] = np.nan
    t = rng.integers(0, 2, size=n_ctx)
    t[:2], t[2:4] = 0, 1
    return (
        torch.tensor(X_ctx, dtype=torch.float32),
        torch.tensor(rng.normal(size=(n_ctx, d_l)), dtype=torch.float32, requires_grad=True),
        torch.tensor(t, dtype=torch.float32),
        torch.tensor(rng.integers(0, 2, size=n_ctx), dtype=torch.float32),
        torch.tensor(X_q, dtype=torch.float32),
        torch.tensor(rng.normal(size=(n_q, d_l)), dtype=torch.float32, requires_grad=True),
    )


def _model(tmp_path, head_cfg, state=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    backbone, tok, _ = _make_tiny_bert(tmp_path)
    torch.manual_seed(11)
    head = SparseTabularCausalPFN(head_cfg).eval()
    if state is not None:
        head.load_state_dict(state)
    opt_b_cfg = OptionBConfig(learned_temporal_dim=4, event_width=32, event_layers=1, event_heads=4,
                              always_screen_learned_cols=False)
    return MultimodalTabularPFN(backbone, tok, head, opt_b_cfg, OPTION_A_PRESETS["struct_only"]).eval()


@pytest.mark.parametrize("v5", [False, True])
@pytest.mark.parametrize("fixed", [False, True])
def test_hybrid_head_matches_tabular_head_under_legacy_and_fixed_settings(tmp_path, v5, fixed):
    model = _model(tmp_path, _head_config(v5=v5, fixed=fixed))
    Xc, Zc, t, y, Xq, Zq = _hybrid_inputs()
    ol, pl, _, mem = model._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq, always_screen_learned_cols=False)
    with torch.no_grad():
        ol_ref, pl_ref, _, mem_ref = model.tabular_head(
            torch.cat([Xc, Zc.detach()], dim=1), t, y, torch.cat([Xq, Zq.detach()], dim=1)
        )
    assert torch.equal(mem.nuis_idx, mem_ref.nuis_idx) and torch.equal(mem.cate_idx, mem_ref.cate_idx)
    assert torch.allclose(ol, ol_ref, atol=1e-4) and torch.allclose(pl, pl_ref, atol=1e-4)
    if fixed:
        assert torch.equal(mem.x2_valid, mem_ref.x2_valid)
        assert not mem.x2_valid[:4].any() and mem.x2_valid[4:].all()  # learned columns keep X^2
    else:
        assert mem.x2_valid is None
    ol.sum().backward()
    assert Zc.grad is not None and torch.isfinite(Zc.grad).all() and Zc.grad.abs().sum() > 0


def test_fixed_settings_change_the_hybrid_head(tmp_path):
    legacy = _model(tmp_path / "a", _head_config(v5=True, fixed=False))
    fixed = _model(tmp_path / "b", _head_config(v5=True, fixed=True), state=legacy.tabular_head.state_dict())
    Xc, Zc, t, y, Xq, Zq = _hybrid_inputs(seed=3, n_ctx=30)
    with torch.no_grad():
        out_legacy = legacy._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)[0]
        out_fixed = fixed._condition_and_query_hybrid(Xc, Zc, t, y, Xq, Zq)[0]
    assert not torch.allclose(out_legacy, out_fixed, atol=1e-5)


# ---------------------------------------------------------------------------
# F3: Stream-A unmeasured confounder signs


def _legacy_confounder(t_signal, y_base, rng, prior, n_tot):
    if rng.random() < min(prior.unmeasured_conf_prob, 0.20):
        u_lat = rng.standard_normal(n_tot).astype(np.float32)
        u_str = float(rng.uniform(0.25, 0.65))
        t_signal = t_signal + u_str * u_lat
        y_base = y_base + u_str * u_lat
    return t_signal, y_base


def test_same_sign_confounder_is_the_legacy_code():
    from oci.longitudinal.mmai_v23 import _add_unmeasured_confounder

    prior = PriorConfig(unmeasured_conf_prob=0.25)
    for seed in range(40):
        t0, y0 = np.random.default_rng(seed + 100).normal(size=(2, 50)).astype(np.float32)
        rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
        ta, ya = _legacy_confounder(t0, y0, rng_a, prior, 50)
        tb, yb = _add_unmeasured_confounder(t0, y0, rng_b, prior, 50, sign_mode="same", sign_seed=seed)
        assert np.array_equal(ta, tb) and np.array_equal(ya, yb)
        assert rng_a.random() == rng_b.random()


def test_independent_signs_leave_the_episode_stream_unchanged():
    from oci.longitudinal.mmai_v23 import _add_unmeasured_confounder

    prior = PriorConfig(unmeasured_conf_prob=0.25)
    products = set()
    for seed in range(200):
        t0 = np.zeros(50, dtype=np.float32)
        y0 = np.zeros(50, dtype=np.float32)
        rng_a, rng_b = np.random.default_rng(seed), np.random.default_rng(seed)
        ta, ya = _legacy_confounder(t0, y0, rng_a, prior, 50)
        tb, yb = _add_unmeasured_confounder(t0, y0, rng_b, prior, 50, sign_mode="independent", sign_seed=seed)
        assert rng_a.random() == rng_b.random()  # the episode's own stream is untouched
        if np.any(ta):
            assert np.allclose(np.abs(tb), np.abs(ta)) and np.allclose(np.abs(yb), np.abs(ya))
            products.add(float(np.sign(tb[0] * yb[0]) * np.sign(ta[0] * ya[0])))
        else:
            assert not np.any(tb) and not np.any(yb)
    assert products == {-1.0, 1.0}
    with pytest.raises(ValueError):
        _add_unmeasured_confounder(t0, y0, np.random.default_rng(0), prior, 50, sign_mode="other", sign_seed=0)


# ---------------------------------------------------------------------------
# Presets


def _launcher_train_argv(tmp_path) -> list[str]:
    capture = tmp_path / "calls.txt"
    stub = tmp_path / "python"
    stub.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "CALL" "$@" >> "{capture}"\n')
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    cache = tmp_path / "v23_cache"
    cache.mkdir()
    (cache / "manifest.json").write_text("{}")
    env = {**os.environ, "PYTHON": str(stub), "V23_CACHE_DIR": str(cache), "RUN_DIR": str(tmp_path / "run")}
    for key in ("FREEZE_TABULAR_HEAD", "FREEZE_CATE_GATES", "SCREEN_LEARNED_WARMUP_ONLY", "STEPS", "RUN_ROOT"):
        env.pop(key, None)
    subprocess.run(["bash", str(REPO_ROOT / "scripts" / "train_multimodal_pfn_h200.sh")], env=env, check=True,
                   capture_output=True)
    calls = [c.strip("\n").split("\n") for c in capture.read_text().split("CALL\n") if c.strip()]
    (train,) = [c for c in calls if c[:3] == ["-m", "oci.longitudinal.option_b", "train"]]
    return [str(cache), *train[2:]]


def test_legacy_preset_reproduces_the_coadapt_launcher(tmp_path):
    cache, *argv = _launcher_train_argv(tmp_path)
    script, _ = option_b.parse_train_args(argv)
    preset, name = option_b.parse_train_args(["train", "--run-dir", str(tmp_path / "run"),
                                              "--preset", "coadapt_s1200_legacy"])
    assert name == "coadapt_s1200_legacy"

    def norm(key, value):
        if key == "v23_cache_dir" and value is not None and str(value) == cache:
            return "artifacts/mmai_v23_option_b_v8_cache"
        if isinstance(value, (str, Path)) and Path(value).is_absolute():
            resolved = Path(value).resolve()
            if resolved.is_relative_to(REPO_ROOT):
                return str(resolved.relative_to(REPO_ROOT))
        return str(value) if isinstance(value, Path) else value

    skip = {"num_workers", "device", "preset"}
    a = {k: norm(k, v) for k, v in vars(script).items() if k not in skip}
    b = {k: norm(k, v) for k, v in vars(preset).items() if k not in skip}
    assert a == b


def test_fixed_preset_differs_only_in_the_preregistered_settings():
    legacy, fixed = get_preset("coadapt_s1200_legacy")["train"], get_preset("coadapt_fixed")["train"]
    assert legacy.keys() == fixed.keys()
    assert {k for k in legacy if legacy[k] != fixed[k]} == {
        "tabular_init_dir", "tabular_init_checkpoint", "v23_unmeasured_conf_sign", "selection_heldout_root",
    }
    assert fixed["tabular_init_dir"] == "artifacts/tabular_causal_pfn_v5_fixed_h200"
    assert (fixed["tabular_init_checkpoint"], fixed["v23_unmeasured_conf_sign"]) == ("final", "independent")
    assert not fixed["freeze_cate_gates"] and not fixed["screen_learned_during_warmup_only"]


def test_preset_keys_are_train_arguments():
    parser_dests = set(vars(option_b.parse_train_args(["train", "--run-dir", "x", "--tabular-init-dir", "t",
                                                       "--backbone-path", "b"])[0]))
    for name in PRESETS:
        assert set(get_preset(name)["train"]) <= parser_dests, name


@pytest.mark.skipif(not (REPO_ROOT / "artifacts/multimodal_causal_pfn_coadapt/best_checkpoint.pt").is_file(),
                    reason="co-adapt checkpoint not present")
def test_legacy_preset_matches_the_coadapt_checkpoint():
    saved = torch.load(REPO_ROOT / "artifacts/multimodal_causal_pfn_coadapt/best_checkpoint.pt",
                       map_location="cpu", weights_only=False, mmap=True)
    preset = get_preset("coadapt_s1200_legacy")["train"]
    settings = saved["settings"]
    for key, value in settings.items():
        if key in preset and key not in ("v23_cache_dir",):
            assert preset[key] == value, key
    assert Path(settings["v23_cache_dir"]).name == Path(preset["v23_cache_dir"]).name
    assert Path(settings["init_info"]["tabular_init_dir"]).name == Path(preset["tabular_init_dir"]).name
    for key in ("learned_temporal_dim", "event_width", "event_layers", "event_heads", "temporal_chunk_size",
                "note_numeric_queries", "text_adapter_bottleneck"):
        assert saved["option_b"][key] == preset[key], key
    feat = replace(OPTION_A_PRESETS[preset["feature_preset"]], num_km_tau=preset["num_km_tau"],
                   lex_tfidf_max_corr=preset["lex_tfidf_max_corr"])
    assert asdict(feat) == saved["feature_cfg"]


def test_cli_records_the_preset_and_refuses_another_on_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(option_b, "train_option_b", lambda **kw: calls.append(kw) or {"ok": True})
    run = tmp_path / "run"
    option_b.main(["train", "--run-dir", str(run), "--preset", "coadapt_fixed", "--steps", "7", "--device", "cpu"])
    record = json.loads((run / option_b.TRAIN_ARGS_FILE).read_text())
    assert record["preset"] == "coadapt_fixed" and record["differences_from_preset"] == {"steps": {"preset": 1500, "used": 7}}
    assert len(record["preset_sha256"]) == 64 and len(record["code"]["sources_sha256"]) == 64
    kw = calls[0]
    assert kw["steps"] == 7 and kw["tabular_init_checkpoint"] == "final"
    assert kw["v23_unmeasured_conf_sign"] == "independent"
    assert str(kw["selection_heldout_root"]).endswith("artifacts/heldout_v1")
    (run / "checkpoint.pt").write_bytes(b"")  # a started run
    with pytest.raises(SystemExit):
        option_b.main(["train", "--run-dir", str(run), "--preset", "coadapt_s1200_legacy", "--device", "cpu"])
    with pytest.raises(SystemExit):
        option_b.main(["train", "--run-dir", str(run), "--preset", "coadapt_fixed", "--steps", "9", "--device", "cpu"])
    option_b.main(["train", "--run-dir", str(run), "--preset", "coadapt_fixed", "--steps", "7", "--device", "cuda"])
    assert len(calls) == 2
    with pytest.raises(SystemExit):
        option_b.main(["train", "--run-dir", str(tmp_path / "bare")])  # no preset: init dirs are required


# ---------------------------------------------------------------------------
# Checkpoint-selection subset of the heldout_bench validation arm


def test_selection_subset_is_spread_over_sizes_and_stable(tmp_path):
    from oci.evaluation.heldout_data import HeldoutInputReader
    from oci.longitudinal.heldout_selection import selection_specs
    from tests.test_sealed_eval import write_export

    write_export(tmp_path, tmp_path, "validation", corpora=4, draws=3)
    specs = HeldoutInputReader(tmp_path, ["validation"]).cohorts()
    chosen = selection_specs(specs, 4)
    assert [s.cohort_id for s in chosen] == [s.cohort_id for s in selection_specs(list(reversed(specs)), 4)]
    for generator in ("longitudinal", "notes_only"):
        sizes = [s.n_ctx for s in chosen if s.generator == generator]
        assert sorted(sizes) == [40, 40, 80, 80]
    assert len({s.cohort_id for s in chosen}) == 8
    with pytest.raises(ValueError):
        selection_specs(specs, 13)  # more than a cell holds


def test_selection_subset_leaves_out_contexts_above_800():
    from oci.evaluation.heldout_data import CohortSpec
    from oci.longitudinal.heldout_selection import selection_specs

    specs = [CohortSpec(arm="validation", generator=g, corpus=f"x_{c:02d}", dgp=f"d{d:02d}", n_ctx=n,
                        context_ids=("a",), query_ids=("b",))
             for g in ("longitudinal", "notes_only") for c in (1, 2) for d in range(12)
             for n in (100, 200, 400, 800, 2000, 5000)]
    chosen = selection_specs(specs, 16)
    for generator in ("longitudinal", "notes_only"):
        sizes = sorted(s.n_ctx for s in chosen if s.generator == generator)
        assert sizes == [100] * 4 + [200] * 4 + [400] * 4 + [800] * 4


def test_selection_truths_refuse_other_arms(tmp_path):
    from oci.evaluation.heldout_data import CohortSpec
    from oci.longitudinal.heldout_selection import load_validation_truths

    spec = CohortSpec(arm="test_iid", generator="notes_only", corpus="c00", dgp="d0", n_ctx=1,
                      context_ids=("a",), query_ids=("b",))
    with pytest.raises(ValueError, match="validation"):
        load_validation_truths(tmp_path, [spec])


def _stream_export(root: Path) -> None:
    """A two-corpus validation export whose patients carry dated notes (notes_only and longitudinal)."""

    from oci.evaluation.heldout_data import EXPORT_SCHEMA
    from tests.test_sealed_eval import _parquet, _write
    from tests.test_sealed_fm_methods import _rows

    files: dict = {}
    listing = []
    rng = np.random.default_rng(0)
    for c, gen in enumerate(("notes_only", "longitudinal")):
        corpus = f"c{c:02d}"
        listing.append({"generator": gen, "corpus": corpus})
        rows = _rows(10 + c, 36)
        ids = [r["patient_id"] for r in rows]
        frame = pd.DataFrame([{**r, "clinical_text": "<new_note>".join(n["text"] for n in r["notes"])}
                              for r in rows]).drop(columns=["labs", "encounters", "vitals", "pros"])
        base = f"{gen}/{corpus}"
        _write(root / "validation" / base / "patients.parquet", _parquet(frame), files, f"{base}/patients.parquet")
        _write(root / "validation" / base / "context.json", b"{}", files, f"{base}/context.json")
        pool, query = ids[:28], ids[28:]
        t = rng.integers(0, 2, 28).astype(float)
        t[:2], t[2:4] = 0, 1
        labels = pd.DataFrame({"patient_id": pool, "treatment": t, "outcome": rng.integers(0, 2, 28).astype(float)})
        _write(root / "validation" / base / "labels" / "d0.parquet", _parquet(labels), files,
               f"{base}/labels/d0.parquet")
        oracle = root / "validation" / base / "oracle"
        oracle.mkdir(parents=True)
        ite = rng.normal(0.05, 0.05, len(ids))
        pd.DataFrame({"patient_id": ids, "true_ite": ite}).to_parquet(oracle / "d0.parquet", index=False)
        draws = [{"dgp": "d0", "cohorts": [{"n_ctx": 14, "context_ids": pool[:14]},
                                            {"n_ctx": 28, "context_ids": pool}]}]
        _write(root / "validation" / base / "episodes.json",
               json.dumps({"generator": gen, "corpus": corpus, "query_ids": query, "draws": draws}).encode(),
               files, f"{base}/episodes.json")
    (root / "validation" / "manifest.json").write_text(
        json.dumps({"schema_version": EXPORT_SCHEMA, "arm": "validation", "files": files, "corpora": listing}))


def test_selection_set_scores_a_model_and_restores_module_modes(tmp_path):
    from oci.longitudinal.heldout_selection import HeldoutSelectionSet
    from tests.test_sealed_fm_methods import _cfg

    _stream_export(tmp_path / "export")
    backbone, tok, _ = _make_tiny_bert(tmp_path)
    torch.manual_seed(5)
    head = SparseTabularCausalPFN(_head_config(v5=False, fixed=True))
    opt_b_cfg = OptionBConfig(learned_temporal_dim=4, event_width=32, event_layers=1, event_heads=4,
                              enable_note_numeric_stream=True, note_hidden_dim=32)
    model = MultimodalTabularPFN(backbone, tok, head, opt_b_cfg, _cfg())
    model.train()
    model.tabular_head.eval()  # e.g. a frozen phase
    selection = HeldoutSelectionSet(tmp_path / "export", model, cohorts_per_generator=2)
    assert len(selection.cohorts) == 4 and selection.identity["arm"] == "validation"
    first = selection.evaluate(model)
    assert model.training and not model.tabular_head.training and not model.backbone.training
    assert first["cohorts"] == 4 and np.isfinite(first["cate_rmse"])
    assert set(first) >= {"notes_only_cate_rmse", "longitudinal_cate_rmse"}
    assert selection.evaluate(model)["cate_rmse"] == pytest.approx(first["cate_rmse"], abs=1e-6)
