"""Stage-3 MultimodalTabularPFN numerical fixes and preset tests (2026-12-09).

* The hybrid head's copy of the tabular solver applies F1 (exact leave-one-out
  ridge residuals) and F2 (no squared channel on two-valued columns) from the
  head's configuration, and still equals ``SparseTabularCausalPFN`` on the
  concatenated columns under both settings.
* F3: the Stream-A unmeasured confounder's signs come from a dedicated random
  stream, so legacy episodes are unchanged.
* The ``MultimodalTabularPFN_2026-12-09`` preset matches the production launcher
  and turns off validation checkpoint selection (``select_best_checkpoint=False``).
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from oci.longitudinal import multimodal_pfn
from oci.longitudinal.multimodal_pfn import (
    EXPLICIT_FEATURE_PRESETS,
    MultimodalPFNConfig,
    MultimodalTabularPFN,
)
from oci.longitudinal.multimodal_pfn_presets import PRESETS, get_preset
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.prior import PriorConfig
from tests.test_multimodal_pfn import _make_tiny_bert, _tiny_v4_config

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
    mm_cfg = MultimodalPFNConfig(
        learned_temporal_dim=4,
        event_width=32,
        event_layers=1,
        event_heads=4,
        always_screen_learned_cols=False,
    )
    return MultimodalTabularPFN(backbone, tok, head, mm_cfg, EXPLICIT_FEATURE_PRESETS["struct_only"]).eval()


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


def test_production_preset_settings_and_launcher_flags():
    prod = get_preset("MultimodalTabularPFN_2026-12-09")["train"]
    arch = get_preset("MultimodalTabularPFN_2026-12-03")["train"]
    assert prod.keys() == arch.keys()
    assert prod["tabular_init_dir"] == "artifacts/SparseTabularCausalPFN_2026-12-09"
    assert prod["tabular_init_checkpoint"] == "final"
    assert prod["feature_preset"] == "multimodal_presence_2026-12-09"
    assert prod["enable_presence_features"] is True
    assert prod["cross_modal_clock_dim"] == 4
    assert prod["use_informative_presence_stream"] is True
    assert prod["v23_unmeasured_conf_sign"] == "independent"
    assert prod["v23_include_note_cadence"] is True
    assert prod["v23_note_presence_prob"] == pytest.approx(0.35)
    assert prod["select_best_checkpoint"] is False
    assert not prod["freeze_cate_gates"] and not prod["screen_learned_during_warmup_only"]

    # Archived 2026-12-03 keeps legacy 3-d clock and disabled presence features
    assert arch["enable_presence_features"] is False
    assert arch["cross_modal_clock_dim"] == 3
    assert arch["select_best_checkpoint"] is True

    launcher = (REPO_ROOT / "scripts" / "train_multimodal_tabular_pfn_2026-12-09.sh").read_text(encoding="utf-8")
    assert "MultimodalTabularPFN_2026-12-09" in launcher and "--preset" in launcher
    assert "oci.longitudinal.multimodal_pfn" in launcher


def test_preset_keys_are_train_arguments():
    parser_dests = set(
        vars(
            multimodal_pfn.parse_train_args(
                ["train", "--run-dir", "x", "--tabular-init-dir", "t", "--backbone-path", "b"]
            )[0]
        )
    )
    for name in PRESETS:
        assert set(get_preset(name)["train"]) <= parser_dests, name


@pytest.mark.skipif(
    not (REPO_ROOT / "artifacts/archive/MultimodalTabularPFN_2026-12-03/best_checkpoint.pt").is_file(),
    reason="archived 2026-12-03 checkpoint not present",
)
def test_archived_2026_12_03_preset_matches_checkpoint():
    saved = torch.load(
        REPO_ROOT / "artifacts/archive/MultimodalTabularPFN_2026-12-03/best_checkpoint.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    preset = get_preset("MultimodalTabularPFN_2026-12-03")["train"]
    settings = saved["settings"]
    for key, value in settings.items():
        if key in preset and key not in ("v23_cache_dir", "tabular_init_dir"):
            assert preset[key] == value, key
    model_dict = saved.get("model_cfg") or saved.get("option" + "_b")
    for key in (
        "learned_temporal_dim",
        "event_width",
        "event_layers",
        "event_heads",
        "temporal_chunk_size",
        "note_numeric_queries",
        "text_adapter_bottleneck",
    ):
        assert model_dict[key] == preset[key], key
    feat = replace(
        EXPLICIT_FEATURE_PRESETS[preset["feature_preset"]],
        num_km_tau=preset["num_km_tau"],
        lex_tfidf_max_corr=preset["lex_tfidf_max_corr"],
    )
    for key, value in saved["feature_cfg"].items():
        assert asdict(feat)[key] == value, key


def test_cli_fresh_run_keeps_old_metadata_with_its_results(tmp_path):
    from oci.tabular_pfn.prior import PriorConfig

    args, preset = multimodal_pfn.parse_train_args([
        "train", "--run-dir", str(tmp_path), "--preset", "MultimodalTabularPFN_2026-12-09",
        "--steps", "7", "--no-resume", "--device", "cpu",
    ])
    path = tmp_path / multimodal_pfn.TRAIN_ARGS_FILE
    path.write_text('{"preset":"previous"}')
    best = tmp_path / "best_checkpoint.pt"
    source = tmp_path / "pinned.pt"
    source.write_bytes(b"old")
    best.symlink_to(source.name)
    meta = multimodal_pfn._record_or_check_train_args(args, preset)
    assert json.loads(path.read_text()) == {"preset": "previous"}
    assert best.exists()
    multimodal_pfn._archive_previous_outputs(tmp_path)
    multimodal_pfn._record_effective_prior(
        tmp_path, PriorConfig(), args.eval_context_size, resumed=False, cli_record=meta,
    )
    saved, = (tmp_path / "previous_runs").iterdir()
    assert json.loads((saved / path.name).read_text()) == {"preset": "previous"}
    assert (saved / best.name).read_bytes() == source.read_bytes() == b"old"
    assert not best.exists() and not best.is_symlink()
    current = json.loads(path.read_text())
    assert current["preset"] == preset and current["args"]["steps"] == 7 and "prior" in current


def test_cli_records_the_preset_and_refuses_another_on_resume(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(multimodal_pfn, "train_multimodal_pfn", lambda **kw: calls.append(kw) or {"ok": True})
    run = tmp_path / "run"
    multimodal_pfn.main(
        ["train", "--run-dir", str(run), "--preset", "MultimodalTabularPFN_2026-12-09", "--steps", "7", "--device", "cpu"]
    )
    record = json.loads((run / multimodal_pfn.TRAIN_ARGS_FILE).read_text())
    assert record["preset"] == "MultimodalTabularPFN_2026-12-09"
    assert record["differences_from_preset"] == {"steps": {"preset": 1500, "used": 7}}
    assert len(record["preset_sha256"]) == 64 and len(record["code"]["sources_sha256"]) == 64
    kw = calls[0]
    assert kw["steps"] == 7 and kw["tabular_init_checkpoint"] == "final"
    assert kw["v23_unmeasured_conf_sign"] == "independent"
    assert kw["select_best_checkpoint"] is False
    assert kw["use_informative_presence_stream"] is True
    assert kw["model_cfg"].enable_presence_features is True
    assert kw["model_cfg"].cross_modal_clock_dim == 4
    (run / "checkpoint.pt").write_bytes(b"")  # a started run
    with pytest.raises(SystemExit):
        multimodal_pfn.main(
            ["train", "--run-dir", str(run), "--preset", "MultimodalTabularPFN_2026-12-03", "--device", "cpu"]
        )
    with pytest.raises(SystemExit):
        multimodal_pfn.main(
            ["train", "--run-dir", str(run), "--preset", "MultimodalTabularPFN_2026-12-09", "--steps", "9", "--device", "cpu"]
        )
    multimodal_pfn.main(
        ["train", "--run-dir", str(run), "--preset", "MultimodalTabularPFN_2026-12-09", "--steps", "7", "--device", "cuda"]
    )
    assert len(calls) == 2
    with pytest.raises(SystemExit):
        multimodal_pfn.main(["train", "--run-dir", str(tmp_path / "bare")])  # no preset: init dirs are required
