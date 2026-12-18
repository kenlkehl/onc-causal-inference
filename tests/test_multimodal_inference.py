"""Streaming PFN predictions must condition on the full study, including across block boundaries."""

from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from oci.evaluation import sealed_fm_methods as fm
from oci.longitudinal import model as longitudinal
from oci.longitudinal import multimodal_pfn as mm
from oci.longitudinal.multimodal_predict import _read_inputs
from oci.tabular_pfn.model import SparseTabularCausalPFN
from oci.tabular_pfn.prior import PriorConfig
from tests.test_multimodal_pfn import _make_tiny_bert, _tiny_v4_config
from tests.test_sealed_fm_methods import _inputs, _rows, _small_dims


@pytest.fixture
def checkpoint(tmp_path):
    bert, tok, path = _make_tiny_bert(tmp_path)
    tab = SparseTabularCausalPFN(replace(
        _tiny_v4_config(), study_layers=3, use_v5_epistasis=True, epi_pair_k=3,
        loo_mode="exact", small_p_fixes=True, zero_x2_binary=True,
    ))
    # Exercise both attention outputs, even for randomly initialized weights.
    with torch.no_grad():
        tab.attn_residual_scale.fill_(1)
        tab.prop_residual_scale.fill_(1)
    cfg = mm.MultimodalPFNConfig(
        learned_temporal_dim=4, event_width=32, event_layers=1, event_heads=4, temporal_chunk_size=10,
        enable_note_numeric_stream=True, enable_text_adapter=True, note_chunk_pooling=True,
        note_type_embedding=True, enable_presence_features=True, cross_modal_clock_dim=4,
    )
    feat = _small_dims(mm.EXPLICIT_FEATURE_PRESETS["multimodal_presence_chunks64_rich_2026-12-11"])
    model = mm.MultimodalTabularPFN(bert, tok, tab, cfg, feat, backbone_path=str(path)).eval()
    mm.save_multimodal_pfn_checkpoint(tmp_path / "checkpoint.pt", model, None, None, 5, {}, PriorConfig())
    return tmp_path, model


@pytest.mark.parametrize("explicit", [None, 17])
def test_streaming_head_agrees_with_dense_and_queries_are_independent(checkpoint, explicit):
    _, model = checkpoint
    rng = np.random.default_rng(9)
    x = rng.normal(size=(53, 21)).astype('f')
    x[::4, 1] = np.nan
    t, y = rng.integers(2, size=(2, 42))
    ctx = (x[:42], t, y)
    normal = fm.multimodal_pfn_predictor(model, explicit)
    streamed = fm.multimodal_pfn_predictor(model, explicit, inference_batch_size=2)
    ref = normal(*ctx, x[42:])
    # Check every sample-attention call. Each key has exactly the 42 context rows,
    # even with 32-row query tiles and an incomplete final block.
    calls = []

    def observe(module, args):
        q, k, _ = args
        calls.append((q.shape, k.shape))

    hook = model.tabular_head.study_layers[0].sample_attn.register_forward_pre_hook(observe)
    result = streamed(*ctx, x[42:])
    hook.remove()
    assert calls and all(q[1] <= 32 and k[1] == 42 and q[0] < 7 for q, k in calls)
    solo = streamed(*ctx, x[44:45])
    for key in ref:
        np.testing.assert_allclose(result[key], ref[key], atol=2e-6)
        np.testing.assert_allclose(solo[key], ref[key][2:3], atol=2e-6)


def test_streaming_is_inference_only(checkpoint):
    _, model = checkpoint
    X = torch.randn(30, 9)
    t, y = torch.randint(2, (2, 30)).float()
    with pytest.raises(RuntimeError, match="eval"):
        model.tabular_head.condition(X, t, y, inference_batch_size=3)
    with pytest.raises(ValueError, match="positive"):
        fm.MultimodalTabularPFNMethod("model", ".", inference_batch_size=0)


@pytest.mark.parametrize("modalities", ["notes", "mixed", "structured"])
def test_streamed_multimodal_parquet_matches_reference(checkpoint, modalities, monkeypatch):
    run, _ = checkpoint
    rows = _rows(7, 32)
    generator = "notes_only" if modalities == "notes" else "longitudinal"
    for i, row in enumerate(rows):
        if modalities != "notes":
            row["vitals"] = [{"day_from_index": -3, "weight_kg": 78.1 + i}]
        if modalities == "structured":
            row["notes"] = []
    data = _inputs(rows, 25, generator=generator)
    monkeypatch.setattr(fm, "enable_determinism", dict)
    common = {"name": "mm", "run_dir": str(run), "crossfit_folds": 0, "device": "cpu"}
    dense = fm.MultimodalTabularPFNMethod(**common)
    ref, = dense.predict(data)
    assert "inference_batch_size" not in dense.identity()
    fast = fm.MultimodalTabularPFNMethod(**common, inference_batch_size=4)
    assert fast.identity()["inference_batch_size"] == 4
    assert fast.model.temporal_encoder.cfg.temporal_chunk_size == 10
    capped = fm.MultimodalTabularPFNMethod(**common, inference_batch_size=4, temporal_batch_size=3)
    assert capped.model.temporal_encoder.cfg.temporal_chunk_size == 3
    assert capped.identity()["temporal_batch_size"] == 3
    assert capped.model.model_cfg.temporal_chunk_size == 10
    got, = fast.predict(data)
    assert len(fast.encodings.cache) == len(rows)
    assert fast.cohort_report(data.spec.cohort_id) == dense.cohort_report(data.spec.cohort_id)
    for key in ("mu0", "mu1", "mu0_sd", "mu1_sd", "cate", "prop"):
        np.testing.assert_allclose(getattr(got, key), getattr(ref, key), atol=2e-5)

    for i, row in enumerate(rows):
        if generator == "notes_only":
            rows[i] = row = {"notes": row["notes"]}
        if modalities == "structured":
            rows[i] = row = {"vitals": row["vitals"]}
        row["patient_id"] = 1000 - i
        # Deliberately invalid query labels must never be read.
        row["treatment_indicator"] = data.t_ctx[i] if i < 25 else 77
        row["outcome_indicator"] = data.y_ctx[i] if i < 25 else -5
    files = [run / f"{s}.parquet" for s in ("context", "queries", "output")]
    for path, part in zip(files[:2], (rows[:25], rows[25:])):
        pq.write_table(pa.Table.from_pylist(part), path)
    args = ["predict", "--run-dir", str(run), "--context", str(files[0]), "--queries", str(files[1]),
            "--device", "cpu", "--low-memory", "--batch-size", "4", "--output", str(files[2])]
    if generator == "notes_only":
        args.append("--notes-only")
    mm.main(args)
    output = pq.read_table(files[2])
    assert output["patient_id"].to_pylist() == [r["patient_id"] for r in rows[25:]]
    for col, key in (("risk_control", "mu0"), ("risk_treated", "mu1"), ("risk_difference", "cate"),
                     ("risk_control_sd", "mu0_sd"), ("risk_treated_sd", "mu1_sd"), ("propensity_score", "prop")):
        np.testing.assert_allclose(output[col].to_numpy(), getattr(ref, key), atol=2e-5)
    with pytest.raises(FileExistsError):
        mm.main(args)


@pytest.mark.parametrize("flags", [["--batch-size", "2"], ["--low-memory", "--batch-size", "0"],
                                   ["--temporal-batch-size", "4"]])
def test_invalid_streaming_flags(flags):
    with pytest.raises(SystemExit) as exc:
        mm.parse_train_args(["predict", "--run-dir", "r", "--context", "c", "--queries", "q", "--output", "o", *flags])
    assert exc.value.code == 2


def test_invalid_parquet_cohorts(tmp_path):
    ctx, q = tmp_path / "context.parquet", tmp_path / "query.parquet"
    row = {"patient_id": "one", "notes": [], "treatment_indicator": 0, "outcome_indicator": 1}
    other = dict(row, patient_id="two", treatment_indicator=1)
    pq.write_table(pa.Table.from_pylist([row]), q)
    for rows, message in [([row, other], "disjoint"), ([other, other], "unique"),
                          ([other], "both treatment"), ([dict(other, outcome_indicator=2)], "binary")]:
        pq.write_table(pa.Table.from_pylist(rows), ctx)
        with pytest.raises(ValueError, match=message):
            _read_inputs(ctx, q, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for host/device transfers")
def test_host_embeddings_and_streamed_cuda_predictions(checkpoint, monkeypatch):
    run, _ = checkpoint
    inputs = _inputs(_rows(3, 32), 25, generator="longitudinal")
    method = fm.MultimodalTabularPFNMethod(
        "mm", str(run), crossfit_folds=0, device="cuda", deterministic=False, inference_batch_size=5,
    )
    rows = fm.cohort_rows(inputs)
    pre = method.encodings.cohort(inputs, rows, host_embeddings=True)
    assert pre.sb_all.unique_embs.device.type == pre.nb.unique_embs.device.type == "cpu"
    assert pre.sb_all.flat_idx.is_cuda and pre.nb.flat_emb_idx.is_cuda
    assert pre.note_stream.note_embs.device.type == "cpu"
    ref = fm.MultimodalTabularPFNMethod("mm", str(run), crossfit_folds=0, device="cuda", deterministic=False)
    dense, = ref.predict(inputs)
    method.encodings.retain_patients = False
    got, = method.predict(inputs)
    assert not method.encodings.cache
    for key in ("mu0", "mu1", "mu0_sd", "mu1_sd", "prop"):
        np.testing.assert_allclose(getattr(got, key), getattr(dense, key), atol=2e-3)

    # Force multi-block projection and host-side candidate ranking without a huge corpus.
    monkeypatch.setattr(longitudinal, "MAXSIM_BLOCK", 19)
    rng = torch.Generator().manual_seed(8)
    table = torch.nn.functional.normalize(torch.randn(103, 32, generator=rng))
    idx = torch.arange(len(table), device="cuda")
    batch = longitudinal.SentenceBatch(table, idx, idx % 5, 5)
    resident = replace(batch, unique_embs=table.cuda())
    for b, r in zip(longitudinal._fit_sentence_concepts(batch, 5, max_pool=32),
                    longitudinal._fit_sentence_concepts(resident, 5, max_pool=32), strict=True):
        torch.testing.assert_close(b, r)


def test_inconsistent_modalities_are_rejected(tmp_path):
    ctx, q = tmp_path / "c.parquet", tmp_path / "q.parquet"
    pq.write_table(pa.table({"patient_id": [1, 2], "notes": [[], []], "vitals": [[], []],
                             "treatment_indicator": [0, 1], "outcome_indicator": [1, 0]}), ctx)
    pq.write_table(pa.table({"patient_id": [3], "notes": [[]]}), q)
    with pytest.raises(ValueError, match="vitals"):
        _read_inputs(ctx, q, False)
    _read_inputs(ctx, q, True)


def test_repeated_occurrences_trigger_chunking(monkeypatch):
    from oci.longitudinal import model, note_numbers as numbers
    embs = torch.eye(2)
    ids = torch.arange(12) % 2
    patients = torch.arange(12) // 4
    sentence = model.SentenceBatch(embs, ids, patients, 3)
    nb = numbers.NumberMentionBatch(embs, ids, torch.arange(12).float(), patients,
                                    torch.arange(12).float() / 12, ids, 3)
    expected = model._project_sentence_maxsim(sentence, embs)
    expected_num = numbers.fit_and_project_num_km(nb, nb, 2)
    monkeypatch.setattr(model, "MAXSIM_BLOCK", 3)
    monkeypatch.setattr(numbers, "MAXSIM_BLOCK", 3)
    project = numbers._project_mentions_to_matrix

    def check(*args, **kwargs):
        assert kwargs["emb_index"] is not None
        return project(*args, **kwargs)

    monkeypatch.setattr(numbers, "_project_mentions_to_matrix", check)
    torch.testing.assert_close(model._project_sentence_maxsim(sentence, embs), expected)
    torch.testing.assert_close(numbers.fit_and_project_num_km(nb, nb, 2), expected_num, equal_nan=True)


@pytest.mark.parametrize(("device","uses_notes"), [("cuda", False), ("cpu", True)])
def test_overlap_uses_exported_precision_and_inactive_encoder_does_not_warn(tmp_path, monkeypatch, device, uses_notes):
    from types import SimpleNamespace
    import warnings
    from oci.longitudinal import multimodal_predict as predict

    props = np.array([0.04999999999, 0.95000000001, 0.01, 0.99])
    result = SimpleNamespace(prop=props, mu0=props, mu1=props, cate=props, mu0_sd=props, mu1_sd=props)
    method = SimpleNamespace(model=SimpleNamespace(temporal_encoder=object(),
                                                   model_cfg=SimpleNamespace(temporal_chunk_size=10)),
                             device=device, temporal_precision="auto",
                             uses_note_stream=uses_notes, encodings=SimpleNamespace(),
                             predict=lambda data: [result])
    monkeypatch.setattr(predict, "MultimodalTabularPFNMethod", lambda **kw: method)
    monkeypatch.setattr(predict, "_read_inputs", lambda *args: (object(), pa.array(range(4))))
    out = tmp_path / "predictions.parquet"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predict.predict_multimodal(tmp_path, None, None, out, notes_only=True, temporal_batch_size=1)
    assert pq.read_table(out)["outside_overlap"].to_pylist() == [False, False, True, True]


def test_longitudinal_context_has_its_own_temporal_batch():
    from types import SimpleNamespace
    from oci.evaluation.sealed_fm_methods import multimodal_pfn_learned_columns

    calls = []

    def encode(rows, note_stream):
        calls.append((rows, note_stream))
        return torch.full((len(rows), 1), sum(rows))

    model = SimpleNamespace(centers=torch.zeros(1), temporal_encoder=encode)
    stream = SimpleNamespace(slice_patients=lambda a, b: (a, b))
    ctx, query = multimodal_pfn_learned_columns(model, [1, 2, 3, 100, 200], stream, 3, 2,
                                                 notes_only=False, uses_note_stream=True)
    assert calls == [([1, 2, 3], (0, 3)), ([100, 200], (3, 5))]
    assert ctx[0, 0] == 6 and query[0, 0] == 300
