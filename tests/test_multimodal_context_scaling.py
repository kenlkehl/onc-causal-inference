"""Stage 3 at large contexts: host-resident note streams, partial-gradient temporal encoding,
the Stream-B context cap, and the sealed adapter's host-memory encoding cache."""

from __future__ import annotations

import pytest
import torch

from oci.longitudinal import multimodal_pfn as mm
from oci.longitudinal.note_numbers import NoteNumericStreamData, days_to_event_times


def _encoder(chunk: int = 4, **kw):
    cfg = mm.MultimodalPFNConfig(learned_temporal_dim=8, event_width=32, event_layers=1, event_heads=2,
                                 enable_note_numeric_stream=True, note_hidden_dim=16, temporal_chunk_size=chunk,
                                 note_chunk_pooling=True, note_type_embedding=True, enable_text_adapter=True,
                                 text_adapter_bottleneck=8, enable_presence_features=True, **kw)
    torch.manual_seed(3)
    enc = mm.StructuredTemporalEncoder(cfg)
    with torch.no_grad():  # move the zero-initialized modules off zero so they matter
        for p in enc.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return enc


def _stream(n_patients: int, seed: int = 11, *, host: bool = False) -> NoteNumericStreamData:
    """A note stream as Streams A and C build it: float32 mention embeddings on the device, or
    (``host``) the same float16 values kept in host memory."""
    g = torch.Generator().manual_seed(seed)
    lengths = [int(x) for x in torch.randint(0, 4, (n_patients,), generator=g)]
    days = [sorted(float(-d) for d in torch.randint(1, 300, (n,), generator=g)) for n in lengths]
    total = sum(lengths)
    n_m, n_c = 3 * total, 5 * total
    m16 = torch.randn(n_m, 16, generator=g).half()
    stream = NoteNumericStreamData(
        note_embs=torch.randn(total, 16, generator=g),
        note_times=torch.tensor([t for d in days for t in days_to_event_times(d)], dtype=torch.float32).reshape(-1, 3),
        note_days=days,
        note_lengths=lengths,
        mention_ctx=m16 if host else m16.float(),
        mention_vals=torch.randn(n_m, generator=g),
        mention_note_idx=torch.sort(torch.randint(0, max(total, 1), (n_m,), generator=g)).values,
        chunk_embs=torch.randn(n_c, 16, generator=g).half(),
        chunk_note_idx=torch.sort(torch.randint(0, max(total, 1), (n_c,), generator=g)).values,
        note_type_ids=torch.randint(-1, 15, (total,), generator=g),
    )
    return stream


def _run(enc, stream, **kw):
    torch.manual_seed(0)
    enc.zero_grad(set_to_none=True)
    z = enc(None, note_stream=stream, **kw)
    (z * torch.linspace(-1, 1, z.numel()).reshape(z.shape)).sum().backward()
    return z.detach(), {n: p.grad.clone() for n, p in enc.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("n_patients", [3, 10])
def test_host_note_streams_give_the_device_stream_values_and_gradients(n_patients):
    enc = _encoder(chunk=4).train()
    z_dev, g_dev = _run(enc, _stream(n_patients))
    z_host, g_host = _run(enc, _stream(n_patients, host=True))
    assert torch.equal(z_dev, z_host)
    assert g_dev.keys() == g_host.keys() and g_dev
    for name in g_dev:
        assert torch.equal(g_dev[name], g_host[name]), name
    enc.eval()
    with torch.no_grad():
        assert torch.equal(enc(None, note_stream=_stream(n_patients)), enc(None, note_stream=_stream(n_patients, host=True)))


def test_grad_blocks_cover_the_requested_context_patients_and_every_query_block():
    enc = _encoder(chunk=4).train()
    blocks = enc.grad_blocks(23, context_count=18, grad_patients=8, grad_seed=5)
    ctx = [b for b in blocks if b[1] <= 18]
    query = [b for b in blocks if b[0] >= 18]
    assert [b[:2] for b in ctx] == [(0, 4), (4, 8), (8, 12), (12, 16), (16, 18)]
    assert [b[:2] for b in query] == [(18, 22), (22, 23)] and all(b[2] for b in query)
    covered = sum(e - s for s, e, g in ctx if g)
    assert 8 <= covered < 8 + 4 and not all(g for _, _, g in ctx)
    assert enc.grad_blocks(23, context_count=18, grad_patients=8, grad_seed=5) == blocks
    draws = {tuple(enc.grad_blocks(23, context_count=18, grad_patients=8, grad_seed=s)) for s in range(20)}
    assert len(draws) > 1
    # Full passes: no cap, few context patients, evaluation, or no gradients
    assert enc.grad_blocks(23, context_count=18, grad_patients=None) is None
    assert enc.grad_blocks(23, context_count=18, grad_patients=18) is None
    with torch.no_grad():
        assert enc.grad_blocks(23, context_count=18, grad_patients=8) is None
    assert enc.eval().grad_blocks(23, context_count=18, grad_patients=8) is None
    with pytest.raises(ValueError):
        enc.train().grad_blocks(5, context_count=6, grad_patients=2)


def test_partial_gradient_passes_keep_values_and_train_only_the_chosen_blocks():
    enc = _encoder(chunk=4).train()
    stream = _stream(18, seed=4)
    torch.manual_seed(0)
    z_full = enc(None, note_stream=stream)
    torch.manual_seed(0)
    z_part = enc(None, note_stream=stream, grad_patients=8, grad_seed=5)
    torch.testing.assert_close(z_part, z_full, rtol=1e-5, atol=1e-6)
    blocks = enc.grad_blocks(18, grad_patients=8, grad_seed=5)
    frozen = [i for s, e, g in blocks if not g for i in range(s, e)]
    trained = [i for s, e, g in blocks if g for i in range(s, e)]
    assert frozen and trained
    enc.zero_grad(set_to_none=True)
    z = enc(None, note_stream=stream, grad_patients=8, grad_seed=5)
    z[frozen].sum().backward()
    assert all(p.grad is None or not p.grad.any() for p in enc.parameters())
    enc.zero_grad(set_to_none=True)
    z = enc(None, note_stream=stream, grad_patients=8, grad_seed=5)
    z[trained].sum().backward()
    assert any(p.grad is not None and p.grad.any() for p in enc.parameters())


def test_partial_gradient_arguments_reach_the_encoder_only_when_set():
    assert mm._encoder_grad_kwargs(None, 42, 3, 1) == {}
    kw = mm._encoder_grad_kwargs(5000, 42, 3, 1)
    assert kw["encoder_grad_patients"] == 5000 and kw == mm._encoder_grad_kwargs(5000, 42, 3, 1)
    assert kw["encoder_grad_seed"] != mm._encoder_grad_kwargs(5000, 42, 3, 2)["encoder_grad_seed"]
    assert mm._encoder_partial_kwargs(None, 7, context_count=10) == {}
    assert mm._encoder_partial_kwargs(8, 7, context_count=10) == {"grad_patients": 8, "grad_seed": 7,
                                                                  "context_count": 10}


def test_trainer_checks_the_large_context_settings(tmp_path):
    base = {"run_dir": tmp_path / "r", "tabular_init_dir": tmp_path, "backbone_path": tmp_path}
    with pytest.raises(ValueError, match="encoder_grad_patients"):
        mm.train_multimodal_pfn(**base, encoder_grad_patients=0)
    with pytest.raises(ValueError, match="simulated_max_context"):
        mm.train_multimodal_pfn(**base, min_context_size=100, simulated_max_context=50)
    with pytest.raises(ValueError, match="eval_large"):
        mm.train_multimodal_pfn(**base, eval_large_studies=2)


def test_round01_preset_reaches_20000_patients_and_resumes_older_runs():
    from oci.longitudinal.multimodal_pfn_presets import get_preset

    train = get_preset("MultimodalTabularPFN_programs_round01")["train"]
    assert train["context_size"] == train["tabular_max_context"] == train["v23_max_context"] == 20000
    assert train["rich_max_context"] == 20000 and train["simulated_max_context"] == 5000
    assert train["host_note_stream"] is True and "encoder_grad_patients" not in train  # full gradients
    assert train["eval_context_size"] == 5000
    assert (train["eval_large_context_size"], train["eval_large_studies"]) == (20000, 4)
    args, _ = mm.parse_train_args(["train", "--run-dir", "/tmp/x", "--preset", "MultimodalTabularPFN_programs_round01"])
    assert args.host_note_stream and args.encoder_grad_patients is None and args.simulated_max_context == 5000
    legacy, _ = mm.parse_train_args(["train", "--run-dir", "/tmp/x", "--preset", "MultimodalTabularPFN_2026-12-09"])
    for key in ("host_note_stream", "encoder_grad_patients", "simulated_max_context", "eval_large_context_size",
                "eval_large_studies"):
        assert mm._ADDED_TRAIN_ARG_DEFAULTS[key] == getattr(legacy, key), key
    for name in ("MultimodalTabularPFN_2026-12-09", "MultimodalTabularPFN_2026-12-03",
                 "MultimodalTabularPFN_programs_round01_v23chunks64_2026-12-10"):
        assert not {"host_note_stream", "encoder_grad_patients", "simulated_max_context"} & set(
            get_preset(name)["train"])


# ---------------------------------------------------------------------------
# Sealed adapter: host-memory per-patient cache


def test_precomputed_features_move_between_devices_with_their_index_tensors_on_the_cpu():
    from oci.evaluation.sealed_fm_methods import merge_precomputed, precomputed_to
    from oci.longitudinal.model import SentenceBatch
    from oci.longitudinal.note_numbers import NumberMentionBatch

    def part(seed):
        g = torch.Generator().manual_seed(seed)
        ns = _stream(1, seed=seed)
        return mm.PrecomputedCohortFeatures(
            x_struct=torch.randn(1, 5, generator=g), x_nadir_peak=None, code_raw=None, lex_raw=None,
            sb_all=SentenceBatch(unique_embs=torch.randn(2, 4, generator=g), flat_idx=torch.tensor([0, 1, 1]),
                                 patient_ids=torch.zeros(3, dtype=torch.long), num_patients=1,
                                 unique_texts=(f"a{seed}", "b")),
            sb_latest=None,
            nb=NumberMentionBatch(unique_embs=torch.randn(1, 4, generator=g), flat_emb_idx=torch.tensor([0]),
                                  values=torch.tensor([1.5]), patient_ids=torch.tensor([0]),
                                  note_pos=torch.tensor([0.5]), note_idx=torch.tensor([0]), num_patients=1,
                                  unique_templates=("t",)),
            note_stream=ns, x_note_meta=None, note_ngrams=None, x_presence=torch.ones(1, 3),
            unit_counts=torch.tensor([[3, 4]]),
        )

    parts = [part(1), part(2), part(3)]
    on_host = [precomputed_to(p, "cpu") for p in parts]
    merged_direct = merge_precomputed(parts)
    merged_host = precomputed_to(merge_precomputed(on_host), "cpu", keep_note_stream=True)
    assert torch.equal(merged_direct.x_struct, merged_host.x_struct)
    assert merged_direct.sb_all.unique_texts == merged_host.sb_all.unique_texts
    assert torch.equal(merged_direct.sb_all.unique_embs, merged_host.sb_all.unique_embs)
    assert torch.equal(merged_direct.nb.flat_emb_idx, merged_host.nb.flat_emb_idx)
    assert torch.equal(merged_direct.note_stream.chunk_embs, merged_host.note_stream.chunk_embs)
    assert torch.equal(merged_direct.unit_counts, merged_host.unit_counts)
    assert merged_host.unit_counts.device.type == "cpu"
    kept = precomputed_to(merged_direct, "cpu", keep_note_stream=True)
    assert kept.note_stream is merged_direct.note_stream
