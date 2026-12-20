import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.note_learning.directions import Projection
from oci.note_learning.records import Histories
from oci.representation_lab import number_inference as live
from oci.representation_lab import readers, streams
from scripts.estimator_lab import numeric_patient, pfn_values
from scripts.estimator_lab.confirm_models import digest


def mock_stream():
    # Mention, embedding and document orders all differ.
    num = SimpleNamespace(
        patient_ids=torch.tensor([0, 0, 0, 1]),
        values=torch.tensor([1.5, 2.0, 3.0, 4.0]),
        unique_embs=torch.arange(3 * 384, dtype=torch.float32).reshape(3, 384) / 256,
        note_idx=torch.tensor([1, 0, 1, 0]),
        flat_emb_idx=torch.tensor([0, 2, 1, 0]),
        unique_templates=("a", "b", "c"),
        note_pos=torch.tensor([0.0, 1.0, 0.5, 0.0]),
    )
    notes = SimpleNamespace(
        note_lengths=[2, 1],
        note_days=[[-13.0, -12.0], [-1.0]],
        chunk_note_idx=torch.tensor([1, 2, 0, 1]),
        chunk_embs=torch.arange(4 * 384, dtype=torch.float32).reshape(4, 384) / 128,
    )
    return num, notes


def test_direct_batch_equals_original_shard(tmp_path, monkeypatch):
    num, notes = mock_stream()

    def fake(*args, unit_counts_out, **kwargs):
        unit_counts_out.extend([(3, 3), (1, 1)])
        return None, None, num, notes

    for m in [pfn_values, live]:
        monkeypatch.setattr(m, "encode_cohort_notes_and_numbers", fake)
    data = pfn_values.encode([{}, {}], None, None, "cpu")
    path = tmp_path / "shard.npz"
    np.savez(path, rows=np.array([5, 7]), **data)
    saved = streams.Store.load(path).batch([0, 1])
    value, _ = live.chunked([{}, {}], None, None, "cpu", block=384)
    for k in ("values", "mention_note", "anchors", "chunks", "chunk_note"):
        torch.testing.assert_close(getattr(saved, k), getattr(value, k), rtol=0, atol=0)
    np.testing.assert_array_equal(value.days, saved.days)
    np.testing.assert_array_equal(value.lengths, saved.lengths)
    assert value.values.tolist() == [2.0, 1.5, 3.0, 4.0]
    num.note_idx[0] = 2
    with pytest.raises(ValueError):
        live.packed(num, notes, "cpu")


def test_dates_stable_and_no_future_information():
    early = {"text": "x", "day_from_index": -1}
    a = {"text": "p", "day_from_index": 0}
    b = {"text": "q", "day_from_index": 0}
    assert live.ordered([[a, early, b], None]) == [[early, a, b], []]
    with pytest.raises(ValueError):
        live.ordered([[early, {"day_from_index": 1, "text": ""}]])


def test_missing_history_results_are_missing():
    with torch.random.fork_rng(devices=[]):
        pool = readers.PFNReader(readers.Config("pfn")).eval()
    ref = Projection(np.zeros(128), np.eye(128)[:, :3], np.eye(3), np.ones(3))
    model = live.NumericReader(torch.nn.Identity().eval(), None, pool, ref)
    empty = Histories(
        np.empty(0, np.uint16), np.zeros(1, int), np.empty(0), np.zeros(4, int)
    )
    out, info = model.transform(empty, None)
    assert out.shape == (3, 3) and np.isnan(out).all() and info["missing"] == 3
    with pytest.raises(ValueError):
        replace(model, block=0)


def test_reader_export_contains_no_training_tensors(tmp_path):
    root = tmp_path / "encoder"
    root.mkdir()
    for name in live.BACKBONE:
        (root / name).write_bytes(b"test")
    cfg = readers.Config("pfn")
    with torch.random.fork_rng(devices=[]):
        model = readers.Model(cfg)
    declaration = {
        "group": "auxiliary",
        "encoder": digest(root / "model.safetensors"),
        "vocab": digest(root / "tokenizer.json"),
        "codec": "old",
    }
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "info": {"config": vars(cfg), "spec": {"records": {"A": declaration}}},
            "weights": model.state_dict(),
            "training_traces": torch.ones(6),
        },
        checkpoint,
    )
    projection = Projection(np.zeros(128), np.eye(128)[:, :80], np.eye(80), np.ones(80))
    file = tmp_path / "axes.npz"
    projection.save(file, digest(checkpoint))
    out = tmp_path / "bundle"
    numeric_patient.export(checkpoint, file, root, out)
    assert {p.name for p in out.iterdir()} == {"model.json", *live.PARAMETERS}
    meta = json.loads((out / "model.json").read_text())
    axes = Projection.load(out / "axes.npz", meta["sha256"]["pooling.pt"])
    np.testing.assert_array_equal(axes.basis, projection.basis)
    state = torch.load(out / "pooling.pt", weights_only=True)
    assert set(state) == set(model.reader.state_dict()) and not any(
        k.startswith("head.") for k in state
    )
    with pytest.raises(FileExistsError):
        numeric_patient.export(checkpoint, file, root, out)
    (root / "tokenizer.json").write_bytes(b"wrong")
    with pytest.raises(ValueError):
        numeric_patient.export(checkpoint, file, root, tmp_path / "wrong")


def test_cli_ordering_and_series(tmp_path, monkeypatch):
    from scripts.estimator_lab import numeric_driver as cli

    body = {
        "notes": [{"text": "Some text", "day_from_index": -1}],
        "series": {"measurement": [[-1, 5]]},
    }
    context = [dict(**body, id=str(i), treatment=i % 2, y=i % 3 == 0) for i in range(9)]
    query = [dict(**body, id="external")]
    c = tmp_path / "known"
    q = tmp_path / "new"
    c.write_text("".join(json.dumps(row) + "\n" for row in context))
    q.write_text(json.dumps(query[0]) + "\n")
    (tmp_path / "model.json").write_text("{}")

    class Predictor:
        def predict(self, **data):
            assert data["order_repeats"] == 5 and len(data["context_ids"]) == 9
            assert len(data["series"]) == 9 and len(data["query_series"]) == 1
            assert data["query_notes"] == [body["notes"]]
            assert len(data["y"]) == 9
            scores = {
                k: np.zeros(1)
                for k in (
                    "mu0",
                    "mu1",
                    "cate",
                    "order_mu0_sd",
                    "order_mu1_sd",
                    "order_cate_sd",
                    "order_cate_min",
                    "order_cate_max",
                )
            }
            return dict(
                **scores,
                ate=0.0,
                context_by_arm=[5, 4],
                numeric_context={},
                numeric_query={},
                shared_columns=80,
                local_columns=8,
                local_contexts=9,
                local_status="active",
                local_method="rotation",
                order_repeats=5,
                tied_context_columns=0,
                order_cate_rms_sd=0.0,
                order_cate_max_sd=0.0,
                order_ate_sd=0.0,
                series_context={"matched": 9},
                series_query={},
                series_columns=64,
                series_channels=1,
            )

    monkeypatch.setattr(cli.history, "load", lambda *a, **kw: Predictor())
    monkeypatch.setattr(cli.numbers, "attach", lambda model, *a, **kw: model)
    monkeypatch.setattr(cli.events, "attach", lambda model, *a, **kw: model)
    args = SimpleNamespace(
        out=tmp_path / "output",
        context=c,
        query=q,
        endpoint="binary",
        embedded=0,
        history=tmp_path,
        numbers=tmp_path,
        backbone=tmp_path,
        horizon=None,
        device="cpu",
        order_repeats=5,
        series_model=tmp_path,
        patients=16,
        block=384,
    )
    cli.infer(args)
    assert args.out.stat().st_mode & 0o077 == 0
    row = json.loads(args.out.read_text())
    assert row["patients"][0]["order_cate_sd"] == 0.0
    assert (
        row["order_sensitivity"]["order_repeats"] == 5
        and row["series_context"]["matched"] == 9
    )
    with pytest.raises(FileExistsError):
        cli.infer(args)
    args.out = tmp_path / "mistake"
    args.series_model = None
    with pytest.raises(ValueError):
        cli.infer(args)
    q.write_text(json.dumps(dict(query[0], treatment=1)) + "\n")
    with pytest.raises(ValueError):
        cli.infer(args)
