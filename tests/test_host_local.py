"""Check CPU projection routing and compatibility with local feature selection."""

import argparse
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oci.note_learning import inference
from oci.representation_lab import host_local, local_support
from oci.representation_lab.number_inference import JoinedReader
from scripts.estimator_lab import numeric_driver, portable_numbers
from scripts.estimator_lab.stability_example import example

ROOT = portable_numbers.MODEL / "learned_history_large"


def test_host_projection_option_and_package():
    p = argparse.ArgumentParser()
    numeric_driver.options(p)
    args = ["context", "query", "out", "--endpoint", "continuous"]
    assert not p.parse_args(args).cpu_local
    assert p.parse_args([*args, "--device", "cuda", "--cpu-local"]).cpu_local
    assert (
        "oci/representation_lab/host_local.py" in portable_numbers.inference_sources()
    )


def test_cpu_reader_is_unchanged():
    model = inference.load(ROOT)
    with pytest.raises(TypeError):
        host_local.attach(model, ROOT)
    combined = replace(model, reader=JoinedReader(model.reader, object()))
    assert host_local.attach(combined, ROOT) is combined


def test_dispatch_shared_encoder_and_keep_context_local():
    original = inference.load(ROOT).reader
    fake = SimpleNamespace(
        sequence=original.sequence,
        basis=original.basis,
        reference=original.reference,
        device=original.device,
        shared=lambda z: np.ones((z.n, len(original.basis.singular))),
    )
    reader = host_local.HostLocal(
        **{attr.name: getattr(original, attr.name) for attr in fields(original)},
        shared_reader=fake,
    )
    reader = replace(reader, rank=6)
    docs = reader.encode([example(i, query=True)["notes"] for i in range(20)])
    fitted, x = reader.fit_context(docs)
    assert fitted.diagnostics()["local_columns"] == 6
    np.testing.assert_array_equal(x[:, :-6], 1.0)
    assert x[:, -6:].std() > 0.5
    other = reader.encode([example(89, query=True)["notes"]])
    np.testing.assert_array_equal(fitted.transform(other)[:, :-6], 1.0)
    with pytest.raises(ValueError):
        replace(
            reader,
            shared_reader=SimpleNamespace(reference=SimpleNamespace(tokenizer="bad")),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="checks the split between two devices"
)
def test_frozen_projection_from_gpu_reader_matches_cpu_features():
    history = inference.load(ROOT)
    gpu = inference.load(ROOT, device="cuda")
    combined = replace(gpu, reader=JoinedReader(gpu.reader, object()))
    revised = host_local.attach(combined, ROOT)
    reader = revised.reader.history
    assert reader.device.type == "cpu"
    assert reader.shared_reader is gpu.reader
    assert revised.reader.numbers is combined.reader.numbers
    assert local_support.attach(revised, "compact").reader.reader is revised.reader
    records = [example(i, query=True)["notes"] for i in range(80)]
    c0, x0 = history.reader.fit(records)
    c1, x1 = reader.fit(records)
    count = c0.diagnostics()["shared_columns"]
    assert count < x1.shape[1]
    np.testing.assert_array_equal(x0[:, count:], x1[:, count:])
    np.testing.assert_allclose(x0[:, :count], x1[:, :count], atol=5.0e-4, rtol=1.0e-4)
    q = [example(i, query=True)["notes"] for i in range(90, 95)]
    np.testing.assert_array_equal(c0.read(q)[:, count:], c1.read(q)[:, count:])
