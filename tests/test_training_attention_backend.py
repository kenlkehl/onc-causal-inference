"""Training keeps attention off PyTorch's cuDNN backend, which leaked host memory per step."""

from __future__ import annotations

import pytest
import torch

import oci.longitudinal.multimodal_pfn as multimodal_pfn
import oci.tabular_pfn.training as tabular_training

_BACKENDS = ("cudnn", "flash", "mem_efficient", "math")


def _flags():
    return {name: getattr(torch.backends.cuda, f"{name}_sdp_enabled")() for name in _BACKENDS}


@pytest.fixture
def saved_flags():
    before = _flags()
    yield before
    for name, value in before.items():
        getattr(torch.backends.cuda, f"enable_{name}_sdp")(value)


class _Called(Exception):
    pass


def _raise_called():
    raise _Called


def test_disable_cudnn_attention_leaves_the_other_backends(saved_flags):
    tabular_training.disable_cudnn_attention()
    after = _flags()
    assert after["cudnn"] is False
    assert {k: v for k, v in after.items() if k != "cudnn"} == {
        k: v for k, v in saved_flags.items() if k != "cudnn"
    }


def test_tabular_training_turns_off_cudnn_attention_first(monkeypatch, tmp_path):
    monkeypatch.setattr(tabular_training, "disable_cudnn_attention", _raise_called)
    with pytest.raises(_Called):
        tabular_training.run_tabular_training(tmp_path / "run", steps=1, device="cpu")
    assert not (tmp_path / "run").exists()


def test_multimodal_pfn_training_turns_off_cudnn_attention_first(monkeypatch, tmp_path):
    monkeypatch.setattr(multimodal_pfn, "disable_cudnn_attention", _raise_called)
    with pytest.raises(_Called):
        multimodal_pfn.train_multimodal_pfn(
            run_dir=tmp_path / "run",
            tabular_init_dir=tmp_path / "head",
            backbone_path=tmp_path / "backbone",
            device="cpu",
        )
    assert not (tmp_path / "run").exists()
