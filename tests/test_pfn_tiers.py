"""Tests for the foundation-model seed and design-split registry (oci/evaluation/tiers.py)."""

from __future__ import annotations

import copy
import json

import pytest

from oci.evaluation.tiers import (
    SEALED_MARKER,
    TierRegistry,
    TierViolation,
    TrainingStream,
    assert_not_test_tier,
    is_sealed_path,
)


def _registry(data):
    raw = json.dumps(data, sort_keys=True).encode()
    import hashlib

    return TierRegistry(data, hashlib.sha256(raw).hexdigest())


@pytest.fixture
def bundled():
    return TierRegistry.load()


def test_bundled_registry_is_disjoint_from_the_production_training_streams(bundled):
    streams = [
        # scripts/train_sparse_tabular_causal_pfn_2026-12-09.sh (seed 42, 45k steps, accumulation 12)
        TrainingStream("tabular_prior", seed=42, steps=45_000, grad_accum=12),
        # MultimodalTabularPFN / mmai_v23 stage-3 recipes (seed 42)
        TrainingStream("mmai_v23", seed=42, steps=5_000, micro_steps=100),
    ]
    bundled.assert_disjoint(streams)
    assert len(bundled.sha256) == 64


def test_episode_seeds_are_odd_distinct_and_bounded(bundled):
    seeds = bundled.episode_seeds("tabular_prior", "selection", 64)
    assert len(set(seeds)) == 64 and all(s % 2 == 1 for s in seeds)
    low, high = bundled.seed_range("tabular_prior", "selection")
    assert low <= min(seeds) and max(seeds) <= high
    with pytest.raises(TierViolation, match="allows 512"):
        bundled.episode_seeds("tabular_prior", "selection", 513)


def test_registry_flags_the_legacy_shared_selection_and_final_seeds(bundled):
    # Before the registry, multimodal_pfn's mid-training monitor and its final
    # evaluation both used seed 42, and mmai_v23 used 777_001 for both.
    data = copy.deepcopy(dict(bundled.data))
    data["generators"]["mmai_v23"]["purposes"]["validation_final"]["base"] = (
        data["generators"]["mmai_v23"]["purposes"]["selection"]["base"]
    )
    with pytest.raises(TierViolation, match="share a base seed"):
        _registry(data).assert_disjoint()

    data = copy.deepcopy(dict(bundled.data))
    data["generators"]["nemotron_longitudinal"]["purposes"] = {
        "selection": {"base": 42},
        "validation_final": {"base": 42},
    }
    with pytest.raises(TierViolation, match="share a base seed"):
        _registry(data).assert_disjoint()


def test_registry_flags_overlapping_purpose_ranges(bundled):
    data = copy.deepcopy(dict(bundled.data))
    data["generators"]["tabular_prior"]["purposes"] = {
        "selection": {"base": 100, "max_studies": 512},
        "validation_final": {"base": 300, "max_studies": 100},
    }
    with pytest.raises(TierViolation, match="overlaps"):
        _registry(data).assert_disjoint()


def test_training_streams_are_even_and_never_collide_with_odd_evaluation_seeds(bundled):
    stream = TrainingStream("tabular_prior", seed=3, steps=10_000_000, grad_accum=12)
    low, high, parity = stream.seed_range()
    assert parity == 0 and low <= bundled.seed_range("tabular_prior", "selection")[0] <= high
    bundled.assert_disjoint([stream])  # overlapping range, different parity


def test_eval_seed_guard_rejects_seeds_from_another_purpose(bundled):
    selection = bundled.episode_seeds("tabular_prior", "selection", 4)
    bundled.assert_eval_seed_allowed("tabular_prior", "selection", selection)
    with pytest.raises(TierViolation, match="selection range"):
        bundled.assert_eval_seed_allowed("tabular_prior", "validation_final", selection)


def test_design_split_is_disjoint_complete_and_stable(bundled):
    designs = [f"design_{i:04d}" for i in range(2000)]
    selection = bundled.design_split(designs, "selection")
    validation = bundled.design_split(designs, "validation_final")
    assert not set(selection) & set(validation)
    assert sorted(selection + validation) == sorted(designs)
    assert 0.2 < len(selection) / len(designs) < 0.3
    assert bundled.design_split(designs, "selection") == selection
    with pytest.raises(KeyError):
        bundled.design_split(designs, "test")


def test_sealed_marker_guard(tmp_path, bundled):
    open_dir = tmp_path / "validation" / "corpus"
    sealed_dir = tmp_path / "test_iid" / "corpus"
    open_dir.mkdir(parents=True)
    sealed_dir.mkdir(parents=True)
    (tmp_path / "test_iid" / SEALED_MARKER).write_text("sealed\n")
    target = sealed_dir / "patients.parquet"
    target.write_bytes(b"")
    assert not is_sealed_path(open_dir)
    assert is_sealed_path(target)
    assert_not_test_tier(open_dir)
    with pytest.raises(TierViolation, match="sealed test-tier"):
        assert_not_test_tier(target)
    assert_not_test_tier(target, allow_sealed=True)
    assert bundled.sealed_tiers == frozenset({"test_iid", "test_shift"})
