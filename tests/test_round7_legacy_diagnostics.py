"""Only V3.5 adds detailed encoder receipts to the common exit paths."""

from types import SimpleNamespace

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as u
from oci.swarm_pipeline.schema import FactualStudy

DETAILS = {
    "neural_embedder_class",
    "neural_chunk_overlap",
    "neural_chunk_pooling",
    "neural_note_pooling",
    "neural_patient_pooling",
    "neural_max_chunks_per_note",
    "neural_max_length",
}


@pytest.mark.parametrize(
    "cls",
    [
        u.NestedSmallBaseline,
        u.UnifiedCausalPipelineV3,
        u.UnifiedCausalPipelineV31,
        u.UnifiedCausalPipelineV32,
        u.UnifiedCausalPipelineV33,
        u.UnifiedCausalPipelineV34,
        u.UnifiedCausalPipelineV35,
    ],
)
def test_sparse_support_keeps_legacy_resolution_keys(cls):
    a = (np.arange(12) == 0).astype(np.int8)
    s = FactualStudy(
        "short",
        "binary",
        "tabular_only",
        a,
        (np.arange(12) % 2).astype(float),
        2,
        np.zeros((12, 1)),
        np.zeros((2, 1)),
    )
    p = cls(use_neural_text=False).fit_predict(s)
    assert p.extra["abstained"]
    assert p.extra["neural_text_active"] is False
    assert DETAILS.intersection(p.extra) == (
        DETAILS if cls is u.UnifiedCausalPipelineV35 else set()
    )
    assert "numeric_preparation" not in p.extra


@pytest.mark.parametrize(
    "cls", [u.UnifiedCausalPipelineV34, u.UnifiedCausalPipelineV35]
)
def test_followup_withholding_keeps_version_specific_provenance(cls):
    a = (np.arange(12) % 2).astype(np.int8)
    s = FactualStudy(
        "censored",
        "rmst",
        "tabular_only",
        a,
        np.full(12, 0.2),
        2,
        np.zeros((12, 1)),
        np.zeros((2, 1)),
        horizon=1.0,
        event_ctx=np.zeros_like(a),
    )
    resolution = u._NeuralResolution(None, False, None, None, None, "no_notes_in_study")
    numeric = SimpleNamespace(
        active=False,
        weights_sha256=None,
        device_used=None,
        model_path=None,
        fallback_reason="no_notes_in_study",
    )
    p = cls(use_neural_text=False)._abstain_insufficient_followup_v34(
        s, a, {}, resolution, numeric
    )
    detailed = cls is u.UnifiedCausalPipelineV35
    assert p.extra["point_estimate_withheld"]
    assert DETAILS.intersection(p.extra) == (DETAILS if detailed else set())
    assert ("numeric_preparation" in p.extra) is detailed
    if detailed:
        assert p.extra["numeric_preparation"]["reason"] == numeric.fallback_reason
