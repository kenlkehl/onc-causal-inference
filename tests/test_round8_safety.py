"""V3.5 direct follow-up diagnostics must see the pre-transform measurements."""

from __future__ import annotations

import numpy as np
import pytest

from oci.swarm_pipeline import unified_v3 as v
from oci.swarm_pipeline.encounter_splits import EncounterSplits
from oci.swarm_pipeline.schema import FactualStudy, PatientEncounter, PatientHistory


def visits(n):
    return PatientHistory(encounters=(PatientEncounter(-12, "office", ("J10",)),) * n)


def gap(source):
    # Six treated people with seven records lose support. A treated person
    # with eight records remains observed. Both counts clip to the same
    # feature in the auxiliary regression. The two strata must stay distinct.
    count = np.repeat([1, 7, 8], [390, 8, 2])
    a = np.r_[np.arange(390) % 2, [1] * 6 + [0, 0, 1, 0]]
    time = np.where((a == 1) & (count == 7), 0.5, 10.0)
    q = np.array([1, 7, 8])
    histories = (
        tuple(map(visits, count)) if source == "visit" else (visits(1),) * len(count)
    )
    query = tuple(map(visits, q)) if source == "visit" else (visits(1),) * 3
    manual = {}
    if source == "integer":
        manual = {
            "X_manual_ctx": (np.int64(2**60) + count[:, None]),
            "X_manual_q": (np.int64(2**60) + q[:, None]),
        }
    return FactualStudy(
        "input",
        "rmst",
        "multimodal",
        a,
        time,
        3,
        histories_ctx=histories,
        histories_q=query,
        event_indicator_ctx=np.zeros_like(a),
        event_time_ctx=time,
        rmst_horizon=10.0,
        **manual,
    )


@pytest.mark.parametrize("source", ["visit", "integer"])
def test_distinct_followup_levels_after_clipping_or_casting(source):
    s = gap(source)
    p = v.UnifiedCausalPipelineV35(
        n_folds=2,
        n_fold_jobs=1,
        use_neural_text=False,
        use_neural_numeric=False,
        encounter_mode="presence",
        cf_trees=8,
    ).fit_predict(s, seed=0)
    assert p.extra["point_estimate_withheld"]
    assert p.extra["abstention_reason"] != "treatment_positivity_violation"
    assert p.extra["followup_unsupported_query_mask"] == [False, True, False]
    assert not p.extra["encounters"]["folds"]


def test_support_replaces_measurements_only():
    s = gap("integer")
    splits = EncounterSplits("presence", s.histories_ctx, s.histories_q, s.n_ctx, s.n_q)
    splits.prepare_diagnostics()
    direct = v._direct_rmst_inputs([("note", 0, 2), ("manual", 2, 4)], s, splits)
    assert set(direct) == {2} and direct[2][0].dtype == np.int64
    z = np.zeros((s.n_ctx, 4))
    assert max(v._rmst_sensitivity_cells(z, s.n_ctx, direct)) == 2
    z[:, 0] = np.arange(len(z))
    assert v._rmst_sensitivity_cells(z, s.n_ctx, direct) is None


def test_missing_recording_state_is_not_an_imputed_count():
    observed = (visits(1), PatientHistory(), visits(3), visits(7))
    enc = EncounterSplits("presence", observed, observed, 4, 4)
    enc.prepare_diagnostics()
    raw = enc.support[0]
    data = enc.diagnostics[0].values
    cols = [
        j
        for j in range(raw.shape[1])
        if np.isnan(raw[1, j])
        and np.unique(raw[:, j]).size == 4
        and np.isclose(data[1, j], data[2, j])
    ]
    assert cols
    direct = v._direct_rmst_inputs([("encounter", 0, raw.shape[1])], gap("visit"), enc)
    levels, query = v._direct_support_codes(*direct[cols[0]])
    assert levels[1] != levels[2]
    np.testing.assert_array_equal(levels, query)
