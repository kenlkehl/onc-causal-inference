"""A constant nonbinary recording plus missingness supplies one predictor."""

from types import SimpleNamespace

import numpy as np

from oci.swarm_pipeline import followup_support as fs
from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline.schema import PatientHistory, PatientNote
from oci.swarm_pipeline.sparse_propensity import sparse_propensity


def _constant_values(m):
    i = np.arange(200)
    seen = (i // 2) % 3 > 0
    x = np.where(seen, m, np.nan)[:, None]
    q = np.array([[m], [m / 2], [m * 2], [np.nan]])
    return i, seen, x, q


def test_constant_values_do_not_create_spurious_followup_warning_differences():
    for m in (1.0, 0.1):
        i, seen, x, q = _constant_values(m)
        arm = (i // 2) % 2
        t = np.where(seen & (arm == 1), 0.5, 1.0)
        s = SimpleNamespace(
            n_ctx=len(i),
            n_q=4,
            X_manual_ctx=x,
            X_manual_q=q,
            histories_ctx=None,
            histories_q=None,
            rmst_horizon=1.0,
        )
        res = fs.screen_followup_support(s, arm, t, np.zeros_like(i), folds=i % 2)
        assert len(res.hits) == 1
        assert res.warning.tolist() == [True, True, True, False]
        assert fs._structured(np.vstack((x, q)), i[::2]).shape[1] == 1


def test_constant_measurements_do_not_create_spurious_phrase_columns():
    i, seen, x, q = _constant_values(0.1)

    def data(values):
        rows = [
            PatientHistory(
                notes=(PatientNote(-1.0, "note", "routine"),),
                labs={"x": ((-1.0, v),)} if np.isfinite(v) else {},
            )
            for v in values[:, 0]
        ]
        return pa.prepare_phrase_inputs(rows, None)

    pred = pa.fit_phrase_candidates(
        data(x), data(q), (i // 2) % 2, seen.astype(float), binary=False
    )
    assert pred.basis.shape[1] == 1
    for values in (pred.mu0, pred.mu1):
        np.testing.assert_allclose(values[:3], values[0], atol=1e-12)
        assert values[0] > values[3] + 0.5


def test_sparse_propensity_constant_large_scale_with_missing_values():
    for m in (1.0, 1_000_000.1):
        i, seen, x, q = _constant_values(m)
        pred = sparse_propensity(x, q, seen ^ (i % 5 == 0))
        np.testing.assert_allclose(pred[:3], pred[0], atol=1e-12)
        assert pred[0] > pred[3] + 0.3


def test_constant_streams_and_same_day_duplicates_use_the_observed_value():
    for count in (1, 3, 7, 19):
        raw = [(-float(day), 0.1) for day in range(count) for _ in range(count)]
        assert pa._series_summary(raw) == (0.1, 0.1, 0.0, 0.0)


def test_training_range_excludes_all_missing_and_keeps_finite_variation():
    from oci.swarm_pipeline.observed_variation import observed_variation

    x = np.array([[np.nan, 1.0, 0.1, 0.0], [np.nan, np.nan, 0.1, 1.0e-15]])
    np.testing.assert_array_equal(observed_variation(x), [False, False, False, True])
    assert observed_variation(np.empty((0, 3))).tolist() == [False] * 3


def test_constant_repeated_lab_does_not_reconstruct_measurement_count():
    i = np.arange(200)

    def data(counts):
        rows = [
            PatientHistory(
                notes=(PatientNote(-1.0, "note", "routine"),),
                labs={"x": tuple((-float(j), 0.1) for j in range(count))},
            )
            for count in counts
        ]
        return pa.prepare_phrase_inputs(rows, None, exclude_cadence=True)

    pred = pa.fit_phrase_candidates(
        data(1 + 2 * (i % 2)), data([1, 2, 3, 4, 7]), (i // 2) % 2, i % 2, binary=False
    )
    assert pred.basis.shape[1] == 0
    np.testing.assert_allclose(pred.mu0, 0.5, atol=1e-12)
    np.testing.assert_allclose(pred.mu1, 0.5, atol=1e-12)
