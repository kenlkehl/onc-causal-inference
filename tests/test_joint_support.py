"""Conjunctions of narrative traits and baseline measurements, with no oracle inputs."""

import math
from dataclasses import replace

import numpy as np
import pytest

from oci.swarm_pipeline.featurizer_v2 import MultimodalLongitudinalFeaturizerV2
from oci.swarm_pipeline.joint_support import (
    _factor_groups,
    _scan,
    joint_assignment_screen,
)
from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote


def _simple(m=640):
    x = np.arange(m)
    g = x % 2 == 0
    a = np.array([0, 1, 1, 0] * (m // 4))
    a[g & (x < 280)] = 1
    q = np.array([168, 18, 54, 283, 288, 500, np.nan])
    h = np.array([True, False, True, True, True, False, True])
    return [(g, h)], [(None, "X", x, q)], a


def test_direction_scale_membership_and_reversal():
    groups, axes, a = _simple()
    expected = [True, False, True, False, False, False, False]
    for t in (a, 1 - a):
        for unit in (-3, 0.05, 1):
            _, source, x, xq = axes[0]
            stat, warn = _scan(
                groups, [(None, source, unit * x + 20, unit * xq + 20)], t, len(xq)
            )
            assert stat["hard"]
            assert stat["strongest"]["missing_arm"] == 1 - int(t[0])
            assert stat["strongest"]["n_cell"] == 140
            assert stat["hits"] == 1
            assert stat["tests"] == 6
            assert stat["min_run"] == math.ceil(math.log(0.05 / 6) / math.log(0.92))
            assert stat["strongest"]["family_bound"] == pytest.approx(6 * 0.92**140)
            assert warn.tolist() == expected


def test_ties_are_not_split_and_prefix_has_no_fitted_threshold_from_query():
    groups, axes, a = _simple()
    _, source, x, xq = axes[0]
    # One control has the same context value as the whole low tail.
    x[:281] = 12
    a[280] = 0
    observations = []
    for order in [np.arange(len(x)), np.arange(len(x))[::-1]]:
        fitted = _scan(
            [(groups[0][0][order], groups[0][1])],
            [(None, source, x[order], xq)],
            a[order],
            len(xq),
        )
        observations.append(fitted[0])
        assert not np.any(fitted[1])
    assert observations[0] == observations[1]
    assert observations[0]["hits"] == 0


def test_prefix_count_is_not_the_entire_context_and_small_mass_only_warns():
    groups, axes, a = _simple(5000)
    diag, warn = _scan(groups, axes, a, 7)
    assert diag["context_rows"] == 140 and not diag["hard"] and warn.any()
    assert not _scan(groups, axes, a, 7, floor=0.005)[1].any()


def test_ambiguous_history_keeps_the_measurement_constraint():
    groups, axes, a = _simple()
    diag, warn = _scan(groups, axes, a, 7, unknown=np.ones(7, dtype=bool))
    assert diag["localized_rows"] == 0
    assert diag["ambiguous_rows"] == 3
    assert not warn.any()
    assert diag["query_ambiguous"] == [True, True, True, False, False, False, False]


def test_missing_rows_and_reflected_factors():
    x = np.array([-1, -2, -1, -2, +1, +2, +2, +1, 0.0])[:, None]
    xq = np.array([-1, 0.0, 1])[:, None]
    pairs = []
    for d in (1, -1):
        grp = _factor_groups(d * x, d * xq, x != 0, xq != 0, min_group=3)
        assert len(grp) == 2
        pairs.append({(tuple(g), tuple(q)) for g, q, _ in grp})
        assert not any(g[-1] or q[1] for g, q, _ in grp)
    assert pairs[0] == pairs[1]


def _crossed():
    x = np.arange(800)
    z = x % 2 == 0
    a = np.array([0, 1, 1, 0] * 200)
    a[z & (x < 348)] = 1

    def history(t):
        return PatientHistory((PatientNote(-10.0, "rounds", t),))

    h = [history(t) for t in ("even amber.", "odd cobalt.", "unseen document.")]
    q = np.array([90, 90, 90, 750, 750], dtype=float)
    study = FactualStudy(
        "fixture",
        "binary",
        "multimodal",
        a,
        (x % 3 == 0).astype(float),
        len(q),
        x[:, None].astype(float),
        q[:, None],
        histories_ctx=tuple(h[i] for i in (~z).astype(int)),
        histories_q=tuple(h[i] for i in (0, 1, 2, 0, 2)),
    )
    study.validate()
    return study


def _screen(s):
    cache = MultimodalLongitudinalFeaturizerV2(note_embedder=None).prepare_cache(s)
    return joint_assignment_screen(s, cache)


def test_factors_on_novel_text_keep_clinical_restriction():
    s = _crossed()
    a, q = _screen(s)
    assert a["hard"] and a["factors"]["hard"]
    assert q.tolist() == [True, False, False, False, False]
    assert a["query_ambiguous"] == [False, False, True, False, False]
    for i in range(s.n_q):
        b, w = _screen(
            replace(
                s,
                n_q=1,
                X_manual_q=s.X_manual_q[[i]],
                histories_q=(s.histories_q[i],),
                Y_ctx=1 - s.Y_ctx,
            )
        )
        assert b["hard"] == a["hard"]
        for j in ("lexical", "factors"):
            assert b[j]["strongest"] == a[j]["strongest"]
            assert b[j]["level"] == 0.025
        assert w[0] == q[i]
        assert b["query_ambiguous"][0] == a["query_ambiguous"][i]
    mirrored, m = _screen(replace(s, A_ctx=1 - s.A_ctx))
    assert np.all(m == q) and mirrored["hard"]


def test_viable_control_and_no_text():
    s = _crossed()
    t = replace(s, A_ctx=np.array([0, 1, 1, 0] * 200))
    for study in [
        t,
        replace(t, histories_ctx=None, histories_q=None, modality="tabular_only"),
    ]:
        diag, warn = _screen(study)
        assert not diag["hard"] and not warn.any()
        assert diag["active"] == (study.histories_ctx is not None)


def test_unrelated_known_topic_is_not_evidence_about_missing_axis():
    from oci.swarm_pipeline.phrase_factors import fit_sentence_factors

    # Independent pairs of opposing observations, with all four combinations.
    a = np.tile([1, 1, 0, 0], 200)
    b = np.tile([True, False, True, False], 200)
    train = [
        frozenset(("one" if x else "two", "three" if y else "four"))
        for x, y in zip(a, b)
    ]
    query = [
        frozenset(words.split())
        for words in ("one", "two", "three", "four", "two three")
    ]
    z, zq, have, known = fit_sentence_factors(
        train, query, return_known=True, axis_known=True
    )
    assert z.shape == have.shape == (800, 2)
    assert have.all()
    assert known.sum(1).tolist() == [1, 1, 1, 1, 2]
    groups = _factor_groups(z, zq, have, known, min_group=12)
    diag, warning = _scan(groups, [], np.where(a, 1, (np.arange(len(a)) // 4) % 2), 5)
    assert diag["hard"]
    assert diag["localized_rows"] == 1
    assert diag["query_ambiguous"] == [False, False, True, True, False]
    assert warning.tolist() == [True, False, False, False, False]
    for rows in ([], train[:4]):
        x, xq, present, qpresent = fit_sentence_factors(
            rows, query, return_known=True, axis_known=True
        )
        assert present.shape == x.shape == (len(rows), 0)
        assert qpresent.shape == xq.shape == (len(query), 0)
