"""Invented clinical phrases, measurement aliases and joint evidence."""

import numpy as np
import pytest

from oci.swarm_pipeline import joint_support as js
from oci.swarm_pipeline import phrase_adjustment as pa
from oci.swarm_pipeline.phrase_factors import fit_sentence_factors
from oci.swarm_pipeline.schema import PatientHistory, PatientNote
from tests.test_joint_support import _crossed, _screen


def _h(*text):
    return PatientHistory(
        tuple(PatientNote(-i, "visit", t) for i, t in enumerate(text))
    )


def test_repeated_eigenspace_keeps_three_levels():
    q = [frozenset((word,)) for word in ("high", "medium", "low")]
    data = q * 100
    z, v = fit_sentence_factors(data, q)
    assert z.shape == (300, 2)
    np.testing.assert_allclose(z.T @ z / len(z), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(v @ v.T, 3 * np.eye(3) - 1, atol=1e-12)
    np.testing.assert_allclose(fit_sentence_factors(data[::-1], q)[1], v, atol=1e-12)


def test_temporal_axes_include_opposite_histories_and_same_day_ties():
    up, down = _h("warm", "cool"), _h("cool", "warm")
    t = [up, down] * 64
    rows = t + [up, down, PatientHistory(up.notes[::-1] + up.notes)]
    a = np.arange(len(t)) % 2

    def compare(data):
        return pa._base_matrix(data, len(t), a)[0][-3:]

    x = compare(pa.prepare_phrase_inputs(rows, None))
    assert np.linalg.norm(x[0] - x[1]) > 1
    np.testing.assert_array_equal(x[0], x[2])
    y = compare(pa.prepare_phrase_inputs(rows, None, exclude_cadence=True))
    np.testing.assert_array_equal(y[0], y[1])
    same = PatientHistory(tuple(PatientNote(-1, "visit", w) for w in ("warm", "cool")))
    assert pa._parse_row(same, False) == pa._parse_row(
        PatientHistory(same.notes[::-1]), False
    )


@pytest.mark.parametrize("stream", ["vitals", "pros", "labs"])
@pytest.mark.parametrize("entry", [(2, 1), (-1, np.nan), (-1, np.inf), (np.nan, 2)])
def test_standalone_invalid_channel_is_rejected(stream, entry):
    row = PatientHistory(**{stream: {"x": ((-33, 5), entry)}})
    with pytest.raises(ValueError, match=stream):
        pa.prepare_phrase_inputs([row], None)


def test_units_and_wording_keep_a_channel_without_equating_molar_and_mass():
    def parse(s):
        return pa._parse_row(_h(s), False).series

    first = parse("Walk distance recorded as 320 meters today.")
    second = parse("Six minute walk reached 320 m today.")
    third = parse("Rapid walk reached 0.32 kilometres today.")
    common = first.keys() & second.keys()
    assert common and any("walk" in key[1] for key in common)
    for k in common:
        assert first[k] == second[k]
    other = parse("Walk distance recorded as 32000 cm today.")
    assert common <= other.keys()
    for k in common:
        assert first[k] == other[k]
    assert not (common & third.keys())  # unrecognized km remain separate
    assert not (
        parse("Level given as 23 mg/dL today.").keys()
        & parse("Level given as 23 mmol/L today.").keys()
    )
    assert not (
        parse("Level given as <23 mg/dL today.").keys()
        & parse("Level given as 23 mg/dL today.").keys()
    )


def test_otsu_tie_counts_all_splits_in_the_family():
    x = np.repeat([-1.0, 0.0, 1.0], 120)[:, None]
    sides = []
    for sign in (1, -1):
        groups = js._factor_groups(
            sign * x,
            sign * x,
            np.ones_like(x, bool),
            np.ones_like(x, bool),
            min_group=12,
        )
        assert len(groups) == 4
        sides.append({tuple(s[0]) for s in groups})
        a = np.where(x[:, 0] < 0, 1, np.arange(len(x)) % 2)
        diag, warn = js._scan(groups, [], a, len(x))
        assert diag["tests"] == 8
        assert diag["hard"]
        np.testing.assert_array_equal(warn, x[:, 0] < 0)
    assert sides[0] == sides[1]


def test_unseen_wording_gets_a_separate_advisory():
    diag, warn = _screen(_crossed())
    assert diag["hard"]
    assert warn.tolist() == [True, False, False, False, False]
    assert diag["query_ambiguous"] == [False, False, True, False, False]
    assert diag["query_localized"] == warn.tolist()


def test_repeated_block_basis_survives_rotation_of_the_eigensolver():
    from oci.swarm_pipeline.phrase_factors import _projector_axes

    rng = np.random.default_rng(452)
    v = np.linalg.qr(rng.normal(size=(9, 4)))[0]
    rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    basis = _projector_axes(v)
    np.testing.assert_allclose(basis, _projector_axes(v @ rotation), atol=1e-12)
    np.testing.assert_allclose(basis @ basis.T, v @ v.T, atol=1e-12)


def test_public_scoring_keeps_advisories_separate_and_requires_consistency():
    from types import SimpleNamespace

    from scripts.swarm.round7_score import _warnings

    diag, warn = _screen(_crossed())
    out = SimpleNamespace(
        extra={
            "support_screen": diag,
            "query_positivity_supported": (~warn).tolist(),
            "query_joint_warning": warn.tolist(),
            "query_joint_advisory": diag["query_ambiguous"],
        }
    )
    tr, _, ambiguous = _warnings(out, len(warn))
    np.testing.assert_array_equal(tr, warn)
    assert not ambiguous.any()
    out.extra["query_joint_advisory"] = [False] * len(warn)
    with pytest.raises(ValueError, match="joint assignment summary"):
        _warnings(out, len(warn))
