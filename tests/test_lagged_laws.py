import numpy as np
import pytest

from oci.trajectory_learning.observations import Records
from scripts.estimator_lab import lagged_laws as d


def generate():
    rng = np.random.default_rng(911)
    n = 268
    p = 15
    m = n * p * 7
    row = np.repeat(np.arange(n), 7 * p)
    channel = np.tile(np.repeat(np.arange(p), 7), n)
    index = rng.permutation(m)
    day = -rng.integers(0, 430, m)
    # Duplicate dates and multiple schedules.
    day[::7] = day[1::7]
    amount = rng.normal(size=m) + np.repeat(rng.normal(size=p * n), 7)
    return Records(
        n,
        tuple(str(k) for k in range(p)),
        row[index],
        channel[index],
        day[index],
        amount[index],
    )


def test_range_and_draws():
    n = 216
    records = generate()
    cohort = d.Histories.collect(records, n)
    draws = list(d.generate(cohort, 1))
    assert len(draws) == 72
    for (link, a), (same, b) in zip(draws[::2], draws[1::2], strict=True):
        assert link == same
        np.testing.assert_array_equal(a.target, b.target)
        assert a.description["policy"] == "random"
        assert b.description["policy"] == "observed"
        assert b.description["pshigh"] > 0.04 and b.description["pslow"] >= 0.035
        assert a.description["law"] == b.description["law"]
        if a.description["law"] in d.CONTROLS:
            assert a.description["variation"] < 1.0e-8
        else:
            assert a.description["variation"] > 0.004
        assert b.target.shape == (records.n - n, 2)
        assert b.response.shape == b.treatment.shape == (n,)
    for law in d.ALTERNATIVES:
        for site in range(6):
            samples = [d.sample(cohort, site, law, i) for i in (0, 1)]
            assert {s.size for s, _ in samples} == {"small", "large"}
            assert {q for _, q in samples} == {True, False}


def test_query_measurements_cannot_change_training_question():
    r = generate()
    n = 214
    a = d.Histories.collect(r, n)
    # Reverse channel identifiers and change all measurements for query subjects.
    s = Records(
        r.n,
        r.keys[::-1],
        r.row,
        len(r.keys) - 1 - r.channel,
        np.where(r.row < n, r.day, -10),
        np.where(r.row < n, r.value, 1000.0),
    )
    b = d.Histories.collect(s, n)
    for k, rep in d.DESIGNS:
        x, xx = d.sample(a, 4, k, rep)
        y, yy = d.sample(b, 4, k, rep)
        assert xx == yy
        np.testing.assert_array_equal(x.risk[:n], y.risk[:n])
        np.testing.assert_array_equal(x.signal[:n], y.signal[:n])
        np.testing.assert_array_equal(x.policy, y.policy)
        for ot in d.trials.ENDPOINTS:
            z = d.trials.observe(x, ot, "observed")
            t = d.trials.observe(y, ot, "observed")
            np.testing.assert_array_equal(z.treatment, t.treatment)
            np.testing.assert_array_equal(z.response, t.response)
            if ot == "rmst":
                np.testing.assert_array_equal(z.event, t.event)
    with pytest.raises(ValueError):
        d.sample(a, 3, "triple", 2)
    with pytest.raises(ValueError):
        d.Histories.collect(r, r.n)
