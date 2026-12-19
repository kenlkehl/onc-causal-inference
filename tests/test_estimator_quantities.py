import numpy as np
import pytest

from oci.estimator_lab.quantities import Quantities, extract, measures


def report(t, text):
    return {"text": text, "day_from_index": t}


def test_signed_quantity_dates_units_and_blank_histories():
    h = [
        report(-1, "Number −0.5 and another -.3."),
        report(-2, "Measure -3.0. Expected 3-6 then .23."),
    ]
    d, s = extract(h)
    np.testing.assert_allclose(s[:, 0], [-2, -2, -2, -2, -1, -1])
    np.testing.assert_allclose(np.sinh(s[:, 1]), [-3.0, 3.0, 6.0, 0.23, -0.5, -0.3])
    assert len(d) == 4 * len(s)
    assert not len(extract([])[0])
    with pytest.raises(ValueError):
        extract([report(1, "late 1")])
    with pytest.raises(ValueError):
        extract([report(np.nan, "unknown 2")])


def test_duplicates_do_not_create_repeat_observations():
    s = [[report(-3, "Marker 2.4 units."), report(-3, "Marker 2.4 units.")]] * 50
    z, x = Quantities.fit(s)
    assert x.shape == (50, 0)
    assert z.transform([[], s[0]]).shape == (2, 0)
    with pytest.raises(ValueError):
        Quantities.fit(s, limits=(10, 20))


def test_discovers_level_trend_and_reversal_without_annotations():
    rng = np.random.default_rng(145)
    n = 600
    latent = rng.normal(size=(n + 3, 3)) * 0.18

    def patient(v):
        out = []
        for j, t in enumerate(np.linspace(-1, 1, 12)):
            x = np.sinh(3.2 + v @ np.array([1.0, t, 2 * t * t - 0.7]))
            out.append(
                report(
                    (j - 12) * 5,
                    f"Testing. Xenon {x:.4f} reported. Random {rng.normal():.3f} unrelated.",
                )
            )
        return out

    people = [patient(v) for v in latent]
    q, features = Quantities.fit(people[:n])
    assert {0, 1, 2} == set(q.parts)
    assert features.shape[0] == n
    np.testing.assert_allclose(q.transform(people[:n]), features)
    cross = np.corrcoef(features.T, latent[:n].T)[:-3, -3:]
    assert (np.max(abs(cross), axis=0) > 0.95).all()
    left = q.transform(people[n:])
    np.testing.assert_allclose(left[-1:], q.transform([people[-1][::-1]]))
    assert np.isnan(q.transform([[]])).all()
    assert np.isfinite(q.quality).all()
    copied = people[0] * 3
    np.testing.assert_allclose(q.transform([copied]), q.transform([people[0]]), atol=1.0e-6)


def test_constant_and_unseen_terms():
    h = [[report(-j, "Sample 4.") for j in range(6)]] * 38
    fit, x = Quantities.fit(h)
    assert x.shape == (38, 0)
    assert fit.transform([]).shape == (0, 0)
    ids, trace = extract(h[0])
    out = measures([(ids, trace)], np.unique(ids))
    assert out.shape[0] == 1
    np.testing.assert_allclose(out[0, :, 0, 1:], 0.0, atol=1.0e-7)


def test_match_across_word_order_with_separate_punctuation():
    def panel(i, reverse):
        return [
            report(
                t - 8,
                (
                    f"{i + t:.4f} for vorac. Current lered at {3 * i - t:.3f}."
                    if reverse
                    else f"Vorac {i + t:.4f}; lered {3 * i - t:.3f}."
                ),
            )
            for t in range(8)
        ]

    train = [panel(i + 1, False) for i in range(100)]
    fit, values = Quantities.fit(train, phrases=True)
    assert values.shape[1] > 0
    np.testing.assert_allclose(fit.transform([panel(i + 1, True) for i in range(100)]), values)
    np.testing.assert_allclose(fit.transform([panel(2, True)])[0], values[1])


def test_only_actual_displayed_measures_certify_the_study():
    from scripts.estimator_lab.assay import LAWS, cases, make

    panels = make(19, n=90)
    values = panels.measurements()
    assert values.shape == (90, 12, 3)
    assert len(panels.notes(0)) == len(panels.day[0])
    assert np.all(panels.day < 0)
    for mode in ["away", "alternating", "near", "around"]:
        sample = panels.notes(3, mode=mode)
        tokens, trace = extract(sample, phrases=True)
        assert len(tokens) == 4 * trace.shape[0]
        actual = np.sinh(trace[:, 1]).reshape(len(sample), 12)
        np.testing.assert_allclose(
            np.sort(actual, axis=1), np.sort(panels.observed[3], axis=1), atol=1.0e-6
        )
    sims = list(cases(30, values, 70))
    assert len(sims) == len(LAWS) * 3
    for ot, law, a, y, e, h, means, u in sims:
        assert len(y) == len(a) == 70 and means.shape == (20, 2)
        tau = means[:, 1] - means[:, 0]
        if law == "null":
            np.testing.assert_allclose(tau, 0, atol=1.0e-7)
        elif law == "constant":
            np.testing.assert_allclose(tau.std(), 0, atol=1.0e-7)
        else:
            assert tau.std() > 0
        assert (ot == "rmst") == (e is not None)
        if ot != "continuous":
            assert (means >= 0).all() and (means <= u).all()
