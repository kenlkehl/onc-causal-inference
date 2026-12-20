from itertools import chain

import numpy as np
import pytest

from scripts.estimator_lab import omit_history as omit


def test_clean_separation():
    assert len(set(chain.from_iterable(omit.EXCLUSIONS.values()))) == 44
    assert {"creatinine", "weight_change_180", "hemoglobin"} <= set(
        omit.EXCLUSIONS["quantity"]
    )
    assert set(omit.SOURCES) == {"parallel", "other"}


@pytest.mark.parametrize("kind", omit.EXCLUSIONS)
def test_omitted_values_and_missingness_invisible(kind, tmp_path):
    rng = np.random.default_rng(755)
    names = list(chain.from_iterable(omit.EXCLUSIONS.values()))
    rng.shuffle(names)
    x = rng.normal(size=(96, len(names)))
    x[rng.random(x.shape) < 0.11] = np.nan
    y = x.copy()
    gone = np.isin(names, omit.EXCLUSIONS[kind])
    y[:, gone] = rng.normal(100, 50, (len(x), gone.sum()))
    a = omit.restricted(x, names, kind)
    b = omit.restricted(y, names, kind)
    np.testing.assert_equal(a, b)
    np.testing.assert_equal(a, x[:, ~gone])
    f = tmp_path / "one.npz"
    g = tmp_path / "two.npz"
    ids = rng.permutation(len(a))
    assert omit.emit(f, a, ids, 12, 17) == omit.emit(g, b, ids, 12, 17)
    with np.load(f, allow_pickle=False) as records:
        assert set(records.files) == {"identity", "treatment", "response"}
        assert records["response"].shape == records["treatment"].shape == (96, 12)
        assert set(records["treatment"].ravel()) == {0, 1}
        assert str(records["identity"]) == omit.chart_trials.design(ids)
    alt = "other" if kind == "quantity" else "quantity"
    assert not np.array_equal(omit.restricted(y, names, alt), a, equal_nan=True)


def test_reject_missing_or_ambiguous_fields():
    x = np.zeros((128, 78))
    names = [str(i) for i in range(78)]
    for variant in (names, names[:-1], names[:-1] + [names[0]]):
        with pytest.raises(ValueError):
            omit.restricted(x, variant, "quantity")
