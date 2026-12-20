import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import projection_summary as result


def data():
    rows = []
    for i in range(24):
        for k in range(3):
            for name, weight in (("bag", 0.9), ("project", 0.6), ("reference", 1.0)):
                scale = (i % 3 + 1) * weight
                metrics = {
                    col: scale**2 for g in result.QUANTITIES.values() for col in g
                }
                rows.append(
                    {
                        "view": "rotation",
                        "panel": "new",
                        "ot": "continuous",
                        "site": f"pop{i}",
                        "policy": "random",
                        "n": 2 ** (9 + i % 2),
                        "family": i % 8,
                        "step": k,
                        "method": name,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def test_bootstrap_keeps_pairing_and_strata():
    x = data()
    meta = x.drop_duplicates("site").reset_index(drop=True)
    counts = result.resample_sites(meta, 100)
    assert counts.shape == (100, 24)
    assert (counts == 0).any() and (counts > 1).any()
    for ids in meta.groupby(["family", "n"]).indices.values():
        np.testing.assert_array_equal(counts[:, ids].sum(1), len(ids))


def test_bootstrap_aggregates_mean_squares_before_roots():
    raw = data()
    rows = result.paired(raw, result.BASE, seeds=260)
    d = rows.query('reference=="reference" and metric=="arm"').iloc[0]
    assert d.change == pytest.approx(-0.4 * np.sqrt(14 / 3))
    assert d.lo <= d.change <= d.hi
    assert d.lower == 24 and d.higher == 0
    assert d.conditions == 72
    with pytest.raises(ValueError):
        result.paired(raw.iloc[:-1], result.BASE, seeds=20)


def test_analysis_keeps_distinct_units():
    x = data()
    with pytest.raises(ValueError):
        result.summarize(x, ["panel", "view", "method"])
    primary = result.paired(x, result.BASE, seeds=12)
    binary = result.paired(x.assign(ot="binary"), result.BASE, seeds=12)
    np.testing.assert_allclose(binary.change, primary.change * 100)
