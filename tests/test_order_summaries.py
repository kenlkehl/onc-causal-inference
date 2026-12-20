"""Replay aggregate identities with a synthetic study of known arm surfaces."""

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import metrics, reader_order


def sample(ot="binary"):
    rng = np.random.default_rng(872)
    real, fit = rng.uniform(size=(2, 40, 2))
    unit = 42.0 if ot == "rmst" else 1.0
    numbers = {}
    for k, coeff in zip("ctd", ([1, 0], [0, 1], [-1, 1]), strict=True):
        numbers.update(
            {
                k + name: v
                for name, v in metrics.calibration(fit @ coeff, real @ coeff).items()
            }
        )
    return fit * unit, real * unit, numbers, unit, ot


def test_replay_mismatch():
    args = sample()
    assert len(list(reader_order.checked(*args))) == 3
    fit, real, values, unit, ot = args
    with pytest.raises(ValueError):
        list(reader_order.checked(fit[::-1], real, values, unit, ot))
    values["dvar"] += 0.05
    with pytest.raises(ValueError):
        list(reader_order.checked(*args))


def test_repeat_metrics_and_secondary_tables(tmp_path):
    rows = []
    original = []
    for ot in ("binary", "continuous", "rmst"):
        args = sample(ot)
        primary = metrics.metrics(args[2], 1.0 if ot == "continuous" else 100.0)
        original.append({"method": "test", "ot": ot, "cases": 3, **primary})
        for i, site in enumerate(("kidney_q04", "melanoma_q03", "ovary_q01")):
            for stats in reader_order.checked(*args):
                rows.append(
                    {
                        "ot": ot,
                        "method": "test",
                        "cohort": site,
                        "variable": 1,
                        "law": "mix",
                        "policy": "random",
                        "size": str(i),
                        **stats,
                    }
                )
    for folder, n in [(tmp_path, 3), (tmp_path / "eligible", 2)]:
        folder.mkdir(exist_ok=True)
        pd.DataFrame(original).assign(cases=n).to_csv(
            folder / "overall.csv", index=False
        )
    reader_order.export(pd.DataFrame(rows), tmp_path)
    for folder, n in [(tmp_path, 3), (tmp_path / "eligible", 2)]:
        for key in reader_order.TABLES:
            assert (folder / "order" / f"{key}.csv").is_file()
        x = pd.read_csv(folder / "order/overall.csv")
        assert len(x) == 9 and set(x.cases) == {n} and set(x.target) == set("ctd")
        assert x.loc[x.target == "d", "value"].notna().all()
        assert x.loc[x.target == "t", "value"].isna().all()
        np.testing.assert_allclose(x[x.ot == "binary"].error, x[x.ot == "rmst"].error)
    pd.DataFrame(original).assign(cate=1000).to_csv(
        tmp_path / "overall.csv", index=False
    )
    with pytest.raises(ValueError):
        reader_order.export(pd.DataFrame(rows), tmp_path)
