"""Identities, data boundaries and regression for the prescription experiment."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from oci.estimator_lab.study import Study
from oci.representation_lab import prescription_update as fit
from oci.representation_lab import treatment_cells as cells


def proposal():
    return cells.Result(
        (cells.Subset((1, 2), 0.77, 3.0), cells.Subset((0,), 0.12, 1.0)),
        (0.11, 0.12, 0.77, 0.0),
    )


def data(n=256):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(n, 4))
    x[np.arange(n) % 3 == 0, 1] = np.nan
    x[:, 2] = x[:, 2].round()
    x[:, 3] = np.nan
    return x


def test_midrank_equivalence_and_isolation():
    x = data()
    obs, q = fit.chart(x, x)
    np.testing.assert_allclose(q.ranks, obs.ranks)
    np.testing.assert_equal(q.cells, obs.cells)
    np.testing.assert_equal(q.missing, obs.missing)
    base, augmented = fit.joint_features(x, x, proposal())
    np.testing.assert_allclose(
        base[: len(x)] * np.sqrt(2 * base.shape[1]), cells.linear_matrix(obs)
    )
    np.testing.assert_allclose(augmented[: len(x)], augmented[len(x) :])
    blocks = [base[: len(x)]]
    for part in proposal().proposals:
        blocks.append(
            np.sqrt(part.probability / 8) * cells.group_block(obs, part.indices)
        )
    np.testing.assert_allclose(augmented[: len(x)], np.column_stack(blocks))
    q = np.zeros_like(x)
    q[0] = [1e9, 1e8, 2.0, 1.0]
    q[1] = np.nan
    _, single = fit.joint_features(x, q[:1], proposal())
    _, many = fit.joint_features(x, q, proposal())
    np.testing.assert_allclose(many[: len(single)], single)
    with pytest.raises(ValueError):
        fit.chart(x, x[:, :2])


@pytest.mark.parametrize("slope", [-1.0, 0.6, 2.0])
def test_closed_form_matches_joint_nonnegative_least_squares(slope):
    rng = np.random.default_rng(15)
    n, k, p = 160, 45, 19
    a = rng.binomial(1, 0.43, n).astype(float)
    u = rng.normal(size=(n + k, p))
    u[:, 1] = u[:, 0]
    fc = rng.normal(size=(n + k, 2))
    y = (
        fc[:n].mean(1)
        + slope * (a - 0.5) * (fc[:n, 1] - fc[:n, 0])
        + 2 * a
        + u[:n, 5]
        + rng.normal(size=n) * 0.03
    )
    result = fit.regress(u, a, y, fc[:n], fc[n:])

    def rows(z, h, arm):
        return np.column_stack([(arm - 0.5) * (h[:, 1] - h[:, 0]), 1 - arm, arm, z])

    X = rows(u[:n], fc[:n], a)
    design = np.vstack([X, np.column_stack([np.zeros((p, 3)), np.eye(p)])])
    target = np.r_[y - fc[:n].mean(1), np.zeros(p)]
    b = lsq_linear(
        design,
        target,
        bounds=(
            np.r_[0.0, np.full(p + 2, -np.inf)],
            np.r_[1.0, np.full(p + 2, np.inf)],
        ),
    ).x
    constrained = np.r_[
        1.0, np.linalg.lstsq(design[:, 1:], target - design[:, 0], rcond=None)[0]
    ]
    for arm in range(2):
        w = rows(u[n:], fc[n:], np.full(k, arm))
        np.testing.assert_allclose(
            result.result[:, arm], fc[n:].mean(1) + w @ b, atol=1.0e-8
        )
        np.testing.assert_allclose(
            result.fixed[:, arm], fc[n:].mean(1) + w @ constrained, atol=1.0e-8
        )
    assert abs(result.slope - b[0]) < 1.0e-8
    scaled = fit.regress(u, a, 2.3 * y + 9, 2.3 * fc[:n] + 9, 2.3 * fc[n:] + 9)
    np.testing.assert_allclose(scaled.result, 2.3 * result.result + 9)
    swap = fit.regress(u, 1.0 - a, y, fc[:n, ::-1], fc[n:, ::-1])
    np.testing.assert_allclose(swap.result[:, ::-1], result.result)


def test_constant_contrast():
    n, k = 100, 7
    a = np.arange(n) % 2
    fc = np.tile([0.18, 0.33], (n + k, 1))
    reg = fit.regress(np.empty((n + k, 0)), a, 2 + 3 * a, fc[:n], fc[n:])
    np.testing.assert_allclose(reg.result, np.tile([2.0, 5.0], (k, 1)))
    np.testing.assert_allclose(reg.result, reg.fixed, atol=1e-12)


def test_common_confounder_reduced():
    r = np.random.default_rng(357)
    n = 4096
    x = r.choice([-1.0, 1.0], size=(n + 500, 3))
    product = x[:, 1] * x[:, 2]
    a = r.binomial(1, 0.5 + 0.32 * product[:n])
    y = 2.0 + product[:n] + a * 0.4 + r.normal(size=n) * 0.25
    obs = Study(x[:n], a, y, x[n:], "continuous")
    mean = np.array([y[a == arm].mean() for arm in range(2)])
    first = np.tile(mean, (len(x), 1))
    proposals = cells.Assignment(cells.encode(obs.x).cells).find(obs.a)
    assert {1, 2}.issubset(proposals.winner)
    out, log = fit.revise(obs, proposals, first[n:], y, first[:n], first[n:])
    assert log["active"] == 1
    assert np.diff(mean).item() > 1.4
    assert abs(np.mean(np.diff(out["linear"], axis=1)) - 0.4) > 1
    assert abs(np.mean(np.diff(out["calibrated"], axis=1)) - 0.4) < 0.04
    assert np.mean((out["calibrated"][:, 0] - 2.0 - product[n:]) ** 2) < 0.001
    assert abs(np.mean(np.diff(out["balanced"], axis=1)) - 0.4) < 0.07


@pytest.mark.parametrize("ot", ["continuous", "binary", "rmst"])
def test_kept_patient_has_no_effect_on_own_forecast(monkeypatch, ot):
    x = data()
    n = 200
    a = np.arange(n) % 2
    y = np.arange(n) % 3 == 0
    s = Study(
        x[:n],
        a,
        y,
        x[n:],
        ot,
        **({"event": np.ones(n), "horizon": 2.0} if ot == "rmst" else {}),
    )

    def run(s, model):
        m = np.asarray([s.y[s.a == k].mean() for k in (0, 1)]) / s.unit
        return np.broadcast_to(m, (len(s.query), 2))

    monkeypatch.setattr(fit.proj, "treatment_forecast", run)
    monkeypatch.setattr(fit.proj, "outcomes", lambda s, train, held: s.y[held] / s.unit)
    y1, original, _ = fit.heldout(s, None)
    alt = y.copy()
    alt[0] = ~alt[0]
    y2, changed, _ = fit.heldout(replace(s, y=alt), None)
    np.testing.assert_equal(original[0], changed[0])
    assert y1[0] != y2[0]
    assert not np.allclose(original, changed)
    v, meta = fit.with_selection(s, None, proposal())
    assert set(v) == set(fit.METHODS)
    assert meta["active"] == 1
    np.testing.assert_allclose(v["reference"], run(s, None) * s.unit)
    if ot != "continuous":
        assert all(f.min() >= 0 and f.max() <= s.unit for f in v.values())
    result, meta = fit.with_selection(
        s, None, cells.Result((cells.Subset((0,), 0.02, -2.0),), (0.98, 0.02, 0, 0))
    )
    assert not meta["active"]
    for w in result.values():
        np.testing.assert_equal(w, v["reference"])


def test_matched_laws_and_bootstrap_units():
    import pandas as pd

    from scripts.estimator_lab import prescription_report as report

    data = []
    for ot in ("binary", "continuous", "rmst"):
        for i in range(6):
            for j in range(4):
                for method in fit.METHODS:
                    for value in [1.0, 7.0]:
                        mag = value if method == "calibrated" else 1.0
                        data.append(
                            {
                                "site": i,
                                "repeat": j,
                                "policy": "observed",
                                "ot": ot,
                                "view": "measured",
                                "method": method,
                                "cmse": mag,
                                "tmse": mag,
                                "ccalsq": mag,
                                "tcalsq": mag,
                                "dave": mag,
                                "dmse": mag,
                                "dcmse": mag,
                            }
                        )
    frame = pd.DataFrame(data)
    result = report.pairs(frame, n=15)
    focus = result[(result["method"] == "calibrated") & (result["metric"] == "avg")]
    for name in ["difference", "lo", "hi"]:
        np.testing.assert_allclose(
            focus[name], np.where(focus.ot == "continuous", 1.0, 100.0)
        )
    with pytest.raises(ValueError):
        report.pairs(frame.iloc[:-1], n=15)
