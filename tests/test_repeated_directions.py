import numpy as np
import pytest
import torch

from oci.representation_lab import repeated_directions as s


@pytest.mark.parametrize("degree", [2, 3])
def test_gradient_with_unequal_channels(degree):
    g = torch.Generator().manual_seed(15)
    x, labels, w = [
        torch.randn(*shape, dtype=torch.float64, generator=g)
        for shape in ((33, 14), (33, 6), (6, 14, degree))
    ]
    w.requires_grad_(True)
    hidden = s.activate(x, w)
    loss = s.value(hidden, labels)[1].square().sum()
    (ref,) = torch.autograd.grad(loss, w)
    torch.testing.assert_close(
        s.gradient(x, hidden, labels), ref, rtol=1e-9, atol=1e-12
    )


def test_pair_directions_in_arbitrary_embedding():
    g = np.random.default_rng(440)
    x = np.linalg.qr(g.normal(size=(100, 100)))[0][:, :2]
    m = torch.as_tensor(x[:, 0:1] @ x[:, 1:2].T + x[:, 1:2] @ x[:, 0:1].T)
    recovered = s.pair_axes(torch.stack([m, -2 * m])).numpy()
    alignment = np.abs(x.T @ recovered)
    np.testing.assert_allclose(alignment.max(1), np.ones((2, 2)), atol=1e-10)
    np.testing.assert_allclose(alignment.max(2), np.ones((2, 2)), atol=1e-10)


def test_triple_from_rotated_signs():
    # Exact enumeration, centered independent signs. One true direction
    # lies anywhere in the second subspace and two lie in the first.
    import itertools

    raw = np.array(list(itertools.product([-1.0, 1.0], repeat=9)))
    g = np.random.default_rng(2245)
    u = np.linalg.qr(g.normal(size=(4, 4)))[0]
    v = np.linalg.qr(g.normal(size=(5, 5)))[0]
    x = np.column_stack([raw[:, :4] @ u, raw[:, 4:] @ v])
    r = raw[:, 0] * raw[:, 2] * raw[:, 8]
    _, m = s.starts(torch.tensor(x), torch.tensor(r[:, None]), 4)
    score = s.scores(x, m.numpy())[:, 0]
    assert abs(np.corrcoef(score, r)[0, 1]) > 0.9999999


def test_proxy_identity_and_stabilization():
    g = np.random.default_rng(330)
    q, _ = np.linalg.qr(g.normal(size=(2000, 6)))
    h, a, b, err, g1, g2 = np.split(q, 6, axis=1)
    t = 0.6 * h + 0.8 * a
    y = 1.2 * t + 0.8 * h + err + b
    u, v = 2 * h + g1, -1.5 * h + g2
    r = s.adjustment(t, y, u, v, len(t) - 1)
    expected = np.stack([s.inner(t, h) * s.inner(y, h), s.inner(t, h) ** 2])
    np.testing.assert_allclose(r.corrected / r.weight, expected)
    m = r.corrected / r.weight
    assert ((s.inner(t, y) - m[0]) / (s.inner(t, t) - m[1]))[0] == pytest.approx(1.2)
    mm = np.column_stack([u, v])
    hat = mm @ np.linalg.lstsq(mm, t, rcond=None)[0]
    np.testing.assert_allclose(r.regression[0], s.inner(hat, y))
    np.testing.assert_allclose(r.regression[1], s.inner(hat, t))
    swapped = s.adjustment(t, y, v, -3.0 * u, len(t) - 1)
    np.testing.assert_allclose(swapped.corrected, r.corrected)
    inactive = s.adjustment(t, y, u, np.zeros_like(u), len(t) - 1)
    assert inactive.weight[0] == 0.0 and not inactive.corrected.any()


def data():
    g = np.random.default_rng(4832)
    x = g.normal(size=(811, 15))
    fact = x[:, 0] * x[:, 4]
    fact2 = x[:, 2] * x[:, 3] * x[:, 11]
    p = np.tanh(np.stack([fact, fact2], 1))
    a = (g.random(size=p.shape) < 0.5 + 0.4 * p).astype(float)
    y = p + 0.1 * a + g.normal(size=p.shape) * 0.3
    return x, a, y


def test_fit_independent_by_problem():
    x, a, y = data()
    ref = s.fit(x, a, y)
    one = s.fit(x, a[:, :1], y[:, :1])
    for k in s.METHODS:
        np.testing.assert_allclose(
            ref.arm[k][0], one.arm[k][0], atol=1.0e-8, rtol=1.0e-8
        )
    assert ref.correlation.shape == (2, 2) and (ref.correlation >= 0).all()
    assert np.all((0.0 <= ref.weight) & (ref.weight <= 1.0))
    # Basic power on a strong pair with no population shift.
    assert abs(np.diff(one.arm["pair"], axis=1)[0, 0] - 0.1) < 0.2
    with pytest.raises(ValueError, match="invalid observations"):
        s.fit(x, a, y[:-1])


def test_no_label_leak_from_scored_fold():
    x, a, y = data()
    train, validation, _ = s.split(len(x))

    def learn():
        q = s.span(x[train])
        return s.discover(x[train], q, a[train], y[train], 6)

    first = learn()
    a[validation] = 1 - a[validation]
    y[validation] += 1e3
    second = learn()
    for u, v in zip(first, second, strict=True):
        np.testing.assert_allclose(
            s.scores(x[validation], u), s.scores(x[validation], v)
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_device_consistency():
    x, a, y = data()
    ref = s.fit(x, a, y)
    alt = s.fit(x, a, y, device="cuda")
    for k in s.METHODS:
        np.testing.assert_allclose(ref.arm[k], alt.arm[k], atol=2.0e-4, rtol=2.0e-5)


def test_only_factual_inputs_and_no_shared_censoring():
    from oci.estimator_lab.study import Study
    from scripts.estimator_lab import repeated_directions as run

    x, a, y = data()
    query = x[:12] + 1
    sample = Study(x, a[:, 0], y[:, 0], query, "continuous")
    second = Study(x, a[:, 0], y[:, 0], query * -7, "continuous")
    a1, _, _ = run.infer([sample], standardize=True, device="cpu")[0]
    a2, _, _ = run.infer([second], standardize=True, device="cpu")[0]
    for k in s.METHODS:
        np.testing.assert_allclose(a1[k], a2[k])
    t = np.abs(y[:, 0]) + 1.0
    time = Study(x, a[:, 0], t, query, "rmst", np.ones(len(x)), 10.0)
    pseudo = run.fold_response(time)
    np.testing.assert_allclose(pseudo, t / 10.0)
    invalid = Study(x, a[:, 0], t, query, "rmst", np.zeros(len(x)), 10.0)
    assert run.fold_response(invalid) is None
    # Censoring in a different third cannot change the training labels.
    other = t.copy()
    one, two, _ = s.split(len(x))
    other[one] *= 1.2
    next_sample = Study(x, a[:, 0], other, query, "rmst", np.ones(len(x)), 10.0)
    np.testing.assert_array_equal(pseudo[two], run.fold_response(next_sample)[two])


def test_refuse_misaligned_replay():
    from scripts.estimator_lab import repeated_directions as run

    info = {
        "key": [1, 17, "simulated", "selected", "binary"],
        "signature": "digest",
        "errors": {"reference": [0.0, 0.0]},
    }
    row = {
        "key": info["key"],
        "signature": "digest",
        "error": {k: [0.0, 0.0] for k in s.METHODS},
        "agreement": [0.2, 0.3],
        "weight": [0.1, 0.7],
    }
    blob = {"id": "tag", "rows": [row]}
    run.validate(blob, "tag", [info])
    row["signature"] = "other"
    with pytest.raises(ValueError, match="population"):
        run.validate(blob, "tag", [info])


def test_same_law_on_four_distinct_clinical_draws():
    from itertools import product

    import pandas as pd

    from scripts.estimator_lab import direction_report as report

    rows = []
    for panel, n, laws, count, repeats in [
        ("vector", 5000, 7, 12, 1),
        ("vector", 20000, 7, 12, 1),
        ("notes", 4096, 6, 6, 4),
        ("measured", 4096, 6, 6, 4),
    ]:
        for site, law, ot, policy, repeat in product(
            range(count), range(laws), range(3), range(2), range(repeats)
        ):
            rows.append((panel, n, ot, policy, law, site, repeat))
    frame = pd.DataFrame(
        rows, columns=["panel", "n", "ot", "policy", "law", "site", "repeat"]
    )
    report.check_repeats(frame)
    frame.loc[len(frame) - 1, "repeat"] = 2
    with pytest.raises(ValueError, match="incomplete"):
        report.check_repeats(frame)
    frame.loc[len(frame) - 1, "repeat"] = 8
    with pytest.raises(ValueError, match="wrong mechanism"):
        report.check_repeats(frame)
