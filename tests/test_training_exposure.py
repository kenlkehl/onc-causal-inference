from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.estimator_lab import training_exposure as study


def test_nested_balance_independent_of_question_responses():
    site = np.repeat(np.arange(3), [23, 128, 146])
    order = study.allocation(site, 93)
    np.testing.assert_array_equal(order, study.allocation(site, 93))
    assert not np.array_equal(order, study.allocation(site, 94))
    assert np.all(np.sort(order, axis=1) == np.arange(64))
    for i in range(3):
        for k in study.BUDGETS:
            n = np.bincount(order[site == i, :k].ravel(), minlength=64)
            assert np.ptp(n) <= 1


def test_preparation_does_not_export_other_trials(tmp_path, monkeypatch):
    n = 131
    ids = np.random.default_rng(17).permutation(n)
    sites = np.zeros(n, dtype=int)
    tr = np.arange(1, 119)
    va = np.arange(119, n)
    monkeypatch.setattr(study, "population", lambda _: (None, ids, sites, tr, va))
    path = tmp_path / "bank.npz"
    a = SimpleNamespace(out=tmp_path / "limited", bank=path)
    y = np.arange(n * 200).reshape(n, -1)
    treatment = y % 2
    np.savez(
        path, response=y, treatment=treatment, identity=study.patients(np.sort(ids))
    )
    study.prepare(a)
    study.prepare(a)
    used = []
    for j in (0, 1):
        prev = None
        for k in study.BUDGETS:
            with np.load(a.out / f"observed_{j}_{k}.npz") as f:
                assert set(f.files) == {
                    "task",
                    "rows",
                    "columns",
                    "response",
                    "treatment",
                }
                assert f["task"].shape == (130, k)
                assert np.array_equal(ids[1:], f["rows"])
                selected = f["columns"][f["task"]]
                assert np.array_equal(f["response"], y[ids[1:, None], selected])
                assert np.array_equal(
                    f["treatment"], treatment[ids[1:, None], selected]
                )
                if prev is not None:
                    np.testing.assert_array_equal(selected[:, : prev.shape[1]], prev)
                prev = selected
        used.append(np.unique(prev))
    assert not np.intersect1d(*used).size


def test_training_centers_exclude_each_person():
    n = 12
    x = np.arange(n)
    site = x // 6
    q = np.tile(np.arange(64), (n, 1))
    arm = (q + x[:, None]) % 2
    y = np.sin(x[:, None] + q)
    scale, z, valid = study.outcomes(site, q, arm, y)
    np.testing.assert_allclose(scale, y.std(0))
    assert valid.all()
    for i in x:
        group = (x != i) & (site == site[i]) & (arm[:, 0] == arm[i, 0])
        np.testing.assert_allclose(z[i], (y[i] - y[group].mean(0)) / scale, atol=1e-10)
    arm[:5, 0] = 0
    arm[5, 0] = 1
    assert not study.outcomes(site, q, arm, y)[2][5, 0]
    q[:, 0] = q[:, 1]
    with pytest.raises(ValueError):
        study.outcomes(site, q, arm, y)


def test_validation_equals_direct_pairs():
    q = np.zeros((6, 1), int)
    arm = np.array([[0], [0], [1], [1], [1], [0]])
    site = np.array([0, 0, 0, 0, 0, 1])
    x = np.arange(6)[:, None]
    y = 3 * x

    def compare(u, v):
        return ((u - v) ** 2 - v**2).item() / 2

    pairs = [
        compare(x[i] - x[j], y[i] - y[j]) for i, j in [(0, 1), (2, 3), (2, 4), (3, 4)]
    ]
    expect = (pairs[0] * 2 + sum(pairs[1:])) / 5
    assert study.validation(site, q, arm, y, x) == pytest.approx(expect)
    assert study.validation(site, q, arm, y + 97 * arm, x - 14 * arm) == pytest.approx(
        expect
    )


def test_unobserved_tasks_have_no_gradient():
    output = torch.ones((2, 2, 3), requires_grad=True)
    q = torch.tensor([[2], [1]])
    arm = torch.tensor([[1], [0]], dtype=torch.uint8)
    got = study.assigned(output, q, arm)
    assert got.tolist() == [[2.0], [0.0]]
    got.sum().backward()
    assert output.grad.tolist() == [
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
    ]


def test_sparse_fit_and_application_without_any_other_assignments(
    tmp_path, monkeypatch
):
    a = SimpleNamespace(
        out=tmp_path, root=None, block=0, k=1, device="cpu", epochs=1, pilot=0
    )
    training = np.arange(256)
    hold = 256 + np.arange(256)
    rows = np.r_[training, hold]
    sampled = np.tile(np.arange(64), 8)[:, None]
    np.savez(
        tmp_path / "observed_0_1.npz",
        rows=rows,
        task=sampled,
        columns=np.arange(64),
        treatment=((rows // 64) % 2)[:, None],
        response=np.sin(rows[:, None]),
    )

    def history(a, samples, tag, token):
        n = len(samples[0][1])
        text = study.Histories(
            (2 + np.arange(3 * n) % 5).astype(np.uint16),
            3 * np.arange(n + 1),
            -np.ones(n),
            np.arange(n + 1),
        )
        return text, np.arange(n)

    monkeypatch.setattr(study, "histories", history)
    monkeypatch.setattr(study, "language", lambda a: (16, "test"))
    monkeypatch.setattr(
        study,
        "population",
        lambda a: ([("train", rows)], rows, np.zeros(len(rows), int), training, hold),
    )
    fresh = np.arange(12) + len(rows)
    monkeypatch.setattr(study.raw_histories, "split", lambda *args: [("new", fresh)])
    with torch.random.fork_rng(devices=[]):
        study.fit(a)
        study.apply(a)
    with (
        np.load(tmp_path / "b0_k1/new.npz") as f,
        np.load(tmp_path / "b0_k0/new.npz") as r,
    ):
        np.testing.assert_array_equal(f["rows"], fresh)
        assert f["view_b0_k1_scores"].shape == (12, 128)
        assert np.isfinite(f["view_b0_k1_hidden"]).all()
        assert not np.array_equal(f["view_b0_k1_hidden"], r["view_b0_k0_hidden"])
