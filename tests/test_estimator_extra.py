import numpy as np
import pytest

from oci.estimator_lab.pseudo import km_influence
from scripts.estimator_lab.extra_studies import LAWS, cases, factors, mechanism, observe


def sample():
    rng = np.random.default_rng(2983)
    table = rng.normal(size=(780, 78))
    table[:, 70:] = table[:, 70:] > 0.5
    table[:, -9] = np.nan
    table[662:, 3] = np.nan
    return table


def test_design_pairs_assignments_and_methods():
    table = sample()
    reps = {"x": table[:, 5:12], "z": np.flip(table, axis=1)}
    runs = list(cases(3, table, reps, n=600, q=180))
    assert len(runs) == 60
    for i in range(0, len(runs), 2):
        a, b = runs[i : i + 2]
        assert a.study.n == 600 and a.study.query.shape == (180, 7)
        np.testing.assert_array_equal(a.target, b.target)
        np.testing.assert_array_equal(a.study.y, b.study.y)
        np.testing.assert_array_equal(a.study.a, b.study.a)
        if a.labels["law"] == "null":
            np.testing.assert_array_equal(a.target[:, 1], a.target[:, 0])
        if a.labels["law"] == "constant":
            assert np.ptp(a.target[:, 1] - a.target[:, 0]) < 1.0e-10
        if not a.labels["confounded"]:
            paired = runs[i + 6]
            assert paired.labels["confounded"]
            np.testing.assert_array_equal(a.target, paired.target)
            stay = a.study.a == paired.study.a
            assert 0.05 < stay.mean() < 0.95
            np.testing.assert_array_equal(a.study.y[stay], paired.study.y[stay])


def test_simulation_only_uses_context_to_establish_scales():
    x = sample()
    for cohort in range(8):
        for law in LAWS:
            mu, p = mechanism(x, cohort, law, 600)
            assert np.all((p > 0.05) & (p < 0.95))
            assert mu.min() >= 0.09 and mu.max() <= 0.93
            cut = mechanism(x[:601], cohort, law, 600)
            np.testing.assert_allclose(mu[:601], cut[0])
            if law in LAWS[2:]:
                assert np.std(mu[:, 1] - mu[:, 0]) > 1.0e-4
    with pytest.raises(ValueError):
        factors(x[:, :69], 600)


def test_rmst_truth_recovered_under_arm_censoring():
    n = 70000
    mu = np.tile([0.18, 0.76], (n, 1))
    a = np.arange(n) % 2
    obs = observe(mu, a, "rmst", np.random.default_rng(50924))
    for t in range(2):
        where = a == t
        y, supported = km_influence(obs.y[where] / obs.unit, obs.event[where])
        assert supported
        assert abs(y.mean() - mu[0, t]) < 0.010
        assert obs.event[where].any()


def test_freeze_checks_views_and_reports_pairs(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts.estimator_lab import extra_panel as ep

    n, q = ep.N, ep.Q
    rng = np.random.default_rng(205)
    names = ("first", "second")
    rows = [(key, np.arange(n + q) + i * (n + q)) for i, key in enumerate(names)]
    monkeypatch.setattr(ep, "FRESH", names)
    monkeypatch.setattr(ep, "locate", lambda root: rows)
    monkeypatch.setattr(ep.network, "load", lambda x: None)
    monkeypatch.setattr(ep, "predict", lambda s, m: ep.means(s))
    (tmp_path / "train").mkdir()
    np.save(tmp_path / "train" / "documented.fp64.npy", rng.normal(size=(2 * (n + q), 78)))
    for name in ("regression.npz", "model.json"):
        (tmp_path / name).write_text("test")
    for key, ids in rows:
        (tmp_path / key).mkdir()
        x = rng.normal(size=(n + q, 6))
        np.savez(
            tmp_path / key / "records.npz",
            patients=ids,
            comparator=x,
            reader=ep.digest(tmp_path / "model.json"),
            sha="v",
            n=n,
            split="extra",
        )
        np.savez(
            tmp_path / (key + ".npz"),
            patients=ids,
            primary=x,
            alternative=x,
            reader="r",
            tokenizer="v",
            n=n,
        )
    args = SimpleNamespace(
        histories=tmp_path,
        bundle=tmp_path,
        root=tmp_path,
        features=tmp_path,
        indices=[0, 1],
        out=tmp_path / "scores",
        report=tmp_path / "report",
    )
    ep.freeze(args)
    args.frozen = ep.checksum(json.loads((args.out / "protocol.json").read_text()))
    ep.run(args)
    ep.report(args)
    assert len((args.report / "cases.csv").read_text().splitlines()) == 301
    (tmp_path / "regression.npz").write_text("changed")
    with pytest.raises(ValueError):
        ep.load(args)
