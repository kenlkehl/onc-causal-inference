from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab import reproject_history as study


def readers():
    all_pairs = sorted({(k, n) for k, n, _ in study.PLAN.values()})
    a = np.tile(np.arange(6)[:, None], (1, 4))
    return {
        (k, n): study.Sample(
            a + i,
            np.arange(6),
            np.repeat([0, 1], 3),
            np.array([1, 0, 0, 0, 1, 0], bool),
            {"setting": "matched"},
            str(i),
            None,
            None,
            None,
        )
        for i, (k, n) in enumerate(all_pairs)
    }


def test_trial_use_and_crossed_arms():
    assert set(study.PLAN.values()) >= {
        ("pfn", a, b) for a in ("all", "quantity") for b in ("all", "quantity")
    }
    assert all(k == "pfn" or a == b for k, a, b in study.PLAN.values())
    assert len(study.PLAN) == 7
    assert "other" in {b for k, a, b in study.PLAN.values()}


def test_same_people_and_train_settings():
    sample = readers()
    key = ("pfn", "all")
    v = sample[key]
    study.match(sample)
    for bad in (
        replace(v, rows=v.rows[::-1]),
        replace(v, ref=~v.ref),
        replace(v, spec={}),
        replace(v, site=v.site[::-1]),
    ):
        with pytest.raises(ValueError, match="different patients"):
            study.match({**sample, key: bad})


def test_common_penalty_and_factual_trial_sources(monkeypatch):
    samples = readers()
    obs = {
        label: (f"a{i}", f"y{i}")
        for i, label in enumerate(("all", "quantity", "other"))
    }

    def mock(x, t, y, site, ref, *, count, penalty):
        ncol = count - (t == "a1" and penalty > 0.12)
        return SimpleNamespace(basis=np.empty((4, ncol))), [t, y, x[0, 0], penalty]

    monkeypatch.setattr(study, "axes", mock)
    models, stats, p = study.rotations(samples, obs, count=4)
    assert p == 0.12 and models.keys() == study.PLAN.keys()
    for name, (k, a, b) in study.PLAN.items():
        assert stats[name] == [*obs[b], samples[k, a].x[0, 0], p]


def test_held_only_reads_development(tmp_path):
    dest = tmp_path / "values/develop"
    dest.mkdir(parents=True)
    v = replace(readers()["pfn", "all"], folder=tmp_path, model="ok", mapping="known")
    x = np.ones((3, 4))

    def write(rows, group="develop"):
        np.savez(
            dest / "cohort.npz",
            rows=rows,
            group=group,
            unprojected=x,
            identity='{"model":"ok","axes":"known","source":"test"}',
        )

    rows = np.arange(6, 9)
    write(rows)
    np.testing.assert_equal(study.held(v, "cohort", rows)[0], x)
    for bad, group in [
        (rows[::-1], "develop"),
        (np.arange(3), "develop"),
        (rows, "extra"),
    ]:
        write(bad, group)
        with pytest.raises(ValueError):
            study.held(v, "cohort", rows if bad[0] == 8 else bad)
