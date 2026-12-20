from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.estimator_lab import group_design as d
from scripts.estimator_lab import group_studies as study
from scripts.estimator_lab import metrics
from scripts.estimator_lab.development import Example


def small():
    x = d.synthetic(3)[0][:1152]
    return x, d.design(x, 1024, 9, "graded", False)


@pytest.mark.parametrize("kind", d.SOURCES)
def test_rotation_and_discrete_cells(kind):
    x, v = d.synthetic(0)
    train = x[:4096]
    z = (x - train.mean(0)) / train.std(0)
    np.testing.assert_allclose(z[:20] @ z[:20].T, v[:20] @ v[:20].T, atol=1e-9)
    p = d.design(x, 16384, 0, kind, False)
    assert p.propensity.mean() == pytest.approx(p.rate)
    assert 0.04 <= min(p.propensity) < max(p.propensity) <= 0.96
    for key in d.CELLS:
        assert 0.04 <= p.levels[key][: p.n].mean() <= 0.17
    assert len(set(d.conditions())) == 13


def test_same_latent_means_across_policies_and_sizes():
    x, plan = small()
    for law, amp in d.conditions():
        for ot in study.TARGETS:
            arms, _ = d.risks(plan, law, amp, ot)
            gap = np.ptp(np.diff(arms, axis=1))
            assert (gap < 1.0e-10) == (law in ("zero", "common"))
            if ot != "continuous":
                assert 0 < np.min(arms) < np.max(arms) < 1
            random, _ = d.observe(plan, law, amp, ot, "random")
            obs, _ = d.observe(plan, law, amp, ot, "observed")
            np.testing.assert_array_equal(random.target, obs.target)
            same = random.treatment == obs.treatment
            np.testing.assert_array_equal(random.response[same], obs.response[same])
            ex = study.fit_inputs(x, plan.n, study.subset(obs, 128), ot)
            assert ex.n == 128
            np.testing.assert_array_equal(ex.query, x[-128:])
            changed = replace(obs, target=np.zeros_like(obs.target))
            alt = study.fit_inputs(x, plan.n, study.subset(changed, 128), ot)
            for label in ("x", "a", "y", "event", "horizon", "query"):
                np.testing.assert_array_equal(getattr(ex, label), getattr(alt, label))
            if law != "zero":
                assert study.case_hash(obs) != study.case_hash(changed)


def test_predictors_do_not_see_assessment_targets(monkeypatch):
    x, plan = small()
    a = SimpleNamespace(panel="vectors", device="cpu", frozen="original")
    info = {
        "site": "one",
        "source": "graded",
        "law": "two",
        "step": "large",
        "ot": "binary",
        "policy": "observed",
    }
    case, e = d.observe(plan, "two", "large", "binary", "observed")
    monkeypatch.setattr(study, "sizes", lambda panel: (512, 1024))
    stub_facts = {
        "probability0": 1.0,
        "probability1": 0.0,
        "probability2": 0.0,
        "probability3": 0.0,
        "weight": 0.0,
    }
    observations = []

    def standin(s, model, *, device):
        observations.append(
            metrics.fingerprint(Example(s, np.zeros((len(s.query), 2)), 1.0, {}))
        )
        base = np.tile([0.34, 0.42], (len(s.query), 1))
        return {k: base for k in study.ge.METHODS}, stub_facts

    monkeypatch.setattr(study.ge, "predict", standin)

    def execute(c):
        return study.fit(
            a, plan, info, c, e, {"table": x, "rotation": x[:, ::-1]}, None
        )

    fits = execute(case)
    shifted = execute(replace(case, target=case.target[:, ::-1]))
    assert observations[:4] == observations[4:]
    first = fits[0]["reports"][0]["scores"]["reference"]
    alt = shifted[0]["reports"][0]["scores"]["reference"]
    assert first["dbias"] != alt["dbias"]
    p = first["proportion"]
    assert first["dmse"] == pytest.approx(
        p * first["inside"] + (1 - p) * first["outside"]
    )
    report = {
        "header": {"protocol": a.frozen, "labels": info, "case": study.case_hash(case)},
        "fits": fits,
    }
    study.inspect(a, info, report)
    data = [
        {**info, **fit["meta"], "view": m["view"], "method": k, **m["diagnostics"], **s}
        for fit in fits
        for m in fit["reports"]
        for k, s in m["scores"].items()
    ]
    summary = study.grouped(pd.DataFrame(data), ["step"])
    assert len(summary) == 2 * 2 * len(study.METHODS)
    assert np.isfinite(summary.inside).all()
    np.testing.assert_allclose(summary[summary.method == "reference"].delta_cate, 0.0)
    first["inside"] += 1.0
    with pytest.raises(ValueError, match="subgroup"):
        study.inspect(a, info, report)
