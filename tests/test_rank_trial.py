import json
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.estimator_lab.rank_trial import analyze, comparison, evaluate


def example(n=150, seed=134):
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(n, 2))
    f = 1.0 / (1 + np.exp(-g))
    p = rng.uniform(0.25, 0.77, n)
    a = (rng.random(n) < p).astype(int)
    return f, a, p


def test_oriented_allocation_and_comparison():
    x, a, p = example()
    other = x[:, ::-1]
    # If outcomes coincide with anchor there is no random residual.
    y = x[np.arange(len(a)), a]
    h = evaluate(x, a, y, p, endpoint="continuous", direction="higher", cutoff=0.0)
    l = evaluate(x, a, y, p, endpoint="continuous", direction="lower", cutoff=0.0)
    for k in h["candidate"]:
        assert h["candidate"][k]["estimate"] == pytest.approx(
            h["candidate"][k]["predicted"]
        )
        if k not in ("fifth_allocation",):
            assert h["candidate"][k]["estimate"] == pytest.approx(
                l["candidate"][k]["estimate"]
            )
        assert h["candidate"][k]["simultaneous95"] is None
    binary = evaluate(
        x,
        a,
        (y > 0.5).astype(int),
        p,
        endpoint="binary",
        direction="higher",
        reference=other,
    )
    assert binary["tests"] == 15
    assert binary["incomplete"] == 0
    assert binary["paired"]["rank"]["estimate"] == pytest.approx(
        2 * binary["candidate"]["rank"]["estimate"]
    )
    assert binary["paired"]["rank"]["estimate"] == pytest.approx(
        binary["candidate"]["rank"]["estimate"]
        - binary["reference"]["rank"]["estimate"]
    )
    assert binary["paired"]["rank"]["predicted"] is None


def test_randomized_enumeration_anchors_and_pairing():
    pred, _, p = example(7)
    ref, _, _ = example(7, 1047)
    weights, _ = comparison({"candidate": pred, "reference": ref}, "lower", 0.09)
    f = np.random.default_rng(22).normal(size=(7, 2))
    target = {
        (model, k): float(v @ (f[:, 1] - f[:, 0]) / len(p))
        for model, w in weights.items()
        for k, v in w.items()
    }
    avg = {key: 0.0 for key in target}
    for row in product((0, 1), repeat=len(p)):
        a = np.array(row)
        y = f[np.arange(len(p)), a]
        r = evaluate(
            pred,
            a,
            y,
            p,
            endpoint="continuous",
            direction="lower",
            cutoff=0.09,
            reference=ref,
        )
        prob = np.prod(np.where(a, p, 1 - p))
        for k, m in target:
            avg[k, m] += prob * r[k][m]["estimate"]
    for key, expected in target.items():
        assert avg[key] == pytest.approx(expected, abs=3.0e-14)


def test_paired_methods_invariant_to_exact_ties_and_rescaling():
    x, a, p = example()
    g = np.zeros_like(x)
    r = evaluate(x, a, a, p, endpoint="binary", direction="higher", reference=g)
    for v in r["reference"].values():
        assert v["simultaneous95"] == [0.0, 0.0]
        assert v["estimate"] == 0.0
    same = evaluate(
        x, a, a, p, endpoint="binary", direction="higher", reference=x * 0.43
    )
    for v in same["paired"].values():
        assert v["simultaneous95"] == [0.0, 0.0]
        assert v["estimate"] == 0.0


def test_partial_survival_encloses_all_completions():
    x, a, p = example()
    r = np.random.default_rng(98)
    t = r.random(len(p)) * 12
    e = r.random(len(p)) > 0.23
    cases = evaluate(
        8 * x, a, t, p, event=e, horizon=8.0, endpoint="rmst", direction="higher"
    )
    assert cases["incomplete"] == ((t < 8) & ~e).sum()
    for _ in range(4):
        finish = np.where(e, t, t + r.uniform(0, 8, len(t)))
        complete = evaluate(
            8 * x,
            a,
            finish,
            p,
            event=np.ones_like(e),
            horizon=8.0,
            endpoint="rmst",
            direction="higher",
        )
        for k, v in cases["candidate"].items():
            for key in ("completion_range", "simultaneous95"):
                lo, hi = v[key]
                assert (
                    lo
                    <= complete["candidate"][k][key][0]
                    <= complete["candidate"][k][key][1]
                    <= hi
                )
            assert v["estimate"] is None


def test_invalid_probabilities_direction_and_limits():
    x, a, p = example(4)
    for kw in (
        {"probability": np.zeros(4)},
        {"direction": "unknown"},
        {"y": [1, 0, 1, 2]},
        {"endpoint": "continuous", "bounds": [0, 0.9], "y": [0.5, 0.9, 0.92, 0.01]},
        {"bounds": [0, 1]},
        {"endpoint": "rmst", "horizon": 500},
        {"reference": x[1:]},
    ):
        args = {
            "pred": x,
            "treatment": a,
            "y": a,
            "probability": p,
            "endpoint": "binary",
            "direction": "higher",
            **kw,
        }
        with pytest.raises(ValueError):
            evaluate(**args)
    r = evaluate(
        x, a, a, p, direction="higher", endpoint="continuous", bounds=[0.0, 1.0]
    )
    assert r["candidate"]["rank"]["simultaneous95"] is not None


def test_trial_files(tmp_path):
    f, a, p = example(35)
    predictions = {
        "patients": [{"id": str(i), "mu0": v, "mu1": w} for i, (v, w) in enumerate(f)],
        "endpoint": "binary",
        "horizon": None,
    }
    obs = [
        json.dumps({"id": str(i), "treatment": int(v), "y": int(v), "probability": q})
        for i, (v, q) in enumerate(zip(a, p, strict=True))
    ]
    args = SimpleNamespace(
        predictions=tmp_path / "forecast.json",
        outcomes=tmp_path / "factual.jsonl",
        out=tmp_path / "report.json",
        reference=None,
        better="lower",
        threshold=0.05,
        bounds=None,
    )
    args.predictions.write_text(json.dumps(predictions))
    args.outcomes.write_text("\n".join(reversed(obs)))
    analyze(args)
    expected = evaluate(f, a, a, p, direction="lower", endpoint="binary", cutoff=0.05)
    assert json.loads(args.out.read_text())["candidate"] == expected["candidate"]
    with pytest.raises(FileExistsError):
        analyze(args)
    args.outcomes.write_text("\n".join(obs[1:]))
    with pytest.raises(ValueError):
        analyze(args)
