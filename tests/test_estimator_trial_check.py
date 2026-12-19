"""Randomized validation should not need observing both outcomes."""

import json
from argparse import Namespace
from itertools import product

import numpy as np
import pytest

from scripts.estimator_lab.trial_check import analyze, evaluate


def test_exact_over_unequal_randomization_with_misspecified_prediction():
    # Fixed potential outcomes for four people. Enumerate every assignment.
    y = np.array([[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
    model = np.array([[0.4, 0.7], [0.8, 0.7], [0.1, 0.3], [0.2, 0.1]])
    ref = np.array([[0.35, 0.5], [0.3, 0.3], [0.25, 0.25], [0.45, 0.75]])
    p = np.array([0.33, 0.42, 0.19, 0.7])
    all_scores = []
    for pattern in product((0, 1), repeat=len(p)):
        a = np.array(pattern)
        mass = np.prod(np.where(a == 1, p, 1.0 - p))
        pred = evaluate(
            model, a, y[np.arange(len(p)), a], p, endpoint="binary", reference=ref, bins=2
        )
        all_scores.append((mass, pred))

    def piece(z, key):
        if key == "effect":
            return z[:, 1] - z[:, 0]
        return z[:, int(key[-1])]

    for key in ("mu0", "mu1", "effect"):
        m, r, truth = [piece(z, key) for z in (model, ref, y)]
        targets = {
            "gain_over_constant": np.mean((m.mean() - truth) ** 2 - (m - truth) ** 2),
            "gain_over_reference": np.mean((r - truth) ** 2 - (m - truth) ** 2),
            "error": np.mean(m - truth),
            "slope": np.sum((m - m.mean()) * truth) / np.sum((m - m.mean()) ** 2),
        }
        for field, val in targets.items():
            mean = sum(mass * z[key][field]["estimate"] for mass, z in all_scores)
            assert mean == pytest.approx(val, abs=1.0e-12)
            covered = sum(
                mass
                for mass, z in all_scores
                if z[key][field]["bound95"][0] <= val <= z[key][field]["bound95"][1]
            )
            assert covered >= 0.95


def test_survival_requires_full_horizon_or_event_and_checks_bounds():
    m = np.full((4, 2), 2.5)
    a = [0, 1, 0, 1]
    p = [0.5] * 4
    t = [2.0, 3.0, 4.0, 5.0]
    with pytest.raises(ValueError, match="incomplete"):
        evaluate(m, a, t, p, endpoint="rmst", event=[0, 0, 0, 0], horizon=3.0)
    stats = evaluate(m, a, t, p, endpoint="rmst", event=[1, 0, 0, 0], horizon=3.0)
    assert stats["mu0"]["observed_mean"] == pytest.approx(2.5)
    assert stats["mu1"]["observed_mean"] == pytest.approx(3.0)
    assert stats["effect"]["slope"] is None
    assert len(stats["effect"]["groups"]) == 1
    check = evaluate(m, a, t, p, endpoint="continuous")
    assert check["effect"]["error"]["bound95"] is None
    with pytest.raises(ValueError, match="probability"):
        evaluate(m, a, t, [0.0, 0.5, 0.5, 0.5], endpoint="continuous")


def test_cli_matches_ids_and_rejects_missing_records(tmp_path):
    args = Namespace(
        outcomes=tmp_path / "trial",
        predictions=tmp_path / "pred",
        out=tmp_path / "res",
        reference=None,
        bins=3,
    )
    args.predictions.write_text(
        json.dumps(
            {
                "endpoint": "binary",
                "horizon": None,
                "patients": [
                    {"id": "first", "mu0": 0.3, "mu1": 0.5},
                    {"id": "second", "mu0": 0.5, "mu1": 0.85},
                ],
            }
        )
    )
    rows = [
        {"id": "second", "y": 1, "treatment": 1, "probability": 0.5},
        {"id": "first", "y": 0, "treatment": 0, "probability": 0.5},
    ]
    args.outcomes.write_text(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="match exactly"):
        analyze(args)
    args.outcomes.write_text("".join(json.dumps(x) + "\n" for x in rows))
    analyze(args)
    v = json.loads(args.out.read_text())
    assert v["mu0"]["error"]["estimate"] == pytest.approx(0.3)
    assert v["mu1"]["error"]["estimate"] == pytest.approx(-0.15)
    assert "first" not in args.out.read_text()
    assert args.out.stat().st_mode & 0o077 == 0
    with pytest.raises(FileExistsError):
        analyze(args)
