import json
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.estimator_lab import study_mix as mix


def test_total_variation_path_matches_unrestricted_linear_program():
    rng = np.random.default_rng(65241)
    for n in (1, 3, 10):
        p = rng.dirichlet(np.ones(n))
        I = np.eye(n)
        # |q - p| <= s, sum(s) <= 2 eps. q and s nonnegative.
        constraints = np.vstack(
            [np.block([[I, -I], [-I, -I]]), np.r_[np.zeros(n), np.ones(n)]]
        )
        for slope in (rng.normal(0.5, 1.0, n), np.zeros(n), np.arange(n, dtype=float)):
            for eps in [0.0, 0.15, 0.82, 1.0]:
                fit = linprog(
                    np.r_[slope, np.zeros(n)],
                    A_ub=constraints,
                    b_ub=np.r_[p, -p, 2 * eps],
                    A_eq=np.r_[np.ones(n), np.zeros(n)][None, :],
                    b_eq=[1.0],
                )
                assert fit.success
                x, k = mix.shift(p, slope, eps)
                assert min(x) >= 0 and sum(x) == pytest.approx(1.0)
                assert np.abs(p - x).sum() / 2 <= eps + 1.0e-9
                assert slope @ x == pytest.approx(fit.fun)
                if k is None:
                    assert min(slope) > 0
                elif k > 0:
                    q, _ = mix.shift(p, slope, k)
                    assert abs(slope @ q) < 1.0e-8


def test_critical_mass_and_replication():
    w, tie = mix.shift([0.2, 0.2, 0.6], [2.0, 1.0, -0.5], 0.1)
    np.testing.assert_allclose(w, [0.1, 0.2, 0.7])
    assert tie == pytest.approx(0.12)
    assert mix.shift([0.1, 0.9], [3.0, -0.1], 0.0)[1] == pytest.approx(0.21 / 3.1)
    assert mix.shift([0.1, 0.9], [3.0, 0.0], 0.0)[1] == pytest.approx(0.1)
    assert mix.shift([0.1, 0.9], [3.0, -0.8], 0.0)[1] == 0.0
    assert mix.shift([0.1, 0.9], [3.0, 0.2], 0.0)[1] is None
    # Which law favors a method reverses. Draw two must retain draw one's weights.
    trial = mix.contrast(
        [0.5, 0.5], [[9.0, 1.0], [1.0, 9.0]], [[1.0, 9.0], [9.0, 1.0]], 0.5
    )
    assert trial["first_base"] == trial["second_candidate"] == 1.0
    assert trial["second_base"] == trial["first_candidate"] == 3.0
    for p, d, cap in (
        ([0.5], [1.0], 1.0),
        ([1.0], [np.nan], 0.0),
        ([1.0], [0.5], -0.1),
    ):
        with pytest.raises(ValueError, match="invalid"):
            mix.shift(p, d, cap)
    with pytest.raises(ValueError, match="invalid matched"):
        mix.second(1.0, 0.498)


def test_aggregate_study_trial_from_archived_tables(tmp_path):
    d = tmp_path / "evaluation"
    dest = d / "replicate/summary/eligible"
    dest.mkdir(parents=True)
    (d / "plan.json").write_text(json.dumps({"text": "full", "combined": "all"}))
    status = []
    first = []
    again = []
    for ot, site, policy, law, r in product(
        mix.OUTCOMES, mix.SITES, mix.POLICIES, mix.LAWS, range(4)
    ):
        key = {"ot": ot, "cohort": site, "law": law, "repeat": r, "policy": policy}
        include = ot != "rmst" or r != 0
        status.append({**key, "first": True, "second": include, "paired": include})
        for tag in ("large", "both", "full", "all", "documented"):
            item = dict(key, method=tag)
            first.append(
                dict(
                    item,
                    cmse=1.0,
                    tmse=1.0,
                    dmse=1.0,
                    dave=0.1,
                    dcmse=0.9,
                    cvar=1.0,
                    tvar=1.0,
                    dvar=1.0,
                )
            )
            if include:
                for ch in "ctd":
                    again.append(
                        dict(
                            item,
                            channel=ch,
                            mse=1.5,
                            mean_mse=0.5,
                            within_mse=1.0,
                            variation=1.0,
                        )
                    )
    mix.write(dest / "support.csv", status)
    mix.write(d / "study_scores.csv", first)
    mix.write(d / "replicate/study_moments.csv", again)
    mix.main(tmp_path, tmp_path / "out")
    result = list(mix.rows(tmp_path / "out/changes.csv"))
    assert len(result) == 1800
    from scripts.estimator_lab.evidence_browser import mixture

    (tmp_path / "out").rename(tmp_path / "study_mix")
    brief = mixture(tmp_path, {"text": "full", "combined": "all"})
    assert len(brief) == 4 and brief[0]["values"]["binary"]["cate"][25][4] == 0.0
    error = tmp_path / "study_mix/changes.csv"
    mix.write(error, result[1:])
    with pytest.raises(ValueError, match="incomplete reweighting"):
        mixture(tmp_path, {"text": "full", "combined": "all"})
    assert {r["cases"] for r in result if r["ot"] == "rmst"} == {"60", "120"}
    assert all(float(r["tie"]) == 0.0 for r in result)
    assert all(
        float(r["check_base"]) == pytest.approx(np.sqrt(2.0))
        for r in result
        if r["learn_on"] == "first"
        and r["ot"] == "continuous"
        and r["metric"] == "cate"
    )
    with pytest.raises(ValueError, match="missing support"):
        mix.supported(status[:-1])
    mix.write(d / "replicate/study_moments.csv", again[:-1])
    with pytest.raises(ValueError, match="incomplete paired"):
        mix.matched(tmp_path)
