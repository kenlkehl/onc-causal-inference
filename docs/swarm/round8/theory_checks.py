"""Finite arithmetic checks for theory.md. V3.5 checks use fixed inputs without fitting."""

from __future__ import annotations

import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import permutations, product
from statistics import mean, pvariance

HALF = F(1, 2)
BITS = (0, 1)
SIGNS = (-1, 1)


def arm_gap(rows):
    """Standardize over observed strata in a table of (stratum, arm, outcome, mass)."""
    mass = defaultdict(F)
    total = defaultdict(F)
    for z, a, y, p in rows:
        mass[z, a] += p
        total[z, a] += p * y
    assert sum(mass.values()) == 1
    out = F(0)
    for z in {z for z, _ in mass}:
        assert min(mass[z, a] for a in BITS) > 0
        out += (mass[z, 0] + mass[z, 1]) * (
            total[z, 1] / mass[z, 1] - total[z, 0] / mass[z, 0]
        )
    return out


def adjustment():
    # U records which of two marks occurs on the later service day.
    def p_arm(u, a):
        return F(3 if a == u else 1, 4)

    seq = [(u, a, u, HALF * p_arm(u, a)) for u, a in product(BITS, repeat=2)]
    bag = [(None, a, y, p) for _, a, y, p in seq]
    assert (arm_gap(bag), arm_gap(seq)) == (HALF, 0)
    # In a second example assignment is independent of the order.
    modifier = [(u, a, int(a == u), F(1, 4)) for u, a in product(BITS, repeat=2)]
    assert arm_gap(modifier) == 0
    assert mean([(2 * u - 1) ** 2 for u in BITS]) == 1

    proxy, partly_observed, collider = [], [], []
    for u, a, m in product(BITS, repeat=3):
        # A and M independently match U with probability 3/4 conditional on U.
        proxy.append((m, a, u, HALF * p_arm(u, a) * p_arm(u, m)))
        # M is an independent coin. U is observed only when M=1.
        partly_observed.append((u if m else None, a, u, HALF * HALF * p_arm(u, a)))
        # Here the third bit is an independent access variable causing A.
        collider.append((u | m, a, u, HALF * HALF * p_arm(m, a)))
    assert arm_gap(proxy) == F(2, 5)
    assert arm_gap(partly_observed) == F(1, 4)
    assert arm_gap(collider) == -F(6, 35)
    assert arm_gap([(None, a, y, p) for _, a, y, p in collider]) == 0

    # Exposure-only variable, constant unit within-arm residual variance.
    e = F(1, 20)
    assert (1 / e + 1 / (1 - e)) / 4 == F(100, 19)
    # A=U, Y=A. Fill in unobserved binary potential outcomes in each cell.
    possibilities = {(1 + y10 - y01) * HALF for y10, y01 in product(BITS, repeat=2)}
    assert min(possibilities) == 0 and max(possibilities) == 1
    print("Adjustment, modifier, missingness, collider and support examples passed.")


def chronology():
    first = {1, 3, 6, 10}
    second = {1, 4, 5, 10}
    ages = set(range(1, 11))

    def summaries(marks):
        return [(len(s), min(s), max(s), sum(s)) for s in (marks, ages - marks)]

    assert summaries(first) == summaries(second)
    assert not any(t + 1 in first for t in first)
    assert any(t + 1 in second for t in second)
    k = [F(1, 8), F(1, 4), F(1, 2), F(1, 2)]
    b = [F(0), F(1), F(1), F(0)]
    centered = [
        mean([(v - mean(b)) * w for v, w in zip(order, k)]) for order in permutations(b)
    ]
    assert mean(centered) == 0
    assert pvariance(centered) == pvariance(b) * pvariance(k) / (len(b) - 1)
    print("Chronology collision and within-mask permutation moments passed.")


def censoring():
    # Horizon 1, event wins the tie at 1/2. Hazard g and conditional mean m are fitted.
    for g, m in product((HALF, F(1, 4)), (1, F(3, 4))):
        z = []
        for t, c in product((HALF, F(1)), repeat=2):
            at_risk = t > HALF
            withdrawal = at_risk and c == HALF
            g_before = 1 if t == HALF else 1 - g
            z.append(
                int(t <= c) * t / g_before + (int(withdrawal) - int(at_risk) * g) * m / (1 - g)
            )
        expected_bias = HALF * (HALF - g) * (m - 1) / (1 - g)
        assert mean(z) == F(3, 4) + expected_bias
        if g == F(1, 4) and m == F(3, 4):
            assert mean(z) == F(17, 24) and max(z) == F(13, 12)
    print("RMST product error with an event and censoring tie passed.")


def gate_rows():
    # Sixteen equally weighted records span the distribution exactly.
    for x, v, j in product(SIGNS, SIGNS, range(4)):
        e = HALF + F(v, 4)
        a = int(j < 4 * e)
        yield a, e, F(x, 5), F(x * v, 5)


def gate():
    factual = {a: [] for a in BITS}
    misspecified, correct = [], []
    for a, e, residual, d in gate_rows():
        assert residual**2 == F(1, 25)
        factual[a].append((residual - (a - HALF) * d) ** 2)
        misspecified.append((residual - (a - HALF) * d) ** 2)
        correct.append((residual - (a - e) * d) ** 2)
    assert all(mean(losses) == F(3, 100) for losses in factual.values())
    assert mean(misspecified) == F(3, 100)
    assert mean(correct) == F(1, 25) + F(3, 400)
    print("Factual and propensity-residualized loss example passed.")


def verify_v35_ate():
    """Check the continuous arm correction on the eight-point confounded table."""
    import numpy as np

    from oci.swarm_pipeline.unified_v3 import _honest_tmle_ate_and_ci

    # Both arms have four records. Replicate the table once per nominal fold.
    u = np.tile(np.repeat([0.0, 1.0], 4), 2)
    a = np.tile([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2)
    e = 0.25 + 0.5 * u
    flat = np.full_like(u, 0.5)
    folds = np.repeat([0, 1], 8)
    for propensity, regression, calibrated, expected in (
        (flat, flat, False, 0.5),
        (e, flat, False, 0.0),
        (flat, u, False, 0.0),
        (flat, flat, True, 0.0),
    ):
        out = _honest_tmle_ate_and_ci(
            a,
            u,
            propensity,
            regression,
            regression,
            folds,
            outcome_type="continuous",
            eta_clip=0.01,
            alpha0_oof=1 / (1 - e) if calibrated else None,
            alpha1_oof=1 / e if calibrated else None,
            relative_continuous=True,
            v35_enhanced=True,
        )
        np.testing.assert_allclose(out["ate"], expected, atol=1e-14)
        assert out["tmle_score_residual"] < 1e-14
    print("V3.5 population update passed with fixed regressions and arm weights.")


def verify_v35_rmst():
    """Check the actual discrete pseudo-outcome calculation, including an active floor."""
    import numpy as np

    from oci.swarm_pipeline.unified_v3 import _ExactTimeRMSTArmModel

    t = np.array([0.5, 0.5, 0.5, 1.0])
    observed_event = np.array([1, 1, 0, 0])
    for m, (g_raw, floor) in product((1, 0.75), ((0.5, 0.03), (0.25, 0.03), (0.5, 0.75))):
        arm = _ExactTimeRMSTArmModel(eta_g=floor, v34_exact_rmst=True, v35_enhanced=True)
        # A second event jump at 2/3 gives m(0.5+) = 0.75*(2/3) + 0.25*1.
        arm.ev_grid = np.array([0.5] if m == 1 else [0.5, 2 / 3])
        arm.ev_bundle = {"mode": "km", "km": np.array([0.5] if m == 1 else [0.5, 0.75])}
        arm.ce_grid = np.array([0.5])
        arm.ce_bundle = {"mode": "km", "km": np.array([g_raw])}
        mu, z, floor_rate = arm._predict_mu_and_pseudo_chunk(np.zeros((4, 1)), t, observed_event)
        g = min(g_raw, 1 - floor)
        assert floor_rate == float(1 - g_raw < floor)
        np.testing.assert_allclose(mu, 0.25 + 0.5 * m)
        np.testing.assert_allclose(z, [0.5, 0.5, m, (1 - g * m) / (1 - g)])
        np.testing.assert_allclose(np.mean(z), 0.75 + 0.5 * (0.5 - g) * (m - 1) / (1 - g))
    print("V3.5 RMST pseudo-outcomes passed with ties and a censoring survival floor.")


def verify_v35_gate():
    """Exercise just the deployed-rule selector. No model fitting or downloads."""
    import numpy as np

    from oci.swarm_pipeline.unified_v3 import (
        UnifiedCausalPipelineV35,
        _select_deployed_rule_oof,
    )

    model = UnifiedCausalPipelineV35(
        neural_device="cpu", n_fold_jobs=1, use_neural_text=False, use_neural_numeric=False
    )
    # Each of five folds has two copies of the complete table.
    rows = list(gate_rows())
    a, e, r, d = np.asarray(rows * 10, dtype=float).T
    folds = np.repeat(np.arange(5), 2 * len(rows))
    predictions = {
        alpha: (0.5 - alpha * d / 2, 0.5 + alpha * d / 2) for alpha in model._alpha_grid
    }
    for fitted_e, expected_alpha, difference in (
        (np.full_like(e, 0.5), 1.0, -0.01),
        (e, 0.0, 0.0075),
    ):
        selected, diagnostics = _select_deployed_rule_oof(
            model._alpha_grid,
            predictions,
            a,
            0.5 + r,
            outcome_type="continuous",
            z_margin=model._oof_gate_margin(len(a)),
            require_candidate_accepted=True,
            e_oof=fitted_e,
            require_orthogonal_rloss=True,
            unweighted_orth_rloss=True,
            orth_rloss_z_ratio=0.5,
            arms_ok_z=model.arms_ok_z,
            oof_folds=folds,
            relative_continuous=True,
        )
        assert selected == expected_alpha
        scores = diagnostics["alpha_scores"]["1.0"]
        assert scores["arms_ok"]
        np.testing.assert_allclose(scores["mean_diff"], -0.01, rtol=1e-12)
        np.testing.assert_allclose(scores["orth_rloss_mean_diff"], difference, rtol=1e-12)
    print("V3.5 selector passed with fixed candidates and two supplied propensities.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v35", action="store_true", help="Also check three V3.5 helpers.")
    args = parser.parse_args()
    adjustment()
    chronology()
    censoring()
    gate()
    if args.v35:
        verify_v35_ate()
        verify_v35_rmst()
        verify_v35_gate()
