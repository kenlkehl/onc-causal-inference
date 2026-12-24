"""Check fixed-nuisance derivatives on an eight-cell law. No pipeline imports."""

from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.special import expit, logit

N, DRAWS, SEED = 1200, 20_000, 712240
X, A, Z = np.array(list(product((0, 1), repeat=3))).T
PX = np.array([0.8, 0.2])
E = np.array([0.1, 0.8])
MU = np.array([[0.35, 0.70], [0.50, 0.96]])
RISK = MU[A, X]
P = PX[X] * np.where(A, E[X], 1 - E[X]) * np.where(Z, RISK, 1 - RISK)
TRUE = PX @ (MU[1] - MU[0])
INV = 1 / np.stack([1 - E[X], E[X]])
MARG = 1 / np.array([1 - PX @ E, PX @ E])[:, None]
TILT = np.stack([INV[0], np.full(X.size, MARG[1, 0])])


class Case(NamedTuple):
    name: str
    logistic: bool
    y: np.ndarray
    initial: np.ndarray
    weights: np.ndarray
    truth: float


def cases():
    # The continuous noise has conditional mean zero and need not be Gaussian.
    base = Case(
        "identity", False, RISK + 1.5 * (Z - RISK), np.full((2, X.size), 0.4), INV, TRUE
    )
    yield base
    yield base._replace(name="identity_x2", weights=INV * np.array([[1.0], [2.0]]))
    for name, lo in [("binary", 0.0), ("fractional", 0.08)]:
        span = 1 - 2 * lo
        target = lo + span * MU[:, X]
        initial = expit(logit(target) - np.array([[-0.3], [0.6]]))
        yield Case(name, True, lo + span * Z, initial, TILT, span * TRUE)
    yield Case(
        "both_wrong",
        True,
        Z,
        np.full((2, X.size), 0.5),
        np.broadcast_to(MARG, INV.shape),
        TRUE,
    )


def evaluate(case, probabilities):
    """Solve pooled scores independently under each row's probability measure."""
    p = np.atleast_2d(probabilities)
    if not np.all((case.weights >= 1) & (case.weights <= 50)):
        raise ValueError("Choose weights in the common clipping range")
    masses, factors = [], []
    psi = raw = local = 0.0
    for arm, sign in [(0, -1), (1, 1)]:
        h = (A == arm) * case.weights[arm]
        m = case.initial[arm]
        ph = p * h
        b = ph.sum(axis=1, keepdims=True)
        if np.any(b <= 0):
            raise ValueError("Missing arm")
        if case.logistic:
            eta = logit(np.clip(m, 1e-6, 1 - 1e-6))

            def score(eps, ph=ph, eta=eta):
                return (ph * (expit(eta + eps) - case.y)).sum(axis=1, keepdims=True)

            lo, hi = np.full_like(b, -20.0), np.full_like(b, 20.0)
            if np.any(score(lo) >= 0) or np.any(score(hi) <= 0):
                raise ValueError("No interior root")
            for _ in range(55):
                mid = (lo + hi) / 2
                below = score(mid) < 0
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            q = expit(eta + (lo + hi) / 2)
            d = q * (1 - q)
        else:
            q = m + (ph * (case.y - m)).sum(axis=1, keepdims=True) / b
            d = np.ones_like(q)
        c = (p * d).sum(axis=1, keepdims=True) / (ph * d).sum(axis=1, keepdims=True)
        r = h * (case.y - q)
        assert np.max(abs((p * r).sum(axis=1))) < 1e-12
        psi = psi + sign * (p * q).sum(axis=1)
        raw = raw + sign * (q + r)
        local = local + sign * (q + c * r)
        masses.append(b[:, 0])
        factors.append(c[:, 0])
    return (
        psi,
        local - psi[:, None],
        raw - psi[:, None],
        np.column_stack(masses),
        np.column_stack(factors),
    )


def check(case, p):
    """Perturb the full empirical measure toward each cell and solve anew."""
    point, local, raw, mass, ratio = evaluate(case, p)
    step = 1e-6 * (np.eye(p.size) - p)
    numeric = (evaluate(case, p + step)[0] - evaluate(case, p - step)[0]) / 2e-6
    np.testing.assert_allclose(local[0], numeric, rtol=0, atol=1e-8)
    # Multiplication acts on the final weights of one arm, without re-clipping.
    scaled = case._replace(weights=case.weights * np.array([[1.0], [1.5]]))
    new_point, new_local, new_raw, *_ = evaluate(scaled, p)
    np.testing.assert_allclose(new_point, point, rtol=0, atol=1e-13)
    np.testing.assert_allclose(new_local, local, rtol=0, atol=1e-12)
    assert np.max(abs(new_raw - raw)) > 0.01
    if not case.logistic:
        np.testing.assert_allclose(mass * ratio, 1, rtol=0, atol=1e-12)
    return (
        np.max(abs(local[0] - numeric)),
        np.max(abs(raw[0] - numeric)),
        mass[0],
        ratio[0],
    )


def check_fit_sensitivity(case, c1):
    """Perturb one treated input in the rare stratum, leaving P fixed."""
    step = 1e-5
    direction = np.stack([np.zeros_like(X), X])
    if case.name == "binary":

        def change(t):
            return case._replace(initial=expit(logit(case.initial) + t * direction))

        risk = MU[1, 1]
        analytic = PX[1] * (1 - c1 * E[1] * MARG[1, 0]) * risk * (1 - risk)
    elif case.name == "identity":

        def change(t):
            return case._replace(weights=case.weights * (1 + t * direction))

        analytic = PX[1] * (MU[1, 1] - PX @ MU[1])
    else:
        return
    numeric = (evaluate(change(step), P)[0] - evaluate(change(-step), P)[0]) / (
        2 * step
    )
    np.testing.assert_allclose(numeric, analytic, rtol=0, atol=1e-9)
    print("  rare-stratum nuisance derivative", round(analytic, 6))


def main():
    rng = np.random.default_rng(SEED)
    p_mc = rng.multinomial(N, P, size=DRAWS) / N
    p_shift = P * np.where(A, 0.5, 1.0)
    p_shift /= p_shift.sum()
    print(f"{DRAWS:,} iid samples per case, n={N}, paired draws, seed={SEED}")
    print(
        "case          ATE     T      c0     c1   max_err  raw_err     SD  raw_SE local_SE hit_T hit_ATE"
    )
    for case in cases():
        err, raw_err, mass, c = check(case, P)
        shift_err, shift_raw_err, shift_mass, shift_c = check(case, p_shift)
        point = evaluate(case, P)[0][0]
        estimates, local, raw, *_ = evaluate(case, p_mc)
        se = np.sqrt((p_mc * local**2).sum(axis=1) / (N - 1))
        raw_se = np.sqrt((p_mc * raw**2).sum(axis=1) / (N - 1))
        sd = estimates.std(ddof=1)
        rms = np.sqrt(np.mean(se**2))
        assert abs(rms / sd - 1) < 0.04
        hit = np.mean(abs(estimates - point) <= 1.96 * se)
        hit_ate = np.mean(abs(estimates - case.truth) <= 1.96 * se)
        print(
            f"{case.name:12} {case.truth:.4f} {point:.4f} {c[0]:6.3f} {c[1]:6.3f} "
            f"{max(err, shift_err):.2e} {raw_err:8.3f} {sd:.4f} "
            f"{np.sqrt(np.mean(raw_se**2)):.4f} {rms:.4f} {hit:.3f} {hit_ate:.3f}"
        )
        check_fit_sensitivity(case, c[1])
        if case.name == "identity":
            baseline = estimates, se, raw_se
            print(
                "  shifted masses",
                shift_mass,
                "factors",
                shift_c,
                "raw error",
                round(shift_raw_err, 3),
            )
        if case.name == "identity_x2":
            np.testing.assert_allclose(estimates, baseline[0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(se, baseline[1], rtol=0, atol=1e-12)
            assert raw_se.mean() > 1.5 * baseline[2].mean()
        if case.name == "binary":
            np.testing.assert_allclose(mass, 1, rtol=0, atol=1e-12)
            assert c[1] > 1.9 and raw_err > 1.0
        if case.name == "both_wrong":
            assert abs(point - case.truth) > 0.2
    binary = next(test for test in cases() if test.name == "binary")
    for bad in (np.ones_like(Z), np.zeros_like(Z)):
        try:
            evaluate(binary._replace(y=bad), P)
        except ValueError as exc:
            assert str(exc) == "No interior root"
        else:
            raise AssertionError("Boundary sample accepted")


if __name__ == "__main__":
    main()
