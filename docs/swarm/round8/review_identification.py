"""Post-lock Round 8 generator review. Run from the source root with assertions.

Only the generator and its two schemas are loaded from the project. It reads no
saved studies, inference code, predictions or results.
"""

from __future__ import annotations

import math
import sys
from importlib import import_module
from types import ModuleType
from unittest.mock import patch

import numpy as np


def generator():
    # The review export omits dependencies of the package initializers.
    # Restrict the project import paths to the three modules needed here.
    with patch.dict(sys.modules):
        for name in (
            "oci",
            "oci.swarm_pipeline",
            "benchmarks",
            "benchmarks.swarm_bench_v1",
        ):
            package = ModuleType(name)
            package.__path__ = [name.replace(".", "/")]
            sys.modules[name] = package
        return import_module("benchmarks.swarm_bench_v1.adversarial_healthcare_r8_dgps")


def near(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-12, atol=2e-10, equal_nan=False)


def metabolic(t):
    # Count absent checks, checks without E11.65 and checks with E11.65.
    # Integrate the two states forward using trinomial evidence probabilities.
    old, k, j, g, n = t.x.T
    mult = np.array([math.comb(4, a) * math.comb(a, b) for a, b in zip(k, j)])
    parts = []
    for w, check, high, lab, thirst in (
        (
            0,
            0.29,
            0.19,
            [0.84 * 0.86, 0.16, 0.84 * 0.14],
            [0.57 * 0.77, 0.43, 0.57 * 0.23],
        ),
        (
            1,
            0.64,
            0.66,
            [0.52 * 0.22, 0.48, 0.52 * 0.78],
            [0.82 * 0.30, 0.18, 0.82 * 0.70],
        ),
    ):
        prior = np.where(old, 0.55, 0.29)
        pw = np.where(old, 0.45, 0.55) * (prior if w else 1 - prior)
        ev = (
            mult
            * (1 - check) ** (4 - k)
            * (check * high) ** j
            * (check * (1 - high)) ** (k - j)
        )
        parts.append(pw * ev * np.array(lab)[1 + g] * np.array(thirst)[1 + n])
    assert np.all(np.array(parts) > 0)
    mass = sum(parts)
    near(mass, t.mass)
    post = parts[1] / mass
    near(0.15 + 0.44 * post + 0.12 * old + 0.13 * (k >= 3) - 0.06 * (g == 0), t.prop)
    for arm, low, high in (
        (t.a0, 0.29 + 0.07 * old, 0.70 + 0.07 * old),
        (t.a1, 0.61 + 0.03 * old, 0.28 + 0.03 * old),
    ):
        mean = (1 - post) * low + post * high
        within = (1 - post) * low * (1 - low) + post * high * (1 - high)
        between = post * (1 - post) * (high - low) ** 2
        near(mean, arm.mu)
        near(within + between, arm.variance)
    print(f"Metabolic mixture   {len(mass)} patterns, both states possible throughout")


def survival(tables):
    # Solve for the influence at each observed atom from its expectations
    # conditional on full failure F and on censoring C. The horizon stands
    # for no event and the event and loss dates otherwise never coincide.
    times = np.array([42.0, 126.0, 252.0, 364.0])
    observed = np.minimum.outer(times, [84.0, 196.0, 364.0])
    atom = observed[:, :, None] == np.unique(observed)[None, None, :]
    solved = gaps = 0
    for name in ("home_register", "home_transfer", "balance_training"):
        t = tables[name]
        for a, arm in enumerate((t.a0, t.a1)):
            for i, (h, g) in enumerate(zip(arm.hazard, arm.follow)):
                pf = np.r_[h, 1] * np.r_[1, np.cumprod(1 - h)]
                pc = -np.diff(np.r_[g, 0.0])
                near(pf.sum(), 1)
                near(pc.sum(), 1)
                assert np.all(pf > 0) and np.all(pc >= 0)
                mean = pf @ times
                near(mean, arm.mu[i])
                near(pf @ (times - mean) ** 2, arm.variance[i])
                given_f = np.einsum("ijk,j->ik", atom, pc)
                given_c = np.einsum("ijk,i->jk", atom, pf)
                pz = pf @ given_f
                # The weighted sum of the three censor equations is redundant.
                matrix = np.vstack((given_f, given_c[pc > 0]))[:, pz > 0]
                rhs = np.r_[times - mean, np.zeros(sum(pc > 0))]
                if np.linalg.matrix_rank(
                    np.column_stack((matrix, rhs))
                ) > np.linalg.matrix_rank(matrix):
                    assert (
                        name == "home_transfer"
                        and a == 1
                        and t.x[i, 0]
                        and t.x[i, 2] >= 2
                    )
                    assert np.isinf(arm.residual[i])
                    gaps += 1
                    continue
                d = np.linalg.solve(matrix[:-1], rhs[:-1])
                near(matrix @ d, rhs)
                near(pz @ d**2, arm.residual[i])
                solved += 1
    assert (solved, gaps) == (126, 6)
    print(
        f"RMST arm cells      {solved} unique solutions, {gaps} incompatible tail equations"
    )


def reference(tables, refs, laws):
    # Condition the Robinson score on the assignment. Integrate its variance
    # within and between (cell, assignment) strata in separate terms.
    count = 0
    powered = []
    weak = []
    nulls = []
    for name, t in tables.items():
        r = refs[name]
        p, e, tau = t.mass, t.prop, t.a1.mu - t.a0.mu
        count += len(p)
        near(p.sum(), 1)
        assert np.all(p > 0) and np.all((0 <= e) & (e < 1))
        near(p @ t.a1.mu - p @ t.a0.mu, r.ate)
        near(p @ tau**2 - r.ate**2, r.cate_sd**2)
        diff = np.average(t.a1.mu, weights=p * e) - np.average(
            t.a0.mu, weights=p * (1 - e)
        )
        near(diff - r.ate, r.naive_bias)
        if np.all(tau == 0):
            assert r.ate == 0 and abs(diff) > 0
            nulls.append(name)
        grand = p @ (t.a0.mu + t.a1.mu) / 2
        second = sum(p @ (arm.variance + arm.mu**2) for arm in (t.a0, t.a1)) / 2
        near(second - grand**2, r.randomized_sd**2)
        kappa = 0.0 if np.any(e == 0) else 4 / (p @ (1 / e + 1 / (1 - e)))
        near(kappa, r.kappa)
        if r.bounds is not None:
            assert (
                r.eif_variance == math.inf
                and r.z is None
                and r.bounds[0] < r.ate < r.bounds[1]
            )
            continue
        assert np.all(e > 0) and not np.any(t.unsupported)
        center = np.average(tau, weights=p * e * (1 - e))
        groups = []
        eif = p @ (tau - r.ate) ** 2
        for a, arm, prob in ((0, t.a0, 1 - e), (1, t.a1, e)):
            coeff = (tau - center) * (a - e)
            groups.append((p * prob, coeff**2, coeff**2 * arm.residual))
            eif += (p * prob) @ (arm.residual / prob**2)
        near(eif, r.eif_variance)
        signal = sum(weight @ u for weight, u, _ in groups)
        variance = sum(weight @ (v + (u - signal) ** 2) for weight, u, v in groups)
        z = (
            math.sqrt(laws[name].n_ctx) * signal / math.sqrt(variance)
            if variance
            else 0.0
        )
        near(z, r.z)
        if laws[name].evaluation_group == "powered":
            powered.append(z)
        if laws[name].evaluation_group == "weak":
            weak.append(z)
    assert set(nulls) == {
        "winter_window",
        "home_register",
        "daily_function",
        "primary_events",
    }
    assert len(powered) == 4 and min(powered) >= 4
    assert len(weak) == 1 and 0 < weak[0] <= 2
    print(f"Reference checks    {count} census rows across {len(tables)} laws")
    print(
        f"  Four confounded nulls, powered z {min(powered):.3f} to {max(powered):.3f}, "
        f"weak z {weak[0]:.3f}"
    )


def support(tables, refs):
    for structural, companion in (
        ("winter_policy", "winter_window"),
        ("home_transfer", "home_register"),
    ):
        t, u = tables[structural], tables[companion]
        np.testing.assert_array_equal(t.x, u.x)
        near(t.mass, u.mass)
        assert not np.allclose(t.a1.mu, u.a1.mu)
        if structural == "winter_policy":
            j = t.x[:, 3] >= 2
            np.testing.assert_array_equal(t.prop == 0, j)
            low, high = 0.0, 1.0
            checks = [("Treated", u.prop)]
        else:
            j = (t.x[:, 0] == 1) & (t.x[:, 2] >= 2)
            h = t.a1.hazard[:, 0]
            assert np.all(t.prop > 0) and np.all(t.a0.follow > 0)
            np.testing.assert_array_equal(t.a1.follow[:, 1] == 0, j)
            low, high = 42 * h + 126 * (1 - h), 42 * h + 364 * (1 - h)
            loose = t.mass @ (np.where(j, 42 * h + 84 * (1 - h), t.a1.mu) - t.a0.mu)
            print(f"Without schedule    ATE infimum {loose:.8f} days")
            checks = [
                (
                    f"Treated at risk on day {d}",
                    u.prop
                    * np.prod(1 - u.a1.hazard[:, :i], axis=1)
                    * u.a1.follow[:, i],
                )
                for i, d in enumerate((126, 252), 1)
            ]
        np.testing.assert_array_equal(t.unsupported, j)
        edges = [t.mass @ (np.where(j, y, t.a1.mu) - t.a0.mu) for y in (low, high)]
        near(edges, refs[structural].bounds)
        print(
            f"{structural:<19} gap {t.mass @ j:.8f}, interval [{edges[0]:.8f}, {edges[1]:.8f}]"
        )
        for label, prob in checks:
            q = u.mass[j] * prob[j]
            zero = (1 - q.sum()) ** 1024
            empty = np.sum((1 - q) ** 1024)
            print(f"  {companion}   {label} in the corresponding supported region")
            print(
                f"    E(count) {1024 * q.sum():.4f}, P(none) {zero:.8f}, "
                f"E(empty cells) {empty:.3f} of {len(q)}"
            )


def capture(t, settings):
    old, bp, k, _ = t.x.T
    high = k >= settings.network_cut
    for split, dense in (("context", high), ("query", ~high)):
        eta = np.where(dense, settings.higher, settings.lower)
        assert np.all((0 < eta) & (eta < 1))
        empty = t.mass @ (high * (1 - eta) ** (2 * k))
        # Six routine series and one note opportunity on each background day.
        per_day = (1 - settings.note * eta) * (1 - settings.measurement * eta) ** 6
        lo, hi = settings.chart_count
        no_background = np.mean([per_day**days for days in range(lo, hi + 1)], axis=0)
        weights = t.mass * (old == 0) * (bp == -1) * no_background
        print(
            f"clinic_link {split:<7} P(K>=4, all code systems unavailable) {empty:.8g}"
        )
        fraction = np.average(high, weights=weights)
        print(
            f"  Age <70, SBP <140, no routine notes or series, P(K>=4) {fraction:.6f}"
        )
        print(
            f"  Conditional mean effect in that group {np.average(t.tau, weights=weights):.6f}"
        )


def shortcuts(dg, laws):
    first = [p for _, p in dg._NOTES]
    for _, negative, positive in dg._PHRASES.values():
        first.extend(negative + positive)
    # Ignore the second sentence, note type, words and punctuation.
    signatures = {tuple(map(len, p.removesuffix(".").split())) for p in first}
    print(
        f"First sentences     {len(signatures)} distinct length signatures among {len(first)}"
    )
    assert len(signatures) == len(first) == 25
    primary = [laws["primary_events"], laws["primary_score"]]
    bound = (dg._WIDE - 4) * (1 - dg._PANEL.missing) ** 1024
    print(
        f"Primary controls    P(any complete nuisance column per context) <= {bound:.6g}"
    )
    count = 0
    for law in primary:
        for draw in range(8):
            _, x, _ = dg._split(law, draw, "context")  # Baselines only.
            ok = np.isfinite(x)
            complete = np.flatnonzero(ok.all(axis=0))
            albumin = (2.2 <= x) & (x <= 5) & (x * 10 == np.rint(x * 10))
            matches = np.flatnonzero((~ok | albumin).all(axis=0) & ok.any(axis=0))
            assert tuple(complete) == (9, 72, 119)
            assert tuple(matches) == (193,)
            assert tuple(complete) + tuple(matches) == law.active_manual_cols
            count += 1
    assert count == 16
    print(
        f"  {count} of 16 contexts with three complete columns and one albumin-range column"
    )


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    dg = generator()
    laws = {
        law.law_id[3:]: law
        for law in dg.get_adversarial_healthcare_r8_sealed_eval_laws()
    }
    assert len(laws) == 12 and all(
        law.n_ctx == 1024 and law.n_q == 256 for law in laws.values()
    )
    tables = {k: dg._population(v) for k, v in laws.items()}
    refs = {k: dg._reference(v) for k, v in laws.items()}
    print("Round 8 post-lock identification checks")
    print(dg.compute_r8_sealed_eval_manifest()["manifest_sha256"])
    metabolic(tables["sugar_chart"])
    survival(tables)
    reference(tables, refs, laws)
    support(tables, refs)
    capture(tables["clinic_link"], dg._CAPTURE)
    shortcuts(dg, laws)


if __name__ == "__main__":
    main()
