"""After-disclosure population reductions and exact, fabricated chart collisions.

No study draws, fitted maps, estimator outputs, or comparisons are used here.
Run under python -I -B from the source tree. Output is information_tables.md.
"""

import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.swarm_bench_v1 import (
    adversarial_healthcare_r8_dgps as design,
)
from oci.swarm_pipeline.encounter_features import _channels, _raw
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory


def cell_means(arm, weight, rows):
    """Mixture of arm means, plus a survival calculation on observed risk sets."""
    w = weight[rows]
    uncensored = np.average(arm.mu[rows], weights=w)
    if arm.hazard is None:
        return uncensored, uncensored
    alive = np.ones_like(w)
    mass = 1.0
    pooled = 0.0
    for j, day in enumerate(design._ASSESS):
        hazard = arm.hazard[rows, j]
        at_risk = alive * arm.follow[rows, j] * w
        observed = np.average(hazard, weights=at_risk)
        pooled += mass * observed * day
        mass *= 1 - observed
        alive *= 1 - hazard
    return uncensored, pooled + design._HORIZON * mass


def project(t, keys):
    """Group by the retained evidence, with oracle knowledge of the population."""
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    gap = t.unsupported
    mse = bias = observed = mistakes = 0.0
    for i in np.unique(group):
        rows = np.flatnonzero(group == i)
        p = t.mass[rows]
        if gap.any():
            pos = p[gap[rows]].sum()
            mistakes += min(pos, p.sum() - pos)
            continue
        tau = t.tau[rows]
        mse += p @ (tau - np.average(tau, weights=p)) ** 2
        m0, c0 = cell_means(t.a0, (1 - t.prop) * t.mass, rows)
        m1, c1 = cell_means(t.a1, t.prop * t.mass, rows)
        bias += p @ (m1 - m0 - tau)
        observed += p @ (c1 - c0 - tau)
    return np.array((sqrt(mse), bias, observed, mistakes))


def reductions(family, x):
    if family == "renal":
        yield "Visit count, no delays", x[:, :3]
        return
    if family == "metabolic":
        yield "No encounters", x[:, [0, 3, 4]]
        yield "Plus check count", x[:, [0, 1, 3, 4]]
        return
    yield "No encounters", (x if family == "function" else x[:, :2])
    if family == "pulmonary":
        yield "Plus total flares", x[:, :3]
    if family in ("knee", "gait"):
        yield "Plus absolute sign", np.column_stack((x[:, :2], np.abs(x[:, 2])))


def late_check(t):
    """Independent formula for the bias after omitting delivery lag only."""
    old, _, k, lag = t.x.T
    p = np.array(
        [
            sum(
                comb(n, j) * q**j * (1 - q) ** (n - j) for j in range(n // 2 + 1, n + 1)
            )
            for n, q in zip(k.tolist(), 0.18 + 0.18 * old, strict=True)
        ]
    )
    v = p * (1 - p)
    e = t.prop + 0.16 * ((2 * lag > k).astype(float) - p)
    return 3.3 * sqrt(t.mass @ v), -0.16 * (t.mass @ (v * (0.1 / e + 3.4 / (1 - e))))


def background(quality):
    """Jointly count visible days, notes and routine measurements.

    The design has one note and six separate series opportunities on each
    eligible day. A day with no recorded items is invisible to the analyst.
    """
    settings = design._CAPTURE
    a = quality * settings.note
    b = quality * settings.measurement
    m = len(design._ROUTINE_SERIES)
    unit = {
        (int(i + j > 0), i, j): (a if i else 1 - a)
        * comb(m, j)
        * b**j
        * (1 - b) ** (m - j)
        for i in range(2)
        for j in range(m + 1)
    }
    current = {(0, 0, 0): 1.0}
    totals = {}
    start, stop = settings.chart_count
    for n in range(1, stop + 1):
        updated = {}
        for (d, i, j), mass in current.items():
            for (visible, note, count), prob in unit.items():
                key = (d + visible, i + note, j + count)
                updated[key] = updated.get(key, 0) + mass * prob
        current = updated
        if n >= start:
            for key, mass in current.items():
                totals[key] = totals.get(key, 0) + mass / (stop - start + 1)
    np.testing.assert_allclose(sum(totals.values()), 1.0, atol=1e-12, rtol=0)
    absent = (1 - a) * (1 - b) ** m
    np.testing.assert_allclose(
        totals[0, 0, 0], np.mean([absent**n for n in range(start, stop + 1)])
    )
    return np.array([totals[key] for key in sorted(totals)])


def capture_shift(t):
    """Off-mode oracle transport under two different documentation processes."""
    settings = design._CAPTURE
    low, high = map(background, (settings.lower, settings.higher))
    rows = np.unique(t.x[:, :2], axis=0)
    results = np.zeros((5, 2))
    for o, m in rows:
        selected = (t.x[:, 0] == o) & (t.x[:, 1] == m)
        large = (t.x[selected, 2] >= settings.network_cut)[:, None]
        p = t.mass[selected, None]
        c = p * np.where(large, high, low)
        q = p * np.where(large, low, high)
        tau = t.tau[selected, None]
        e = t.prop[selected, None]

        def integrate(prob, value):
            return (prob * value).sum(axis=0) / prob.sum(axis=0)

        def contrast(prob, selected=selected, e=e):
            a1 = integrate(prob * e, t.a1.mu[selected, None])
            a0 = integrate(prob * (1 - e), t.a0.mu[selected, None])
            return a1 - a0

        targets = [
            integrate(q, tau),
            integrate(c, tau),
            integrate(p, tau),
            contrast(q),
            contrast(c),
        ]
        residual = targets[0] - tau
        for j, estimate in enumerate(targets):
            error = estimate - tau
            mse = np.sum(q * error**2)
            # Pythagorean identity for the query-conditional projection.
            np.testing.assert_allclose(
                mse,
                np.sum(q * residual**2) + np.sum(q * (estimate - targets[0]) ** 2),
                atol=1e-12,
            )
            results[j] += (mse, np.sum(q * error))
    np.testing.assert_allclose(results[[0, 2], 1], 0, atol=1e-12)
    results[:, 0] = np.sqrt(results[:, 0])
    labels = [
        "Conditional effect in queries",
        "Conditional effect in context",
        "Conditional effect ignoring background",
        "Contrast of observed arm means in queries",
        "Contrast of observed arm means in context",
    ]
    print("\n## Clinic link after hiding the entire encounter feed\n")
    print(
        "| Population function | CATE RMSE in queries | Mean over queries minus ATE |"
    )
    print("|---|---:|---:|")
    for label, (error, change) in zip(labels, results, strict=True):
        if abs(change) < 1e-12:
            change = 0.0
        print(f"| {label} | {error:.5f} | {change:.5f} |")


def setting_factor():
    """Variance of the sign remaining with extra type-specific capture counts."""
    p = design._CAPTURE.found_setting

    def distribution(n):
        for u in range(n + 1):
            yield u / n, comb(n, u) * p**u * (1 - p) ** (n - u)

    def counts(pair):
        return range(pair[0], pair[1] + 1)

    values = []
    for i in counts(design._CARE.injections):
        for j in counts(design._CARE.exercises):
            risk = 0.0
            for u, pu in distribution(i):
                for v, pv in distribution(j):
                    for a, b in ((u, v), (1 - u, 1 - v)):
                        if a + b > 0:
                            risk += pu * pv * 2 * a * b / (a + b)
            values.append(risk)
    return float(np.mean(values))


def collisions():
    """Compute raw columns for all terms, before selection, scaling and clipping."""

    def gait(indices):
        # Six therapy visits and a laboratory visit. Ranks 0+3 and 1+2 match.
        visits = []
        for i in range(7):
            day = -70 + 10 * i
            if i == 4:
                visits.append(
                    PatientEncounter(day, "laboratory", ("E78.5",), ("85025",))
                )
                continue
            dx = "R26.81" if i in (0, 3, 5) else "M62.81"
            proc = "97112" if i in indices else "97110"
            visits.append(PatientEncounter(day, "therapy", (dx,), (proc,)))
        return PatientHistory(encounters=tuple(visits))

    def knee(injection_last, mask_last):
        visits = []
        for i, day in enumerate((-60, -10)):
            injection = bool(i) == injection_last
            setting = "office" if injection else "therapy"
            proc = "20610" if injection else "97110"
            if mask_last and i:
                setting = None
            visits.append(PatientEncounter(day, setting, ("M17.11",), (proc,)))
        return PatientHistory(encounters=tuple(visits))

    def renal(delay):
        return PatientHistory(
            encounters=(
                PatientEncounter(-90, "office", ("I10",), ("99213",), -90 + delay),
            )
        )

    examples = [
        (
            "gait",
            "Pairing",
            gait((0, 3, 5)),
            gait((1, 2, 5)),
            (1, -1),
            (True, True, True),
        ),
        (
            "knee",
            "Order",
            knee(True, False),
            knee(False, False),
            (1, -1),
            (True, True, False),
        ),
        (
            "knee",
            "Order with setting missing",
            knee(True, True),
            knee(False, True),
            (1, -1),
            (True, False, False),
        ),
        ("renal", "Delivery delay", renal(1), renal(20), (0, 1), (True, True, True)),
    ]
    for family, name, left, right, expected, equality in examples:
        pair = (left, right)
        for h in pair:
            h.validate()
        manual = np.zeros(24)
        manual[design._AGE], manual[design._BMI] = 60, 27
        records = [design._read_record(family, manual, h) for h in pair]
        signs = tuple(r[-1] for r in records)
        (law,) = (
            law
            for law in design.get_adversarial_healthcare_r8_sealed_eval_laws()
            if law.family_id == family and law.evaluation_group == "powered"
        )
        table = design._population(law)
        effects = [table.tau[(table.x == r).all(axis=1)].item() for r in records]
        if effects[0] == effects[1]:
            raise ValueError("This example no longer changes the effect")
        if signs != expected:
            raise ValueError("Changed synthetic summary")
        terms = sorted(
            {
                (source, value)
                for h in pair
                for v in h.encounters
                for source, channel in enumerate(_channels(v))
                for value in channel
            }
        )
        matches = []
        for mode in ("presence", "bag", "sequence"):
            a, b = _raw(pair, mode, () if mode == "presence" else tuple(terms))
            matches.append(np.array_equal(a, b, equal_nan=True))
        if tuple(matches) != equality:
            raise ValueError("Changed properties of the raw representation")
        yield name, law.law_id.removeprefix("r8_"), signs, effects, matches


def main():
    print("# Population calculations after disclosure")
    print(
        "\nSee [assumptions and interpretation](information.md). These are exact census calculations rounded for display. No estimator was run.\n"
    )
    print("## Identifiable populations\n")
    print(
        "| Law | Information granted | CATE RMSE floor | Floor / randomized outcome SD | ATE bias, complete outcomes | ATE bias, observed risk sets |"
    )
    print("|---|---|---:|---:|---:|---:|")
    renal = None
    gap = []
    knee = {}
    for law in design.get_adversarial_healthcare_r8_sealed_eval_laws():
        f = law.family_id
        if f == "primary":
            continue
        name = law.law_id.removeprefix("r8_")
        t = design._population(law)
        np.testing.assert_allclose(project(t, t.x), 0, atol=1e-10)
        scale = design._reference(law).randomized_sd
        for label, keys in reductions(f, t.x):
            floor, bias, opt, error = project(t, keys)
            if t.unsupported.any():
                gap.append(f"| {name} | {label} | {error:.5f} |")
                continue
            if f == "renal":
                renal = t
                np.testing.assert_allclose((floor, bias), late_check(t), atol=1e-12)
            if f == "knee" and label == "Plus absolute sign":
                knee[name] = floor
            if f == "gait" and label == "Plus absolute sign":
                np.testing.assert_allclose(floor, 100.0101, atol=0.00005, rtol=0)
            if law.outcome_type != "rmst":
                np.testing.assert_allclose(bias, opt, atol=1e-12)
            kmbias = f"{opt:.5f}" if law.outcome_type == "rmst" else "—"
            print(
                f"| {name} | {label} | {floor:.5f} | {floor / scale:.5f} | {bias:.5f} | {kmbias} |"
            )
    print("\n## Missing support\n")
    print("| Law | Information granted | Minimum error probability |\n|---|---|---:|")
    print(*gap, sep="\n")
    print("\n## Extra information from observed settings\n")
    factor = setting_factor()
    print(
        f"Giving an oracle the setting counts by procedure and the latest procedure's setting availability leaves {factor:.6f} of the conditional sign variance, averaged over the nonzero signs.\n"
    )
    for name, value in knee.items():
        print(f"- {name} has a bag RMSE lower bound of {value * sqrt(factor):.5f}.")
    capture_shift(renal)
    print("\n## Same raw features for two different histories\n")
    print(
        "| Change | Law | Summaries | True effects | Presence equal | Bag equal | Sequence equal |"
    )
    print("|---|---|---|---|---|---|---|")
    for name, law, summary, effects, same in collisions():
        equal = " | ".join("yes" if v else "no" for v in same)
        print(
            f"| {name} | {law} | {summary[0]}, {summary[1]} | {effects[0]:.5f}, {effects[1]:.5f} | {equal} |"
        )


if __name__ == "__main__":
    main()
