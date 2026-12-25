"""Independent Round 8 audit. From the source root, run with PYTHONPATH=.

Transcribe design.md in rational arithmetic. The generator is the subject of the
checks, never the source of expected clinical probabilities, moments or labels.
No fitting or draw selection. Assertions must be enabled.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from fractions import Fraction as R
from itertools import product
from math import fsum, sqrt

import numpy as np

from benchmarks.swarm_bench_v1 import adversarial_healthcare_r8_dgps as subject
from benchmarks.swarm_bench_v1.schema import FactualStudy, OracleTruth
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory, PatientNote

# family, group, endpoint, stream. None of this is visible in a patient record.
CASES = {
    "winter_window": ("pulmonary", "null", "binary", 55),
    "home_register": ("cardiac", "null", "rmst", 23),
    "daily_function": ("function", "null", "continuous", 107),
    "knee_course": ("knee", "powered", "continuous", 49),
    "sugar_chart": ("metabolic", "powered", "binary", 81),
    "clinic_link": ("renal", "powered", "continuous", 34),
    "balance_training": ("gait", "powered", "rmst", 96),
    "knee_margin": ("knee", "weak", "continuous", 114),
    "winter_policy": ("pulmonary", "structural", "binary", 38),
    "home_transfer": ("cardiac", "structural", "rmst", 17),
    "primary_events": ("primary", "control", "binary", 74),
    "primary_score": ("primary", "control", "continuous", 62),
}
T = (42, 126, 252)
H = 364


def pct(p):
    return R(p, 100)


def two(p):
    assert 0 < p < 1
    return ((0, 1 - p), (1, p))


def three(lo, hi):
    assert lo > 0 and hi > 0 and lo + hi < 1
    return ((-1, lo), (0, 1 - lo - hi), (1, hi))


def count(n, p):
    assert 0 < p < 1
    return tuple((k, math.comb(n, k) * p**k * (1 - p) ** (n - k)) for k in range(n + 1))


@dataclass(frozen=True)
class Arm:
    mu: R
    var: R
    # (residual, probability) atoms, or empty if the tail is unidentified
    atoms: tuple
    hazards: tuple = ()
    retention: tuple = ()
    limits: tuple = ()

    @property
    def residual_var(self):
        return sum(d**2 * p for d, p in self.atoms) if self.atoms else math.inf


@dataclass(frozen=True)
class Cell:
    mass: R
    e: R
    arms: tuple[Arm, Arm]

    @property
    def tau(self):
        return self.arms[1].mu - self.arms[0].mu

    @property
    def gap(self):
        return self.e in (0, 1) or any(not arm.atoms for arm in self.arms)


def binary(p):
    pmf = two(p)
    return Arm(p, sum(w * (y - p) ** 2 for y, w in pmf), tuple((y - p, w) for y, w in pmf))


def score(mu, sd):
    # Equal masses at +/- SD integrate every polynomial through degree two.
    assert sd > 0
    return Arm(mu, sd**2, ((-sd, R(1, 2)), (sd, R(1, 2))))


def observation(t, c):
    return min(t, c), int(t <= c)


def joint_law(failure, limit):
    pmf = defaultdict(R)
    for (t, p), (c, q) in product(failure, limit):
        if p * q:
            pmf[observation(t, c)] += p * q
    assert sum(pmf.values()) == 1
    return pmf


def survival(hazards, u, v):
    """Product law of event and loss, followed by a derivative in observed space."""
    assert all(0 < x < 1 for x in hazards) and 0 <= u < 1 and 0 < v < 1
    a, b, c = hazards
    failure = (
        (42, a),
        (126, (1 - a) * b),
        (252, (1 - a) * (1 - b) * c),
        (H + 1, (1 - a) * (1 - b) * (1 - c)),
    )
    limit = ((84, 1 - u), (196, u * (1 - v)), (H, u * v))
    observed = joint_law(failure, limit)
    mu = sum(min(t, H) * p for t, p in failure)
    var = sum((min(t, H) - mu) ** 2 * p for t, p in failure)
    retention = tuple(sum(p for c, p in limit if c >= t) for t in T)
    if not u:
        # Switch the entire unseen tail between earliest event and no event.
        endpoints = []
        for t in (126, H + 1):
            alternative = ((42, a), (t, 1 - a))
            assert observed == joint_law(alternative, limit)
            endpoints.append(sum(min(s, H) * p for s, p in alternative))
        return Arm(mu, var, (), hazards, retention, tuple(endpoints))

    # For each observable atom z, differentiate the RMST step integral at
    # P_epsilon = (1-epsilon) P + epsilon delta_z. Hazards are ratios of
    # observed masses. This never uses the generator's backward recursion.
    influence = {}
    for z in observed:
        integral, grad, safe, dsafe = T[0], 0, 1, 0
        for j, (t, end) in enumerate(zip(T, (126, 252, H))):
            risk = sum(p for (o, _), p in observed.items() if o >= t)
            h = observed[t, 1] / risk
            assert h == hazards[j]
            dh = (int(z == (t, 1)) - h * (z[0] >= t)) / risk
            dsafe = dsafe * (1 - h) - safe * dh
            safe *= 1 - h
            integral += (end - t) * safe
            grad += (end - t) * dsafe
        assert integral == mu
        influence[z] = grad

    # Recover the full-data response gradient and annihilate every censor score.
    for t, _ in failure:
        assert sum(q * influence[observation(t, c)] for c, q in limit) == min(t, H) - mu
    for c, _ in limit:
        assert sum(p * influence[observation(t, c)] for t, p in failure) == 0
    atoms = tuple((influence[z], p) for z, p in observed.items())
    return Arm(mu, var, atoms, hazards, retention)


def metabolic():
    # Forward joint law. Sum over latent state including missing measurement
    # and missing report branches, then condition on each recorded pattern.
    by_record = defaultdict(lambda: [R(0), R(0)])
    for o, po in two(pct(45)):
        for w, pw in two(pct(29 + 26 * o)):
            lab, high = pct(84 - 32 * w), pct(14 + 64 * w)
            report, thirst = pct(57 + 25 * w), pct(23 + 47 * w)
            for k, pk in count(4, pct(29 + 35 * w)):
                for (j, pj), (g, pg), (n, pn) in product(
                    count(k, pct(19 + 47 * w)),
                    three(lab * (1 - high), lab * high),
                    three(report * (1 - thirst), report * thirst),
                ):
                    by_record[o, k, j, g, n][w] += po * pw * pk * pj * pg * pn
    for key, weights in by_record.items():
        o, k, _, g, _ = key
        mass = sum(weights)
        post = weights[1] / mass
        assert 0 < post < 1
        e = pct(15 + 44 * post + 12 * o + 13 * (k >= 3) - 6 * (g == 0))
        arms = []
        for pair in ((29 + 7 * o, 70 + 7 * o), (61 + 3 * o, 28 + 3 * o)):
            components = [(w / mass, pct(y)) for w, y in zip(weights, pair)]
            arm = binary(sum(w * y for w, y in components))
            assert arm.var == sum(w * (y * (1 - y) + (y - arm.mu) ** 2) for w, y in components)
            arms.append(arm)
        yield key, Cell(mass, e, tuple(arms))


def census(name):
    """Scalar probability trees in the units of the written design."""
    if name == "sugar_chart":
        yield from metabolic()
    elif name.startswith("winter_"):
        for o, po in two(pct(43)):
            for d, pd in three(pct(42 - 12 * o), pct(36 + 12 * o)):
                b, m = d == 1, d == 0
                for k, pk in count(4, pct(27 + 18 * b + 6 * o)):
                    for r, pr in count(k, pct(48 + 10 * b)):
                        j = r >= 2
                        e = R(780 - 180 * o - 190 * b - 80 * m - 65 * k - 80 * r, 1000)
                        if j:
                            e = R(22 if name == "winter_window" else 0, 1000)
                        p = R(95 + 90 * o + 120 * b + 40 * m + 48 * k + 85 * r + 60 * j, 1000)
                        diff = R(-140 + 95 * (d == -1) + 160 * j - 40 * o + 25 * m, 1000)
                        q = p if name == "winter_window" else p + diff
                        yield (o, d, k, r), Cell(po * pd * pk * pr, e, (binary(p), binary(q)))
    elif name.startswith("home_"):
        for o, po in two(pct(55)):
            for n, pn in three(pct(46 - 12 * o), pct(33 + 12 * o)):
                b, m = n == 1, n == 0
                for k, pk in count(3, pct(31 + 22 * o + 11 * b)):
                    e = pct(16 + 12 * o + 10 * k + 21 * b + 8 * m)
                    arms = []
                    for a in (0, 1):
                        h = R(35 + 110 * o + 40 * k + 80 * b + 30 * m, 1000)
                        f = pct(9 + 8 * o + 5 * k + 15 * b + 5 * m)
                        g = R(95 + 150 * o + 40 * k + 100 * b + 40 * m, 1000)
                        if a and name == "home_transfer":
                            h *= pct(86)
                            f += pct(5 - 7 * k + 6 * b)
                            g += pct(9 - 17 * o - 7 * b)
                        u = pct(90 - 6 * o - 9 * b - 7 * a - 3 * k)
                        if a and o and k >= 2:
                            u = R(65 if name == "home_register" else 0, 1000)
                        v = pct(86 - 12 * a + 4 * (k == 0))
                        arms.append(survival((h, f, g), u, v))
                    yield (o, n, k), Cell(po * pn * pk, e, tuple(arms))
    elif name == "daily_function":
        for o, po in two(pct(47)):
            for n, pn in three(pct(43 - 12 * o), pct(33 + 12 * o)):
                for z, pz in three(pct(32 - 6 * n), pct(30 + 10 * n)):
                    e = R(460 + 190 * n + 140 * z + 80 * o - 35 * n * z, 1000)
                    y = 42 - 4 * o - 5 * n - R(21 * z * (2 + n), 10)
                    arm = score(y, R(52 + 9 * (not n) + 5 * o, 10))
                    yield (o, n, z), Cell(po * pn * pz, e, (arm, arm))
    elif name.startswith("knee_"):
        for b, pb in two(pct(46)):
            for (v, pv), (q, pq) in product(
                three(pct(38 - 11 * b), pct(36 + 11 * b)), three(pct(39), pct(39))
            ):
                e = R(470 + 130 * q + 80 * v + 105 * (b - q * v), 1000)
                y = 47 - 4 * b - 5 * q - R(v * (45 + 18 * q), 10)
                c = pct(620 if name == "knee_course" else 55)
                diff = pct(65) + c * pct(q * (100 - 55 * b + 45 * v) + 48 * v)
                sd = pct(440 + 60 * b + 90 * (v == 0) + 35 * q)
                arms = score(y, sd), score(y + diff, sd + pct(65 * (v == 1)))
                yield (b, v, q), Cell(pb * pv * pq, e, arms)
    elif name == "clinic_link":
        for o, po in two(pct(42)):
            for m, pm in three(pct(48 - 13 * o), pct(31 + 13 * o)):
                for k, pk in count(10, pct(26 + 23 * o + 8 * (m == 1))):
                    for late, pl in count(k, pct(18 + 18 * o)):
                        d, j = R(2 * k - 9, 6), 2 * late > k
                        e = R(490 + 170 * d + 80 * m - 160 * j + 45 * o, 1000)
                        y = 18 + R(23 * d + 25 * m + 34 * j + 12 * o, 10)
                        diff = R(6 + d * (49 + 24 * m) - 33 * j, 10)
                        sd = pct(290 + 65 * (m == 0) + 35 * (k >= 7))
                        arms = score(y, sd), score(y + diff, sd + pct(25))
                        yield (o, m, k, late), Cell(po * pm * pk * pl, e, arms)
    elif name == "balance_training":
        for o, po in two(pct(61)):
            for (f, pf), (j, pj) in product(
                three(pct(44 - 13 * o), pct(32 + 13 * o)), three(pct(39), pct(39))
            ):
                e = R(430 + 140 * j + 130 * f + 110 * o - 75 * f * j, 1000)
                arms = []
                for a in (0, 1):
                    c = (1 - 2 * a) * pct(74 * j + 26 * f)
                    h = R(310 + 50 * o + 30 * f + 235 * c + 20 * a, 1000)
                    g = pct(32 + 4 * o + 4 * f + 21 * c - 3 * a)
                    k = R(200 + 70 * o + 25 * f - 100 * c, 1000)
                    u = pct(86 - 11 * o - 6 * a + 4 * f)
                    v = pct(78 + 8 * j - 3 * f + 5 * a)
                    arms.append(survival((h, g, k), u, v))
                yield (o, f, j), Cell(po * pf * pj, e, tuple(arms))
    else:
        assert name in ("primary_events", "primary_score")
        for b in range(40, 87):
            pb = R(24 - abs(b - 63), 576)
            for s, ps in two(R(350 - 5 * (b - 45), 1000)):
                for k, pk in count(5, R(150 + 200 * s + 3 * (b - 40), 1000)):
                    lab, low = pct(88 - 8 * (k == 0)), pct(14 + 20 * s + 4 * k)
                    for z, pz in three(lab * (1 - low), lab * low):
                        t, u = R(b - 63, 23), R(k - 2, 2)
                        e = pct(44 + 9 * t + 18 * s + 14 * u + 9 * z - 12 * s * (k >= 3))
                        if name == "primary_events":
                            y = R(150 + 85 * t + 220 * s + 50 * k + 100 * s * (k > 2), 1000)
                            a0 = a1 = binary(y + R(140 * (z == 1) + 55 * (z == 0), 1000))
                        else:
                            y = 38 + 4 * (s + z) + R(52 * t + 28 * (k + t * s), 10)
                            diff = R(-13 + 42 * s + 38 * t + z * (19 * u - 31 * s - 24), 10)
                            sd = R(48 + 6 * k + 7 * (z == 0), 10)
                            a0, a1 = score(y, sd), score(y + diff, sd * pct(90 + 35 * s))
                        yield (b, s, k, z), Cell(pb * ps * pk * pz, e, (a0, a1))


def near(actual, expected, *, atol=2e-11):
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(
        actual, np.asarray(expected, float), atol=atol, rtol=2e-12, equal_nan=False
    )


def reference(name, rows):
    """Integrate all response and assignment branches independent of sample draws."""
    exact_null = CASES[name][1] == "null" or name == "primary_events"
    assert sum(r.mass for r in rows) == 1
    for r in rows:
        assert r.mass > 0 and 0 <= r.e < 1
        for arm in r.arms:
            assert arm.var > 0
            if arm.atoms:
                assert sum(p for _, p in arm.atoms) == 1
                assert sum(d * p for d, p in arm.atoms) == 0
        if exact_null:
            a0, a1 = r.arms
            assert (a0.mu, a0.var, a0.hazards) == (a1.mu, a1.var, a1.hazards)

    def avg(fn):
        return sum(r.mass * fn(r) for r in rows)

    m0, m1 = avg(lambda r: r.arms[0].mu), avg(lambda r: r.arms[1].mu)
    ate = m1 - m0
    cate_var = avg(lambda r: r.tau**2) - ate**2
    assert (cate_var == 0) == exact_null
    second = avg(lambda r: sum(arm.mu**2 + arm.var for arm in r.arms) / 2)
    scale = sqrt(second - ((m1 + m0) / 2) ** 2)
    pa = avg(lambda r: r.e)
    bias = (
        avg(lambda r: r.arms[1].mu * r.e) / pa
        - avg(lambda r: r.arms[0].mu * (1 - r.e)) / (1 - pa)
        - ate
    )
    if exact_null:
        assert ate == 0 and bias != 0
    kappa = 0 if any(r.e == 0 for r in rows) else 4 / avg(lambda r: 1 / r.e + 1 / (1 - r.e))
    gap = avg(lambda r: r.gap)
    bounds = None
    if gap:
        assert CASES[name][1] == "structural"
        edges = []
        for endpoint in (0, 1):
            total = 0
            for r in rows:
                a0, a1 = r.arms
                if r.e == 0:
                    assert name == "winter_policy" and r.e * (endpoint - a1.mu) == 0
                    mu = endpoint
                elif not a1.atoms:
                    assert name == "home_transfer"
                    mu = a1.limits[endpoint]
                else:
                    mu = a1.mu
                total += r.mass * (mu - a0.mu)
            edges.append(float(total))
        assert edges[0] < ate < edges[1]
        bounds = tuple(edges)
        eif_var, z = math.inf, None
    else:
        assert CASES[name][1] != "structural"

        def weight(r):
            return r.e * (1 - r.e)

        center = float(avg(lambda r: weight(r) * r.tau) / avg(weight))
        points = []
        for r in rows:
            e = float(r.e)
            d = float(r.tau) - center
            m = float(r.arms[0].mu + r.e * r.tau)
            for a, arm in enumerate(r.arms):
                prob = e if a else 1 - e
                for innovation, q in arm.atoms:
                    pseudo = float(arm.mu + innovation)
                    u = d * (a - e) * (pseudo - m - (a - e) * center)
                    ifn = float(r.tau - ate) + (2 * a - 1) * float(innovation) / prob
                    points.append((float(r.mass * q) * prob, u, ifn))
        near(fsum(p for p, _, _ in points), 1)
        near(fsum(p * ifn for p, _, ifn in points), 0)
        eif_var = fsum(p * ifn**2 for p, _, ifn in points)
        signal = fsum(p * u for p, u, _ in points)
        near(signal, fsum(float(r.mass * weight(r)) * (float(r.tau) - center) ** 2 for r in rows))
        variance = fsum(p * (u - signal) ** 2 for p, u, _ in points)
        z = 0.0 if exact_null else sqrt(1024) * signal / sqrt(variance)
        if CASES[name][1] == "powered":
            assert z >= 4
        if CASES[name][1] == "weak":
            assert 0 < z <= 2

    return {
        "ate": float(ate),
        "cate_sd": sqrt(cate_var),
        "randomized_sd": scale,
        "naive_bias": float(bias),
        "kappa": float(kappa),
        "eif_variance": eif_var,
        "z": z,
        "bounds": bounds,
        "m0": float(m0),
        "m1": float(m1),
        "treated": float(pa),
        "gap": float(gap),
    }


def compare_census(name, law, cells, ref):
    table = subject._population(law)
    keys = list(map(tuple, table.x))
    assert len(keys) == len(set(keys)) == len(cells) and set(keys) == cells.keys()
    rows = [cells[k] for k in keys]
    near(table.mass, [r.mass for r in rows], atol=0)
    near(table.prop, [r.e for r in rows], atol=0)
    near(table.tau, [r.tau for r in rows])
    np.testing.assert_array_equal(table.unsupported, [r.gap for r in rows])
    for a, implemented in enumerate((table.a0, table.a1)):
        arms = [r.arms[a] for r in rows]
        near(implemented.mu, [arm.mu for arm in arms])
        near(implemented.variance, [arm.var for arm in arms])
        near(implemented.residual, [arm.residual_var for arm in arms])
        if CASES[name][2] == "rmst":
            near(implemented.hazard, [arm.hazards for arm in arms])
            near(implemented.follow, [arm.retention for arm in arms], atol=0)
        else:
            assert implemented.hazard is implemented.follow is None
    actual = subject._reference(law)
    for key in (
        "ate",
        "cate_sd",
        "randomized_sd",
        "naive_bias",
        "kappa",
        "eif_variance",
        "z",
        "bounds",
    ):
        if ref[key] is None:
            assert getattr(actual, key) is None
        else:
            near(getattr(actual, key), ref[key])
    return keys


# Closed clinical vocabulary. Check both sentences and classify the first by
# its meaning. No category IDs, oracle flags or suffix conventions are needed.
REPORTS = {
    "cardiology": (
        {"No ankle edema on exam", "Leg swelling has resolved", "No edema of the lower legs"},
        {"Ankle edema persists", "Both legs are swollen today", "Exam shows pitting edema"},
    ),
    "occupational therapy": (
        {"Runs errands independently", "Shops without help", "No assistance needed for errands"},
        {"Needs help with errands", "Cannot shop independently", "Requires assistance to shop"},
    ),
    "endocrinology": (
        {"Denies excessive thirst", "No recent increase in thirst", "No polydipsia reported"},
        {"Reports excessive thirst", "Often thirsty at night", "Polydipsia continues"},
    ),
}
ROUTINE = {
    "telephone": {
        "Reviewed the medication list by phone",
        "Patient called to confirm the next visit",
    },
    "intake": {"Patient arrived with a family member", "Interpreter available for this visit"},
    "progress": {"No new allergies reported", "Discussed return precautions with the patient"},
    "clinic": {"Prior outside records reviewed"},
}
DETAIL = {
    "Preferred pharmacy confirmed.",
    "Instructions provided in writing.",
    "Transportation arranged.",
    "Contact information updated.",
    "Questions addressed.",
}
# fmt: off
ICD = {
    "I10", "E78.5", "M54.50", "J30.9", "K21.9", "M25.511", "R07.9", "R42", "R53.1", "R10.9",
    "R51.9", "Z13.1", "R73.03", "R53.83", "R06.02", "R05.9", "J44.9", "I50.9", "I25.10",
    "D64.9", "M17.11", "M25.561", "M25.562", "E11.9", "Z79.4", "N18.31", "N18.32", "I12.9",
    "Z91.81", "R26.89", "Z79.899", "E66.9", "Z87.891", "J44.1", "I50.32", "E11.65", "R26.81",
    "M62.81",
}
CPT = {
    "99348", "99349", "99350", "99213", "99214", "99215", "99283", "99284", "99285", "80053",
    "80048", "85025", "36415", "71045", "71046", "97530", "97140", "20610", "97110", "82962",
    "97112",
}
# fmt: on
SITES = {None, "office", "emergency", "laboratory", "imaging", "home", "therapy"}
SCHEMA = {
    t: {f.name for f in fields(t)}
    for t in (FactualStudy, PatientHistory, PatientNote, PatientEncounter)
}


def reading(series, key, cut):
    values = series.get(key, ())
    assert len(values) <= 1
    return 0 if not values else (1 if values[0][1] >= cut else -1)


def change(series, key):
    values = series.get(key, ())
    if len(values) < 2:
        return 0
    assert len(values) == 2 and values[0][0] != values[1][0]
    before, after = sorted(values)
    ticks = round(after[1] * 10) - round(before[1] * 10)
    return int(ticks >= 10) - int(ticks <= -10)


def decode(family, x, h):
    """Independent chart interpretation, using neither census nor internal decoder."""
    if family == "primary":
        assert h is None and all(x[j].is_integer() for j in (9, 72, 119))
        z = 0 if math.isnan(x[193]) else (1 if x[193] < 3.5 else -1)
        return int(x[9]), int(x[72]), int(x[119]), z
    assert type(h) is PatientHistory and vars(h).keys() == SCHEMA[PatientHistory]
    assert 45 <= x[9] <= 89 and x[9].is_integer() and 18.5 <= x[14] <= 43
    assert h.labs.keys() <= {
        "sodium_mmol_L",
        "creatinine_mg_dL",
        "HbA1c_percent",
        "hemoglobin_g_dL",
    }
    assert h.vitals.keys() <= {"pulse_bpm", "temperature_C", "systolic_mmHg"}
    assert h.pros.keys() <= {
        "fatigue_0_10",
        "sleep_quality_0_10",
        "mMRC",
        "knee_pain_0_10",
        "fear_of_falling_0_10",
    }
    o = int(x[9] >= 70)
    report = {}
    for note in h.notes:
        assert type(note) is PatientNote and vars(note).keys() == SCHEMA[PatientNote]
        first, detail = note.text.split(". ", 1)
        assert detail in DETAIL and -480 <= note.day <= 0
        if note.note_type in REPORTS:
            neg, pos = REPORTS[note.note_type]
            assert first in neg | pos and note.note_type not in report
            report[note.note_type] = 1 if first in pos else -1
        else:
            assert first in ROUTINE[note.note_type]
    visits = h.encounters or ()
    for v in visits:
        assert type(v) is PatientEncounter and vars(v).keys() == SCHEMA[PatientEncounter]
        assert -480 <= v.day <= 0 and v.setting in SITES
        assert v.available_day is None or v.day <= v.available_day <= 0
        assert all(code in ICD for code in v.icd10cm or ())
        assert all(code in CPT for code in v.cpt or ())
    if family == "pulmonary":
        days = [v.day for v in visits if "J44.1" in (v.icd10cm or ()) and v.day >= -449]
        return o, reading(h.pros, "mMRC", 2), len(days), sum(d >= -89 for d in days)
    if family == "cardiac":
        homes = {"99348", "99349", "99350"}
        k = sum(v.day >= -119 and not homes.isdisjoint(v.cpt or ()) for v in visits)
        return o, report.get("cardiology", 0), k
    if family == "function":
        return o, report.get("occupational therapy", 0), -change(h.labs, "hemoglobin_g_dL")
    if family == "knee":
        last = {
            c: max((v.day for v in visits if c in (v.cpt or ())), default=None)
            for c in ("20610", "97110")
        }
        q = 0 if None in last.values() else int(np.sign(last["20610"] - last["97110"]))
        return int(x[14] >= 30), change(h.pros, "knee_pain_0_10"), q
    if family == "metabolic":
        done = [v for v in visits if "82962" in (v.cpt or ())]
        j = sum("E11.65" in (v.icd10cm or ()) for v in done)
        return o, len(done), j, reading(h.labs, "HbA1c_percent", 8), report.get("endocrinology", 0)
    if family == "renal":
        lags = [0 if v.available_day is None else v.available_day - v.day for v in visits]
        assert all(0 <= lag <= 32 for lag in lags)
        return (
            o,
            reading(h.vitals, "systolic_mmHg", 140),
            len(visits),
            sum(lag >= 8 for lag in lags),
        )
    assert family == "gait"
    weights = {
        ("R26.81", "97112"): 1,
        ("M62.81", "97110"): 1,
        ("M62.81", "97112"): -1,
        ("R26.81", "97110"): -1,
    }
    j = sum(
        weights.get(pair, 0)
        for v in visits
        for pair in product(set(v.icd10cm or ()), set(v.cpt or ()))
    )
    return o, reading(h.pros, "fear_of_falling_0_10", 6), int(np.sign(j))


def reordered(h):
    def reverse_codes(codes):
        return codes[::-1] if codes else codes

    visits = h.encounters
    if visits:
        visits = tuple(
            replace(v, icd10cm=reverse_codes(v.icd10cm), cpt=reverse_codes(v.cpt))
            for v in reversed(visits)
        )
    return replace(h, notes=h.notes[::-1], encounters=visits)


def fixture_charts(law, keys):
    # Include all cells, even those too rare to see in a finite study.
    for query in (False, True):
        x = subject._manual(law, np.array(keys), np.random.default_rng(70 + int(query)))
        rng, bg = random.Random(80 + int(query)), random.Random(90 + int(query))
        for fields_, key in zip(x, keys):
            h = None
            if law.family_id != "primary":
                h = subject._history(law.family_id, key, rng, bg, query)
                h.validate()
                h = reordered(h)
            assert decode(law.family_id, fields_, h) == key
            assert subject._read_record(law.family_id, fields_, h) == key


def boundary_charts():
    x = np.zeros(24)
    x[9], x[14] = 70, 30
    for feed in (None, ()):
        h = PatientHistory(encounters=feed)
        assert decode("metabolic", x, h) == (1, 0, 0, 0, 0)
        assert decode("renal", x, h) == (1, 0, 0, 0)
        assert h.encounters is feed
    visits = (
        PatientEncounter(-89, icd10cm=("J44.1",), cpt=("97110",), available_day=-4),
        PatientEncounter(-89, icd10cm=("J44.1",), cpt=("20610",), available_day=-8),
        PatientEncounter(-90, icd10cm=("J44.1",), cpt=None),
        PatientEncounter(-449, icd10cm=("J44.1",), cpt=()),
        PatientEncounter(-450, icd10cm=("J44.1",), cpt=None),
    )
    for v in (visits, visits[::-1]):
        h = PatientHistory(encounters=v)
        for family, key in (("pulmonary", (1, 0, 4, 2)), ("knee", (1, 0, 0))):
            assert decode(family, x, h) == subject._read_record(family, x, h) == key
    h = PatientHistory(
        encounters=(
            PatientEncounter(-35, available_day=-28),
            PatientEncounter(-35, available_day=-27),
            PatientEncounter(-35),
        )
    )
    assert decode("renal", x, h) == subject._read_record("renal", x, h) == (1, 0, 3, 1)


ROOT = (1459930127, 3022121981, 1606921144, 228358117)
SPLITS = ("context", "query", "study")
PHASES = ("census", "manual", "specialty", "background", "assignment", "outcome", "followup", "id")


def stream(name, i, split, phase):
    key = CASES[name][3], i, SPLITS.index(split), PHASES.index(phase)
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(ROOT, spawn_key=key)))


def tracked_draw(law, name, i, seen):
    from unittest.mock import patch

    required = {("study", "id"), ("context", "assignment"), ("context", "outcome")}
    for split in ("context", "query"):
        required.update((split, ph) for ph in ("census", "manual"))
        if law.family_id != "primary":
            required.update((split, ph) for ph in ("specialty", "background"))
    if law.outcome_type == "rmst":
        required.add(("context", "followup"))
    with patch.object(subject, "_rng", wraps=subject._rng) as traced:
        study, truth = law.sample_draw(i)
    assert len(traced.call_args_list) == len(required)
    for call in traced.call_args_list:
        model, draw, split, phase = call.args
        assert (model, draw) == (law, i)
        required.remove((split, phase))
        token = stream(name, i, split, phase).bytes(16)
        assert subject._rng(*call.args).bytes(16) == token and token not in seen
        seen.add(token)
    assert study.study_id == stream(name, i, "study", "id").bytes(12).hex()
    return study, truth


def independence_fixtures(law):
    from unittest.mock import patch

    small = replace(law, n_ctx=96, n_q=48)
    original = subject._rng

    def redirect(model, i, split, phase):
        switch = phase in ("assignment", "outcome", "followup", "id")
        return original(model, 1 if switch else i, split, phase)

    factual, truth = small.sample_draw(0)
    with patch.object(subject, "_rng", side_effect=redirect):
        changed, other = small.sample_draw(0)
    # Change every label stream and the identifier, holding measurement streams fixed.
    for key in ("X_manual_ctx", "X_manual_q", "histories_ctx", "histories_q"):
        np.testing.assert_array_equal(getattr(factual, key), getattr(changed, key))
    for key in ("mu0_q", "mu1_q", "prop_q", "cate_q", "sigma0_sq_q", "sigma1_sq_q"):
        np.testing.assert_array_equal(getattr(truth, key), getattr(other, key))
    if law.family_id == "renal":
        for k, rates in (
            (0, (0.16, 0.89)),
            (3, (0.16, 0.89)),
            (4, (0.89, 0.16)),
            (10, (0.89, 0.16)),
        ):
            for split, expected in enumerate(rates):
                with (
                    patch.object(subject, "_background", wraps=subject._background) as bg,
                    patch.object(subject, "_incidental", wraps=subject._incidental) as visit,
                ):
                    subject._history(
                        "renal", (1, 1, k, k), random.Random(6), random.Random(17), bool(split)
                    )
                assert bg.call_args.args[1] == expected
                assert [c.args[2] for c in visit.call_args_list] == [expected] * k


def split_rows(name, i, split, x, charts, cells, keys):
    family = CASES[name][0]
    n = 1024 if split == "context" else 256
    assert type(x) is np.ndarray and not np.isinf(x).any()
    assert x.shape == (n, 216 if family == "primary" else 24)
    if family == "primary":
        assert charts is None
    else:
        assert type(charts) is tuple and len(charts) == n
        assert any(h.encounters for h in charts) and any(h.notes for h in charts)
    # Independently invert the exact clinical CDF in the committed row order.
    cdf = np.cumsum([float(cells[k].mass) for k in keys])
    uniforms = stream(name, i, split, "census").random(n)
    indices = np.searchsorted(cdf / cdf[-1], uniforms, side="right")
    decoded = [
        decode(family, row, None if charts is None else charts[j]) for j, row in enumerate(x)
    ]
    assert decoded == [keys[j] for j in indices]
    return [cells[key] for key in decoded]


def replay_labels(name, i, s, truth, rows):
    n = 1024
    expected = stream(name, i, "context", "assignment").random(n) < [float(r.e) for r in rows]
    np.testing.assert_array_equal(s.A_ctx, expected)
    chosen = [r.arms[int(a)] for r, a in zip(rows, expected)]
    rng = stream(name, i, "context", "outcome")
    if s.outcome_type != "rmst":
        assert s.event_ctx is s.event_time_ctx is s.event_indicator_ctx is None
        assert s.horizon is s.rmst_horizon is truth.horizon is truth.censor_rate_ctx is None
        y = np.array([float(a.mu) for a in chosen])
        if s.outcome_type == "binary":
            np.testing.assert_array_equal(s.Y_ctx, rng.random(n) < y)
        else:
            sd = np.sqrt([float(a.var) for a in chosen])
            near(s.Y_ctx, y + rng.standard_t(7, size=n) * sd * sqrt(5 / 7))
        return
    assert s.horizon == s.rmst_horizon == truth.horizon == H
    np.testing.assert_array_equal(s.Y_ctx, s.event_time_ctx)
    np.testing.assert_array_equal(s.event_ctx, s.event_indicator_ctx)
    draws = rng.random((n, 3))
    followup = stream(name, i, "context", "followup").random(n)
    for arm, u, v, observed, event in zip(chosen, draws, followup, s.Y_ctx, s.event_ctx):
        t = next((day for day, p, z in zip(T, arm.hazards, u) if z < float(p)), H + 1)
        g1, g2 = map(float, arm.retention[1:])
        c = H if v < g2 else (196 if v < g1 else 84)
        assert (observed, event) == observation(t, c)
    assert truth.censor_rate_ctx == np.mean(np.isin(s.Y_ctx, (84, 196)))


def check_study(name, i, s, t, cells, keys, ref):
    family, group, endpoint, _ = CASES[name]
    assert type(s) is FactualStudy and type(t) is OracleTruth
    s.validate()
    assert vars(s).keys() == SCHEMA[FactualStudy] and s.manual_feature_names == ()
    assert s.study_id == t.study_id and t.tier == "adv_r8_sealed"
    assert s.outcome_type == t.outcome_type == endpoint and t.regime == group
    assert s.modality == t.modality == ("tabular_only" if family == "primary" else "multimodal")
    assert (s.n_ctx, s.n_q) == (t.n_ctx, t.n_q) == (1024, 256)
    cols = (9, 72, 119, 193) if family == "primary" else ((14,) if family == "knee" else (9,))
    assert t.active_manual_cols == cols
    assert t.is_null_cate is t.is_exact_zero_effect is (ref["cate_sd"] == 0)
    meta = t.metadata
    assert meta["law_id"] == "r8_" + name and meta["family_id"] == family
    assert meta["evaluation_group"] == group and meta["split"] == "sealed_eval"
    assert meta["identifiable"] is (ref["gap"] == 0)
    assert meta["structural_positivity_violation"] is (name == "winter_policy")
    assert meta["structural_followup_violation"] is (name == "home_transfer")
    for key, expected in (
        ("ate_pop", ref["ate"]),
        ("eif_var_pop", ref["eif_variance"]),
        ("eif_se_n", sqrt(ref["eif_variance"] / 1024)),
        ("outcome_scale", ref["randomized_sd"]),
        ("kappa_ess", ref["kappa"]),
        ("ess_n", 1024 * ref["kappa"]),
    ):
        near(getattr(t, key), expected)
    near(meta["true_cate_sd_ref"], ref["cate_sd"])
    near(meta["naive_bias_pop"], ref["naive_bias"])
    if ref["gap"]:
        near(meta["manski_ate_bounds"], ref["bounds"])
        assert meta["z_robinson_1d_ref"] is None
    else:
        assert meta.get("manski_ate_bounds") is None
        near(meta["z_robinson_1d_ref"], ref["z"])

    ctx = split_rows(name, i, "context", s.X_manual_ctx, s.histories_ctx, cells, keys)
    q = split_rows(name, i, "query", s.X_manual_q, s.histories_q, cells, keys)
    for value in (meta["true_prop_ctx"], meta["true_y0_ctx"], meta["true_y1_ctx"]):
        assert type(value) is np.ndarray and value.shape == (1024,) and np.isfinite(value).all()
    for value in (t.mu0_q, t.mu1_q, t.prop_q, t.cate_q, t.sigma0_sq_q, t.sigma1_sq_q):
        assert type(value) is np.ndarray and value.shape == (256,) and np.isfinite(value).all()
    near(meta["true_prop_ctx"], [r.e for r in ctx], atol=0)
    near(t.prop_q, [r.e for r in q], atol=0)
    for a in (0, 1):
        near(meta[f"true_y{a}_ctx"], [r.arms[a].mu for r in ctx])
        near(getattr(t, f"mu{a}_q"), [r.arms[a].mu for r in q])
        near(getattr(t, f"sigma{a}_sq_q"), [r.arms[a].var for r in q])
    near(t.cate_q, [r.tau for r in q])
    near(t.ate_query, sum(r.tau for r in q) / 256)
    assert t.ate_query == t.cate_q.mean()
    mask = meta["unsupported_q_mask"]
    assert mask.shape == (256,) and mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [r.gap for r in q])
    if name != "home_transfer":
        np.testing.assert_array_equal(mask, (t.prop_q == 0) | (t.prop_q == 1))
    replay_labels(name, i, s, t, ctx)
    oracle = [v for v in (*vars(t).values(), *meta.values()) if isinstance(v, np.ndarray)]
    factual = [v for v in vars(s).values() if isinstance(v, np.ndarray)]
    assert not any(np.shares_memory(a, b) for a, b in product(factual, oracle))


def coarsened_risk(name, cells):
    reduced = defaultdict(list)
    if name in ("winter_policy", "home_transfer"):
        for key, r in cells.items():
            reduced[key[:-1]].append(r)
        error = sum(
            min(sum(r.mass for r in rows if r.gap == label) for label in (0, 1))
            for rows in reduced.values()
        )
        target = 0.14830474 if name == "winter_policy" else 0.210787115
        near(float(error), target, atol=5e-9)
        return f"mask error without the last coordinate = {float(error):.9f}"
    if name in ("knee_course", "knee_margin", "balance_training"):
        for key, r in cells.items():
            reduced[key[:-1] + (abs(key[-1]),)].append(r)
        risk = 0
        for rows in reduced.values():
            assert len({r.mass for r in rows}) == 1
            mean = sum(r.mass * r.tau for r in rows) / sum(r.mass for r in rows)
            risk += sum(r.mass * (r.tau - mean) ** 2 for r in rows)
        target = {"knee_course": 4.9298, "knee_margin": 0.4373, "balance_training": 100.0101}
        near(sqrt(risk), target[name], atol=5e-5)
        return f"effect RMSE without sign, retaining magnitude = {sqrt(risk):.9f}"
    return ""


def manifest(laws):
    spec = subject.compute_r8_sealed_eval_manifest()
    assert spec == subject.compute_r8_sealed_eval_manifest()
    digest = spec.pop("manifest_sha256")
    canonical = json.dumps(spec, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    assert digest == hashlib.sha256(canonical).hexdigest()
    assert spec["draws"] == tuple(range(8)) and len(spec["laws"]) == len(CASES)
    assert [entry["law_id"] for entry in spec["laws"]] == [law.law_id for law in laws.values()]
    settings = spec["generator"]
    assert settings["root"] == ROOT
    assert settings["split_keys"] == SPLITS and settings["phase_keys"] == PHASES
    assert settings["standardized_student_df"] == 7 and settings["horizon"] == H
    assert settings["assessment_days"] == T and settings["loss_days"] == (84, 196)
    for entry in spec["laws"]:
        law = laws[entry["law_id"].removeprefix("r8_")]
        assert all(entry[key] == value for key, value in vars(law).items())
        table = subject._population(law)
        arrays = [table.x, table.mass, table.prop]
        for arm in (table.a0, table.a1):
            arrays.extend((arm.mu, arm.variance))
            if law.outcome_type == "rmst":
                arrays.extend((arm.hazard, arm.follow))
        body = [[list(a.shape), [f"{number:.12g}" for number in a.flat]] for a in arrays]
        wire = json.dumps(body, separators=(",", ":")).encode()
        assert entry["census_sha256"] == hashlib.sha256(wire).hexdigest()
    return digest


def compare_truth(a, b):
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, dict):
            compare_truth(value, b[key])
        elif isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, b[key])
        else:
            assert value == b[key]


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cohort = subject.get_adversarial_healthcare_r8_sealed_eval_laws()
    laws = {law.law_id.removeprefix("r8_"): law for law in cohort}
    assert len(cohort) == len(CASES) and laws.keys() == CASES.keys()
    print("Round 8 independent synthetic truth audit")
    digest = manifest(laws)
    print("Manifest SHA-256", digest)
    print("Population values, rounded for display. Fractions use the full census.")
    print("z is the one-direction design signal. Undefined values are marked NA.")
    specs = {}
    for name, law in laws.items():
        assert (law.family_id, law.evaluation_group, law.outcome_type, law.stream) == CASES[name]
        assert (law.n_ctx, law.n_q) == (1024, 256)
        cells = dict(census(name))
        ref = reference(name, list(cells.values()))
        keys = compare_census(name, law, cells, ref)
        specs[name] = cells, keys, ref
        e = [float(r.e) for r in cells.values()]
        g = [float(p) for r in cells.values() for arm in r.arms for p in arm.retention]
        retention = f"   min G={min(g):.8f}" if g else ""
        print(f"\n{name}   cells={len(cells)}   e=[{min(e):.8f}, {max(e):.8f}]{retention}")
        print(
            "  "
            + "   ".join(
                f"{key}={ref[key]:.9f}" for key in ("treated", "m0", "m1", "ate", "cate_sd")
            )
        )
        print(
            "  "
            + "   ".join(
                f"{key}={ref[key]:.9f}" for key in ("randomized_sd", "naive_bias", "kappa")
            )
        )
        z = "NA" if ref["z"] is None else f"{ref['z']:.9f}"
        print(
            f"  EIF variance={ref['eif_variance']:.9f}   SE={sqrt(ref['eif_variance'] / 1024):.9f}   z={z}"
        )
        if ref["gap"]:
            lo, hi = ref["bounds"]
            print(f"  gap mass={ref['gap']:.12f}   compatible ATE=[{lo:.12f}, {hi:.12f}]")
        risk = coarsened_risk(name, cells)
        if risk:
            print("  " + risk)

    total = sum(len(cells) for cells, _, _ in specs.values())
    print(f"\nPASS   {total} census rows and {total * 2} arm distributions")
    boundary_charts()
    for name, law in laws.items():
        fixture_charts(law, list(specs[name][0]))
        independence_fixtures(law)
    print("PASS   two chart fixtures per census row, reordering, ties and capture boundaries")
    print("PASS   changing assignment, outcome, follow-up and ID streams preserves baselines")
    seen = set()
    saved = {}
    for name, law in laws.items():
        for i in range(8):
            s, t = tracked_draw(law, name, i, seen)
            check_study(name, i, s, t, *specs[name])
            saved[name, i] = s.input_digest(), t
    assert len(saved) == len({d for d, _ in saved.values()}) == 96
    print(f"PASS   {len(seen)} distinct stream starts and all 96 studies")
    print("PASS   98,304 context and 24,576 query records decoded from factual data")
    print("PASS   assignments, responses, follow-up, masks, truth arrays, metadata and references")
    for (name, i), (factual, truth) in reversed(saved.items()):
        s, t = laws[name].sample_draw(i)
        assert s.input_digest() == factual
        compare_truth(vars(t), vars(truth))
    assert digest == manifest(laws)
    print("PASS   96 reverse-order replays, all factual digests and truth fields matched")
    print("PASS   manifest unchanged after generation")


if __name__ == "__main__":
    main()
