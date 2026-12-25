"""Independent census checks for the knee and clinic_link calculations.

Run with python -I -B verify_information.py. Uses the standard library and
the probabilities in the synthetic design. Reads no files or study objects.
Compare the printed values with information_tables.md.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb, fsum, sqrt


def knee_variance(i, j):
    """Enumerate chronological procedure sequences and setting masks exactly."""
    n = i + j
    full = defaultdict(lambda: [0, 0])
    last = defaultdict(lambda: [0, 0])
    for kinds in product((0, 1), repeat=n):
        if sum(kinds) != i:
            continue
        # 1 denotes injection. Give each last type half the probability,
        # uniformly distributed among the arrangements of the earlier visits.
        sign = kinds[-1]
        prior = Fraction(1, 2 * comb(n - 1, i - sign))
        for mask in product((0, 1), repeat=n):
            k = sum(mask)
            captured = sum(a * b for a, b in zip(kinds, mask, strict=True))
            mass = prior * Fraction(91**k * 9 ** (n - k), 100**n)
            full[captured, k - captured, mask][sign] += mass
            last[captured, k - captured, mask[-1]][sign] += mass

    assert sum(a + b for a, b in full.values()) == 1
    for (x, y, mask), (a, b) in full.items():
        c, d = last[x, y, mask[-1]]
        assert a * d == b * c  # Same posterior even given all earlier flags.
    # Signs are -1 and +1, so each group's variance times mass is 4ab/(a+b).
    return sum(4 * a * b / (a + b) for a, b in full.values())


def knee():
    factor = sum(knee_variance(i, j) for i in (1, 2) for j in range(1, 6)) / 10
    print("Fraction of sign variance left", factor, float(factor))
    for amplitude in (6.2, 0.55):
        mse = 0.0
        for b, v in product((0, 1), (-1, 0, 1)):
            pv = {-1: 0.38 - 0.11 * b, 0: 0.26, 1: 0.36 + 0.11 * b}[v]
            delta = amplitude * (1 - 0.55 * b + 0.45 * v)
            mse += (0.46 if b else 0.54) * pv * 0.78 * delta**2
        print(
            f"Amplitude {amplitude:g}   date deletion {sqrt(mse):.10f}"
            f"   bag bound {sqrt(mse * factor):.10f}"
        )


def chart(quality):
    """Count the ways to populate exactly d routine days by inclusion-exclusion."""
    a, b = Fraction(48, 100) * quality, Fraction(67, 100) * quality
    pmf = {}
    for d in range(7):
        for i in range(d + 1):
            for j in range(6 * d + 1):
                # Place i notes. Forbid each of the d-i days without a note
                # from having all six of its measurement slots empty.
                ways = comb(d, i) * sum(
                    (-1) ** h * comb(d - i, h) * comb(6 * (d - h), j)
                    for h in range(d - i + 1)
                )
                if ways:
                    assert ways > 0
                    pmf[d, i, j] = (
                        ways
                        * sum(
                            comb(n, d)
                            * a**i
                            * (1 - a) ** (n - i)
                            * b**j
                            * (1 - b) ** (6 * n - j)
                            for n in range(max(1, d), 7)
                        )
                        / 6
                    )
    assert len(pmf) == 644 and sum(pmf.values()) == 1
    return {key: float(p) for key, p in pmf.items()}


def binomial(n, k, p):
    return comb(n, k) * p**k * (1 - p) ** (n - k)


def visits(o, m, k):
    """Accumulate raw moments across all possible numbers of delayed visits."""
    mass = (0.42 if o else 0.58) * {-1: 0.48 - 0.13 * o, 0: 0.21, 1: 0.31 + 0.13 * o}[m]
    mass *= binomial(10, k, 0.26 + 0.23 * o + 0.08 * (m == 1))
    density = (k - 4.5) / 3
    rows = []
    for count in range(k + 1):
        p = mass * binomial(k, count, 0.18 + 0.18 * o)
        late = 2 * count > k
        e = 0.49 + 0.17 * density + 0.08 * m - 0.16 * late + 0.045 * o
        y = 18 + 2.3 * density + 2.5 * m + 3.4 * late + 1.2 * o
        t = 0.6 + 4.9 * density - 3.3 * late + 2.4 * density * m
        rows.append(
            (p, p * t, p * t**2, p * e, p * (1 - e), p * e * (y + t), p * (1 - e) * y)
        )
    return tuple(map(fsum, zip(*rows, strict=True)))


def contrast(row):
    return row[5] / row[3] - row[6] / row[4]


def clinic():
    low, high = chart(Fraction(16, 100)), chart(Fraction(89, 100))
    assert low.keys() == high.keys()
    mse, bias = [0.0] * 6, [0.0] * 6
    for old, pressure in product((0, 1), (-1, 0, 1)):
        by_k = [visits(old, pressure, k) for k in range(11)]
        for row in by_k:
            mse[0] += row[2] - row[1] ** 2 / row[0]
            bias[0] += row[0] * contrast(row) - row[1]

        # Collapse first to low and high visit intensity, then mix by chart.
        small = tuple(map(fsum, zip(*by_k[:4], strict=True)))
        large = tuple(map(fsum, zip(*by_k[4:], strict=True)))
        base = (small[1] + large[1]) / (small[0] + large[0])
        for state, lo in low.items():
            hi = high[state]
            q = [hi * a + lo * b for a, b in zip(small, large, strict=True)]
            c = [lo * a + hi * b for a, b in zip(small, large, strict=True)]
            values = (q[1] / q[0], c[1] / c[0], base, contrast(q), contrast(c))
            for idx, value in enumerate(values, 1):
                mse[idx] += q[2] - 2 * value * q[1] + value**2 * q[0]
                bias[idx] += q[0] * value - q[1]

    assert abs(bias[1]) < 1e-12 and abs(bias[3]) < 1e-12
    print(
        f"With K   CATE floor {sqrt(mse[0]):.10f}   observed contrast bias {bias[0]:.10f}"
    )
    labels = (
        "Query effect",
        "Context effect",
        "No routine chart",
        "Query contrast",
        "Context contrast",
    )
    print("Without register            RMSE     Mean error")
    for label, err, diff in zip(labels, mse[1:], bias[1:], strict=True):
        if abs(diff) < 1e-12:
            diff = 0.0
        print(f"{label:19s} {sqrt(err):.10f} {diff: .10f}")


if __name__ == "__main__":
    knee()
    clinic()
