"""Small invented, CPU-only probes of fold-local feature choices.

No pipeline, data files, benchmark, pretrained model or external service.
Run from the project root with PYTHONPATH=. See representation.md.
"""

from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from oci.swarm_pipeline import encounter_features as ef
from oci.swarm_pipeline.schema import PatientEncounter as Visit
from oci.swarm_pipeline.schema import PatientHistory as History

CASES = (
    "order",
    "age",
    "repeat",
    "transition",
    "feed",
    "partial",
    "interior",
    "null",
    "wide",
    "wide_order",
    "wide_partial",
    "icd3",
    "rare",
    "rare_low",
    "rare_high",
    "rare_wide",
    "crowded",
    "reverse",
    "drop",
)
PATTERNS = {
    "order": ("BAAABBBA", "BBBAAABA"),
    "age": ("ABBA", "BAAB"),
    "repeat": ("AAAB", "ABBB"),
    "transition": ("ABBAAB", "BAABAB"),
}


def _history(case, positive, rng):
    if case in PATTERNS:
        pattern = PATTERNS[case][int(positive)]
        return History(
            encounters=tuple(
                Visit(-11 * i, "room", (token,), ())
                for i, token in enumerate(pattern[::-1])
            )
        )
    if case in ("feed", "reverse"):
        return History(encounters=None if positive else ())
    if case in ("partial", "interior"):
        t = int(positive) + (2 if case == "partial" else 0)
        return History(
            encounters=tuple(
                Visit(i - 3, "room", None if i == t else (), ()) for i in range(4)
            )
        )
    if case == "drop":
        return History(encounters=(Visit(-1, "room", ("F" if positive else "J",), ()),))

    if case == "null" and rng.random() < 0.25:
        return History(encounters=None if rng.random() < 0.5 else ())
    # Long-tailed exact diagnosis strings and ordinary recurring distractors.
    # Draw code variants independently, with no patient identifier.
    visits = []
    wide = case in ("rare_wide", "crowded")
    for i in range(4 if case in ("wide_order", "wide_partial") else 5):
        codes = tuple(f"W{v:05d}" for v in rng.integers(100000, size=3))
        proc = tuple(
            f"X{v:02d}" for v in rng.integers(64 if wide else 32, size=6 if wide else 3)
        )
        if case == "crowded":
            proc += tuple(f"Z{v:02d}" for v in rng.integers(90, size=4))
        if case == "wide":
            codes += ("C" if positive else "D",)
        elif case == "wide_order":
            codes += (("ABAB", "BAAB")[int(positive)][i],)
        elif case == "wide_partial" and i == int(positive):
            codes = None
        elif case == "icd3":
            prefix = "M41" if positive else "Q52"
            codes += (f"{prefix}.{rng.integers(10000)}",)
        elif (case.startswith("rare") or case == "crowded") and positive and i == 0:
            proc += ("Y",)
        if case == "null":
            codes = None if rng.random() < 0.3 else codes
            proc = () if rng.random() < 0.2 else proc
        day = (
            i - 4 if case in ("wide_order", "wide_partial") else -int(rng.integers(365))
        )
        visits.append(Visit(day, f"room{rng.integers(3)}", codes, proc))
    return History(encounters=tuple(visits))


def _simulate(case, n, seed):
    rng = np.random.default_rng(seed)
    baseline = rng.normal(size=n)
    p = {
        "rare": 0.2,
        "rare_low": 0.07,
        "rare_high": 0.29,
        "rare_wide": 0.2,
        "crowded": 0.2,
    }.get(case, 0.5)
    positive = rng.random(n) < p
    x = (positive - p) / math.sqrt(p * (1 - p))
    if case == "null":
        x[:] = 0
    a = rng.binomial(1, 1 / (1 + np.exp(-0.75 * baseline - 0.9 * x)))
    y = 0.6 * a + 0.8 * baseline + x + rng.normal(size=n)
    histories = tuple(_history(case, value, rng) for value in positive)
    if case == "reverse":
        queries = tuple(_history(case, not value, rng) for value in positive)
    elif case == "drop":
        queries = (History(),) * n
    else:
        queries = histories
    return baseline, np.column_stack((a, y)), histories, queries


def _comparators(train):
    """Training-only plain frequency screens for width and coverage comparisons."""
    freq = Counter()
    for h in train:
        freq.update(
            {
                (j, term)
                for visit in h.encounters or ()
                for j, values in enumerate(ef._channels(visit))
                for term in values
            }
        )
    variants = Counter(tok[:3] for src, tok in freq if src == 1)
    populated = sum(bool(h.encounters) for h in train)
    threshold = math.ceil(0.02 * populated)
    ranked = sorted(
        (
            t
            for t in freq
            if freq[t] >= threshold and (t[0] != 3 or variants[t[1]] >= 2)
        ),
        key=lambda term: (-freq[term], term),
    )
    for label, budget in (
        ("small", 8),
        ("head", min(20, max(8, math.ceil(math.sqrt(populated))))),
    ):
        selected = set()
        for source, weight in enumerate((1, 2, 2, 1)):
            selected.update(
                [t for t in ranked if t[0] == source][: budget * weight // 6]
            )
        selected.update(
            [t for t in ranked if t not in selected][: budget - len(selected)]
        )
        yield label, tuple(t for t in ranked if t in selected)
    yield "broad", tuple(ranked[:48])


def _alternative_view(batch, n, terms, *, cap=True):
    # Reuse the production row transform. Fit all moments on the leading
    # training rows only, including when testing a different vocabulary.
    raw = ef._raw(batch, "sequence", terms)
    groups = np.array([group for group, _ in ef._layout("sequence", terms)])
    train = raw[:n]
    counts = np.maximum(1, np.isfinite(train).sum(axis=0))
    means = np.nansum(train, axis=0) / counts
    sd = np.sqrt(np.nansum((train - means) ** 2, axis=0) / counts)
    keep = sd > 1e-10
    values = np.nan_to_num((raw - means) / np.maximum(0.2, sd))
    if cap:
        for group, limit in ef._GROUP_VARIANCE.items():
            idx = (groups == group) & keep
            energy = (values[:n, idx] ** 2).sum() / n
            values[:, idx] /= max(1.0, math.sqrt(energy / limit))
    return np.clip(values[:, keep], -6, 6)


def _views(train, test):
    fit = ef.fit_encounter_features(train, mode="sequence")
    n = len(train)
    batch = train + test
    z = fit.transform(batch)
    assert np.array_equal(z[n], fit.transform(test[:1])[0])
    assert np.array_equal(z[:n], fit.transform(train))
    groups = np.array(fit.groups, dtype=str)
    yield "off", z[:, :0]
    yield "presence", z[:, groups == "presence"]
    yield "bag", z[:, groups != "sequence"]
    yield "sequence", z
    # Leave fitted scales unchanged when removing a component.
    for label, pattern in (
        ("no_order", "sequence__order_"),
        ("no_age", "sequence__age_"),
        ("no_icd3", "icd3_"),
        ("no_overlap", "sequence__adjacent_"),
        ("no_position", "presence__position_"),
    ):
        yield label, z[:, [pattern not in name for name in fit.names]]
    yield "uncapped", _alternative_view(batch, n, fit._terms, cap=False)
    for label, terms in _comparators(train):
        yield label, _alternative_view(batch, n, terms)


def _predict(z, baseline, train_labels, train, test, penalty=0.1):
    idx = np.concatenate((train, test))
    x = np.column_stack((np.ones(len(idx)), baseline[idx], z))
    tr = x[: len(train)]
    regularizer = penalty * len(train) * np.eye(x.shape[1])
    regularizer[:2] = 0
    beta = np.linalg.solve(tr.T @ tr + regularizer, tr.T @ train_labels)
    out = x[len(train) :] @ beta
    out[:, 0] = np.clip(out[:, 0], 0.025, 0.975)
    return out


def _run(case, n, seed):
    w, labels, histories, queries = _simulate(case, n, seed)
    predictions = defaultdict(lambda: np.full_like(labels, np.nan))
    widths = Counter()
    for fold in range(3):
        train = np.flatnonzero(np.arange(n) % 3 != fold)
        test = np.flatnonzero(np.arange(n) % 3 == fold)
        tr = tuple(histories[i] for i in train)
        te = tuple(queries[i] for i in test)
        for name, z in _views(tr, te):
            predictions[name][test] = _predict(z, w, labels[train], train, test)
            widths[name] += z.shape[1] / 3
    for name, pred in predictions.items():
        assert np.isfinite(pred).all()
        a, y = (labels - pred).T
        tau = (a @ y) / (a @ a)
        yield name, [widths[name], np.mean(a * a), np.mean(y * y), (tau - 0.6) ** 2]


def _timing():
    rows = tuple(
        History(
            encounters=tuple(
                Visit(
                    -10 * i,
                    f"room{(i + j) % 6}",
                    (f"Q{(i + j) % 100:02d}.{j % 8}", f"H{j % 16}", f"X{i % 3}"),
                    (f"J{(2 * i + j) % 47:02d}", f"F{j % 17}"),
                )
                for i in range(10)
            )
        )
        for j in range(1000)
    )
    start = perf_counter()
    fit = ef.fit_encounter_features(rows[:800], mode="sequence")
    mid = perf_counter()
    z = fit.transform(rows)
    print(
        f"shape {z.shape}, fit {mid - start:.3f}s, transform {perf_counter() - mid:.3f}s"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=360)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2111)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.timing:
        _timing()
        return
    print("case,view,width,brier,y_rmse,effect_rmse")
    for case in CASES:
        results = defaultdict(list)
        for r in range(args.repeats):
            for name, metrics in _run(case, args.n, args.seed + r):
                results[name].append(metrics)
        for name, metrics in results.items():
            width, brier, squared_y, squared_effect = np.mean(metrics, axis=0)
            print(
                f"{case},{name},{width:.1f},{brier:.4f},{squared_y**0.5:.4f},{squared_effect**0.5:.4f}"
            )


if __name__ == "__main__":
    main()
