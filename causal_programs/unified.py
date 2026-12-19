"""One distribution over study mechanisms for synthetic tables and existing records.

The population adapters supply measured pretreatment columns. Everything from
support selection through the factual observation law is shared. Study seeds,
never patient outcomes, determine the random functions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import rmst
from .numeric import expit

SCHEMA = "unified_prior_v2"
CLINICAL = (
    "dense",
    "unmeasured",
    "collider",
    "presence",
    "mnar",
    "heavy",
    "mask_effect",
    "unknown",
    "extraction",
    "fragment",
    "one_hot",
    "epistasis",
    "dag",
    "similarity",
)
_WEIGHTS = {
    "operators": (
        "linear",
        "hinge",
        "threshold",
        "product",
        "tree",
        "network",
        "fourier",
    ),
    "effects": ("zero", "constant", "varying", "reversal"),
    "binary_scales": ("rd", "rr", "odds"),
    "rmst_patterns": rmst.PATTERNS,
    "censoring": rmst.CENSORING,
    "strengths": ("weak", "regular", "strong"),
}
_INTERVALS = (
    "pool_size",
    "binary_magnitude",
    "binary_margin",
    "continuous_magnitude",
    "log_hazard_magnitude",
    "propensity_range",
    "assignment_strength",
)
_PROBS = (
    "missing_probability",
    "proxy_probability",
    "share_probability",
    "randomized_probability",
    "flat_baseline_probability",
)
_COVERAGE = {
    "independent_columns",
    "shared_adjustment",
    "separate_main",
    "separate_pair",
    "separate_triple",
    "quantile_crossing",
}


def _number(x):
    return type(x) in (float, int) and np.isfinite(x)


def _integer(x):
    return type(x) is int and x > 0


@dataclass(frozen=True)
class UnifiedPrior:
    path: Path
    sha256: str
    round: int
    name: str
    raw: dict

    @classmethod
    def parse(cls, raw, path, sha):
        expected = {
            "schema",
            "name",
            "round",
            "widths",
            "support_mean",
            "signal_floors",
            "max_attempts",
            *_WEIGHTS,
            *_INTERVALS,
            *_PROBS,
        }
        # Unmodified v1 manifests predate sparse draws. An absent control
        # means the original unrestricted support distribution.
        if "needle_probability" in raw or "needle_min_width" in raw:
            expected.update(("needle_probability", "needle_min_width"))
        if "rate_tails" in raw:
            expected.add("rate_tails")
            _validate_rate_tails(raw["rate_tails"])
        if raw.get("schema") == SCHEMA:
            if "coverage" in raw:
                expected.add("coverage")
                coverage = raw["coverage"]
                if (
                    not isinstance(coverage, dict)
                    or set(coverage) != _COVERAGE
                    or any(not _number(p) or not 0 <= p <= 1 for p in coverage.values())
                    or sum(p for k, p in coverage.items() if k.startswith("separate_"))
                    > 1
                ):
                    raise ValueError(
                        "invalid coverage probabilities or disjoint support mass"
                    )
            expected |= {
                "clinical",
                "rate_tails",
                "needle_probability",
                "needle_min_width",
            }
            clinical = raw.get("clinical", {})
            if (
                not isinstance(clinical, dict)
                or set(clinical) != set(CLINICAL)
                or any(not _number(p) or not 0 <= p <= 1 for p in clinical.values())
            ):
                raise ValueError(
                    "clinical requires explicit probabilities for every component"
                )
            if "min_expected_events" not in raw.get("rate_tails", {}):
                raise ValueError("rate_tails needs min_expected_events")
        if set(raw) != expected or raw["schema"] not in (SCHEMA, "unified_prior_v1"):
            raise ValueError(f"invalid {SCHEMA} keys {sorted(set(raw) ^ expected)}")
        needle = raw.get("needle_probability", 0.0)
        minimum = raw.get("needle_min_width", 20)
        if not (
            _number(needle) and 0 <= needle <= 1 and _integer(minimum) and minimum >= 3
        ):
            raise ValueError(
                "needle_probability must be in [0, 1] and needle_min_width an integer >=3"
            )
        if not (
            _integer(raw["round"])
            and isinstance(raw["name"], str)
            and raw["name"].strip()
        ):
            raise ValueError("expected a positive round and nonempty name")
        for k in _PROBS:
            if not (_number(raw[k]) and 0 <= raw[k] <= 1):
                raise ValueError(f"{k} must be a probability")
        for k, names in _WEIGHTS.items():
            weights = raw[k]
            if (
                not isinstance(weights, dict)
                or set(weights) != set(names)
                or not all(_number(w) and w >= 0 for w in weights.values())
                or abs(sum(weights.values()) - 1) > 1e-10
            ):
                raise ValueError(
                    f"{k} requires nonnegative weights summing to one for {names}"
                )
        for k in _INTERVALS:
            v = raw[k]
            if not (
                isinstance(v, list)
                and len(v) == 2
                and all(map(_number, v))
                and 0 < v[0] <= v[1]
            ):
                raise ValueError(f"invalid positive interval {k}")
        if not all(map(_integer, raw["pool_size"])) or not (
            _number(raw["support_mean"]) and raw["support_mean"] >= 1
        ):
            raise ValueError(
                "pool_size must contain integers and support_mean must be >=1"
            )
        if raw["binary_magnitude"][1] >= 1 or raw["propensity_range"][1] >= 1:
            raise ValueError("binary magnitude and propensity must be below one")
        if raw["binary_margin"][1] >= 0.5:
            raise ValueError("binary_margin must be below 0.5")
        if not _integer(raw["max_attempts"]) or raw["max_attempts"] > 32:
            raise ValueError("max_attempts must be an integer between 1 and 32")
        floors = raw["signal_floors"]
        keys = {"propensity"} | {
            f"{o}_{k}"
            for o in ("binary", "continuous", "rmst")
            for k in ("baseline", "effect")
        }
        if not isinstance(floors, dict) or set(floors) != keys:
            raise ValueError(f"signal_floors requires {sorted(keys)}")
        for k, pair in floors.items():
            if not (
                isinstance(pair, list)
                and len(pair) == 2
                and all(map(_number, pair))
                and 0 < pair[0] <= pair[1]
                and (k.startswith("continuous") or pair[1] < 0.5)
            ):
                raise ValueError(f"invalid regular and strong floors for {k}")
        widths = raw["widths"]
        if not isinstance(widths, list) or not widths:
            raise ValueError("widths requires [minimum, maximum, mass] entries")
        end = 0
        for entry in widths:
            if not (
                isinstance(entry, list)
                and len(entry) == 3
                and all(map(_integer, entry[:2]))
                and end < entry[0] <= entry[1]
                and _number(entry[2])
                and entry[2] >= 0
            ):
                raise ValueError("invalid or overlapping widths")
            end = entry[1]
        if abs(sum(x[2] for x in widths) - 1) > 1e-10:
            raise ValueError("width masses must sum to one")
        return cls(path, sha, raw["round"], raw["name"], raw)

    def choose(self, key, rng):
        names = _WEIGHTS[key]
        return str(rng.choice(names, p=[self.raw[key][n] for n in names]))

    def width(self, seed):
        rng = _rng(seed, 1)
        widths = self.raw["widths"]
        lo, hi, _ = widths[rng.choice(len(widths), p=[x[2] for x in widths])]
        return _log_integer(rng, lo, hi)


def _rng(seed, slot):
    return np.random.default_rng([int(seed), slot])


def _validate_rate_tails(config):
    probs = ("propensity_probability", "binary_baseline_probability")
    if not isinstance(config, dict) or set(config) - {"min_expected_events"} != {
        *probs,
        "minority_range",
        "min_expected_arm",
    }:
        raise ValueError("invalid rate_tails settings")
    if any(not _number(config[k]) or not 0 <= config[k] <= 1 for k in probs):
        raise ValueError("rate_tails probabilities must be in [0, 1]")
    interval = config["minority_range"]
    if not (
        isinstance(interval, list)
        and len(interval) == 2
        and all(map(_number, interval))
        and 0.001 <= interval[0] < interval[1] < 0.5
    ):
        raise ValueError("rate_tails minority_range requires 0.001 <= low < high < 0.5")
    if not _integer(config.get("min_expected_events", 1)):
        raise ValueError("rate_tails min_expected_events must be a positive integer")
    if not _integer(config["min_expected_arm"]):
        raise ValueError("rate_tails min_expected_arm must be a positive integer")


def _tail_target(prior, seed, axis, n):
    """Sample a marginal probability before observing treatments or outcomes.

    Separate streams keep the two tails independent of each other, the effect
    mechanism and ordinary draws. Return the relative scale for signal floors.
    """
    config = prior.raw.get("rate_tails")
    if not config:
        return None, "ordinary", 1.0
    rng = _rng(seed, {"propensity": 33, "binary_baseline": 34}[axis])
    if rng.random() >= config[axis + "_probability"]:
        return None, "ordinary", 1.0
    low, high = config["minority_range"]
    budget = (
        config["min_expected_arm"]
        if axis == "propensity"
        else config.get("min_expected_events", 4)
    )
    low = max(low, budget / n)
    if low >= high:
        return None, "size_limited", 1.0
    rate = float(np.exp(rng.uniform(np.log(low), np.log(high))))
    if rng.random() < 0.5:
        return rate, "low", rate / high
    return 1.0 - rate, "high", rate / high


def _log_integer(rng, lo, hi):
    return min(hi, int(np.exp(rng.uniform(np.log(lo), np.log(hi + 1)))))


def _unit(x):
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=0)
    return x / np.maximum(1e-10, x.std(axis=0))


def _inputs(x):
    """Measured-value model. Missing values take the column mean on the input scale."""
    obs = np.isfinite(x)
    mu = np.where(obs, x, 0.0).sum(0) / np.maximum(1, obs.sum(0))
    z = _unit(np.where(obs, x, mu))
    return np.clip(z, -5.0, 5.0)


def _knot(x, rng):
    levels = np.unique(x)
    if len(levels) == 1:
        return float(levels[0])
    q = np.quantile(x, rng.uniform(0.2, 0.8))
    i = np.clip(np.searchsorted(levels, q), 1, len(levels) - 1)
    return (levels[i - 1] + levels[i]) / 2


def _term(kind, x, rng):
    """Freeze term parameters including knots for real column permutation checks."""
    d = x.shape[1]
    w = rng.normal(size=d) / np.sqrt(d)
    if kind == "linear":
        return lambda a: a @ w
    if kind == "hinge":
        knot = np.array([_knot(c, rng) for c in x.T])
        return lambda a: np.maximum(a - knot, 0.0) @ w
    if kind == "threshold":
        knot = _knot(x @ w, rng)
        return lambda a: (a @ w > knot).astype(float)
    if kind == "product":
        return lambda a: np.prod(a, axis=1)
    if kind == "tree":
        a, b, c = np.resize(rng.permutation(d), 3)
        root = _knot(x[:, a], rng)
        branch = x[:, a] > root
        if not branch.any() or branch.all():
            return lambda z: z @ w
        left = _knot(x[branch, b], rng)
        right = _knot(x[~branch, c], rng)
        l, r, s, t = rng.normal(size=4)
        return lambda z: np.where(
            z[:, a] > root,
            np.where(z[:, b] > left, l, r),
            np.where(z[:, c] > right, s, t),
        )
    if kind in ("conjunction", "epistasis"):
        cut = np.array([_knot(c, rng) for c in x.T])
        if kind == "conjunction":
            return lambda a: (a > cut).all(1).astype(float)
        design = np.column_stack((np.ones(len(x)), x))
        projection = np.linalg.lstsq(design, x.prod(1), rcond=None)[0]
        return lambda a: a.prod(1) - projection[0] - a @ projection[1:]
    projection = rng.normal(size=(d, 12)) / np.sqrt(d)
    if kind == "network":
        bias, weights = rng.normal(size=(2, 12))
        return lambda a: np.tanh(a @ projection + bias) @ weights
    freq, bias, weights = (
        rng.uniform(0.35, 2.0),
        rng.uniform(0, 2 * np.pi, 12),
        rng.normal(size=12),
    )
    return lambda a: np.cos((a @ projection) * freq + bias) @ weights


def _function(z, support, prior, rng, *, interaction=False, joint=False):
    """Require realized sensitivity for each labelled input, with knots and scaling fixed."""
    if not len(support):
        return np.zeros(len(z)), [], {}
    indices = list(rng.permutation(support))
    y = np.zeros(len(z))
    terms, changes = [], {}
    while indices:
        kind = prior.choose("operators", rng)
        limit = 3 if kind == "tree" else 4 if kind == "product" else 6
        size = min(
            len(indices), int(rng.integers(2 if kind == "product" else 1, limit + 1))
        )
        if joint:
            # Use every reserved input together. The ordinary interaction path
            # can also draw a conjunction or combine several smaller terms.
            kind = rng.choice(["product", "epistasis"])
            size = len(indices)
        elif interaction and not terms and len(indices) >= 2:
            kind = rng.choice(["conjunction", "epistasis"])
            size = min(len(indices), int(rng.integers(2, 4)))
        cols, indices = indices[:size], indices[size:]
        if kind == "product" and size == 1:
            kind = "linear"
        x = z[:, cols]
        weight = rng.choice([-1.0, 1.0]) * rng.uniform(0.2, 1.5)
        for attempt in range(3):
            if attempt == 2:
                kind = "linear"
            law = _term(kind, x, rng)
            v = law(x)
            if v.std() < 1e-8:
                continue
            tests = {}
            shuffled = x.copy()
            for j, col in enumerate(cols):
                shuffled[:, j] = np.roll(x[:, j], 1)
                change = (law(shuffled) - v) * (weight / v.std())
                shuffled[:, j] = x[:, j]
                if np.max(abs(change)) <= 1e-5:
                    break
                tests[int(col)] = change
            if len(tests) == size:
                break
        else:
            # Equal-weight sums of one-hot or complementary indicators can be
            # constant. Rebuild the full score with unequal random weights.
            return _linear_fallback(z, support, rng)
        y += weight * _unit(v)
        terms.append(str(kind))
        changes.update(tests)
    std = max(y.std(), 1e-10)
    raw = (y - y.mean()) / std
    # Smooth bounding avoids creating flat regions at the extremes.
    bounded = 3 * np.tanh(raw / 3)
    sensitivity = {
        str(c): float(np.max(abs(3 * np.tanh((raw + v / std) / 3) - bounded)))
        for c, v in changes.items()
    }
    if y.std() < 1e-8 or min(sensitivity.values()) <= 1e-6:
        return _linear_fallback(z, support, rng)
    return bounded, terms, sensitivity


def _linear_fallback(z, support, rng):
    x = z[:, support]
    weights = rng.choice([-1.0, 1.0], len(support)) * rng.uniform(
        0.3, 1.0, len(support)
    )
    v = x @ weights
    sd = max(v.std(), 1e-10)
    raw = _unit(v)
    y = 3 * np.tanh(raw / 3)
    sensitivity = {}
    for c, col, w in zip(support, x.T, weights):
        shifted = raw + (np.roll(col, 1) - col) * w / sd
        sensitivity[str(c)] = float(np.max(abs(3 * np.tanh(shifted / 3) - y)))
    return y, ["linear"], sensitivity


def _support(eligible, shared, prior, rng):
    k = min(len(eligible), rng.geometric(1 / prior.raw["support_mean"]))
    if not k:
        return np.empty(0, dtype=int)
    order = rng.permutation(eligible)
    if len(shared) and rng.random() < prior.raw["share_probability"]:
        first = rng.choice(shared)
        order = np.r_[first, order[order != first]]
    return order[:k]


def _logit(p):
    return np.log(p) - np.log1p(-p)


def _mean_logistic(score, mean, n_ctx=None):
    """A cohort intercept, calibrated on pretreatment inputs alone."""
    context = score[:n_ctx]
    intercept = _logit(mean)
    lo, hi = intercept - score.max(), intercept - score.min()
    for _ in range(32):
        mid = (lo + hi) / 2
        if expit(context + mid).mean() < mean:
            lo = mid
        else:
            hi = mid
    return expit(score + (lo + hi) / 2)


def binary_arms(p0, deviation, mean_effect, scale):
    """Match mean Y(1)-Y(0) using an intercept on the nominated link.

    Deviation is on that link. An impossible RD or RR raises instead of clipping
    individuals, which would silently change both the mechanism and its roles.
    """
    p0 = np.asarray(p0, dtype=float)
    v = np.broadcast_to(np.asarray(deviation, dtype=float), p0.shape)
    target = p0.mean() + mean_effect
    if not (np.all((0 < p0) & (p0 < 1)) and 0 < target < 1 and np.all(np.isfinite(v))):
        raise ValueError("infeasible baseline or treated mean")
    if scale == "rd":
        p1 = p0 + mean_effect + (v - v.mean())
    elif scale == "rr":
        raw = p0 * np.exp(v - v.max())
        p1 = raw * (target / raw.mean())
    elif scale == "odds":
        p1 = _mean_logistic(_logit(p0) + v, target)
    else:
        raise ValueError(f"unknown treatment scale {scale}")
    if not np.all((0 < p1) & (p1 < 1)):
        raise ValueError("infeasible individual risks")
    return p1


@dataclass
class Mechanism:
    seed: int
    prior: UnifiedPrior
    baseline: np.ndarray
    modifier: np.ndarray
    t: np.ndarray
    propensity: np.ndarray
    roles: np.ndarray
    meta: dict


def _calibrate(
    prior,
    seed,
    slot,
    key,
    draw,
    *,
    constant=False,
    exempt=False,
    unit=1.0,
    floor_scale=1.0,
):
    """Calibrate on oracle vectors before drawing any facts, never on sampled outcomes.

    Keep the study, operator support, endpoint and scale even if the requested
    signal cannot be reached. A bounded retry only varies the relevant strength.
    """
    band = "exempt" if exempt else prior.choose("strengths", _rng(seed, slot))
    floor = dict(zip(("regular", "strong"), prior.raw["signal_floors"][key])).get(
        band, 0.0
    )
    # Fixed absolute floors would force extreme slopes for rare treatment
    # or events. Express the tail floor relative to the rarer category.
    floor *= floor_scale
    best = previous = None
    for attempt in range(prior.raw["max_attempts"]):
        values, payload = draw(attempt, band)
        signal = float((abs(values.mean()) if constant else values.std()) / unit)
        if best is None or signal > best[0]:
            best = signal, payload
        if signal >= floor:
            break
        # The same deterministic score at the same cap cannot improve.
        if key == "propensity" and payload[1] >= prior.raw["assignment_strength"][1]:
            break
        if (
            key in ("binary_baseline", "rmst_baseline")
            and attempt
            and np.array_equal(previous, values)
        ):
            break
        previous = values
    value, payload = best
    info = {
        "band": band,
        "floor": floor,
        "value": value,
        "attempts": attempt + 1,
        "missed": value < floor,
        "metric": "absolute_mean" if constant else "sd",
    }
    if floor_scale != 1.0:
        info["floor_scale"] = floor_scale
    return payload, info


def _gain(attempt, band):
    if band == "weak":
        return 0.25
    return 1.0 + 0.5 * attempt


def collider_parents(seed, n):
    return _rng(seed, 67).standard_normal((2, n))


def reserved_count(prior, seed):
    """Propose support before drawing the effect family, even on constant controls."""
    cfg = prior.raw.get("coverage")
    if not cfg:
        return 0
    u = _rng(seed, 80).random()
    for k, name in enumerate(("separate_main", "separate_pair", "separate_triple"), 1):
        u -= cfg[name]
        if u < 0:
            return k
    return 0


def draw_mechanism(
    prior,
    seed,
    x,
    *,
    effect=None,
    table_width=None,
    n_ctx=None,
    mask=None,
    clinical_inputs=None,
):
    """Shared structural equations. The support pool is independent of extra distractors."""
    n_ctx = len(x) if n_ctx is None else int(n_ctx)
    if not 1 <= n_ctx <= len(x):
        raise ValueError("n_ctx must fit the sampled cohort")
    z = _inputs(x)
    eligible = np.flatnonzero(z.std(0) > 1e-7)
    width = x.shape[1] if table_width is None else table_width
    needle_eligible = width >= prior.raw.get("needle_min_width", 20)
    sparse_rng = _rng(seed, 32)
    needle = needle_eligible and sparse_rng.random() < prior.raw.get(
        "needle_probability", 0.0
    )
    clinical = prior.raw.get("clinical", {})
    dense = (
        not needle
        and len(eligible) >= 15
        and _rng(seed, 61).random() < clinical.get("dense", 0)
    )
    if needle:
        count = min(len(eligible), int(sparse_rng.integers(1, 3)))
        eligible = sparse_rng.choice(eligible, size=count, replace=False)
    design = _rng(seed, 10)
    randomized = design.random() < prior.raw["randomized_probability"]
    randomized_draw = randomized
    prevalence = design.uniform(*prior.raw["propensity_range"])
    target, rate_band, floor_scale = _tail_target(prior, seed, "propensity", n_ctx)
    if target is not None:
        prevalence = target
    strength = design.uniform(*prior.raw["assignment_strength"])
    kind = prior.choose("effects", _rng(seed, 11)) if effect is None else effect
    if kind not in _WEIGHTS["effects"]:
        raise ValueError(f"unknown treatment structure {kind}")
    # A degenerate record table still has a well-defined randomized, intercept-only study.
    requested = kind
    if not len(eligible):
        randomized = True
        if kind in ("varying", "reversal"):
            kind = "constant"
    flat = _rng(seed, 28).random() < prior.raw["flat_baseline_probability"]
    coverage = prior.raw.get("coverage", {})
    requested_count = reserved_count(prior, seed)
    reserved = []
    parents = eligible
    # Keep the sparse, dense and forced measurement designs intact. Reserve
    # columns first so larger supports cannot crowd out the pure interaction.
    flexible = not (needle or dense or clinical_inputs)
    if flexible and requested_count and len(eligible) > requested_count:
        order = _rng(seed, 81).permutation(eligible)
        reserved, parents = order[:requested_count], order[requested_count:]
    y_idx = [] if flat else _support(parents, [], prior, _rng(seed, 12))
    t_idx = _support(parents, y_idx, prior, _rng(seed, 13)) if not randomized else []
    shared_adjustment = (
        flexible
        and not randomized
        and not flat
        and (mask is None or not np.any(mask))
        and _rng(seed, 82).random() < coverage.get("shared_adjustment", 0)
    )
    if shared_adjustment:
        # A simple adjustment set across ALL effect families. Assignment
        # and prognosis still draw their own operators, signs and strengths.
        rng = _rng(seed, 83)
        count = min(len(parents), int(rng.geometric(0.65)))
        t_idx = y_idx = rng.choice(parents, count, replace=False)
    e_idx = (
        _support(eligible, np.union1d(y_idx, t_idx).astype(int), prior, _rng(seed, 14))
        if kind in ("varying", "reversal")
        else []
    )
    if needle and len(eligible):
        # Let a single parent act on just one equation. Preserve the sampled
        # modifier law and never add assignment effects in randomized studies.
        a, b = int(eligible[0]), int(eligible[-1])
        y_idx = [] if flat or sparse_rng.random() < 0.25 else [a]
        t_idx = (
            []
            if randomized or sparse_rng.random() < 0.2
            else [b if sparse_rng.random() < 0.5 else a]
        )
        if len(e_idx):
            e_idx = [b]
        elif not len(t_idx) and not len(y_idx):
            if not randomized:
                t_idx = [a]
            elif not flat:
                y_idx = [a]
    if dense and not randomized and not flat:
        count = _rng(seed, 62).integers(15, len(eligible) + 1)
        y_idx = t_idx = _rng(seed, 63).choice(eligible, count, replace=False)
    interaction = _rng(seed, 64).random() < clinical.get("epistasis", 0)
    if interaction and not needle and len(e_idx) and len(eligible) >= 2:
        e_idx = _rng(seed, 65).choice(eligible, min(3, len(eligible)), replace=False)
    if len(reserved) and len(e_idx):
        e_idx = reserved
    if clinical_inputs and not needle:
        # Preserve deliberate randomization and flat prognoses. Where possible
        # force severity -> utilization <- access, with access affecting T.
        inputs = clinical_inputs

        def include(idx, *names):
            added = [
                inputs[name]
                for name in names
                if name in inputs and inputs[name] in eligible
            ]
            return np.union1d(idx, added).astype(int)

        if not randomized:
            t_idx = include(t_idx, "access")
            if flat:
                t_idx = include(t_idx, "unknown")
        if not flat:
            y_idx = include(y_idx, "severity", "unknown", "unknown_parent")
    prognostic, y_ops, dy = _function(z, y_idx, prior, _rng(seed, 15))
    assignment, t_ops, dt = _function(z, t_idx, prior, _rng(seed, 16))
    modifier, e_ops, de = _function(
        z,
        e_idx,
        prior,
        _rng(seed, 17),
        interaction=interaction,
        joint=len(reserved) >= 2,
    )
    # These latent causes are never passed to the network. A shared cause
    # induces residual confounding. Separate causes can meet at a measured collider.
    hidden = _rng(seed, 66)
    unmeasured = (
        not shared_adjustment
        and not randomized
        and not flat
        and hidden.random() < clinical.get("unmeasured", 0)
    )
    collider = (
        table_width is not None
        and table_width > x.shape[1]
        and not shared_adjustment
        and not randomized
        and not flat
        and hidden.random() < clinical.get("collider", 0)
    )
    if unmeasured:
        parent = hidden.standard_normal(len(x))
        assignment += hidden.uniform(0.35, 1.0) * parent
        prognostic += hidden.choice([-1, 1]) * hidden.uniform(0.35, 1.0) * parent
    if collider:
        left, right = collider_parents(seed, len(x))
        assignment += 0.8 * left
        prognostic += 0.8 * right
    missing_effect = False
    if mask is not None and hidden.random() < clinical.get("mask_effect", 0):
        for score, columns in ((assignment, t_idx), (prognostic, y_idx)):
            available = [j for j in columns if 0 < mask[:, j].mean() < 1]
            if available:
                missing_effect = True
                score += (
                    hidden.choice([-1, 1])
                    * hidden.uniform(0.2, 0.7)
                    * _unit(mask[:, hidden.choice(available)])
                )
    # Smoothly bound log risks before sampling the survival law.
    if unmeasured or collider or missing_effect:
        prognostic = 3 * np.tanh(prognostic / 3)
        assignment = 3 * np.tanh(assignment / 3)

    # Sparse studies can drop the final treatment parent. Keep the initial
    # policy action separate from the assignment that the cohort experiences.
    randomized = randomized or (not len(t_idx) and not unmeasured and not collider)

    def assign(attempt, band):
        gain = min(strength * _gain(attempt, band), prior.raw["assignment_strength"][1])
        prob = _mean_logistic(assignment * gain, prevalence, n_ctx)
        return prob, (prob, gain)

    (propensity, strength), prop_info = _calibrate(
        prior,
        seed,
        19,
        "propensity",
        assign,
        exempt=randomized,
        floor_scale=floor_scale,
    )
    t = (_rng(seed, 18).random(len(x)) < propensity).astype(np.float32)
    flags = np.zeros((3, x.shape[1]), dtype=bool)
    for flag, idx in zip(flags, (t_idx, y_idx, e_idx)):
        flag[idx] = True
    a, b, c = flags
    roles = np.select([a & c, c, a & b, b, a], [5, 4, 3, 2, 1], 0).astype(np.int64)
    meta = {
        "n_ctx": n_ctx,
        "family": "unified",
        "source": "unified",
        "macro": None,
        "library_sha256": prior.sha256,
        "mechanism_seed": int(seed),
        "randomized": bool(randomized),
        "target_prevalence": float(prevalence),
        "assignment_signal": prop_info,
        "assignment_strength": 0.0 if randomized else float(strength),
        "effect_structure": kind,
        "requested_structure": requested,
        "randomized_draw": bool(randomized_draw),
        "needle_eligible": bool(needle_eligible),
        "needle": bool(needle),
        "eligible_columns": len(eligible),
        "structural_columns": int((roles > 0).sum()),
        "operators": {"t": t_ops, "y": y_ops, "tau": e_ops},
        "support": {
            key: np.flatnonzero(mask).tolist()
            for key, mask in zip(("t", "y", "tau"), flags)
        },
        "structural_constant": not len(e_idx),
        "flat_baseline": not len(y_idx) and not unmeasured and not collider,
        "permutation_sensitivity": {"t": dt, "y": dy, "tau": de},
        "unmeasured": bool(unmeasured),
        "collider_parents": bool(collider),
        "mask_effect": missing_effect,
        "dense": bool(dense and not randomized and not flat),
        "n_active": int((roles >= 2).sum()),
        "n_conf": int((roles == 3).sum()),
        "n_mod": int((roles == 4).sum()),
        "n_dual": int((roles == 5).sum()),
    }
    if coverage:
        meta.update(
            proposed_reservation=requested_count,
            reserved_modifiers=len(reserved) if len(e_idx) else 0,
            shared_adjustment=bool(shared_adjustment),
            quantile_crossing=bool(
                kind == "reversal"
                and _rng(seed, 84).random() < coverage["quantile_crossing"]
            ),
        )
    if "rate_tails" in prior.raw:
        meta["propensity_band"] = rate_band
    return Mechanism(int(seed), prior, prognostic, modifier, t, propensity, roles, meta)


def _effect(m, attempt, band, magnitude):
    kind = m.meta["effect_structure"]
    if kind == "zero":
        return 0.0, np.zeros_like(m.baseline)
    rng = _rng(m.seed, 40 + attempt)
    sign = _rng(m.seed, 39).choice([-1.0, 1.0])
    low, high = magnitude
    gain = _gain(attempt, band)
    amplitude = min(high, rng.uniform(low, high) * gain)
    if kind == "reversal":
        # Put the zero of the link contrast strictly inside the realized support.
        cut = rng.uniform(0.3, 0.7) * np.ptp(m.modifier) + m.modifier.min()
        if m.meta.get("quantile_crossing"):
            # Split between actual levels, including binary and tied scores.
            # Use one fixed cut across amplitude retries.
            cut = _knot(m.modifier, _rng(m.seed, 85))
        return 0.0, sign * amplitude * (m.modifier - cut)
    if kind == "varying":
        # Use a positive multiplicative response. An unconstrained additive
        # deviation would turn most heterogeneous studies into reversals.
        steepness = rng.uniform(0.4, 3.0) * min(2.0, gain)
        weight = 2.0 * expit(steepness * (m.modifier - rng.uniform(-0.6, 0.6)))
        return 0.0, sign * amplitude * weight
    return sign * amplitude, np.zeros_like(m.baseline)


def _binary(m, p0, scale, attempt, band):
    """Use the same feasible amplitude for either sign on the chosen link."""
    base, delta = _effect(m, attempt, band, m.prior.raw["binary_magnitude"])
    constant = m.meta["structural_constant"]
    info = {
        "requested_mean_rd": float(base) if constant else None,
        "effect_multiplier": 1.0,
    }
    if m.meta["effect_structure"] == "zero":
        return p0.copy(), info
    # Both signs must fit, including where a reversal has its largest excursion.
    eps = 1e-7
    room = np.minimum(p0 - eps, 1 - eps - p0)
    if scale in ("rd", "rr"):
        # On the relative risk scale, RR = 1 + delta. The common multiplier
        # retains the original effect support, including exact zero crossings.
        change = base + delta
        if scale == "rr":
            change = p0 * (base / p0.mean() if constant else 2 * delta)
        factor = min(1.0, float(np.min(room / np.maximum(abs(change), 1e-20))))
        p1 = p0 + factor * change
    elif scale == "odds":
        eta = _logit(p0)
        bound = _logit(1.0 - eps) - abs(eta)
        if constant:
            extent = bound.min()
            capacity = min(
                abs((expit(eta + sign * extent) - p0).mean()) for sign in [-1.0, 1.0]
            )
            factor = min(1.0, capacity / max(abs(base), 1e-20))
            p1 = binary_arms(p0, 0.0, base * factor, scale)
        else:
            factor = min(1.0, float(np.min(bound / np.maximum(abs(5 * delta), 1e-20))))
            p1 = expit(eta + 5 * factor * delta)
    else:
        raise ValueError("unknown binary scale")
    info["effect_multiplier"] = float(factor)
    return p1, info


def render(m, outcome_type, *, binary_scale=None, censor_score=None):
    """Generate potential means and factual labels directly from structural scores."""
    meta = dict(
        m.meta, outcome_type=outcome_type, is_null_hte=m.meta["structural_constant"]
    )
    prior, n = m.prior, len(m.t)
    rng, noise = _rng(m.seed, 20), _rng(m.seed, 21)
    out = {"t": m.t, "true_propensity": m.propensity.astype(np.float32), "meta": meta}
    unit = 1.0
    risk_target, floor_scale = None, 1.0
    if outcome_type == "binary":
        scale = binary_scale or prior.choose("binary_scales", _rng(m.seed, 22))
        meta.update(treatment_scale=scale, scale="probability")
        intercept, slope = rng.uniform(-2.3, 2.3), rng.uniform(0.2, 1.35)
        # A random risk range leaves headroom for either treatment direction.
        # Draw it independently of effect size, link and modifier support.
        risk_target, rate_band, floor_scale = _tail_target(
            prior, m.seed, "binary_baseline", meta["n_ctx"]
        )
        if "rate_tails" in prior.raw:
            meta.update(
                binary_baseline_band=rate_band, target_baseline_risk=risk_target
            )
        low, high = prior.raw["binary_margin"]
        if risk_target is not None:
            # Leave room on both sides of the target for patient variation.
            high = min(high, 0.5 * min(risk_target, 1.0 - risk_target))
            low = min(low, high)
        margin = max(1e-6, rng.uniform(low, high))
        meta["risk_margin"] = float(margin)
    elif outcome_type == "continuous":
        unit = np.exp(rng.uniform(-1.6, 2.8))
        intercept, slope = rng.uniform(-4.0, 4.0), rng.uniform(0.25, 1.75)
        meta.update(
            treatment_scale="difference", scale="native", noise_unit=float(unit)
        )
    elif outcome_type == "rmst":
        params = rmst.draw_parameters(
            _rng(m.seed, 23),
            pattern=prior.choose("rmst_patterns", _rng(m.seed, 24)),
            censoring=prior.choose("censoring", _rng(m.seed, 25)),
        )
        params.pop("homogeneous_log_hr")
        h = params["horizon_days"]
        slope = rng.uniform(0.2, 1.05)
        params["effect_structure"] = {"zero": "zero", "constant": "homogeneous"}.get(
            meta["effect_structure"], "heterogeneous"
        )
        meta.update(
            horizon_days=h,
            rmst=params,
            scale="fraction_of_horizon",
            treatment_scale="log_hazard",
        )
    else:
        raise ValueError(
            "unified prior supports binary, continuous and direct RMST outcomes"
        )

    def control(attempt, band):
        gain = _gain(attempt, band)
        eta = min(1.45, slope * gain) * m.baseline
        if outcome_type == "binary":
            span = 1.0 - 2.0 * margin
            if risk_target is None:
                p0 = margin + span * expit(intercept + eta)
            else:
                # Refit the intercept after each slope retry, using only X.
                p0 = margin + span * _mean_logistic(
                    eta, (risk_target - margin) / span, meta["n_ctx"]
                )
        elif outcome_type == "continuous":
            p0 = (intercept + slope * gain * m.baseline) * unit
        else:
            p0 = rmst.arm_mean(eta, 0.0, params) / h
        return p0, (p0, eta)

    baseline_scale = floor_scale
    if risk_target is not None:
        # A balanced two-level score with bounded slope cannot span the
        # whole rare-class mean. Budget only 75% of the remaining distance
        # to the risk margin. Keep the weak/regular/strong ordering intact.
        available = min(risk_target, 1.0 - risk_target) - margin
        strong = prior.raw["signal_floors"]["binary_baseline"][1]
        baseline_scale = min(floor_scale, 0.75 * available / max(strong, 1e-12))

    (p0, eta), baseline_info = _calibrate(
        prior,
        m.seed,
        26,
        outcome_type + "_baseline",
        control,
        unit=unit,
        exempt=meta["flat_baseline"],
        floor_scale=baseline_scale,
    )

    def contrast(attempt, band):
        if outcome_type == "binary":
            p1, payload = _binary(m, p0, scale, attempt, band)
        elif outcome_type == "continuous":
            base, delta = _effect(m, attempt, band, prior.raw["continuous_magnitude"])
            p1 = p0 + unit * (base + delta)
            payload = None
        else:
            base, delta = _effect(m, attempt, band, prior.raw["log_hazard_magnitude"])
            effect = base + delta
            # Keep both event rates inside the numerical limits of the RMST engine.
            mult = max(abs(params["early"]), abs(params["late"]), 1.0)
            room = np.maximum(5.99 - abs(eta), 0.0) / mult
            effect *= min(1.0, float(np.min(room / np.maximum(abs(effect), 1e-12))))
            p1 = rmst.arm_mean(eta, effect, params) / h
            payload = effect
        return p1 - p0, (p1, payload)

    (p1, payload), effect_info = _calibrate(
        prior,
        m.seed,
        27,
        outcome_type + "_effect",
        contrast,
        unit=unit,
        constant=meta["structural_constant"],
        exempt=meta["effect_structure"] == "zero",
        floor_scale=floor_scale,
    )
    meta["signals"] = {
        "propensity": meta.pop("assignment_signal"),
        "baseline": baseline_info,
        "effect": effect_info,
    }
    if outcome_type == "binary":
        meta.update(payload)
        y = noise.random(n) < np.where(m.t, p1, p0)
    elif outcome_type == "continuous":
        law = str(rng.choice(["gaussian", "skew", "student"]))
        if law == "student":
            error = noise.standard_t(4, n) / np.sqrt(2.0)
        elif law == "skew":
            error = noise.exponential(size=n) - 1.0
        else:
            error = noise.normal(size=n)
        het = rng.uniform(-0.5, 0.5) if rng.random() < 0.5 else 0.0
        y = np.where(m.t, p1, p0) + unit * np.exp(het * m.baseline) * error
        meta.update(noise=law, heteroskedastic=bool(het))
    else:
        effect = payload
        if params["effect_structure"] == "homogeneous":
            params["homogeneous_log_hr"] = float(effect[0])
        follow, event = rmst.sample_followup(
            eta, effect, m.t, params, noise, censor_score=censor_score
        )
        y = rmst.followup_fraction(follow, event, h)
        out.update(event=event.astype(np.float32), time=y.astype(np.float32))
        meta.update(
            source_is_null_hte=meta["structural_constant"],
            is_null_hte=bool(np.std(p1 - p0) <= 1e-7),
            ite_sd_days=float(np.std(p1 - p0) * h),
            event_rate_realized=float(event.mean()),
        )
    diff = p1 - p0
    meta.update(
        is_structural_constant=meta["structural_constant"],
        is_constant_cate=bool(diff.std() <= 1e-7),
        is_null_hte=bool(diff.std() <= 1e-7),
        mean_effect=float(diff.mean()),
        effect_sd=float(diff.std()),
        sign_change=bool(diff.min() < -1e-7 and diff.max() > 1e-7),
    )
    out.update(
        y=y.astype(np.float32),
        true_y0=p0.astype(np.float32),
        true_y1=p1.astype(np.float32),
        true_ite=diff.astype(np.float32),
    )
    return out


def record_study(
    prior,
    records,
    rng,
    *,
    n_ctx=None,
    defer=False,
    endpoint="binary",
    censor_score=None,
    latent=None,
):
    """Bind scores to documented columns. Preserve the draw until the endpoint is chosen."""
    names = sorted(records)
    if not names:
        raise ValueError("a record study needs at least one documented column")
    seed = int(rng.integers(0, 2**63))
    x = np.column_stack([records[k] for k in names])
    # Missing measurements represent latent variation. Sample within
    # severity strata when available, without using treatment or outcome.
    mask = ~np.isfinite(x)
    donor = _rng(seed, 72)
    for j in np.flatnonzero(mask.any(0)):
        obs = np.flatnonzero(~mask[:, j])
        miss = np.flatnonzero(mask[:, j])
        if not len(obs):
            x[:, j] = 0.0
        elif latent is None:
            x[miss, j] = donor.choice(x[obs, j], size=len(miss))
        else:
            rank = obs[np.argsort(latent[obs])]
            pos = np.searchsorted(latent[rank], latent[miss])
            delta = donor.integers(
                -max(1, len(rank) // 8), max(2, len(rank) // 8 + 1), len(miss)
            )
            x[miss, j] = x[rank[np.clip(pos + delta, 0, len(rank) - 1)], j]
    m = draw_mechanism(prior, seed, x, n_ctx=n_ctx, mask=mask)
    refs = {key: [names[j] for j in cols] for key, cols in m.meta["support"].items()}
    reads = sorted(set().union(*refs.values()))
    digest = hashlib.sha256(
        json.dumps([prior.sha256, seed, names, refs], sort_keys=True).encode()
    ).hexdigest()
    result = {
        "true_prop": m.propensity.astype(np.float32),
        "t": m.t,
        "_unified": m,
        # Keep the observed driver for later endpoint conversion on records
        # without a materialized numeric X. Explicit visible feeds take priority.
        "_censor_score": rmst.observed_censor_score(x, mask, m.roles),
        "is_null_hte": m.meta["structural_constant"],
        "program_kind": "unified",
        "program_label": prior.name,
        "program_sha256": digest,
        "bound_program_sha256": digest,
        "program_tag": prior.name,
        "program_columns": reads,
        "library_attempts": 1,
        "role_names": refs,
    }

    return result if defer else render_record(result, endpoint, censor_score)


def render_record(result, endpoint, censor_score=None):
    if censor_score is None:
        censor_score = result.get("_censor_score")
    episode = render(result["_unified"], endpoint, censor_score=censor_score)
    return {
        **result,
        "p0": episode["true_y0"],
        "p1": episode["true_y1"],
        "y": episode["y"],
        "event": episode.get("event"),
        "outcome_type": endpoint,
        **{
            k: episode["meta"][k]
            for k in ("rmst", "horizon_days", "ite_sd_days", "is_null_hte")
            if k in episode["meta"]
        },
    }
