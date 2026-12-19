"""Open development examples. There are no estimator imports besides the factual schema."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from oci.estimator_lab.study import ENDPOINTS, Study


@dataclass
class Example:
    study: Study
    target: np.ndarray
    unit: float
    labels: dict


def encode(raw, mix, rng, view):
    """Disjoint structured and temporal variables. No extra copy of the latent input."""

    def shuffle(x):
        return x[:, rng.permutation(x.shape[1])]

    if view == "raw":
        return shuffle(np.column_stack((raw, mix))), 0
    if view == "axis":
        return np.column_stack((shuffle(raw), shuffle(mix))), mix.shape[1]
    if view in {"dense", "noisy"}:
        d = mix.shape[1]
        u = np.linalg.qr(rng.normal(size=(d, d)))[0]
        z = mix @ u
        if view == "noisy":
            z = np.tanh(0.8 * z + 0.28 * rng.normal(size=z.shape))
            z *= np.sqrt(d) / np.maximum(1.0e-8, np.linalg.norm(z, axis=1)[:, None])
        return np.column_stack((shuffle(raw), z)), d
    raise ValueError(view)


def restricted(early, late, cut):
    return (
        -np.expm1(-early * cut) / early
        + np.exp(-cut * early) * (-np.expm1(-late * (1 - cut))) / late
    )


def panel(
    seed,
    n,
    order,
    *,
    p=40,
    kind="sign",
    law="shared",
    view="dense",
    q=384,
    censored=True,
    imbalance=False,
    measurement=False,
    ot=None,
):
    """Nulls, confounding and treatment modification through up to three factors.

    Signal directions may be mixed with unrelated dimensions. The permutation
    and measurement layer is separate from factual sampling, so changing only
    view preserves the entire study. The estimator is never passed the seed.
    """
    if p < 36 or order not in (1, 2, 3):
        raise ValueError("bad development parameters")
    rng = np.random.default_rng([810230, seed])
    noise = np.random.default_rng([810231, seed])
    m = n + q
    vals = rng.standard_normal((m, 16))
    if kind == "sign":
        vals = np.sign(vals)
    elif kind == "mixed":
        vals[:, ::2] = np.sign(vals[:, ::2])
        vals[:, 1::4] = rng.exponential(size=vals[:, 1::4].shape) - 1
    elif kind != "normal":
        raise ValueError(kind)
    obs = np.column_stack([vals[:, :4], noise.normal(size=(m, p - 36))])
    mixed = np.column_stack([vals[:, 4:], noise.normal(size=(m, 20))])
    if kind == "sign":
        obs = np.sign(obs)
    z, w, g, h = vals[:, 4:8].T
    x = vals[:, seed % 4]

    def product(a, b, c):
        return np.prod([np.clip(s, -2, 2) for s in (a, b, c)[:order]], axis=0)

    modifier = product(z, w if seed % 3 else x, g)
    adjust = product(h, vals[:, 8], x if seed % 2 else vals[:, 9])
    drift = rng.choice([-1.0, 1.0]) * (
        rng.uniform(0.3, 0.75) * vals[:, 2] + rng.uniform(0.2, 0.6) * vals[:, 11]
    )
    # Use a different active term for main adjustment and for the effect in
    # some studies. In 'shared' they have an active component in common.
    common = modifier if law == "shared" else adjust
    obs_flag = law in ("confounder", "shared", "constant", "observational")
    treat_logit = (
        rng.uniform(-0.65, 0.65)
        if not imbalance
        else rng.choice([-1.0, 1.0]) * rng.uniform(1.45, 2.45)
    )
    e = expit(
        treat_logit + (rng.uniform(0.8, 1.8) * common + 0.4 * drift if obs_flag else np.zeros(m))
    )
    t = (rng.random(n) < e[:n].clip(0.04, 0.96)).astype(float)
    prognosis = rng.uniform(0.5, 1.5) * common + drift
    prognostic_shift = rng.uniform(-1.8, 1.8)
    effect = 0.0 * modifier
    if law in ("constant", "observational", "shared", "randomized", "symmetric", "one_arm"):
        effect = effect + rng.uniform(-0.72, 0.72)
    if law in ("observational", "shared", "randomized", "symmetric", "one_arm"):
        effect = effect + rng.choice([-1.0, 1.0]) * rng.uniform(0.32, 1.5) * modifier
    if law in ("confounder", "null"):
        assert not effect.any()
    if law not in (
        "confounder",
        "null",
        "constant",
        "observational",
        "shared",
        "randomized",
        "symmetric",
        "one_arm",
    ):
        raise ValueError(law)
    placement = {"symmetric": 0.5, "one_arm": 0.0}.get(law, rng.uniform(0.0, 1.0))
    if measurement:
        mask = noise.random(obs.shape) < expit(-2.5 + 0.6 * vals[:, 1, None])
        obs[mask] = np.nan
    table, embedding = encode(obs, mixed, np.random.default_rng([3694, seed, p]), view)
    labels = {
        "seed": seed,
        "n": n,
        "p": p,
        "order": order,
        "kind": kind,
        "law": law,
        "view": view,
        "obs": int(obs_flag),
        "imbalance": int(imbalance),
        "measurement": int(measurement),
    }
    score = (np.arange(2) - placement) * effect[:, None]
    level = prognostic_shift + prognosis[:, None]
    i = np.arange(n)
    for ytype in ENDPOINTS:
        source = np.random.default_rng([29421, seed, ENDPOINTS.index(ytype)])
        if ot is not None and ytype != ot:
            continue
        ev = None
        horizon = None
        unit = 1.0
        if ytype == "binary":
            if seed % 2:
                target = expit(level + score)
            else:
                target = 0.19 + 0.62 * expit(level) + 0.18 * np.tanh(1.6 * score)
            y = source.random(n) < target[i, t.astype(int)]
        elif ytype == "continuous":
            unit = np.exp(source.uniform(-1.7, 1.7))
            target = source.uniform(-20, 20) + unit * (level + 0.58 * score)
            err = (
                source.normal(size=n) if seed % 2 else (source.standard_t(5, size=n) * np.sqrt(0.6))
            )
            y = target[i, t.astype(int)] + unit * err
        else:
            horizon = float(source.choice([180, 365, 730, 1825]))
            unit = horizon
            cut = source.uniform(0.18, 0.65)
            early = np.exp((0.62 * level - 0.9 * score).clip(-4, 4))
            late = np.exp(
                (0.58 * level + source.uniform(-1.5, 0.5) * score + source.uniform(-0.7, 0.7)).clip(
                    -4, 4
                )
            )
            target = horizon * restricted(early, late, cut)
            u = source.exponential(size=n)
            first, last = [a[i, t.astype(int)] for a in (early, late)]
            time = np.where(u <= cut * first, u / first, cut + (u - cut * first) / last)
            rate = source.uniform(0.1, 0.8, 2)[t.astype(int)] * np.exp(
                np.clip(0.3 * x[:n], -0.9, 0.9)
            )
            cutoff = np.minimum(1.0, source.exponential(size=n) / rate) if censored else np.ones(n)
            ev = time <= cutoff
            y = horizon * np.minimum(time, cutoff)
        yield Example(
            Study(table[:n], t, y, table[n:], ytype, ev, horizon, embedding),
            target[n:].copy(),
            unit,
            dict(**labels, ot=ytype),
        )


def designs(i, size="small"):
    """Cover the same views, laws and orders on shared patients."""
    if size == "small":
        n = (1280, 5000)[(i // 2) % 2]
        for order in (1, 2, 3):
            for law in ("confounder", "symmetric", "shared", "constant", "null", "observational"):
                for view in ("raw", "dense"):
                    yield {
                        "seed": 650000 + 53 * i + order,
                        "n": n,
                        "order": order,
                        "kind": ("sign", "normal", "mixed")[i % 3],
                        "law": law,
                        "view": view,
                    }
    elif size == "wide":
        for n in (2048, 5000):
            for order in (2, 3):
                for law in ("confounder", "symmetric", "null"):
                    yield {
                        "seed": 782630 + 53 * i + order,
                        "n": n,
                        "p": 500,
                        "order": order,
                        "kind": ("sign", "mixed")[i % 2],
                        "law": law,
                        "view": "raw",
                    }
    elif size == "hard":
        for order in (1, 2, 3):
            for j, law in enumerate(
                ("confounder", "constant", "randomized", "shared", "observational", "null")
            ):
                yield {
                    "seed": 672521 + 53 * i + 6 * order + j,
                    "n": (1280, 5000, 20000)[(i + order) % 3],
                    "order": order,
                    "p": (40, 64, 128)[(i + j) % 3],
                    "kind": ("mixed", "normal", "sign")[(i + j + order) % 3],
                    "law": law,
                    "view": ("noisy", "dense", "raw", "axis")[(i + j) % 4],
                    "measurement": (i + j) % 3 > 0,
                    "imbalance": bool((i + j) % 2),
                }
    else:
        raise ValueError(size)
