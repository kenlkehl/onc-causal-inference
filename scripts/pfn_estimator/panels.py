"""Fixed development, independent replication and structural falsification cases.

No case identity, oracle, modifier, seed or regime hint is passed to a model.
"""

import numpy as np

from oci.tabular_pfn.unified_challenge import clinical_studies
from scripts.evaluate_pfn_v5_pilot import controls, panels
from scripts.pfn_v5_pilot import make_episode

EXPECTED = {"development": 660, "fresh": 912, "structural": 216}


def structural(seed, n=2048, p=500):
    """Factor a single pair into an instrument, prognosis, confounder or modifier.

    Event rates switch at .4 of the RMST horizon. The binary risks and
    continuous means have additive effects. Assignment uses pretreatment X.
    """
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, (n + 128, p), dtype=np.int8)
    x[n:, :3] = np.indices((2, 2, 2)).reshape(3, -1).T.repeat(16, axis=0)
    a, b, c = (2 * x[:, :3].astype(float) - 1).T
    q = b * c
    order = rng.permutation(p)
    u, v, w = rng.random((3, n))
    noise = rng.standard_normal(n)
    sign = (-1.0) ** seed
    noisy = x.astype(np.float32)
    noisy[:, 3:6] = 0.8 * noisy[:, :3] + 0.25 * rng.normal(size=(len(x), 3))
    noisy[:, 6:] = rng.standard_t(4, size=noisy[:, 6:].shape)
    noisy[rng.random(noisy.shape) < 0.2] = np.nan
    for law in (
        "prognostic",
        "confounder",
        "instrument",
        "shared",
        "main_obs",
        "proxy_null",
    ):
        # Main-effect controls exercise the treatment-selection artifact on
        # the product of a prognostic covariate and a simple main modifier.
        propensity = {
            "prognostic": 0.5 + 0 * a,
            "confounder": 0.5 + 0.30 * q,
            "instrument": 0.5 + 0.30 * q,
            "shared": 0.5 + 0.20 * a,
            "main_obs": 0.5 + 0.30 * a,
            "proxy_null": 0.5 + 0.20 * a,
        }[law]
        t = u < propensity[:n]
        prognosis = law in ("prognostic", "confounder", "shared", "proxy_null")
        risk = 0.7 * a + float(prognosis) * q
        z = sign * (q if law == "shared" else b if law == "main_obs" else 0.0 * b)
        values = (noisy if law == "proxy_null" else x)[:, order]
        for ot in ("binary", "continuous", "rmst"):
            event = None
            if ot == "binary":
                base = 0.43 + 0.135 * risk
                effect = 0.12 * z
                y = v < (base[:n] + t * effect[:n])
            elif ot == "continuous":
                base = 0.7 * risk
                effect = 0.60 * z
                y = base[:n] + t * effect[:n] + noise
            else:
                early = np.exp(0.55 * risk)
                late = np.exp(0.28 * risk - 0.25)
                early1 = early * np.exp(-0.82 * z)
                late1 = late * np.exp(0.21 * z)
                base = restricted_mean(early, late)
                effect = restricted_mean(early1, late1) - base
                first = np.where(t, early1[:n], early[:n])
                last = np.where(t, late1[:n], late[:n])
                e = -np.log(v)
                time = np.where(
                    e <= 0.4 * first, e / first, 0.4 + (e - 0.4 * first) / last
                )
                cutoff = np.minimum(1.0, -np.log(w) / np.where(t, 0.30, 1.50))
                event = time <= cutoff
                y = np.minimum(time, cutoff)
            yield (
                {
                    "panel": "structural",
                    "seed": seed,
                    "law": law,
                    "obs": int(law != "prognostic"),
                    "ot": ot,
                },
                (values, t, y, event, base[n:], effect[n:], 1.0),
            )


def restricted_mean(first, last):
    """Integral of survival under two hazards over a normalized horizon of one."""
    return (
        -np.expm1(-0.4 * first) / first
        + np.exp(-0.4 * first) * (-np.expm1(-0.6 * last)) / last
    )


def new_panels(prior):
    # Codes are disjoint from calibration, all training sequences, and the
    # earlier pilot. Each seed is a new population, not an independent row.
    for j in range(12):
        yield from controls(641310 + j)
        yield from structural(976532 + j)
        for k in range(10):
            seed = 29278120 + j * 10 + k
            n = 1280
            ep = make_episode(prior, seed, n)
            meta = ep["meta"]
            yield (
                {
                    "panel": "v5",
                    "seed": seed,
                    "ot": meta["outcome_type"],
                    "law": meta["effect_structure"],
                    "obs": int(not meta["randomized"]),
                    "hidden": meta["unmeasured"],
                },
                (
                    ep["X"],
                    ep["t"][:n],
                    ep["y"][:n],
                    ep["event"][:n] if meta["outcome_type"] == "rmst" else None,
                    ep["true_y0"][n:],
                    ep["true_ite"][n:],
                    meta.get("noise_unit", 1.0),
                ),
            )
    for j in range(24):
        n = 1280
        seed = 745240 + j
        for obs in [0, 1]:
            for s in clinical_studies(
                seed,
                n,
                128,
                randomized=not obs,
                sign=(-1.0) ** j,
                widths=(32 if j % 4 in (0, 3) else 500,),
            ):
                yield (
                    {
                        "panel": "clinical",
                        "seed": seed,
                        "ot": s["endpoint"],
                        "law": s["law"],
                        "obs": obs,
                        "form": s["modifier_form"],
                        "link": s["binary_link"],
                    },
                    (
                        s["X"],
                        s["t"][:n],
                        s["y"][:n],
                        s["event"][:n] if s["event"] is not None else None,
                        s["true_y0"][n:],
                        s["true_ite"][n:],
                        1.0,
                    ),
                )


def evaluation_cases(prior):
    for meta, data in panels(prior, 12):
        yield dict(meta, split="development"), data
    for meta, data in new_panels(prior):
        split = "structural" if meta["panel"] == "structural" else "fresh"
        yield dict(meta, split=split), data
