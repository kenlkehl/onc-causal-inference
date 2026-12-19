"""Score how learning indirect measurements affects both treatment arms.

Response laws, hidden states and targets are restricted to the simulator
and scorer. Each study sees only the features derived from note text.
The score for the reworded query uses exactly the same underlying patients.
"""

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.network import channel_weights, combine, load
from oci.estimator_lab.study import ENDPOINTS, Study

from .banks import predictions, strategy
from .development import Example
from .metrics import score, summary
from .mixed_inputs import N, fingerprint
from .mixed_panel import observe
from .oblique import simulate

LAWS = ("zero", "constant", "one", "two", "three", "shared")


def risks(x, law, order, average, amp, base, prognostic):
    u, v, w, b, c, d, e, h = x[:, order].astype(float).T
    baseline = base + prognostic * (0.45 * b + 0.25 * c + 0.30 * d * e)
    signal = {
        "zero": 0.0,
        "constant": 0.0,
        "one": u,
        "two": u * v,
        "three": u * v * w,
        "shared": 0.55 * b * h + 0.45 * u * d * e,
    }[law]
    effect = (average if law != "zero" else 0.0) + amp * signal
    return baseline[:, None] + np.asarray(effect)[..., None] * np.array([-0.5, 0.5])


def cases(i, sample, ot, law, obs):
    j = LAWS.index(law)
    rng = np.random.default_rng([790810, i, j])
    order = rng.permutation(sample.hidden.shape[1])
    average = rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.09)
    amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.065, 0.235)
    location = rng.uniform(0.22, 0.78)
    room = min(location, 1.0 - location) - (0.5 * (abs(amp) + abs(average)))
    variation = rng.uniform(0.4, 0.95) * min(room, 0.22)
    params = law, order, average, amp, location, variation
    p = risks(sample.hidden[:N], *params)
    target = risks(sample.estimate[N:], *params)
    u, _, _, b, c, d, e, _ = sample.estimate[:N, order].T
    prevalence = rng.uniform(0.22, 0.78)
    severity = rng.uniform(0.45, 0.92)
    propensity = prevalence + obs * severity * min(prevalence, 1.0 - prevalence) * (
        0.45 * b + 0.2 * c + 0.2 * d * e + 0.15 * u
    )
    a = rng.binomial(1, np.broadcast_to(propensity, (N,)))
    rand = np.random.default_rng([140907, i, j, ENDPOINTS.index(ot)])
    y, means, unit, event, horizon = observe(ot, rand, a, p, target)
    return a, y, means, unit, event, horizon


def features(source, whole, keys):
    h = source["default"]
    exact = source["phrases"]
    rows = source["rows"]
    q = (len(h) - N) // 2
    if (
        q != 512
        or bool(source["whole"]) != whole
        or (whole and not np.array_equal(rows[N : N + q], rows[N + q :]))
    ):
        raise ValueError("misaligned reports")
    usual, changed = slice(N, N + q), slice(N + q, None)
    for name, design in (
        ("default", h),
        ("reports", np.column_stack([h, exact])),
        ("factors", exact),
    ):
        parts = {"usual": design[usual], "changed": design[changed]}
        if name != "default":
            for key in keys:
                soft = source[key]
                if whole:
                    # Transfer can change familiar reports too. Fit the
                    # outcome model on the identical context in every version.
                    np.testing.assert_allclose(soft[:N], exact[:N], atol=1.0e-7, rtol=1.0e-6)
                    for kind, part in (("usual", usual), ("changed", changed)):
                        parts[key + "_" + kind] = (
                            soft[part]
                            if name == "factors"
                            else np.column_stack([h[part], soft[part]])
                        )
                    continue
                np.testing.assert_allclose(soft[: N + q], exact[: N + q], atol=1.0e-7, rtol=1.0e-6)
                parts[key] = (
                    soft[changed]
                    if name == "factors"
                    else np.column_stack([h[changed], soft[changed]])
                )
        yield name, design[:N], np.vstack(list(parts.values())), list(parts)


def studies(i, source, whole, keys):
    record = simulate(i, N)
    representations = list(features(source, whole, keys))
    for law in LAWS:
        for obs in (1,) if whole else (0, 1):
            for ot in ENDPOINTS:
                a, y, truth, unit, event, horizon = cases(i, record, ot, law, obs)
                for name, x, q, labels in representations:
                    s = Study(x, a, y, q, ot, event, horizon)
                    info = {
                        "block": i,
                        "view": name,
                        "law": law,
                        "obs": obs,
                        "ot": ot,
                        "n": N,
                        "p": s.x.shape[1],
                    }
                    yield Example(s, np.tile(truth, (len(labels), 1)), unit, info), labels


def run(a):
    names, method, digest = strategy(True)
    weights = load(a.model) if a.model else None
    if weights and (str(weights["digest"]) != digest or tuple(weights["names"]) != names):
        raise ValueError("different model")
    model_id = fingerprint(a.reader)
    folder = "report_whole" if a.whole else "report_plain"
    keys = [] if a.whole else ["small", "large"]
    if a.neighbors:
        if not a.whole or len(set(a.neighbors)) != len(a.neighbors):
            raise ValueError(
                "specify distinct embedding sizes and full charts for document transfer"
            )
        keys = [size + suffix for size in a.neighbors for suffix in ("_solo", "_docs")]
    out = []
    start = time.monotonic()
    for i in a.indices:
        root = a.cache / folder / str(i)
        root.mkdir(exist_ok=True, parents=True)
        with np.load(a.root / folder / f"input_{i}.npz") as src:
            if str(src["digest"]) != model_id:
                raise ValueError("different reader")
            data = {k: src[k] for k in src.files}
        for size in a.neighbors:
            path = a.language / ("values8" if size == "large" else "values") / f"{i}.npz"
            with np.load(path) as f:
                np.testing.assert_allclose(f["exact"], data["phrases"], atol=1.0e-7, rtol=1.0e-6)
                data[size + "_solo"] = f["b32_t0.55_s0"]
                data[size + "_docs"] = f["b32_t0.55_s4"]
        for j, (ex, labels) in enumerate(studies(i, data, a.whole, keys)):
            bank = predictions(ex, root, 84, digest, method)
            if weights is not None:
                pred = combine(ex.study, bank, channel_weights(bank.features, weights))
                for name, x, t, q in zip(
                    labels,
                    np.split(pred, len(labels)),
                    np.split(ex.target, len(labels)),
                    np.split(ex.study.query, len(labels)),
                    strict=True,
                ):
                    out.append(
                        dict(
                            **ex.labels,
                            wording=name,
                            ok=all(bank.support),
                            **score(x, replace(ex, study=replace(ex.study, query=q), target=t)),
                        )
                    )
            if (j + 1) % 18 == 0:
                print(i, j + 1, round(time.monotonic() - start, 1), flush=True)
    if weights is None:
        return
    a.out.mkdir(exist_ok=False, parents=True)
    df = pd.DataFrame(out)
    df.to_csv(a.out / "cases.csv", index=False)
    for name, columns in [
        ("overall", []),
        ("assignment", ["obs"]),
        ("effects", ["law"]),
        ("detail", ["obs", "law"]),
        ("paired", ["block"]),
    ]:
        summary(df, keys=["ot", "view", "wording", *columns]).to_csv(
            a.out / (name + ".csv"), index=False
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--whole", action="store_true")
    p.add_argument("--root", type=Path, default=Path("lab"))
    p.add_argument("--cache", type=Path, default=Path("lab/banks2"))
    p.add_argument("--neighbors", nargs="+", choices=["small", "large"], default=[])
    p.add_argument("--language", type=Path, default=Path("lab/narrative_language"))
    p.add_argument("--model", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (args.model is None) != (args.out is None):
        p.error("specify both model and output or neither")
    run(args)
