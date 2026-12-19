"""Effect sizes in binary randomized studies with unnamed, noisy observations.

Several treatment laws use common patients, assignments and outcome uniforms.
Only a single factual response per context record goes into each fit.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from oci.estimator_lab.posterior import Observations, predict
from oci.estimator_lab.study import Study

from .hints import features, histories
from .metrics import calibration
from .weak_search import fit

SCALES = (0.0, 0.01, 0.025, 0.05, 0.10)
SHAPES = ("one", "two", "three", "multiple")
EXPERIMENTS = 36
REPEATS = 6


def draw_laws(k, n, rng):
    # All selection takes place at the generator before forming the context.
    ix = rng.permutation(k)
    # Use different variables in each order. No product repeats a sign.
    # Orthogonality in the latent population fixes the size of each law.
    terms = [ix[:1], ix[1:3], ix[3:6]]
    w = rng.normal(size=3)
    w /= np.linalg.norm(w)
    mix = np.vstack([np.diag(np.sign(w)), w])
    base = rng.uniform(0.25, 0.75)
    slope = rng.uniform(0.03, 0.11) * rng.choice([-1.0, 1.0])
    level = rng.uniform(-0.08, 0.08)

    def conditional(z):
        z = z.astype(float)
        m = base + slope * (0.6 * z[:, ix[6]] + 0.4 * z[:, ix[7]] * z[:, ix[8]])
        v = np.column_stack([np.prod(z[:, u], axis=1) for u in terms]) @ mix.T
        return m, v

    p = rng.uniform(0.30, 0.70)
    a = rng.binomial(1, p, n)
    u = rng.random(n)
    return a, u, level, conditional


def samples(records, n, seed, repeats=REPEATS):
    info, arms, responses, targets, states = [], [], [], [], []
    for r in range(repeats):
        rng = np.random.default_rng([seed, n, 112358, r])
        a, u, level, fn = draw_laws(records.truth.shape[1], n, rng)
        b, response = fn(records.truth[:n])
        m, expected = fn(records.mean[n:])
        _, state = fn(records.truth[n:])
        for j, shape in enumerate(SHAPES):
            for h in SCALES:
                if h == 0 and j:
                    continue
                effect = level + h * response[:, j]
                q = b + (a - 0.5) * effect
                tau = level + h * expected[:, j]
                truth = m[:, None] + tau[:, None] * np.array([-0.5, 0.5])
                if min(q.min(), truth.min()) < 0.0 or max(q.max(), truth.max()) > 1.0:
                    raise ArithmeticError("unbounded responses")
                info.append(
                    {"rep": r, "order": shape if h > 0 else "constant", "h": h, "level": level}
                )
                arms.append(a)
                responses.append(u < q)
                targets.append(truth)
                states.append(level + h * state[:, j])
    return info, np.column_stack(arms), np.column_stack(responses).astype(float), targets, states


def evaluate(prepared, q, a, y, *, pooled=False):
    # Estimators only use the learned posterior, assignments and factual observations.
    if pooled:
        from .sparse_pool import fit as run
    else:
        run = fit
    for method, pred in run(prepared, q, a, y).items():
        for j in range(a.shape[1]):
            yield j, method, pred[:, j, :]
    if pooled:
        return
    for j in range(min(a.shape[1], 1 + len(SHAPES) * (len(SCALES) - 1))):
        study = Study(prepared.values, a[:, j], y[:, j], q, "binary")
        out, _ = predict(study, prepared=prepared)
        yield j, "adaptive", out["adaptive"]


def study(i, n, repeats=REPEATS, q=1024, *, pooled=False):
    seed = 42900 + i if i >= 0 else 87000 - i
    rng = np.random.default_rng([seed, 1901])
    k = int(rng.integers(9, 17))
    strength = (0.34, 0.48, 0.64)[abs(i) % 3]
    ragged = (abs(i) // 3) % 2 == 1
    records = histories(
        seed, n, strength, q=q, themes=k, clues=int(rng.integers(7, 13)), ragged=ragged
    )
    _, x = next(features(records.notes, n, ["categorical"], cutoff=1.2))
    width = x.shape[1]
    if width == 0:
        x = np.zeros((len(x), 1))
    prepared = Observations.from_means(x[:n])
    info, a, y, targets, states = samples(records, n, seed, repeats)
    for j, method, out in evaluate(prepared, x[n:], a, y, pooled=pooled):
        truth = targets[j]
        tau = truth[:, 1] - truth[:, 0]
        pred = out[:, 1] - out[:, 0]
        row = dict(
            population=i,
            n=n,
            ragged=ragged,
            ot="binary",
            width=width,
            strength=strength,
            method=method,
            **info[j],
        )
        for label, est, ref in [
            ("c", out[:, 0], truth[:, 0]),
            ("t", out[:, 1], truth[:, 1]),
            ("d", pred, tau),
            ("z", pred, states[j]),
        ]:
            row.update({label + name: value for name, value in calibration(est, ref).items()})
        row["lost"] = np.mean((tau - states[j]) ** 2)
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--root", type=Path, default=Path("lab/hint_power"))
    p.add_argument("--pooled", action="store_true")
    args = p.parse_args()
    if args.pooled and args.root == Path("lab/hint_power"):
        p.error("specify a distinct --root for --pooled")
    args.root.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for i in range(args.index, EXPERIMENTS, args.parts):
        if i < 0:
            raise ValueError("negative study index")
        for n in (4096, 20000):
            path = args.root / f"{i:02}_{n}.csv"
            if path.exists():
                continue
            df = pd.DataFrame(study(i, n, pooled=args.pooled))
            if not np.isfinite(df.select_dtypes(include="number")).all().all():
                raise ArithmeticError("invalid measurement")
            df.to_csv(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").rename(path)
            print(i, n, len(df), round(time.monotonic() - start, 2), flush=True)
