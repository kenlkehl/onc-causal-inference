"""Disjoint-patient power analysis. Use the population as the unit of resampling."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .hint_power import EXPERIMENTS, REPEATS, SCALES, SHAPES
from .metrics import summary


def read(root, pooled=None):
    frames = []
    for index in range(EXPERIMENTS):
        for n in (4096, 20000):
            df = pd.read_csv(root / f"{index:02}_{n}.csv")
            methods = {"constant", "hard", "soft", "adaptive"}
            if pooled is not None:
                alt = pd.read_csv(pooled / f"{index:02}_{n}.csv")
                df = pd.concat([df, alt], ignore_index=True)
                methods.update(["pool_50", "pool_90", "pool_99"])
            if not (df.n == n).all() or not (df.population == index).all():
                raise ValueError("inconsistent populations")
            if not np.isfinite(df.select_dtypes(include="number")).all().all():
                raise ValueError("missing results")
            if df.duplicated(["method", "rep", "h", "order"]).any():
                raise ValueError("duplicate results")
            expected = {(j, "constant", 0.0) for j in range(REPEATS)} | {
                (j, order, h) for j in range(REPEATS) for order in SHAPES for h in SCALES if h > 0
            }
            if set(df.method) != methods:
                raise ValueError("missing comparator")
            for method, g in df.groupby("method"):
                want = (
                    expected if method != "adaptive" else {key for key in expected if key[0] == 0}
                )
                if set(zip(g.rep, g.order, g.h, strict=True)) != want:
                    raise ValueError("incomplete set")
            for name in ("cvar", "tvar", "dvar", "zvar", "lost", "level"):
                if df.groupby(["rep", "order", "h"])[name].nunique().max() != 1:
                    raise ValueError("inconsistent targets")
            frames.append(df)
    return pd.concat(frames, ignore_index=True)


def aggregate(df, keys):
    out = summary(df, keys=keys)
    rows = []
    for k, g in df.groupby(keys):
        # Every block has the same number of replicates. Preserve all
        # variants together. Bootstrap the ratio of sums directly.
        e = g.groupby("population")[
            ["dcmse", "dvar", "zcmse", "zvar", "lost", "dmse", "dpvar"]
        ].mean()
        z = e.to_numpy()
        rng = np.random.default_rng(107400)
        counts = rng.multinomial(len(z), np.full(len(z), 1.0 / len(z)), 4000)
        means = counts @ z / len(z)
        r = dict(zip(keys, k, strict=True))
        r.update(populations=len(z), minimum_state=100.0 * np.sqrt(e.lost.mean()))

        def add(field, x, r=r):
            r[field + "_lo"], r[field + "_hi"] = np.quantile(x, [0.025, 0.975])

        if g.h.iloc[0] > 0:
            add("gain", 100.0 * (1.0 - means[:, 0] / means[:, 1]))
            add("state_gain", 100.0 * (1.0 - means[:, 2] / means[:, 3]))
            r["state_gain"] = 100.0 * (1.0 - e.zcmse.mean() / e.zvar.mean())
            r["available"] = 100.0 * e.dvar.mean() / g.h.iloc[0] ** 2
        add("cate", 100.0 * np.sqrt(means[:, 5]))
        add("pred", 100.0 * np.sqrt(means[:, 6]))
        rows.append(r)
    return out.merge(pd.DataFrame(rows), on=keys, validate="one_to_one")


def run(a):
    df = read(a.root, a.pooled)
    a.out.mkdir(exist_ok=False, parents=True)
    keys = ["n", "order", "h", "method"]
    main = df.query("method!='adaptive'")
    for name, sub, cols in (
        ("main", main, keys),
        ("clues", main.query("order=='three'"), keys + ["strength"]),
        ("paired", df.query("rep==0"), keys),
        ("populations", df, keys + ["population"]),
    ):
        result = summary(sub, keys=cols) if name == "populations" else aggregate(sub, cols)
        result.to_csv(a.out / (name + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/hint_power"))
    p.add_argument("--pooled", type=Path)
    run(p.parse_args())
