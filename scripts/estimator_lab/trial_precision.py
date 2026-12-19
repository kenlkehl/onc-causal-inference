"""How well can one compare frozen predictions with a randomized test sample?

Only this simulation driver sees the data-generating mechanism. The estimator
in randomized_audit needs two sets of predictions, the allocation probabilities,
and one factual response and treatment indicator per test subject.
"""

import argparse
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from oci.estimator_lab.study import ENDPOINTS
from oci.representation_lab import randomized_audit as audit

from . import extra_panel, transport_records, update_transfer
from . import space_transfer as space
from . import transport_eval as base
from . import transport_trial as trial
from .confirm_models import digest
from .extra_panel import checksum
from .transport_replay import HISTORICAL

SPACE = "75df36ea692f0b88f8c1fb6e99df2e64b60640d640a6507a6de080c7f9f354ab"
REPLICATES = 256
PAIRS = ("hybrid-means", "updated-hybrid", "blend-hybrid")


def conditional(law, n, offset, seed, ot, obs, repeats):
    """Independent test outcomes with matching arm means and complete follow-up.

    Replay the original distribution parameters only. Draw new assignments
    and responses on independent random streams, using the assigned arm.
    """
    code = trial.LAWS.index(law.labels["law"])
    kind = ENDPOINTS.index(ot)
    gen = np.random.default_rng([1305901, seed, code, kind])
    rng = np.random.default_rng([1244530, seed, code, kind])
    base_rate = law.means[n + offset :]
    m = obs.target[offset:]
    unit = obs.unit
    a = rng.integers(0, 2, size=(repeats, len(m)))
    idx = (np.arange(len(m)), a)
    if ot == "binary":
        expected = base_rate
        y = (rng.random(a.shape) < m[idx]).astype(float)
        var = m * (1 - m)
    elif ot == "continuous":
        assert unit == float(np.exp(gen.uniform(-2, 4)))
        expected = gen.uniform(-80, 80) + unit * gen.uniform(2.0, 6.0) * (
            base_rate - 0.5
        )
        df = int(gen.integers(4, 11))
        sd = unit * (0.6 + 0.8 * base_rate)
        y = m[idx] + sd[idx] * rng.standard_t(df, a.shape) * np.sqrt((df - 2) / df)
        var = sd**2
    elif ot == "rmst":
        assert unit == float(gen.choice([365, 730, 1095, 1460, 1825]))
        expected = base_rate * unit
        kappa = gen.uniform(0.2, 0.8, 2)
        conc = gen.uniform(5.0, 24.0, 2)
        long = base_rate * kappa
        short = (base_rate - long) / (1.0 - long)
        var = unit**2 * (
            long
            + (1.0 - long) * (short**2 + short * (1.0 - short) / (1.0 + conc))
            - base_rate**2
        )
        y = (
            np.minimum(1.0, trial.survival(base_rate[idx], kappa[a], conc[a], rng))
            * unit
        )
    else:
        raise ValueError("unknown outcome")
    np.testing.assert_allclose(expected, m, atol=1e-10)
    return a, y, var


def batch(design, a, y):
    """Many independent randomized audits with one common frozen contrast."""
    n = len(design.known)
    values = np.broadcast_to(design.known.mean(0), (len(a), len(audit.NAMES))).copy()
    for j in range(2):
        score = (a == j) * (y - design.anchor[:, j]) / design.probabilities[:, j]
        values += score @ design.coefficient[:, :, j] / n
    check = design.evaluate(a[0], y[0])
    np.testing.assert_allclose(values[0], [check[k][0] for k in audit.NAMES], atol=1e-9)
    return values


def moments(design, truth, var):
    """Exact conditional mean and SD, and the RMS conservative uncertainty estimate."""
    err = truth - design.anchor
    w = design.coefficient
    d = np.einsum("ijk,ik->ij", w, err)
    q = np.einsum("ijk,ik->ij", w**2, (var + err**2) / design.probabilities)
    n = len(err)
    spread = (q - d**2).sum(0)
    if np.any(spread < -1e-6 * q.sum(0)):
        raise ValueError("variance computation")
    return (
        (design.known + d).mean(0),
        np.sqrt(np.maximum(0, spread)) / n,
        np.sqrt(q.sum(0)) / n,
    )


def check_loss(design, u, v, truth, mean):
    # With the default midpoint adjustment this also catches sign or scaling
    # mistakes for the clinical estimands before reporting a single study.
    def losses(p):
        c, t = (p - truth).T
        return np.r_[
            (c**2).mean(),
            (t**2).mean(),
            ((t - c) ** 2).mean(),
            (t - c).mean() ** 2,
            (t - c).var(),
        ]

    if len(u) != len(design.known):
        raise ValueError("wrong predictions")
    np.testing.assert_allclose(losses(v) - losses(u), mean[:5], atol=1e-7, rtol=1e-8)


def audit_case(pred, obs, offset, data):
    """All groupings use the same hybrid reference and all pairs use the same draws."""
    a, y, var = data
    m = obs.target[offset:]
    if any(z.shape != m.shape for z in pred.values()):
        raise ValueError("incomplete external sample")
    scale = (1.0 if obs.labels["ot"] == "continuous" else 100.0) / obs.unit
    for pair in PAIRS:
        u, v = (pred[k] for k in pair.split("-"))
        design = audit.fixed(u, v, 0.5, grouping=pred["hybrid"])
        estimates = batch(design, a, y)
        mean, sd, proxy = moments(design, m, var)
        check_loss(design, u, v, m, mean)
        for j, name in enumerate(audit.NAMES):
            exact, se = mean[j], sd[j]
            active = abs(exact) * scale**2 > 1e-12 and se > 0
            ok = (
                float((np.sign(exact) == np.sign(estimates[:, j])).mean())
                if active
                else np.nan
            )
            yield {
                "pair": pair,
                "measure": name,
                "n": len(m),
                "gain": exact * scale**2,
                "trial_sd": se * scale**2,
                "proxy": proxy[j] * scale**2,
                "mc_sd": estimates[:, j].std(ddof=1) * scale**2,
                "mc_bias": (estimates[:, j].mean() - exact) * scale**2,
                "signal": abs(exact) / se if active else np.nan,
                "same_sign": ok,
            }


def read_fits(a, key, offset, simple, obs):
    updates = update_transfer.target(SimpleNamespace(out=a.updates), key)
    record = update_transfer.validate(updates, space.BASE_LOCK, key)
    with np.load(updates.with_suffix(".npz"), allow_pickle=False) as src:
        baseline = src["reference"][offset:].astype(float)
        corrected = src["combined"][offset:].astype(float)
    path = update_transfer.target(SimpleNamespace(out=a.groups), key)
    curved = space.read(path, key, SPACE)["curved"][offset:]
    for name, fit in [("reference", baseline), ("combined", corrected)]:
        (row,) = [
            r
            for r in record["results"]
            if r["method"] == name and r["origin"] == "external"
        ]
        err = (fit - obs.target[offset:]) / obs.unit
        effect = err[:, 1] - err[:, 0]
        np.testing.assert_allclose(
            [
                np.mean(err[:, 0] ** 2),
                np.mean(err[:, 1] ** 2),
                np.mean(effect**2),
                effect.mean() ** 2,
            ],
            [row[k] for k in ["cmse", "tmse", "dmse", "dave"]],
            atol=2e-7,
            rtol=1e-5,
        )
    return {
        "hybrid": baseline,
        "means": simple,
        "updated": corrected,
        "blend": (baseline + curved) * 0.5,
    }


def sample(a, i, rep, s, x):
    seed = 6 * rep + i
    archive = base.validated(
        json.loads((a.home / f"block_{i}_{rep}.json").read_text()), HISTORICAL, i, rep
    )
    for case in archive["cases"]:
        law = case["design"]["law"]
        policy, ot = case["sample"]["assignment"], case["sample"]["ot"]
        source = trial.make(x, s.n, seed, law)
        obs = trial.observe(source, s.n, seed, ot, policy == "selected")
        if checksum(case["design"]) != checksum(source.labels) or checksum(
            case["sample"]
        ) != checksum(obs.labels):
            raise ValueError("simulation changed")
        # Study means use only factual context. This dummy matrix preserves row counts.
        study = base.factual(np.zeros((len(x), 1)), s.n, obs, ot)
        simple = extra_panel.means(study)[s.internal :].astype(float)
        data = conditional(source, s.n, s.internal, seed, ot, obs, REPLICATES)
        for view in space.SOURCES:
            key = (i, rep, view, law, policy, ot)
            pred = read_fits(a, key, s.internal, simple, obs)
            for stats in audit_case(pred, obs, s.internal, data):
                yield dict(
                    population=i,
                    rep=rep,
                    view=view,
                    law=law,
                    assignment=policy,
                    ot=ot,
                    **stats,
                )


def report(rows, folder, protocol):
    import pandas as pd

    full = pd.DataFrame(rows)
    fields = ["population", "rep", "view", "law", "assignment", "ot", "pair", "measure"]
    expected = set(
        product(
            range(6),
            range(2),
            space.SOURCES,
            trial.LAWS,
            space.ASGN,
            ENDPOINTS,
            PAIRS,
            audit.NAMES,
        )
    )
    if (
        len(full) != len(expected)
        or set(full[fields].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("incomplete or duplicated study contrast")
    full["nonnull"] = full.law.isin(trial.LAWS[2:])
    full["mc_ratio"] = full.mc_sd / full.trial_sd.replace(0, np.nan)
    full["proxy_ratio"] = full.proxy / full.trial_sd.replace(0, np.nan)
    full["clear"] = (full.signal >= 1.96).where(full.signal.notna()).astype(float)
    folder.mkdir(parents=True, exist_ok=True)
    extra_panel.put(folder / "protocol.json", protocol)
    full.to_csv(folder / "trials.csv.gz", index=False)
    for file, columns in [
        ("overall", []),
        ("variation", ["nonnull"]),
        ("policy", ["assignment"]),
        ("mechanisms", ["law"]),
        ("location", ["population"]),
    ]:
        keys = ["view", "ot", "pair", "measure", *columns]
        grouped = full.groupby(keys)
        grouped.agg(
            cases=("n", "size"),
            active=("signal", "count"),
            gain=("gain", "mean"),
            median_abs_gain=("gain", lambda x: np.median(np.abs(x))),
            median_sd=("trial_sd", "median"),
            median_signal=("signal", "median"),
            mc_noise=("mc_ratio", "median"),
            proxy_ratio=("proxy_ratio", "median"),
            agreement=("same_sign", "mean"),
            clear=("clear", "mean"),
        ).to_csv(folder / (file + ".csv"))


def run(a):
    people = transport_records.populations(a.root)
    spec, _ = space.spec(a, people)
    if checksum(spec) != SPACE:
        raise ValueError("input protocol changed")
    protocol = {
        "source": SPACE,
        "original": space.BASE_LOCK,
        "repeats": REPLICATES,
        "pairs": PAIRS,
        "measures": audit.NAMES,
        "code": {p.name: digest(p) for p in (Path(__file__), Path(audit.__file__))},
    }
    x = np.load(a.root / "train" / "documented.fp64.npy", mmap_mode="r")
    rows = []
    for r in range(2):
        for i, s in enumerate(people):
            rows.extend(sample(a, i, r, s, x[s.rows, :70]))
            print(i, r, len(rows), flush=True)
    report(rows, a.report, protocol)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--root", type=Path, default=Path("lab/rich_arrays"))
    p.add_argument("--home", type=Path, default=Path("lab/transport"))
    p.add_argument("--models", type=Path, default=Path("research_models"))
    p.add_argument("--updates", type=Path, default=Path("lab/reader_work/updates"))
    p.add_argument("--groups", type=Path, default=Path("lab/reader_work/groups"))
    p.set_defaults(device="cuda")
    run(p.parse_args())
