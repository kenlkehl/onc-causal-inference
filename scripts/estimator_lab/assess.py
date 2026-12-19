"""Analyze a frozen, paired comparison from aggregate case scores only.

Before computing comparisons we require the planned label grid, observation
fingerprints and all fitted methods. A failed or unsupported case must be
reported. Differences have sign proposed minus reference. Resample entire
populations since patient, outcome and representation draws are shared.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import chart_check, confirm, external, metrics
from .history import CHECK

METHODS = {
    "study": ("selected", "unrestricted", "common", "unadjusted", "conservative", "orthogonal"),
    "previous": ("initial",),
    "transformer": ("transformer",),
    "classical": ("separate", "ridge_r", "sparse_constant", "sparse_soft"),
}
OUTCOMES = ("binary", "continuous", "rmst")
PAIR = ["block", "law", "obs", "ot"]
ID = [*PAIR, "view"]
FIELDS = tuple(
    p + s for p in "ctd" for s in ("mse", "bias", "pvar", "var", "cov", "calsq", "cmse", "ave")
)
COMPARISONS = (
    ("text", "table"),
    ("text", "neural"),
    ("table+text", "table"),
    ("table+text", "text"),
    ("short", "text"),
    ("table+short", "table+text"),
    ("semantic", "text"),
    ("table+semantic", "table+text"),
    ("table+text", "recorded"),
    ("vocabulary", "text"),
    ("indirect", "text"),
    ("adapted", "indirect"),
    ("adapted", "vocabulary"),
)
COLS = ["dmse", "dave", "cmse", "tmse", "ccalsq", "tcalsq", "dcmse", "dvar", "dpvar", "dbias"]


def expected(family, program, i):
    if family == "chart":
        views = confirm.VIEWS if program == "study" else confirm.CLINICAL
        return set(itertools.product([i], chart_check.CASES, (0, 1), OUTCOMES, views))
    return set(
        itertools.product(
            [i], external.LAW, [int(external.setup(i)[3])], OUTCOMES, ("typed", "encoded")
        )
    )


def key(row):
    return tuple(row[k] for k in ID)


def validate(stats):
    if set(stats) != set(FIELDS) or not all(np.isfinite(v) for v in stats.values()):
        raise ValueError("incomplete or non-finite score")
    for prefix in "ctd":

        def f(k, prefix=prefix):
            return stats[prefix + k]

        if min(f(k) for k in ("mse", "pvar", "var", "calsq", "ave", "cmse")) < 0:
            raise ValueError("negative moments")
        scale = 1.0e-9 * max(1.0, f("var"), f("pvar"), f("mse"))
        if (
            abs(f("bias") ** 2 - f("ave")) > scale
            or abs(f("mse") - f("cmse") - f("ave")) > scale
            or abs(f("var") + f("pvar") - 2 * f("cov") - f("cmse")) > scale
            or f("calsq") > f("mse") + scale
            or f("calsq") < f("ave") - scale
        ):
            raise ValueError("inconsistent error decomposition")
    if abs(stats["tbias"] - stats["cbias"] - stats["dbias"]) > 1.0e-8:
        raise ValueError("inconsistent arm errors")


def load(root, family, code, *, alternative=True):
    events = []
    rows = []
    hashes = {}
    for program in confirm.PROGRAMS:
        folder = root / family / program
        blocks = confirm.expected_blocks(family, program)
        planned = [folder / f"block_{j}.jsonl" for j in blocks]
        if set(folder.glob("block_*.jsonl")) != set(planned) or any(folder.glob("*.partial")):
            raise ValueError(f"wrong block set for {family} {program}")
        for i, path in zip(blocks, planned, strict=True):
            todo = expected(family, program, i)
            for line in path.read_text().splitlines():
                r = json.loads(line)
                info = r["labels"]
                id_ = key(info)
                if r["experiment"] != code or id_ not in todo:
                    raise ValueError("wrong plan or duplicate case")
                todo.remove(id_)
                if family == "external":
                    n, p, kind, obs, poor = external.setup(i)
                    if (info["n"], info["p"], info["kind"], info["obs"], info["distort"]) != (
                        n,
                        p,
                        kind,
                        int(obs),
                        int(poor),
                    ):
                        raise ValueError("wrong settings")
                elif info["cohort"] != CHECK[i] or info["n"] != chart_check.N:
                    raise ValueError("wrong patients")
                if hashes.setdefault(id_, r["sha"]) != r["sha"]:
                    raise ValueError("different input or scoring target across methods")
                methods = METHODS[program]
                if not alternative and program == "study":
                    methods = tuple(k for k in methods if k != "unrestricted")
                if r["scored"]:
                    if set(r["scores"]) != set(methods):
                        raise ValueError("missing method")
                elif info["ot"] != "rmst" or r["scores"] or program not in {"study", "previous"}:
                    raise ValueError("unexpected omission")
                metadata = {
                    **info,
                    "program": program,
                    "family": family,
                    "sha": r["sha"],
                    "scored": int(r["scored"]),
                    "convergence": int(r["warnings"].get("ConvergenceWarning", 0) > 0),
                    "warnings": sum(r["warnings"].values()),
                    "seconds": r["seconds"],
                }
                events.append({**metadata, "categories": json.dumps(r["warnings"], sort_keys=True)})
                for method, s in r["scores"].items():
                    validate(s)
                    rows.append({**metadata, "method": method, **s})
            if todo:
                raise ValueError("incomplete block")
    result = pd.DataFrame(rows)
    # Every representation of an experiment must have identical target moments.
    for k in ("cvar", "tvar", "dvar"):
        span = result.groupby(PAIR)[k].agg(["min", "max"])
        np.testing.assert_allclose(span["min"], span["max"], atol=1.0e-10, rtol=1.0e-9)
    if result.duplicated([*ID, "method"]).any():
        raise ValueError("duplicated estimates")
    return result, pd.DataFrame(events)


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan, dtype=float), where=y > 1.0e-12)


def statistics(x, y, scale):
    # Matrix rows are either population-resampled or observed sets of studies.
    proposed, reference = np.sqrt(x[:, :4]), np.sqrt(y[:, :4])
    ratios = ratio(proposed, reference)
    out = {"index": np.prod(ratios, axis=1) ** 0.25}
    for i, k in enumerate(("cate", "ate", "control", "treated")):
        out[k + "_ratio"] = ratios[:, i]
        out[k + "_delta"] = scale * (proposed[:, i] - reference[:, i])
    out["arm_delta"] = scale * (np.sqrt(x[:, 2:4].mean(1)) - np.sqrt(y[:, 2:4].mean(1)))
    out["cal_delta"] = scale * (np.sqrt(x[:, 4:6].mean(1)) - np.sqrt(y[:, 4:6].mean(1)))
    out["gain_delta"] = 100 * (ratio(y[:, 6], y[:, 7]) - ratio(x[:, 6], x[:, 7]))
    out["predicted_sd_delta"] = scale * (np.sqrt(x[:, 8]) - np.sqrt(y[:, 8]))
    out["bias_delta"] = scale * (x[:, 9] - y[:, 9])
    return out


def paired(left, right, draws=4000, seed=93203, *, views=False):
    cols = PAIR if views else ID
    if left.empty or right.empty:
        raise ValueError("empty comparator")
    if set(left.ot) != set(right.ot) or len(set(left.ot)) != 1:
        raise ValueError("incompatible endpoints")
    x = left.set_index(cols)
    y = right.set_index(cols)
    if not x.index.is_unique or not y.index.is_unique:
        raise ValueError("duplicated paired estimates")
    idx = x.index.intersection(y.index)
    x, y = x.loc[idx], y.loc[idx]
    if not len(idx):
        raise ValueError("no paired data")
    if not views and not np.array_equal(x.sha, y.sha):
        raise ValueError("unmatched patients")
    np.testing.assert_allclose(x.dvar, y.dvar, rtol=1.0e-9, atol=1.0e-12)
    scale = 1.0 if left.ot.iloc[0] == "continuous" else 100.0
    n = x.groupby(level=0).size().to_numpy()
    l = x[COLS].groupby(level=0).sum().to_numpy()
    r = y[COLS].groupby(level=0).sum().to_numpy()
    count = np.random.default_rng(seed).multinomial(
        len(n), np.full(len(n), 1.0 / len(n)), size=draws
    )
    weights = np.vstack([np.ones(len(n)), count])
    weights /= weights @ n[:, None]
    result = {"pairs": len(x), "populations": len(n)}
    for k, u in statistics(weights @ l, weights @ r, scale).items():
        result[k] = u[0]
        valid = u[1:][np.isfinite(u[1:])]
        if draws and len(valid) >= draws * 0.95 and len(n) > 1:
            result[k + "_lo"], result[k + "_hi"] = np.quantile(valid, [0.025, 0.975])
    return result


def compare(f, family, draws):
    result = []
    for (ot, view), b in f.groupby(["ot", "view"]):
        chosen = b[b.method == "selected"]
        for name, c in b.groupby("method"):
            if name == "selected":
                continue
            result.append(
                {
                    "family": family,
                    "ot": ot,
                    "view": view,
                    "method": "selected",
                    "against": name,
                    "reference_view": view,
                    **paired(chosen, c, draws),
                }
            )
    for ot, b in f[f.method == "selected"].groupby("ot"):
        for u, v in COMPARISONS if family == "chart" else (("encoded", "typed"),):
            val = paired(b[b.view == u], b[b.view == v], draws, views=True)
            result.append(
                {
                    "family": family,
                    "ot": ot,
                    "view": u,
                    "method": "selected",
                    "against": "selected",
                    "reference_view": v,
                    **val,
                }
            )
    return pd.DataFrame(result)


def analyze(a):
    frozen = json.loads((a.input / "manifest.json").read_text())
    code = confirm.describe(frozen)
    if a.frozen != code:
        raise ValueError("different study design")
    a.out.mkdir(exist_ok=True, parents=True)
    for family in a.families:
        f, events = load(a.input, family, code, alternative=bool(frozen["alternative"]))
        print(
            family,
            code,
            len(f),
            "scores,",
            int((1 - events.scored).sum()),
            "unsupported,",
            int(events.convergence.sum()),
            "cases with convergence warnings",
            flush=True,
        )

        def write(df, suffix, family=family):
            df.to_csv(
                a.out / (family + "_" + suffix + ".csv"),
                index=False,
                float_format="%.12g",
                lineterminator="\n",
            )

        write(events, "programs")
        write(f, "scores")
        keys = ["ot", "view", "method"]
        write(metrics.summary(f, keys), "all")
        write(compare(f, family, a.draws), "paired")
        not_warned = f[~f.sha.isin(events[events.convergence > 0].sha)]
        if len(not_warned) != len(f):
            write(metrics.summary(not_warned, keys), "without_warnings")
            write(compare(not_warned, family, a.draws), "pairs_without_warnings")
        selection = f[f.method == "selected"]
        extra = ["n", "kind", "distort", "kind+distort"] if family == "external" else ["cohort"]
        for group in ["obs", "law", "law+obs", *extra]:
            write(metrics.summary(selection, [*keys, *group.split("+")]), group.replace("+", "_"))
        write(
            metrics.summary(f[f.law.isin(["null", "constant"])], [*keys, "law"]), "false_variation"
        )
        write(metrics.summary(f[~f.law.isin(["null", "constant"])], keys), "variable")
        write(metrics.summary(f, [*keys, "block"]), "population")
        common = f[f.sha.isin(f[f.method == "transformer"].sha) & f.sha.isin(selection.sha)]
        shared = common.groupby("sha").method.transform("nunique") == f.method.nunique()
        if not shared.any():
            raise ValueError("no complete comparisons")
        write(metrics.summary(common[shared], keys), "all_methods_paired")
    (a.out / "experiment.txt").write_text(code + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument(
        "--families", nargs="+", default=["external", "chart"], choices=["external", "chart"]
    )
    p.add_argument("--draws", type=int, default=4000)
    analyze(p.parse_args())
