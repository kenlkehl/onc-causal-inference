"""Check all prospective prescription corrections before producing paired summaries."""

import json

import numpy as np
import pandas as pd

from . import metrics
from . import prescription_studies as trial

KEYS = ["view", "policy", "ot"]
PRIMARY = ("pair", "triple")
OUTPUT = ("avg", "cate", "within", "arm", "cal")


def collected(a):
    data, details, support = [], [], []
    for i, site in enumerate(trial.base.DEVELOP):
        u, _ = trial.base.patients(trial.prior.prior(trial.earlier(a)), i)
        old = trial.load_earlier(a, i)
        for idx in trial.base.cases(i):
            cases, ref, meta = trial.references(a, u, idx, old[idx])
            record = json.loads(trial.path(a, idx).read_text())
            block = trial.checked(record, meta, cases, ref, old[idx])
            for view, estimates in block.items():
                for ot, case in cases.items():
                    tags = {
                        "site": site,
                        "repeat": idx[1],
                        "law": idx[2],
                        "policy": idx[3],
                        "view": view,
                        "ot": ot,
                        "censor": case.description["censor"],
                    }
                    support.append({**tags, "used": int(ot in estimates)})
                    if ot in estimates:
                        row = estimates[ot]
                        details.append({**tags, **row["info"]})
                        for m, v in row["scores"].items():
                            data.append({**tags, "method": m, **v})
    inventory = pd.DataFrame(support)
    if (
        len(inventory) != 1728
        or inventory.duplicated(["site", "repeat", "law", *KEYS]).any()
    ):
        raise ValueError("missing or duplicate comparisons")
    return pd.DataFrame(data), pd.DataFrame(details), inventory


def pairs(d, *, n=4000):
    """Within each site, repeat all columns of the paired mechanism draw together."""
    rng = np.random.default_rng(600914)
    sites = len(trial.base.DEVELOP)
    repeats = trial.base.design.REPEATS
    weights = rng.multinomial(
        repeats, np.full(repeats, 1 / repeats), size=(n, sites)
    ).reshape(n, -1)
    rows = []
    d = d.assign(arms=(d.cmse + d.tmse) * 0.5, calibration=(d.ccalsq + d.tcalsq) * 0.5)
    names = ["dave", "dmse", "dcmse", "arms", "calibration"]
    for group, block in d.groupby(KEYS):
        tag = dict(zip(KEYS, group, strict=True))
        unit = 1.0 if tag["ot"] == "continuous" else 100.0
        table = block.groupby(["site", "repeat", "method"])[names].sum()
        counts = block.groupby(["site", "repeat", "method"]).size().unstack()
        if (
            len(counts) != sites * repeats
            or counts.isna().any().any()
            or not (counts.nunique(axis=1) == 1).all()
            or set(counts) != set(trial.algo.METHODS)
        ):
            raise ValueError("unequal pairing or missing studies")
        size = counts["reference"].to_numpy()
        draws = weights @ size

        def aggregate(
            name, table=table, weights=weights, unit=unit, size=size, draws=draws
        ):
            value = table.xs(name, level="method").to_numpy()
            return unit * np.sqrt(value.sum(0) / size.sum()), unit * np.sqrt(
                (weights @ value) / draws[:, None]
            )

        summaries = {k: aggregate(k) for k in trial.algo.METHODS}
        for method in trial.algo.METHODS[1:]:
            for ref in (
                ("reference", "linear", "folds", "shared")
                if method == "calibrated"
                else ("reference",)
            ):
                point = summaries[method][0] - summaries[ref][0]
                qlo, qhi = np.quantile(
                    summaries[method][1] - summaries[ref][1], [0.025, 0.975], axis=0
                )
                for j, key in enumerate(OUTPUT):
                    rows.append(
                        {
                            **tag,
                            "metric": key,
                            "method": method,
                            "base": ref,
                            "difference": point[j],
                            "lo": qlo[j],
                            "hi": qhi[j],
                        }
                    )
    return pd.DataFrame(rows)


def report(a):
    if not a.frozen:
        raise ValueError("supply the protocol")
    trial.protocol(a)
    studies, decisions, support = collected(a)
    focused = studies.loc[studies.law.isin(PRIMARY)]
    scoring = [*KEYS, "method"]
    out = {
        "support": support.groupby(KEYS)
        .used.agg(planned="size", used="sum")
        .reset_index(),
        "overall": metrics.summary(studies, scoring),
        "focus": metrics.summary(focused, scoring),
        "law": metrics.summary(studies, [*scoring, "law"]),
        "censor": metrics.summary(
            studies.loc[studies.ot == "rmst"], [*scoring, "censor"]
        ),
        "paired": pairs(focused),
        "decisions": decisions.groupby([*KEYS, "law"])
        .agg(
            planned=("active", "size"),
            activated=("active", "sum"),
            order=("order", "mean"),
            slope=("slope", "mean"),
            linear_slope=("linear_slope", "mean"),
        )
        .reset_index(),
    }
    path = a.out / "summary"
    path.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.to_csv(path / (k + ".csv"), index=False)
        print(k, len(v))


if __name__ == "__main__":
    p = trial.prior.parser()
    p.description = __doc__
    report(p.parse_args())
