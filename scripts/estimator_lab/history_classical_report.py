"""Compare two treatment estimator families on the same new patients."""

import numpy as np
import pandas as pd

from . import history_classical as control
from . import metrics, reader_diagnostics
from .development import Example

GROUP = ["cohort", "law", "size", "repeat"]
SUMMARY = ["ot", "reader", "method"]
CONTRAST = ["cate", "avg", "within", "cerr", "terr", "ccal", "tcal"]
STATS = ["dmse", "dave", "dcmse", "cmse", "tmse", "ccalsq", "tcalsq"]


def forecast_names(first, spec, plan, reader, outcome):
    """Match the frozen archive layout even when scoring only the reference."""
    if first:
        return spec["secondary"]["methods"]
    extra = outcome == "rmst" and reader == plan["followup"]
    return ["reference", *(plan["alternates"] if extra else [])]


def matched(a):
    if not a.frozen:
        raise ValueError("the supplemental protocol is required")
    _, cfg, samples, spec, plan = control.frozen(a)
    records = []
    support = []
    primary_names = [*spec["plan"]["methods"], *control.primary.BASELINES]
    for path, source, study, inputs, stage, meta in control.studies(a, cfg, samples):
        first = stage == "first"
        expected = meta["spec"]
        observed = control.read(path, meta)
        original = control.repeat.check(
            source, expected, primary_names if first else plan["readers"]
        )
        info = expected["labels"]
        fields = {
            k: info[k] for k in ("ot", "policy", "repeat", "law", "size", "censor")
        }
        fields.update(cohort=expected["cohort"], draw=stage)
        support.append({**fields, "used": int(info["supported"])})
        for reader, result in observed.items():
            s = control.primary.observed(inputs[reader], study, info["ot"])
            ex = Example(s, study.target, study.unit, {})
            old = original["scores"][reader]
            if not first:
                old = old["reference"]
            names = forecast_names(first, spec, plan, reader, info["ot"])
            if not first and set(original["scores"][reader]) != set(names):
                raise ValueError("incomplete second-draw scores")
            forecasts = control.archive.read(
                source,
                reader,
                original["forecasts"][reader],
                control.repeat.QUERY,
                names,
            )
            hybrid = forecasts["reference"]
            reader_diagnostics.comparison(ex, hybrid, old)
            # The classically computed unadjusted means and the independent
            # scoring implementation must estimate the same outcome in each arm.
            np.testing.assert_allclose(
                result["reference"],
                control.extra_panel.means(s),
                rtol=1.0e-8,
                atol=1.0e-8,
            )
            for key, value in {"hybrid": hybrid, **result}.items():
                method = "mean" if key == "reference" else key
                records.append(
                    {
                        **fields,
                        "reader": reader,
                        "method": method,
                        **metrics.score(value, ex),
                    }
                )
    availability = pd.DataFrame(support)
    ids = ["ot", "policy", "draw", *GROUP]
    frame = pd.DataFrame(records)
    if (
        len(availability) != 960
        or availability.duplicated(ids).any()
        or frame.duplicated([*ids, "reader", "method"]).any()
        or len(frame)
        != availability.used.sum() * len(control.READERS) * (1 + len(control.NAMES))
    ):
        raise ValueError("incomplete paired evaluation")
    return frame, availability


def paired(df, *, n=4000):
    """Case-weighted error with population, law and effect size held fixed."""
    table = df.groupby(["ot", "reader", *GROUP, "method"])[STATS].sum()
    counts = df.groupby(["ot", "reader", *GROUP, "method"]).size()
    all_rows = []
    for (ot, reader), z in table.groupby(["ot", "reader"]):
        values = z.droplevel([0, 1]).unstack("method")
        sizes = counts.loc[ot, reader].unstack()
        if (
            values.isna().any().any()
            or not (sizes.nunique(axis=1) == 1).all()
            or not sizes.index.equals(values.index)
            or set(sizes) != {"hybrid", *control.classical.METHODS}
        ):
            raise ValueError("incomplete matched cases")
        rng = np.random.default_rng(188135)
        mult = np.zeros((n, len(values)))
        for ix in sizes.groupby(level=GROUP[:3], sort=False).indices.values():
            mult[:, ix] = rng.multinomial(
                len(ix), np.full(len(ix), 1.0 / len(ix)), size=n
            )
        units = 1.0 if ot == "continuous" else 100.0
        number = sizes.hybrid.to_numpy()
        totals = (mult @ number)[:, None]
        estimates = {}
        for name in sizes:
            v = values.xs(name, axis=1, level="method")[STATS].to_numpy()
            estimates[name] = (
                units * np.sqrt(v.sum(0) / number.sum()),
                units * np.sqrt(mult @ v / totals),
            )
        for name in control.classical.METHODS:
            point = estimates["hybrid"][0] - estimates[name][0]
            lower, upper = np.quantile(
                estimates["hybrid"][1] - estimates[name][1], [0.025, 0.975], axis=0
            )
            for j, metric in enumerate(CONTRAST):
                all_rows.append(
                    {
                        "ot": ot,
                        "reader": reader,
                        "other": name,
                        "metric": metric,
                        "difference": point[j],
                        "lo": lower[j],
                        "hi": upper[j],
                        "blocks": len(values),
                    }
                )
    return pd.DataFrame(all_rows)


def report(a):
    df, inventory = matched(a)
    summaries = {
        "support": inventory.groupby(["ot", "cohort", "draw"])
        .used.agg(planned="size", used="sum")
        .reset_index(),
        "paired": paired(df),
    }
    for label, fields in [
        ("overall", []),
        ("policy", ["policy"]),
        ("draw", ["draw"]),
        ("law", ["law"]),
        ("population", ["cohort"]),
    ]:
        summaries[label] = metrics.summary(df, [*SUMMARY, *fields])
    folder = a.out / "summary"
    folder.mkdir(parents=True, exist_ok=True)
    for k, v in summaries.items():
        v.to_csv(folder / (k + ".csv"), index=False)
        print(k, len(v))


if __name__ == "__main__":
    p = control.parser()
    p.description = __doc__
    report(p.parse_args())
