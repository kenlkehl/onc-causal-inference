"""Summarize paired forecasts. Compute simulation uncertainty over mechanism draws."""

import json

import numpy as np
import pandas as pd

from . import linked_conditions as sim
from . import linked_studies as study
from . import metrics


def records(a):
    for i in range(study.DRAWS):
        for law in sim.BASE + sim.OTHER:
            row = json.loads(study.path(a.out, i, law).read_text())
            study.validate(row, a.frozen, i, law)
            panels = row["panels"]
            if abs(panels["random"]["selection"]) > 1e-9:
                raise ValueError("unpaired marginal probabilities")
            for policy, data in panels.items():
                for denom, panel in data["levels"].items():
                    for method, stat in panel["scores"].items():
                        yield {
                            "draw": i,
                            "law": law,
                            "effect": data["effect"],
                            "method": method,
                            "policy": policy,
                            "ot": "binary",
                            "linked": panel["n"],
                            "denom": int(denom),
                            "family": "sign" if law in sim.BASE else "other",
                            "shift": data["selection"],
                            "base": data["mean"][0],
                            "treated_rate": data["mean"][1],
                            "terms": panel["terms"],
                            "proxy_terms": panel["proxy_terms"],
                            **panel["diagnostic"],
                            **stat,
                        }


def grouped(df, by):
    keys = ["family", "policy", "linked", *by]
    main = metrics.summary(df, [*keys, "method"])
    extra = []
    for group, rows in df.groupby([*keys, "method"]):
        den = rows["shift"] @ rows["shift"]
        extra.append(
            {
                **dict(zip([*keys, "method"], group, strict=True)),
                "ate_context": 100 * np.sqrt(rows.context.mean()),
                "mean_control": 100 * np.sqrt(rows.baseline.mean()),
                "mean_exposed": 100 * np.sqrt(rows.treated.mean()),
                "unadjusted_shift": 100 * np.sqrt(den / len(rows)),
                "slope_selection": (rows["shift"] @ rows.signed) / den
                if den > 1.0e-9
                else np.nan,
            }
        )
    out = main.merge(pd.DataFrame(extra), on=[*keys, "method"], validate="one_to_one")
    if len(out) != len(main):
        raise ValueError("different error populations")
    return out


def paired(df, n=2000):
    """All laws of one draw travel together. Hold effect counts fixed."""
    out = []
    keys = ["family", "policy", "linked"]
    df = df.assign(armss=0.5 * (df.cmse + df.tmse), calss=0.5 * (df.ccalsq + df.tcalsq))
    fields = ["context", "dave", "dmse", "dcmse", "armss", "calss"]
    comparisons = [
        ("augmented", "notes"),
        ("augmented", "measured"),
        ("half", "notes"),
        ("transfer", "augmented"),
        ("transfer", "notes"),
    ]
    for group, f in df.groupby(keys):
        subjects = f.groupby(["draw", "method"])[fields].mean().unstack("method")
        draws = subjects.index.to_numpy()
        sampler = np.random.default_rng(19773206)
        blocks = [
            np.flatnonzero(draws % len(sim.EFFECTS) == k)
            for k in range(len(sim.EFFECTS))
        ]
        indices = np.column_stack(
            [sampler.choice(b, (n, len(b)), replace=True) for b in blocks if len(b)]
        )
        for a, b in comparisons:

            def errors(method, subjects=subjects, indices=indices):
                v = subjects.xs(method, axis=1, level=1)[fields].to_numpy()
                return 100 * np.sqrt(v.mean(0)), 100 * np.sqrt(v[indices].mean(1))

            left, s1 = errors(a)
            right, s2 = errors(b)
            delta = left - right
            lo, hi = np.quantile(s1 - s2, [0.025, 0.975], axis=0)
            for j, key in enumerate(["context", "avg", "cate", "within", "arm", "cal"]):
                out.append(
                    {
                        **dict(zip(keys, group, strict=True)),
                        "estimand": key,
                        "a": a,
                        "b": b,
                        "draws": len(draws),
                        "difference": delta[j],
                        "lower": lo[j],
                        "upper": hi[j],
                    }
                )
    return pd.DataFrame(out)


def diagnostic(df):
    out = []
    f = df[df.method == "augmented"]
    keys = ["family", "policy", "linked"]
    for group, rows in f.groupby(keys):
        b = rows.mean(numeric_only=True)
        out.append(
            {
                **dict(zip(keys, group, strict=True)),
                "cases": len(rows),
                "mean_terms": b.terms,
                "mean_terms_notes": b.proxy_terms,
                "paired_residual_percent": 100 * b.var_difference / b.var_measured,
                "optimal_weight": b.covariance / b.var_notes,
                "sd_selection": 100 * np.sqrt(np.mean(rows["shift"] ** 2)),
                "min_risk": rows.base.min(),
                "max_risk": rows.base.max(),
                "min_treated": rows.treated_rate.min(),
                "max_treated": rows.treated_rate.max(),
            }
        )
    return pd.DataFrame(out)


def report(a):
    study.freeze(a)
    df = pd.DataFrame(records(a))
    dest = a.out / "summary"
    dest.mkdir(exist_ok=True)
    if (
        len(df)
        != study.DRAWS
        * len(sim.BASE + sim.OTHER)
        * len(sim.POLICIES)
        * len(study.DENOM)
        * len(study.METHODS)
        or df.duplicated(["draw", "law", "policy", "denom", "method"]).any()
    ):
        raise ValueError("incomplete arms")
    for name, data in {
        "overall": grouped(df, []),
        "law": grouped(df, ["law"]),
        "effects": grouped(df, ["effect"]),
        "paired": paired(df),
        "efficiency": diagnostic(df),
    }.items():
        data.to_csv(dest / (name + ".csv"), index=False)
        print(name, len(data))


if __name__ == "__main__":
    p = study.parser()
    args = p.parse_args()
    if not args.frozen:
        p.error("expected a frozen identifier")
    report(args)
