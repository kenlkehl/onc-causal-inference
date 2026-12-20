"""Score conditional calibration with complete and partially observed histories."""

import json

import numpy as np
import pandas as pd

from . import linkage_heterogeneity as study
from . import linked_conditions as sim
from . import metrics, product_population

KEYS = ["kind", "policy", "mask"]
BASE = "augmented"
MEASURES = ["within", "avg", "cate", "arm", "cal", "gap"]


def collect(a):
    world = product_population.load(a.views / "inputs/generation.npz")
    stats = []
    details = []
    for i in range(study.START, study.START + study.DRAWS):
        for shape in study.SHAPES:
            ref = {
                k: study.describe(sim.draw(world, i, shape, k)) for k in sim.POLICIES
            }
            path = study.prior.path(a.out, i, shape)
            results = study.validate(
                json.loads(path.read_text()), a.frozen, i, shape, ref
            )
            for policy, pair in results.items():
                for mask, rows in pair["variants"].items():
                    tags = {
                        "trial": i,
                        "ot": "binary",
                        "kind": "sign" if shape in sim.BASE else "other",
                        "policy": policy,
                        "law": shape,
                        "effect": pair["data"]["effect"],
                        "mask": mask,
                    }
                    value = {}
                    for name, w in zip(
                        ("midpoint", "effect"), rows["weights"], strict=True
                    ):
                        for m, v in zip(
                            ("notes", "moments", "adjusted"), w, strict=True
                        ):
                            value[name + "_" + m] = v
                        value[name + "_flat"] = 1.0 - sum(w)
                    details.append({**tags, **value})
                    for method, stat in rows["scores"].items():
                        stats.append({**tags, "method": method, **stat})
    return pd.DataFrame(stats), pd.DataFrame(details)


def combined(data, extra):
    names = [*KEYS, *extra, "method"]
    main = metrics.summary(data, names)
    more = data.groupby(names)[["gap", "sparse", "regular"]].mean()
    return main.merge(
        (100.0 * np.sqrt(more)).reset_index(), on=names, validate="one_to_one"
    )


def paired(data, n=3000):
    data = data.assign(
        arms=0.5 * (data.cmse + data.tmse), calibrated=0.5 * (data.ccalsq + data.tcalsq)
    )
    fields = ["dcmse", "dave", "dmse", "arms", "calibrated", "gap"]
    rows = []
    rng = np.random.default_rng(189343)
    for key, g in data.groupby(KEYS):
        tags = dict(zip(KEYS, key, strict=True))
        by_unit = g.groupby(["effect", "trial", "method"])[fields].mean().unstack()
        if len(by_unit) != study.DRAWS or by_unit.isna().any().any():
            raise ValueError("need complete comparisons")
        repeats = []
        for group in sim.EFFECTS:
            event = by_unit.loc[group]
            idx = np.flatnonzero(by_unit.index.get_level_values(0) == group)
            repeats.append(rng.choice(idx, size=(n, len(event))))
        draws = np.column_stack(repeats)

        def summary(method, table=by_unit, indices=draws):
            z = table.xs(method, level="method", axis=1)[fields].to_numpy()
            return np.sqrt(z.mean(0)) * 100.0, np.sqrt(z[indices].mean(1)) * 100.0

        scores = {k: summary(k) for k in study.alg.METHODS}
        for method, control in [
            *((k, BASE) for k in ("moments", "adjusted", "transfer", "blend", "two")),
            ("blend", "two"),
        ]:
            mean = scores[method][0] - scores[control][0]
            lo, hi = np.quantile(
                scores[method][1] - scores[control][1], [0.025, 0.975], axis=0
            )
            for j, metric in enumerate(MEASURES):
                rows.append(
                    {
                        **tags,
                        "method": method,
                        "baseline": control,
                        "metric": metric,
                        "change": mean[j],
                        "lo": lo[j],
                        "hi": hi[j],
                    }
                )
    return pd.DataFrame(rows)


def report(a):
    if not a.frozen:
        raise ValueError("provide the protocol")
    study.freeze(a)
    data, details = collect(a)
    out = {
        "overall": combined(data, []),
        "effects": combined(data, ["effect"]),
        "law": combined(data, ["law"]),
        "paired": paired(data),
        "weights": details.groupby([*KEYS, "effect"])
        .mean(numeric_only=True)
        .drop(columns="trial")
        .reset_index(),
    }
    d = a.out / "summary"
    d.mkdir(parents=True, exist_ok=True)
    for name, frame in out.items():
        frame.to_csv(d / (name + ".csv"), index=False)
        print(name, len(frame))


if __name__ == "__main__":
    p = study.prior.parser()
    p.description = __doc__
    report(p.parse_args())
