"""Check identities, summarize errors in both population arms and assess overlap."""

import json

import numpy as np
import pandas as pd

from . import assignment_cells as run
from . import clinical_check as base
from . import extra_panel

KEYS = ["view", "policy", "ot"]
PAIRED = ["pair", "triple"]


def read(a):
    prior = run.prior(a)
    rows, decisions, availability = [], [], []
    for i, site in enumerate(base.DEVELOP):
        file = run.result(a, i)
        info = run.validate(json.loads(file.read_text()), run.metadata(a, i))
        truth, _ = base.patients(prior, i)
        for v in info:
            idx = v["index"]
            path, spec, cases = base.scenario(prior, idx, truth)
            old = json.loads(path.read_text())
            base.verify(old, spec)
            if extra_panel.checksum(spec) != v["version"]:
                raise ValueError("different underlying study")
            for name, source in v["out"].items():
                tag = {
                    "site": site,
                    "repeat": idx[1],
                    "law": idx[2],
                    "policy": idx[3],
                    "view": name,
                }
                decisions.append({**tag, **source["check"]})
                for ot, case in cases.items():
                    label = {**tag, "ot": ot, "censor": case.description["censor"]}
                    use = bool(spec["draws"][ot]["supported"])
                    availability.append({**label, "used": use})
                    if use != (ot in source["arms"]):
                        raise ValueError("different support")
                    if not use:
                        continue
                    scale = 1 if ot == "continuous" else 100
                    for method, (u, w) in source["arms"][ot].items():
                        if method in ("reference", "shift"):
                            ref = old["arm"][name][ot]["fits"][method]
                            if u != ref["cbias"] or w != ref["tbias"]:
                                raise ValueError("different reference fit")
                        rows.append(
                            {
                                **label,
                                "method": method,
                                "left": u * scale,
                                "right": w * scale,
                                "change": (w - u) * scale,
                                "gap": spec["unadjusted_gap"][ot] * scale,
                            }
                        )
    check = pd.DataFrame(availability)
    if (
        len(check) != 1728
        or check.duplicated(["view", "site", "repeat", "law", "policy", "ot"]).any()
    ):
        raise ValueError("incomplete studies")
    data = pd.DataFrame(rows)
    if len(data) != check.used.sum() * len(run.METHODS):
        raise ValueError("missing estimates")
    return data, pd.DataFrame(decisions), check


def summary(data, extra):
    keys = [*KEYS, *extra, "method"]
    rows = []
    for k, g in data.groupby(keys):
        delta = g.change.to_numpy()
        gap = g.gap.to_numpy()
        rows.append(
            {
                **dict(zip(keys, k, strict=True)),
                "cases": len(g),
                "avg": np.sqrt(np.mean(delta**2)),
                "bias": delta.mean(),
                "mae": np.mean(abs(delta)),
                "control": np.sqrt(np.mean(g.left**2)),
                "treated": np.sqrt(np.mean(g.right**2)),
                "slope": gap @ delta / (gap @ gap) if gap @ gap > 1.0e-10 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def paired(data):
    """Resample whole mechanism draws within populations. Keep paired comparisons aligned."""
    rng = np.random.default_rng(90706)
    sites = len(base.DEVELOP)
    repeats = base.design.REPEATS
    mult = rng.multinomial(
        repeats, np.full(repeats, 1 / repeats), size=(4000, sites)
    ).reshape(4000, -1)
    mult = mult / mult.sum(1, keepdims=True)
    rows = []
    for key, d in data.groupby(KEYS):
        tab = d.assign(squared=d.change**2).pivot_table(
            index=["site", "repeat"], columns="method", values="squared", aggfunc="mean"
        )
        if len(tab) != sites * repeats or tab.isna().any().any():
            raise ValueError("incomplete paired analysis")
        for k in ("cell", "interpolate", "mixture"):
            for v in ("reference", "linear"):
                point = np.sqrt(np.mean(tab[k])) - np.sqrt(np.mean(tab[v]))
                sims = np.sqrt(mult @ tab[k].to_numpy()) - np.sqrt(
                    mult @ tab[v].to_numpy()
                )
                lo, hi = np.quantile(sims, [0.025, 0.975])
                rows.append(
                    {
                        **dict(zip(KEYS, key, strict=True)),
                        "method": k,
                        "base": v,
                        "change": point,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def main(a):
    if not a.frozen:
        raise ValueError("provide prior protocol")
    run.protocol(a)
    d, choices, support = read(a)
    out = a.out / "summary"
    out.mkdir(exist_ok=True)

    def emit(name, frame):
        frame.to_csv(out / (name + ".csv"), index=False)
        print(name, len(frame), flush=True)

    emit(
        "support",
        support.groupby(KEYS, as_index=False).agg(
            planned=("used", "size"), used=("used", "sum")
        ),
    )
    emit("overall", summary(d, []))
    emit("law", summary(d, ["law"]))
    emit("censor", summary(d[d.ot == "rmst"], ["censor"]))
    # Each row is one study condition. Some policies and repeated laws
    # share the same X and A. Do not treat these as independent samples.
    for k in range(4):
        choices["order" + str(k)] = (choices.degree == k).astype(int)
    choices["active"] = (choices.degree > 0).astype(int)
    emit(
        "decisions",
        choices.groupby(["view", "policy", "law"], as_index=False).mean(
            numeric_only=True
        ),
    )
    target = d[d.law.isin(PAIRED)]
    emit("focus", summary(target, []))
    emit(
        "omit",
        pd.concat(
            [
                summary(target[target.site != k], []).assign(omitted=k)
                for k in base.DEVELOP
            ],
            ignore_index=True,
        ),
    )
    emit("paired", paired(target))


if __name__ == "__main__":
    main(run.parser().parse_args())
