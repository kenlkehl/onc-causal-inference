"""Paired comparisons for the within-study projection. No patient rows leave the scorer."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import extra_panel, metrics
from . import projection_studies as trial

BASE = ["panel", "ot", "view"]
QUANTITIES = {
    "cate": ("dmse",),
    "avg": ("dave",),
    "arm": ("cmse", "tmse"),
    "cal": ("ccalsq", "tcalsq"),
    "within": ("dcmse",),
    "pred": ("dpvar",),
    "control": ("cmse",),
    "treated": ("tmse",),
    "control_cal": ("ccalsq",),
    "treated_cal": ("tcalsq",),
}
CHOICE = (
    "mean_hybrid",
    "mean_trees",
    "scale",
    "hybrid",
    "trees",
    "selected",
    "boundary",
)
PRIMARY = "project"
REFERENCES = ("reference", "bag")


def density(frame):
    return 1.0 if frame.ot.iloc[0] == "continuous" else 100.0


def read(folder, frozen, panels, outcomes):
    design = json.loads((folder / "protocol.json").read_text())
    if (
        extra_panel.checksum(design) != frozen
        or tuple(design["estimators"]) != trial.learner.METHODS
    ):
        raise ValueError("changed study plan")
    base = []
    rows = []
    for panel in panels:
        for i in range(trial.COUNTS[panel]):
            for q in trial.identities(panel, i, outcomes):
                item = json.loads(trial.path(folder, q).read_text())
                trial.validate(item, q, frozen)
                fit = item["result"]
                ident = {
                    **q,
                    **{
                        k: fit[k]
                        for k in (
                            "n",
                            "query",
                            "censor",
                            "eligible",
                            "selection_sd",
                            "min_arm",
                        )
                    },
                }
                base.append(ident)
                for view, entry in fit["estimates"].items():
                    for method, stat in entry["scores"].items():
                        rows.append(
                            {
                                **ident,
                                "view": view,
                                "method": method,
                                **stat,
                                **{"w_" + k: v for k, v in entry["details"].items()},
                                "error": entry["error"],
                            }
                        )
    coverage = pd.DataFrame(base)
    data = pd.DataFrame(rows)
    if coverage.duplicated(
        ["panel", "site", "family", "ot", "policy", "law", "step"]
    ).any():
        raise ValueError("duplicate clinical condition")
    if len(data) != int(coverage.eligible.sum()) * 2 * len(trial.learner.METHODS):
        raise ValueError("incomplete estimates")
    data["effect"] = np.where(data.law.isin(["zero", "common"]), "constant", "varied")
    return coverage, data


def summarize(frame, by):
    result = []
    if not set(BASE + ["method"]).issubset(by):
        raise ValueError("separate outcomes, panels, representations and estimators")
    for key, group in frame.groupby(by, dropna=False):
        scale = density(group)
        row = {
            **dict(zip(by, key, strict=True)),
            "cases": len(group),
            "sites": group.site.nunique(),
            **metrics.metrics(group.mean(numeric_only=True), scale),
        }
        for kind in ("local", "others"):
            n = group[kind + "_n"].sum()
            row[kind] = (
                scale * np.sqrt(group[kind + "_total"].sum() / n) if n else np.nan
            )
        result.append(row)
    return pd.DataFrame(result)


def resample_sites(meta, seeds=4000):
    if meta.site.duplicated().any() or meta.panel.nunique() != 1:
        raise ValueError("need each population once")
    strata = [np.arange(len(meta))]
    if meta.panel.iloc[0] == "new":
        strata = list(meta.groupby(["family", "n"]).indices.values())
    rng = np.random.default_rng(88510)
    counts = np.zeros((seeds, len(meta)), dtype=float)
    for ids in strata:
        k = len(ids)
        counts[:, ids] = rng.multinomial(k, np.full(k, 1.0 / k), size=seeds)
    return counts


def paired(data, by, seeds=4000):
    rows = []
    for key, block in data.groupby(by, dropna=False):
        meta = (
            block[["panel", "site", "family", "n"]]
            .drop_duplicates("site")
            .sort_values("site")
            .reset_index(drop=True)
        )
        n = len(meta)
        reps = resample_sites(meta, seeds)
        use = np.vstack([np.ones(n), reps, np.eye(n)])
        scale = density(block)
        comparisons = {}
        length = None
        for member in (PRIMARY, *REFERENCES):
            frame = block.loc[block.method == member]
            terms = frame.groupby("site").size().reindex(meta.site).to_numpy()
            if length is not None and not np.array_equal(length, terms):
                raise ValueError("different conditions")
            length = terms
            raw = frame.groupby("site").sum(numeric_only=True).reindex(meta.site)
            scores = pd.DataFrame(
                {k: raw[list(items)].mean(axis=1) for k, items in QUANTITIES.items()}
            )
            comparisons[member] = scale * np.sqrt(
                (use @ scores.to_numpy()) / (use @ terms)[:, None]
            )
        if length is None or not np.isfinite(length).all():
            raise ValueError("missing population")
        for other in REFERENCES:
            delta = comparisons[PRIMARY] - comparisons[other]
            lo, hi = np.quantile(delta[1 : 1 + seeds], (0.025, 0.975), axis=0)
            for j, name in enumerate(QUANTITIES):
                rows.append(
                    {
                        **dict(zip(by, key, strict=True)),
                        "method": PRIMARY,
                        "reference": other,
                        "metric": name,
                        "change": delta[0, j],
                        "lo": lo[j],
                        "hi": hi[j],
                        "sites": n,
                        "lower": int((delta[-n:, j] < 0).sum()),
                        "higher": int((delta[-n:, j] > 0).sum()),
                        "conditions": int(length.sum()),
                    }
                )
    return pd.DataFrame(rows)


def report(folder, frozen, out, panels, outcomes):
    coverage, data = read(folder, frozen, panels, outcomes)
    out.mkdir(exist_ok=True, parents=True)

    def write(name, frame):
        frame.to_csv(out / (name + ".csv"), index=False)
        print(name, len(frame), flush=True)

    if data.error.max() >= 1.0e-7:
        raise ArithmeticError("original predictions changed")
    write(
        "support",
        coverage.groupby(["panel", "ot", "policy", "censor"], as_index=False).agg(
            eligible=("eligible", "sum"),
            planned=("site", "size"),
            sites=("site", "nunique"),
        ),
    )
    for name, extra in (
        ("overall", []),
        ("policy", ["policy"]),
        ("heterogeneity", ["policy", "effect"]),
        ("family", ["family", "policy", "effect"]),
        ("law", ["policy", "law", "step"]),
        ("size", ["n", "policy"]),
        ("site", ["site", "policy"]),
    ):
        write(name, summarize(data, [*BASE, *extra, "method"]))
    dyn = data.query("ot=='rmst'")
    if len(dyn):
        write("censor", summarize(dyn, [*BASE, "censor", "policy", "method"]))
    weights = ["w_" + k for k in CHOICE] + ["error"]
    subset = data.loc[data.method == PRIMARY]
    write(
        "weights",
        subset.groupby([*BASE, "policy", "law", "step"], as_index=False)[
            weights
        ].mean(),
    )
    write("paired", paired(data, BASE))
    write("paired_policy", paired(data, [*BASE, "policy"]))
    write("paired_effect", paired(data, [*BASE, "policy", "effect"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--frozen", required=True)
    p.add_argument(
        "--panels", choices=tuple(trial.COUNTS), nargs="+", default=tuple(trial.COUNTS)
    )
    p.add_argument(
        "--outcomes", choices=trial.OUTCOMES, nargs="+", default=trial.OUTCOMES
    )
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    full = (
        tuple(a.panels) == tuple(trial.COUNTS) and tuple(a.outcomes) == trial.OUTCOMES
    )
    if not full and (
        a.summary is None or a.summary.resolve() == (a.out / "summary").resolve()
    ):
        p.error("write subsets under a separate --summary directory")
    report(a.out, a.frozen, a.summary or a.out / "summary", a.panels, a.outcomes)
