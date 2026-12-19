"""Paired comparison of standalone models and PFN stages on matched studies.

Training sequences are averaged over losses. They are correlated sensitivity
checks, never extra independent populations. All interval draws use whole
population blocks and preserve every within-population pairing.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import classical, mlp, mlp_optimization, scaled_transfer
from .analyze import (
    CASE_DIGEST,
    COHORT,
    CORE,
    METRICS,
    MOMENTS,
    SCALE,
    block_counts,
    groups,
    pool_blocks,
    read,
    summarize,
    validate_moments,
    write,
)
from .run import SEEDS, digest_file

NETWORKS = ("base", "bayes", "all")
INTERMEDIATE = ("raw", "shifted", "hist")
EXPECTED = {
    "exact": 36,
    "control": 216,
    "structural": 216,
    "v5": 120,
    "clinical": 576,
    "nested": 288,
}


def records(root, module):
    name = module.__name__.split(".")[-1]
    files = sorted((root / name).glob("scores_*_*.jsonl"))
    if not files:
        raise ValueError(f"missing {name} scores")
    grouped = []
    for file in files:
        _, index, parts = file.stem.split("_")
        rows = read(file)
        if len(files) != int(parts) or [r["case_id"] for r in rows] != list(
            range(int(index), 1452, int(parts))
        ):
            raise ValueError(f"bad score shard {file}")
        grouped.extend(rows)
    rows = sorted(grouped, key=lambda row: row["case_id"])
    if [r["case_id"] for r in rows] != list(range(1452)) or Counter(
        row["panel"] for row in rows
    ) != EXPECTED:
        raise ValueError("incomplete comparison")
    if {row["script"] for row in rows} != {digest_file(module.__file__)}:
        raise ValueError(f"scoring code differs from {name} results")
    if any(set(row["results"]) != set(module.METHODS) for row in rows):
        raise ValueError("incomplete list of estimators")
    return rows


def moments(rows):
    # The final two columns must be formed before combining sequences or
    # observations. A mean of predictions would evaluate a new ensemble.
    stats = np.array([[r[k] for k in MOMENTS] for r in rows])
    validate_moments(stats)
    return np.column_stack([stats, (stats[:, 3] - stats[:, 4]) ** 2, stats[:, 4] ** 2])


def match(reference, actual):
    if len(reference) != len(actual):
        raise ValueError("mismatched case count")
    for ref, row in zip(reference, actual, strict=True):
        for k in COHORT:
            if k == "split" and ref["panel"] == "nested":
                continue
            if ref.get(k) != row.get(k):
                raise ValueError(f"mismatched {k} for {ref['panel']} {ref['seed']}")


def readout(root, seed, variant, meta, include_nested, traces):
    import hashlib

    path = root / str(seed) / variant
    all_rows = read(path / "evaluation.jsonl")
    digest = hashlib.sha256(
        "".join(r["sha"] + "\n" for r in all_rows).encode()
    ).hexdigest()
    if digest != CASE_DIGEST:
        raise ValueError("mismatched evaluation order")
    rows = [r for r in all_rows if r["panel"] == "exact" or r["split"] != "development"]
    if include_nested:
        rows += read(path / "nested.jsonl")
    match(meta, rows)
    results = {variant: moments(rows)}
    if traces:
        earlier = read(path / "mechanism.jsonl")
        for ref, row in zip(rows, earlier, strict=True):
            if ref["sha"] != row["sha"] or any(
                row["final_" + k] != ref[k]
                for k in ("mse", "cmse", "arm", "pate", "ate", "cov")
            ):
                raise ValueError("changed readout comparison")
        for stage in INTERMEDIATE:
            result = []
            for ref, row in zip(rows, earlier, strict=True):
                result.append(
                    {
                        k: ref[k] if k in ("var", "ate") else row[stage + "_" + k]
                        for k in MOMENTS
                    }
                )
            results[variant + "_" + stage] = moments(result)
    return results


def load(root, seeds, source, include_nested, traces):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("need distinct training sequences")
    if traces and not include_nested:
        raise ValueError("intermediate comparisons require nested scores")
    standalone = {}
    rows = None
    diagnostics = []
    for module in source:
        new = records(root, module)
        if rows:
            match(rows, new)
        else:
            rows = new
        for name in module.METHODS:
            standalone[name] = moments([row["results"][name] for row in new])
        if module is classical:
            warnings = Counter()
            for row in new:
                warnings.update(
                    (row["panel"], row["ot"], w.split(".")[0]) for w in row["warnings"]
                )
            print(
                "Classical warnings",
                sum(warnings.values()),
                "in",
                sum(bool(r["warnings"]) for r in new),
                "cases",
            )
            print(warnings.most_common(10))
        if module is scaled_transfer and {r["estimator"] for r in new} != {
            digest_file(mlp_optimization.__file__)
        }:
            raise ValueError("changed scaled estimator")
        if module is mlp:
            for row in new:
                detail = row["diagnostics"]
                epochs = np.asarray(detail["nuisance_epochs"])
                eff = np.asarray(detail["effect_epochs"])
                diagnostics.append(
                    {
                        "case_id": row["case_id"],
                        "ot": row["ot"],
                        "panel": row["panel"],
                        "n": row["n"],
                        "p": row["p"],
                        "seed": row["seed"],
                        "law": row["law"],
                        "obs": row["obs"],
                        "prop_epoch": epochs[:, 0].mean(),
                        "outcome_epoch": epochs[:, 1].mean(),
                        "effect_epoch": eff.mean(),
                        "constant_fits": (eff == 0).sum(),
                        "clipped": detail["clipped"],
                        "raw_mse": detail["raw_mse"],
                        "raw_cmse": detail["raw_cmse"],
                        "mse": row["results"]["mlp_r"]["mse"],
                        "cmse": row["results"]["mlp_r"]["cmse"],
                    }
                )
    reference = next(iter(standalone.values()))[:, [4, 6]]
    for matrix in standalone.values():
        np.testing.assert_array_equal(matrix[:, [4, 6]], reference)
    nested = json.loads((root / "nested.json").read_text())
    if [r["sha"] for r in rows[-288:]] != nested["sha"]:
        raise ValueError("changed nested data")
    count = len(rows) if include_nested else len(rows) - 288
    meta = [{k: r.get(k) for k in COHORT} for r in rows]
    names, grid = None, []
    for seed in seeds:
        values = {k: m[:count] for k, m in standalone.items()}
        for v in NETWORKS:
            out = readout(root, seed, v, meta[:count], include_nested, traces)
            for matrix in out.values():
                np.testing.assert_array_equal(matrix[:, [4, 6]], reference[:count])
            values.update(out)
        if names is not None and list(values) != names:
            raise ValueError("methods have changed")
        names = list(values)
        grid.append(np.stack(list(values.values())))
    return meta, np.stack(grid), names, standalone, diagnostics


def subsets(meta):
    out = defaultdict(list)
    for key, idx in groups(meta).items():
        if key[1] != "nested":
            out[key] = idx
    for i, row in enumerate(meta):
        if row["panel"] == "nested":
            law = row["law"]
            tags = [
                "all",
                "law_" + law,
                law + "_" + row["form"],
                law + "_" + str(row["p"]),
            ]
            for label in tags:
                out[("nested", "nested_" + str(row["n"]), row["ot"], label)].append(i)
    return out


def pairs(methods):
    names = set(methods)
    options = [
        (a, b)
        for a in NETWORKS
        for b in (
            "separate",
            "ridge_r",
            "sparse_constant",
            "sparse_soft",
            "mlp_r",
            "scaled_r",
        )
    ]
    options.extend(
        [
            ("scaled_r", "mlp_r"),
            ("scaled_r", "sparse_soft"),
            ("scaled_r", "scaled_constant"),
            ("scaled_constant", "sparse_constant"),
            ("mlp_r", "mlp_constant"),
            ("mlp_r", "sparse_soft"),
            ("sparse_soft", "sparse_constant"),
            ("mlp_constant", "sparse_constant"),
            ("ridge_r", "sparse_soft"),
        ]
    )
    for name in NETWORKS:
        raw, shift, hist = [name + "_" + k for k in INTERMEDIATE]
        options.extend(
            [(name, raw), (name, shift), (shift, raw), (hist, shift), (name, hist)]
        )
    return [(a, b) for a, b in options if a in names and b in names]


def summary(meta, values, names, seeds, draws):
    # values is sequence,method,case,moment. Repeated deterministic
    # comparators in each sequence have no effect on means or uncertainty.
    total, intervals, paired = [], [], []
    comparators = pairs(names)
    ids = {name: i for i, name in enumerate(names)}
    for (split, panel, ot, group), idx in sorted(subsets(meta).items()):
        block = [meta[i]["seed"] for i in idx]
        header = {
            "split": split,
            "panel": panel,
            "ot": ot,
            "group": group,
            "studies": len(idx),
            "populations": len(set(block)),
        }
        selected = values[:, :, idx, :]
        per = selected.mean(axis=2)
        stats = np.concatenate([per.mean(0, keepdims=True), per], axis=0)
        rates = summarize(stats, SCALE[ot])
        for i, method in enumerate(names):
            total.append(
                dict(
                    header,
                    method=method,
                    **dict(zip(METRICS, rates[0, i], strict=True)),
                )
            )
        if len(set(block)) < 2 or panel == "exact":
            continue
        if group != "all" and not (
            group.startswith("law_")
            or panel == "control"
            or group in ("modified", "assignment_0", "assignment_1")
        ):
            continue
        inverse, mult = block_counts(block, draws, np.random.default_rng(1846))
        sampled = pool_blocks(selected.mean(0), inverse, mult)
        boot = summarize(sampled, SCALE[ot])
        lows, highs = np.quantile(boot, [0.025, 0.975], axis=0)
        for i, method in enumerate(names):
            for metric in CORE:
                j = METRICS.index(metric)
                if np.isfinite(rates[0, i, j]):
                    intervals.append(
                        dict(
                            header,
                            method=method,
                            metric=metric,
                            point=rates[0, i, j],
                            lower=lows[i, j],
                            upper=highs[i, j],
                        )
                    )
        for left, right in comparators:
            a, b = ids[left], ids[right]
            diff = rates[:, a] - rates[:, b]
            lo, hi = np.quantile(boot[:, a] - boot[:, b], [0.025, 0.975], axis=0)
            for metric in CORE:
                j = METRICS.index(metric)
                if np.isfinite(diff[0, j]):
                    paired.append(
                        dict(
                            header,
                            contrast=left + "-" + right,
                            metric=metric,
                            difference=diff[0, j],
                            lower=lo[j],
                            upper=hi[j],
                            **{
                                "d" + str(seed): diff[k + 1, j]
                                for k, seed in enumerate(seeds)
                            },
                        )
                    )
    return total, intervals, paired


def paired_sizes(meta, values, names, draws):
    """Direct within-population effect of adding 3,720 more context patients."""
    rng = np.random.default_rng(1846)
    weights = rng.multinomial(24, np.full(24, 1 / 24), size=draws) / 24
    intervals = []
    for ot, unit in SCALE.items():
        for law in ("zero", "reversal"):
            matched = []
            ids = None
            for n in (1280, 5000):
                order = sorted(
                    (m["seed"], i)
                    for i, m in enumerate(meta)
                    if m["panel"] == "nested"
                    and m["ot"] == ot
                    and m["n"] == n
                    and m["law"] == law
                )
                seeds = [s for s, i in order]
                if len(set(seeds)) != 24 or (ids is not None and ids != seeds):
                    raise ValueError("inconsistent patient pairs")
                ids = seeds
                selected = values[:, :, [i for s, i in order], :].mean(0)
                boot = pool_blocks(selected, np.arange(24), weights)
                merged = np.concatenate(
                    [selected.mean(1, keepdims=True).transpose(1, 0, 2), boot]
                )
                matched.append(summarize(merged, unit))
            smaller, larger = matched
            diff = larger - smaller
            for i, method in enumerate(names):
                for k in CORE:
                    j = METRICS.index(k)
                    if not np.isfinite(diff[0, i, j]):
                        continue
                    lo, hi = np.quantile(diff[1:, i, j], [0.025, 0.975])
                    intervals.append(
                        {
                            "ot": ot,
                            "law": law,
                            "method": method,
                            "metric": k,
                            "small": smaller[0, i, j],
                            "large": larger[0, i, j],
                            "change": diff[0, i, j],
                            "lower": lo,
                            "upper": hi,
                        }
                    )
    return intervals


def sensitivity(out, root, meta, grid, names):
    """Preserve all cases in the main results. Check influence of fit warnings."""
    affected = [r for r in records(root, classical) if r["warnings"]]
    write(
        out / "classical_warnings.csv",
        [
            {
                "case_id": r["case_id"],
                "panel": r["panel"],
                "ot": r["ot"],
                "p": r["p"],
                "seed": r["seed"],
                "count": len(r["warnings"]),
                "first": r["warnings"][0],
            }
            for r in affected
        ],
    )
    skip = {r["case_id"] for r in affected}
    records_clean = []
    for panel, ot in sorted({(r["panel"], r["ot"]) for r in affected}):
        all_ids = [
            i for i, m in enumerate(meta) if m["panel"] == panel and m["ot"] == ot
        ]
        keep = [i for i in all_ids if i not in skip]
        if not keep:
            continue
        full = summarize(grid[:, :, all_ids].mean((0, 2)), SCALE[ot])
        reduced = summarize(grid[:, :, keep].mean((0, 2)), SCALE[ot])
        for k, method in enumerate(names):
            records_clean.append(
                {
                    "panel": panel,
                    "ot": ot,
                    "cases": len(all_ids),
                    "excluded": len(all_ids) - len(keep),
                    "method": method,
                    "all_rmse": full[k, 0],
                    "subset_rmse": reduced[k, 0],
                    "all_gain": full[k, 7],
                    "subset_gain": reduced[k, 7],
                }
            )
    write(out / "without_warnings.csv", records_clean)


def analyze(root, out, seeds, source, include_nested, traces, draws):
    out.mkdir(exist_ok=True, parents=True)
    meta, grid, names, standalone, diag = load(
        root, seeds, source, include_nested, traces
    )
    write(out / "mlp_diagnostics.csv", diag)
    tables = summary(meta[: grid.shape[2]], grid, names, seeds, draws)
    if not include_nested:
        extra = np.stack([v[-288:] for v in standalone.values()])[None]
        other = summary(meta[-288:], extra, list(standalone), ["control"], draws)
        # Leave unavailable sequence-wise effects blank in interim files.
        for r in other[-1]:
            r.pop("dcontrol")
            r.update({"d" + str(seed): None for seed in seeds})
        for a, b in zip(tables, other, strict=True):
            a.extend(b)
    changes = (
        paired_sizes(meta[-288:], grid[:, :, -288:, :], names, draws)
        if include_nested
        else paired_sizes(meta[-288:], extra, list(standalone), draws)
    )
    write(out / "standalone_changes.csv", changes)
    if classical in source:
        sensitivity(out, root, meta[: grid.shape[2]], grid, names)
    for key, tab in zip(("summary", "intervals", "paired"), tables, strict=True):
        write(out / ("standalone_" + key + ".csv"), tab)
    print(len(meta), len(names), "methods", names, len(seeds), "training sequences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--source", choices=["classical", "mlp", "both", "full"], default="both"
    )
    parser.add_argument("--skip-nested-pfn", action="store_true")
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--draws", type=int, default=5000)
    args = parser.parse_args()
    modules = {
        "classical": [classical],
        "mlp": [mlp],
        "both": [classical, mlp],
        "full": [classical, mlp, scaled_transfer],
    }
    analyze(
        args.root,
        args.out,
        args.seeds,
        modules[args.source],
        not args.skip_nested_pfn,
        args.traces,
        args.draws,
    )
