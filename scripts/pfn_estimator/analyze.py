"""Validate pairing and summarize the fixed estimator comparison.

Every RMSE is rooted *after* pooling squared errors within its estimand.
Resample base populations, never individual patients or fitted networks.
Intervals condition on the observed training sequences and their parent.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .calibrate import weights
from .panels import EXPECTED
from .run import FACTORS, PARENT, SEEDS, V5_HASH, VARIANTS, digest_file, factors

CASE_DIGEST = "a281a83d359c4972b79491431921bc79aea65359ef5dbcbf5cfb8bbdc9bf8cce"
ENDPOINTS = ("binary", "continuous", "rmst")
SCALE = {"binary": 100.0, "continuous": 1.0, "rmst": 100.0}
MOMENTS = ("mse", "cmse", "arm", "pate", "ate", "pvar", "var", "cov")
COHORT = (
    "split",
    "panel",
    "seed",
    "ot",
    "law",
    "obs",
    "n",
    "p",
    "hidden",
    "form",
    "link",
    "sha",
)
DIAGNOSTICS = (
    "pair_max",
    "pair_sum",
    "pair_majority",
    "pair_max_prognostic",
    "mean_max_error",
    "mean_clamped",
    "mean_arms",
)
METRICS = (
    "cate",
    "within",
    "arm",
    "average",
    "mean_error",
    "pred_sd",
    "true_sd",
    "gain",
    "amplitude",
    "slope",
    "corr",
    "zero",
    "flat",
    "pred_mean",
    "truth_mean",
)
CORE = (
    "cate",
    "within",
    "arm",
    "average",
    "mean_error",
    "pred_sd",
    "gain",
    "amplitude",
    "slope",
    "corr",
)


def read(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def check_run(root, seed, variant, match, check_weight):
    folder = root / str(seed) / variant
    design = json.loads((folder / "design.json").read_text())
    cfg = design["model"]
    mse = "mse" in factors(variant)
    expected = {
        "seed": seed,
        "variant": variant,
        "batch": 12,
        "query": 128,
        "steps": 64,
        "parent_step": 5500,
        "parent": PARENT,
        "library": V5_HASH,
    }
    if any(design[k] != val for k, val in expected.items()) or not np.isclose(
        design["lr"], 0.00024343534408925973, rtol=1e-12, atol=0.0
    ):
        raise ValueError(f"wrong design in {folder}")
    if (
        cfg["cate_loss_type"] != ("mse" if mse or variant == "unscaled" else "rmse_mse")
        or not cfg["cate_loss_normalize"]
    ):
        raise ValueError(f"wrong loss in {folder}")
    for k, w in (("cate", 0.85), ("ard_cate", 0.35)):
        if not np.isclose(
            design["match"][k], match[k], rtol=1e-10, atol=0.0
        ) or not np.isclose(
            cfg[k + "_loss_weight"],
            w * (match[k] if mse else 1.0),
            rtol=1e-10,
            atol=0.0,
        ):
            raise ValueError(f"wrong {k} weight in {folder}")
    ident = json.loads((folder / "evaluation.json").read_text())
    if check_weight and digest_file(folder / "research.pt") != ident["weights"]:
        raise ValueError(f"weights changed in {folder}")
    hist = read(folder / "history.jsonl")
    if [r["step"] for r in hist] != list(range(1, 65)) or any(
        len(r["studies"]) != 12 for r in hist
    ):
        raise ValueError(f"training incomplete in {folder}")
    draws = [r for batch in hist for r in batch["studies"]]
    if [r["seed"] for r in draws] != list(range(seed, seed + 768)) or any(
        not 1000 <= r["n"] <= 5000 for r in draws
    ):
        raise ValueError(f"unexpected training sample in {folder}")
    evals = read(folder / "evaluation.jsonl")
    if Counter(r["split"] for r in evals) != EXPECTED:
        raise ValueError(f"wrong evaluation count in {folder}")
    digest = hashlib.sha256(
        "".join(r["sha"] + "\n" for r in evals).encode()
    ).hexdigest()
    if digest != CASE_DIGEST:
        raise ValueError(f"inputs or evaluation order changed in {folder}")
    signature = [
        tuple(r[k] for k in ("seed", "n", "p", "ot", "law", "sha")) for r in draws
    ]
    metrics = np.array([[row[k] for k in MOMENTS] for row in evals], dtype=float)
    validate_moments(metrics)
    if not np.isfinite(
        [r["grad_norm"] for r in hist] + [r["loss"] for r in draws]
    ).all():
        raise ValueError(f"nonfinite training in {folder}")
    for k in ("cate_loss_weight", "ard_cate_loss_weight", "cate_loss_type"):
        del cfg[k]
    fixed = {k: design[k] for k in ("prior", "model", "lr")} | {
        k: ident[k] for k in ("panels", "evaluator", "expected")
    }
    diag = np.array([[r.get(k, np.nan) for k in DIAGNOSTICS] for r in evals])
    heads = [r["mean"] for r in draws if "mean" in r]
    if len(heads) != (768 if "head" in factors(variant) else 0):
        raise ValueError(f"wrong training readout in {folder}")
    if "head" in factors(variant) and not np.isfinite(diag[:, -3:]).all():
        raise ValueError(f"missing evaluation means in {folder}")
    summary = dict(
        train=seed,
        variant=variant,
        weights=ident["weights"],
        studies=len(draws),
        n_median=float(np.median([r["n"] for r in draws])),
        p_median=float(np.median([r["p"] for r in draws])),
        **{k: sum(r["ot"] == k for r in draws) for k in ENDPOINTS},
        n_clipped=sum(r["grad_norm"] > 1.0 for r in hist),
        grad_max=max(r["grad_norm"] for r in hist),
        train_max_error=max((r["max_error"] for r in heads), default=None),
        train_arms=sum(r["arms"] for r in heads),
        train_clamped=sum(r["clamped"] for r in heads),
        train_outside=sum(r["outside"] for r in heads),
        eval_max_error=float(diag[:, -3].max()) if heads else None,
        eval_arms=int(np.nansum(diag[:, -1])),
        eval_clamped=int(np.nansum(diag[:, -2])),
    )
    return signature, fixed, evals, metrics, diag, summary


def validate_moments(m):
    if not np.isfinite(m).all() or (m[:, [0, 1, 2, 5, 6]] < 0.0).any():
        raise ValueError("nonfinite or negative squared error or variance")
    err, within, _, pred, truth, pvar, var, cov = m.T
    np.testing.assert_allclose(err, within + (pred - truth) ** 2, rtol=2e-8, atol=1e-12)
    np.testing.assert_allclose(within, pvar + var - 2 * cov, rtol=2e-8, atol=1e-12)


def load_grid(root, seeds, variants, check_weights=False):
    match = weights([root / "calibration0.jsonl", root / "calibration1.jsonl"])
    meta, labels, fixed = None, None, None
    stats, diag, runs = [], [], []
    if (
        len(set(seeds)) != len(seeds)
        or len(set(variants)) != len(variants)
        or "base" not in variants
    ):
        raise ValueError("need distinct sequences and variants including base")
    training = set(range(63000102, 63000102 + 144))
    for seed in seeds:
        signature = None
        draw_seeds = set(range(seed, seed + 768))
        if training & draw_seeds:
            raise ValueError("overlapping training or calibration draws")
        training.update(draw_seeds)
        for v in variants:
            draws, config, rows, m, d, summary = check_run(
                root, seed, v, match, check_weights
            )
            if signature is None:
                signature = draws
            if draws != signature:
                raise ValueError(f"training draws changed for {seed} {v}")
            cohort = [{k: r.get(k) for k in COHORT} for r in rows]
            if meta is None:
                meta, labels, fixed = cohort, m[:, [4, 6]], config
            if (
                config != fixed
                or cohort != meta
                or not np.array_equal(labels, m[:, [4, 6]])
            ):
                raise ValueError(f"unpaired config or evaluation labels at {seed} {v}")
            solver = np.array([r.get("solver", np.nan) for r in rows])
            stats.append(
                np.column_stack([m, (m[:, 3] - m[:, 4]) ** 2, m[:, 4] ** 2, solver])
            )
            diag.append(d)
            runs.append(summary)
    if training & {r["seed"] for r in meta}:
        raise ValueError("evaluation overlaps training")
    shape = (len(seeds), len(variants), len(meta), -1)
    return meta, np.asarray(stats).reshape(shape), np.asarray(diag).reshape(shape), runs


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 1.0e-12)


def summarize(stats, scale):
    # stats are means of per-study moments. Do not pool patients.
    mse, within, arm, pred, truth, pvar, var, cov, avg, truth2 = np.moveaxis(
        stats[..., :10], -1, 0
    )
    return np.stack(
        [
            scale * np.sqrt(mse),
            scale * np.sqrt(within),
            scale * np.sqrt(arm),
            scale * np.sqrt(avg),
            scale * (pred - truth),
            scale * np.sqrt(pvar),
            scale * np.sqrt(var),
            100 * ratio(var - within, var),
            ratio(cov, var),
            ratio(cov, pvar),
            ratio(cov, np.sqrt(pvar * var)),
            scale * np.sqrt(truth2 + var),
            scale * np.sqrt(var + avg),
            scale * pred,
            scale * truth,
        ],
        axis=-1,
    )


def groups(meta):
    out = defaultdict(list)
    for i, r in enumerate(meta):
        tags = ["all", "law_" + r["law"]]
        if r["panel"] == "clinical":
            tags += [
                "assignment_" + str(r["obs"]),
                "width_" + str(r["p"]),
                "form_" + r["form"],
            ]
            if r["link"]:
                tags += ["link_" + r["link"]]
            if r["law"] in ("varying", "reversal"):
                tags += ["modified", "modified_" + r["form"]]
            tags += ["assignment_intercept_" + ("low", "middle", "high")[r["seed"] % 3]]
        if r["panel"] == "control":
            tags += [r["law"] + "_" + str(r["obs"])]
        if r["panel"] == "exact":
            tags += [r["law"] + "_" + str(r["obs"])]
        if r["panel"] == "v5":
            tags += ["hidden_" + str(r["hidden"])]
        for tag in tags:
            out[(r["split"], r["panel"], r["ot"], tag)].append(i)
    return out


def contrast_weights(variants):
    """Each row averages per-study moments before computing a contrast."""
    eyes = np.eye(len(variants))
    ref = eyes[variants.index("base")]
    out = {
        v + "-base": (w, ref)
        for v, w in zip(variants, eyes, strict=True)
        if v != "base"
    }
    if "unscaled" in variants and "mse" in variants:
        out["mse-unscaled"] = (
            eyes[variants.index("mse")],
            eyes[variants.index("unscaled")],
        )
    factorial = set(VARIANTS) - {"unscaled"}
    if factorial <= set(variants):
        for f in FACTORS:
            arms = []
            for enabled in (True, False):
                w = np.array(
                    [
                        v in factorial and ((f in factors(v)) == enabled)
                        for v in variants
                    ]
                )
                if w.sum() != 4:
                    raise ValueError("unbalanced factorial comparison")
                arms.append(w / 4)
            out["factor_" + f] = tuple(arms)
    return out


def block_counts(keys, draws, rng):
    # Bootstrap whole populations. Seeds can contribute multiple studies.
    labels, idx, counts = np.unique(keys, return_inverse=True, return_counts=True)
    mult = rng.multinomial(len(labels), np.ones(len(labels)) / len(labels), size=draws)
    return idx, mult / (mult @ counts)[:, None]


def pool_blocks(selected, idx, weights):
    # selected is (variant, study, moment). Return (draw, variant, moment).
    totals = np.zeros((weights.shape[1], len(selected), selected.shape[-1]))
    np.add.at(totals, idx, np.moveaxis(selected, 1, 0))
    return (weights @ totals.reshape(len(totals), -1)).reshape(
        len(weights), *totals.shape[1:]
    )


def contrasts(selected, scale, pairs):
    # selected is (training sequence or resample, variant, moment).
    weights = np.array(list(pairs.values()))
    left, right = np.moveaxis(
        summarize(np.einsum("avd,csv->acsd", selected, weights), scale), 2, 0
    )
    return left - right


def diagnostics(group):
    # Each study is represented once for each fitted model in this group.
    prob = group[..., 0]
    score = np.isfinite(prob)
    n = score.sum()
    return {
        "n_pair_scored": int(n),
        "pair_max": float(np.mean(prob[score])) if n else None,
        "any_pair_majority": float(np.mean(prob[score] > 0.5)) if n else None,
        "pair_mass": float(np.mean(group[..., 1][score])) if n else None,
        "max_prognostic": float(np.mean(group[..., 3][score])) if n else None,
    }


def compare(meta, stats, diag, seeds, variants, draws):
    output = defaultdict(list)
    pairs = contrast_weights(variants)
    averages = stats.mean(axis=0)
    for key, index in sorted(groups(meta).items()):
        split, panel, ot, tag = key
        pop = [meta[i]["seed"] for i in index]
        scale = SCALE[ot]
        header = {
            "split": split,
            "panel": panel,
            "ot": ot,
            "group": tag,
            "studies": len(index),
            "populations": len(set(pop)),
        }
        selected = stats[:, :, index, :]
        per_seq = selected.mean(axis=2)
        pooled = per_seq.mean(axis=0)
        for j, s in enumerate([*seeds, "pooled"]):
            data = per_seq[j] if j < len(seeds) else pooled
            metrics = summarize(data, scale)
            for k, v in enumerate(variants):
                row = dict(
                    header,
                    train=s,
                    variant=v,
                    **dict(zip(METRICS, metrics[k], strict=True)),
                )
                if s == "pooled":
                    output["summary"].append(
                        dict(row, **diagnostics(diag[:, k, index, :]))
                    )
                else:
                    output["sequence"].append(row)
        if panel == "clinical" and tag == "all":
            for population in sorted(set(pop)):
                where = [i for i in index if meta[i]["seed"] == population]
                row = meta[where[0]]
                for k, v in enumerate(variants):
                    values = summarize(averages[k, where, :].mean(0), scale)
                    output["populations"].append(
                        dict(
                            split=split,
                            ot=ot,
                            population=population,
                            width=row["p"],
                            form=row["form"],
                            link=row["link"],
                            variant=v,
                            **dict(zip(METRICS, values, strict=True)),
                        )
                    )
        if len(set(pop)) < 2 or panel == "exact" or not pairs:
            continue
        if tag != "all" and not (
            tag.startswith("law_")
            or panel == "control"
            or (
                panel == "clinical"
                and tag in ["modified", "assignment_0", "assignment_1"]
            )
        ):
            continue
        # Equal random numbers across outcomes for matching population blocks.
        rng = np.random.default_rng(1846)
        idx, weights = block_counts(pop, draws, rng)
        sampled = pool_blocks(averages[:, index, :10], idx, weights)
        per = contrasts(per_seq, scale, pairs)
        point = contrasts(pooled[None], scale, pairs)[0]
        boot = contrasts(sampled, scale, pairs)
        for k, name in enumerate(pairs):
            for metric in CORE:
                col = METRICS.index(metric)
                if not np.isfinite(point[k, col]):
                    continue
                values = boot[:, k, col]
                finite = values[np.isfinite(values)]
                lower, upper = (
                    np.quantile(finite, [0.025, 0.975])
                    if len(finite) == draws
                    else (None, None)
                )
                output["paired"].append(
                    dict(
                        header,
                        contrast=name,
                        metric=metric,
                        difference=point[k, col],
                        lower=lower,
                        upper=upper,
                        defined=len(finite),
                        **{"d" + str(s): per[j, k, col] for j, s in enumerate(seeds)},
                    )
                )
    exact = defaultdict(dict)
    for i, row in enumerate(meta):
        if row["panel"] == "exact":
            exact[(row["n"], row["law"])][row["obs"]] = i
    for (n, law), order in sorted(exact.items()):
        for j, seed in enumerate(seeds):
            for k, v in enumerate(variants):
                minus, rand, plus = stats[j, k, [order[d] for d in (-1, 0, 1)]]
                output["exact"].append(
                    {
                        "train": seed,
                        "variant": v,
                        "n": n,
                        "law": law,
                        "truth": 100 * rand[4],
                        "reverse": 100 * minus[3],
                        "random": 100 * rand[3],
                        "forward": 100 * plus[3],
                        "sensitivity": 50 * (plus[3] - minus[3]),
                        "solver_sensitivity": 50 * (plus[-1] - minus[-1]),
                        "cate": 100 * np.sqrt(np.mean([minus[0], rand[0], plus[0]])),
                        "amplitude": ratio(minus[7] + rand[7] + plus[7], 3 * rand[6]),
                    }
                )
    return output


def transported_scale(meta, stats, seeds, variants, draws):
    """Exploratory centered recalibration. Freeze slopes on development studies.

    A convex combination with a study's own mean preserves support. A separate
    optimistic bound allows any common nonnegative multiplier, including >1.
    """
    for ot in ENDPOINTS:

        def indices(split, ot=ot):
            return [
                i
                for i, r in enumerate(meta)
                if r["panel"] == "clinical" and r["ot"] == ot and r["split"] == split
            ]

        old, new = indices("development"), indices("fresh")
        if not old or not new:
            continue
        pop = [meta[i]["seed"] for i in new]
        if set(pop) & {meta[i]["seed"] for i in old}:
            raise ValueError("leakage in slope calibration")
        dev = stats[:, :, old, :].mean(2)
        # Estimate one coefficient per trained network. Never use a new
        # population when fitting it, even if it has the same effect law.
        fitted = np.nan_to_num(ratio(dev[..., 7], dev[..., 5]), nan=0.0).clip(0.0, 1.0)
        idx, w = block_counts(pop, draws, np.random.default_rng(1846))
        val = stats[:, :, new, :]
        f = fitted[..., None]
        var = val[..., 6]
        err = var - 2 * f * val[..., 7] + f**2 * val[..., 5]
        assert err.min() >= -1.0e-10
        packed = np.stack([var, val[..., 1], err, val[..., 8]], axis=-1).mean(axis=0)
        samples = pool_blocks(packed, idx, w)
        point = packed.mean(1)

        def metrics(a):
            v, raw, adj, avg = np.moveaxis(a, -1, 0)
            return (
                100 * ratio(v - raw, v),
                100 * ratio(v - adj, v),
                np.sqrt(np.maximum(avg + adj, 0.0)),
            )

        raw, adjusted, cate = metrics(point)
        reps = metrics(samples)[1]
        mean = val.mean(axis=(0, 2))
        best = 100 * ratio(np.maximum(mean[:, 7], 0.0) ** 2, mean[:, 5] * mean[:, 6])
        for k, v in enumerate(variants):
            ci = np.quantile(reps[:, k], [0.025, 0.975])
            yield dict(
                ot=ot,
                variant=v,
                raw_gain=raw[k],
                adjusted_gain=adjusted[k],
                lower=ci[0],
                upper=ci[1],
                adjusted_cate=cate[k] * SCALE[ot],
                optimistic_gain=best[k],
                **{"scale_" + str(s): fitted[j, k] for j, s in enumerate(seeds)},
            )


def analyze(root, out, seeds, variants, draws, verify):
    if draws < 1:
        raise ValueError("positive bootstrap count required")
    meta, stats, diag, runs = load_grid(root, seeds, variants, verify)
    rows = compare(meta, stats, diag, seeds, variants, draws)
    rows["runs"] = runs
    rows["scale"] = list(transported_scale(meta, stats, seeds, variants, draws))
    out.mkdir(exist_ok=True, parents=True)
    for name, table in rows.items():
        write(out / (name + ".csv"), table)
    print(
        "Verified",
        len(seeds),
        "sequences,",
        len(variants),
        "variants,",
        len(meta),
        "cases per fit;",
        draws,
        "population resamples",
    )
    for row in rows["summary"]:
        if (
            row["split"] == "fresh"
            and row["panel"] == "clinical"
            and row["group"] == "all"
        ):
            print(
                row["ot"],
                row["variant"],
                *[
                    f"{k}={row[k]:.5g}"
                    for k in ("cate", "average", "within", "gain", "arm")
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--verify-weights", action="store_true")
    a = parser.parse_args()
    analyze(a.folder, a.out, a.seeds, a.variants, a.draws, a.verify_weights)
