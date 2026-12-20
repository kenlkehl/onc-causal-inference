"""Independent scoring replay and calibration profiles of saved forecasts.

Only the evaluation process sees both query surfaces. Never return fitted
calibration parameters or patient lists to the prediction code.
"""

import json
from itertools import product

import numpy as np
import pandas as pd

from . import calibration_bins, metrics, reader_eval, reader_outputs, reader_summary
from . import reader_trials as sim
from .development import Example


def decisions(prediction, truth):
    """Expected loss using the better predicted arm, with random choice at ties.

    The direction of preference (larger or smaller outcome) is immaterial
    to the regret from choosing the inferior arm in this two-arm problem.
    """
    p = np.asarray(prediction)
    t = np.asarray(truth)
    if (
        p.shape != t.shape
        or p.ndim != 1
        or not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("need two vectors with one entry per patient")
    oracle = np.mean(np.abs(t))
    policy = float(np.mean(np.sign(p) * t))
    fixed = float(np.abs(t.mean()))
    return {
        "regret": float((oracle - policy) / 2.0),
        "headroom": float((oracle - fixed) / 2.0),
        "improvement": float((policy - fixed) / 2.0),
    }


def effects(stats):
    """MSE components under the best shared linear rescaling of centered effects.

    This is a post-hoc description. No such rescaling is made in prediction.
    """
    truth = stats["dvar"]
    pred = stats["dpvar"]
    cross = stats["dcov"]
    centered = truth + pred - 2.0 * cross
    if (
        not np.isclose(centered, stats["dcmse"], rtol=1e-8, atol=1.0e-10)
        or min(truth, pred) < 0.0
    ):
        raise ValueError("inconsistent variance decomposition")
    # A scalar slope is shared across the studies being summarized.
    # A nonnegative multiplier preserves an existing ranking.
    stable = pred > 1.0e-12
    captured = (max(0.0, cross) ** 2 / pred) if stable else 0.0
    gain = 1.0 - centered / truth if truth > 1.0e-12 else np.nan
    cap = captured / truth if truth > 1.0e-12 else np.nan
    return {
        "slope": cross / pred if stable else np.nan,
        "gain": 100 * gain,
        "linear_ceiling": 100 * cap,
        "linear_gap": 100 * (cap - gain),
        "posthoc_rmse": np.sqrt(max(0.0, truth - captured) + stats["dave"]),
        "rmse": np.sqrt(centered + stats["dave"]),
    }


def comparison(case, predicted, scores):
    actual = metrics.score(predicted, case)
    keys = sorted(actual)
    if set(scores) != set(keys) or not np.allclose(
        [actual[k] for k in keys], [scores[k] for k in keys], rtol=2e-9, atol=2e-11
    ):
        raise ValueError("scores do not reproduce from predictions")
    profile = calibration_bins.profiles(predicted, case)
    calibration_bins.validate(profile, actual)
    p = (predicted[:, 1] - predicted[:, 0]) / case.unit
    t = (case.target[:, 1] - case.target[:, 0]) / case.unit
    metrics_by_case = {**actual, **decisions(p, t)}
    expanded = np.array(profile["d"])
    metrics_by_case.update(
        spread=expanded[-1, 0] - expanded[0, 0],
        observed_spread=expanded[-1, 1] - expanded[0, 1],
    )
    return metrics_by_case, profile


def score_one(path, spec, case, secondary):
    state = json.loads(path.read_text())
    if state["spec"] != spec:
        raise ValueError("wrong case, support or study inputs")
    primary = state["scores"]
    extra = state.get("secondary", {})
    archives = state.get("forecasts", {})
    if not spec["labels"]["supported"]:
        if primary or extra or archives:
            raise ValueError("unexpected predictions without follow-up support")
        return
    if not primary or set(archives) != set(primary):
        raise ValueError("missing prediction")
    readers = set(secondary.get("readers", []))
    if set(extra) != readers:
        raise ValueError("missing secondary predictions")
    for name, original in primary.items():
        reports = extra.get(name, {"reference": original})
        if reports["reference"] != original:
            raise ValueError("different reference prediction")
        keys = secondary["methods"] if name in readers else ["reference"]
        predictions = reader_outputs.read(
            path, name, archives[name], len(case.target), keys
        )
        for method, values in predictions.items():
            row, profile = comparison(case, values, reports[method])
            yield name, method, row, profile


def records(a, protocol, samples):
    clinical = np.load(a.root / "train/documented.fp64.npy", mmap_mode="r")
    for i, (key, rows, features) in enumerate(samples):
        u = sim.ranks(clinical[rows], protocol["n"])
        for r, law in product(range(sim.REPEATS), sim.LAWS):
            surface = sim.mechanism(u, protocol["n"], i, law, r)
            for ot, policy in product(sim.ENDPOINTS, sim.POLICIES):
                case = sim.observe(surface, ot, policy)
                spec = {
                    "cohort": key,
                    "digest": reader_eval.study_id(case),
                    "oracle": reader_eval.oracle_id(case),
                    "frozen": a.frozen,
                    "labels": {
                        **case.description,
                        "supported": reader_eval.supported(case),
                    },
                }
                path = reader_eval.path_for(a, i, r, law, policy, ot)
                # This object supplies the same query count, units and response type
                # to every score. Replaying a forecast never calls the estimator.
                study = reader_eval.observed(features["large"], case, ot)
                ex = Example(study, case.target, case.unit, {})
                for name, method, row, profile in score_one(
                    path, spec, ex, protocol.get("secondary", {})
                ):
                    info = {
                        "reader": name,
                        "method": method,
                        "ot": ot,
                        "cohort": key,
                        "repeat": r,
                        "law": law,
                        "policy": policy,
                        "constant": spec["labels"]["variation"] < 1.0e-7,
                        "size": spec["labels"]["size"],
                    }
                    yield info, row, profile


def collect(items):
    rows = []
    totals = {}
    for info, row, profile in items:
        # Every forecast is checked. Only the named alternatives used to
        # interpret the main comparison need additional profile tables.
        if info["method"] not in (
            "reference",
            "equal",
            "groups",
            "groups_shifted_half",
        ):
            continue
        rows.append({**info, **row})
        base = (info["reader"], info["method"], info["ot"])
        for selection in [
            "all",
            info["policy"],
            "flat" if info["constant"] else "variable",
            *(
                ["new_patients"]
                if info.get("cohort") in reader_summary.NEW_PATIENTS
                else []
            ),
        ]:
            for target in "ctd":
                key = (*base, selection, target)
                a = np.asarray(profile[target])
                center = a - a.mean(0)
                err = (a[:, 0] - a[:, 1])[:, None]
                acc = totals.setdefault(key, np.zeros((10, 6)))
                acc += np.column_stack([a, center, err**2, np.ones(10)])
    result = []
    for keys, v in sorted(totals.items()):
        scale = 1.0 if keys[2] == "continuous" else 100.0
        den = v[:, 5:]
        field = v[:, :4] / den * scale
        gap = np.sqrt(v[:, 4:5] / den) * scale
        for j, (x, y, cx, cy, g, n) in enumerate(np.column_stack([field, gap, den]), 1):
            result.append(
                {
                    "reader": keys[0],
                    "method": keys[1],
                    "ot": keys[2],
                    "set": keys[3],
                    "target": keys[4],
                    "decile": j,
                    "cases": int(n),
                    "predicted": x,
                    "actual": y,
                    "predicted_centered": cx,
                    "actual_centered": cy,
                    "gap_rms": g,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(result)


def summarize(v, extra=()):
    fields = ["reader", "method", "ot", *extra]
    rows = []
    for parts, x in v.groupby(fields):
        scale = 1.0 if parts[2] == "continuous" else 100.0
        avg = x.mean(numeric_only=True)
        measures = effects(avg)
        for k in ("rmse", "posthoc_rmse"):
            measures[k] *= scale
        for k in ("headroom", "improvement", "regret", "spread", "observed_spread"):
            measures[k] = scale * avg[k]
        rows.append(
            {**dict(zip(fields, parts, strict=True)), "cases": len(x), **measures}
        )
    return pd.DataFrame(rows)


def audit(a, protocol, samples):
    out = a.report / "profiles"
    data, profile = collect(records(a, protocol, samples))
    if (
        not len(data)
        or data.duplicated(
            ["reader", "method", "cohort", "repeat", "law", "policy", "ot"]
        ).any()
    ):
        raise ValueError("missing or repeated results")
    save(out, data, profile[profile["set"] != "new_patients"])
    distinct = profile[profile["set"] == "new_patients"].copy()
    if distinct.empty:
        raise ValueError("missing deciles for independent population")
    distinct["set"] = "all"
    save(a.report / "eligible/profiles", reader_summary.eligible(data), distinct)


def save(out, data, profile):
    out.mkdir(exist_ok=True, parents=True)
    data.to_csv(
        out / "cases.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    profile.to_csv(out / "deciles.csv", index=False)
    for filename, fields in [
        ("all", ()),
        ("variation", ("constant",)),
        ("type", ("law",)),
        ("assignment", ("policy",)),
        ("population", ("cohort",)),
    ]:
        summarize(data, fields).to_csv(out / (filename + ".csv"), index=False)
    print("recalculated scores, retained", len(data), "diagnostics", flush=True)
