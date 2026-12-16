"""Study-paired scores for the mixed-endpoint training comparison.

Pool squared errors across fitted replicates, without averaging predictions
into an ensemble. A bootstrap draw always carries all fits for a study.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oci.tabular_pfn.survival_curve import LANDMARKS
from oci.tabular_pfn.native_survival import MODES, CURVE_MODES
from scripts.evaluate_joint_survival import MONITORS
from scripts.joint_survival import ARMS
from scripts.prepare_survival_curves import atomic_json, digest
from scripts.summarize_survival_curves import compare_effects, paired_rmse


def _diff(x):
    return x[..., 1] - x[..., 0]


def _center(x):
    return x - x.mean(axis=-1, keepdims=True)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _values(rows, key):
    return np.stack([r[key] for r in rows]).astype(float)


def _replicas(rows, name, reps, prefix=""):
    return np.stack([_values(rows, prefix + name + str(i)) for i in reps], axis=1)


def contrast(pred, truth):
    """Treatment benefit error for each study, fitted replicate and patient."""
    return _diff(pred - truth[:, None])


def report(pred, truth, horizon=1):
    # Pool point metrics over study-model pairs. Counts of distinct studies
    # and variability across training fits are reported separately.
    def score(v):
        target = np.broadcast_to(truth[:, None], v.shape)
        result = compare_effects(
            v.reshape(-1, *v.shape[-2:]), target.reshape(-1, *v.shape[-2:]), horizon
        )
        return {k.removesuffix("_days"): v for k, v in result.items()}

    metrics = score(pred)
    runs = [score(pred[:, [i]]) for i in range(pred.shape[1])]
    for key in ("n_varying", "n_flat"):
        metrics[key + "_study_fits"] = metrics.pop(key)
    return {**metrics, "replicates": runs}


def relative_rmse(a, b):
    """Paired percent change. A zero comparator leaves the ratio undefined."""
    if a.shape != b.shape or a.ndim < 2 or not len(a):
        raise ValueError("Errors must be paired by study")
    n = len(a)
    if n < 2:
        return None
    ea, eb = (np.square(v.reshape(n, -1).astype(float)).mean(1) for v in (a, b))
    index = np.random.default_rng(51361).integers(n, size=(5000, n))
    denom = eb[index].mean(1)
    if eb.mean() <= 0 or np.any(denom <= 0):
        return None
    draws = 100 * (np.sqrt(ea[index].mean(1) / denom) - 1)
    return [
        float(100 * (np.sqrt(ea.mean() / eb.mean()) - 1)),
        *np.percentile(draws, [2.5, 97.5]).tolist(),
    ]


def _paired_deltas(lhs, rhs, truth):
    # A single fixed checkpoint can be paired to every fitted replicate.
    # Repeating its *errors* here never increases the number of studies.
    lhs, rhs = np.broadcast_arrays(lhs, rhs)
    a, b = contrast(lhs, truth), contrast(rhs, truth)
    pair = {
        "cate": (a, b),
        "centered_cate": (_center(a), _center(b)),
        "arm": (lhs - truth[:, None], rhs - truth[:, None]),
    }
    return {
        **{key: paired_rmse(*v) for key, v in pair.items()},
        "relative_percent": {key: relative_rmse(*v) for key, v in pair.items()},
        "cate_each_rep": [
            _rms(x) - _rms(y)
            for x, y in zip(a.swapaxes(0, 1), b.swapaxes(0, 1), strict=True)
        ],
    }


def comparisons(rows, reps, *, unit=1, prefix="", native=False):
    if not rows:
        return {"n": 0}
    truth = _values(rows, "truth")
    scale = np.array([r.get("scale", 1) for r in rows], float)
    truth = truth / scale[:, None, None]
    matched = prefix + MODES[0] + str(reps[0]) in rows[0]
    arm = {
        k: _replicas(rows, k, reps, prefix) / scale[:, None, None, None]
        for k in (MODES if matched else ARMS)
    }
    if native or matched:
        arm["start"] = (
            _values(rows, prefix + "start")[:, None] / scale[:, None, None, None]
        )
    estimates = {k: report(v, truth, unit) for k, v in arm.items()}
    units = (
        {
            "binary": "risk_difference",
            "continuous": "context_sd",
            "rmst": "fraction_of_horizon",
        }[rows[0]["kind"]]
        if native
        else "days"
    )
    out = {
        "n": len(rows),
        "unit": units,
        "models": estimates,
        "zero_rmse": _rms(_diff(truth)),
    }
    if not matched:
        out["curve_minus"] = {
            k: _paired_deltas(arm["curve"], arm[k], truth) for k in ("direct", "scalar")
        }
        return out
    # Decompose the changes in supervision, parameterization and likelihood.
    pairs = [
        *zip(MODES[1:], MODES[:-1]),
        (MODES[2], MODES[0]),
        *((k, "start") for k in MODES),
    ]
    out["contrasts"] = {
        a + "_minus_" + b: _paired_deltas(arm[a], arm[b], truth) for a, b in pairs
    }
    return out


def _survival(rows, reps, h):
    if not rows:
        return {"n": 0}
    q = comparisons(rows, reps, unit=h)
    if "contrasts" in q:
        for mode in CURVE_MODES:
            delta = 100 * (
                _replicas(rows, mode, reps, "s_") - _values(rows, "s")[:, None]
            )
            q["models"][mode].update(
                survival_arm_rmse_pp=_rms(delta),
                survival_cate_rmse_pp=_rms(_diff(delta)),
                survival_cate_bias_pp=float(_diff(delta).mean()),
                nll=float(_replicas(rows, mode, reps, "nll_").mean()),
            )
        return q
    predicted = _replicas(rows, "curve", reps, "s_")
    delta = 100 * (predicted - _values(rows, "s")[:, None])
    q.update(
        {
            "survival_arm_rmse_pp": _rms(delta),
            "survival_cate_rmse_pp": _rms(_diff(delta)),
            "survival_cate_bias_pp": float(_diff(delta).mean()),
            "nll": float(_replicas(rows, "curve", reps, "nll_").mean()),
        }
    )
    return q


def _load(root, run):
    records = run["records"]
    out = {}
    for panel, count in run["config"]["sizes"].items():
        rows = []
        for i in range(count):
            name = f"{panel}_{i:03d}.npz"
            path = root / name
            if digest(path) != records[name]:
                raise ValueError("Prediction checksum failed")
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].item())
                data = {k: archive[k] for k in archive.files if k != "metadata"}
            if not all(np.isfinite(v).all() for v in data.values()):
                raise ValueError("Nonfinite predictions")
            if panel in MONITORS:
                if metadata["panel"] != panel or metadata["index"] != i:
                    raise ValueError("Mismatched native record")
                rows.append({**metadata, **data})
            else:
                for j, meta in enumerate(metadata):
                    if meta["panel"] != panel:
                        raise ValueError("Mismatched case")
                    rows.append({**meta, **{k: v[j] for k, v in data.items()}})
        out[panel] = rows
    return out


def _control(rows, reps):
    key = lambda row: (row["pattern"], row["cutoff"], row["dropout"])
    records = []
    for law, h, drop in dict.fromkeys(map(key, rows)):
        block = [r for r in rows if key(r) == (law, h, drop)]
        tau = _diff(_values(block, "truth"))
        y = {
            "pattern": law,
            "cutoff": h,
            "dropout": drop,
            "n": len(block),
            "high_treated_empty": sum(int(r["n_high_reach"] == 0) for r in block),
            "truth": tau.mean(0).tolist(),
            "truth_survival_pp": float(_diff(_values(block, "s")).mean() * 100),
        }
        matched = MODES[0] + str(reps[0]) in block[0]
        for mode in (*MODES, "start") if matched else ARMS:
            est = _diff(
                _values(block, "start")[:, None]
                if mode == "start"
                else _replicas(block, mode, reps)
            )
            row = {
                "benefit": est.mean((0, 1)).tolist(),
                "rmse": _rms(est - tau[:, None]),
                "gap": float(np.diff(est, axis=-1).mean()),
                "mean_per_fit": est.mean((0, 2)).tolist(),
            }
            if mode == "curve" or mode in CURVE_MODES:
                row["survival_pp"] = float(
                    _diff(_replicas(block, mode, reps, "s_")).mean() * 100
                )
            if "early_" + mode + str(reps[0]) in block[0]:
                days = _diff(_replicas(block, mode, reps, "early_"))
                row.update(
                    {
                        "early_days": float(days.mean()),
                        "early_per_fit": days.mean((0, 2)).tolist(),
                        "early_negative_fraction": float((days.mean(-1) < 0).mean()),
                    }
                )
            y[mode] = row
        if matched and "early_" + MODES[0] + str(reps[0]) in block[0]:
            y["early_truth"] = float(_diff(_values(block, "landmarks")[..., 0]).mean())
            if h == 180:
                y["start"]["early_days"] = float(np.mean(y["start"]["benefit"]))
                y["start"]["early_negative_fraction"] = float(
                    (_diff(_values(block, "start")).mean(1) < 0).mean()
                )
        if "early_scalar" + str(reps[0]) in block[0]:
            y["early_truth"] = float(_diff(_values(block, "landmarks")[..., 0]).mean())
            si = 100 * _diff(_replicas(block, "curve", reps, "s_landmarks_")[..., 0])
            y["early_survival_pp"] = float(si.mean())
            y["early_truth_survival_pp"] = float(
                100 * _diff(_values(block, "s_landmarks")[..., 0]).mean()
            )
        records.append(y)
    return records


def _shape(rows, reps):
    """Increments in RMST divided by interval length are average survivals."""
    result = {}
    for name in MODES if MODES[0] + str(reps[0]) in rows[0] else ("curve", "direct"):
        m = _replicas(rows, name, reps, "landmarks_")
        inc = np.diff(m, axis=-1, prepend=0) / np.diff(LANDMARKS, prepend=0)
        wrong = ((inc < -1e-5) | (inc > 1 + 1e-5)).any(-1) | (
            np.diff(inc, axis=-1) > 1e-5
        ).any(-1)
        result[name] = float(wrong.any(-1).mean())
    return result


def summary(root):
    manifest = json.loads((root / "manifest.json").read_text())
    cfg = manifest["config"]
    groups = _load(root, manifest)
    reps = cfg["replicates"]
    output = {"config": cfg, "manifest": digest(root / "manifest.json"), "native": {}}
    native = {k: groups[k] for k in MONITORS if k in groups}
    native["regular"] = native.get("main", []) + native.get("extra", [])
    native["all_800"] = native["regular"] + native.get("small", [])
    for group, rows in native.items():
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError("Repeated native studies")
        output["native"][group] = {
            kind: comparisons([r for r in rows if r["kind"] == kind], reps, native=True)
            for kind in ("binary", "continuous", "rmst")
        }
    if "main" in groups:
        rows = [r for r in groups["main"] if "hints_start" in r]
        output["hinted"] = {
            kind: comparisons(
                [r for r in rows if r["kind"] == kind],
                reps,
                prefix="hints_",
                native=True,
            )
            for kind in ("binary", "continuous", "rmst")
        }
    for panel in ("library", "randomized"):
        if panel not in groups:
            continue
        lib = groups[panel]
        scores = {}
        for h in (180, 365, 730, 1825):
            rows = [r for r in lib if r["cutoff"] == h]
            if len({r["seed"] for r in rows}) != len(rows):
                raise ValueError("Repeated library comparison seed")
            scores[str(h)] = {
                "all": _survival(rows, reps, h),
                "supported": _survival(
                    [r for r in rows if r["risk"].min() > 0], reps, h
                ),
                "risk10": _survival(
                    [r for r in rows if r["risk"].min() >= 10], reps, h
                ),
                "unsupported": _survival(
                    [r for r in rows if r["risk"].min() == 0], reps, h
                ),
            }
            if cfg.get("schema") == "native_survival_evaluation_v2":
                for hidden in (False, True):
                    subset = [
                        r
                        for r in rows
                        if r["hidden_common_cause"] == hidden and r["risk"].min() > 0
                    ]
                    scores[str(h)]["hidden" if hidden else "no_explicit_hidden"] = (
                        _survival(subset, reps, h)
                    )
        output[panel] = scores
        output["incoherent" if panel == "library" else "randomized_incoherent"] = (
            _shape([r for r in lib if r["cutoff"] == 1825], reps)
        )
    if "library" in groups and "randomized" in groups:
        for a, b in zip(groups["library"], groups["randomized"], strict=True):
            if (a["seed"], a["cutoff"]) != (b["seed"], b["cutoff"]) or any(
                not np.array_equal(a[key], b[key])
                for key in ("truth", "s", "landmarks")
            ):
                raise ValueError(
                    "Different target populations across assignment regimes"
                )
    for panel in ("timing", "risk_groups"):
        if panel in groups:
            output[panel] = _control(groups[panel], reps)
    return output


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("evaluation", type=Path)
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    stats = summary(args.evaluation)
    atomic_json(args.output, stats)

    def show(name, record):
        if record["n"]:
            if "contrasts" in record:
                main = record["contrasts"][MODES[2] + "_minus_" + MODES[1]]
            else:
                main = record["curve_minus"]["scalar"]
            print(name, record["n"], main["cate"])

    for group, record in stats["native"]["regular"].items():
        show(group, record)
    for h, record in stats.get("library", {}).items():
        show(h, record["supported"])


if __name__ == "__main__":
    main()
