"""Summarize synthetic survival errors, pairing all contrasts by study seed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from oci.evaluation.cate_metrics import COLLAPSE_TOL, NULL_TOL
from oci.tabular_pfn.survival_curve import ENDS, LANDMARK_IDX, LANDMARKS
from scripts.evaluate_survival_curves import read_record
from scripts.prepare_survival_curves import atomic_json, digest
from scripts.survival_curve_challenges import CUTOFFS, PANELS


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _contrast(x):
    return x[..., 1] - x[..., 0]


def _center(v):
    return v - v.mean(axis=1, keepdims=True)


def compare_effects(pred, truth, horizon):
    """Study-weighted metrics. Arrays have shape (study, query, treatment)."""
    if pred.shape != truth.shape or truth.ndim != 3 or truth.shape[-1] != 2:
        raise ValueError("Expected aligned studies, patients and two arms")
    dhat = _contrast(pred)
    tau = _contrast(truth)
    x, y = _center(dhat), _center(tau)
    px, py = x.std(1), y.std(1)
    eps = horizon * COLLAPSE_TOL
    valid = py > horizon * NULL_TOL
    r = np.divide(
        (x * y).mean(1), px * py, out=np.zeros(len(y)), where=(px >= eps) & valid
    )
    u, v = x[valid], y[valid]
    error = dhat - tau
    return {
        "arm_rmse_days": _rms(pred - truth),
        "rmse_days": _rms(error),
        "ate_rmse_days": _rms(error.mean(1)),
        "bias_days": float(error.mean()),
        "centered_rmse_days": _rms(x - y),
        "centered_skill": float(1 - ((u - v) ** 2).sum() / (v**2).sum())
        if valid.any()
        else None,
        "within_r": float(r[valid].mean()) if valid.any() else None,
        "within_slope": float((u * v).sum() / (u * u).sum())
        if (px[valid] >= eps).any()
        else None,
        "n_varying": int(valid.sum()),
        "n_flat": int((valid & (px < eps)).sum()),
        "constant_truth_false_sd": _rms(px[~valid]) if (~valid).any() else None,
        "pred_sd": _rms(x),
        "truth_sd": _rms(y),
    }


def _interval(replicates, estimate):
    return [float(estimate), *np.percentile(replicates, [2.5, 97.5]).tolist()]


def paired_rmse(x, y):
    """Paired patient-effect RMSE difference. Resample entire studies."""
    if x.ndim < 2 or x.shape != y.shape or not len(x):
        raise ValueError("Need matching error arrays paired by study")
    n = len(x)
    if n < 2:
        return None
    i = np.random.default_rng(51361).integers(n, size=(5000, n))

    def rms(v):
        errors = (v.reshape(n, -1) ** 2).mean(1)
        return np.sqrt(errors[i].mean(1))

    return _interval(rms(x) - rms(y), _rms(x) - _rms(y))


def _surv_metrics(pred, truth):
    return {
        "s_arm_rmse_pp": 100 * _rms(pred - truth),
        "s_effect_rmse_pp": 100 * _rms(_contrast(pred) - _contrast(truth)),
        "s_bias_pp": float(100.0 * (_contrast(pred) - _contrast(truth)).mean()),
    }


def _effects(a, h, cutoff, modes):
    k = ENDS.index(h)
    arms = {mode: a["m_" + mode][..., k] for mode in modes}
    if cutoff == h:
        arms.update({k: a[k] for k in ("km", "adjusted", "pfn")})
    elif h == 1825 and cutoff == 730 and "pfn_extended" in a:
        if not (a["extended_horizon"] == 1825).all():
            raise ValueError("Missing five-year scalar reference")
        arms["pfn"] = a["pfn_extended"]
    truth = a["m_truth"][..., k]
    arms["zero"] = np.zeros_like(truth)
    return truth, arms


def _horizon(a, h, cutoff, modes):
    truth, arms = _effects(a, h, cutoff, modes)
    k = ENDS.index(h)
    risk = a["risk"][:, :, k].min(1)
    out = {
        "studies": len(risk),
        "zero_support": int((risk == 0).sum()),
        "at_least_10": int((risk >= 10).sum()),
        "means": {},
        "differences": {},
    }
    err = {mode: _contrast(pred - truth) for mode, pred in arms.items()}
    for mode, pred in arms.items():
        if mode == "zero":
            # This benchmark makes no prediction for either arm.
            stats = {"rmse_days": _rms(_contrast(truth))}
        else:
            stats = compare_effects(pred, truth, h)
        if "s_" + mode in a:
            stats.update(_surv_metrics(a["s_" + mode][..., k], a["s_truth"][..., k]))
        out["means"][mode] = stats
        if mode != "curve":
            out["differences"][mode] = paired_rmse(err["curve"], err[mode])
    return out, err


def _stack(groups):
    return {key: np.stack([g[key] for g in groups]).astype(float) for key in groups[0]}


def _panel(path, records, panel, count):
    """Group by design and preserve the order of matched study replicates."""
    by_key = {}
    for i in range(count):
        arrays, labels = read_record(path, records[f"{panel}_{i:03d}"])
        for j, m in enumerate(labels):
            if panel != m["panel"]:
                raise ValueError("Inconsistent evaluation panel")
            key = (
                (m["cutoff"],)
                if panel == "library"
                else (m["pattern"], m["cutoff"], m["dropout"])
            )
            group = by_key.setdefault(key, ([], []))
            group[0].append({k: v[j] for k, v in arrays.items()})
            group[1].append(m)
    result = {}
    expected = None
    for key, (rows, meta) in by_key.items():
        seeds = [m["seed"] for m in meta]
        if (
            len(seeds) != count
            or len(set(seeds)) != count
            or (expected is not None and expected != seeds)
        ):
            raise ValueError("Unpaired studies")
        expected = seeds
        result[key] = (_stack(rows), meta)
    return result


def _coherence(m):
    """Check six reported RMST horizons against integral constraints."""
    values = m[..., list(LANDMARK_IDX)]
    dt = np.diff([0, *LANDMARKS])
    slope = np.diff(values, prepend=0.0, axis=-1) / dt
    tol = 1.0e-5
    bad = ((slope < -tol) | (slope > 1 + tol)).any(-1)
    convex = (np.diff(slope, axis=-1) > tol).any(-1)
    return float((bad | convex).any(-1).mean())


def library_summary(panel, modes):
    matched = {}
    err = {}
    for h in CUTOFFS:
        a, _ = panel[(h,)]
        matched[h], err[h] = _horizon(a, h, h, modes)
    a, meta = panel[(1825,)]
    b, _ = panel[(730,)]
    extended, short_errors = _horizon(b, 1825, 730, modes)
    long_errors = err[1825]
    retained = a["risk"][:, :, -1].min(1) >= 10
    effect = a["m_truth"][:, :, 1, :] - a["m_truth"][:, :, 0, :]
    group = {}
    subgroups = {
        "all": np.ones(len(meta), bool),
        "at_least_10": retained,
        "under_10": ~retained,
    }
    for field in ("structure", "censoring", "pattern"):
        values = np.array([m[field] for m in meta])
        for name in sorted(set(values)):
            subgroups[field + "_" + name] = values == name
    for name, keep in subgroups.items():
        if not keep.any():
            continue
        val = {"studies": int(keep.sum()), "truth_rms": _rms(effect[keep, :, -1])}
        for mode in short_errors:
            short = short_errors[mode][keep]
            long = long_errors[mode][keep]
            val[mode] = {"short": _rms(short), "long": _rms(long)}
            if name in ("all", "at_least_10", "under_10"):
                val[mode]["short_minus_long"] = paired_rmse(short, long)
        group[name] = val
    out = {
        "matched": matched,
        "two_to_five": extended,
        "followup_groups": group,
        "full": {h: _horizon(a, h, 1825, modes)[0] for h in LANDMARKS},
        "coherence_violation": {mode: _coherence(a["m_" + mode]) for mode in modes},
        "nll": {
            mode: float(a["nll_" + mode].mean()) for mode in modes if "nll_" + mode in a
        },
        "seeds": [m["seed"] for m in meta],
    }
    for name, horizons in (("first_two_years", CUTOFFS[:3]), ("matched_all", CUTOFFS)):
        pooled = {
            mode: np.stack([err[h][mode] / h for h in horizons], axis=-1)
            for mode in err[180]
        }
        out[name] = {
            mode: {
                "normalized_rmse": _rms(r),
                "curve_minus": paired_rmse(pooled["curve"], r),
            }
            for mode, r in pooled.items()
        }
    return out


def controlled_summary(panel, modes):
    rows = []
    for (law, cutoff, drop), (a, meta) in panel.items():
        risk = meta[0]["panel"] == "risk_groups"
        horizons = (365,) if risk else (180, 365, 730, 1825)
        for h in horizons:
            k = ENDS.index(h)
            truth, arms = _effects(a, h, cutoff, modes)
            arms.pop("zero")
            result = {
                "pattern": law,
                "dropout": drop,
                "horizon": h,
                "cutoff": cutoff,
                "n": len(meta),
                "high_treated_empty_at_cutoff": int(
                    sum(m["n_high_reach"] == 0 for m in meta)
                ),
            }
            for name, pred in {"truth": truth, **arms}.items():
                tau = _contrast(pred)
                gap = tau[:, 1] - tau[:, 0]
                stats = {
                    "low": float(tau[:, 0].mean()),
                    "high": float(tau[:, 1].mean()),
                    "mean": float(tau.mean()),
                    "gap": float(gap.mean()),
                    "rmse": _rms(tau - _contrast(truth)),
                }
                if "s_" + name in a:
                    diff = _contrast(a["s_" + name][..., k])
                    stats["survival_diff_pp"] = float(100.0 * diff.mean())
                result[name] = stats
            rows.append(result)
    if ("late_benefit", 730, None) in panel:
        good = panel[("late_benefit", 730, None)][0]
        bad = panel[("late_harm", 730, None)][0]
        for name in modes:
            np.testing.assert_allclose(
                good["m_" + name], bad["m_" + name], atol=0.002, rtol=0.0
            )
    return rows


def summarize(path, *, limit=None):
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_text())
    if data["config"]["stage"] != "score":
        raise ValueError("Score predictions before summarizing")
    modes = list(data["config"]["models"])
    if "curve" not in modes:
        raise ValueError("A curve head is required for paired comparisons")
    stats = {
        "evaluation": data["config"],
        "predictions_sha256": digest(manifest),
        "summary_code_sha256": digest(Path(__file__)),
        "limit": limit,
    }
    for name, n in PANELS.items():
        panel = _panel(
            path, data["records"], name, n if limit is None else min(limit, n)
        )
        fn = library_summary if name == "library" else controlled_summary
        stats[name] = fn(panel, modes)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    stats = summarize(args.predictions, limit=args.limit)
    atomic_json(args.output, stats)
    for horizon, record in stats["library"]["matched"].items():
        print(
            horizon,
            "days",
            record["studies"],
            "studies",
            {mode: round(row["rmse_days"], 2) for mode, row in record["means"].items()},
        )


if __name__ == "__main__":
    main()
