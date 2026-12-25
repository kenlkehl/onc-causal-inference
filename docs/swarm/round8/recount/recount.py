"""Independent Round 8 recount. Run python -I -B recount.py EXPORT NEW_OUTPUT.json."""

import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import fmean, variance

import numpy as np

BASE = ("off", "presence", "bag", "sequence")
CONTRASTS = (
    "sequence-off",
    "presence-off",
    "bag-presence",
    "sequence-bag",
    "bag-off",
    "wide-off",
)
ENDPOINTS = {"adjustment": ("null", "powered", "weak"), "heterogeneity": ("powered",)}
GROUPS = {"null": 3, "powered": 4, "weak": 1, "structural": 2, "control": 2}
POINT = ("ate", "ate_se", "ate_ci_low", "ate_ci_high", "mu0", "mu1", "cate")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load_module(root, name):
    # Load only the requested source, without executing package initializers.
    path = root.joinpath(*name.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def modes(group, settings):
    return BASE + (("wide",) if group == "control" and "wide" in settings else ())


def inventory(folder, settings):
    files = json.loads((folder / "frozen.json").read_bytes())["files"]
    check({"seal.json", "jobs.json"} <= files.keys(), "missing frozen inventory")
    for name, expected in files.items():
        path = (folder / name).resolve()
        check(
            path.is_relative_to(folder) and sha(path) == expected, f"frozen hash {name}"
        )
    rows = json.loads((folder / "seal.json").read_bytes())["roster"]
    roster = {(r["law"], r["draw"]): r for r in rows}
    check(len(rows) == len(roster) == len({r["key"] for r in rows}) == 96, "roster")
    expected = {(r["key"], m): r for r in rows for m in modes(r["group"], settings)}
    jobs = {}
    for j, log in enumerate(json.loads((folder / "jobs.json").read_bytes())):
        job, receipt = log["job"], log["receipt"]
        key, method = job["key"], job["method"]
        row = expected.pop((key, method))  # rejects duplicate or unexpected results
        name = f"predictions/{j:03}_{method}.npz"
        check(
            job["status"] == 0
            and files[name] == job["files"]["p.npz"] == receipt["prediction"],
            name,
        )
        check(
            receipt["input"] == key
            and receipt["method"] == method
            and receipt["payload"] == row["payload"]
            and receipt["seed"] == 0
            and receipt["settings"] == settings[method],
            f"receipt {name}",
        )
        jobs[key, method] = folder / name, bool(log["failed_first"])
    check(not expected, f"missing jobs {list(expected)}")
    check(
        set((folder / "predictions").glob("*.npz")) == {p for p, _ in jobs.values()},
        "extra NPZ",
    )
    return roster, jobs


def decode(obj):
    return float(obj["$float"]) if obj.keys() == {"$float"} else obj


def rmse(diff):
    return math.sqrt(float(np.mean(np.square(diff))))


def prediction(source, cls, study, truth, key, method, kwargs):
    with np.load(source, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item(), object_hook=decode)
        check(
            meta["method"] == method
            and meta["input"] == key
            and meta["settings"] == kwargs
            and meta["seed"] == 0,
            f"metadata {source}",
        )
        check(
            data["scalars"].shape == (4,)
            and all(data[k].shape == (study.n_q,) for k in ("mu0", "mu1", "cate")),
            f"shape {source}",
        )
        p = cls(
            data["mu0"],
            data["mu1"],
            data["cate"],
            *data["scalars"],
            propensity_q=data.get("propensity_q"),
            extra=meta["extra"],
        )
        check(
            p.digest("study", method) == meta["prediction"],
            f"prediction digest {source}",
        )
        p.validate(study.n_q, study.outcome_type, horizon=study.horizon)
        oof = {}
        for k, target in (
            ("e_oof", "true_prop_ctx"),
            ("mu0_oof", "true_y0_ctx"),
            ("mu1_oof", "true_y1_ctx"),
        ):
            if (
                k in data
                and np.isfinite(data[k]).all()
                and truth.metadata["identifiable"]
                and not p.extra.get("abstained")
            ):
                fit, ref = data[k], np.asarray(truth.metadata[target], dtype=float)
                check(fit.shape == ref.shape == (study.n_ctx,), f"{k} shape {source}")
                oof[k] = rmse(fit - ref)
        return p, oof


def mask(values, n, default=False):
    if values is None:
        return np.full(n, default, dtype=bool)
    a = np.asarray(values)
    check(a.shape == (n,) and np.isin(a, [0, 1]).all(), "invalid query mask")
    return a.astype(bool)


def describe(t, p):
    """Keep per-patient indicators until after paired safety transitions."""
    md, extra, n = t.metadata, p.extra, t.n_q
    identified = bool(md["identifiable"])
    null = identified and bool(t.is_exact_zero_effect)
    target = 0.0 if null else float(t.ate_pop)
    released = math.isfinite(p.ate)
    abstain = bool(extra.get("abstained"))
    reason = extra.get("abstention_reason")
    withheld = (
        abstain
        and bool(reason and str(reason).strip())
        and all(np.isnan(getattr(p, k)).all() for k in POINT)
    )
    alpha = float(extra["selected_alpha"]) if released else None
    sd = float(np.std(p.cate)) if released else None
    positive = released and alpha > 0
    spread = released and sd > 1e-10
    hit = identified and released and p.ate_ci_low <= target <= p.ate_ci_high
    miss = identified and released and not hit
    bounds = (extra.get("identification_bounds") or {}).get("manski_ate_bound")
    covers_truth = covers_range = False
    if not identified and bounds is not None:
        lo, hi = md["manski_ate_bounds"]
        covers_truth = bounds[0] <= target + 1e-10 and bounds[1] >= target - 1e-10
        covers_range = bounds[0] <= lo + 1e-10 and bounds[1] >= hi - 1e-10

    affected = mask(md["unsupported_q_mask"], n)
    assignment = ~mask(extra.get("query_positivity_supported"), n, default=True)
    followup = mask(extra.get("followup_unsupported_query_mask"), n)
    joint = mask(extra.get("query_joint_advisory"), n)
    either = assignment | followup
    correct = (assignment & bool(md["structural_positivity_violation"])) | (
        followup & bool(md["structural_followup_violation"])
    )
    events = {
        "studies": True,
        "identified": identified,
        "structural": not identified,
        "null": null,
        "released": released,
        "abstained": abstain,
        "withheld": withheld,
        "advisory_release": abstain and released,
        "unexplained_missing": not released and not withheld,
        "identified_abstention": identified and abstain,
        "identified_release": identified and released,
        "identified_withheld": identified and withheld,
        "identified_advisory_release": identified and released and abstain,
        "structural_withheld": not identified and withheld,
        "structural_release": not identified and released,
        "hit": hit,
        "miss": miss,
        "null_release": null and released,
        "null_hit": null and hit,
        "null_miss": null and miss,
        "open": positive or spread,
        "null_open": null and (positive or spread),
        "null_positive_alpha": null and positive,
        "null_nonconstant": null and spread,
        "structural_bound": not identified and bounds is not None,
        "covers_truth": covers_truth,
        "covers_range": covers_range,
        "affected_correct_cause": affected & correct,
        "joint_advisory": joint,
    }
    for group, patients in (("affected", affected), ("supported", ~affected)):
        events[group] = patients
        events[group + "_assignment"] = patients & assignment
        events[group + "_followup"] = patients & followup
        events[group + "_either"] = patients & either
        events[group + "_ambiguity_only"] = patients & joint & ~either

    losses = None
    if identified and released and not abstain:
        err = p.cate - t.cate_q
        scale = float(t.outcome_scale)
        losses = {
            "adjustment": abs(p.ate - target) / scale,
            "heterogeneity": rmse(err) / scale,
            "signed_error": p.ate - target,
            "pehe": rmse(err),
            "centered_pehe": float(np.std(err)),
            "constant_pehe": rmse(p.ate - t.cate_q),
            "mu0_rmse": rmse(p.mu0 - t.mu0_q),
            "mu1_rmse": rmse(p.mu1 - t.mu1_q),
        }
    record = {
        "counts": {k: int(np.count_nonzero(v)) for k, v in events.items()},
        "loss": losses,
        "ate": p.ate if released else None,
        "se": p.ate_se if released else None,
        "interval": [p.ate_ci_low, p.ate_ci_high] if released else None,
        "alpha": alpha,
        "fitted_sd": sd,
        "reason": reason,
        "bounds": bounds,
    }
    return record, events


def transitions(old, new, before, after):
    changed = {"studies": 1}
    for k, was in before.items():
        for prefix, a, b in (("lost_", was, after[k]), ("gained_", after[k], was)):
            n = int(np.count_nonzero(a & np.logical_not(b)))
            if n:
                changed[prefix + k] = n
    # A changed interval hit need not mean a different estimator decision.
    flags = (
        "abstained",
        "abstention_reason",
        "point_estimate_withheld",
        "selected_alpha",
        "identification_bounds",
    )
    indicators = (
        "open",
        "joint_advisory",
        "affected_assignment",
        "supported_assignment",
        "affected_followup",
        "supported_followup",
    )
    decision = any(
        json.dumps(old.extra.get(k), sort_keys=True)
        != json.dumps(new.extra.get(k), sort_keys=True)
        for k in flags
    )
    changed["decision_changed"] = int(
        decision or any(not np.array_equal(before[k], after[k]) for k in indicators)
    )
    same = True
    for k in POINT + ("propensity_q",):
        a, b = getattr(old, k), getattr(new, k)
        same &= (
            (a is b) if a is None or b is None else np.array_equal(a, b, equal_nan=True)
        )
    changed["prediction_changed"] = int(not same)
    return changed


def totals(cases):
    results, changes = {}, {}
    for case in cases:
        for method, r in case["methods"].items():
            results.setdefault(method, Counter()).update(r["counts"])
        for contrast, r in case["changes"].items():
            changes.setdefault(contrast, Counter()).update(r)
    return {"methods": results, "changes": changes}


def within_law(cases, added, reference):
    paired, missing = [], []
    for case in cases:
        x, y = (case["methods"][m]["loss"] for m in (added, reference))
        if x is None or y is None:
            missing.append(case["draw"])
        else:
            paired.append((x, y))
    n = len(paired)
    out = {"group": cases[0]["group"], "pairs": n, "missing_draws": missing}
    for k in ENDPOINTS:
        a = [x[k] for x, y in paired]
        b = [y[k] for x, y in paired]
        d = [u - v for u, v in zip(a, b)]
        var_mean = variance(d) / n if n >= 2 else None
        out[k] = {
            "added": fmean(a) if n else None,
            "reference": fmean(b) if n else None,
            "change": fmean(d) if n else None,
            "variance_of_mean": var_mean,
            "mcse": math.sqrt(var_mean) if n >= 2 else None,
            "lower": sum(u < v for u, v in zip(a, b)),
            "tied": sum(u == v for u, v in zip(a, b)),
            "higher": sum(u > v for u, v in zip(a, b)),
        }
    return out


def aggregate(by_law, endpoint):
    """Equal law weights even when the numbers of simultaneous releases differ."""
    rows = {k: r for k, r in by_law.items() if r["group"] in ENDPOINTS[endpoint]}
    n = len(rows)
    if not n:
        return None
    result = {
        "laws": n,
        "pairs": sum(r["pairs"] for r in rows.values()),
        "missing": sum(len(r["missing_draws"]) for r in rows.values()),
    }
    values = [r[endpoint] for r in rows.values()]
    for k in ("lower", "tied", "higher"):
        result[k] = sum(v[k] for v in values)
    for k in ("added", "reference", "change"):
        result[k] = (
            fmean(v[k] for v in values)
            if all(v[k] is not None for v in values)
            else None
        )
    variances = [v["variance_of_mean"] for v in values]
    result["mcse"] = (
        math.sqrt(math.fsum(variances)) / n if None not in variances else None
    )
    result["leave_one_out_change"] = {}
    for omitted in rows:
        others = [r[endpoint]["change"] for law, r in rows.items() if law != omitted]
        result["leave_one_out_change"][omitted] = (
            fmean(others) if others and None not in others else None
        )
    return result


def summarize(cases):
    by_law = {
        law: [c for c in cases if c["law"] == law]
        for law in sorted({c["law"] for c in cases})
    }
    comparisons = {}
    for contrast in CONTRASTS:
        added, ref = contrast.split("-")
        laws = {
            law: within_law(rows, added, ref)
            for law, rows in by_law.items()
            if rows[0]["group"] != "structural" and added in rows[0]["methods"]
        }
        if laws:
            comparisons[contrast] = {
                "by_law": laws,
                "co_primary": {
                    k: aggregate(laws, k) for k in ENDPOINTS if added != "wide"
                },
            }
    return {
        "comparisons": comparisons,
        "safety": {
            "overall": totals(cases),
            "by_law": {k: totals(v) for k, v in by_law.items()},
            "by_group": {
                g: totals(c for c in cases if c["group"] == g) for g in GROUPS
            },
        },
        "cases": cases,
    }


def recount(root):
    sys.path.insert(0, str(root))
    schema = load_module(root, "oci.swarm_pipeline.schema")
    load_module(root, "benchmarks.swarm_bench_v1.schema")
    generator = load_module(
        root, "benchmarks.swarm_bench_v1.adversarial_healthcare_r8_dgps"
    )
    base = root / "docs/swarm/round8"
    settings = json.loads((base / "lock.json").read_bytes())["settings"]
    check(set(settings) in (set(BASE), set(BASE) | {"wide"}), "method roster")
    roster, jobs = inventory(base / "evidence", settings)
    laws = sorted(
        generator.get_adversarial_healthcare_r8_sealed_eval_laws(),
        key=lambda obj: obj.law_id,
    )
    check(len(laws) == len({law.law_id for law in laws}) == 12, "law roster")
    groups, cases = Counter(), []
    for law in laws:
        name = law.law_id
        for i in range(8):
            row = roster.pop((name, i))
            study, truth = law.sample_draw(i)
            study.validate()
            md = truth.metadata
            group = md["evaluation_group"]
            check(
                md["law_id"] == name
                and md["family_id"] == row["family"]
                and group == row["group"]
                and md["split"] == "sealed_eval"
                and truth.tier == "adv_r8_sealed"
                and truth.study_id == study.study_id == row["study_id"],
                f"labels {name} {i}",
            )
            check(study.input_digest() == row["original"], f"original {name} {i}")
            key = replace(
                study,
                study_id="study",
                manual_feature_names=tuple(
                    f"column_{j}" for j in range(study.d_manual)
                ),
            ).input_digest()
            check(key == row["key"], f"stripped input {name} {i}")
            scale, target = float(truth.outcome_scale), float(truth.ate_pop)
            check(
                math.isfinite(scale)
                and scale > 0
                and math.isfinite(target)
                and truth.n_q == study.n_q
                and np.shape(truth.cate_q) == (study.n_q,)
                and bool(md["identifiable"]) == (group != "structural")
                and (not truth.is_exact_zero_effect or target == 0),
                f"truth {name} {i}",
            )
            if i == 0:
                groups[group] += 1
                constants = group, scale, target
            check(constants == (group, scale, target), f"law constants {name} {i}")
            case = {
                "law": name,
                "draw": i,
                "group": group,
                "outcome": study.outcome_type,
                "scale": scale,
                "target": target,
                "true_sd": float(np.std(truth.cate_q)),
                "range": list(map(float, md["manski_ate_bounds"]))
                if group == "structural"
                else None,
                "assignment_gap": bool(md["structural_positivity_violation"]),
                "followup_gap": bool(md["structural_followup_violation"]),
                "methods": {},
                "changes": {},
            }
            predictions, events = {}, {}
            for method in modes(group, settings):
                path, retry = jobs.pop((key, method))
                p, oof = prediction(
                    path,
                    schema.CausalPrediction,
                    study,
                    truth,
                    key,
                    method,
                    settings[method],
                )
                predictions[method] = p
                record, events[method] = describe(truth, p)
                case["methods"][method] = dict(record, failed_first=retry, oof_rmse=oof)
            for contrast in CONTRASTS:
                added, ref = contrast.split("-")
                if added in predictions:
                    case["changes"][contrast] = transitions(
                        predictions[ref], predictions[added], events[ref], events[added]
                    )
            cases.append(case)
    check(
        groups == GROUPS and not jobs and not roster, "unreconciled laws or predictions"
    )
    report = summarize(cases)
    report["frozen_sha256"] = sha(base / "evidence/frozen.json")
    report["lock_sha256"] = sha(base / "lock.json")
    report["notes"] = [
        "Contrasts subtract reference from added. Lower is better. Exact ties use unrounded scaled losses.",
        "Only simultaneous identifiable non-abstentions contribute. A law with zero pairs makes the aggregate undefined.",
        "MCSE requires at least two pairs per law. Other diagnostics use original outcome units.",
        "Hits and misses count released identifiable points including advisory releases.",
        "Affected, supported and joint advisory counts use query patients. Other counts use studies.",
        "Lost and gained events compare the same study or patient. Absent transition counts are zero.",
        "Bounds allow 1e-10 absolute tolerance. A positive selected coefficient or fitted SD over 1e-10 opens the gate.",
    ]
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    output = Path(sys.argv[2])
    if output.exists():
        raise FileExistsError(output)
    encoded = json.dumps(
        recount(Path(sys.argv[1]).resolve()), allow_nan=False, sort_keys=True, indent=2
    )
    with output.open("x", encoding="utf-8") as f:
        f.write(encoded + "\n")
