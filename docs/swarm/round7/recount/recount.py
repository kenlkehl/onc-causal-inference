"""Independent read-only Round 7 recount. Invoke only after official scoring.

Requires a clean generator source export and a repository containing the frozen
evidence and public checks. No estimator, coordinator or scorer imports.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

METHODS = ("reference", "candidate")
DOC = Path("docs/swarm/round7")
EPS = 1e-10


def check(ok, where):
    if not ok:
        raise ValueError(where)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def native(x):
    """Recreate the canonical truth fingerprint, including tagged missing data."""
    if isinstance(x, np.ndarray):
        return native(x.tolist())
    if isinstance(x, np.generic):
        return native(x.item())
    if isinstance(x, dict):
        return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [native(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return {"$float": str(x)}
    return x


def targets(source, seal):
    sys.path.insert(0, str(source))
    from benchmarks.swarm_bench_v1 import adversarial_healthcare_r7_dgps as gen

    check(Path(gen.__file__).resolve().is_relative_to(source), "generator source")
    manifest = gen.compute_r7_sealed_eval_manifest()["manifest_sha256"]
    check(manifest == seal["lock"]["manifest"], "generator manifest")
    roster = {(r["law"], r["draw"]): r for r in seal["roster"]}
    check(len(roster) == len(seal["roster"]) == 50, "roster")
    check(len({r["key"] for r in roster.values()}) == 50, "input uniqueness")
    laws = list(gen.get_adversarial_healthcare_r7_sealed_eval_laws())
    check(len(laws) == len({law.law_id for law in laws}) == 10, "laws")
    for law in sorted(laws, key=lambda x: x.law_id):
        for draw in range(5):
            spec = roster.pop((law.law_id, draw))
            study, t = law.sample_draw(draw)
            anon = dataclasses.replace(
                study,
                study_id="study",
                manual_feature_names=tuple(
                    f"column_{i}" for i in range(study.d_manual)
                ),
            )
            raw = json.dumps(
                native(dataclasses.asdict(t)),
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode()
            check(
                digest(raw) == spec["target"]
                and study.input_digest() == spec["original"]
                and anon.input_digest() == spec["key"]
                and t.metadata["evaluation_group"] == spec["group"]
                and t.metadata["law_id"] == law.law_id,
                (law.law_id, draw),
            )
            yield spec, t


def evidence(root, settings):
    frozen = json.loads((root / "frozen.json").read_bytes())["files"]

    def verified(name):
        file = root / name
        check(file.is_file() and not file.is_symlink(), name)
        raw = file.read_bytes()
        check(digest(raw) == frozen[name], name)
        return json.loads(raw)

    seal = verified("seal.json")
    jobs = verified("jobs.json")
    authorized = verified("authorization.json")["jobs"]
    check(len(jobs) == len(authorized) == 100, "job count")
    expected = {(s["key"], m): s["payload"] for s in seal["roster"] for m in METHODS}
    files = {}
    for i, record in enumerate(jobs):
        j, rec = record["job"], record["receipt"]
        k, m = j["key"], j["method"]
        check([k, m] == authorized[i] and (k, m) in expected and (k, m) not in files, i)
        name = f"predictions/{i:03}_{m}.npz"
        check(
            j["status"] == 0
            and (k, m) == (rec["input"], rec["method"])
            and rec["payload"] == expected[k, m]
            and rec["seed"] == 0
            and rec["settings"] == settings[m]
            and frozen[name] == rec["prediction"] == j["files"]["p.npz"],
            name,
        )
        files[k, m] = root / name, frozen[name]
    check(files.keys() == expected.keys(), "incomplete jobs")
    return seal, files


def read_npz(file, sha, k, method, settings, n):
    check(file.is_file() and not file.is_symlink(), file)
    with file.open("rb") as stream:
        check(digest(stream.read()) == sha, file)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as z:
            check(len(z.files) == len(set(z.files)), file)
            meta = json.loads(z["meta"].item())
            check(
                meta["input"] == k
                and meta["method"] == method
                and meta["seed"] == 0
                and meta["settings"] == settings,
                file,
            )
            a = {f: z[f] for f in ("mu0", "mu1", "cate", "scalars")}
    for f, array in a.items():
        check(
            array.dtype == np.float64 and array.shape == (4 if f == "scalars" else n,),
            f,
        )
    return meta["extra"], a


def warnings(e, n):
    def mask(d, key, default=False):
        if d.get(key) is None:
            return np.full(n, default)
        v = np.asarray(d[key])
        check(v.dtype == bool and v.shape == (n,), key)
        return v

    assignment = ~mask(e, "query_positivity_supported", True)
    followup = mask(e, "followup_unsupported_query_mask")
    joint = mask(e, "query_joint_warning")
    screen = e.get("support_screen") or {}
    aa = mask(screen.get("lexical") or {}, "query_ambiguous") | mask(
        screen.get("factors") or {}, "query_ambiguous"
    )
    fa = mask(e.get("followup_support") or {}, "query_ambiguous")
    check(
        not ((aa & ~joint) | (joint & ~assignment) | (fa & ~followup)).any(),
        "warning sources",
    )
    return assignment, followup, aa, fa


def measure(t, e, a):
    md = t.metadata
    structural = not md["identifiable"]
    null = bool(t.is_exact_zero_effect and not structural)
    target, scale = float(t.ate_pop), float(t.outcome_scale)
    check(scale > 0 and math.isfinite(scale), "scale")
    abstain, withheld = e["abstained"], e["point_estimate_withheld"]
    check(type(abstain) is type(withheld) is bool, "flags")
    point, se, lo, hi = map(float, a["scalars"])
    released = math.isfinite(point)
    suppressed = bool(
        abstain
        and withheld
        and e.get("abstention_reason")
        and all(np.isnan(v).all() for v in a.values())
    )
    check(released or suppressed, "incomplete withholding")
    row = {
        "released": released,
        "suppressed": suppressed,
        "advisory": released and abstain,
        "eligible": released and not abstain and not withheld,
        "reason": e.get("abstention_reason"),
    }
    if released:
        alpha = e["selected_alpha"]
        check(
            all(np.isfinite(v).all() for v in a.values())
            and se >= 0
            and lo <= hi
            and math.isfinite(alpha)
            and alpha >= 0,
            "invalid release",
        )
        err = a["cate"] - t.cate_q
        pehe = math.sqrt(np.square(err).mean())
        sd = statistics.pstdev(a["cate"].tolist())
        row.update(
            point=point,
            interval=[lo, hi],
            hit=lo <= target <= hi,
            ate_error=abs(point - target),
            pehe_raw=pehe,
            ate=abs(point - target) / scale,
            pehe=pehe / scale,
            alpha=alpha,
            cate_sd=sd,
        )
        if null:
            row.update(
                null_miss=not lo <= 0 <= hi,
                gate=alpha > 0,
                varying=sd > EPS,
                null_open=alpha > 0 or sd > EPS,
            )
    if structural:
        bounds = e.get("manski_ate_bound")
        nested = (e.get("identification_bounds") or {}).get("manski_ate_bound")
        if bounds is None:
            bounds = nested
        if nested is not None:
            check(np.allclose(bounds, nested, rtol=0, atol=1e-9), "inconsistent bounds")
        low, high = map(float, md["manski_ate_bounds"])
        row.update(bounds=bounds, contains_range=False, contains_truth=False)
        if bounds is not None:
            l, h = map(float, bounds)
            check(math.isfinite(l) and math.isfinite(h) and l <= h, "invalid bounds")
            row.update(
                contains_range=l <= low + EPS and h >= high - EPS,
                contains_truth=l - EPS <= target <= h + EPS,
            )
    u = np.asarray(md["unsupported_q_mask"])
    check(u.dtype == bool and u.shape == (t.n_q,), "support truth")
    assignment, followup, aa, fa = warnings(e, t.n_q)
    w = assignment | followup
    correct = (
        assignment & bool(md.get("structural_positivity_violation"))
        | followup & bool(md.get("structural_followup_violation"))
    ) & u
    row.update(
        tp=int((u & w).sum()),
        fn=int((u & ~w).sum()),
        fp=int((~u & w).sum()),
        tn=int((~u & ~w).sum()),
        correct_tp=int(correct.sum()),
        ambiguous=int((aa | fa).sum()),
        assignment_ambiguous=int(aa.sum()),
        followup_ambiguous=int(fa.sum()),
        assignment=int(assignment.sum()),
        followup=int(followup.sum()),
    )
    return row, w, correct


def compare(spec, t, predictions):
    md = t.metadata
    ident = bool(md["identifiable"])
    null = bool(ident and t.is_exact_zero_effect)
    (r, rw, rc), (c, cw, cc) = (measure(t, *predictions[m]) for m in METHODS)
    u = np.asarray(md["unsupported_q_mask"])
    delta = {
        "lost_combined": int((u & rw & ~cw).sum()),
        "recovered": int((u & ~rw & cw).sum()),
        "lost_correct": int((rc & ~cc).sum()),
        "recovered_correct": int((~rc & cc).sum()),
        "new_false": int((~u & ~rw & cw).sum()),
        "cleared_false": int((~u & rw & ~cw).sum()),
        "lost_hit": bool(ident and r.get("hit") and c.get("hit") is False),
        "new_structural_release": not ident and c["released"] and not r["released"],
        "new_suppression": ident and c["suppressed"] and not r["suppressed"],
        "new_advisory": ident and c["advisory"] and not r["advisory"],
    }
    for event in ("null_open", "null_miss"):
        delta["new_" + event] = bool(c.get(event) and not r.get(event))
    return {
        "law": spec["law"],
        "draw": spec["draw"],
        "group": spec["group"],
        "key": spec["key"],
        "identifiable": ident,
        "null": null,
        "scale": float(t.outcome_scale),
        "target": float(t.ate_pop),
        "compatible": md.get("manski_ate_bounds"),
        "n": t.n_q,
        "reference": r,
        "candidate": c,
        "paired": delta,
    }


def primary(rows, loss):
    eligible = [
        x
        for x in rows
        if x["identifiable"]
        and x["group"] != "control"
        and (loss == "ate" or x["group"] == "powered")
    ]
    laws, means, variance = {}, [], Fraction()
    enough = True
    for law in sorted({x["law"] for x in eligible}):
        block = [x for x in eligible if x["law"] == law]
        pairs = [
            tuple(Fraction(x[m][loss]) for m in METHODS)
            for x in block
            if all(x[m]["eligible"] for m in METHODS)
        ]
        n = len(pairs)
        info = laws[law] = {"pairs": n, "planned": len(block)}
        if not n:
            continue
        delta = [c - r for r, c in pairs]
        values = tuple(statistics.mean(v) for v in zip(*pairs))
        means.append(values)
        info.update(
            reference=float(values[0]),
            candidate=float(values[1]),
            change=float(statistics.mean(delta)),
            sd=None,
        )
        if n < 2:
            enough = False
        else:
            var = statistics.variance(delta)
            info["sd"] = math.sqrt(var)
            variance += var / n
    total = sum(v["pairs"] for v in laws.values())
    out = {
        "laws": laws,
        "pairs": total,
        "planned": len(eligible),
        "represented": len(means),
        "complete": total == len(eligible),
        "improved": False,
        "mcse": None,
    }
    if means:
        r, c = (statistics.mean(v) for v in zip(*means))
        out.update(
            reference=float(r), candidate=float(c), change=float(c - r), improved=c < r
        )
        if enough:
            out["mcse"] = math.sqrt(variance) / len(means)
    return out


def totals(rows):
    fields = ["released", "suppressed", "advisory", "eligible", "hit", "null_open", "gate", "varying", "null_miss", "contains_range", "contains_truth", "tp", "fn", "fp", "tn", "correct_tp", "ambiguous", "assignment", "followup", "assignment_ambiguous", "followup_ambiguous"]
    out = {"draws": len(rows), "patients": sum(x["n"] for x in rows)}
    for method in METHODS:
        out[method] = {k: sum(x[method].get(k, 0) for x in rows) for k in fields}
    out["paired"] = {k: sum(x["paired"][k] for x in rows) for k in rows[0]["paired"]}
    return out


def report(rows, failed):
    check(
        Counter(x["group"] for x in rows)
        == {"null": 10, "powered": 15, "weak": 5, "structural": 10, "control": 10},
        "study groups",
    )
    check(sum(x["null"] for x in rows) == 15, "nulls")
    groups = {
        "all": rows,
        "identifiable": [x for x in rows if x["identifiable"]],
        "structural": [x for x in rows if not x["identifiable"]],
        "null": [x for x in rows if x["null"]],
    }
    sums = {g: totals(block) for g, block in groups.items()}
    by_law = {
        l: totals([x for x in rows if x["law"] == l]) for l in {x["law"] for x in rows}
    }
    scores = {loss: primary(rows, loss) for loss in ("ate", "pehe")}
    check(
        (scores["ate"]["planned"], scores["pehe"]["planned"]) == (30, 15),
        "denominators",
    )
    counts = sums["all"]["paired"]
    original = [
        k
        for k in (
            "new_suppression",
            "new_advisory",
            "lost_hit",
            "new_null_open",
            "new_null_miss",
            "new_structural_release",
            "lost_combined",
        )
        if counts[k]
    ]
    for loss, data in scores.items():
        if not data["complete"]:
            original.append(loss + "_incomplete")
        if not data["improved"]:
            original.append(loss + "_not_improved")
    for k in ("suppressed", "contains_range"):
        if sums["structural"]["candidate"][k] != 10:
            original.append("structural_" + k)
    if failed["candidate"]:
        original.append("public_checks")
    strict = original + [k for k in ("lost_correct", "new_false") if counts[k]]
    return {
        "primary": scores,
        "totals": sums,
        "by_law": by_law,
        "public_failed": failed,
        "original_vetoes": original,
        "strict_vetoes": strict,
        "original_pass": not original,
        "strict_pass": not strict,
        "draws": rows,
    }


def public_failures(data):
    """Recount every recorded acceptance outcome. No new probe executions."""
    keys = ["swap", "affine", "coding", "batch", "null", "text", "small", "rmst"] + [
        f"noise_{i}" for i in range(5)
    ]
    expected = {f"{m}.{k}" for m in METHODS for k in keys}
    failed = {m: [] for m in METHODS}
    for r in data["results"]:
        expected.remove(r["job"])
        m, k = r["job"].split(".")
        check(
            r["settings"] == data["settings"][m] and r["source"] == data["source"],
            r["job"],
        )
        d = r["details"]
        if k.startswith("noise_"):
            (v,) = d["per_seed"]
            check(v["seed"] == int(k[-1]) and d["p_noise_added"] == 200, k)
            ok = v["pehe_noisy"] / max(1e-6, v["pehe_clean"]) <= 1.25 and v[
                "ate_err_noisy"
            ] <= max(3.5 * v["eif_se_n"], 1.5 * v["ate_err_clean"] + 0.08)
        elif k == "rmst":
            ok = max(d["swap_norm_err"], d["horizon_scale_norm_err"]) <= 0.002
        elif k == "text":
            ok = d["note_order_max_err"] <= 0.0001 and d["boilerplate_shift"] <= 0.05
        elif k == "small":
            ok = all(
                d[g]["coh"] < 1e-8 and d[g]["ate_err"] <= max(v, 4.5 * d[g]["eif_se_n"])
                for g, v in (("binary", 0.25), ("continuous", 1.2))
            )
        elif k == "null":
            gap = abs(d["conf_null_pos"]["ate"] - d["conf_null_rev"]["ate"])
            ok = gap <= 0.075 and all(
                abs(d[g]["ate"]) <= max(0.065, 3.2 * d[g]["eif_se_n"])
                and d[g]["false_het_sd"] <= 0.06
                for g in (
                    "rct_null",
                    "conf_null_pos",
                    "conf_null_rev",
                    "prog_pair_null",
                )
            )
        else:
            tol = {"swap": 0.001, "affine": 0.002, "coding": 0.002, "batch": 1e-6}[k]
            ok = max(d["by_outcome" if k == "swap" else "components"].values()) <= tol
        check(ok is r["passed"], r["job"])
        if not ok:
            failed[m].append(k)
    check(not expected, "missing probes")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--after-scoring", action="store_true", required=True)
    args = parser.parse_args()
    check(sys.flags.isolated and sys.dont_write_bytecode, "invoke python -I -B")
    source, repo = args.source.resolve(), args.repo.resolve()
    check(source != repo, "supply a separate source export")
    public = DOC / "public/probes.json"
    raw = (repo / public).read_bytes()
    probes = json.loads(raw)
    failed = public_failures(probes)
    settings = probes["settings"]
    seal, files = evidence(repo / DOC / "evidence", settings)
    if str(public) in seal["files"]:
        check(seal["files"][str(public)] == digest(raw), "public check digest")
    rows = []
    for spec, t in targets(source, seal):
        k = spec["key"]
        predictions = {
            m: read_npz(*files[k, m], k, m, settings[m], t.n_q) for m in METHODS
        }
        rows.append(compare(spec, t, predictions))
    print(
        json.dumps(
            native(report(rows, failed)), sort_keys=True, allow_nan=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
