"""Check the development ledger in the locked source export and print its tables.

No fitting, private imports, or execution of earlier pilot source. This checks
pairing, factual inputs and summaries. The development records are not a
substitute for the locked trial's retained prediction arrays.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import sys
from itertools import product
from pathlib import Path
from statistics import mean

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]
sys.path.insert(0, str(ROOT))

from scripts.swarm import round8_development as dev
from scripts.swarm import round8_preflight as pf
from scripts.swarm import round8_probes as probes
from scripts.swarm import round8_safeguards as guards
from scripts.swarm import round8_width as width
from scripts.swarm.round8_evidence import WORKER, WORKER_PATHS
from scripts.swarm.round8_factual import BASE, SEED, SETTINGS, fingerprint, require, sha


def read(name):
    return json.loads((DOC / "public" / name).read_bytes())


def sources():
    archive = json.loads(
        lzma.decompress((DOC / "public/pilot_sources.json.xz").read_bytes())
    )
    blobs = archive["replacements"]
    runs = archive["runs"]
    require(
        set(runs)
        == {"pf1", "enc1", "reg", "wide1", "wide2", "wide3", "sweep2", "sweep3"},
        "Wrong pilot roster",
    )
    require(
        {hashlib.sha256(src.encode()).hexdigest() for src in blobs.values()}
        == set(blobs),
        "Wrong overlay digest",
    )
    expected = {p.relative_to(ROOT).as_posix() for p in (ROOT / "oci").rglob("*.py")}
    for name, run in runs.items():
        fs = run["files"]
        require(fingerprint(fs) == run["source_id"], name)
        require(
            {p for p in fs if p.startswith("oci/")} == expected - set(run["omit"]), name
        )
        require(set(run["changed"]) <= set(fs), name)
        for p, h in fs.items():
            path = ROOT / p
            require(path.resolve().is_relative_to(ROOT), p)
            if p in run["changed"]:
                require(
                    run["changed"][p] == h
                    and hashlib.sha256(blobs[h].encode()).hexdigest() == h,
                    p,
                )
            else:
                require(sha(path) == h, p)
    # The first encounter driver passes a module constant to every fit.
    # It predates the per-row seed field. Verify that constant in the
    # archived sources rather than adding a field to the original records.
    for file_name, snippet in (
        ("round8_development.py", ".fit_predict(s, seed=SEED)"),
        ("round8_factual.py", "SEED = common.SEED\n"),
        ("round7_factual.py", "SEED = 0\n"),
    ):
        key = f"scripts/swarm/{file_name}"
        digest = runs["enc1"]["files"][key]
        text = blobs[digest] if digest in blobs else (ROOT / key).read_text()
        require(SEED == 0 and snippet in text, "Unverified initial seed")
    return {key: run["source_id"] for key, run in runs.items()}


def worker(model, initial=False):
    rows = read("initial_workers.json" if initial else "worker_checks.json")
    require([(r["case"], r["method"]) for r in rows] == list(pf.JOBS), "Worker roster")
    files = {k: sha(ROOT / k) for k in WORKER_PATHS}
    if initial:
        archive = json.loads(
            lzma.decompress((DOC / "public/pilot_sources.json.xz").read_bytes())
        )
        prior = archive["runs"]["pf1"]["files"]
        files = {k: prior[k] for k in files}
    for r in rows:
        receipt = r["receipt"]
        m = r["method"]
        require(
            r["worker"] == fingerprint(files) and receipt["executed"] == files[WORKER],
            m,
        )
        require(r["key"] == pf.study(r["case"]).input_digest() == receipt["input"], m)
        require(receipt["payload"] == r["input_bytes"] and receipt["method"] == m, m)
        require(receipt["seed"] == SEED and receipt["settings"] == SETTINGS[m], m)
        require(
            receipt["imports"]
            and all(files[k] == v for k, v in receipt["imports"].items())
            and receipt["forbidden_events"] == [],
            m,
        )
        require(r["encoder"]["text"] == model, m)
    require(
        rows[0]["input_bytes"] == rows[1]["input_bytes"], "Different mixed examples"
    )


def encounters(ids):
    initial = read("initial_encounter.json")
    final = read("development.json")
    expected = list(product(dev.CASES, range(3), dev.MODES))
    stamp = dev.source_id()
    facts = {}
    for case, draw in product(dev.CASES, range(3)):
        s, ate, *_ = dev.example(case, draw)
        facts[case, draw] = (s.input_digest(), ate)
    for rows, source in [(initial, ids["enc1"]), (final, stamp)]:
        require(
            [(r["case"], r["draw"], r["mode"]) for r in rows] == expected,
            "Wrong development pairs",
        )
        for r in rows:
            require(
                r["source"] == source
                and ("seed" not in r if rows is initial else r["seed"] == SEED)
                and r["settings"] == {**BASE, "encounter_mode": r["mode"]},
                "Development settings",
            )
            require(
                facts[r["case"], r["draw"]] == (r["input"], r["ate_target"]),
                "Development input",
            )
            require(
                not r["abstained"] and r["abs_ate"] == abs(r["ate"] - r["ate_target"]),
                "Development point",
            )
    print("## Public encounter contrasts")
    print()
    print(
        "Means over three draws. Counts of hits and warnings sum over draws. Errors for deletion use the observable target. Stress uses the full target."
    )
    print()
    print(
        "| Example | Mode | ATE error | PEHE | Arm RMSE | Propensity RMSE | Stress PEHE | Hits | Warnings |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for case, m in product(dev.CASES, dev.MODES):
        rows = [r for r in final if r["case"] == case and r["mode"] == m]

        def scores(k, rows=rows):
            return mean(r.get("observed_" + k, r[k]) for r in rows)

        line = [f"{scores(k):.4f}" for k in ("abs_ate", "pehe", "arm_rmse", "e_rmse")]
        line.append(
            f"{mean(r['pehe'] for r in rows):.4f}" if case == "deletion" else "–"
        )
        print(
            "|",
            case,
            "|",
            m,
            "|",
            " | ".join(line),
            "|",
            sum(r["hit"] for r in rows),
            "|",
            sum(r["n_flags"] for r in rows),
            "|",
        )
    print()
    keys = ("ate", "pred_sd", "pehe", "arm_rmse", "e_rmse", "hit", "n_flags")
    changed = sum(
        any(a[k] != b[k] for k in keys) for a, b in zip(initial, final, strict=True)
    )
    print(
        f"Among 84 fits, {changed} had a change in a shared score at stored precision and {sum(a['prediction'] != b['prediction'] for a, b in zip(initial, final, strict=True))} had a changed prediction digest. Shared scores include signed estimates, prediction SD, full-target PEHE, arm and propensity RMSE, interval hits and warning counts."
    )
    print()


def print_width(rows, cases, name):
    print("##", name)
    print()
    print(
        "Six draws per row. Each pair shows off / wide. Errors are means, counts are sums. Arm and propensity RMSE use query patients."
    )
    print()
    print(
        "| Example | Extra | PEHE | ATE error | Arm RMSE | Propensity RMSE | Hits | Openings |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    activity = []
    for case, extra in product(cases, width.EXTRAS):
        pair = [
            [rows[f"{case}.{draw}.{extra}.{m}"] for draw in width.DRAWS]
            for m in width.ARMS
        ]
        stats = [
            " / ".join(f"{mean(r[k] for r in series):.4f}" for series in pair)
            for k in ("pehe", "abs_ate", "arm_rmse", "e_rmse")
        ]
        stats += [
            " / ".join(str(sum(r[k] for r in series)) for series in pair)
            for k in ("hit", "open")
        ]
        print("|", case, "|", extra, "|", " | ".join(stats), "|")
        folds = [f for r in pair[1] for f in r["screen"]]
        require(
            len(folds) == 30 and all(0 < f["selected"] <= f["input"] for f in folds),
            "Invalid screen activity",
        )
        counts = sum(f["selected"] < f["input"] for f in folds)
        kept = f"{mean(f['selected'] for f in folds):.1f}"
        matrix = [
            " / ".join(f"{mean(r[k] for r in series):.4f}" for series in pair)
            for k in ("arm_oof", "e_oof")
        ]
        win = [
            " / ".join(
                str(sum((b[k] - a[k]) * sign < 0 for a, b in zip(*pair, strict=True)))
                for sign in (1, -1)
            )
            for k in ("pehe", "abs_ate")
        ]
        activity.append([case, extra, counts, kept, *matrix, *win])
    print()
    print(
        "The next table counts reductions across 30 outer folds and averages the number of retained columns. Both out-of-fold errors show off / wide. The last columns count strictly better / worse draws for wide, omitting exact ties."
    )
    print()
    print(
        "| Example | Extra | Reduced | Retained | OOF arms | OOF propensity | PEHE | ATE error |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in activity:
        print("|", " | ".join(map(str, row)), "|")


def widths(ids):
    facts = {}
    for case, draw, extra in product(width.CASES, width.DRAWS, width.EXTRAS):
        s, ate, *_ = width.example(case, draw, extra)
        facts[case, draw, extra] = (s.input_digest(), ate)
    for name, cases in (("sweep2", width.CASES[:-1]), ("sweep3", width.CASES)):
        expected = {job for job, (case, *_) in width.JOBS.items() if case in cases}
        raw = read(name + ".json")
        rows = {r["job"]: r for r in raw}
        require(
            len(raw) == len(expected) and expected == set(rows), "Wrong sweep roster"
        )
        for job, r in rows.items():
            case, draw, extra, m = width.JOBS[job]
            require(
                r["source"] == ids[name]
                and r["settings"] == width.settings(m)
                and r["seed"] == SEED,
                job,
            )
            require(facts[case, draw, extra] == (r["input"], r["target"]), job)
            require(
                not r["abstained"]
                and not r["withheld"]
                and r["abs_ate"] == abs(r["ate"] - r["target"]),
                job,
            )
            require(r["open"] == (r["alpha"] > 0 or r["pred_sd"] > 1e-10), job)
        if name == "sweep3":
            print()
        print_width(
            rows,
            cases,
            {"sweep2": "First joint screen", "sweep3": "Revised joint screen"}[name],
        )


def noise(ids):
    public = read("probes.json")
    summary = probes.validate_public(public)
    pilots = read("pilot_noise.json")
    keys = list(product(("wide1", "wide2", "wide3"), range(5)))
    require([(r["name"], r["result"]["seed"]) for r in pilots] == keys, "Noise pilots")
    require(all(r["source"] == ids[r["name"]] for r in pilots), "Noise source")
    checks = guards.validate_safeguards(read("safeguards.json"))
    print("# Development tables")
    print()
    print(
        "The [public ledger](development.md) gives methods, targets and interpretation. All results concern synthetic examples exposed to development."
    )
    print()
    print("## Added noise")
    print()
    print(
        "Each row summarizes five paired draws. ATE error here uses the query average. The last column gives all ratios in seed order. The protocol requires every draw to pass."
    )
    print()
    print(
        "| Fit | Passed | Clean PEHE | Noisy PEHE | Clean ATE error | Noisy ATE error | PEHE ratios |"
    )
    print("|---|---:|---:|---:|---:|---:|---|")
    for m in ("wide1", "wide2", "wide3", *SETTINGS):
        rs = [r["result"] for r in pilots if r["name"] == m] or [
            r["details"]["per_seed"][0]
            for r in public["results"]
            if r["job"].startswith(m + ".noise_")
        ]
        require([r["seed"] for r in rs] == list(range(5)), m)
        for r in rs:
            ratio = r["pehe_noisy"] / max(r["pehe_clean"], 1e-6)
            ate_ok = r["ate_err_noisy"] <= max(
                3.5 * r["eif_se_n"], 1.5 * r["ate_err_clean"] + 0.08
            )
            require(
                ratio == r["pehe_degradation_ratio"]
                and r["passed"] == (ratio <= 1.25 and ate_ok),
                m,
            )
        vals = [
            f"{mean(r[k] for r in rs):.4f}"
            for k in ("pehe_clean", "pehe_noisy", "ate_err_clean", "ate_err_noisy")
        ]
        print(
            "|",
            m,
            "|",
            sum(r["passed"] for r in rs),
            "|",
            " | ".join(vals),
            "|",
            ", ".join(f"{r['pehe_degradation_ratio']:.3f}" for r in rs),
            "|",
        )
    print()
    print("## Other public checks")
    print()
    print(
        f"- Safeguards passed in {sum(v == 'passed' for v in checks['results'].values())} cases out of {len(checks['roster'])}."
    )
    for m, detail in summary.items():
        other = [k for k in detail["failed"] if not k.startswith("noise_")]
        print(
            f"- {m} passed {8 - len(other)} of the eight remaining checks."
            + (" Failures included " + ", ".join(other) + "." if other else "")
        )
    print()


if __name__ == "__main__":
    ids = sources()
    for initial in (True, False):
        worker(read("probes.json")["model"], initial)
    noise(ids)
    encounters(ids)
    widths(ids)
