"""Read-only, post-scoring support diagnostics for the Round 8 report.

Requires the matching prediction export. This does not fit a predictor, select
a rule or rescore a comparison. Use the published reader to verify scores.
"""

import json
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.swarm_bench_v1 import adversarial_healthcare_r8_dgps as design
from oci.swarm_pipeline.encounter_features import _channels, _raw
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory

MODES = ("off", "presence", "bag", "sequence")


def require(value):
    if not value:
        raise ValueError("Unexpected archive or design")


def equivalent(law):
    # One service date differs. All visits are known before treatment.
    def patient(day):
        visits = tuple(
            PatientEncounter(d, "office", (code,), ("99213",), d)
            for d, code in (
                (-130, "M54.50"),
                (day, "J44.1"),
                (-45, "J44.1"),
                (-10, "M54.50"),
            )
        )
        return PatientHistory(encounters=visits)

    charts = [patient(-100), patient(-80)]
    for h in charts:
        h.validate()
    terms = sorted(
        {
            (k, code)
            for h in charts
            for v in h.encounters
            for k, s in enumerate(_channels(v))
            for code in s
        }
    )
    for mode in MODES[1:]:
        l, r = _raw(charts, mode, () if mode == "presence" else tuple(terms))
        np.testing.assert_equal(l, r)
    t = design._population(law)
    manual = np.zeros(24)
    manual[design._AGE] = 60
    cells = [design._read_record("pulmonary", manual, h) for h in charts]
    require(cells == [(0, 0, 2, 1), (0, 0, 2, 2)])
    prop = [t.prop[(t.x == x).all(axis=1)].item() for x in cells]
    np.testing.assert_allclose(prop, [0.49, 0])
    print(
        f"Moving this one encounter changes the assignment probability from {prop[0]:.2f} to {prop[1]:.2f} but leaves **all raw encounter features identical** even if every available term survives selection. The count, latest age of each term, mean positions, last gap, span, recent fraction and persistence are unchanged. No downstream learner using only this map and the other unchanged channels can distinguish these two patients. This is a counterexample to exact recovery of the rule. It does not measure the frequency or explain all the misses."
    )


def records(folder, summary):
    root = folder / "evidence"
    frozen = (root / "frozen.json").read_bytes()
    require(sha256(frozen).hexdigest() == summary["frozen_sha256"])
    files = json.loads(frozen)["files"]

    def verified(name):
        p = root / name
        require(sha256(p.read_bytes()).hexdigest() == files[name])
        return p

    seal = json.loads(verified("seal.json").read_bytes())
    by_key = {r["key"]: r for r in seal["roster"]}
    jobs = json.loads(verified("jobs.json").read_bytes())
    selected = {}
    for j, job in enumerate(jobs):
        key, mode = job["job"]["key"], job["job"]["method"]
        row = by_key[key]
        if row["family"] not in ("pulmonary", "cardiac"):
            continue
        name = f"predictions/{j:03}_{mode}.npz"
        with np.load(verified(name), allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            require(meta["input"] == key and meta["method"] == mode)
            selected[row["law"], row["draw"], mode] = (
                row,
                meta["extra"],
                z.get("propensity_q"),
            )
    require(len(selected) == 128)
    return selected


def assess(law, archive):
    key = law.law_id
    cells = []
    for i in range(8):
        s, t = law.sample_draw(i)
        require(s.input_digest() == archive[key, i, "off"][0]["original"])
        target = np.array(
            [
                sum(
                    "J44.1" in (v.icd10cm or ()) and v.day > -90
                    for v in h.encounters or ()
                )
                >= 2
                for h in s.histories_q
            ]
        )
        p = 0.0 if key == "r8_winter_policy" else 0.022
        np.testing.assert_equal(target, np.isclose(t.prop_q, p, rtol=0, atol=1e-8))
        if p == 0:
            np.testing.assert_equal(target, t.metadata["unsupported_q_mask"])
        cells.append(target)
    for m in MODES:
        r = [archive[key, i, m] for i in range(8)]
        q = np.concatenate([x[2][mask] for x, mask in zip(r, cells, strict=True)])
        diag = [x[1] for x in r]
        flagged = sum(
            (mask & ~np.asarray(x["query_positivity_supported"])).sum()
            for x, mask in zip(diag, cells, strict=True)
        )
        low = sum(x["n_clipped_low_ctx"] for x in diag)
        empty = sum(x["observed_empty_arm_present"] for x in diag)
        held = sum(x["point_estimate_withheld"] for x in diag)
        print(
            f"| {key[3:]} | {m} | {len(q)} | {p:.3f} | {np.mean(q):.3f} | {np.min(q):.3f} | {flagged} | {low} | {empty} | {held} |"
        )


def cardiac(archive):
    for key in ("r8_home_register", "r8_home_transfer"):
        for m in MODES:
            diag = [archive[key, i, m][1] for i in range(8)]
            counts = Counter()
            widths = []
            flagged = [0, 0]
            for a in diag:
                held = a["point_estimate_withheld"]
                flagged[int(held)] += a["n_followup_unsupported_queries"]
                if held:
                    lo, hi = a["identification_bounds"]["manski_ate_bound"]
                    widths.append(hi - lo)
                    reasons = {
                        h["trigger"]
                        for h in a["conditional_support_diag"]["failed_leaves"]
                    }
                    counts.update(reasons)
            avg = f"{fmean(widths):.2f}" if widths else "—"
            print(
                f"| {key[3:]} | {m} | {len(widths)} | {counts['direct_risk_set_exhaustion']} | {counts['arm_relative_concentration']} | {counts['administrative_censoring_wall']} | {flagged[1]} | {flagged[0]} | {avg} |"
            )


def main(root):
    folder = Path(root)
    info = json.loads((folder / "results/summary.json").read_bytes())
    archive = records(folder, info)
    laws = {
        law.law_id: law
        for law in design.get_adversarial_healthcare_r8_sealed_eval_laws()
    }
    print("# Support errors in the two paired challenges\n")
    print(
        "This post-scoring inspection uses [committed predictions](evidence) and the [disclosed design](design.md). It does not alter the promotion criteria. The two members of each pair also differ in treated response. They do not isolate a causal effect of reducing support.\n"
    )
    print("## A true treatment gap can look like ordinary overlap\n")
    print(
        "The target group has two or more exacerbation visits in the prior 90 days. Assignment is rare in winter_window and impossible in winter_policy. Mean and minimum are predicted treatment probabilities among those query patients. Flags are localized treatment warnings in that group. Clipped counts low clipped propensities across the 8,192 context rows per law. Empty counts studies with any recorded empty treatment cell or tail. These cells need not describe the target group. Held counts withdrawals out of eight.\n"
    )
    print(
        "| Study | Mode | Patients | True | Mean | Minimum | Flags | Clipped | Empty | Held |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for law in ("r8_winter_window", "r8_winter_policy"):
        assess(laws[law], archive)
    print(
        "\nAn empirical empty cell can be small or happen by chance. The [default gate](../../../oci/swarm_pipeline/unified_v3.py#L15260) uses overlap, clipped tails and a finite screen for sufficiently large unsupported strata. This trial kept optional joint support features off. The default did assess treatment support in these studies.\n"
    )
    print("### A concrete collision in winter_policy\n")
    print(
        "Take an adult under 70 with missing dyspnea score, four office visits and procedure 99213 at each. The first and last visits have M54.50 on days −130 and −10. One exacerbation coded J44.1 occurs on day −45. Move the other J44.1 from day −100 to −80. All diagnoses and procedures are available on their service dates. Keep all other observations fixed.\n"
    )
    equivalent(laws["r8_winter_policy"])
    print("\n## Limited and absent follow-up can both trigger withholding\n")
    print(
        "For each group of eight, count studies with each trigger among withdrawn estimates. Triggers can coincide. Exhaustion denotes an empty late risk set, concentration denotes an arm-relative loss signal, and wall denotes an administrative censoring signal. The next two columns count follow-up flags among all query patients, separated by disposition. Width is the mean width in days of returned identification bounds on withdrawals. Early withdrawal can precede assessment of treatment support.\n"
    )
    print(
        "| Study | Mode | Held | Exhaustion | Concentration | Wall | Flags on held | Flags on returned | Width |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    cardiac(archive)
    print(
        "\nIn home_register all patients have positive conditional follow-up. Every follow-up flag there is a false warning under the design. In home_transfer the gap affects only some query patients. See [the localization table](diagnostics.md#partial-identification) for counts and [the identification review](review_identification.md) for the expected sizes of the late risk sets."
    )


if __name__ == "__main__":
    main(sys.argv[1])
