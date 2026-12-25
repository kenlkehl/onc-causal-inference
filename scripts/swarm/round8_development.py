"""Public, deliberately simple contrasts for the encounter inputs. No trial code."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.schema import (
    FactualStudy,
    PatientEncounter,
    PatientHistory,
    PatientNote,
)
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35
from scripts.swarm.round8_factual import (
    BASE,
    SEED,
    canonical,
    fingerprint,
    sha,
    stripped,
)

MODES = ("off", "presence", "bag", "sequence")
CASES = (
    "recording",
    "identities",
    "order",
    "persistence",
    "mixed",
    "irrelevant",
    "deletion",
)


def _history(case, sign, idx, n, x, rng):
    a, b = "C18.9", "D50.8"
    dates = [-75, -61, -28, -8]
    codes = [a, b, a, b] if sign else [b, a, b, a]
    if case == "recording":
        return PatientHistory(encounters=() if sign else None)
    if case == "identities":
        codes = [a if sign else b] * 4
    if case == "persistence":
        # Same counts, mean visit rank and last occurrence for both codes.
        dates = list(range(-9, -1))
        codes = [a, b, b, a, a, b, a, b] if sign else [b, a, a, b, a, b, a, b]
    if case == "deletion" and idx >= n:
        return PatientHistory()
    visits = []
    for day, code in zip(dates, codes, strict=True):
        incidental = (
            (f"R{int(rng.integers(10, 90))}",)
            if case in ("mixed", "irrelevant")
            else ()
        )
        visits.append(
            PatientEncounter(
                day,
                "outpatient",
                (code, *incidental),
                None if case == "mixed" and rng.random() < 0.15 else ("99213",),
                day + 1,
            )
        )
    if case == "mixed":
        # Numeric ranges overlap. The annotation, labs and documentation
        # rhythm are nuisance features correlated with manual baseline risk.
        pulse = int(np.clip(82 + x * 4 + 5 * rng.normal(), 60, 120))
        glc = int(np.clip(90 + x * 5 + 10 * rng.normal(), 60, 120))
        text = (
            f"Pulse {pulse}. Serum glucose {glc} mg/dL."
            if idx < n
            else f"Glycemia {glc / 18:.2f} mmol/L. Heart rate {pulse}."
        )
        notes = (
            () if rng.random() < expit(-1 + x) else (PatientNote(-23, "clinic", text),)
        )
        return PatientHistory(
            notes=notes,
            labs={"glucose": ((-60, float(glc)), (-28, float(glc + rng.normal())))},
            vitals={"hr": ((-22, float(pulse)),)},
            pros={"fatigue": ((-25, float(np.clip(5 + x, 0, 10))),)},
            encounters=tuple(visits),
        )
    return PatientHistory(encounters=tuple(visits))


def example(case, draw, n=480, q=192):
    if case not in CASES:
        raise ValueError("Unknown development contrast")
    streams = np.random.SeedSequence([51849, draw]).spawn(4)
    base, assignment, outcome, render = map(np.random.default_rng, streams)
    x = base.standard_normal((n + q, 3))
    h = base.choice([-1, 1], n + q)
    histories = tuple(
        _history(case, s > 0, i, n, x[i, 0], render) for i, s in enumerate(h)
    )
    u = x[:, 1] if case == "irrelevant" else h
    e = 0.07 + 0.86 * expit(0.60 * x[:, 0] + 1.25 * u)
    # Exact population effect on the observed context scale is zero for
    # recording and +0.25 otherwise. Deletion is a full-data stress target.
    midpoint = 0.8 * x[:, 0] + 1.3 * u
    effect = np.zeros(n + q) if case == "recording" else 0.25 + 0.8 * u
    a = assignment.binomial(1, e[:n])
    y = midpoint[:n] + (a - 0.5) * effect[:n] + outcome.normal(size=n)
    s = FactualStudy(
        "study",
        "continuous",
        "multimodal",
        a,
        y,
        q,
        x[:n],
        x[n:],
        histories_ctx=histories[:n],
        histories_q=histories[n:],
    )
    return (
        stripped(s),
        (0.0 if case == "recording" else 0.25),
        effect[n:],
        e[n:],
        midpoint[n:],
    )


def source_id():
    r = Path(__file__).resolve().parents[2]
    files = sorted((r / "oci").rglob("*.py")) + [
        Path(__file__).resolve(),
        Path(__file__).resolve().with_name("round8_factual.py"),
        Path(__file__).resolve().with_name("round7_factual.py"),
    ]
    return fingerprint({str(f.relative_to(r)): sha(f) for f in files})


def run(case, draw, mode, dest):
    s, ate, tau, e, m = example(case, draw)
    before = s.input_digest()
    stamp = source_id()
    settings = {**BASE, "encounter_mode": mode}
    start = time.monotonic()
    p = UnifiedCausalPipelineV35(**settings).fit_predict(s, seed=SEED)
    elapsed = time.monotonic() - start
    p.validate(s.n_q, s.outcome_type)
    if s.input_digest() != before or source_id() != stamp:
        raise ValueError("Source or input changed")
    row = {
        "case": case,
        "draw": draw,
        "mode": mode,
        "input": before,
        "source": stamp,
        "prediction": p.digest(s.study_id, "v35"),
        "settings": settings,
        "seed": SEED,
        "seconds": elapsed,
        "ate_target": ate,
        "abstained": p.extra["abstained"],
        "reason": p.extra.get("abstention_reason"),
        "n_flags": int(np.sum(~np.array(p.extra["query_positivity_supported"]))),
        "activity": p.extra["encounters"],
        "fallbacks": len(p.extra.get("fallbacks", [])),
    }
    if not p.extra["point_estimate_withheld"]:
        row.update(
            ate=p.ate,
            abs_ate=abs(p.ate - ate),
            hit=p.ate_ci_low <= ate <= p.ate_ci_high,
            pehe=float(np.sqrt(np.mean(np.square(p.cate - tau)))),
            pred_sd=float(np.std(p.cate)),
            pred_mean=float(np.mean(p.cate)),
            observed_pehe=float(
                np.sqrt(
                    np.mean(np.square(p.cate - (ate if case == "deletion" else tau)))
                )
            ),
            e_rmse=float(np.sqrt(np.mean((p.propensity_q - e) ** 2))),
            arm_rmse=float(
                np.sqrt(
                    np.mean(np.square([p.mu0 - m + 0.5 * tau, p.mu1 - m - 0.5 * tau]))
                )
            ),
        )
        if case == "deletion":
            # Visits are hidden for the entire query cohort. The sign is
            # independent of x, so integrate it out for both arm means and
            # the marginal propensity. The full-data stress remains above.
            risk = s.X_manual_q[:, 0]
            e_obs = 0.07 + 0.43 * (
                expit(0.60 * risk + 1.25) + expit(0.60 * risk - 1.25)
            )
            row.update(
                observed_e_rmse=float(np.sqrt(np.mean((p.propensity_q - e_obs) ** 2))),
                observed_arm_rmse=float(
                    np.sqrt(
                        np.mean(
                            np.square(
                                [
                                    p.mu0 - 0.8 * risk + 0.5 * ate,
                                    p.mu1 - 0.8 * risk - 0.5 * ate,
                                ]
                            )
                        )
                    )
                ),
            )
    with (dest / f"{case}.{draw}.{mode}.json").open("xb") as fp:
        fp.write(canonical(row).encode() + b"\n")


def collect(dest, draws):
    results = []
    for case in CASES:
        for draw in range(draws):
            rows = [
                json.loads((dest / f"{case}.{draw}.{m}.json").read_bytes())
                for m in MODES
            ]
            if len({r["input"] for r in rows}) != 1 or [
                r["mode"] for r in rows
            ] != list(MODES):
                raise ValueError("Mismatched comparison")
            s, *_ = example(case, draw)
            for r in rows:
                if (
                    r["case"] != case
                    or r["draw"] != draw
                    or r["source"] != source_id()
                    or r["input"] != s.input_digest()
                    or r["seed"] != SEED
                    or r["settings"] != {**BASE, "encounter_mode": r["mode"]}
                ):
                    raise ValueError("Stale record")
            results.extend(rows)
    print(json.dumps(results, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("case", choices=(*CASES, "collect"))
    parser.add_argument("draw", type=int)
    parser.add_argument("mode", choices=MODES, nargs="?")
    args = parser.parse_args()
    if args.case == "collect":
        collect(args.directory, args.draw)
    else:
        if args.mode is None:
            parser.error("Expected a mode")
        run(args.case, args.draw, args.mode, args.directory)
