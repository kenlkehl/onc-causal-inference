"""Collect an explicit set of non-patient level measurement study results.

No source notes, individual forecasts, student embeddings or checkpoints are
copied. The archive also supports rebuilding the reader evidence page with
the Python standard library, without access to any patient or study data.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from . import evidence_browser

BASIC = "overall cohort law"
DASHBOARD = {
    "evaluation/summary": "overall site law assignment",
    "evaluation/summary/profiles": "deciles",
    "transport/summary": "overall assignment law family",
    "width15/added": BASIC,
    "dev6": BASIC,
    "whole/summary": BASIC,
    "pathway/summary": BASIC + " policy",
    "support/summary": "overall",
    "coverage_cases/summary": "overall",
    "sensitivity": "overall",
    "calibrated_reader/summary": "overall",
}
EXTRA = {
    "evaluation/summary": "coverage paired strength detail paired_policy censor draws",
    "evaluation/summary/profiles": "all variation type assignment population",
    "evaluation/summary/combination": "overall law constant policy cohort omit",
    "evaluation/summary/selection": "overall law cohort censor omit",
    "evaluation/replicate/summary": (
        "overall cohort policy mechanism strength source design omissions support "
        "followup_overall followup_policy followup_cohort followup_source followup_case followup_layers"
    ),
    "transport/summary": "order changes",
    "pathway/summary": "family family_policy size omit probes conditions",
    "discovered/paired": "overall law family cohort policy size omit probes recognition",
    "large_binary/paired": "overall by_order signal allocation omitted",
    "support/summary": "cohort law omit",
    "coverage_cases/summary": "cohort law omit",
    "sensitivity": "mechanism omit population gates",
    "calibrated_reader/summary": "law omit population",
    "calibration/summary": "overall by_variation panel_weighted case_weighted",
    "reliability/summary": "overall by_variation panel_weighted case_weighted sizes constants",
    "followup/summary": "overall censor family variation policy omit law",
    "censor_stress/summary": "overall law assignment size omit",
    "support_slope/summary": "overall law assignment size omit coverage",
    "hybrid_followup/summary": "support stress_overall stress_policy stress_law stress_n stress_omit clinical_overall clinical_policy clinical_family clinical_law clinical_omit",
    "geometry/summary": "overall family geometry allocation size triples shapes",
    "axes/summary": "overall source law stratum size treatment updates",
    "variance_lab/summary": "axes agreement contrast performance",
    "ambiguity/summary": "overall matches original paired",
    "oriented/summary": "overall law draw",
    "risk_formula/summary": "conditions overall law panel cohort strength detailed sample sample_law assignment omit",
    "risk_clinical/summary": "conditions overall law panel cohort strength detailed sample sample_law assignment omit",
    "language": "diagnostics",
    "language/summary": BASIC,
    "language/occupancy/summary": BASIC,
    "environment/summary": BASIC,
    "mixed_vectors/summary": "overall policy law n_law stratum size kind conditional omit alignment diagnostics",
    "overlap": "counts earlier",
    **{
        k: BASIC
        for k in (
            "width15/summary",
            "width_secondary",
            "order/summary",
            "pretreatment/summary",
            "cross_plan/summary",
            "exposure/summary",
            "discovered/summary",
            "tree/summary",
            "anonymous/summary",
            "excluded/summary",
        )
    },
}
# Include both the full comparison and the two populations that had
# no patients in the earlier multi-draw development experiment.
for folder_map in (DASHBOARD, EXTRA):
    for location, entries in tuple(folder_map.items()):
        if location.startswith("evaluation/summary") and not location.endswith(
            "/selection"
        ):
            folder_map[location.replace("/summary", "/summary/eligible")] = entries
        elif location == "evaluation/replicate/summary":
            folder_map[location + "/eligible"] = entries

# Aggregate diagnostics for clinical measurements. Keys describe simulated
# quantities. No row corresponds to a patient.
PROBES = (
    "pretreatment/probes",
    "cross_plan/probes",
    "whole/probes",
    "exposure/probes",
    "anonymous/probes",
    "excluded/probes",
    "environment/probes",
    "language/probes",
    "language/occupancy/probes",
)
MEASURES = ("mse", "bias", "pvar", "var", "cov", "calsq", "cmse", "ave")
SCORES = (
    "ot",
    "cohort",
    "law",
    "repeat",
    "policy",
    "size",
    "censor",
    "method",
    *[s + m for s in ("c", "t", "d") for m in MEASURES],
)
SENSITIVE = {
    "id",
    "date_of_birth",
    "dob",
    "patient_id",
    "patient_ids",
    "patient",
    "treatment",
    "response",
    "person",
    "mrn",
    "notes_text",
    "raw_text",
    "text",
    "note_text",
    "name_full",
    "full_name",
    "prediction",
    "tokens",
}
README = """# Synthetic reader study results

This package contains tables of aggregate results for simulated clinical studies. All included patient populations are from the unsealed synthetic training corpus or separate statistical simulations. No patient-level data, model parameters or documents are included.

## Main comparisons

* Start with evaluation/summary/eligible/overall.csv and paired.csv for the kidney and melanoma cohorts. The parent directory combines all three populations. Many people in the ovarian cohort were in an earlier exploratory study. See overlap/earlier.csv. The two prespecified choices and their rationale are in evaluation/plan.json. The reference names are explained in evaluation/labels.json. The other built-in references are unadjusted arm means, eight routine fields, both trained modalities plus these fields and all documented measurements.
* In evaluation/summary, draws describes each condition and coverage counts supported outcomes. The size column in this comparison indicates the strength class of the simulated effect. The law, strength, site and assignment tables break down the primary comparisons. Policy comparisons restricted to matched supported scenarios appear in paired_policy. The subfolders contain model combination comparisons, calibration profiles and a separate diagnostic of sensitivity to treatment selection.
* Each row of evaluation/study_scores.csv is one fitted method in one study. No row is a patient. The five fields ot, cohort, law, repeat and policy identify a study. Cases under two policies share the patient sample and true means. Use paired comparisons.
* evaluation/replicate covers a second independent draw of the treatments and outcomes for the same patients. Compare method and channel within endpoint. The c, t and d channels refer to arm zero, arm one and the treatment contrast. The fraction columns estimate how much squared error depends on sampling the treatments and outcomes. Sampling error can put an estimate above one. The supplementary followup files compare methods for handling loss to follow-up in the second study.
* transport contains between-cohort comparisons. The 22 underlying cohorts are grouped by six cancer families. The external rows score new cohorts. The development and exploratory comparisons reuse the same patients in multiple simulations. Do not pool studies across tables.
* width15, dev6, whole, order, pretreatment, exposure and cross_plan cover numerical content, reader training and how to present learned features. pathway, discovered and tree cover raw time courses and inferred measurement types. large_binary and pooled compare context sizes. geometry, axes and mixed_vectors use separate statistical simulations of anonymous features. anonymous examines representations learned without treatment supervision. excluded removes certain types of measurements from the historical response simulator.
* support, coverage_cases, sensitivity and calibrated_reader compare changes in record availability. followup, support_slope, censor_stress and hybrid_followup concern time-to-event estimation. calibration and reliability concern adjustment of predictions. overlap counts records and exact text matches.

## Units and calculations

ot denotes binary risk, continuous outcome or restricted mean survival time (rmst). Error units are percentage points for binary risk, noise standard deviations for continuous outcomes and percentage points of the restriction horizon for rmst. Each study has equal weight within a summary row. A study may share patients or parameters with other rows.

cate is patient treatment contrast RMSE. avg is query population mean contrast RMSE. within is RMSE after centering contrasts within each study. Their squares satisfy cate² = avg² + within². gain is the percent reduction in within-study mean squared error compared with assigning a common treatment effect. An empty gain means no appreciable effect variation. sd and pred describe true and predicted variation. The slope measures calibration of centered differences.

cerr and terr are errors in the expected outcomes under treatments zero and one. arm pools their squared errors. ccal and tcal are calibration errors in groups ordered by predicted outcome. cal pools these. Smaller errors are preferable. Columns ending in _lo and _hi in paired.csv describe the range after leaving out one site. They are a sensitivity check and have no confidence level.

In study_scores the prefixes c, t and d refer to treatment zero, treatment one and their difference t minus c. These raw moments use proportions, including for binary and restricted time. Average the relevant squared errors, take the square root, then multiply by 100 for binary and restricted time. ave is squared mean error. cmse is the centered squared error. var is true variance and pvar is predicted variance. calsq is squared grouped calibration error.

## Rebuilding the results page

Use a checkout of the research branch containing this file's accompanying scripts. Extract this archive in an empty directory. From the repository root run

    python -m scripts.estimator_lab.reader_evidence render /path/to/extracted page.html

The page works offline. The report links assume the page is beside the other reports in docs. The SHA256SUMS file covers all the other entries. Verification also checks that all supported conditions have every reader, and reproduces the primary treatment errors, calibration errors, gains and signed biases directly from the study moments. To check their integrity run

    python -m scripts.estimator_lab.reader_evidence verify archive.zip

The protocol contains checksums for the inputs and methods in the reserved comparison. Patient-level inputs must be regenerated to rerun fits.
"""


def names():
    paths = set()
    for d in (DASHBOARD, EXTRA, {k: "features terms" for k in PROBES}):
        for folder, files in d.items():
            for stem in files.split():
                key = f"{folder}/{stem}.csv"
                if key in paths:
                    raise ValueError("repeated summary")
                paths.add(key)
    return sorted(paths)


def parse(name, rows):
    rows = iter(rows)
    first = next(rows, None)
    if (
        not first
        or len(first) != len(set(first))
        or any(
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", k) or k.lower() in SENSITIVE
            for k in first
        )
    ):
        raise ValueError(f"unexpected aggregate columns in {name}")
    lines = [first]
    for row in rows:
        if len(row) != len(first) or any(
            len(v) > 256
            or "\n" in v
            or "\r" in v
            or "\x00" in v
            or v.lstrip().startswith(("=", "@"))
            for v in row
        ):
            raise ValueError(f"unrecognized content in {name}")
        lines.append(row)
    if len(lines) < 2:
        raise ValueError(f"empty aggregate {name}")
    # Preserve strings so rebuilding an HTML summary uses identical precision.
    out = io.StringIO(newline="")
    csv.writer(out, lineterminator="\n").writerows(lines)
    return out.getvalue().encode("utf-8")


def subset(path):
    data = io.StringIO(newline="")
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = tuple(r[k] for k in (*SCORES[:5], "method"))
            if key in seen:
                raise ValueError("repeated study")
            seen.add(key)
            if not all(math.isfinite(float(r[k])) for k in SCORES[8:]):
                raise ValueError("nonfinite study moment")
            if not data.tell():
                csv.writer(data).writerow(SCORES)
            csv.writer(data).writerow([r[k] for k in SCORES])
    return parse(path, csv.reader(io.StringIO(data.getvalue())))


def dump(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
        + "\n"
    ).encode()


def paths(a):
    root = a.root
    for name in names():
        path = root / name
        with path.open(newline="", encoding="utf-8") as f:
            yield name, parse(name, csv.reader(f))
    for stem in ("overall", "order", "size", "assignment", "detailed"):
        p = root.parent / "pooled/paired/summary" / (stem + ".csv")
        with p.open(newline="", encoding="utf-8") as f:
            yield "pooled/" + p.name, parse(p, csv.reader(f))
    yield (
        "evaluation/study_scores.csv",
        subset(root / "evaluation/summary/scores.csv.gz"),
    )
    yield "README.md", README.encode("utf-8")
    protocol = json.loads((root / "evaluation/protocol.json").read_text())
    labels = json.loads((root / "evaluation/labels.json").read_text())
    if protocol["plan"] != json.loads(
        (root / "evaluation/plan.json").read_text()
    ) or set(protocol["plan"]["methods"]) != set(labels):
        raise ValueError("mismatched method labels or protocol")
    yield "evaluation/labels.json", dump(labels)
    yield "evaluation/plan.json", dump(protocol["plan"])
    yield "evaluation/protocol.json", dump(protocol)
    again = root / "evaluation/replicate"
    yield (
        "evaluation/replicate/protocol.json",
        dump(json.loads((again / "protocol.json").read_text())),
    )
    with gzip.open(
        again / "summary/study_moments.csv.gz", "rt", newline="", encoding="utf-8"
    ) as f:
        yield (
            "evaluation/replicate/study_moments.csv",
            parse("replicated moments", csv.reader(f)),
        )


def serialize(items, file):
    hashes = {}
    with ZipFile(file, "w", compression=ZIP_DEFLATED) as z:

        def put(name, b):
            if (
                name in hashes
                or not re.fullmatch(r"[A-Za-z0-9_/.-]+", name)
                or any(k in ("", ".", "..") for k in name.split("/"))
            ):
                raise ValueError("invalid archive entry")
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, b, compress_type=ZIP_DEFLATED, compresslevel=9)

        for name, content in sorted(items):
            if name == "SHA256SUMS":
                raise ValueError("reserved name")
            put(name, content)
            hashes[name] = hashlib.sha256(content).hexdigest()
        if not hashes:
            raise ValueError("empty archive")
        put("SHA256SUMS", "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode())


def reproduce(protocol, conditions, scores, overall):
    """Derive every displayed primary error from the exported study moments.

    No dependency on the package used for the original statistical analysis.
    """
    endpoints = protocol["outcomes"]
    plans = set(protocol["plan"]["methods"]) | {
        "means",
        "routine",
        "both_routine",
        "documented",
    }
    expected = set(
        product(
            endpoints,
            protocol["groups"],
            protocol["scenarios"],
            map(str, range(protocol["draws"])),
            protocol["policies"],
        )
    )

    def study(row):
        return tuple(row[k] for k in SCORES[:5])

    include = set()
    for r in conditions:
        key = study(r)
        if key not in expected or r["supported"] not in ("True", "False"):
            raise ValueError("unexpected or repeated condition")
        expected.remove(key)
        if r["supported"] == "True":
            include.add(key)
        elif r["ot"] != "rmst":
            raise ValueError("unexpected unsupported outcome")
    if expected:
        raise ValueError("incomplete simulation")
    missing = set(product(include, plans))
    bins = defaultdict(list)
    for row in scores:
        k = study(row), row["method"]
        if k not in missing:
            raise ValueError("unpaired study forecasts")
        missing.remove(k)
        v = {j: float(row[j]) for j in SCORES[8:]}
        if not all(math.isfinite(s) for s in v.values()):
            raise ValueError("nonfinite forecast error")
        for p in ("c", "t", "d"):
            if not math.isclose(
                v[p + "mse"], v[p + "ave"] + v[p + "cmse"], rel_tol=1e-9, abs_tol=1e-11
            ):
                raise ValueError("inconsistent mean and individual errors")
            if not math.isclose(
                v[p + "cmse"],
                v[p + "pvar"] + v[p + "var"] - 2.0 * v[p + "cov"],
                rel_tol=1e-8,
                abs_tol=1e-10,
            ):
                raise ValueError("inconsistent centered errors")
            if not math.isclose(
                v[p + "ave"], v[p + "bias"] ** 2, rel_tol=1e-9, abs_tol=1e-11
            ):
                raise ValueError("inconsistent average bias")
        if not math.isclose(
            v["dbias"], v["tbias"] - v["cbias"], rel_tol=1e-9, abs_tol=1e-11
        ):
            raise ValueError("inconsistent arm differences")
        bins[row["ot"], row["method"]].append(v)
    if missing:
        raise ValueError("missing forecasts")
    for row in overall:
        k = row["ot"], row["method"]
        if not bins.get(k):
            raise ValueError("unexpected summary row")
        entries = bins.pop(k)
        n = len(entries)
        unit = 1.0 if k[0] == "continuous" else 100.0

        def mean(tag, entries=entries, n=n):
            return math.fsum(line[tag] for line in entries) / n

        tests = {"cases": n}
        for key, tag in (
            ("cate", "dmse"),
            ("within", "dcmse"),
            ("avg", "dave"),
            ("cerr", "cmse"),
            ("terr", "tmse"),
            ("ccal", "ccalsq"),
            ("tcal", "tcalsq"),
            ("sd", "dvar"),
            ("pred", "dpvar"),
        ):
            tests[key] = unit * math.sqrt(mean(tag))
        for key, tag in [("cbias", "cbias"), ("tbias", "tbias"), ("bias", "dbias")]:
            tests[key] = unit * mean(tag)
        if mean("dvar") > 1.0e-10:
            tests["gain"] = 100 * (1 - mean("dcmse") / mean("dvar"))
        if mean("dpvar") > 1.0e-10:
            tests["slope"] = mean("dcov") / mean("dpvar")
        for prefix in "ct":
            tests[prefix + "level"] = unit * math.sqrt(mean(prefix + "ave"))
            tests[prefix + "pred"] = unit * math.sqrt(mean(prefix + "pvar"))
            if mean(prefix + "pvar") > 1.0e-10:
                tests[prefix + "slope"] = mean(prefix + "cov") / mean(prefix + "pvar")
        tests["arm"] = unit * math.sqrt((mean("cmse") + mean("tmse")) / 2)
        tests["cal"] = unit * math.sqrt((mean("ccalsq") + mean("tcalsq")) / 2)
        for tag, val in tests.items():
            if not math.isclose(float(row[tag]), val, rel_tol=1e-8, abs_tol=1e-9):
                raise ValueError(f"cannot reproduce {tag} for {k}")
    if bins:
        raise ValueError("incomplete summary")


def check_replication(protocol, audit, support, moments, summary, *, groups=None):
    key = hashlib.sha256(
        json.dumps(protocol, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    if key != audit["primary"]:
        raise ValueError("different primary protocol")

    def group(row):
        return tuple(row[k] for k in SCORES[:5])

    expected = set(
        product(
            protocol["outcomes"],
            protocol["groups"] if groups is None else groups,
            protocol["scenarios"],
            map(str, range(protocol["draws"])),
            protocol["policies"],
        )
    )
    paired = set()
    for row in support:
        k = group(row)
        if k not in expected or row["paired"] != str(
            row["first"] == row["second"] == "True"
        ):
            raise ValueError("unexpected replication condition")
        expected.remove(k)
        if row["paired"] == "True":
            paired.add(k)
    if expected:
        raise ValueError("missing repeated studies")
    requested = set(product(paired, audit["readers"], "ctd"))
    by = defaultdict(list)
    for row in moments:
        k = group(row), row["method"], row["channel"]
        if k not in requested:
            raise ValueError("unexpected replicated scores")
        requested.remove(k)
        by[row["ot"], k[1], k[2]].append(row)
    if requested:
        raise ValueError("missing replicated scores")
    for line in summary:
        k = line["ot"], line["method"], line["channel"]
        group_rows = by.pop(k, [])
        if not group_rows or len(group_rows) != int(line["cases"]):
            raise ValueError("unexpected replicated totals")
        scale = 1.0 if k[0] == "continuous" else 100.0
        for prefix in ("", "mean_", "within_"):
            total, noise, systematic = [
                math.fsum(float(row[prefix + stat]) for row in group_rows)
                / len(group_rows)
                for stat in ("mse", "noise", "persistent")
            ]
            if not math.isclose(
                total, noise + systematic, rel_tol=1.0e-9, abs_tol=1.0e-11
            ):
                raise ValueError("replicated decomposition")
            for suffix, value in (
                ("error", scale * math.sqrt(total)),
                ("variable", scale * math.sqrt(noise)),
                ("systematic_mse", scale * scale * systematic),
            ):
                if not math.isclose(
                    value, float(line[prefix + suffix]), rel_tol=1.0e-8, abs_tol=1.0e-9
                ):
                    raise ValueError("replicated error missed")
    if by:
        raise ValueError("incomplete replication")


def check_study(z):
    def records(name):
        with z.open("evaluation/" + name + ".csv") as f:
            yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline=""))

    protocol = json.loads(z.read("evaluation/protocol.json"))
    if json.loads(z.read("evaluation/plan.json")) != protocol["plan"] or set(
        protocol["plan"]["methods"]
    ) != set(json.loads(z.read("evaluation/labels.json"))):
        raise ValueError("label mismatch")
    if "evaluation/replicate/protocol.json" in z.namelist():
        audit = json.loads(z.read("evaluation/replicate/protocol.json"))
        check_replication(
            protocol,
            audit,
            records("replicate/summary/support"),
            records("replicate/study_moments"),
            records("replicate/summary/overall"),
        )
    reproduce(
        protocol,
        records("summary/draws"),
        records("study_scores"),
        records("summary/overall"),
    )
    if "evaluation/summary/eligible/overall.csv" in z.namelist():
        primary = ["kidney_q04", "melanoma_q03"]
        if not set(primary) <= set(protocol["groups"]):
            raise ValueError("unexpected evaluation populations")

        def subset_scores(name):
            return (row for row in records(name) if row["cohort"] in primary)

        reproduce(
            {**protocol, "groups": primary},
            records("summary/eligible/draws"),
            subset_scores("study_scores"),
            records("summary/eligible/overall"),
        )
        check_replication(
            protocol,
            json.loads(z.read("evaluation/replicate/protocol.json")),
            records("replicate/summary/eligible/support"),
            subset_scores("replicate/study_moments"),
            records("replicate/summary/eligible/overall"),
            groups=primary,
        )


def verify(file):
    with ZipFile(file) as z:
        members = z.namelist()
        if len(members) != len(set(members)) or "SHA256SUMS" not in members:
            raise ValueError("invalid index")
        expected = []
        for k in sorted(set(members) - {"SHA256SUMS"}):
            if not re.fullmatch(r"[A-Za-z0-9_/.-]+", k) or any(
                part in ("", ".", "..") for part in k.split("/")
            ):
                raise ValueError("unknown file")
            expected.append(f"{hashlib.sha256(z.read(k)).hexdigest()}  {k}\n")
        if not expected or "".join(expected).encode() != z.read("SHA256SUMS"):
            raise ValueError("checksum mismatch")
        if "evaluation/protocol.json" in members:
            check_study(z)
    return len(expected)


def render(folder, target):
    evaluation = folder / "evaluation"
    evidence_browser.main(
        SimpleNamespace(
            root=folder,
            output=target,
            partial=False,
            reserved=evaluation / "summary",
            plan=evaluation / "plan.json",
            labels=evaluation / "labels.json",
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("target", type=Path)
    b.add_argument("--root", type=Path, default=Path("lab/reader_work"))
    v = sub.add_parser("verify")
    v.add_argument("target", type=Path)
    r = sub.add_parser("render")
    r.add_argument("source", type=Path)
    r.add_argument("target", type=Path)
    a = p.parse_args()
    if a.cmd == "build":
        tmp = a.target.with_suffix(".tmp")
        serialize(paths(a), tmp)
        count = verify(tmp)
        tmp.replace(a.target)
        print(count, "verified files")
    elif a.cmd == "verify":
        print(verify(a.target), "verified files")
    else:
        render(a.source, a.target)
