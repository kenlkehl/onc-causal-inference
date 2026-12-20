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
    "transport_paths/summary": "setting policy balanced",
    "sign_value": "bounds flagged",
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
    "assignment_cells/summary": "support overall law censor decisions focus omit paired",
    "prescription/summary": "support overall focus law censor paired decisions",
    "reader_controls/summary": "support overall policy draw law population paired",
    "thresholds/summary": "overall category law strength order paired paired_law",
    "linked_directions/summary": "observations overall category law strength paired paired_law",
    "direction_sizes": "laws limits observations",
    "study_mix": "changes families",
    "evaluation/summary": "coverage paired strength detail paired_policy censor draws",
    "evaluation/summary/profiles": "all variation type assignment population",
    "evaluation/summary/combination": "overall law constant policy cohort omit",
    "evaluation/summary/selection": "overall law cohort censor omit",
    "evaluation/summary/order": "overall population law policy strength variation",
    "evaluation/replicate/summary": (
        "overall cohort policy mechanism strength source design omissions support "
        "followup_overall followup_policy followup_cohort followup_source followup_case followup_layers "
        "shift_support shift_overall shift_site shift_censor shift_law"
    ),
    "transport/summary": "order changes",
    "pathway/summary": "family family_policy size omit probes conditions",
    "discovered/paired": "overall law family cohort policy size omit probes recognition",
    "large_binary/paired": "overall by_order signal allocation omitted replicates",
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
    "products": "site averages",
    "degree": "draws summary",
    "sequence/recovery": "site averages",
    "lagged/summary": "coverage overall site law policy size shared censor variation omit",
    "history_distribution/summary": "coverage overall site law policy size shared censor variation omit",
    "sequence/summary": "overall cohort family law policy size omit agreement",
    "probability/summary": "overall cohort family law policy size omit agreement measurement measurement_by_cohort calibration",
    "event_rates/summary": "overall exposure law realized population paired zero",
    "selection_null/summary": "partition components nuisance",
    "product_trials/summary": (
        "overall setting law strength weights alignment paired paired_law "
        "comparison control_law"
    ),
    "projection/summary": (
        "support overall policy heterogeneity family law size site censor "
        "weights paired paired_policy paired_effect"
    ),
    "blind/summary": (
        "measurements recovery trials categories effects strength uncertainty "
        "subgroups subgroup_inputs subgroup_policy subgroup_laws subgroup_cases subgroup_sites"
    ),
    "local_stability/summary": "concentration coverage overall cohort law agreement rare",
    "linked/summary": "overall law effects paired efficiency",
    "linkage/summary": "overall law effects paired weights",
    "moments/summary": "support overall law activation omit",
    "repeated_directions/summary": "support overall law agreement omit",
    "visit_shapes/summary": "coverage overall site law policy",
    "numeric_transfer/summary": "coverage overall site law policy",
    "reader_choice/summary": "weights setting policy law site pilots balanced",
    "jitter/summary": "overall cohort family law policy size omit events counts",
    "jitter_common/summary": "overall cohort family law policy size omit events counts",
    "language/summary": BASIC,
    "hidden_dates/summary": BASIC,
    "temporal_sources/summary": "overall cohort family law policy size omit probes numerics",
    "transport_paths/summary": "coverage weights overall site law censor paired",
    "transport_paths/rank_trial": "resolution overall setting variation policy law coverage",
    "language/occupancy/summary": BASIC,
    "environment/summary": BASIC,
    "person/fit": "factual",
    "person/summary": "overall by_variation panel_weighted case_weighted constant sample omit",
    "edits/summary": BASIC,
    "paired_numbers/summary": BASIC,
    "training_exposure/summary": BASIC,
    "differences/trial/summary": BASIC,
    "differences/paired/summary": BASIC,
    "rotation/scores": BASIC + " terms",
    "mixed_vectors/summary": "overall policy law n_law stratum size kind conditional omit alignment diagnostics",
    "product_pilot": "mean details",
    "selection/summary": "overall law policy conditional kind count omit details choices alignment",
    "clinical_adjust/summary": "overall policy conditional population omit details inventory activation randomized",
    "overlap": "counts earlier",
    **{
        f"group_{panel}/summary": (
            "overall coverage scale factors assignment case setting site controls category all information"
        )
        for panel in ("vectors", "clinical")
    },
    "replay/quarter": "features overall",
    "replay/whole": "features overall precision",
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
    "edits/summary",
    "paired_numbers/summary",
    "training_exposure/summary",
    "differences/trial/summary",
    "differences/paired/summary",
    "language/probes",
    "hidden_dates/summary",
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

The assignment_cells tables compare adjustments chosen from prescription patterns before seeing responses. Avg is RMSE in the mean effect. Control and treated are RMSEs for the corresponding population arm mean. The paired table compares the methods for treatment choices and prognosis driven by the same pair or triple, subtracting the base from the method. See pfn_treatment_cells_2026-12-20.md.

The prescription tables combine the previous treatment-only search with out-of-fold errors in predicting the observed response. The focus and paired comparisons restrict to the shared pair and shared triple. Slope in decisions refers to the fitted coefficient on the initial forecast of benefit among activated studies. See pfn_prescription_update_2026-12-20.md.

The linked folder compares estimates of the average benefit using notes and extra measurements available on a subset. The linkage folder checks for variation in bias between documentation groups. Gap reports the RMSE in the difference between groups in percentage points. See pfn_linked_calibration_2026-12-20.md.

The reader_controls folder compares regression and hybrid treatment methods given the same 224 or 288 learned features from the notes or combined histories. Negative paired differences indicate less error with the hybrid. The cohort and sample restrictions are explained in pfn_same_reader_2026-12-20.md.

The training_exposure folder compares the same neural history reader trained with one, eight or 64 observations per historical patient from each of two sets of randomized questions. The b0 and b1 suffixes identify these sets and k0 gives untrained weights. See pfn_training_exposure_2026-12-20.md for the controls and study design.

The thresholds folder compares searches over median or several candidate cutoffs per measurement. Second refits once on residuals. Paired changes subtract the base from the method. Risk errors are in percentage points and treatment gain is a percentage. See pfn_learning_cutoffs_2026-12-20.md.

The linked_directions folder compares anonymous embeddings before and after matching historical records to measured signs. Measurement recovery is a fraction, treatment gain is a percentage, and risk errors are in percentage points. Paired changes subtract the listed base from the method. See pfn_linked_directions_2026-12-20.md.

The direction_sizes tables contain theoretical and simulated examples for one relevant direction hidden in a continuous representation. Laws gives the distributional constants. Limits gives a ceiling (upper), a linear benchmark with the population scale supplied (fixed) and the minimum sample size permitted by the ceiling for recovering half the variation. A blank means no finite size qualifies. Observations gives mean gain (estimate) and its simulation standard error (se) for the scale estimated from factual responses. Gains are fractions. See pfn_unknown_direction_2026-12-20.md.

The visit_shapes tables compare four smooth time summaries (curve) and eight continuous visit percentiles (rank). Half and rankhalf average the corresponding prediction with the original reader. The numeric_transfer tables compare prediction of paired records from notes with amounts (amount), without amounts (masked) and the reader trained using historical responses (text_curve). Distribution denotes uncorrected frequency summaries of the value and date. See pfn_visit_transfer_2026-12-20.md and pfn_pairing_transfer_2026-12-20.md.

The moments tables compare average effects under linear, quadratic and cubic adjustments for shared features. The repeated_directions tables compare nonlinear directions learned in separate patient groups. Half refers to an equal mixture with the reference. These arm errors concern the population mean. See pfn_shared_variation_2026-12-20.md and pfn_repeated_directions_2026-12-20.md.

The product_trials folder compares a broad randomized-trial search on anonymous signs with and without confidence, a learned rank, rotated signs and a measured reference. Values are in percentage points for errors, percentages for gain and fractions for the alignment scores. See pfn_interactions_in_notes_2026-12-20.md.

The projection folder compares held-out calibrations of treatment effects against full and reduced-data hybrid fits. Tables keep the clinical replays and newly simulated populations separate. The measurements, data splits and controls are in pfn_calibrating_contrasts_2026-12-20.md.

The blind folder contains reconstructions of mixed clinical measurements, the randomized trials with learned orientations and the large-effect subgroup comparisons. The measurement columns high and perfect count original features above .90 and .9999999 absolute correlation respectively. The table of resampling intervals uses Check minus the named comparison. See pfn_blind_recovery_2026-12-20.md.

The selection_null tables describe the decomposition of false continuous treatment effects in the group_clinical panel. Rows describe a full simulated study, a method within a study or a group of patients. See pfn_spurious_effects_2026-12-20.md for measures and interpretation.

The sign_value tables are probability calculations on hypothetical binary experiments. The bounds file assumes hard signs. The flagged file retains information on which signs were guesses. The output uses fractions. See pfn_noisy_interactions_2026-12-20.md for the derivation and assumptions.

The probability folder reports a model trained to reconstruct a separate numerical record from dated notes. The measurement summaries and calibration table score recovered percentiles (degree 0) and signs or products of signs (degrees 1–3). Measurement gain is in percent and its calibration error is in fractions. The other tables give treatment prediction results. See pfn_trajectory_confidence_2026-12-20.md for definitions.

The study_mix tables use the two kidney and melanoma samples on common follow-up support. Families contains mean squared errors on each independent draw. Changes transfers a fraction of the study mix to make a method comparison least favorable on one draw (opt), then evaluates the same weights on the other draw (check). The tie column is the smallest reallocation that removes a reduction in error. Empty tie means no family can reverse it.

This package contains tables of aggregate results for simulated clinical studies. All included patient populations are from the unsealed synthetic training corpus or separate statistical simulations. No patient-level data, model parameters or documents are included.

## Main comparisons

* Start with evaluation/summary/eligible/overall.csv and paired.csv for the kidney and melanoma cohorts. The parent directory combines all three populations. Many people in the ovarian cohort were in an earlier exploratory study. See overlap/earlier.csv. The two prespecified choices and their rationale are in evaluation/plan.json. The reference names are explained in evaluation/labels.json. The other built-in references are unadjusted arm means, eight routine fields, both trained modalities plus these fields and all documented measurements.
* In evaluation/summary, draws describes each condition and coverage counts supported outcomes. The size column in this comparison indicates the strength class of the simulated effect. The law, strength, site and assignment tables break down the primary comparisons. Policy comparisons restricted to matched supported scenarios appear in paired_policy. The subfolders contain model combination comparisons, calibration profiles and a separate diagnostic of sensitivity to treatment selection.
* The order tables in evaluation/summary/eligible/order give scores of the ordering of patients and increasingly optimistic bounds on correction of prediction scale. They use the true conditional means after all forecasting was finished. A gain of zero corresponds to predicting no variation. The columns pairs, fifth and half compare how well predictions rank people with the ranking using the true values.
* Each row of evaluation/study_scores.csv is one fitted method in one study. No row is a patient. The five fields ot, cohort, law, repeat and policy identify a study. Cases under two policies share the patient sample and true means. Use paired comparisons.
* evaluation/replicate covers a second independent draw of the treatments and outcomes for the same patients. Compare method and channel within endpoint. The c, t and d channels refer to arm zero, arm one and the treatment contrast. The fraction columns estimate how much squared error depends on sampling the treatments and outcomes. Sampling error can put an estimate above one. The supplementary followup files compare methods for handling loss to follow-up in the second study.
* transport contains between-cohort comparisons. The 22 underlying cohorts are grouped by six cancer families. The external rows score new cohorts. The development and exploratory comparisons reuse the same patients in multiple simulations. Do not pool studies across tables.
* width15, dev6, whole, order, pretreatment, exposure and cross_plan cover numerical content, reader training and how to present learned features. pathway, discovered and tree cover raw time courses and inferred measurement types. large_binary and pooled compare context sizes. geometry, axes and mixed_vectors use separate statistical simulations of anonymous features. anonymous examines representations learned without treatment supervision. excluded removes certain types of measurements from the historical response simulator.
* paired_numbers and hidden_dates compare two ways of pretraining from pretreatment records alone. temporal_sources compares these with historical trial supervision on the same 252 longitudinal treatment conditions. The dates and paired versions include separate amount-hidden controls. None of the readers was given the measurement rules of a treatment study. The amounts themselves could also occur in ordinary prose.
* edits examines changes to groups of text. differences uses derivatives of a neural network with respect to individual numbers. Both estimate directions from historical charts without access to the treatment questions they will be used to answer.
* product_pilot rechecks treatment selection in three of the mixed_vectors populations. Its mean table describes retrospective changes in ATE before bounding patient predictions. selection/summary uses twelve new simulations to test the product correction on full forecasts.
* clinical_adjust checks the same selection rule and a split-sample alternative on learned text and on shuffled documented measurements. randomized.csv counts distinct randomized assignments.
* jitter tests imprecision in matching numbers in historical notes to separate structured data. Its counts and events tables compare extractions with exact records. The treatment results use the same clinical studies as pathway.
* person/fit compares changes in squared loss on a separate set of individuals with one randomized outcome each. Negative numbers indicate improvement over the original treatment estimator, or over the study adjustment for the explicit individual_vs_study comparison. The four outcomes of the optimization have training units. person/summary reports error on earlier development studies with simulated reference means. Its panel_weighted table gives the same weight to each panel within an endpoint.
* group_vectors and group_clinical compare estimators of uncommon treatment effects. Inside and outside errors average over studies, giving each group the same study weight. Scale denotes the step in treatment response. The assignment table separates selected and randomized studies.
* replay tests inference from raw histories in one development population. The change columns measure the RMS difference in predictions from two software paths. The reference and runtime columns measure errors against the same simulated means. The annotated protocol explains precision controls.
* environment, variance_lab, ambiguity and oriented study the orientation of learned features. language covers features learned from counts without treatment outcomes. risk_formula and risk_clinical examine the role of the risk scale in binary studies.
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


RANK_HEADER = [
    "n",
    "amplitude",
    "metric",
    "repeats",
    "true",
    "prediction",
    "se",
    "empirical",
    "average_se",
    "average",
    "width_half",
    "expected_sign",
    "positive",
    "clear",
    "negative",
    "coverage",
]
RANK_METRICS = (
    "rank",
    "fifth_contrast",
    "fifth_allocation",
    "half_contrast",
    "half_allocation",
)


def resolution(rows):
    """Only the 45 aggregate trial summaries in the designed power example."""
    cells = set(product((500, 4000, 20000), (0.0, 0.03, 0.12), RANK_METRICS))
    values = []
    for row in rows:
        if len(row) != len(RANK_HEADER) or row[3] != "256":
            raise ValueError("different trial grid")
        cell = (int(row[0]), float(row[1]), row[2])
        if cell not in cells or not all(math.isfinite(float(x)) for x in row[4:]):
            raise ValueError("unexpected trial summary")
        cells.remove(cell)
        values.append(row)
    if cells:
        raise ValueError("missing trial cell")
    return values


def trajectory_weights(rows):
    """Only the 18 mean weights for the two representations, never note text."""
    cells = set(
        product(
            ("table", "mixed", "series"),
            ("binary", "continuous", "rmst"),
            ("random", "observed"),
        )
    )
    for row in rows:
        if len(row) != 5 or tuple(row[:3]) not in cells:
            raise ValueError("unexpected trajectory weight group")
        cells.remove(tuple(row[:3]))
        if not all(0.0 <= float(value) <= 1.0 for value in row[3:]):
            raise ValueError("invalid trajectory weight")
        yield row
    if cells:
        raise ValueError("incomplete trajectory weights")


def parse(name, rows):
    rows = iter(rows)
    first = next(rows, None)
    if Path(name).as_posix() == "transport_paths/summary/weights.csv":
        if first != ["setting", "ot", "policy", "text", "combined"]:
            raise ValueError("unexpected trajectory weight columns")
        first = [*first[:3], "text_weight", "combined_weight"]
        rows = trajectory_weights(rows)
    if (
        Path(name).as_posix().endswith("/rank_trial/resolution.csv")
        and first == RANK_HEADER
    ):
        # This column is the expectation of a rank statistic in an artificial
        # trial. No person-level predictions go into the archive.
        rows = resolution(rows)
        first = ["predicted_statistic" if k == "prediction" else k for k in first]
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
