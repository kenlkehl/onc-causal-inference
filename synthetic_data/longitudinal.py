"""Generate a pretreatment, multimodal cohort for in-context effect estimation."""

import argparse
import fcntl
import json
import os
import re
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.optimize import brentq
from scipy.special import expit

from .config import LLMConfig
from .designed_history import (
    candidate_features,
    document_findings,
    measured_values,
    prepare_note_findings,
    sanitized_design_candidates,
)
from .dgp_terms import nonlinear_value, role_lists
from .generator import (
    _compute_logit,
    oracle_dataset_statistics,
    potential_outcome_probabilities,
    scale_equation_coefficients,
)
from .llm_client import LLMClient, unwrap_plain_text_document
from .longitudinal_history import (
    DAYS_PER_YEAR,
    LEGACY_MODALITIES,
    PRESENCE_REGIMES,
    MODALITIES,
    history_features,
    presence_feature_dict,
    simulate_history,
    simulate_informative_presence_history,
)
from .paraphrase_bank import load_paraphrase_bank
from .pro_ctcae import PRO_ATTRIBUTES, PRO_INSTRUMENT, PRO_SOURCE, RECALL_DAYS
from .prompts import CLINICAL_SYSTEM_PROMPT
from .reequation import _features_with_roles, draw_equations, resolve_scenario
from .saved_dgp import NOTE_OUTPUT_FORMAT, _clinical_document, _request
from .study_designs import load_bank, question_text

# Fixed reference means and scales let new patient samples share the exact same DGP.
# Age, weight, etc. appearing elsewhere in a record are not additional oracle inputs.
_FEATURE_SPEC = [
    (
        "latest_ecog",
        "Most recent documented ECOG performance score",
        1.1,
        0.85,
        ["confounder", "effect_modifier"],
    ),
    (
        "log_nlr",
        "Natural log of the latest absolute neutrophil to lymphocyte ratio",
        0.75,
        0.55,
        ["confounder"],
    ),
    (
        "creatinine_slope",
        "First-to-last creatinine change in mg/dL per year",
        0.03,
        0.19,
        ["effect_modifier"],
    ),
    (
        "weight_loss_per_year",
        "Percent of first recorded weight lost per year",
        3.2,
        5.5,
        ["confounder", "effect_modifier"],
    ),
    (
        "recent_ed_visits",
        "Emergency encounters during the 180 days before index",
        0.7,
        0.85,
        ["confounder"],
    ),
    (
        "mean_fatigue_interference",
        "Mean recorded PRO-CTCAE fatigue interference across pretreatment assessments",
        1.4,
        1.0,
        ["confounder", "effect_modifier"],
    ),
]
FEATURES = [
    dict(name=name, description=description, type="continuous", roles=roles)
    for name, description, _, _, roles in _FEATURE_SPEC
]
REFERENCE = {
    name: dict(type="continuous", mean=mean, std=scale) for name, _, mean, scale, _ in _FEATURE_SPEC
}
PROBABILITY_COLUMNS = (
    "true_treatment_prob",
    "true_outcome_prob",
    "true_y0_prob",
    "true_y1_prob",
    "true_ite_prob",
    "true_y0",
    "true_y1",
    "true_ite",
)
NOTE_SEPARATOR = "\n\n<new_note>\n\n"


def _schema(features, include_pros):
    clock = [("day_from_index", pa.int32()), ("delta_years", pa.float64())]

    def event_list(*fields):
        return pa.list_(pa.struct([*clock, *fields]))

    result = pa.struct([("component", pa.string()), ("value", pa.float64()), ("unit", pa.string())])
    response = pa.struct(
        [("symptom", pa.string()), ("attribute", pa.string()), ("score", pa.int8())]
    )
    survey = event_list(
        ("instrument", pa.string()), ("recall_days", pa.int8()), ("responses", pa.list_(response))
    )
    vital_fields = [
        (name, pa.int16())
        for name in (
            "systolic_mmhg",
            "diastolic_mmhg",
            "pulse_bpm",
            "respirations_per_min",
            "spo2_pct",
        )
    ]
    return pa.schema(
        [
            ("patient_id", pa.int64()),
            ("notes", event_list(("text", pa.string()))),
            ("labs", event_list(("panel", pa.string()), ("results", pa.list_(result)))),
            (
                "encounters",
                event_list(
                    ("setting", pa.string()),
                    ("icd10cm", pa.list_(pa.string())),
                    ("cpt", pa.list_(pa.string())),
                ),
            ),
            (
                "vitals",
                event_list(("weight_kg", pa.float64()), ("temperature_c", pa.float64()), *vital_fields),
            ),
            *([("pros", survey)] if include_pros else []),
            ("clinical_text", pa.string()),
            ("treatment_indicator", pa.int8()),
            ("outcome_indicator", pa.int8()),
            *(
                (f"true_{f['name']}", pa.string() if f["type"] == "categorical" else pa.float64())
                for f in features
            ),
            *((name, pa.float64()) for name in PROBABILITY_COLUMNS),
        ]
    )


_SEX_SPECIFIC_CANCERS = re.compile(
    r"\b(prostate|testicular|ovarian|cervical|endometrial|uterine|vulvar|vaginal|penile)\b",
    re.IGNORECASE,
)
_NEMOTRON_3_5_RE = re.compile(r"nemotron[-_ ]?3[._]5(?![0-9])", re.IGNORECASE)


def _is_nemotron_3_5(model_name: str | None) -> bool:
    return bool(model_name and _NEMOTRON_3_5_RE.search(str(model_name)))


def _nemotron_3_5_extra_body(*, enable_thinking: bool = False) -> dict:
    """NVIDIA recommended text sampling profile for Nemotron 3.5 (temp=1.0, top_p=0.95)."""
    return {
        "top_p": 0.95,
        "top_k": 0,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
_MAX_TX_INTERACTIONS = 15
_MAX_OUTCOME_INTERACTIONS = 6
_CALIBRATION_DRAWS = 512


def _fast_compute_logit(characteristics, features, summary_stats, equation, treatment=None):
    """O(1)-lookup equivalent of ``synthetic_data.generator._compute_logit``."""
    return _compute_logit(characteristics, features, summary_stats, equation, treatment=treatment)


def _calibration_samples(features, reference, rng, n_draws=_CALIBRATION_DRAWS):
    """Lightweight correlated draws from the feature reference moments for calibration."""
    common = rng.normal(size=n_draws)
    rho = 0.35
    sqrt_rho = float(np.sqrt(rho))
    sqrt_rem = float(np.sqrt(1.0 - rho))
    columns = {}
    for feature in features:
        name = feature["name"]
        stats = reference.get(name, {})
        if feature["type"] == "continuous":
            mean = float(stats.get("mean", 0.0))
            std = float(stats.get("std", 1.0) or 1.0)
            z = sqrt_rho * common + sqrt_rem * rng.normal(size=n_draws)
            columns[name] = mean + std * z
        else:
            probs = stats.get("proportions", {})
            p_present = float(probs.get("present", 0.25))
            p_present = float(np.clip(p_present, 1e-4, 1.0 - 1e-4))
            base_l = float(np.log(p_present / (1.0 - p_present)))
            ps = expit(base_l + 0.25 * common)
            draws = rng.random(n_draws) < ps
            columns[name] = ["present" if flag else "absent" for flag in draws]
    names = [f["name"] for f in features]
    return [{name: columns[name][i] for name in names} for i in range(n_draws)]


def _scale_equation(equation, scale):
    return scale_equation_coefficients(equation, scale)


def _calibrate_intercept(lps, target_rate):
    def error(intercept):
        return float(expit(intercept + lps).mean() - target_rate)

    try:
        return float(brentq(error, -12.0, 12.0))
    except ValueError:
        return -12.0 if error(-12.0) > 0 else 12.0


def _calibrate_longitudinal_equations(features, reference, treatment, outcome, rng):
    """Rescale linear predictors and calibrate intercepts across arbitrary design widths."""
    if len(treatment.get("interactions", ())) > _MAX_TX_INTERACTIONS:
        keep = rng.choice(len(treatment["interactions"]), size=_MAX_TX_INTERACTIONS, replace=False)
        treatment = {
            **treatment,
            "interactions": [treatment["interactions"][int(i)] for i in sorted(keep)],
        }

    # Add modest covariate-by-covariate interactions to outcome_eq for richer SCMs.
    owner_of = {}
    for feature in features:
        if feature["type"] == "continuous":
            owner_of[feature["name"]] = feature["name"]
        else:
            for cat in feature["categories"][1:]:
                owner_of[f"{feature['name']}_{cat}"] = feature["name"]
    out_terms = [t for t in outcome.get("coefficients", {}) if t in owner_of]
    candidate_pairs = [
        (out_terms[i], out_terms[j])
        for i in range(len(out_terms))
        for j in range(i + 1, len(out_terms))
        if owner_of[out_terms[i]] != owner_of[out_terms[j]]
    ]
    if not outcome.get("interactions") and candidate_pairs and rng.random() < 0.65:
        n_pairs = int(rng.integers(1, min(_MAX_OUTCOME_INTERACTIONS, len(candidate_pairs)) + 1))
        chosen = rng.choice(len(candidate_pairs), size=n_pairs, replace=False)
        outcome = {
            **outcome,
            "interactions": [
                {
                    "terms": list(candidate_pairs[int(idx)]),
                    "coefficient": float(rng.uniform(-0.35, 0.35)),
                }
                for idx in sorted(chosen)
            ],
        }

    samples = _calibration_samples(features, reference, rng)
    tx_no_int = {**treatment, "intercept": 0.0}
    out_no_int = {**outcome, "intercept": 0.0}
    tx_lps = np.array(
        [_fast_compute_logit(s, features, reference, tx_no_int, None) for s in samples]
    )
    lp0 = np.array([_fast_compute_logit(s, features, reference, out_no_int, 0) for s in samples])
    lp1 = np.array([_fast_compute_logit(s, features, reference, out_no_int, 1) for s in samples])

    # Occasional unconfounded / RCT-like studies alongside confounded observational ones.
    target_tx_std = 0.0 if rng.random() < 0.08 else float(rng.uniform(0.6, 1.8))
    target_out_std = float(rng.uniform(0.9, 2.0))
    tx_std = float(np.std(tx_lps))
    out_std = max(float(np.std(lp0)), float(np.std(lp1)))
    if tx_std > 1e-8:
        scale = target_tx_std / tx_std
        treatment = _scale_equation(treatment, scale)
        tx_lps = tx_lps * scale
    if out_std > 1e-8:
        scale = target_out_std / out_std
        outcome = _scale_equation(outcome, scale)
        lp0 = lp0 * scale

    target_tx_rate = float(rng.uniform(0.25, 0.75))
    target_ctrl_rate = float(rng.uniform(0.12, 0.82))
    treatment["intercept"] = _calibrate_intercept(tx_lps, target_tx_rate)
    outcome["intercept"] = _calibrate_intercept(lp0, target_ctrl_rate)
    return treatment, outcome


def _validate_note(text, *, allow_sex_terms=False):
    _clinical_document(text)
    # The simulated visit has no sex or gender field for a writer to infer unless
    # the study question itself defines a sex-specific malignancy.
    if not allow_sex_terms and re.search(
        r"\b(male|female|man|woman|he|she|his|her|him|hers)\b", text, re.IGNORECASE
    ):
        raise ValueError("Clinical note introduced an undocumented patient demographic")


def _render_llm_note(
    client, cache_dir, patient_id, note, *, allow_sex_terms=False, realistic_notes=False
):
    pronoun_rule = (
        ""
        if allow_sex_terms
        else "Use 'the patient' throughout because sex and gender are undocumented. "
    )
    if realistic_notes:
        prompt = (
            "Write a realistic, multi-section outpatient medical oncology clinic note "
            "(e.g. Interval History / HPI, Oncology & Past Medical History, Physical Exam, "
            "Assessment & Plan) from the visit facts below.\n"
            "Requirements:\n"
            "- Include EVERY supplied clinical finding and the exact ECOG performance status "
            "score naturally inside the clinical prose (do not drop findings or flip polarity).\n"
            "- Paraphrase naturally using realistic physician wording, synonyms, and standard "
            "oncology abbreviations rather than copying sentences verbatim.\n"
            f"- {pronoun_rule}"
            "Do not invent specific lab numbers, biomarkers, comorbidities, treatments, or "
            "future outcomes beyond the supplied facts.\n"
            "Return just the clinical note.\n\n" + note["text"]
        )
        path = cache_dir / f"patient_{patient_id:06d}" / f"day_{note['day_from_index']}.realistic.json"
        temp = 1.0 if _is_nemotron_3_5(client.config.model_name) else 0.7
        text = _request(
            client,
            path,
            client.config.model_name,
            prompt,
            temp,
            client.config.max_tokens,
            lambda t: _validate_note(t, allow_sex_terms=allow_sex_terms),
            system_prompt=CLINICAL_SYSTEM_PROMPT + NOTE_OUTPUT_FORMAT,
            normalize=unwrap_plain_text_document,
        )
        note["text"] = text.strip()
        return

    # Only the current visit goes to the writer. Keep the numeric ECOG field exact.
    draft, ecog = note["text"].rsplit(" ECOG performance status: ", 1)
    prompt = (
        "Write one short pretreatment clinical note from the visit facts below. "
        "Use only the supplied facts and preserve the findings and their polarity. "
        f"{pronoun_rule}"
        "Do not invent test results, treatments, outcomes, or a numeric performance score. "
        "Return just the clinical note.\n\n" + draft
    )
    path = cache_dir / f"patient_{patient_id:06d}" / f"day_{note['day_from_index']}.json"
    temp = 1.0 if _is_nemotron_3_5(client.config.model_name) else 0.5
    text = _request(
        client,
        path,
        client.config.model_name,
        prompt,
        temp,
        client.config.max_tokens,
        lambda t: _validate_note(t, allow_sex_terms=allow_sex_terms),
        system_prompt=CLINICAL_SYSTEM_PROMPT + NOTE_OUTPUT_FORMAT,
        normalize=unwrap_plain_text_document,
    )
    note["text"] = f"{text.strip()} ECOG performance status: {ecog}"


@dataclass
class LongitudinalDGP:
    features: list
    treatment: dict
    outcome: dict
    schema_version: int = 2
    reference: dict = field(default_factory=lambda: REFERENCE)
    design: dict | None = None
    paraphrase_bank: dict | None = field(default=None, repr=False, compare=False)
    prepared_findings: tuple | None = field(default=None, repr=False, compare=False)
    design_measurements: list | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.design is not None and self.prepared_findings is None:
            measurements, note_findings = sanitized_design_candidates(self.design)
            self.design_measurements = measurements
            self.prepared_findings = prepare_note_findings(
                note_findings, paraphrase_bank=self.paraphrase_bank
            )


def draw_longitudinal_dgp(
    dgp_seed,
    prior=None,
    *,
    schema_version=2,
    design=None,
    paraphrase_bank=None,
    dgp_mode="parametric",
    max_active=None,
):
    """One reproducible study, shared by its context and query patients."""
    if schema_version not in (1, 2):
        raise ValueError(f"Unknown longitudinal schema version: {schema_version}")
    if prior is None:
        prior = "design" if design is not None else "fixed_roles"
    if prior == "design" and design is None:
        raise ValueError("The design prior needs a study design")
    available = [
        f for f in FEATURES if schema_version == 2 or f["name"] != "mean_fatigue_interference"
    ]
    settings = {"name": "longitudinal", "modifier_strength": 3.0, "modifier_main_effects": True}
    reference = REFERENCE
    if design is not None:
        if prior != "design" or schema_version != 2:
            raise ValueError("A study design requires the design prior and five-modality schema")
        roles_rng = np.random.default_rng([dgp_seed, 981])
        if max_active is None:
            available, reference = candidate_features(design, roles_rng)
        else:
            available, reference = candidate_features(design, roles_rng, max_active=max_active)
    if prior in ("mixed", "design"):
        rng = np.random.default_rng([dgp_seed, 923])
        settings.update(
            nonlinearity=str(rng.choice(["none", "threshold", "quadratic"])),
            treatment_effect=float(rng.uniform(-1, 1)),
            modifier_strength=float(rng.uniform(0.5, 4)),
        )
        if prior == "mixed":
            settings["roles"] = {
                "confounder": 1,
                "dual_role": 1,
                "effect_modifier": 1,
                "prognostic": 1,
            }
    elif prior != "fixed_roles":
        raise ValueError(f"Unknown longitudinal prior: {prior}")
    if dgp_mode != "parametric":
        settings["dgp_mode"] = dgp_mode
        settings["nonlinearity"] = "mixed"
        settings["treatment_nonlinearity"] = "mixed"
    scenario = resolve_scenario(settings, available, seed=dgp_seed)
    features = _features_with_roles(available, scenario["roles"])
    treatment, outcome, _, _ = draw_equations(
        features,
        scenario,
        dgp_seed,
        main_coefficient_scale=0.85,
        interaction_coefficient_scale=0.30,
        summary_stats=reference,
    )
    if prior in ("mixed", "design"):
        treatment, outcome = _calibrate_longitudinal_equations(
            features, reference, treatment, outcome, rng
        )
    return LongitudinalDGP(
        features, treatment, outcome, schema_version, reference, design, paraphrase_bank
    )


def sample_longitudinal_patient(
    patient_id,
    *,
    seed,
    dgp,
    note_client=None,
    cache_dir=None,
    omit_absent_prob=0.0,
    style_variation=False,
    realistic_notes=False,
):
    design = dgp.design
    record = simulate_history(
        seed,
        patient_id,
        include_pros=dgp.schema_version == 2,
        question=design["question"] if design else None,
    )
    if design:
        measurements = (
            dgp.design_measurements
            if dgp.design_measurements is not None
            else design["candidates"]["measurements"]
        )
        features = measured_values(record, measurements)
        # Document design-specific findings before any LLM note rendering so
        # the LLM weaves the actual causal chart facts into realistic prose.
        features.update(
            document_findings(
                record["notes"],
                design["candidates"]["note_findings"],
                np.random.default_rng([seed, patient_id, 4]),
                record=record,
                omit_absent_prob=omit_absent_prob,
                style_variation=style_variation,
                prepared=dgp.prepared_findings,
                paraphrase_bank=dgp.paraphrase_bank,
            )
        )
    else:
        features = history_features(record)
    if note_client is not None:
        allow_sex = bool(
            design and _SEX_SPECIFIC_CANCERS.search(design["question"].get("cancer", ""))
        )
        for note in record["notes"]:
            _render_llm_note(
                note_client,
                cache_dir,
                patient_id,
                note,
                allow_sex_terms=allow_sex,
                realistic_notes=realistic_notes,
            )
    # The label-draw stream is independent of every history and its renderer.
    rng = np.random.default_rng([seed, patient_id, 2])
    propensity = float(
        expit(_fast_compute_logit(features, dgp.features, dgp.reference, dgp.treatment))
    )
    lp0 = _fast_compute_logit(features, dgp.features, dgp.reference, dgp.outcome, 0)
    lp1 = _fast_compute_logit(features, dgp.features, dgp.reference, dgp.outcome, 1)
    p0, p1 = potential_outcome_probabilities(lp0, lp1, dgp.outcome)
    treatment = int(rng.random() < propensity)
    observed_p = p1 if treatment else p0
    return dict(
        patient_id=patient_id,
        **record,
        clinical_text=NOTE_SEPARATOR.join(note["text"] for note in record["notes"]),
        treatment_indicator=treatment,
        outcome_indicator=int(rng.random() < observed_p),
        **{f"true_{name}": value for name, value in features.items()},
        true_treatment_prob=propensity,
        true_outcome_prob=observed_p,
        true_y0_prob=p0,
        true_y1_prob=p1,
        true_ite_prob=p1 - p0,
        true_y0=p0,
        true_y1=p1,
        true_ite=p1 - p0,
    )


def generate_longitudinal_cohort(
    output_dir,
    *,
    dataset_size=500,
    seed=42,
    dgp_seed=101,
    llm_config=None,
    num_workers=4,
    prior=None,
    schema_version=2,
    design=None,
    paraphrase_bank=None,
    omit_absent_prob=0.0,
    realistic_notes=False,
):
    """Publish a Parquet cohort with longitudinal observations and the exact DGP."""
    if dataset_size < 1 or num_workers < 1 or seed < 0 or dgp_seed < 0:
        raise ValueError("dataset_size and num_workers must be positive and seeds nonnegative")
    output_dir = Path(output_dir)
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(f"Output directory already contains data: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if prior is None:
        prior = "design" if design is not None else "fixed_roles"
    dgp = draw_longitudinal_dgp(
        dgp_seed,
        prior,
        schema_version=schema_version,
        design=design,
        paraphrase_bank=paraphrase_bank,
    )
    modalities = MODALITIES if schema_version == 2 else LEGACY_MODALITIES
    config = dict(
        generation_mode="longitudinal",
        version=schema_version,
        dataset_size=dataset_size,
        outcome_type="binary",
        seed=seed,
        dgp_seed=dgp_seed,
        prior=prior,
        note_style="llm" if llm_config else "offline",
        clinical_question=(
            question_text(design["question"])
            if design
            else "Risk of progression by six months under oncology regimens A and B."
        ),
        note_model=llm_config.model_name if llm_config else None,
    )
    if llm_config:
        config["note_max_tokens"] = llm_config.max_tokens
    if design:
        config["design_id"] = design["id"]
    counts = dict.fromkeys(modalities, 0)
    schema = _schema(dgp.features, "pros" in modalities)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".longitudinal-") as temporary:
        staging = Path(temporary) / "cohort"
        staging.mkdir()
        with ExitStack() as stack:
            writer = cache_dir = None
            generate_rows = map
            if llm_config:
                cache_dir = output_dir.with_name(output_dir.name + ".note-cache")
                cache_dir.mkdir(exist_ok=True)
                lock = stack.enter_context((cache_dir / "writer.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                writer = stack.enter_context(closing(LLMClient(llm_config)))
                generate_rows = stack.enter_context(ThreadPoolExecutor(max_workers=num_workers)).map
            parquet = stack.enter_context(
                pq.ParquetWriter(staging / "dataset.parquet", schema, compression="zstd")
            )
            make_row = partial(
                sample_longitudinal_patient,
                seed=seed,
                dgp=dgp,
                note_client=writer,
                cache_dir=cache_dir,
                omit_absent_prob=omit_absent_prob,
                realistic_notes=realistic_notes,
            )
            for start in range(0, dataset_size, 64):
                rows = list(generate_rows(make_row, range(start, min(start + 64, dataset_size))))
                parquet.write_table(pa.Table.from_pylist(rows, schema=schema))
                for name in modalities:
                    counts[name] += sum(len(row[name]) for row in rows)
        scores = pq.read_table(
            staging / "dataset.parquet",
            columns=["treatment_indicator", "outcome_indicator", *PROBABILITY_COLUMNS],
        )
        stats = oracle_dataset_statistics(scores.to_pandas())
        # A one-patient example has no sample standard deviation.
        stats = {k: (v if np.isfinite(v) else None) for k, v in stats.items()}
        metadata = dict(
            config=config,
            features=dgp.features,
            **role_lists(dgp.features),
            summary_statistics={f["name"]: dgp.reference[f["name"]] for f in dgp.features},
            treatment_equation=dgp.treatment,
            outcome_equation=dgp.outcome,
            dataset_statistics=stats,
            longitudinal=dict(
                modalities=list(modalities),
                event_counts=counts,
                days_per_year=DAYS_PER_YEAR,
                index_day=0,
                first_delta_years=None,
            ),
        )
        if design:
            metadata["design"] = design
        if "pros" in modalities:
            metadata["longitudinal"]["pros"] = dict(
                instrument=PRO_INSTRUMENT,
                library="adult English v1.0",
                recall_days=RECALL_DAYS,
                attributes=PRO_ATTRIBUTES,
                source=PRO_SOURCE,
            )
        for name, value in [("generation_config.json", config), ("metadata.json", metadata)]:
            (staging / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        staging.rename(output_dir)
    return output_dir


def longitudinal_main(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, prog="python -m synthetic_data.cli longitudinal"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42, help="Patient histories and label draws.")
    parser.add_argument(
        "--dgp-seed", type=int, default=101, help="Treatment and outcome equation draw."
    )
    parser.add_argument("--note-style", choices=("offline", "llm"), default="offline")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prior", choices=("fixed_roles", "mixed"), default="fixed_roles")
    source.add_argument(
        "--design-bank", type=Path, help="Materialize one study from this design bank."
    )
    parser.add_argument("--design-id", help="Design to use from the supplied bank.")
    parser.add_argument(
        "--paraphrase-bank",
        type=Path,
        default=None,
        help="Optional LLM paraphrase + EHR-scaffold sidecar for richer offline notes.",
    )
    parser.add_argument(
        "--omit-absent-prob",
        type=float,
        default=0.0,
        help="Probability of omitting absent findings (positive-only charting).",
    )
    parser.add_argument(
        "--realistic-notes",
        action="store_true",
        help="Prompt the LLM for multi-section clinic notes with woven-in ECOG & paraphrases.",
    )
    parser.add_argument(
        "--disable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass enable_thinking=False in extra_body for reasoning-capable vLLM models.",
    )
    parser.add_argument(
        "--schema-version",
        type=int,
        choices=(1, 2),
        default=2,
        help="Version 2 includes PRO-CTCAE. Use 1 to replay an older study.",
    )
    parser.add_argument("--num-workers", type=int, default=4, help="Parallel LLM note writers.")
    llm = LLMConfig()
    parser.add_argument("--api-url", default=llm.api_base_url)
    parser.add_argument("--model", default=llm.model_name)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=llm.max_tokens,
        help="LLM completion budget per note, including reasoning tokens.",
    )
    args = parser.parse_args(argv)
    if bool(args.design_bank) != bool(args.design_id):
        parser.error("--design-bank and --design-id must be supplied together")
    design = None
    if args.design_bank:
        designs = load_bank(args.design_bank)["designs"]
        design = next((d for d in designs if d["id"] == args.design_id), None)
        if design is None:
            parser.error(f"Unknown design ID: {args.design_id}")
    paraphrase_bank = load_paraphrase_bank(args.paraphrase_bank) if args.paraphrase_bank else None
    llm_config = None
    if args.note_style == "llm":
        if _is_nemotron_3_5(args.model):
            extra_body = _nemotron_3_5_extra_body(enable_thinking=not args.disable_thinking)
            llm_temp = 1.0
        else:
            extra_body = (
                {"chat_template_kwargs": {"enable_thinking": False}}
                if args.disable_thinking
                else None
            )
            llm_temp = llm.temperature
        llm_config = LLMConfig(
            api_base_url=args.api_url,
            model_name=args.model,
            temperature=llm_temp,
            max_tokens=args.max_tokens,
            api_key=os.getenv("OPENAI_API_KEY") or os.getenv("VLLM_API_KEY") or "",
            reject_incomplete=True,
            extra_body=extra_body,
        )
    path = generate_longitudinal_cohort(
        args.output_dir,
        dataset_size=args.dataset_size,
        seed=args.seed,
        dgp_seed=args.dgp_seed,
        prior="design" if design else args.prior,
        design=design,
        paraphrase_bank=paraphrase_bank,
        omit_absent_prob=args.omit_absent_prob,
        realistic_notes=args.realistic_notes,
        schema_version=args.schema_version,
        llm_config=llm_config,
        num_workers=args.num_workers,
    )
    print(f"Wrote {args.dataset_size} longitudinal histories to {path / 'dataset.parquet'}")
    return 0


# ==============================================================================
# INFORMATIVE-PRESENCE, BURSTINESS, & EXHAUSTIVE MODALITY-SUBSET EPISODE ENGINE
# ==============================================================================
_ALL_MODALITY_SUBSETS_2_3: tuple[tuple[str, ...], ...] = tuple(
    subset
    for r in (2, 3)
    for subset in (
        tuple(MODALITIES[i] for i in range(len(MODALITIES)) if (mask >> i) & 1)
        for mask in range(1, 1 << len(MODALITIES))
        if bin(mask).count("1") == r
    )
)
_SINGLE_STRUCTURED_MODALITIES: tuple[tuple[str, ...], ...] = (
    ("pros",),
    ("labs",),
    ("vitals",),
    ("encounters",),
)


def sample_modality_subset(rng: np.random.Generator) -> tuple[str, ...]:
    """Sample across all 31 non-empty modality subsets of ``MODALITIES``.

    Mixture:
      * 25%: full 5-modality (``notes, labs, vitals, encounters, pros``)
      * 20%: 4-modality subsets (50% no-PROs ``notes+labs+vitals+encounters``, 50% other 4-modality)
      * 20%: random 2- or 3-modality subsets (all 20 combinations covered)
      * 20%: notes-only (``("notes",)``)
      * 15%: single-structured-modality-only (evenly across ``pros``, ``labs``, ``vitals``, ``encounters``)
    """
    u = float(rng.random())
    if u < 0.25:
        return MODALITIES
    if u < 0.45:
        if rng.random() < 0.50:
            return ("notes", "labs", "encounters", "vitals")
        drop = str(rng.choice(("notes", "labs", "encounters", "vitals")))
        return tuple(s for s in MODALITIES if s != drop)
    if u < 0.65:
        return _ALL_MODALITY_SUBSETS_2_3[int(rng.integers(len(_ALL_MODALITY_SUBSETS_2_3)))]
    if u < 0.85:
        return ("notes",)
    return _SINGLE_STRUCTURED_MODALITIES[int(rng.integers(len(_SINGLE_STRUCTURED_MODALITIES)))]


def _std_vec(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    sd = float(arr.std())
    return ((arr - float(arr.mean())) / sd).astype(np.float32) if sd > 1e-6 else np.zeros_like(arr)


def _nl_transform(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    mode = str(
        rng.choice(
            ["linear", "threshold", "quadratic", "hinge", "saturating", "band", "asym_sig"],
            p=[0.18, 0.20, 0.18, 0.14, 0.12, 0.10, 0.08],
        )
    )
    if mode == "linear":
        out = z
    elif mode == "threshold":
        out = (z > float(rng.uniform(-0.7, 0.9))).astype(np.float32)
    elif mode == "quadratic":
        out = z * z - 1.0
    elif mode == "hinge":
        out = np.maximum(z - float(rng.uniform(-0.4, 0.8)), 0.0)
    elif mode == "saturating":
        out = np.tanh(float(rng.uniform(0.7, 1.8)) * z)
    elif mode == "band":
        lo = float(rng.uniform(-1.2, -0.3))
        hi = float(rng.uniform(0.3, 1.3))
        out = ((z < lo) | (z > hi)).astype(np.float32)
    else:
        out = expit(float(rng.uniform(1.8, 4.0)) * (z - float(rng.uniform(-0.7, 0.8)))).astype(np.float32)
    return _std_vec(out)


def _orth_interact(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ac = _std_vec(a)
    bc = _std_vec(b)
    prod = ac * bc
    D = np.stack([np.ones_like(ac), ac, bc], axis=1)
    coef = np.linalg.solve(D.T @ D + 1e-4 * np.eye(3, dtype=np.float32), D.T @ prod)
    return _std_vec(prod - D @ coef)


def _conjunction_rules(Z: np.ndarray, pool: np.ndarray, n_rules: int, rng: np.random.Generator) -> np.ndarray:
    n = Z.shape[0]
    acc = np.zeros(n, dtype=np.float32)
    for _ in range(n_rules):
        depth = int(rng.integers(2, min(4, len(pool) + 1)))
        cols = rng.choice(pool, size=depth, replace=False)
        rule = np.ones(n, dtype=np.float32)
        for c in cols:
            cut = float(rng.uniform(-0.7, 0.9))
            sign = 1.0 if rng.random() < 0.5 else -1.0
            if rng.random() < 0.65:
                cond = (sign * (Z[:, int(c)] - cut) > 0.0).astype(np.float32)
            else:
                cond = expit(3.0 * sign * (Z[:, int(c)] - cut)).astype(np.float32)
            rule *= cond
        acc += float(rng.normal(0.0, 1.0)) * _std_vec(rule)
    return _std_vec(acc)


def _extract_modality_identifiable_features(
    record: dict,
    active_modalities: set[str],
    design: dict | None,
    prepared_findings,
    paraphrase_bank,
    omit_absent_prob: float,
    find_rng: np.random.Generator,
    aux_meta: dict[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract clinical & presence feature dicts strictly identifiable from ``active_modalities``."""
    clin: dict[str, float] = {}
    if "labs" in active_modalities and record.get("labs"):
        for comp in ("hemoglobin", "creatinine", "platelets", "neutrophils_abs", "albumin", "wbc", "sodium"):
            vals = [
                (float(p["day_from_index"]), float(it["value"]))
                for p in record["labs"]
                for it in p.get("results") or ()
                if it.get("component") == comp and it.get("value") is not None
            ]
            if vals:
                clin[f"lab.{comp}.last"] = vals[-1][1]
                clin[f"lab.{comp}.mean"] = float(np.mean([v for _, v in vals]))
                clin[f"lab.{comp}.min"] = float(min(v for _, v in vals))
                clin[f"lab.{comp}.change"] = vals[-1][1] - vals[0][1]
    if "vitals" in active_modalities and record.get("vitals"):
        for fld in ("weight_kg", "systolic_mmhg", "pulse_bpm", "spo2_pct", "temperature_c"):
            vals = [
                float(v[fld]) for v in record["vitals"] if v.get(fld) is not None
            ]
            if vals:
                clin[f"vital.{fld}.last"] = vals[-1]
                clin[f"vital.{fld}.change"] = vals[-1] - vals[0]
    if "pros" in active_modalities and record.get("pros"):
        by_key: dict[tuple[str, str], list[float]] = {}
        for form in record["pros"]:
            for r in form.get("responses") or ():
                if r.get("score") is not None:
                    by_key.setdefault((r["symptom"], r["attribute"]), []).append(float(r["score"]))
        for (sym, attr), vals in by_key.items():
            clin[f"pro.{sym}_{attr}.last"] = vals[-1]
            clin[f"pro.{sym}_{attr}.mean"] = float(np.mean(vals))
            clin[f"pro.{sym}_{attr}.change"] = vals[-1] - vals[0]
    if "encounters" in active_modalities and record.get("encounters"):
        encs = record["encounters"]
        clin["enc.total"] = float(np.log1p(len(encs)))
        clin["enc.ed_180"] = float(sum(e.get("setting") == "emergency" and float(e["day_from_index"]) >= -180 for e in encs))
        clin["enc.inpt_180"] = float(sum(e.get("setting") == "inpatient" and float(e["day_from_index"]) >= -180 for e in encs))
        clin["enc.n_codes"] = float(np.log1p(sum(len(e.get("icd10cm") or ()) for e in encs)))
        clin["enc.has_anemia"] = float(any("D64.9" in (e.get("icd10cm") or ()) for e in encs))
        clin["enc.has_aki_ckd"] = float(
            any(c in ("N17.9", "N18.3") for e in encs for c in (e.get("icd10cm") or ()))
        )
    if "notes" in active_modalities and record.get("notes"):
        last_txt = record["notes"][-1]["text"]
        if " ECOG performance status: " in last_txt:
            try:
                clin["note.latest_ecog"] = float(last_txt.rsplit(" ECOG performance status: ", 1)[1].rstrip("."))
            except ValueError:
                pass
        clin["note.ses_barrier"] = float(aux_meta.get("ses_barrier", 0.0))
        if design is not None:
            note_f = document_findings(
                record["notes"],
                design["candidates"]["note_findings"],
                find_rng,
                record=record,
                omit_absent_prob=omit_absent_prob,
                style_variation=True,
                prepared=prepared_findings,
                paraphrase_bank=paraphrase_bank,
            )
            for k, v in note_f.items():
                clin[f"finding.{k}"] = 1.0 if v == "present" else 0.0

    # Presence features strictly visible from active_modalities
    all_pres = presence_feature_dict(record)
    pres: dict[str, float] = {}
    modality_prefix = {
        "labs": ("pres.lab_",),
        "vitals": ("pres.vital_",),
        "pros": ("pres.pro_", "pres.has_pro_modality"),
        "encounters": ("pres.enc_", "pres.ed_", "pres.inpatient_"),
        "notes": ("pres.note_",),
    }
    for s in active_modalities:
        for k, v in all_pres.items():
            if any(k.startswith(pref) for pref in modality_prefix[s]):
                pres[k] = float(v)
    if len(active_modalities) >= 2:
        pres["pres.cross_modal_burst_7d"] = float(all_pres["pres.cross_modal_burst_7d"])
        pres["pres.cross_modal_burst_14d"] = float(all_pres["pres.cross_modal_burst_14d"])
        pres["pres.n_modalities_present"] = float(all_pres["pres.n_modalities_present"])
        if "pros" in active_modalities and "encounters" in active_modalities:
            pres["pres.pro_per_outpt_ratio"] = float(all_pres["pres.pro_per_outpt_ratio"])
    return clin, pres


def sample_informative_presence_episode(
    design: dict | None,
    seed: int,
    step: int,
    n_patients: int,
    *,
    paraphrase_bank=None,
    active_modalities: tuple[str, ...] | None = None,
    presence_regime: str | None = None,
    micro_step: int = 0,
    held_out: bool = False,
    library=None,
    library_prob: float = 0.0,
    include_extra_tabular: bool = False,
    role_hint_prob: float = 0.0,
    include_conversion_effect: bool = False,
) -> tuple[list[dict], dict]:
    """Generate one fast multimodal episode with exhaustive modality subsets, bursts, dropout,
    and nonlinear/interacting presence/SES/clinical causal equations.

    Training episodes (``held_out=False``) seed their patients with the even
    ``2 * (seed * 100003 + step * 97 + micro_step + 1)``. Monitoring and evaluation episodes
    (``held_out=True``) use an odd patient seed from ``np.random.SeedSequence([seed, step,
    micro_step, 91813])``, following the parity rule of ``oci/evaluation/tiers.py`` (odd
    evaluation seeds, even training seeds).

    Library mechanisms: ``library`` is a program source (a callable ``rng -> program``
    returning a tabular-kind ``causal_program_v1``, such as
    ``functools.partial(oci.tabular_pfn.program_prior.sample_library_program, lib)``, or a
    ``causal_programs.Grammar``). With probability ``library_prob`` per episode, drawn
    from a seed stream of its own, the episode's treatment, outcome, and ``true_*`` columns
    come from a drawn program instead of the built-in equations: the program is bound
    (``causal_programs.binding.bind_to_records``) to the episode's modality-identifiable
    features (:func:`library_record_columns`, restricted to the active modalities) and
    simulated with ``causal_programs.simulate_on_records``; unbindable programs are redrawn
    up to 8 times before the episode falls back to the built-in equations. The patients,
    records, and built-in equations draw exactly as without a library, so a built-in
    episode is identical whether or not a library is given. ``prov`` records
    ``mechanism_source`` (``"builtin"`` or ``"library"``) and ``program_sha256`` (the drawn
    program's canonical hash, ``None`` for built-in episodes).
    """
    if not 0.0 <= float(library_prob) <= 1.0:
        raise ValueError("library_prob must be in [0, 1]")
    if library is None and float(library_prob) > 0.0:
        raise ValueError("library_prob > 0 needs a library")
    use_library = False
    sampler = lib_rng = None
    library_fallback = False
    if library is not None and float(library_prob) > 0.0:
        sampler = _library_program_sampler(library)
        lib_rng = np.random.default_rng([int(seed), int(step), int(micro_step), 91813, _LIBRARY_RNG_TAG])
        use_library = bool(lib_rng.random() < float(library_prob))
    ep_rng = np.random.default_rng([int(seed), int(step), int(micro_step), 91813])
    modalities_tuple = active_modalities if active_modalities is not None else sample_modality_subset(ep_rng)
    active_set = set(modalities_tuple)
    regime = presence_regime if presence_regime is not None else str(ep_rng.choice(PRESENCE_REGIMES))
    omit_absent = float(ep_rng.uniform(0.0, 0.65)) if ep_rng.random() < 0.70 else 0.0

    prepared_findings = None
    if design is not None and "notes" in active_set:
        _, note_findings = sanitized_design_candidates(design)
        prepared_findings = prepare_note_findings(note_findings, paraphrase_bank=paraphrase_bank)

    if held_out:
        state = np.random.SeedSequence([int(seed), int(step), int(micro_step), 91813]).generate_state(
            1, dtype=np.uint64
        )
        patient_seed = 2 * int(state[0]) + 1
    else:
        patient_seed = 2 * (int(seed) * 100_003 + int(step) * 97 + int(micro_step) + 1)
    q_info = design["question"] if design is not None else None

    raw_records_list: list[dict] = []
    clin_dicts: list[dict[str, float]] = []
    pres_dicts: list[dict[str, float]] = []
    latents_list: list[dict[str, float]] = []
    for pid in range(int(n_patients)):
        st, aux = simulate_informative_presence_history(
            patient_seed,
            pid,
            include_pros=True,
            question=q_info,
            presence_regime=regime,
            active_modalities=modalities_tuple,
        )
        c_d, p_d = _extract_modality_identifiable_features(
            st,
            active_set,
            design,
            prepared_findings,
            paraphrase_bank,
            omit_absent,
            np.random.default_rng([patient_seed, pid, 41]),
            aux,
        )
        raw_records_list.append(st)
        clin_dicts.append(c_d)
        pres_dicts.append(p_d)
        latents_list.append(aux)

    # Assemble cohort matrices for clinical and presence features (dropping near-constant cols)
    clin_keys = sorted({k for d in clin_dicts for k in d})
    pres_keys = sorted({k for d in pres_dicts for k in d})
    all_keys = clin_keys + pres_keys
    n_c_raw = len(clin_keys)

    M_raw = np.zeros((n_patients, len(all_keys)), dtype=np.float32)
    for i, (cd, pd) in enumerate(zip(clin_dicts, pres_dicts)):
        for j, k in enumerate(clin_keys):
            M_raw[i, j] = float(cd.get(k, 0.0))
        for j, k in enumerate(pres_keys):
            M_raw[i, n_c_raw + j] = float(pd.get(k, 0.0))

    col_sd = M_raw.std(axis=0)
    keep_clin = [j for j in range(n_c_raw) if col_sd[j] > 1e-5]
    keep_pres = [j for j in range(n_c_raw, len(all_keys)) if col_sd[j] > 1e-5]
    if not keep_clin and not keep_pres:
        # Degenerate safeguard (e.g., tiny N with constant features)
        Z_mat = ep_rng.standard_normal((n_patients, 4)).astype(np.float32)
        keep_clin = [0, 1]
        keep_pres = [2, 3]
    else:
        Z_mat = np.zeros_like(M_raw)
        for j in (*keep_clin, *keep_pres):
            Z_mat[:, j] = _std_vec(M_raw[:, j])

    mechanism = None
    if use_library:
        mechanism = _library_presence_mechanism(sampler, clin_dicts, pres_dicts, lib_rng)
        if mechanism is None:
            library_fallback = True
    if mechanism is None:
        mechanism = _builtin_presence_mechanism(ep_rng, Z_mat, keep_clin, keep_pres, latents_list, n_patients)
    true_prop, p0, p1 = mechanism["true_prop"], mechanism["p0"], mechanism["p1"]
    t_obs, y_obs = mechanism["t_obs"], mechanism["y_obs"]
    otype = str(mechanism.get("outcome_type", "binary"))
    ev_obs = mechanism.get("event_obs")
    obs_p = np.where(t_obs == 1, p1, p0)

    rows: list[dict] = []
    for pid in range(n_patients):
        st = raw_records_list[pid]
        row_d = dict(
            patient_id=pid,
            **st,
            clinical_text=NOTE_SEPARATOR.join(n["text"] for n in st["notes"]) if st["notes"] else "",
            treatment_indicator=int(t_obs[pid]),
            outcome_indicator=int(y_obs[pid]) if otype == "binary" else float(y_obs[pid]),
            true_treatment_prob=float(true_prop[pid]),
            true_outcome_prob=float(obs_p[pid]),
            true_y0_prob=float(p0[pid]),
            true_y1_prob=float(p1[pid]),
            true_ite_prob=float(p1[pid] - p0[pid]),
            true_y0=float(p0[pid]),
            true_y1=float(p1[pid]),
            true_ite=float(p1[pid] - p0[pid]),
        )
        if ev_obs is not None:
            row_d["event_indicator"] = int(ev_obs[pid])
        rows.append(row_d)

    prov = {
        "design_id": design["id"] if design is not None else "presence_sim",
        "cancer": design["question"]["cancer"] if design is not None else "lung",
        "width": len(all_keys),
        "active_modalities": list(modalities_tuple),
        "presence_regime": regime,
        "presence_role_mode": mechanism["presence_role_mode"],
        "is_null_hte": bool(mechanism["is_null_hte"]),
        "notes_only": modalities_tuple == ("notes",),
        "patient_seed": int(patient_seed),
        "held_out": bool(held_out),
        "mechanism_source": "library" if "program_sha256" in mechanism else "builtin",
        "program_sha256": mechanism.get("program_sha256"),
    }
    if otype != "binary":
        prov["outcome_type"] = otype
    if "program_sha256" in mechanism:
        for key in ("bound_program_sha256", "program_tag", "program_columns", "program_reads_presence",
                    "library_attempts"):
            prov[key] = mechanism[key]
    if library_fallback:
        prov["library_fallback"] = True

    if include_conversion_effect:
        if "_unified" in mechanism:
            prov["_unified"] = mechanism["_unified"]
        else:
            prov["_conversion_effect"] = mechanism["_conversion_effect"]
    if include_extra_tabular:
        # Build realistic pre-structured patient-level tabular covariates (active clinical subset +
        # noise/stage distractors + realistic MCAR/MAR missingness) using a dedicated RNG stream so
        # all base longitudinal draws remain 100% bit-exact.
        tab_rng = np.random.default_rng([int(seed), int(step), int(micro_step), 0x5441424C])
        all_roles = np.zeros(len(all_keys), dtype=np.int64)
        t_set: set[int] = set()
        y_set: set[int] = set()
        tau_set: set[int] = set()
        if "t_pool" in mechanism:
            t_set = {int(x) for x in mechanism["t_pool"]}
            y_set = {int(x) for x in mechanism["y_pool"]}
            tau_set = {int(x) for x in mechanism["tau_pool"]}
        elif "role_names" in mechanism:
            key_to_j = {k: j for j, k in enumerate(all_keys)}
            refs = mechanism["role_names"]
            t_set = {key_to_j[name] for name in refs["t"] if name in key_to_j}
            y_set = {key_to_j[name] for name in refs["y"] if name in key_to_j}
            tau_set = {key_to_j[name] for name in refs["tau"] if name in key_to_j}
        for j in range(len(all_keys)):
            in_t, in_y, in_e = j in t_set, j in y_set, j in tau_set
            is_c = in_t and (in_y or in_e)
            if is_c and in_e:
                all_roles[j] = 5
            elif in_e:
                all_roles[j] = 4
            elif is_c:
                all_roles[j] = 3
            elif in_y:
                all_roles[j] = 2
            elif in_t:
                all_roles[j] = 1

        clin_valid = [j for j in keep_clin if j < n_c_raw]
        act_clin = [j for j in clin_valid if all_roles[j] > 0]
        inact_clin = [j for j in clin_valid if all_roles[j] == 0]
        rev_frac = float(tab_rng.uniform(0.35, 0.80))
        sel_act = (
            tab_rng.choice(act_clin, size=max(1, int(round(len(act_clin) * rev_frac))), replace=False).tolist()
            if act_clin
            else []
        )
        sel_inact = (
            tab_rng.choice(inact_clin, size=min(len(inact_clin), int(tab_rng.integers(2, 10))), replace=False).tolist()
            if inact_clin
            else []
        )
        sel_cols = sorted(sel_act + sel_inact)
        tab_blocks: list[np.ndarray] = []
        tab_roles_list: list[int] = []
        if sel_cols:
            tab_blocks.append(M_raw[:, sel_cols].astype(np.float32))
            tab_roles_list.extend(int(all_roles[j]) for j in sel_cols)
        # Add realistic patient-level demographics/noise covariates (e.g. one-hot stage + numeric distractors)
        n_noise_num = int(tab_rng.integers(4, 12))
        tab_blocks.append(tab_rng.standard_normal((n_patients, n_noise_num)).astype(np.float32))
        tab_roles_list.extend([0] * n_noise_num)
        stage_cat = tab_rng.integers(0, 4, size=n_patients)
        stage_oh = np.column_stack([(stage_cat == lvl).astype(np.float32) for lvl in (1, 2, 3)])
        tab_blocks.append(stage_oh)
        tab_roles_list.extend([0, 0, 0])

        X_tab = np.concatenate(tab_blocks, axis=1).astype(np.float32)
        if X_tab.shape[1] > 0 and float(tab_rng.random()) < 0.60:
            miss_p = tab_rng.uniform(0.0, 0.25, size=X_tab.shape[1]).astype(np.float32)
            X_tab[tab_rng.random(X_tab.shape) < miss_p[None, :]] = np.nan
        M_tab = (~np.isfinite(X_tab)).astype(np.float32)
        tab_roles = np.asarray(tab_roles_list, dtype=np.int64)
        prov["extra_tabular"] = X_tab
        prov["extra_tabular_M"] = M_tab
        prov["extra_tabular_roles"] = tab_roles
        if float(role_hint_prob) > 0.0:
            rh = _sample_role_hints_local(tab_roles, tab_rng, prob=float(role_hint_prob))
            if rh is not None:
                prov["extra_tabular_role_hints"] = rh.astype(np.float32)
    return rows, prov


def _sample_role_hints_local(
    roles: np.ndarray,
    rng: np.random.Generator,
    *,
    prob: float = 0.50,
    noisy_fraction: float = 0.40,
) -> np.ndarray | None:
    """Pure-NumPy partial/noisy role hint sampler matching ``oci.tabular_pfn.outcomes``."""
    if prob <= 0.0 or len(roles) == 0 or float(rng.random()) >= prob:
        return None
    p = len(roles)
    hints = np.zeros((p, 2), dtype=np.float32)
    true_conf = np.flatnonzero((roles == 3) | (roles == 5))
    true_mod = np.flatnonzero((roles == 4) | (roles == 5))
    keep_rate = float(rng.uniform(0.25, 0.85))
    if len(true_conf) > 0:
        k_c = max(1, int(round(keep_rate * len(true_conf))))
        hints[rng.choice(true_conf, size=min(k_c, len(true_conf)), replace=False), 0] = 1.0
    if len(true_mod) > 0:
        k_m = max(1, int(round(keep_rate * len(true_mod))))
        hints[rng.choice(true_mod, size=min(k_m, len(true_mod)), replace=False), 1] = 1.0
    if float(rng.random()) < noisy_fraction:
        distractor_conf = np.flatnonzero((roles == 0) | (roles == 1) | (roles == 2))
        if len(distractor_conf) > 0:
            n_fp = int(rng.integers(1, min(4, len(distractor_conf)) + 1))
            hints[rng.choice(distractor_conf, size=n_fp, replace=False), 0] = 1.0
        distractor_mod = np.flatnonzero((roles == 0) | (roles == 1) | (roles == 2) | (roles == 3))
        if len(distractor_mod) > 0:
            n_fp = int(rng.integers(1, min(3, len(distractor_mod)) + 1))
            hints[rng.choice(distractor_mod, size=n_fp, replace=False), 1] = 1.0
    return hints if float(hints.sum()) > 0.0 else None


def _builtin_presence_mechanism(
    ep_rng: np.random.Generator,
    Z_mat: np.ndarray,
    keep_clin: list[int],
    keep_pres: list[int],
    latents_list: list[dict[str, float]],
    n_patients: int,
) -> dict:
    """Stream-B's built-in nonlinear/interacting presence, SES, and clinical equations."""
    # Choose episode presence-role mode & null-HTE flag
    is_null_hte = bool(ep_rng.random() < 0.25)
    is_rct = bool(ep_rng.random() < 0.08)
    pres_role_mode = str(
        ep_rng.choice(
            ["presence_nuisance", "presence_modifier", "presence_both", "presence_unused"],
            p=[0.30, 0.25, 0.25, 0.20],
        )
    )
    if not keep_pres:
        pres_role_mode = "presence_unused"
    if not keep_clin and keep_pres:
        pres_role_mode = "presence_both" if not is_null_hte else "presence_nuisance"

    clin_arr = np.asarray(keep_clin, dtype=np.int64)
    pres_arr = np.asarray(keep_pres, dtype=np.int64)

    def _pick(arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
        if len(arr) == 0:
            return np.empty(0, dtype=np.int64)
        k = int(ep_rng.integers(min(lo, len(arr)), min(hi, len(arr)) + 1))
        return ep_rng.choice(arr, size=max(k, 1), replace=False)

    t_pool = _pick(clin_arr, 2, 5)
    y_pool = np.unique(np.concatenate([t_pool, _pick(clin_arr, 1, 4)])) if len(clin_arr) else np.empty(0, dtype=np.int64)
    if pres_role_mode != "presence_unused" and len(pres_arr) > 0:
        pa_sel = _pick(pres_arr, 1, 4)
        t_pa, y_pa = [], []
        for c in pa_sel:
            u = float(ep_rng.random())
            if u < 0.50:
                t_pa.append(int(c))
                y_pa.append(int(c))
            elif u < 0.75:
                t_pa.append(int(c))
            else:
                y_pa.append(int(c))
        if t_pa:
            t_pool = np.unique(np.concatenate([t_pool, np.asarray(t_pa, dtype=np.int64)]))
        if y_pa:
            y_pool = np.unique(np.concatenate([y_pool, np.asarray(y_pa, dtype=np.int64)]))

    # Nonlinear + interacting treatment and baseline outcome equations
    t_signal = np.zeros(n_patients, dtype=np.float32)
    if not is_rct and len(t_pool) > 0:
        phi_t = {int(c): _nl_transform(Z_mat[:, int(c)], ep_rng) for c in t_pool}
        for c in t_pool:
            t_signal += float(ep_rng.normal(0.0, 1.0)) * phi_t[int(c)]
        if len(t_pool) >= 2 and ep_rng.random() < 0.65:
            for _ in range(int(ep_rng.integers(1, min(4, len(t_pool)) + 1))):
                a, b = ep_rng.choice(t_pool, size=2, replace=False)
                t_signal += float(ep_rng.normal(0.0, 0.65)) * _std_vec(phi_t[int(a)] * phi_t[int(b)])
        if len(t_pool) >= 2 and ep_rng.random() < 0.25:
            t_signal += 0.55 * _conjunction_rules(Z_mat, t_pool, int(ep_rng.integers(2, 4)), ep_rng)

    y_base = np.zeros(n_patients, dtype=np.float32)
    if len(y_pool) > 0:
        phi_y = {int(c): _nl_transform(Z_mat[:, int(c)], ep_rng) for c in y_pool}
        for c in y_pool:
            y_base += float(ep_rng.normal(0.0, 1.0)) * phi_y[int(c)]
        if len(y_pool) >= 2 and ep_rng.random() < 0.70:
            for _ in range(int(ep_rng.integers(1, min(5, len(y_pool)) + 1))):
                a, b = ep_rng.choice(y_pool, size=2, replace=False)
                y_base += float(ep_rng.normal(0.0, 0.60)) * _std_vec(phi_y[int(a)] * phi_y[int(b)])
        if len(y_pool) >= 2 and ep_rng.random() < 0.25:
            y_base += 0.55 * _conjunction_rules(Z_mat, y_pool, int(ep_rng.integers(2, 4)), ep_rng)

    # Nonlinear + interacting CATE surface (1D nonlinearities, pairwise interactions, epistasis, conjunctions)
    ht_part = np.zeros(n_patients, dtype=np.float32)
    tau_pool = np.empty(0, dtype=np.int64)
    interaction_modifiers = set()
    if not is_null_hte:
        if pres_role_mode in ("presence_modifier", "presence_both") and len(pres_arr) > 0:
            tau_pool = np.unique(np.concatenate([_pick(pres_arr, 1, 3), _pick(clin_arr, 1, 3)]))
        else:
            tau_pool = _pick(clin_arr, 1, 4) if len(clin_arr) else _pick(pres_arr, 1, 3)

        if len(tau_pool) > 0:
            style = str(ep_rng.choice(["nonlinear_interact", "pure_epistatic", "conjunction"], p=[0.50, 0.25, 0.25]))
            if style == "pure_epistatic" and len(tau_pool) >= 2:
                for _ in range(int(ep_rng.integers(1, min(3, len(tau_pool)) + 1))):
                    a, b = ep_rng.choice(tau_pool, size=2, replace=False)
                    ht_part += float(ep_rng.normal(0.0, 1.0)) * _orth_interact(Z_mat[:, int(a)], Z_mat[:, int(b)])
            elif style == "conjunction" and len(tau_pool) >= 2:
                ht_part += _conjunction_rules(Z_mat, tau_pool, int(ep_rng.integers(2, 5)), ep_rng)
            else:
                phi_h = {int(c): _nl_transform(Z_mat[:, int(c)], ep_rng) for c in tau_pool}
                for c in tau_pool:
                    ht_part += float(ep_rng.normal(0.0, 1.0)) * phi_h[int(c)]
                partners = np.unique(np.concatenate([tau_pool, t_pool, y_pool]))
                if len(partners) >= 2 and ep_rng.random() < 0.70:
                    for _ in range(int(ep_rng.integers(1, min(4, len(tau_pool) + 1) + 1))):
                        a = int(ep_rng.choice(tau_pool))
                        b = int(ep_rng.choice(partners))
                        if a != b:
                            interaction_modifiers.add(b)
                            ht_part += float(ep_rng.normal(0.0, 0.75)) * _std_vec(
                                phi_h.get(a, _nl_transform(Z_mat[:, a], ep_rng))
                                * _nl_transform(Z_mat[:, b], ep_rng)
                            )

    # Optional independent-sign unmeasured confounder (20%, latent access or frailty)
    if ep_rng.random() < 0.20:
        lat_key = "latent_access" if ep_rng.random() < 0.55 else "latent_frailty"
        u_lat = _std_vec(np.array([d[lat_key] for d in latents_list], dtype=np.float32))
        u_str = float(ep_rng.uniform(0.25, 0.65))
        t_signal += (1.0 if ep_rng.random() < 0.5 else -1.0) * u_str * u_lat
        y_base += (1.0 if ep_rng.random() < 0.5 else -1.0) * u_str * u_lat

    # Calibrate treatment propensities and potential outcomes (75% logOR / 25% additive RD)
    if is_rct or float(t_signal.std()) < 1e-6:
        t_lp = np.zeros(n_patients, dtype=np.float64)
    else:
        t_lp = _std_vec(t_signal).astype(np.float64) * float(ep_rng.uniform(0.6, 2.0))
    tx_rate = float(ep_rng.uniform(0.25, 0.75))
    t_lp = t_lp + _calibrate_intercept(t_lp, tx_rate)
    true_prop = np.clip(expit(t_lp), 0.02, 0.98)

    y_lp0 = (_std_vec(y_base).astype(np.float64) * float(ep_rng.uniform(0.8, 1.9))) if float(y_base.std()) > 1e-6 else np.zeros(n_patients, dtype=np.float64)
    ctrl_rate = float(ep_rng.uniform(0.15, 0.78))
    y_lp0 = y_lp0 + _calibrate_intercept(y_lp0, ctrl_rate)

    if ep_rng.random() < 0.25:
        # Bounded additive risk-difference scale
        p0 = np.clip(expit(y_lp0), 0.015, 0.985)
        ate_rd = float(ep_rng.uniform(-0.20, 0.20))
        if is_null_hte or float(ht_part.std()) < 1e-6:
            rd = np.full(n_patients, ate_rd, dtype=np.float64)
        else:
            rd = ate_rd + _std_vec(ht_part).astype(np.float64) * float(ep_rng.uniform(0.06, 0.16))
        p1 = np.clip(p0 + rd, 0.015, 0.985)
        coefficient = 4. * rd
    else:
        # Logistic log-odds scale
        ate_lo = float(ep_rng.uniform(-1.1, 1.1))
        if is_null_hte or float(ht_part.std()) < 1e-6:
            tau_lo = np.full(n_patients, ate_lo, dtype=np.float64)
        else:
            tau_lo = ate_lo + _std_vec(ht_part).astype(np.float64) * float(ep_rng.uniform(0.35, 1.4))
        p0 = expit(y_lp0)
        p1 = expit(y_lp0 + tau_lo)
        coefficient = tau_lo

    t_obs = (ep_rng.random(n_patients) < true_prop).astype(np.int64)
    obs_p = np.where(t_obs == 1, p1, p0)
    y_obs = (ep_rng.random(n_patients) < obs_p).astype(np.int64)
    return {
        "true_prop": true_prop,
        "p0": p0,
        "p1": p1,
        "t_obs": t_obs,
        "y_obs": y_obs,
        "is_null_hte": is_null_hte,
        "presence_role_mode": pres_role_mode,
        "_conversion_effect": coefficient,
        "t_pool": [] if is_rct else t_pool,
        "y_pool": y_pool,
        "tau_pool": sorted(set(tau_pool) | interaction_modifiers) if np.ptp(coefficient) > 0 else [],
    }


_LIBRARY_RNG_TAG = 4507  # separate seed stream, so the built-in path's ep_rng draws never change
_LIBRARY_BIND_ATTEMPTS = 8
_LIBRARY_MIN_OBSERVED_FRAC = 0.10
_LIBRARY_MAX_ORDINAL_LEVELS = 7


def _library_program_sampler(library):
    """``rng -> program`` from a callable or a ``causal_programs.Grammar``."""
    from causal_programs.unified import UnifiedPrior

    if isinstance(library, UnifiedPrior) or callable(library):
        return library
    from causal_programs.grammar import Grammar, sample_program

    if isinstance(library, Grammar):
        return partial(sample_program, library)
    raise TypeError("library must be a callable rng -> causal program, or a causal_programs.Grammar")


def _describe_record_column(vals: np.ndarray, uniq: np.ndarray) -> dict:
    """Binding description (``causal_programs.binding``) of one observed feature column."""
    if uniq.size == 2 and set(uniq.tolist()) <= {0.0, 1.0}:
        return {"type": "binary", "heavy_tailed": False}
    if float(vals.min()) >= 0.0 and bool(np.all(vals == np.round(vals))):
        if uniq.size <= _LIBRARY_MAX_ORDINAL_LEVELS and float(vals.max()) <= 10.0:
            return {"type": "ordinal", "heavy_tailed": False}
        return {"type": "count", "heavy_tailed": True}
    sd = float(vals.std())
    skew = float(np.mean(((vals - float(vals.mean())) / sd) ** 3)) if sd > 0.0 else 0.0
    return {"type": "continuous", "heavy_tailed": bool(abs(skew) > 2.0)}


def library_record_columns(
    clin_dicts: list[dict[str, float]], pres_dicts: list[dict[str, float]]
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Modality-identifiable record columns for library mechanisms.

    Returns ``(records, columns)``: ``records`` maps each feature name to a float64 array with
    NaN where a patient's record lacks the value (for example a lab never drawn), and
    ``columns`` its ``{"type", "heavy_tailed"}`` description: two-valued 0/1 columns are
    binary; nonnegative integer columns with at most 7 distinct values, none above 10, are
    ordinal; other nonnegative integer columns are counts (heavy-tailed); the rest are
    continuous (heavy-tailed when ``|skewness| > 2``). Columns observed in fewer than 10% of patients, or with a single
    observed value, are left out.
    """
    merged = [{**c, **p} for c, p in zip(clin_dicts, pres_dicts)]
    keys = sorted({k for d in clin_dicts for k in d}) + sorted({k for d in pres_dicts for k in d})
    min_obs = max(2, int(np.ceil(_LIBRARY_MIN_OBSERVED_FRAC * len(merged))))
    records: dict[str, np.ndarray] = {}
    columns: dict[str, dict] = {}
    for key in keys:
        v = np.asarray([d.get(key, np.nan) for d in merged], dtype=np.float64)
        obs = np.isfinite(v)
        if int(obs.sum()) < min_obs:
            continue
        vals = v[obs]
        uniq = np.unique(vals)
        if uniq.size < 2:
            continue
        records[key] = v
        columns[key] = _describe_record_column(vals, uniq)
    return records, columns


def _library_presence_mechanism(sampler, clin_dicts, pres_dicts, lib_rng: np.random.Generator) -> dict | None:
    """Draw a library program, bind it to the episode's record columns, and simulate T and Y.

    Programs that cannot be bound (``BindingError``: too few compatible columns, latent
    reads) are redrawn up to ``_LIBRARY_BIND_ATTEMPTS`` times; ``None`` means every draw
    failed (or no column qualifies) and the caller falls back to the built-in equations.
    """
    from causal_programs.binding import BindingError, bind_to_records, record_requires
    from causal_programs.program import simulate_on_records

    from causal_programs.unified import UnifiedPrior, record_study

    records, columns = library_record_columns(clin_dicts, pres_dicts)
    if isinstance(sampler, UnifiedPrior):
        # Even an intercept-only episode follows the same prior. Never switch
        # equations because a chart has too few observed fields.
        draw = record_study(sampler, records or {"constant": np.zeros(len(clin_dicts))}, lib_rng)
        return {**draw, "t_obs": draw["t"], "y_obs": draw["y"], "presence_role_mode": "unified",
                "program_reads_presence": any(k.startswith("pres.") for k in draw["program_columns"])}
    if not columns:
        return None
    for attempt in range(1, _LIBRARY_BIND_ATTEMPTS + 1):
        program = sampler(lib_rng)
        try:
            bound = bind_to_records(program, columns, lib_rng)
        except BindingError:
            continue
        sim = simulate_on_records(bound, records, lib_rng, observed_columns=list(columns),
                                  include_conversion_effect=True)
        reads = record_requires(bound)
        from causal_programs.program import record_role_names

        otype = str(sim["meta"].get("outcome_type", "binary"))
        y_arr = np.asarray(sim["y"], dtype=np.int64 if otype == "binary" else np.float32)
        out = {
            "true_prop": np.asarray(sim["true_propensity"], dtype=np.float64),
            "p0": np.asarray(sim["true_y0"], dtype=np.float64),
            "_conversion_effect": sim["_conversion_effect"],
            "p1": np.asarray(sim["true_y1"], dtype=np.float64),
            "t_obs": np.asarray(sim["t"], dtype=np.int64),
            "y_obs": y_arr,
            "outcome_type": otype,
            "is_null_hte": bool(sim["meta"]["is_null_hte"]),
            "presence_role_mode": "library",
            "program_sha256": str(bound["meta"]["source_program_sha256"]),
            "bound_program_sha256": str(sim["meta"]["program_sha256"]),
            "program_tag": str(sim["meta"].get("tag", "")),
            "program_columns": reads,
            "program_reads_presence": any(k.startswith("pres.") for k in reads),
            "library_attempts": attempt,
            "role_names": record_role_names(bound, is_null_hte=sim["meta"]["is_null_hte"]),
        }
        if "event" in sim:
            out["event_obs"] = np.asarray(sim["event"], dtype=np.float32)
        return out
    return None
