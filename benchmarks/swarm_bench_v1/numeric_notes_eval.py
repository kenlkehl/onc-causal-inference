"""Independent Paraphrased Numeric-Note Repeated-Draw Benchmark (Lexicon E).

Three strictly identifiable, non-cheatable repeated-draw laws designed to test
whether causal pipelines can extract continuous quantitative clinical values and
longitudinal deltas (``delta = last - first``) directly from paraphrased
multi-visit pre-index clinical notes:

1. ``lawN1_paraphrased_num_het`` (binary, identified, R=10, n_ctx=600, n_q=200):
   Confounding and strong heterogeneous CATE driven by BOTH final level and
   longitudinal change of 4 latent quantitative clinical factors written
   exclusively in paraphrased pre-index notes (with comma-formatted thousands,
   attached units, unary minus, indirect/parenthetical syntax, and realistic
   benign numeric distractors).
2. ``lawN2_paraphrased_num_null`` (binary, identified, tau(x) == 0, R=10):
   Identical paraphrased numeric confounding, trajectories, and distractors with
   exact zero treatment effect — tests ATE deconfounding and null specificity.
3. ``lawN3_paraphrased_num_cont_het`` (continuous, identified, R=10):
   Continuous outcome with paraphrased numeric confounding and heterogeneous
   CATE driven by longitudinal numeric delta and severity.

Guarantees:
- 0% phrase / note-type overlap with Tier 1, Tier 2A, Tier 2B, Tier 2C, and
  Lexicon D (``repeated_draw_eval.py``).
- ZERO structured ``labs``/``vitals``/``pros`` and ZERO ``X_manual`` columns
  carrying any latent numeric factor (``X_manual`` holds strictly independent
  generic demographic/noise columns).
- Exact measurability: every latent ``last`` and ``delta = last - first`` used
  by ``e``, ``mu0``, and ``mu1`` is computed from the exact printed rounded
  numbers rendered into the notes, with population standardization frozen ONCE
  on ``N_ref = 20,000`` reference draws (zero per-cohort drift).
- Opaque concealed ``study_id``s (``rd_n01_d000``, etc.) with zero regime hints.
"""
from __future__ import annotations

import math
from typing import Any, Literal, Mapping

import numpy as np
from scipy.special import expit

from oci.swarm_pipeline.schema import FactualStudy, PatientHistory, PatientNote
from .oracles import exact_eif_ate_bounds
from .repeated_draw_eval import RepeatedDrawLaw
from .schema import OracleTruth

# ---------------------------------------------------------------------------
# Brand-New Lexicon E (0% overlap with Tier 1, 2A, 2B, 2C, and Lexicon D)
# ---------------------------------------------------------------------------

_LEXICON_E_NOTE_TYPES: tuple[str, ...] = (
    "tumor_board_addendum",
    "infusion_suite_assessment",
    "diagnostic_imaging_digest",
    "ambulatory_chemo_flowsheet",
    "subspecialty_consult_summary",
)

_LEXICON_E_TEMPLATES: dict[str, tuple[str, ...]] = {
    "platelet_count": (
        "Peripheral thrombocyte count measured {val} per microliter today.",
        "Plt returned at {val}/uL (reference 150,000-400,000) without clumping.",
        "Automated smear shows platelets of {val} cells/uL prior to dosing.",
        "Megakaryocytic reserve check: PLT={val}/uL on morning venipuncture.",
        "Interval hematology documents a platelet concentration around {val} per uL.",
    ),
    "lesion_diameter": (
        "Dominant pulmonary nodule measures {val}cm along its longest axis.",
        "Target mass diameter ({val} cm on axial CT) was reviewed at conference.",
        "Index lesion spanned {val}cm in greatest transverse dimension.",
        "Radiology caliper recorded a primary tumor size of {val} cm.",
        "Cross-sectional scan notes longest lesion extent at {val}cm today.",
    ),
    "serum_ldh": (
        "Venous lactate dehydrogenase resulted at {val} U/L (normal 120-240).",
        "Serum LDH={val}U/L reflects interval cellular turnover.",
        "Metabolic chemistry shows an LDH concentration of {val} units/L.",
        "Interval dehydrogenase assay (LDH {val} U/L) was finalized.",
        "Circulating lactate dehydrogenase measured {val}U/L this visit.",
    ),
    "weight_change_pct": (
        "Documented interval body weight shift of {val}% from onboarding baseline.",
        "Nutritional review recorded {val}% net mass change over recent weeks.",
        "Patient exhibited a {val}% anthropometric weight fluctuation.",
        "Clinic scale summary: weight delta {val}% compared with prior quarter.",
        "Recorded somatic mass trajectory stands at {val}% relative change.",
    ),
}

# Realistic benign numeric distractors (strictly independent of A and Y!)
_LEXICON_E_DISTRACTOR_DATES: tuple[str, ...] = (
    "2024-03-15",
    "2023-11-08",
    "04/18/2024",
    "09/27/2023",
    "March 12, 2024",
    "October 5, 2023",
)
_LEXICON_E_DISTRACTOR_YEARS: tuple[str, ...] = ("2018", "2019", "2020", "2021", "2022")
_LEXICON_E_DISTRACTOR_CODES: tuple[str, ...] = (
    "ICD-10 R05.9",
    "AJCC T2N0M0",
    "AJCC T3N1M0",
    "panel BRCA1",
    "marker TP53",
    "assay HER2",
    "code C34.90",
)
_LEXICON_E_DISTRACTOR_RANGES: tuple[str, ...] = (
    "reference range (12.0-16.0)",
    "protocol grade-2 threshold",
    "window 10.5-14.5",
    "clinic ext. 555-0148",
    "paging line 555-0192",
)
_LEXICON_E_BOILERPLATE: tuple[str, ...] = (
    "Parking validation voucher issued at ambulatory check-out kiosk.",
    "Electronic patient portal messaging preferences reconfirmed with desk staff.",
    "Caregiver contact phone directory verified in institutional registry.",
    "Routine interpreter waiver documented on ambulatory intake sheet.",
)

_MANUAL_NOISE_NAMES: tuple[str, ...] = (
    "demo_age_z",
    "demo_bmi_z",
    "demo_noise_0",
    "demo_noise_1",
    "demo_noise_2",
    "demo_noise_3",
)

_FACTOR_NAMES: tuple[str, ...] = (
    "platelet_count",
    "lesion_diameter",
    "serum_ldh",
    "weight_change_pct",
)


def _format_factor_value(fname: str, val: float) -> str:
    if fname == "platelet_count":
        return f"{int(round(val)):,}"
    if fname == "lesion_diameter":
        return f"{val:.1f}"
    if fname == "serum_ldh":
        iv = int(round(val))
        return f"{iv:,}" if iv >= 1000 else f"{iv}"
    if fname == "weight_change_pct":
        return f"{val:+.1f}"
    raise ValueError(f"Unknown factor: {fname!r}")


def _quantize_factor_value(fname: str, val: np.ndarray) -> np.ndarray:
    """Quantize to exact rendered precision so DGP truth is 100% measurable from note text."""
    if fname == "platelet_count":
        return np.round(np.clip(val, 35_000.0, 480_000.0) / 500.0) * 500.0
    if fname == "lesion_diameter":
        return np.round(np.clip(val, 0.5, 11.5), 1)
    if fname == "serum_ldh":
        return np.round(np.clip(val, 110.0, 1650.0))
    if fname == "weight_change_pct":
        return np.round(np.clip(val, -18.0, 9.0), 1)
    raise ValueError(f"Unknown factor: {fname!r}")


def _sample_numeric_notes_cohort(
    n: int,
    rng: np.random.Generator,
    *,
    render_notes: bool = True,
) -> tuple[tuple[PatientHistory, ...], dict[str, np.ndarray]]:
    """Sample multi-visit quantitative clinical factors and render paraphrased notes.

    Returns ``(histories, exact_features)`` where ``exact_features`` contains the
    exact printed ``last_<factor>`` and ``delta_<factor>`` (= last - first)
    computed strictly from the exact quantized values rendered into the notes.
    """
    # Weak realistic inter-factor baseline correlation + independent longitudinal slopes
    g_burden = rng.standard_normal(n)
    z0_plt = -0.30 * g_burden + math.sqrt(1.0 - 0.09) * rng.standard_normal(n)
    z0_les = 0.40 * g_burden + math.sqrt(1.0 - 0.16) * rng.standard_normal(n)
    z0_ldh = 0.40 * g_burden + math.sqrt(1.0 - 0.16) * rng.standard_normal(n)
    z0_wt = -0.25 * g_burden + math.sqrt(1.0 - 0.0625) * rng.standard_normal(n)

    # Independent longitudinal changes from first visit to last visit
    dz_plt = rng.standard_normal(n)
    dz_les = rng.standard_normal(n)
    dz_ldh = rng.standard_normal(n)
    dz_wt = rng.standard_normal(n)

    # Map to realistic clinical scales (first & last visit targets)
    plt_first = 215_000.0 + 70_000.0 * z0_plt
    plt_last = plt_first + 48_000.0 * dz_plt

    les_first = 3.8 + 1.5 * z0_les
    les_last = les_first + 1.35 * dz_les

    ldh_first = np.exp(5.65 + 0.42 * z0_ldh)
    ldh_last = np.exp(5.65 + 0.42 * z0_ldh + 0.34 * dz_ldh)

    wt_first = -2.0 + 3.2 * z0_wt
    wt_last = wt_first + 3.6 * dz_wt

    raw_first = {
        "platelet_count": _quantize_factor_value("platelet_count", plt_first),
        "lesion_diameter": _quantize_factor_value("lesion_diameter", les_first),
        "serum_ldh": _quantize_factor_value("serum_ldh", ldh_first),
        "weight_change_pct": _quantize_factor_value("weight_change_pct", wt_first),
    }
    raw_last = {
        "platelet_count": _quantize_factor_value("platelet_count", plt_last),
        "lesion_diameter": _quantize_factor_value("lesion_diameter", les_last),
        "serum_ldh": _quantize_factor_value("serum_ldh", ldh_last),
        "weight_change_pct": _quantize_factor_value("weight_change_pct", wt_last),
    }

    exact_feats: dict[str, np.ndarray] = {}
    for fn in _FACTOR_NAMES:
        exact_feats[f"last_{fn}"] = raw_last[fn]
        exact_feats[f"delta_{fn}"] = raw_last[fn] - raw_first[fn]

    if not render_notes:
        return (), exact_feats

    histories: list[PatientHistory] = []
    for i in range(n):
        n_vis = int(rng.integers(3, 6))  # 3 to 5 pre-index visits
        # Distinct pre-index days strictly <= 0, spanning roughly [-150, 0]
        days = -np.sort(rng.choice(np.arange(0, 150), size=n_vis, replace=False))[::-1]
        span = max(float(days[-1] - days[0]), 1.0)
        mrn_num = int(rng.integers(10_000_000, 99_999_999))
        notes: list[PatientNote] = []

        for kv, d_int in enumerate(days):
            d_f = float(d_int)
            frac = float(d_int - days[0]) / span
            # Header + realistic benign numeric distractors (independent of A & Y!)
            d_date = str(_LEXICON_E_DISTRACTOR_DATES[int(rng.integers(0, len(_LEXICON_E_DISTRACTOR_DATES)))])
            d_year = str(_LEXICON_E_DISTRACTOR_YEARS[int(rng.integers(0, len(_LEXICON_E_DISTRACTOR_YEARS)))])
            d_code = str(_LEXICON_E_DISTRACTOR_CODES[int(rng.integers(0, len(_LEXICON_E_DISTRACTOR_CODES)))])
            d_rng = str(_LEXICON_E_DISTRACTOR_RANGES[int(rng.integers(0, len(_LEXICON_E_DISTRACTOR_RANGES)))])
            bp = str(_LEXICON_E_BOILERPLATE[int(rng.integers(0, len(_LEXICON_E_BOILERPLATE)))])

            lines: list[str] = [
                f"[Day {int(d_int)}] Visit date {d_date} | MRN {mrn_num} | {d_code} (baseline yr {d_year})."
            ]
            # Emit each of the 4 clinical factors using randomized paraphrased templates
            perm = rng.permutation(len(_FACTOR_NAMES))
            for item_num, f_idx in enumerate(perm, start=1):
                fn = _FACTOR_NAMES[int(f_idx)]
                if kv == 0:
                    v_ij = float(raw_first[fn][i])
                elif kv == n_vis - 1:
                    v_ij = float(raw_last[fn][i])
                else:
                    # Smooth intermediate visit value with tiny realistic measurement jitter
                    interp = float(raw_first[fn][i]) + frac * float(raw_last[fn][i] - raw_first[fn][i])
                    jitter_sd = {
                        "platelet_count": 4_000.0,
                        "lesion_diameter": 0.15,
                        "serum_ldh": 15.0,
                        "weight_change_pct": 0.3,
                    }[fn]
                    v_ij = float(_quantize_factor_value(fn, np.array([interp + rng.normal(0.0, jitter_sd)]))[0])
                tmpl_bank = _LEXICON_E_TEMPLATES[fn]
                tmpl = str(tmpl_bank[int(rng.integers(0, len(tmpl_bank)))])
                sent = tmpl.format(val=_format_factor_value(fn, v_ij))
                lines.append(f"{item_num}. {sent}")

            lines.append(f"Note metadata: {d_rng}. {bp}")
            notes.append(
                PatientNote(
                    day=d_f,
                    note_type=str(_LEXICON_E_NOTE_TYPES[(kv + i) % len(_LEXICON_E_NOTE_TYPES)]),
                    text=" ".join(lines),
                )
            )
        notes.sort(key=lambda nt: nt.day)
        histories.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))

    return tuple(histories), exact_feats


def _build_paraphrased_numeric_law(
    law_id: str,
    concealed_prefix: str,
    outcome_type: Literal["binary", "continuous"],
    *,
    is_null: bool,
    ref_seed: int,
    draw_base_seed: int,
    default_reps: int = 10,
) -> RepeatedDrawLaw:
    """Build one frozen-law paraphrased numeric-note repeated-draw specification."""
    n_ctx, n_q = 600, 200
    n_ref = 20_000

    # Freeze reference-population standardization constants ONCE per law!
    _, ref_feats = _sample_numeric_notes_cohort(n_ref, np.random.default_rng(ref_seed), render_notes=False)
    feat_keys = (
        "last_platelet_count",
        "delta_platelet_count",
        "last_lesion_diameter",
        "delta_lesion_diameter",
        "last_serum_ldh",
        "delta_serum_ldh",
        "last_weight_change_pct",
        "delta_weight_change_pct",
    )

    def _transform_raw(feats: Mapping[str, np.ndarray]) -> np.ndarray:
        cols = []
        for k in feat_keys:
            v = np.asarray(feats[k], dtype=np.float64)
            # Log-scale right-skewed serum LDH level for clean bounded linear-in-transformed-scale DGP
            if k == "last_serum_ldh":
                v = np.log(np.maximum(v, 50.0))
            cols.append(v)
        return np.column_stack(cols)

    M_ref = _transform_raw(ref_feats)
    m_mean = M_ref.mean(axis=0)
    m_sd = np.maximum(M_ref.std(axis=0), 1e-6)

    def _eval(feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        # Columns: 0:last_plt, 1:delta_plt, 2:last_les, 3:delta_les, 4:last_log_ldh, 5:delta_ldh, 6:last_wt, 7:delta_wt
        Z = (_transform_raw(feats) - m_mean[None, :]) / m_sd[None, :]
        # Strong confounding driven by BOTH numeric levels and longitudinal deltas
        eta_e = (
            -0.10
            + 0.65 * Z[:, 2]  # last_lesion_diameter
            + 0.50 * Z[:, 3]  # delta_lesion_diameter
            + 0.55 * Z[:, 4]  # last_serum_ldh
            - 0.45 * Z[:, 0]  # last_platelet_count
            - 0.35 * Z[:, 7]  # delta_weight_change_pct
        )
        prop = np.clip(expit(eta_e), 0.08, 0.92)

        if outcome_type == "binary":
            eta_b = (
                -0.30
                + 0.65 * Z[:, 2]
                + 0.50 * Z[:, 3]
                + 0.55 * Z[:, 4]
                - 0.45 * Z[:, 0]
                - 0.40 * Z[:, 7]
            )
            if is_null:
                mu0 = expit(eta_b)
                mu1 = mu0.copy()
            else:
                # Strong heterogeneous CATE driven by BOTH level & longitudinal delta
                tau_eta = (
                    0.22
                    + 0.80 * Z[:, 4]  # last_serum_ldh
                    + 0.70 * Z[:, 3]  # delta_lesion_diameter
                    - 0.55 * Z[:, 0]  # last_platelet_count
                    - 0.50 * Z[:, 7]  # delta_weight_change_pct
                )
                mu0 = expit(eta_b - 0.5 * tau_eta)
                mu1 = expit(eta_b + 0.5 * tau_eta)
            return {
                "prop": prop,
                "mu0": mu0,
                "mu1": mu1,
                "cate": mu1 - mu0,
                "sigma0_sq": mu0 * (1.0 - mu0),
                "sigma1_sq": mu1 * (1.0 - mu1),
            }

        # Continuous outcome (noise SD = 1.0)
        b_cont = (
            0.90 * Z[:, 2]
            + 0.70 * Z[:, 3]
            + 0.75 * Z[:, 4]
            - 0.60 * Z[:, 0]
            - 0.55 * Z[:, 7]
        )
        if is_null:
            cate = np.zeros(len(Z), dtype=np.float64)
        else:
            cate = (
                0.35
                + 0.65 * Z[:, 3]  # delta_lesion_diameter
                + 0.60 * Z[:, 5]  # delta_serum_ldh
                + 0.50 * Z[:, 2]  # last_lesion_diameter
                - 0.45 * Z[:, 0]  # last_platelet_count
                - 0.40 * Z[:, 7]  # delta_weight_change_pct
            )
        mu0 = b_cont - 0.5 * cate
        mu1 = b_cont + 0.5 * cate
        return {
            "prop": prop,
            "mu0": mu0,
            "mu1": mu1,
            "cate": cate,
            "sigma0_sq": np.ones(len(Z), dtype=np.float64),
            "sigma1_sq": np.ones(len(Z), dtype=np.float64),
        }

    ev_ref = _eval(ref_feats)
    eif = exact_eif_ate_bounds(
        ev_ref["mu0"],
        ev_ref["mu1"],
        ev_ref["prop"],
        ev_ref["sigma0_sq"],
        ev_ref["sigma1_sq"],
        n_ctx,
    )
    if outcome_type == "binary":
        y_scale = 1.0
    else:
        y_var = float(
            np.var((1.0 - ev_ref["prop"]) * ev_ref["mu0"] + ev_ref["prop"] * ev_ref["mu1"])
            + np.mean((1.0 - ev_ref["prop"]) * ev_ref["sigma0_sq"] + ev_ref["prop"] * ev_ref["sigma1_sq"])
        )
        y_scale = math.sqrt(max(y_var, 1e-12))

    # Compute naive observational ATE bias on reference population (verifies genuine confounding!)
    e_r = ev_ref["prop"]
    naive_diff = float(np.sum(e_r * ev_ref["mu1"]) / np.sum(e_r) - np.sum((1.0 - e_r) * ev_ref["mu0"]) / np.sum(1.0 - e_r))
    naive_bias_pop = float(naive_diff - eif["ate_pop"])

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([draw_base_seed, draw_idx])
        h_ctx, f_ctx = _sample_numeric_notes_cohort(n_ctx, r, render_notes=True)
        h_q, f_q = _sample_numeric_notes_cohort(n_q, r, render_notes=True)
        ev_c, ev_q = _eval(f_ctx), _eval(f_q)

        # Strictly independent generic demographic/noise tabular columns (ZERO latent factors!)
        X_ctx = r.standard_normal((n_ctx, len(_MANUAL_NOISE_NAMES)))
        X_q = r.standard_normal((n_q, len(_MANUAL_NOISE_NAMES)))

        A_ctx = (r.random(n_ctx) < ev_c["prop"]).astype(np.int8)
        if outcome_type == "binary":
            Y_ctx = (r.random(n_ctx) < np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])).astype(np.float64)
        else:
            Y_ctx = (np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"]) + r.standard_normal(n_ctx)).astype(np.float64)

        sid = f"{concealed_prefix}_d{draw_idx:03d}"
        study = FactualStudy(
            study_id=sid,
            outcome_type=outcome_type,
            modality="multimodal",
            A_ctx=A_ctx,
            Y_ctx=Y_ctx,
            n_q=n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=_MANUAL_NOISE_NAMES,
            histories_ctx=h_ctx,
            histories_q=h_q,
        )
        truth = OracleTruth(
            study_id=sid,
            tier="numeric_notes_eval",
            regime=law_id,
            outcome_type=outcome_type,
            modality="multimodal",
            n_ctx=n_ctx,
            n_q=n_q,
            mu0_q=ev_q["mu0"].copy(),
            mu1_q=ev_q["mu1"].copy(),
            cate_q=ev_q["cate"].copy(),
            prop_q=ev_q["prop"].copy(),
            sigma0_sq_q=ev_q["sigma0_sq"].copy(),
            sigma1_sq_q=ev_q["sigma1_sq"].copy(),
            ate_pop=eif["ate_pop"],
            ate_query=float(np.mean(ev_q["cate"])),
            eif_var_pop=eif["eif_var_pop"],
            eif_se_n=eif["eif_se_n"],
            kappa_ess=eif["kappa_ess"],
            ess_n=eif["ess_n"],
            outcome_scale=y_scale,
            is_null_cate=is_null,
            is_exact_zero_effect=is_null,
            active_manual_cols=(),  # ZERO structured tabular columns carry causal signal!
            metadata={
                "law_id": law_id,
                "lexicon": "E",
                "naive_bias_pop": naive_bias_pop,
                "naive_bias_over_eif_se": abs(naive_bias_pop) / max(eif["eif_se_n"], 1e-12),
                "true_cate_sd_ref": float(np.std(ev_ref["cate"])),
            },
        )
        return study, truth

    desc = (
        f"Paraphrased quantitative multi-visit clinical notes ({outcome_type}, "
        f"{'exact null' if is_null else 'level+delta het'}, Lexicon E, zero structured labs)"
    )
    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix=concealed_prefix,
        description=desc,
        identification_stratum="identifiable",
        outcome_type=outcome_type,
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=default_reps,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        target_population="Fixed-law Lexicon E paraphrased multi-visit quantitative clinical cohort",
        adjustment_assumption="Exact unconfoundedness given quantitative levels & deltas printed in pre-index notes",
        censoring_assumption=f"None (uncensored {outcome_type})",
        sampler=_sampler,
        metadata={
            "lexicon": "E",
            "naive_bias_pop": naive_bias_pop,
            "naive_bias_over_eif_se": abs(naive_bias_pop) / max(eif["eif_se_n"], 1e-12),
            "true_cate_sd_ref": float(np.std(ev_ref["cate"])),
            "ate_pop": eif["ate_pop"],
            "eif_se_n": eif["eif_se_n"],
            "ess_n": eif["ess_n"],
        },
    )


def get_numeric_note_laws() -> list[RepeatedDrawLaw]:
    """Return all 3 independent paraphrased numeric-note repeated-draw laws."""
    return [
        _build_paraphrased_numeric_law(
            "lawN1_paraphrased_num_het",
            "rd_n01",
            "binary",
            is_null=False,
            ref_seed=71001,
            draw_base_seed=710010,
            default_reps=10,
        ),
        _build_paraphrased_numeric_law(
            "lawN2_paraphrased_num_null",
            "rd_n02",
            "binary",
            is_null=True,
            ref_seed=71002,
            draw_base_seed=710020,
            default_reps=10,
        ),
        _build_paraphrased_numeric_law(
            "lawN3_paraphrased_num_cont_het",
            "rd_n03",
            "continuous",
            is_null=False,
            ref_seed=71003,
            draw_base_seed=710030,
            default_reps=10,
        ),
    ]


__all__ = [
    "_LEXICON_E_BOILERPLATE",
    "_LEXICON_E_DISTRACTOR_CODES",
    "_LEXICON_E_DISTRACTOR_DATES",
    "_LEXICON_E_DISTRACTOR_RANGES",
    "_LEXICON_E_DISTRACTOR_YEARS",
    "_LEXICON_E_NOTE_TYPES",
    "_LEXICON_E_TEMPLATES",
    "get_numeric_note_laws",
]
