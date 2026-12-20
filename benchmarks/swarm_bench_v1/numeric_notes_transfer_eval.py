"""Harder Unseen-Template & Overlapping-Unit Numeric-Note Transfer Benchmark (Lexicon F).

Directly addresses Astra follow-up audit §7.1 & §8.4 by stress-testing numeric
trajectory extraction from free-text clinical notes under five simultaneous
transfer hazards that break naive unit-bucket or template-memorizing extractors:

1. **Strictly disjoint train vs query phrasing templates**: Every clinical factor
   uses 4 train-only templates in ``histories_ctx`` and 4 completely unseen
   query-only templates in ``histories_q`` (0% template overlap between splits).
2. **Two pairs of distinct clinical factors sharing the SAME unit family and
   overlapping numeric ranges**:
   - Count family (``cells/uL``, ``/uL``, ``K/uL``, ``x10^3/uL``):
     ``anc_count`` (Absolute Neutrophil Count, 500-9,500 /uL) vs
     ``lymph_count`` (Absolute Lymphocyte Count, 600-8,000 /uL), entering
     propensity, baseline outcome, and CATE with **opposite signs**.
   - Length family (``cm``, ``mm``):
     ``splenic_span`` (Spleen length, 8.0-22.0 cm) vs
     ``hepatic_span`` (Liver span, 9.0-23.0 cm), also with **opposite signs**.
   A units-only parser merges same-unit factors and suffers catastrophic
   cancellation on the causal difference contrasts ``Z(f1) - Z(f2)``.
3. **Mixed equivalent units with train->query unit distribution shift**:
   Context notes use 75% base units (``cells/uL``, ``/uL``, ``cm``) and 25%
   scaled units (``K/uL``, ``x10^3/uL``, ``mm``); query notes reverse to 25%
   base / 75% scaled units (with exact lossless unit quantization).
4. **Incomplete / irregular missing visits**:
   Each patient has 2-5 visits with ~32% random factor omission per visit; all
   truth quantities (``last_<factor>``, ``delta_<factor> = last_obs - first_obs``)
   are strictly measurable from the actually rendered mentions.
5. **Historical and negated numeric distractors sharing the exact same units**:
   Every note includes realistic historical/negated/cutoff distractors written
   in ``cells/uL``, ``K/uL``, ``cm``, and ``mm`` (strictly independent of A, Y).

Also provides:
- ``evaluate_extraction_fidelity()``: separates representation/extraction
  recovery (per-factor unseen-template R^2, same-unit false-join rate,
  same-unit difference R^2, distractor leakage) from downstream causal error.
- ``UnitsOnlyParserControl``: prespecified units-only regex parser + causal
  backbone proving failure on same-unit overlapping factors.
- ``StructuredOracleControl``: causal backbone receiving exact ground-truth
  observed factors (stored strictly in ``OracleTruth.metadata``, NEVER in
  ``FactualStudy``) to establish the structured-feature ceiling.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy.special import expit
from sklearn.linear_model import RidgeCV

from oci.swarm_pipeline.schema import (
    CausalEstimator,
    CausalPrediction,
    FactualStudy,
    PatientHistory,
    PatientNote,
)
from .baselines import CrossFitDRRidgeBaseline
from .oracles import exact_eif_ate_bounds
from .repeated_draw_eval import RepeatedDrawLaw
from .schema import OracleTruth

# ---------------------------------------------------------------------------
# Brand-New Lexicon F (0% overlap with Tier 1, 2A, 2B, 2C, Lexicon D, Lexicon E)
# ---------------------------------------------------------------------------

_LEXICON_F_NOTE_TYPES: tuple[str, ...] = (
    "hematology_transfer_note",
    "radiology_organometry_brief",
    "outpatient_infusion_handoff",
    "pretherapy_chart_abstract",
    "care_coordination_synopsis",
)

_LEXICON_F_TRAIN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "anc_count": (
        "Neutrophil differential yielded an ANC of {val}.",
        "Absolute granulocyte tally registered {val} prior to cycle.",
        "Segmented neutrophil count stood at {val} on automated smear.",
        "Pre-infusion ANC resulted at {val} without bandemia.",
    ),
    "lymph_count": (
        "Absolute lymphocyte tally returned at {val} on differential.",
        "Circulating ALC measured {val} at pre-visit phlebotomy.",
        "Lymphoid cell concentration stood at {val} prior to therapy.",
        "Peripheral lymphocyte reserve resulted at {val} today.",
    ),
    "splenic_span": (
        "Craniocaudal spleen length spanned {val} on abdominal imaging.",
        "Splenic axis measured {val} along its longitudinal pole.",
        "Left upper quadrant sonogram noted a spleen size of {val}.",
        "Cross-sectional organometry recorded splenic span at {val}.",
    ),
    "hepatic_span": (
        "Midclavicular liver span measured {val} on abdominal imaging.",
        "Right hepatic lobe length registered {val} along vertical axis.",
        "Hepatobiliary ultrasound recorded hepatic span of {val}.",
        "Liver craniocaudal extent stood at {val} without focal mass.",
    ),
}

_LEXICON_F_QUERY_TEMPLATES: dict[str, tuple[str, ...]] = {
    "anc_count": (
        "Polymorphonuclear leukocyte reserve checked at {val} today.",
        "Circulating mature neutrophils measured {val} on morning draw.",
        "Myeloid neutrophil concentration documented as {val} before dosing.",
        "Granulocytic ANC level recorded at {val} on clinic chemistry.",
    ),
    "lymph_count": (
        "Mononuclear lymphocyte fraction registered {val} on smear.",
        "Total ALC value documented as {val} before infusion.",
        "Adaptive lymphocyte pool checked at {val} on automated panel.",
        "Venous lymphocyte count recorded at {val} this morning.",
    ),
    "splenic_span": (
        "Spleen pole-to-pole dimension checked at {val} on restaging scan.",
        "Splenomegaly surveillance showed spleen extent of {val} today.",
        "Radiographic splenic length stood at {val} without infarct.",
        "Coronal view documented longitudinal spleen measurement of {val}.",
    ),
    "hepatic_span": (
        "Hepatic parenchymal length checked at {val} on restaging scan.",
        "Right-sided liver dimension spanned {val} on coronal slice.",
        "Abdominal survey documented liver pole-to-pole size at {val}.",
        "Longitudinal hepatic measurement resulted at {val} today.",
    ),
}

# Historical & negated distractors sharing the EXACT SAME unit families (independent of A, Y!)
_LEXICON_F_COUNT_DISTRACTORS: tuple[str, ...] = (
    "Historical 2020 chart listed {d_cnt}; no current hematologic alert.",
    "Protocol exclusion floor of {d_cnt} was not met; severe cytopenia denied.",
    "Prior year nadir reported at {d_cnt} has completely resolved.",
)

_LEXICON_F_LENGTH_DISTRACTORS: tuple[str, ...] = (
    "Resolved benign cyst previously measuring {d_len} is absent today.",
    "Archived 2019 sonogram cited reference organ limit {d_len}; no current mass.",
    "Prior surgical clip distance of {d_len} was ruled out as target disease.",
)

_LEXICON_F_BOILERPLATE: tuple[str, ...] = (
    "Ambulatory shuttle voucher logged at west garage desk.",
    "Pharmacy copay counseling documented by care navigator.",
    "Institutional consent attestation archived in intake binder.",
    "Outpatient scheduling preferences confirmed via clinic kiosk.",
)

_MANUAL_NOISE_NAMES: tuple[str, ...] = (
    "cov_aux_0",
    "cov_aux_1",
    "cov_aux_2",
    "cov_aux_3",
    "cov_aux_4",
    "cov_aux_5",
)

_FACTOR_NAMES: tuple[str, ...] = (
    "anc_count",
    "lymph_count",
    "splenic_span",
    "hepatic_span",
)

_SAME_UNIT_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("count_per_uL", "anc_count", "lymph_count"),
    ("length_cm", "splenic_span", "hepatic_span"),
)

_ORACLE_FEAT_KEYS: tuple[str, ...] = (
    "last_anc_count",
    "delta_anc_count",
    "last_lymph_count",
    "delta_lymph_count",
    "last_splenic_span",
    "delta_splenic_span",
    "last_hepatic_span",
    "delta_hepatic_span",
)


def _opaque_study_id(law_id: str, draw_base_seed: int, draw_idx: int) -> str:
    """Deterministic opaque randomized study ID with zero regime or law-prefix hints."""
    digest = hashlib.sha256(f"lexicon_f|{law_id}|{draw_base_seed}|{draw_idx}".encode("utf-8")).hexdigest()
    return f"txf_{digest[:10]}"


def _quantize_transfer_value(fname: str, val: np.ndarray) -> np.ndarray:
    """Lossless quantization across equivalent unit representations (cells/uL<->K/uL, cm<->mm)."""
    if fname == "anc_count":
        # Multiples of 50 cells/uL == 0.05 K/uL (exact in both units!)
        return np.round(np.clip(val, 500.0, 9_500.0) / 50.0) * 50.0
    if fname == "lymph_count":
        return np.round(np.clip(val, 600.0, 8_000.0) / 50.0) * 50.0
    if fname == "splenic_span":
        # Multiples of 0.1 cm == 1 mm (exact in both units!)
        return np.round(np.clip(val, 8.0, 22.0), 1)
    if fname == "hepatic_span":
        return np.round(np.clip(val, 9.0, 23.0), 1)
    raise ValueError(f"Unknown factor: {fname!r}")


def _format_transfer_value(fname: str, val: float, *, use_scaled_unit: bool, rng: np.random.Generator) -> str:
    """Format a quantized factor value in either base or equivalent scaled units."""
    if fname in ("anc_count", "lymph_count"):
        if use_scaled_unit:
            k_val = val / 1000.0
            unit = "K/uL" if rng.random() < 0.55 else "x10^3/uL"
            return f"{k_val:.2f} {unit}"
        iv = int(round(val))
        if rng.random() < 0.55:
            return f"{iv:,} cells/uL"
        return f"{iv}/uL"
    if fname in ("splenic_span", "hepatic_span"):
        if use_scaled_unit:
            mm_val = int(round(val * 10.0))
            return f"{mm_val} mm" if rng.random() < 0.6 else f"{mm_val}mm"
        return f"{val:.1f} cm" if rng.random() < 0.6 else f"{val:.1f}cm"
    raise ValueError(f"Unknown factor: {fname!r}")


def _sample_transfer_cohort(
    n: int,
    rng: np.random.Generator,
    *,
    split: Literal["train", "query"],
    render_notes: bool = True,
    p_mention: float = 0.68,
) -> tuple[tuple[PatientHistory, ...], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Sample multi-visit overlapping-unit factors with missing visits and distractors.

    Returns ``(histories, exact_features, distractor_features)`` where
    ``exact_features`` contains ``last_<factor>`` and ``delta_<factor>``
    computed strictly from the exact rendered observed mentions.
    """
    # Weak baseline shared variance (r ~ 0.12) while keeping same-unit pairs genuinely distinct!
    g_shared = rng.standard_normal(n)
    z0_anc = 0.12 * g_shared + math.sqrt(1.0 - 0.0144) * rng.standard_normal(n)
    z0_lym = 0.12 * g_shared + math.sqrt(1.0 - 0.0144) * rng.standard_normal(n)
    z0_spl = 0.15 * g_shared + math.sqrt(1.0 - 0.0225) * rng.standard_normal(n)
    z0_hep = 0.15 * g_shared + math.sqrt(1.0 - 0.0225) * rng.standard_normal(n)

    dz_anc = rng.standard_normal(n)
    dz_lym = rng.standard_normal(n)
    dz_spl = rng.standard_normal(n)
    dz_hep = rng.standard_normal(n)

    # Deliberately overlapping numeric ranges within each same-unit pair!
    start_vals = {
        "anc_count": 3_600.0 + 1_400.0 * z0_anc,
        "lymph_count": 3_300.0 + 1_300.0 * z0_lym,
        "splenic_span": 13.8 + 2.6 * z0_spl,
        "hepatic_span": 14.5 + 2.6 * z0_hep,
    }
    slope_vals = {
        "anc_count": 1_150.0 * dz_anc,
        "lymph_count": 1_050.0 * dz_lym,
        "splenic_span": 2.4 * dz_spl,
        "hepatic_span": 2.3 * dz_hep,
    }
    jitter_sds = {
        "anc_count": 120.0,
        "lymph_count": 110.0,
        "splenic_span": 0.25,
        "hepatic_span": 0.25,
    }

    tmpl_bank_all = _LEXICON_F_TRAIN_TEMPLATES if split == "train" else _LEXICON_F_QUERY_TEMPLATES
    # Train->query unit distribution shift (25% scaled in train, 75% scaled in query)
    p_scaled_unit = 0.25 if split == "train" else 0.75

    last_arrs = {fn: np.zeros(n, dtype=np.float64) for fn in _FACTOR_NAMES}
    delta_arrs = {fn: np.zeros(n, dtype=np.float64) for fn in _FACTOR_NAMES}
    obs_counts = {fn: np.zeros(n, dtype=np.float64) for fn in _FACTOR_NAMES}
    dist_cnt_last = np.zeros(n, dtype=np.float64)
    dist_len_last = np.zeros(n, dtype=np.float64)

    histories: list[PatientHistory] = []
    for i in range(n):
        n_vis = int(rng.integers(2, 6))  # 2 to 5 visits (irregular!)
        days = -np.sort(rng.choice(np.arange(0, 180), size=n_vis, replace=False))[::-1]
        span = max(float(days[-1] - days[0]), 1.0)
        fracs = np.array([float(d - days[0]) / span for d in days], dtype=np.float64)

        # Sample incomplete/missing visit mention mask per factor (at least 1 visit observed)
        visit_factor_vals: dict[str, list[tuple[int, float]]] = {}
        for fn in _FACTOR_NAMES:
            mask = rng.random(n_vis) < p_mention
            if not np.any(mask):
                mask[int(rng.integers(0, n_vis))] = True
            obs_idxs = np.flatnonzero(mask)
            obs_counts[fn][i] = float(len(obs_idxs))
            pts: list[tuple[int, float]] = []
            for kv in obs_idxs:
                raw_v = start_vals[fn][i] + fracs[kv] * slope_vals[fn][i] + rng.normal(0.0, jitter_sds[fn])
                qv = float(_quantize_transfer_value(fn, np.array([raw_v]))[0])
                pts.append((int(kv), qv))
            visit_factor_vals[fn] = pts
            last_arrs[fn][i] = pts[-1][1]
            delta_arrs[fn][i] = pts[-1][1] - pts[0][1]

        # Sample independent same-unit historical/negated distractor values per visit
        d_cnt_vis = _quantize_transfer_value("anc_count", 4_000.0 + 1_800.0 * rng.standard_normal(n_vis))
        d_len_vis = _quantize_transfer_value("splenic_span", 14.5 + 3.0 * rng.standard_normal(n_vis))
        dist_cnt_last[i] = float(d_cnt_vis[-1])
        dist_len_last[i] = float(d_len_vis[-1])

        if not render_notes:
            continue

        # Organize per-visit mentions cleanly
        by_visit: list[list[tuple[str, float]]] = [[] for _ in range(n_vis)]
        for fn in _FACTOR_NAMES:
            for kv, qv in visit_factor_vals[fn]:
                by_visit[kv].append((fn, qv))

        reg_id = int(rng.integers(100_000, 999_999))
        notes: list[PatientNote] = []
        for kv, d_int in enumerate(days):
            lines: list[str] = [f"Pre-index day {int(d_int)} | Registry ID XQ-{reg_id}."]
            entries = by_visit[kv]
            if entries:
                perm = rng.permutation(len(entries))
                for p_idx in perm:
                    fn, qv = entries[int(p_idx)]
                    use_sc = bool(rng.random() < p_scaled_unit)
                    val_str = _format_transfer_value(fn, qv, use_scaled_unit=use_sc, rng=rng)
                    tbank = tmpl_bank_all[fn]
                    tmpl = str(tbank[int(rng.integers(0, len(tbank)))])
                    lines.append(tmpl.format(val=val_str))
            else:
                lines.append("Interval chart check without new quantitative hematology or organometry entries.")

            # Add historical/negated same-unit distractors (independent of A & Y!)
            dc_tmpl = str(_LEXICON_F_COUNT_DISTRACTORS[int(rng.integers(0, len(_LEXICON_F_COUNT_DISTRACTORS)))])
            dl_tmpl = str(_LEXICON_F_LENGTH_DISTRACTORS[int(rng.integers(0, len(_LEXICON_F_LENGTH_DISTRACTORS)))])
            dc_str = _format_transfer_value("anc_count", float(d_cnt_vis[kv]), use_scaled_unit=bool(rng.random() < 0.5), rng=rng)
            dl_str = _format_transfer_value("splenic_span", float(d_len_vis[kv]), use_scaled_unit=bool(rng.random() < 0.5), rng=rng)
            lines.append(dc_tmpl.format(d_cnt=dc_str))
            lines.append(dl_tmpl.format(d_len=dl_str))
            bp = str(_LEXICON_F_BOILERPLATE[int(rng.integers(0, len(_LEXICON_F_BOILERPLATE)))])
            lines.append(bp)

            notes.append(
                PatientNote(
                    day=float(d_int),
                    note_type=str(_LEXICON_F_NOTE_TYPES[(kv + i) % len(_LEXICON_F_NOTE_TYPES)]),
                    text=" ".join(lines),
                )
            )
        notes.sort(key=lambda nt: nt.day)
        histories.append(PatientHistory(notes=tuple(notes), labs={}, vitals={}, pros={}))

    exact_feats: dict[str, np.ndarray] = {}
    for fn in _FACTOR_NAMES:
        exact_feats[f"last_{fn}"] = last_arrs[fn]
        exact_feats[f"delta_{fn}"] = delta_arrs[fn]
        exact_feats[f"obs_count_{fn}"] = obs_counts[fn]
    distractor_feats = {
        "distractor_count_last": dist_cnt_last,
        "distractor_length_last": dist_len_last,
    }
    return tuple(histories), exact_feats, distractor_feats


def _features_to_matrix(feats: Mapping[str, np.ndarray], keys: Sequence[str] = _ORACLE_FEAT_KEYS) -> np.ndarray:
    return np.column_stack([np.asarray(feats[k], dtype=np.float64) for k in keys])


def _build_transfer_law(
    law_id: str,
    outcome_type: Literal["binary", "continuous"],
    *,
    is_null: bool,
    ref_seed: int,
    draw_base_seed: int,
    n_ctx: int = 500,
    n_q: int = 200,
    default_reps: int = 5,
) -> RepeatedDrawLaw:
    """Build one frozen-law unseen-template & overlapping-unit transfer specification."""
    n_ref = 20_000
    # Freeze reference moments ONCE on N_ref = 20,000 draws (same distribution across splits
    # because exact numeric quantization is lossless across unit representations!)
    _, ref_feats, _ = _sample_transfer_cohort(
        n_ref, np.random.default_rng(ref_seed), split="train", render_notes=False
    )
    M_ref = _features_to_matrix(ref_feats)
    m_mean = M_ref.mean(axis=0)
    m_sd = np.maximum(M_ref.std(axis=0), 1e-6)

    def _eval(feats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        # Cols: 0:last_anc, 1:delta_anc, 2:last_lymph, 3:delta_lymph,
        #       4:last_spleen, 5:delta_spleen, 6:last_liver, 7:delta_liver
        Z = (_features_to_matrix(feats) - m_mean[None, :]) / m_sd[None, :]
        # Opposite signs within BOTH same-unit pairs so units-only pooling cancels signal!
        pair_a_last = Z[:, 0] - Z[:, 2]     # anc - lymph (same /uL family!)
        pair_a_delta = Z[:, 1] - Z[:, 3]
        pair_b_last = Z[:, 4] - Z[:, 6]     # spleen - liver (same cm family!)
        pair_b_delta = Z[:, 5] - Z[:, 7]

        eta_e = -0.05 + 0.65 * pair_a_last + 0.50 * pair_b_last + 0.35 * pair_a_delta - 0.30 * pair_b_delta
        prop = np.clip(expit(eta_e), 0.08, 0.92)

        if outcome_type == "binary":
            eta_b = -0.25 + 0.65 * pair_a_last + 0.50 * pair_b_last + 0.35 * pair_a_delta - 0.30 * pair_b_delta
            if is_null:
                mu0 = expit(eta_b)
                mu1 = mu0.copy()
            else:
                tau_eta = 0.20 - 0.70 * pair_a_last + 0.55 * pair_b_delta + 0.45 * pair_b_last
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

        b_cont = 0.85 * pair_a_last + 0.65 * pair_b_last + 0.45 * pair_a_delta - 0.40 * pair_b_delta
        if is_null:
            cate = np.zeros(len(Z), dtype=np.float64)
        else:
            cate = 0.30 - 0.65 * pair_a_last + 0.55 * pair_b_delta + 0.50 * pair_b_last - 0.35 * pair_a_delta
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
        # Exact total variance of factual Y = (1 - A) Y(0) + A Y(1):
        # Var(E[Y|X]) + E[(1-e) sigma0^2 + e sigma1^2] + E[e(1-e) tau(X)^2]
        y_var = float(
            np.var((1.0 - ev_ref["prop"]) * ev_ref["mu0"] + ev_ref["prop"] * ev_ref["mu1"])
            + np.mean(
                (1.0 - ev_ref["prop"]) * ev_ref["sigma0_sq"]
                + ev_ref["prop"] * ev_ref["sigma1_sq"]
                + ev_ref["prop"] * (1.0 - ev_ref["prop"]) * (ev_ref["cate"] ** 2)
            )
        )
        y_scale = math.sqrt(max(y_var, 1e-12))

    e_r = ev_ref["prop"]
    naive_diff = float(
        np.sum(e_r * ev_ref["mu1"]) / np.sum(e_r)
        - np.sum((1.0 - e_r) * ev_ref["mu0"]) / np.sum(1.0 - e_r)
    )
    naive_bias_pop = float(naive_diff - eif["ate_pop"])

    def _sampler(draw_idx: int) -> tuple[FactualStudy, OracleTruth]:
        r = np.random.default_rng([draw_base_seed, draw_idx])
        # Strictly disjoint train vs query phrasing templates & shifted unit distributions!
        h_ctx, f_ctx, d_ctx = _sample_transfer_cohort(n_ctx, r, split="train", render_notes=True)
        h_q, f_q, d_q = _sample_transfer_cohort(n_q, r, split="query", render_notes=True)
        ev_c, ev_q = _eval(f_ctx), _eval(f_q)

        # Strictly independent generic noise tabular columns (ZERO latent factors!)
        X_ctx = r.standard_normal((n_ctx, len(_MANUAL_NOISE_NAMES)))
        X_q = r.standard_normal((n_q, len(_MANUAL_NOISE_NAMES)))

        A_ctx = (r.random(n_ctx) < ev_c["prop"]).astype(np.int8)
        if outcome_type == "binary":
            Y_ctx = (r.random(n_ctx) < np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"])).astype(np.float64)
        else:
            Y_ctx = (np.where(A_ctx == 1, ev_c["mu1"], ev_c["mu0"]) + r.standard_normal(n_ctx)).astype(np.float64)

        sid = _opaque_study_id(law_id, draw_base_seed, draw_idx)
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
        # Ground-truth extracted features live STRICTLY in OracleTruth.metadata (NEVER FactualStudy!)
        truth = OracleTruth(
            study_id=sid,
            tier="numeric_notes_transfer_eval",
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
            active_manual_cols=(),
            metadata={
                "law_id": law_id,
                "lexicon": "F",
                "naive_bias_pop": naive_bias_pop,
                "naive_bias_over_eif_se": abs(naive_bias_pop) / max(eif["eif_se_n"], 1e-12),
                "true_cate_sd_ref": float(np.std(ev_ref["cate"])),
                "oracle_feature_names": _ORACLE_FEAT_KEYS,
                "exact_features_ctx": {k: v.copy() for k, v in f_ctx.items()},
                "exact_features_q": {k: v.copy() for k, v in f_q.items()},
                "distractor_features_ctx": {k: v.copy() for k, v in d_ctx.items()},
                "distractor_features_q": {k: v.copy() for k, v in d_q.items()},
            },
        )
        return study, truth

    desc = (
        f"Unseen-template & overlapping-unit numeric-note transfer ({outcome_type}, "
        f"{'exact null' if is_null else 'opposite-sign same-unit het'}, Lexicon F, "
        f"mixed shifted units, missing visits, same-unit negated distractors)"
    )
    return RepeatedDrawLaw(
        law_id=law_id,
        concealed_prefix="txf",
        description=desc,
        identification_stratum="identifiable",
        outcome_type=outcome_type,
        modality="multimodal",
        n_ctx=n_ctx,
        n_q=n_q,
        default_reps=default_reps,
        is_null_cate=is_null,
        is_exact_zero_effect=is_null,
        target_population="Fixed-law Lexicon F unseen-template overlapping-unit multi-visit cohort",
        adjustment_assumption="Exact unconfoundedness given rendered factor levels & deltas across disjoint templates",
        censoring_assumption=f"None (uncensored {outcome_type})",
        sampler=_sampler,
        metadata={
            "lexicon": "F",
            "naive_bias_pop": naive_bias_pop,
            "naive_bias_over_eif_se": abs(naive_bias_pop) / max(eif["eif_se_n"], 1e-12),
            "true_cate_sd_ref": float(np.std(ev_ref["cate"])),
            "ate_pop": eif["ate_pop"],
            "eif_se_n": eif["eif_se_n"],
            "ess_n": eif["ess_n"],
        },
    )


def get_numeric_transfer_laws() -> list[RepeatedDrawLaw]:
    """Return all 3 unseen-template & overlapping-unit numeric transfer laws."""
    return [
        _build_transfer_law(
            "lawT1_transfer_overlap_bin_het",
            "binary",
            is_null=False,
            ref_seed=82001,
            draw_base_seed=820010,
            n_ctx=500,
            n_q=200,
            default_reps=5,
        ),
        _build_transfer_law(
            "lawT2_transfer_overlap_bin_null",
            "binary",
            is_null=True,
            ref_seed=82002,
            draw_base_seed=820020,
            n_ctx=500,
            n_q=200,
            default_reps=5,
        ),
        _build_transfer_law(
            "lawT3_transfer_overlap_cont_het",
            "continuous",
            is_null=False,
            ref_seed=82003,
            draw_base_seed=820030,
            n_ctx=500,
            n_q=200,
            default_reps=5,
        ),
    ]


# ---------------------------------------------------------------------------
# Prespecified Units-Only Parser Control & Structured Oracle Control
# ---------------------------------------------------------------------------

_UNIT_REGEX_COUNT_SCALED = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:k/ul|x10\^3/ul)\b",
    flags=re.IGNORECASE,
)
_UNIT_REGEX_COUNT_BASE = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:cells/ul|/ul)\b",
    flags=re.IGNORECASE,
)
_UNIT_REGEX_LEN_MM = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)\s*mm\b",
    flags=re.IGNORECASE,
)
_UNIT_REGEX_LEN_CM = re.compile(
    r"(?<![A-Za-z0-9_])(\d+(?:,\d{3})*(?:\.\d+)?)\s*cm\b",
    flags=re.IGNORECASE,
)


def extract_units_only_features(histories: Sequence[PatientHistory]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Prespecified units-only regex parser collapsing all mentions by canonical unit family.

    Normalizes equivalent units accurately (``K/uL``/``x10^3/uL`` -> ``/uL``;
    ``mm`` -> ``cm``), but ignores surrounding clinical wording — so same-unit
    overlapping factors (ANC vs lymphocyte; spleen vs liver) and same-unit
    historical/negated distractors are pooled into the same unit bucket.
    """
    names: list[str] = []
    for fam in ("count_per_uL", "length_cm"):
        for stat in ("last", "first", "delta", "mean", "std", "min", "max", "count"):
            names.append(f"unitonly_{fam}_{stat}")

    n = len(histories)
    out = np.zeros((n, len(names)), dtype=np.float64)
    for i, hist in enumerate(histories):
        sorted_notes = sorted(hist.notes, key=lambda nt: nt.day)
        fam_vals: dict[str, list[float]] = {"count_per_uL": [], "length_cm": []}
        for nt in sorted_notes:
            txt = nt.text
            # Parse scaled counts first and strip matched spans so '/uL' doesn't double-match 'K/uL'
            for m in _UNIT_REGEX_COUNT_SCALED.finditer(txt):
                fam_vals["count_per_uL"].append(float(m.group(1).replace(",", "")) * 1000.0)
            txt_no_k = _UNIT_REGEX_COUNT_SCALED.sub(" ", txt)
            for m in _UNIT_REGEX_COUNT_BASE.finditer(txt_no_k):
                fam_vals["count_per_uL"].append(float(m.group(1).replace(",", "")))
            for m in _UNIT_REGEX_LEN_MM.finditer(txt):
                fam_vals["length_cm"].append(float(m.group(1).replace(",", "")) / 10.0)
            for m in _UNIT_REGEX_LEN_CM.finditer(txt):
                fam_vals["length_cm"].append(float(m.group(1).replace(",", "")))

        col = 0
        for fam in ("count_per_uL", "length_cm"):
            vals = fam_vals[fam]
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                out[i, col + 0] = float(arr[-1])
                out[i, col + 1] = float(arr[0])
                out[i, col + 2] = float(arr[-1] - arr[0])
                out[i, col + 3] = float(np.mean(arr))
                out[i, col + 4] = float(np.std(arr))
                out[i, col + 5] = float(np.min(arr))
                out[i, col + 6] = float(np.max(arr))
                out[i, col + 7] = float(len(arr))
            col += 8
    return out, tuple(names)


class UnitsOnlyParserControl:
    """Control estimator: prespecified units-only regex parser + tabular causal backbone."""

    def __init__(
        self,
        base_estimator: CausalEstimator | None = None,
        *,
        name: str = "units_only_parser_control",
    ) -> None:
        self.base_estimator = base_estimator if base_estimator is not None else CrossFitDRRidgeBaseline()
        self.name = name

    def fit_predict(self, study: FactualStudy, *, seed: int = 0) -> CausalPrediction:
        if study.histories_ctx is None or study.histories_q is None:
            return self.base_estimator.fit_predict(study, seed=seed)
        U_ctx, unames = extract_units_only_features(study.histories_ctx)
        U_q, _ = extract_units_only_features(study.histories_q)
        if study.X_manual_ctx is not None and study.X_manual_q is not None:
            X_ctx = np.hstack([study.X_manual_ctx, U_ctx])
            X_q = np.hstack([study.X_manual_q, U_q])
            fnames = tuple(study.manual_feature_names or tuple(f"x_{j}" for j in range(study.X_manual_ctx.shape[1]))) + unames
        else:
            X_ctx, X_q, fnames = U_ctx, U_q, unames

        tab_study = FactualStudy(
            study_id=study.study_id,
            outcome_type=study.outcome_type,
            modality="tabular_only",
            A_ctx=study.A_ctx,
            Y_ctx=study.Y_ctx,
            n_q=study.n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=fnames,
            event_time_ctx=study.event_time_ctx,
            event_indicator_ctx=study.event_indicator_ctx,
            rmst_horizon=study.rmst_horizon,
        )
        return self.base_estimator.fit_predict(tab_study, seed=seed)


class StructuredOracleControl:
    """Upper-bound control feeding exact ground-truth extracted features from OracleTruth.metadata.

    Never attaches oracle features to ``FactualStudy``; callers pass ``truth``
    explicitly via ``fit_predict_with_oracle(study, truth, seed=...)``.
    """

    def __init__(
        self,
        base_estimator: CausalEstimator | None = None,
        *,
        name: str = "structured_oracle_control",
    ) -> None:
        self.base_estimator = base_estimator if base_estimator is not None else CrossFitDRRidgeBaseline()
        self.name = name

    def fit_predict_with_oracle(
        self,
        study: FactualStudy,
        truth: OracleTruth,
        *,
        seed: int = 0,
    ) -> CausalPrediction:
        f_ctx = truth.metadata.get("exact_features_ctx")
        f_q = truth.metadata.get("exact_features_q")
        if f_ctx is None or f_q is None:
            raise ValueError("OracleTruth.metadata must contain exact_features_ctx and exact_features_q")
        O_ctx = _features_to_matrix(f_ctx)
        O_q = _features_to_matrix(f_q)
        if study.X_manual_ctx is not None and study.X_manual_q is not None:
            X_ctx = np.hstack([study.X_manual_ctx, O_ctx])
            X_q = np.hstack([study.X_manual_q, O_q])
            fnames = tuple(study.manual_feature_names or tuple(f"x_{j}" for j in range(study.X_manual_ctx.shape[1]))) + _ORACLE_FEAT_KEYS
        else:
            X_ctx, X_q, fnames = O_ctx, O_q, _ORACLE_FEAT_KEYS

        tab_study = FactualStudy(
            study_id=study.study_id,
            outcome_type=study.outcome_type,
            modality="tabular_only",
            A_ctx=study.A_ctx,
            Y_ctx=study.Y_ctx,
            n_q=study.n_q,
            X_manual_ctx=X_ctx,
            X_manual_q=X_q,
            manual_feature_names=fnames,
            event_time_ctx=study.event_time_ctx,
            event_indicator_ctx=study.event_indicator_ctx,
            rmst_horizon=study.rmst_horizon,
        )
        return self.base_estimator.fit_predict(tab_study, seed=seed)


# ---------------------------------------------------------------------------
# Separate Extraction Fidelity Evaluation (Representation vs Causal Error)
# ---------------------------------------------------------------------------

def _safe_abs_corr_vec(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Absolute Pearson correlation between each column of X and vector y."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    yc = y_arr - float(np.mean(y_arr))
    yn = float(np.linalg.norm(yc))
    if X.shape[1] == 0 or yn < 1e-12:
        return np.zeros(X.shape[1], dtype=np.float64)
    Xc = X - np.mean(X, axis=0, keepdims=True)
    xn = np.linalg.norm(Xc, axis=0)
    out = np.zeros(X.shape[1], dtype=np.float64)
    valid = xn > 1e-12
    if np.any(valid):
        out[valid] = np.abs((Xc[:, valid].T @ yc) / (xn[valid] * yn))
    return out


def _ridge_transfer_probe(
    F_ctx: np.ndarray,
    F_q: np.ndarray,
    y_ctx: np.ndarray,
    y_q: np.ndarray,
) -> tuple[float, float]:
    """Fit RidgeCV probe on F_ctx -> y_ctx; return (out-of-sample R^2 on q, normalized MAE on q)."""
    y_c = np.asarray(y_ctx, dtype=np.float64).reshape(-1)
    y_t = np.asarray(y_q, dtype=np.float64).reshape(-1)
    y_sd = float(np.std(y_t))
    if F_ctx.shape[1] == 0 or y_sd < 1e-12:
        return 0.0, float(np.mean(np.abs(y_t - float(np.mean(y_c)))) / max(y_sd, 1e-12))

    # Standardize features strictly on ctx statistics
    mu = np.mean(F_ctx, axis=0)
    sd = np.std(F_ctx, axis=0)
    keep = np.isfinite(sd) & (sd > 1e-12)
    if not np.any(keep):
        return 0.0, float(np.mean(np.abs(y_t - float(np.mean(y_c)))) / y_sd)
    Xc = (F_ctx[:, keep] - mu[keep]) / sd[keep]
    Xq = (F_q[:, keep] - mu[keep]) / sd[keep]
    Xc = np.nan_to_num(Xc, nan=0.0, posinf=0.0, neginf=0.0)
    Xq = np.nan_to_num(Xq, nan=0.0, posinf=0.0, neginf=0.0)

    model = RidgeCV(alphas=np.logspace(-2, 4, 19))
    model.fit(Xc, y_c)
    pred_q = model.predict(Xq)
    mse = float(np.mean((pred_q - y_t) ** 2))
    r2 = float(1.0 - mse / (y_sd * y_sd))
    mae_norm = float(np.mean(np.abs(pred_q - y_t)) / y_sd)
    return r2, mae_norm


def evaluate_extraction_fidelity(
    F_ctx: np.ndarray,
    F_q: np.ndarray,
    exact_features_ctx: Mapping[str, np.ndarray],
    exact_features_q: Mapping[str, np.ndarray],
    *,
    distractor_features_q: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Measure numeric extraction fidelity separately from causal estimation error.

    Evaluates:
    1. Per-factor recovery on seen templates (``ctx``) vs unseen templates (``q``):
       best single-column ``|r|``, out-of-sample Ridge probe ``R^2`` on ``q``,
       and standardized MAE on ``q``.
    2. Same-unit overlapping-factor separation for Pair A (``anc`` vs ``lymph``)
       and Pair B (``spleen`` vs ``liver``):
       - ``same_unit_false_join_rate`` (fraction of pairs whose best extracted
         feature column collides),
       - ``same_unit_cross_leakage_abs_r`` (correlation of best ``f1`` column
         with ``f2``),
       - ``same_unit_diff_probe_r2_q`` (out-of-sample ``R^2`` recovering the
         standardized difference ``Z(f1) - Z(f2)`` on unseen query templates!).
    3. Distractor contamination (max ``|r|`` against historical/negated same-unit
       distractor values).
    """
    Fc = np.nan_to_num(np.asarray(F_ctx, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Fq = np.nan_to_num(np.asarray(F_q, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if Fc.ndim == 1:
        Fc = Fc[:, None]
    if Fq.ndim == 1:
        Fq = Fq[:, None]

    per_factor: dict[str, dict[str, Any]] = {}
    best_col_last_q: dict[str, int] = {}

    for k in _ORACLE_FEAT_KEYS:
        yc = np.asarray(exact_features_ctx[k], dtype=np.float64)
        yq = np.asarray(exact_features_q[k], dtype=np.float64)
        rc = _safe_abs_corr_vec(Fc, yc)
        rq = _safe_abs_corr_vec(Fq, yq)
        best_idx_c = int(np.argmax(rc)) if rc.size else -1
        best_idx_q = int(np.argmax(rq)) if rq.size else -1
        r2_q, mae_q = _ridge_transfer_probe(Fc, Fq, yc, yq)
        per_factor[k] = {
            "best_col_ctx": best_idx_c,
            "best_abs_r_ctx": float(rc[best_idx_c]) if best_idx_c >= 0 else 0.0,
            "best_col_q": best_idx_q,
            "best_abs_r_q": float(rq[best_idx_q]) if best_idx_q >= 0 else 0.0,
            "probe_r2_q": r2_q,
            "probe_mae_norm_q": mae_q,
        }
        if k.startswith("last_"):
            best_col_last_q[k[len("last_"):]] = best_idx_q

    pair_reports: dict[str, dict[str, Any]] = {}
    raw_index_collisions = 0
    unseparated_or_unrecovered = 0
    min_recovery_r2 = 0.25
    min_col_abs_r = 0.30
    diff_r2s: list[float] = []
    cross_leaks: list[float] = []
    for fam, f1, f2 in _SAME_UNIT_PAIRS:
        c1 = best_col_last_q[f1]
        c2 = best_col_last_q[f2]
        r2_1 = float(per_factor[f"last_{f1}"]["probe_r2_q"])
        r2_2 = float(per_factor[f"last_{f2}"]["probe_r2_q"])
        absr_1 = float(per_factor[f"last_{f1}"]["best_abs_r_q"])
        absr_2 = float(per_factor[f"last_{f2}"]["best_abs_r_q"])
        same_col = bool(c1 >= 0 and c1 == c2)
        raw_collision = bool(same_col or c1 < 0 or c2 < 0)
        if raw_collision:
            raw_index_collisions += 1
        y1_q = np.asarray(exact_features_q[f"last_{f1}"], dtype=np.float64)
        y2_q = np.asarray(exact_features_q[f"last_{f2}"], dtype=np.float64)
        leak_12 = float(_safe_abs_corr_vec(Fq[:, c1 : c1 + 1], y2_q)[0]) if c1 >= 0 else 0.0
        leak_21 = float(_safe_abs_corr_vec(Fq[:, c2 : c2 + 1], y1_q)[0]) if c2 >= 0 else 0.0
        max_leak = max(leak_12, leak_21)
        cross_leaks.append(max_leak)

        # Standardized causal contrast Z(f1) - Z(f2) fitted on ctx, evaluated on unseen q
        y1_c = np.asarray(exact_features_ctx[f"last_{f1}"], dtype=np.float64)
        y2_c = np.asarray(exact_features_ctx[f"last_{f2}"], dtype=np.float64)
        z1_c = (y1_c - float(np.mean(y1_c))) / max(float(np.std(y1_c)), 1e-6)
        z2_c = (y2_c - float(np.mean(y2_c))) / max(float(np.std(y2_c)), 1e-6)
        z1_q = (y1_q - float(np.mean(y1_c))) / max(float(np.std(y1_c)), 1e-6)
        z2_q = (y2_q - float(np.mean(y2_c))) / max(float(np.std(y2_c)), 1e-6)
        diff_r2, diff_mae = _ridge_transfer_probe(Fc, Fq, z1_c - z2_c, z1_q - z2_q)
        diff_r2s.append(diff_r2)

        # A same-unit pair is genuinely separated ONLY if both factors AND their contrast
        # are recovered out-of-sample on unseen templates AND map to distinct columns
        # (so independent Gaussian noise fails at 1.00 instead of passing via non-collision!).
        both_recovered = bool(
            r2_1 >= min_recovery_r2
            and r2_2 >= min_recovery_r2
            and absr_1 >= min_col_abs_r
            and absr_2 >= min_col_abs_r
            and diff_r2 >= min_recovery_r2
        )
        recovered_and_separated = bool((not raw_collision) and both_recovered)
        if not recovered_and_separated:
            unseparated_or_unrecovered += 1

        pair_reports[fam] = {
            "factors": [f1, f2],
            "best_cols_q": [c1, c2],
            "raw_index_collision": raw_collision,
            "both_recovered": both_recovered,
            "recovered_and_separated": recovered_and_separated,
            "false_join": bool(not recovered_and_separated),
            "cross_factor_leakage_abs_r": max_leak,
            "same_unit_diff_probe_r2_q": diff_r2,
            "same_unit_diff_probe_mae_norm_q": diff_mae,
        }

    distractor_max_abs_r = 0.0
    distractor_by_key: dict[str, float] = {}
    if distractor_features_q:
        for dk, dv in distractor_features_q.items():
            rv = _safe_abs_corr_vec(Fq, np.asarray(dv, dtype=np.float64))
            mval = float(np.max(rv)) if rv.size else 0.0
            distractor_by_key[dk] = mval
            distractor_max_abs_r = max(distractor_max_abs_r, mval)

    last_r2s = [per_factor[f"last_{fn}"]["probe_r2_q"] for fn in _FACTOR_NAMES]
    delta_r2s = [per_factor[f"delta_{fn}"]["probe_r2_q"] for fn in _FACTOR_NAMES]
    last_rs = [per_factor[f"last_{fn}"]["best_abs_r_q"] for fn in _FACTOR_NAMES]
    delta_rs = [per_factor[f"delta_{fn}"]["best_abs_r_q"] for fn in _FACTOR_NAMES]

    return {
        "n_features": int(Fc.shape[1]),
        "mean_last_probe_r2_q": float(np.mean(last_r2s)),
        "mean_delta_probe_r2_q": float(np.mean(delta_r2s)),
        "mean_last_best_abs_r_q": float(np.mean(last_rs)),
        "mean_delta_best_abs_r_q": float(np.mean(delta_rs)),
        "same_unit_false_join_rate": float(unseparated_or_unrecovered / len(_SAME_UNIT_PAIRS)),
        "same_unit_raw_index_collision_rate": float(raw_index_collisions / len(_SAME_UNIT_PAIRS)),
        "same_unit_recovered_separation_rate": float(
            (len(_SAME_UNIT_PAIRS) - unseparated_or_unrecovered) / len(_SAME_UNIT_PAIRS)
        ),
        "mean_same_unit_cross_leakage_abs_r": float(np.mean(cross_leaks)),
        "mean_same_unit_diff_probe_r2_q": float(np.mean(diff_r2s)),
        "distractor_max_abs_r_q": distractor_max_abs_r,
        "distractor_by_key_q": distractor_by_key,
        "by_pair": pair_reports,
        "by_factor": per_factor,
    }


__all__ = [
    "_LEXICON_F_BOILERPLATE",
    "_LEXICON_F_COUNT_DISTRACTORS",
    "_LEXICON_F_LENGTH_DISTRACTORS",
    "_LEXICON_F_NOTE_TYPES",
    "_LEXICON_F_QUERY_TEMPLATES",
    "_LEXICON_F_TRAIN_TEMPLATES",
    "StructuredOracleControl",
    "UnitsOnlyParserControl",
    "evaluate_extraction_fidelity",
    "extract_units_only_features",
    "get_numeric_transfer_laws",
]
