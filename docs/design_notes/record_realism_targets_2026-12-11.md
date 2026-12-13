# Record realism targets (`record_realism_v1`, 2026-12-11)

The [Stream C addendum](stream_c_documentation.md) supersedes the one-year and
single-writer requirements for the mixed training recipe and separates the
source chart from what each practice exports. The original targets below
continue to define the reference distribution and its quality checks.

This is the reference contract for the synthetic patient records that the causal foundation models are
evaluated on (`heldout_bench`, the held-out arms) and trained on (`synthetic_data`, the rich
training corpus). Both generators implement it independently. They share this document and the
documented column names in "Documented columns", and nothing else: no code, contexts,
prompts, or writer model family. `tests/test_heldout_bench.py` checks that neither generator
imports the other.

The targets are design targets for a cohort of patients in the year before an oncology
treatment decision. Pilot renders measure each generator against them (see "Measurement").
They are not tuning targets for any model.

## Why

Published EHR measurements put clinical notes far above the earlier generators' ~215 words
per note and ~3,700 words per patient:

- Outpatient progress notes at one academic center had a median of 642 words (IQR 399–1,007)
  in 2018, up from 401 in 2009. Over the same decade, the share of each note's text identical to
  the patient's previous note rose from 48% to 59% (Rule et al., *JAMA Netw Open*
  2021;4(7):e2115334, [link](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2782054)).
- Across all note types, Epic's average note is about 5,000 characters, and notes grew longer
  year over year ([Healthcare IT News on Epic Research](https://www.healthcareitnews.com/news/epic-research-shows-note-bloat-increased-8)).
- Most note text is not typed for that note. In inpatient progress notes, 18% of the text was
  typed manually, 46% was copied, and 36% was imported (Wang et al., *JAMA Intern Med*
  2017;177(8):1212–1213).

The models also need note types the earlier generators lacked or kept thin: telephone and
portal encounters, nursing, and social work. Real pipelines often keep these, and they carry
information about symptoms, access, and support.

## Window and per-patient shape

- Window: days −365 to −1 relative to the index (the treatment decision). Notes on day 0 or
  later never exist.
- Per patient: median 30–40 notes; p90 about 80; a tail above 150 for patients with repeated
  admissions. Median 11,000–18,000 words (the note-type medians below at this cadence; about half
  the notes are short telephone and portal notes), ranging from about 3,000 to more than 100,000.
- Cadence rises toward the diagnosis and again toward the index. Burden, frailty, SES
  barriers, and access shape it as in the held-out spec's section 3 (burden- and SES-driven
  cadence, daily inpatient bursts, informative and MCAR dropout), with MCAR noise on top.

## Note types

Words are the whole note, all sections. "LLM share" is the target share of the note's words
that the writer model produces. Code assembles the rest (see "Composition").

| Note type | Rate and timing | Words: median [range] | LLM share |
|---|---|---|---|
| Primary care | 2–6 before the consultation | 550 [300–900] | 0.40 |
| Oncology consultation | 1 | 1,000 [700–1,500] | 0.45 |
| Oncology progress | 3–10 from the consultation to the index | 650 [400–1,000] | 0.35 |
| Nursing: intake, symptom visit, distress screen | 1–5 | 300 [150–500] | 0.60 |
| Social work: psychosocial assessment, barrier follow-up, resource referral | 0–4; more with SES barriers | 450 [250–700] | 0.70 |
| Telephone and portal (types below) | 0.3 per 30 days before the diagnosis, 2–6 per 30 days after; scaled by burden, frailty, SES, and MCAR noise | 90 [30–250] | 0.90 |
| Emergency department | complaint-driven | 900 [600–1,300] | 0.40 |
| Admission history and physical | 1 per stay | 1,200 [900–1,600] | 0.40 |
| Inpatient progress | 1 per hospital day | 800 [500–1,100] | 0.30 |
| Discharge summary | 1 per stay | 900 [600–1,300] | 0.45 |
| Pathology and imaging, interval imaging | diagnostic reports plus 0–3 later ones | 350 [200–500] | 0.60 |

### Telephone and portal encounters

Each has a typed reason:

- **Symptom triage.** A nurse documents a call about fatigue, pain, nausea, fever, or
  dyspnea. The symptom comes from the patient's latent symptom paths. A triage call raises the
  odds of an emergency visit on the next day.
- **Refill request.** Names no oncologic drug.
- **Result notification.** Follows a lab or imaging event; it may restate values already
  planned for that event.
- **Scheduling.** Rescheduling, missed visits, and transport arrangements. More frequent with
  documented transport barriers.
- **Financial or insurance.** Prior authorization, copay assistance, coverage questions.
  More frequent with documented financial distress or insurance tier 2.
- **Patient-written portal message.** In the patient's voice: lay vocabulary, uneven
  punctuation, no clinical abbreviations.

The latent symptom and access state shapes telephone, nursing, and social-work content.
Treatment and outcome mechanisms read it only through documented columns, so primary cells
stay identified.

### Diagnosis and timeline

- The tissue diagnosis (the pathology report) is the diagnosis day. Malignant ICD-10-CM codes
  and the cancer in problem lists start on it. An initial workup study may come before it. That
  study describes an abnormality and names no diagnosis. Staging imaging, the report that
  documents the imaging features, comes after the tissue diagnosis and before the consultation.
  A context without a pathology report is diagnosed on its imaging report. Primary care orders
  the workup study or the biopsy, never a staging-only study.
- A hospital stay never spans the diagnosis day, a diagnostic report, the consultation, or the
  final oncology visit.
- Telephone and portal contacts, social-work follow-ups, interval imaging, and lab-only draws
  never fall on an emergency visit day or inside a stay.
- An emergency complaint's effect on vital signs and labs decays over the stay. It does not
  stop after the admission day.

### Encounter modality

Encounters are emitted by these rules, which both generators follow:

| Setting | Emitted | Day | Not encounters |
|---|---|---|---|
| `outpatient` | one row per day with a primary care visit, an oncology consultation or progress visit, or a lab-only (lab-and-nurse) visit; same-day visits share the row | the visit day | imaging and pathology reports, nursing and social-work notes, telephone and portal contacts |
| `emergency` | one row per emergency visit | the visit day | |
| `inpatient` | one row per stay | the discharge day | admission and hospital days |

Counts of outpatient visits (for example `pro_completion_rate`) count distinct outpatient
encounter days.

## Composition

A note is a list of sections. Each section has one source:

- **Narrative** (LLM): history of present illness or interval history, assessment and plan
  narrative without treatment names, triage narrative, nursing and social-work narrative, and
  portal messages. The writer sees the patient header, the timeline, this note's facts, the
  previous same-family note's narrative (for continuity), and the list of sections to write.
  It never sees the code-built sections.
- **Copied forward**: value-free sections (past medical, surgical, family, and social history;
  allergies) taken verbatim from the patient's latest earlier note of the same family.
  Copied sections never contain a lab value, ECOG, weight, or vital sign.
- **Imported**: deterministic text built from the record:
  - lab tables with reference ranges and flags;
  - vital-sign blocks;
  - the problem list and allergies;
  - a home medication list of non-oncologic drugs, chosen by comorbidity, whose length equals
    `medication_count`;
  - review-of-systems and examination templates consistent with the documented findings.

Every imported value is a planned fact, so QC stays deterministic. A configurable share of lab
facts goes to imported tables and the rest to the narrative. Notes before the diagnosis day
never mention the cancer, in any section.

## Writers

- Each generator uses one writer model family and one sampling setting for all of its notes.
  The held-out arms (validation, `test_iid`, `test_shift`) share one writer. The training
  corpus uses a different family, one already used in training. The held-out writer family is
  used nowhere in training (`heldout_bench/writer_guard.py`).
- One request per note. Each patient's requests share a stable prefix, in the patient's note
  order, so a server's prefix cache applies.
- Narrative output is section-delimited. A note whose sections do not parse fails QC.

## QC invariants (both generators)

- Every checked fact appears as planned. No unlisted lab, ECOG, weight, or vital-sign value
  appears in any section.
- Copied sections are value-free and match their source section exactly.
- Imported sections match the planned values exactly.
- Notes before the diagnosis day never mention the cancer, its stage, histology, or
  biomarkers.
- Telephone content stays within its typed reason; refill requests name no oncologic drug.
- Cross-note contradiction checks: a present finding is never denied, an absent one never
  affirmed, and the insurance tier always matches.
- A patient is kept only when every note passes after repairs. The report gives the kept
  fraction by planned-note count, because longer records have more chances to fail.
- Drop rule: QC may drop at most 10% of the rendered patients of each corpus (held-out) or cohort
  (training). Rendering never stops on the rule. A corpus that breaks it fails closed: the
  held-out `finalize` and `verify` refuse the arm, and the training generator writes no
  manifest. Each manifest records the drop fractions.
- Code-built text (imported and copied sections and headers) never names the study treatment
  or outcome. A hit there is a generator bug, not a QC failure to repair or drop.

## Documented columns

Both generators publish one table of documented columns per patient under these names and
types: the values the patient's record documents, never latent state. The held-out benchmark
publishes them in `python -m heldout_bench.cli schema`, and the training corpus writes them to
its documented-column table. Each generator holds its own copy of the names and types, and
tests check each copy against this table. A record without a structured modality has no columns
computed from that modality (no `longitudinal summaries` or `observation presence` without labs,
vital signs, and encounters; no PRO-CTCAE columns without the PRO modality). Each cancer context
adds its own disease-feature columns, named `{context}.{feature}`.

Values are never missing except where a definition says so. Lab values are the latest result
in the record; counts and windows use days relative to the index (day 0), and every record ends
by day −1. A `*_burst_14d` (or `*_burst_7d`) column is the largest number of events whose days
fall within one window `[d, d + 14]` (or `[d, d + 7]`), not a count over the last 14 days.

### Demographics

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `age` | continuous | no | Age at index in whole years. |
| `male` | binary | no | 1 = man, 0 = woman. |
| `height_cm` | continuous | no | Height in whole centimeters. |
| `weight_kg` | continuous | no | Most recent body weight in kg, one decimal (the latest vital-signs weight; a record without vital signs: the latest weight a note states). |

### Performance and history

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `ecog` | ordinal | no | ECOG performance status 0-4 stated in the latest oncology clinic note. |
| `neuropathy_grade` | ordinal | no | Peripheral neuropathy grade 0-3; 0 = documented as absent. |
| `medication_count` | count | yes | Number of current prescription medications. |
| `polypharmacy` | binary | no | 1 when medication_count >= 5. |

### Labs

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `creatinine` | continuous | yes | Most recent serum creatinine, mg/dL (2 decimals). |
| `albumin` | continuous | no | Most recent serum albumin, g/dL (1 decimal). |
| `hemoglobin` | continuous | no | Most recent hemoglobin, g/dL (1 decimal). |
| `platelets` | continuous | yes | Most recent platelet count, k/uL (whole numbers). |
| `anc` | continuous | yes | Most recent absolute neutrophil count, k/uL (1 decimal). |
| `ldh` | continuous | yes | Most recent lactate dehydrogenase, U/L (whole numbers; upper limit of normal 250). |
| `bilirubin` | continuous | yes | Most recent total bilirubin, mg/dL (1 decimal; upper limit of normal 1.2). |
| `alt` | continuous | yes | Most recent alanine aminotransferase, U/L (whole numbers). |

### Comorbidities

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `diabetes` | binary | no | 1 = type 2 diabetes mellitus; 0 = documented as absent (no diabetes). |
| `heart_failure` | binary | no | 1 = heart failure; 0 = documented as absent (no heart failure). |
| `copd` | binary | no | 1 = COPD; 0 = documented as absent (no COPD). |
| `ckd` | binary | no | 1 = chronic kidney disease; 0 = documented as absent (no chronic kidney disease). |
| `prior_mi` | binary | no | 1 = prior myocardial infarction; 0 = documented as absent (no prior myocardial infarction). |
| `hearing_loss` | binary | no | 1 = bilateral hearing loss, uses hearing aids; 0 = documented as absent (no hearing loss). |

### Frailty deficits

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `falls` | binary | no | 1 = two falls in the past six months; 0 = documented as absent (no falls in the past six months). |
| `weight_loss` | binary | no | 1 = unintentional weight loss of more than 5% over six months; 0 = documented as absent (no unintentional weight loss of more than 5% over six months). |
| `adl_help` | binary | no | 1 = needs help with bathing and dressing; 0 = documented as absent (does not need help with activities of daily living). |
| `cognitive` | binary | no | 1 = mild cognitive impairment reported by family; 0 = documented as absent (no cognitive impairment). |
| `incontinence` | binary | no | 1 = urinary incontinence; 0 = documented as absent (no urinary incontinence). |
| `slow_gait` | binary | no | 1 = slow gait, walks with a cane; 0 = documented as absent (normal gait without an assistive device). |
| `limited_support` | binary | no | 1 = lives alone with limited social support; 0 = documented as absent (lives with family who provide daily support). |
| `frailty_count` | count | no | Number of frailty deficits present, 0-8: falls, weight_loss, adl_help, cognitive, incontinence, slow_gait, limited_support, and polypharmacy. |

### Derived clinical

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `crcl` | continuous | no | Cockcroft-Gault creatinine clearance in mL/min, (140 - age) x weight_kg / (72 x creatinine), x 0.85 for women (computed from documented values; never written in notes). |
| `calvert_term` | continuous | no | min(crcl, 125) + 25 in mL/min (the Calvert-formula renal term). |
| `log_ldh_ratio` | continuous | no | Natural log of ldh / 250 (LDH relative to its upper limit of normal). |
| `ecog_band` | ordinal | no | 0 = ECOG 0-1, 1 = ECOG 2, 2 = ECOG 3-4. |
| `platelet_band` | ordinal | no | 0 = platelets >= 100, 1 = 50-99, 2 = < 50 k/uL. |
| `bilirubin_band` | ordinal | no | 0 = bilirubin <= 1.8 mg/dL (1.5 x ULN), 1 = above 1.8 up to 3.6, 2 = above 3.6 (3 x ULN). |

### Social and access

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `insurance_tier` | ordinal | no | Insurance: 0 = commercial, 1 = Medicare, 2 = Medicaid or uninsured. |
| `transport_barrier` | binary | no | 1 = has transportation barriers to clinic appointments; 0 = documented as absent (no transportation barriers to clinic appointments). |
| `financial_distress` | binary | no | 1 = reports financial distress and difficulty affording copays; 0 = documented as absent (no financial distress or difficulty affording care). |
| `outside_fragmented_care` | binary | no | 1 = receives fragmented care at an outside hospital with incomplete records; 0 = documented as absent (receives all oncology care within this health system without outside hospital records). |
| `ses_barrier_score` | count | no | Number of documented access barriers, 0-4: insurance_tier == 2, transport_barrier, financial_distress, and outside_fragmented_care. |

### Note cadence

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `note_count_180` | count | yes | Number of dated notes of every type (clinic, emergency, inpatient, nursing, social work, telephone, portal, pathology, and imaging) on days -180 to -1. |
| `note_burst_14d` | count | yes | Largest number of dated notes falling within any 15-day window [d, d + 14] before index. |
| `phone_contact_count_180` | count | yes | Telephone encounters and patient portal messages on days -180 to -1. |
| `triage_call_count_90` | count | yes | Symptom-triage telephone calls (the patient calling about a symptom) on days -90 to -1. |
| `portal_message_count_180` | count | yes | Patient portal messages on days -180 to -1. |
| `nursing_contact_count_180` | count | yes | Oncology nursing notes (intake, distress screening, nurse visits) on days -180 to -1. |
| `social_work_note_count_180` | count | yes | Social work notes (psychosocial assessment, barrier follow-up, resource referral) on days -180 to -1. |
| `days_since_triage_call` | count | yes | Days from the most recent symptom-triage telephone call on days -180 to -1 to index; 180 when there is none. |

### Longitudinal summaries

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `crcl_slope_180` | continuous | no | Least-squares slope of Cockcroft-Gault creatinine clearance (each creatinine result on days -180 to -1 with that day's vital-signs weight) in mL/min per 30 days; 0 with fewer than two such days. |
| `ed_visits_90` | count | yes | Emergency-department encounters on days -90 to -1 (encounter modality). |
| `weight_change_180` | continuous | no | Percent change from the first to the last vital-signs weight on days -180 to -1; 0 with fewer than two weights. |
| `ldh_jump_60` | continuous | no | log(mean LDH on days -60 to -1) - log(mean LDH on days -180 to -61); 0 when either window has no LDH result. |
| `platelet_nadir_180` | continuous | yes | Lowest platelet count (k/uL) on days -180 to -1 (the latest value when there is none). |
| `anc_cv_180` | continuous | yes | Coefficient of variation (SD / mean) of absolute neutrophil counts on days -180 to -1; 0 with fewer than two results. |
| `days_since_discharge` | count | yes | Days from the most recent inpatient discharge to index (encounter modality); missing (NaN) when the record has no inpatient stay. |

### Observation presence

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `lab_burst_14d` | count | yes | Largest number of distinct lab-draw days within any 15-day window (daily inpatient panels form bursts). |
| `lab_cadence_ratio` | continuous | yes | (lab days on days -30 to -1 + 0.5) / (lab days on days -180 to -31 / 5 + 0.5): recent lab cadence relative to the five months before. |
| `cross_modal_burst_7d` | count | yes | Largest number of events within any 8-day window [d, d + 7], counting each modality's distinct days of labs, vital signs, encounters, and notes (PRO forms excluded). |

### PRO-CTCAE

| Column | Type | Heavy-tailed | Definition |
|---|---|---|---|
| `pro_fatigue` | ordinal | no | Fatigue severity 0-4 on the most recent PRO-CTCAE form; missing (NaN) when the patient completed no form. |
| `pro_pain_mean` | continuous | no | Mean general-pain severity (0-4) over all PRO-CTCAE forms; missing (NaN) without forms. |
| `pro_dyspnea_mean` | continuous | no | Mean shortness-of-breath severity (0-4) over all forms; missing (NaN) without forms. |
| `pro_appetite_mean` | continuous | no | Mean decreased-appetite severity (0-4) over all forms; missing (NaN) without forms. |
| `pro_fatigue_slope` | continuous | no | Least-squares slope of fatigue severity over form days, in points per 30 days; 0 with fewer than two forms on different days. |
| `pro_dropoff_60d` | continuous | no | PRO forms on days -60 to -1 minus half the forms on days -180 to -61 (negative = recent drop-off). |
| `pro_burst_14d` | count | yes | Largest number of PRO form days within any 15-day window. |
| `pro_completion_rate` | continuous | no | Distinct PRO form days / (distinct outpatient-encounter days + 4), capped at 2 (needs the encounter modality). |
| `has_pro_modality` | binary | no | 1 when the patient completed any PRO-CTCAE form. |
| `pro_count_180` | count | yes | Distinct PRO form days on days -180 to -1. |
| `pro_recency_days` | count | yes | Days from the most recent PRO form on days -180 to -1 to index; 180 when there is none. |

`note_count_180` and `note_burst_14d` count every note type, telephone and portal included.

## Measurement

Each generator's report (the held-out `report`, the training corpus manifest) gives, per note
type and over all notes:

- notes per patient and words per note: median, p10, p90, p99;
- words per patient: median, p10, p90, p99;
- the LLM share of words;
- QC pass rates per check, and the kept fraction by planned-note count.

Acceptance on a pilot of at least 200 kept patients per context: each note type's median words
within 15% of its target; its p10 and p90 inside its range; the per-patient medians inside the
ranges above; and each type's LLM share within 0.10 of its target. Simulated record tests check
the rate targets on 2,000 patients per context without rendering.

The models' note features must keep at least 95% of the 64-token chunks of the p90 patient
(the MultimodalTabularPFN feature preset for these records reports retention per patient and
fails closed below that).
