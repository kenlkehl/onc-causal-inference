# Writing held-out causal programs (challenger and reserve author guide)

This page is for the agents that write held-out data-generating programs for the prior-rounds
program: the held-out challenger (once per round) and the reserve author (once). It is the only
benchmark documentation they read, together with `./run causal_programs catalog` (the program
language) and `benchmarks/prior_rounds/program.json` (round settings). In your clean room these
files are under `inputs/` (`inputs/benchmarks/prior_rounds/program.json`).

## What the programs are for

Two causal foundation models estimate per-patient treatment effects: a tabular model that reads
a feature table, and a multimodal model that reads clinical records (notes and structured
modalities). Both are trained on a frozen prior that the program authors do not see. Each round, the
challenger writes programs after that round's prior is frozen; the models are then scored on data
the programs generate. Programs should describe mechanisms that are plausible for observational
oncology data. A clinician or epidemiologist should recognize them: real treatment-selection
patterns, effect modification, documentation and measurement processes, informative presence,
and functional forms. They should vary in difficulty.

## Two kinds of program

* `kind: "tabular"` programs generate their own covariates and test the tabular model. Each
  accepted program yields `draws_per_spec` independent draws, each with `tabular.query_rows`
  query patients and a `tabular.context_pool` context pool, cut into context cohorts of the
  sizes in `tabular.n_ctx_grid`. Feature counts may be very small: a program with one
  confounder, or one confounder and one modifier, is valid and wanted. Each round needs at least
  `targets.tabular_small_p_min` tabular programs with at most `targets.small_p_max` columns.
  For this count, a categorical column with k levels counts as k − 1 columns (3 levels when
  `levels` is omitted), and latent columns do not count.
* `kind: "record"` programs read documented columns of the benchmark's synthetic patient records
  (the schema below) and test both models on rendered clinical records. They name the columns they
  read in `requires`. A round's record programs are drawn on the `validation` corpora (validation
  split) or the `test_iid` corpora (test split); the reserve's record programs are drawn on the
  `test_shift` corpora.

Every program must be a primary cell (`"cell": "primary"`): treatment, outcome, and effect read
only observed columns. `./run causal_programs validate FILE` checks that a program is consistent
with the cell it declares (for record programs pass `--observed-columns` with the documented
columns you use); `submit` refuses any other cell without counting the submission.

A record program must also be drawable on every arm its programs are drawn on: at least one
record type of that arm must document all the columns in `requires` together. A record type is
one generator of the schema below, with one of the arm's contexts for the generators that have
context columns. For example, columns of two different contexts are never documented together,
and a context's columns cannot be drawn on an arm without that context. `submit` refuses a
record program that no record type supports, without counting the submission.

A record program reads a categorical column (type `categorical` in the schema below, with
numbered levels) one level at a time, `{"op": "col", "name": ..., "level": j}` with `j` below its
level count, and reads every other column (binary, ordinal, count, continuous) by value, without
`level`. `submit` refuses, without counting the submission, a record program that reads a
categorical column by value or another column by level.

## Round rules

* **Targets and cap.** `targets` in `program.json` gives the round's numbers of tabular and record
  programs (`reserve_targets` for the reserve). You may submit at most
  `submission_cap_multiplier` times the target count of each kind.
* **Novelty.** Submission scores a program's exact description length (DL, in bits) under the
  frozen training grammar: the whole program for tabular programs, the mechanism part
  (expressions, link, effect regime, targets, parameters) for record programs. A program is
  accepted when its DL reaches the `novelty.dl_quantile` percentile of DLs of programs sampled
  from that grammar, or when it uses something the grammar cannot express (`out_of_support`).
  A parameter value is scored at the nearest value the training prior uses, so unusual
  parameter values alone do not make a program novel. Exact duplicates of training programs are
  rejected. A rejection means the program is too probable under the training prior; make it
  genuinely different (a different mechanism, not added noise or padding).
* **Sealing.** An accepted program, and any plugin it uses, is moved out of your workspace into
  sealed storage at once. After the round closes, accepted programs are split between a visible
  validation split and a sealed test split by a keyed hash that no author controls.
* **After the round.** When the round's test results are unsealed, its programs are added to the
  training material for later rounds (`benchmarks/prior_rounds/burned/`). Aggregate results by
  tag, DL bucket, feature-count bucket, and context size appear in
  `artifacts/prior_rounds/feedback/`. Reserve programs are never added to training and stay sealed.
* **Plugins.** A new operator may be supplied as a plugin module (`--plugins DIR`, see the
  catalog). Plugin files may import only `numpy`, `math`, `causal_programs.expr`, and
  `causal_programs.schema`, and must be pure numeric functions.

## Tags

Each submission carries one tag from `tag_vocabulary` in `program.json`, naming the main feature
that makes the program hard (for example `threshold-rule`, `informative-missingness`, or
`few-variables`). Results are reported by tag.

## Commands

Run every command from your clean room through its `./run` wrapper, with paths relative to the
room:

```bash
./run causal_programs catalog
./run causal_programs validate FILE [--observed-columns a,b,c] [--plugins DIR]
./run submit --kind tabular|record --tag TAG FILE [--plugins DIR]   # this round's or the reserve's submit
./run remaining
./run ls [DIR]
```

Submission prints only accepted or rejected, the DL in bits (or `out_of_support`), and the
remaining submissions.

<!-- BEGIN heldout_bench schema (generated by `python -m heldout_bench.cli schema --markdown`; do not edit) -->
# Documented columns for record programs

Each benchmark corpus is a set of synthetic oncology patients whose records (clinical notes and, for
some record types, structured modalities) were generated once. A *draw* adds a treatment `T` and a
binary adverse outcome `Y` to a corpus. A `kind: "record"` causal program (see
`python -m causal_programs catalog`) defines a draw: its treatment, outcome, and effect
expressions read the named columns below, which every patient's record documents. Models see the
records, the clinical question, and `T` and `Y` of context patients, and predict each query
patient's treatment effect on risk.

Rules:

* `cell` must be `"primary"`: `requires` names only columns listed here for the record type.
* A program applies to every corpus whose record type (and, for disease-feature columns, cancer
  context) documents all of its `requires`; it is skipped elsewhere.
* `Y = 1` is an adverse event, so a benefit regime lowers risk (negative effect).
* `heavy_tailed: yes` marks counts, ratios, day counts, and right-skewed labs; list them in
  `requires` as `{"name": ..., "heavy_tailed": true}` to read them on the log1p scale.
* Missing values (NaN, only where a description says so) are read as the observed median by
  `col`; `{"op": "missing", "name": ...}` reads the 0/1 missingness indicator.
* Intercepts are calibrated on each corpus, so `treat_rate` and `control_risk` hold per corpus.

## Record types (generators)

* `notes_only`: Dated clinical notes only, with varying history, note availability and style. They may include primary care notes before the oncology consultation, the consultation and oncology progress notes, nursing and social work notes, telephone encounters and patient portal messages, emergency notes, admission histories and physicals, daily inpatient progress notes, discharge summaries, and pathology and imaging reports. Narrative, copied sections and imported tables can appear together in one note. These are the same patients and notes as the matching longitudinal corpus, without the structured modalities.
* `longitudinal`: Dated clinical notes with a variable history, note feed and writing style. Structured records cover up to a year before treatment and include laboratory panels (CBC with differential, BMP, CMP, LDH), encounters with ICD-10-CM and CPT codes, vital signs and PRO-CTCAE symptom forms. Older primary care notes can extend beyond the window of linked structured data.
* `longitudinal_no_pros`: The same patients and records as the matching longitudinal corpus with the PRO-CTCAE modality removed.
* `pros_only`: The same patients as the matching longitudinal corpus with only the PRO-CTCAE modality kept (no notes, labs, encounters, or vitals). Patients who completed no forms have an empty record.

Days are relative to the index date (day 0, the treatment decision); every record ends by day -1.
The `notes_only`, `longitudinal_no_pros`, and `pros_only` corpora reuse the patients of the
`longitudinal` corpus of the same name.

## Contexts

Each corpus belongs to one cancer context. The treatment comparison and the outcome are stated in
the clinical question given to models; notes never name either treatment.

| context | cancer | setting | treatment vs comparator | outcome (Y = 1) | arms |
|---|---|---|---|---|---|
| `hnscc` | head and neck squamous cell carcinoma | locally advanced, definitive treatment | concurrent cisplatin with radiotherapy vs cetuximab with radiotherapy | death or locoregional failure within two years | validation, test_iid |
| `dlbcl` | diffuse large B-cell lymphoma | newly diagnosed, older adults | full-dose R-CHOP vs R-mini-CHOP | death or progression within two years | validation, test_iid |
| `mesothelioma` | pleural mesothelioma | unresectable, first line | nivolumab with ipilimumab vs platinum with pemetrexed | death within 18 months | validation, test_iid |
| `aml_older` | acute myeloid leukemia | newly diagnosed, age 65 or older | intensive induction (7+3) vs venetoclax with azacitidine | death within one year | validation, test_iid |
| `anal_scc` | anal squamous cell carcinoma | localized, definitive chemoradiation | chemoradiation with mitomycin and 5-FU vs chemoradiation with cisplatin and 5-FU | colostomy, recurrence, or death within three years | test_shift |
| `sarcoma` | soft-tissue sarcoma | advanced, first line | doxorubicin vs doxorubicin with ifosfamide | death within 18 months | test_shift |
| `net` | well-differentiated neuroendocrine tumor | advanced, progressing | capecitabine with temozolomide vs peptide receptor radionuclide therapy | progression or death within two years | test_shift |
| `hodgkin` | classical Hodgkin lymphoma | advanced stage, first line | ABVD vs brentuximab vedotin with AVD | progression or death within three years | test_shift |
| `cll` | chronic lymphocytic leukemia | first line, treatment indicated | BTK inhibitor vs venetoclax with obinutuzumab | progression or death within three years | pilot |

## Arms and sizes

| arm | contexts | corpora per context | query patients | context pools | grid sizes N_ctx |
|---|---|---|---|---|---|
| `pilot` | cll | 2 | 20 | 40 | 20, 40 |
| `validation` | hnscc, dlbcl, mesothelioma, aml_older | 2 | 200 | 2,000 to 20,000 (one size per corpus) | 100, 200, 400, 800, 2,000, 5,000, 10,000 |
| `test_iid` | hnscc, dlbcl, mesothelioma, aml_older | 3 | 200 | 2,000 to 20,000 (one size per corpus) | 100, 200, 400, 800, 2,000, 5,000, 10,000 |
| `test_shift` | anal_scc, sarcoma, net, hodgkin | 3 | 200 | 2,000 to 20,000 (one size per corpus) | 100, 200, 400, 800, 2,000, 5,000, 10,000 |

Every corpus has fixed query patients and a context pool, and pools differ between corpora (up to
20,000 patients). A draw evaluates the program on all of the corpus's patients
(query and pool), samples `T` and `Y`, and forms one context cohort for each grid size N_ctx below
the corpus's pool and one of the whole pool, from a random permutation of the pool (disjoint blocks
while they fit), each with both treatment arms. Models get `T` and `Y` of the context cohort only
and predict the query patients. Each program adds a few independent draws per corpus.

## Columns

### Demographics

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `age` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Age at index in whole years (consultation note). |
| `male` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = man, 0 = woman (consultation note). |
| `height_cm` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Height in whole centimeters (consultation note). |
| `weight_kg` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Most recent body weight in kg, one decimal (the final oncology clinic note, the only note that states a weight; longitudinal records: the latest vital-signs weight). |

### Performance and history

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `ecog` | ordinal | no | notes_only, longitudinal, longitudinal_no_pros | ECOG performance status 0-4 stated in the final oncology clinic note (earlier oncology notes state superseded values). |
| `neuropathy_grade` | ordinal | no | notes_only, longitudinal, longitudinal_no_pros | Peripheral neuropathy grade 0-3; 0 = documented as absent (consultation note). |
| `medication_count` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Number of current prescription medications (consultation note). |
| `polypharmacy` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 when medication_count >= 5. |

### Labs

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `creatinine` | continuous | yes | notes_only, longitudinal, longitudinal_no_pros | Most recent serum creatinine, mg/dL (2 decimals). |
| `albumin` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Most recent serum albumin, g/dL (1 decimal). |
| `hemoglobin` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Most recent hemoglobin, g/dL (1 decimal). |
| `platelets` | continuous | yes | notes_only, longitudinal, longitudinal_no_pros | Most recent platelet count, k/uL (whole numbers). |
| `anc` | continuous | yes | notes_only, longitudinal, longitudinal_no_pros | Most recent absolute neutrophil count, k/uL (1 decimal). |
| `ldh` | continuous | yes | notes_only, longitudinal, longitudinal_no_pros | Most recent lactate dehydrogenase, U/L (whole numbers; upper limit of normal 250). |
| `bilirubin` | continuous | yes | notes_only, longitudinal, longitudinal_no_pros | Most recent total bilirubin, mg/dL (1 decimal; upper limit of normal 1.2). |
| `alt` | continuous | yes | notes_only, longitudinal, longitudinal_no_pros | Most recent alanine aminotransferase, U/L (whole numbers). |

### Comorbidities

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `diabetes` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = type 2 diabetes mellitus; 0 = documented as absent (no diabetes). |
| `heart_failure` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = heart failure; 0 = documented as absent (no heart failure). |
| `copd` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = COPD; 0 = documented as absent (no COPD). |
| `ckd` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = chronic kidney disease; 0 = documented as absent (no chronic kidney disease). |
| `prior_mi` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = prior myocardial infarction; 0 = documented as absent (no prior myocardial infarction). |
| `hearing_loss` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = bilateral hearing loss, uses hearing aids; 0 = documented as absent (no hearing loss). |

### Frailty deficits

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `falls` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = two falls in the past six months; 0 = documented as absent (no falls in the past six months). |
| `weight_loss` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = unintentional weight loss of more than 5% over six months; 0 = documented as absent (no unintentional weight loss of more than 5% over six months). |
| `adl_help` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = needs help with bathing and dressing; 0 = documented as absent (does not need help with activities of daily living). |
| `cognitive` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = mild cognitive impairment reported by family; 0 = documented as absent (no cognitive impairment). |
| `incontinence` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = urinary incontinence; 0 = documented as absent (no urinary incontinence). |
| `slow_gait` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = slow gait, walks with a cane; 0 = documented as absent (normal gait without an assistive device). |
| `limited_support` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = lives alone with limited social support; 0 = documented as absent (lives with family who provide daily support). |
| `frailty_count` | count | no | notes_only, longitudinal, longitudinal_no_pros | Number of frailty deficits present, 0-8: falls, weight_loss, adl_help, cognitive, incontinence, slow_gait, limited_support, and polypharmacy. |

### Derived clinical

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `crcl` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Cockcroft-Gault creatinine clearance in mL/min, (140 - age) x weight_kg / (72 x creatinine), x 0.85 for women (computed from documented values; never written in notes). |
| `calvert_term` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | min(crcl, 125) + 25 in mL/min (the Calvert-formula renal term). |
| `log_ldh_ratio` | continuous | no | notes_only, longitudinal, longitudinal_no_pros | Natural log of ldh / 250 (LDH relative to its upper limit of normal). |
| `ecog_band` | ordinal | no | notes_only, longitudinal, longitudinal_no_pros | 0 = ECOG 0-1, 1 = ECOG 2, 2 = ECOG 3-4. |
| `platelet_band` | ordinal | no | notes_only, longitudinal, longitudinal_no_pros | 0 = platelets >= 100, 1 = 50-99, 2 = < 50 k/uL. |
| `bilirubin_band` | ordinal | no | notes_only, longitudinal, longitudinal_no_pros | 0 = bilirubin <= 1.8 mg/dL (1.5 x ULN), 1 = above 1.8 up to 3.6, 2 = above 3.6 (3 x ULN). |

### Social and access

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `insurance_tier` | ordinal | no | notes_only, longitudinal, longitudinal_no_pros | Insurance: 0 = commercial, 1 = Medicare, 2 = Medicaid or uninsured (Social Work Screening or Nursing intake). |
| `transport_barrier` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = has transportation barriers to clinic appointments; 0 = documented as absent (no transportation barriers to clinic appointments). |
| `financial_distress` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = reports financial distress and difficulty affording copays; 0 = documented as absent (no financial distress or difficulty affording care). |
| `outside_fragmented_care` | binary | no | notes_only, longitudinal, longitudinal_no_pros | 1 = receives fragmented care at an outside hospital with incomplete records; 0 = documented as absent (receives all oncology care within this health system without outside hospital records). |
| `ses_barrier_score` | count | no | notes_only, longitudinal, longitudinal_no_pros | Number of documented access barriers, 0-4: insurance_tier == 2, transport_barrier, financial_distress, and outside_fragmented_care. |

### Note cadence

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `note_count_180` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Number of dated notes of every type (clinic, emergency, inpatient, nursing, social work, telephone, portal, pathology, and imaging) on days -180 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `note_burst_14d` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Largest number of dated notes falling within any 15-day window [d, d + 14] before index. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `phone_contact_count_180` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Telephone encounters and patient portal messages on days -180 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `triage_call_count_90` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Symptom-triage telephone calls (the patient calling about a symptom) on days -90 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `portal_message_count_180` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Patient portal messages on days -180 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `nursing_contact_count_180` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Oncology nursing notes (intake, distress screening, nurse visits) on days -180 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `social_work_note_count_180` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Social work notes (psychosocial assessment, barrier follow-up, resource referral) on days -180 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `days_since_triage_call` | count | yes | notes_only, longitudinal, longitudinal_no_pros | Days from the most recent symptom-triage telephone call on days -180 to -1 to index; 180 when there is none. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |

### Longitudinal summaries

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `crcl_slope_180` | continuous | no | longitudinal, longitudinal_no_pros | Least-squares slope of Cockcroft-Gault creatinine clearance (each creatinine result on days -180 to -1 with that day's vital-signs weight) in mL/min per 30 days; 0 with fewer than two such days. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `ed_visits_90` | count | yes | longitudinal, longitudinal_no_pros | Emergency-department encounters on days -90 to -1 (encounter modality). Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `weight_change_180` | continuous | no | longitudinal, longitudinal_no_pros | Percent change from the first to the last vital-signs weight on days -180 to -1; 0 with fewer than two weights. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `ldh_jump_60` | continuous | no | longitudinal, longitudinal_no_pros | log(mean LDH on days -60 to -1) - log(mean LDH on days -180 to -61); 0 when either window has no LDH result. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `platelet_nadir_180` | continuous | yes | longitudinal, longitudinal_no_pros | Lowest platelet count (k/uL) on days -180 to -1 (the latest value when there is none). Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `anc_cv_180` | continuous | yes | longitudinal, longitudinal_no_pros | Coefficient of variation (SD / mean) of absolute neutrophil counts on days -180 to -1; 0 with fewer than two results. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `days_since_discharge` | count | yes | longitudinal, longitudinal_no_pros | Days from the most recent inpatient discharge to index (encounter modality); missing (NaN) when the record has no inpatient stay. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |

### Observation presence

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `lab_burst_14d` | count | yes | longitudinal, longitudinal_no_pros | Largest number of distinct lab-draw days within any 15-day window (daily inpatient panels form bursts). Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `lab_cadence_ratio` | continuous | yes | longitudinal, longitudinal_no_pros | (lab days on days -30 to -1 + 0.5) / (lab days on days -180 to -31 / 5 + 0.5): recent lab cadence relative to the five months before. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `cross_modal_burst_7d` | count | yes | longitudinal, longitudinal_no_pros | Largest number of events within any 8-day window [d, d + 7], counting each modality's distinct days of labs, vital signs, encounters, and notes (PRO forms excluded). Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |

### PRO-CTCAE

| column | type | heavy_tailed | generators | description |
|---|---|---|---|---|
| `pro_fatigue` | ordinal | no | longitudinal, pros_only | Fatigue severity 0-4 on the most recent PRO-CTCAE form; missing (NaN) when the patient completed no form. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_pain_mean` | continuous | no | longitudinal, pros_only | Mean general-pain severity (0-4) over all PRO-CTCAE forms; missing (NaN) without forms. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_dyspnea_mean` | continuous | no | longitudinal, pros_only | Mean shortness-of-breath severity (0-4) over all forms; missing (NaN) without forms. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_appetite_mean` | continuous | no | longitudinal, pros_only | Mean decreased-appetite severity (0-4) over all forms; missing (NaN) without forms. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_fatigue_slope` | continuous | no | longitudinal, pros_only | Least-squares slope of fatigue severity over form days, in points per 30 days; 0 with fewer than two forms on different days. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_dropoff_60d` | continuous | no | longitudinal, pros_only | PRO forms on days -60 to -1 minus half the forms on days -180 to -61 (negative = recent drop-off). Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_burst_14d` | count | yes | longitudinal, pros_only | Largest number of PRO form days within any 15-day window. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_completion_rate` | continuous | no | longitudinal | Distinct PRO form days / (distinct outpatient-encounter days + 4), capped at 2 (needs the encounter modality). Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `has_pro_modality` | binary | no | longitudinal, pros_only | 1 when the patient completed any PRO-CTCAE form. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_count_180` | count | yes | longitudinal, pros_only | Distinct PRO form days on days -180 to -1. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |
| `pro_recency_days` | count | yes | longitudinal, pros_only | Days from the most recent PRO form on days -180 to -1 to index; 180 when there is none. Windows use available history, which can be as short as 60 days. Omitted feeds contribute no events to counts. |

## Disease-feature columns (per context)

Documented for every patient of the context in the record types with notes
(notes_only, longitudinal, longitudinal_no_pros); named `context.feature`.

### `hnscc` (head and neck squamous cell carcinoma)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `hnscc.primary_site` | categorical | no | Primary site (unordered): 0 = oropharynx, 1 = larynx, 2 = oral cavity, 3 = hypopharynx (pathology report); read one level with {"op": "col", "name": "hnscc.primary_site", "level": j}. |
| `hnscc.p16` | binary | no | p16 status: 1 = positive, 0 = negative (pathology report). |
| `hnscc.t_stage` | ordinal | no | T stage: 0 = T1, 1 = T2, 2 = T3, 3 = T4 (imaging report). |
| `hnscc.n_stage` | ordinal | no | N stage: 0 = N0, 1 = N1, 2 = N2, 3 = N3 (imaging report). |

### `dlbcl` (diffuse large B-cell lymphoma)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `dlbcl.stage` | ordinal | no | Stage: 0 = I, 1 = II, 2 = III, 3 = IV (imaging report). |
| `dlbcl.extranodal_sites` | count | no | Number of extranodal sites, 0-5 (imaging report). |
| `dlbcl.bulky` | binary | no | 1 = bulky disease (largest mass over 7.5 cm); 0 = no bulky disease (imaging report). |
| `dlbcl.cell_of_origin` | binary | no | Cell of origin: 1 = GCB, 0 = non-GCB (pathology report). |
| `dlbcl.myc_rearranged` | binary | no | 1 = MYC rearrangement detected by FISH; 0 = no MYC rearrangement by FISH (pathology report). |

### `mesothelioma` (pleural mesothelioma)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `mesothelioma.histology` | categorical | no | Histology (unordered): 0 = epithelioid, 1 = biphasic, 2 = sarcomatoid (pathology report); read one level with {"op": "col", "name": "mesothelioma.histology", "level": j}. |
| `mesothelioma.stage` | ordinal | no | Stage: 0 = I, 1 = II, 2 = III, 3 = IV (imaging report). |
| `mesothelioma.asbestos` | binary | no | 1 = occupational asbestos exposure; 0 = no known asbestos exposure (consultation note). |
| `mesothelioma.pleural_effusion` | binary | no | 1 = pleural effusion on imaging; 0 = no pleural effusion (imaging report). |

### `aml_older` (acute myeloid leukemia)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `aml_older.eln_risk` | ordinal | no | ELN 2022 risk: 0 = favorable, 1 = intermediate, 2 = adverse (pathology report). |
| `aml_older.tp53` | binary | no | 1 = TP53 mutation detected; 0 = no TP53 mutation detected (pathology report). |
| `aml_older.secondary_aml` | binary | no | 1 = secondary AML arising from prior myelodysplastic syndrome; 0 = no antecedent myelodysplastic syndrome (consultation note). |
| `aml_older.marrow_blasts` | continuous | yes | Bone marrow blasts in %, 20-95 (pathology report; right-skewed). |

### `anal_scc` (anal squamous cell carcinoma)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `anal_scc.t_stage` | ordinal | no | T stage: 0 = T1, 1 = T2, 2 = T3, 3 = T4 (imaging report). |
| `anal_scc.n_stage` | ordinal | no | N stage: 0 = N0, 1 = N1 (imaging report). |
| `anal_scc.hiv` | binary | no | 1 = HIV infection, on antiretroviral therapy; 0 = HIV negative (consultation note). |

### `sarcoma` (soft-tissue sarcoma)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `sarcoma.subtype` | categorical | no | Histologic subtype (unordered): 0 = leiomyosarcoma, 1 = liposarcoma, 2 = undifferentiated pleomorphic sarcoma, 3 = synovial sarcoma, 4 = angiosarcoma (pathology report); read one level with {"op": "col", "name": "sarcoma.subtype", "level": j}. |
| `sarcoma.grade` | ordinal | no | FNCLCC grade: 0 = 1, 1 = 2, 2 = 3 (pathology report). |
| `sarcoma.tumor_size_cm` | continuous | yes | Largest tumor dimension in cm, 2-35 (imaging report; right-skewed). |

### `net` (well-differentiated neuroendocrine tumor)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `net.primary_site` | categorical | no | Primary site (unordered): 0 = small bowel, 1 = pancreas, 2 = rectum, 3 = lung, 4 = unknown primary (pathology report); read one level with {"op": "col", "name": "net.primary_site", "level": j}. |
| `net.grade` | ordinal | no | WHO grade: 0 = G1, 1 = G2, 2 = G3 (pathology report). |
| `net.ki67` | continuous | yes | Ki-67 index in %, 1-40 (pathology report; right-skewed). |
| `net.sstr_imaging` | binary | no | Somatostatin receptor imaging: 1 = positive, 0 = negative (imaging report). |

### `hodgkin` (classical Hodgkin lymphoma)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `hodgkin.stage` | ordinal | no | Stage: 0 = IIB, 1 = III, 2 = IV (imaging report). |
| `hodgkin.b_symptoms` | binary | no | 1 = B symptoms (drenching night sweats, fevers); 0 = no B symptoms (consultation note). |
| `hodgkin.bulky` | binary | no | 1 = bulky mediastinal mass; 0 = no bulky disease (imaging report). |
| `hodgkin.marrow_involvement` | binary | no | 1 = bone marrow involvement on biopsy; 0 = no bone marrow involvement (pathology report). |

### `cll` (chronic lymphocytic leukemia)

| column | type | heavy_tailed | description |
|---|---|---|---|
| `cll.ighv` | binary | no | IGHV status: 1 = mutated, 0 = unmutated (pathology report). |
| `cll.del17p` | binary | no | 1 = del(17p) detected by FISH; 0 = no del(17p) by FISH (pathology report). |
| `cll.rai_stage` | ordinal | no | Rai stage: 0 = 0, 1 = I, 2 = II, 3 = III, 4 = IV (pathology report). |
<!-- END heldout_bench schema -->
