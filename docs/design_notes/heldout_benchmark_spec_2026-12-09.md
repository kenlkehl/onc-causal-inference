# Held-out benchmark specification (`heldout_2026-12-09`)

Status: **draft for review (2026-12-10)**. Nothing in the test arms is generated
until this document is approved and frozen (`python -m heldout_bench.cli freeze`
records its SHA-256, the code-tree hash, and the commit in
`heldout_bench/FREEZE.json`; test-arm generation refuses to run when those hashes
do not match).

## 1. Purpose and scope

`heldout_bench` generates independent synthetic oncology cohorts for evaluating
in-context causal foundation models (`SparseTabularCausalPFN` and
`MultimodalTabularPFN` in `oci/longitudinal/multimodal_pfn.py`) against
classical baselines. It produces three evaluation arms across four modality
generators:

| Arm | Use | Corpora | Draws per corpus (`notes_only` / `longitudinal` / `longitudinal_no_pros` / `pros_only`) | Who sees results |
|---|---|---:|---|---|
| `validation` | baseline tuning, validation diagnostics | 8 | 16 / 16 / 12 / 8 | everyone |
| `test_iid` | sealed test, same contexts as validation | 12 | 20 / 20 / 12 / 8 | nobody until `unseal` |
| `test_shift` | sealed test, unseen cancers & shifted mechanisms | 12 | 20 / 20 / 12 / 8 | nobody until `unseal` |

A `pilot` arm (CLL, 2 corpora × 60 patients per generator, 4 draws per corpus)
measures writer throughput and QC pass rates; it is never scored.

Four generators emit each arm using the exact Suite 2 row schema
(`oci/longitudinal/events.py`):

1. **`notes_only`** (rendered by the note writer): dated clinical notes only
   (`notes`, `clinical_text`); structured streams are empty lists. One note per
   note-bearing encounter of the record simulation (section 3): about 13 notes
   per patient at the median (mean about 17), from primary care, oncology
   clinic, emergency, inpatient, nursing, and social-work encounters plus the
   diagnostic pathology and imaging reports. Notes include explicit SES/access
   documentation and cadence/burstiness variation driven by latent disease burden
   and the documented `ses_barrier_score`, plus independent MCAR variation.
2. **`longitudinal`** (rendered by the note writer): the same kind of record with
   all five streams (`notes`, `labs`, `encounters`, `vitals`, `pros`); every
   number written in a note equals the stream value on that day. Includes daily
   inpatient `CBC_DIFF`/`BMP`/`vitals` bursts (with a note for every hospital
   day) and informative/MCAR PRO completion and dropout (including 0-PRO
   patients).
3. **`longitudinal_no_pros`** (derived deterministically from `longitudinal` at
   **zero extra LLM cost**): identical `notes`, `labs`, `encounters`, and
   `vitals`, with `pros = []` for every patient and a dedicated PRO-free draw
   schedule (12 draws/corpus). Tests partial structured stream handling without
   PROs.
4. **`pros_only`** (derived deterministically from `longitudinal` at **zero
   extra LLM cost**): `pros` only, with `notes = []`, `clinical_text = ""`,
   `labs = []`, `encounters = []`, `vitals = []`, and a dedicated 8-draw
   schedule (`P2_pro_only`) 100% identifiable strictly from the PRO stream
   (severity, trajectory, completion counts, burstiness, and dropout).

## 2. Independence from the training priors

The benchmark is built so its mechanisms, contexts, code, and note writer differ
from everything the models were trained or tuned on.

### Clinical & longitudinal mechanism classes (carried forward)

| Class | Mechanism | Difference from training priors |
|---|---|---|
| `V1` | Derived index: Cockcroft–Gault creatinine clearance from age, weight, sex, and serum creatinine; derived value never written | Ratio-product of four raw-unit components |
| `V2` | Guideline bands with a rare top level (platelets, bilirubin, ECOG) | Fixed clinical cut points with rare 2–6% top band |
| `V3` | Latest pre-index value is causal (albumin, hemoglobin, ECOG); 0–2 earlier values in earlier notes | Must resolve chronological ordering from relative-day headers |
| `V4` | Frailty index: count of 8 documented deficits (present or explicitly absent) | Deficit count over negated and affirmed findings across note types |
| `V5` | Hazard-horizon risk: `r_a(x) = 1 − exp(−Λ0 · exp(η_a(x)))` with log-LDH-ratio modifier | Complementary log-log link on hazard-ratio scale |
| `L1` | 30-day slope of derived CrCl over last 180 days (same-day creatinine & weight) | Slope of a derived index |
| `L2` | Latest albumin × ED visits in last 90 days (self-exciting Hawkes ED process) | Lab recency × Hawkes encounter count |
| `L3` | Cross-modal reserve index: `z(latest Hb) − z(latest PRO fatigue, NaN-safe) + z(% weight change)` | Combines lab, PRO, and vital streams |
| `S1` (shift) | Eligibility conjunction: benefit only when 2–4 criteria all hold | Criteria over derived and negated text findings |
| `S2` (shift) | Calvert dose cap: `min(CrCl, 125) + 25` | Saturating piecewise dose function of derived index |
| `S3` (shift) | Rare-stratum crossover (4–8% context biomarker stratum) | Effect reversal confined to a rare written biomarker stratum |
| `L4` (shift) | LDH change point: log mean over days −60..−1 minus days −180..−61 | Level-shift detection in a series |
| `L5` (shift) | Platelet nadir or neutrophil CV over days −180..−1 | Extremes and dispersion |
| `L6` (shift) | Recency of last inpatient discharge: `exp(−days / 60)` | Recency of coded inpatient encounter |

### New informative-presence & SES-equity mechanism classes (`2026-12-09`)

All five new classes are **primary cells** (100% identifiable from documented
inputs) and use **diverse nonlinear functional forms** (`linear`, `quadratic`,
`tanh`, `hinge_pos`, `hinge_neg`, `step`, `band`) **plus pairwise interactions
and conjunctions** between presence/SES features and clinical confounders or
modifiers in treatment $T$, control outcome $Y_0$, and treatment effect
$\tau(x)$:

| Class | Generator(s) | Mechanism & equity / presence stress test |
|---|---|---|
| `E1` | `notes_only`, `longitudinal`, `longitudinal_no_pros` | **SES- and cadence-confounded treatment choice (clinical modifier):** Two or three explicit note-documented SES barriers (`insurance_tier`, `transport_barrier`, `financial_distress`, `outside_fragmented_care`, `ses_barrier_score`) confound $T$ and $Y_0$ with nonlinear shapes and interactions with clinical burden/labs. One cadence column (`note_count_180`, `note_burst_14d`, or, on the longitudinal generators, `lab_cadence_ratio`) always enters $T$ and, in 70% of draws, $Y_0$; otherwise it is a treatment-only cause. Cadence is a measured confounder or instrument, not a collider. The true modifier is clinical on the logit scale (CrCl, albumin, hemoglobin, ECOG, frailty count, or LDH ratio, plus CrCl slope or LDH change point on `longitudinal` and `longitudinal_no_pros`); on the scored risk-difference scale, SES and cadence still move the ITE through baseline risk — testing whether models adjust for SES and cadence confounding without inventing SES-driven modification of the link-scale effect. |
| `E2` | `notes_only`, `longitudinal`, `longitudinal_no_pros` | **SES × clinical heterogeneous treatment effect:** Explicit SES/access barriers interact nonlinearly or via conjunction with clinical disease burden / renal function / frailty to modify $\tau(x)$ (e.g., adherence/toxicity-monitoring sensitivity under high transport or financial barriers), with the same SES and cadence confounding as `E1`, testing true detection of SES-clinical effect modification. |
| `P1_burst` | `longitudinal`, `longitudinal_no_pros` | **Acute lab/vital burstiness (daily inpatient & ED surges):** Causal nuisance and/or CATE mechanisms driven nonlinearly (hinge, step, band, quadratic, or interaction with clinical state) by `lab_burst_14d`, `lab_cadence_ratio`, and `ed_visits_90` (from daily inpatient `CBC_DIFF`/`BMP`/`vitals` runs and Hawkes ED surges) vs. unconfounded MCAR spacing. |
| `P2_dropout` | `longitudinal` | **Informative vs. MCAR PRO dropout & sparsity:** Causal nuisance and/or CATE mechanisms involving `pro_dropoff_60d`, `pro_completion_rate`, `has_pro_stream`, `pro_count_180`, `pro_recency_days`, and `pro_burst_14d` interacting with symptom severity (`pro_fatigue`) and SES barriers. |
| `P2_pro_only` | `pros_only` | **Strictly PRO-stream-identifiable mechanisms:** Uses **only** `PRO_ONLY_FEATURES` (`pro_fatigue`, `pro_pain_mean`, `pro_dyspnea_mean`, `pro_appetite_mean`, `pro_fatigue_slope`, `pro_dropoff_60d`, `pro_burst_14d`, `has_pro_stream`, `pro_count_180`, `pro_recency_days` — never `pro_completion_rate` or unobserved outpatient denominators) with nonlinear/interacting nuisance and modifier equations, including 0-PRO patients. |
| `P3_cross` | `notes_only`, `longitudinal`, `longitudinal_no_pros` | **Cross-modal cadence / temporal clustering:** On `longitudinal` and `longitudinal_no_pros`, driven by `cross_modal_burst_7d` (computed strictly over `{labs, vitals, encounters, notes}`, excluding PROs so `P3_cross` stays invariant across `longitudinal` and `longitudinal_no_pros`), `note_burst_14d`, and `note_count_180` interacting with clinical state. On `notes_only`, driven by `note_count_180`, `note_burst_14d`, and `ses_barrier_score`. |

**Contexts.** Identical disjoint oncology contexts (absent from the Nemotron
design bank and S0–S12):

| Arm | Context | Comparison (never written in notes) |
|---|---|---|
| `validation`, `test_iid` | Head and neck SCC (`hnscc`) | concurrent cisplatin-RT vs cetuximab-RT |
| `validation`, `test_iid` | DLBCL, older adults (`dlbcl`) | R-CHOP vs R-mini-CHOP |
| `validation`, `test_iid` | Pleural mesothelioma (`mesothelioma`) | nivolumab-ipilimumab vs platinum-pemetrexed |
| `validation`, `test_iid` | AML, age ≥ 65 (`aml_older`) | intensive 7+3 vs venetoclax-azacitidine |
| `test_shift` only | Anal SCC (`anal_scc`) | chemoradiation with mitomycin-5FU vs cisplatin-5FU |
| `test_shift` only | Soft-tissue sarcoma (`sarcoma`) | doxorubicin vs doxorubicin-ifosfamide |
| `test_shift` only | Neuroendocrine tumors (`net`) | capecitabine-temozolomide vs PRRT |
| `test_shift` only | Hodgkin lymphoma (`hodgkin`) | ABVD vs BV-AVD |
| `pilot` only | CLL (`cll`) | (never scored) |

**Code & Writer Isolation.** `heldout_bench/` sits outside the `oci` wheel and
imports only the standard library, `numpy`, `scipy`, `pandas`, `pyarrow`,
`scikit-learn`, and `causal_programs` (never `oci` or `synthetic_data`; verified
by bidirectional import-boundary tests). The note writer is not fixed by the
code: any model whose family was used nowhere in the training corpora, priors,
or tuning cohorts may write, through an OpenAI-compatible server
(`--writer openai`, for example an open-weights model served by vLLM, with
optional server-specific request fields in `--request-extra`) or a Claude
endpoint of the Databricks Unity AI Gateway (`--writer databricks`).
`writer_guard.py` always refuses the denied families (Nemotron, Gemma, gpt-oss,
Qwen), allows `claude` and `inkling`, and allows any other family only when it
is declared (`--allow-other-writer`). The served model, its family class, the
transport, and the sampling settings are recorded in every corpus summary, and
requests are cached by canonical SHA-256. One writer, with one set of sampling
settings, renders the validation and both test arms of a benchmark version, so
baseline tuning on validation text transfers to the test text.

## 3. World model, SES/access latent, and records (`world.py`, `streams.py`)

The record realism targets in
[`record_realism_targets_2026-12-11.md`](record_realism_targets_2026-12-11.md) (note types
including telephone, portal, nursing, and social work; per-type rates and lengths; narrative,
copied-forward, and imported sections) supersede this section's note counts and lengths.
This section describes the generator's code, which is being rebuilt to those targets.

Each corpus simulates patients in blocks of `1,100` (`registry.BLOCK_SIZE`) until
`5,200` pass QC (200 fixed query + 5,000 context pool; context sizes
`100, 200, 400, 800, 2000, 5000`).

### Four latent factors (`world.py`, `sample_traits`)

Every patient draws four `N(0, 1)` latent variables:

* Frailty `F` (`latent_frailty`)
* Disease burden `B` (`latent_burden`, `corr(F, B) = 0.30`)
* Renal reserve `R` (`latent_renal`)
* Healthcare access / socioeconomic advantage `A` (`latent_access`, mild
  correlation with `F` and `B`: higher `A` = better access, lower barriers).
  `A` reaches the data only through the documented SES barriers below.

### Explicit note-documented SES & access variables (`world.py`)

Written for **every** patient on consultation or nursing/social-work notes (as
present or explicitly absent, verified by deterministic QC):

* **`insurance_tier`** (categorical ordered 0–2): `"commercial"` (0, private
  insurance), `"medicare"` (1, standard public coverage), or
  `"medicaid_uninsured"` (2, Medicaid / uninsured / charity care), driven by
  `-A` and age. With `a = clip((age − 65) / 5, −4, 4)`, a patient is
  Medicaid/uninsured with probability `expit(−1.45 − 1.10·A − 0.08·a)`, else
  Medicare with probability `expit(−0.30 + 0.90·a − 0.25·A)`, else commercial.
  Age is written in every record, so the tier adds no undocumented path to `T`
  or `Y`.
* **`transport_barrier`** (binary): documented transportation barriers to clinic
  visits vs. reliable transportation.
* **`financial_distress`** (binary): documented financial hardship / medication
  affordability concern vs. no financial concerns.
* **`outside_fragmented_care`** (binary): care split across outside hospitals
  or urgent care clinics vs. care consolidated within the cancer center.
* **`ses_barrier_score`** (derived in `add_derived`, range `0..4`):
  `1[insurance_tier == "medicaid_uninsured"] + transport_barrier + financial_distress + outside_fragmented_care`.
  Used both in `E1`/`E2` mechanisms and to define the post-unseal SES-barrier
  equity strata: **`equity_ses_low`** (`ses_barrier_score == 0`) vs.
  **`equity_ses_high`** (`ses_barrier_score >= 2`).

### Burden- and SES-driven cadence and MCAR noise

Latent access `A` reaches visit cadence, MNAR documentation, and PRO completion
only through the documented SES barriers (`ses_barrier_score`, and
`outside_fragmented_care` for longitudinal outpatient visits). Every primary
mechanism's $T$ and $Y$ are functions of documented columns only, so cadence
features are measured confounders, prognostic variables, or treatment-only
causes, and primary cells carry no collider bias.

* **Event-driven records (`streams.py`, both rendered generators):** one
  simulation over days `−365..−1` gives every patient a timeline of encounters
  on top of daily latent paths (Gompertz burden with an optional change point;
  LDH as a healthy baseline, log-normal with median 165 U/L and log SD 0.12 and
  capped at the documented value, plus a tumor-driven excess that ends at the
  documented value, scales with `exp(2.5 (b(t) − b(0)))`, and steps up by a
  factor `exp(U(0.8, 1.8))` at the change point, so earlier values never fall
  below the baseline, while the documented LDH itself, log-normal around 205 U/L,
  meets a smooth floor `(x⁶ + 100⁶)^(1/6)` instead of a clip; creatinine drift with acute kidney injury episodes, marrow, cachexia,
  performance status, and Ornstein–Uhlenbeck inflammation). Every note-bearing
  encounter gets exactly one note:
  * **Outpatient visits:** an inhomogeneous Poisson process modulated by burden
    `B`, `ses_barrier_score`, `outside_fragmented_care`, and independent MCAR
    rate variation, with occasional short monitoring bursts, at least one visit
    on days `−10..−1` (the final visit) and one on days `−180..−61`. Visits
    before the first visit on or after day `−150` (the oncology consultation)
    are primary care visits; later visits are oncology clinic visits. 17% of the
    visits other than the consultation and the final visit are lab-and-nurse
    visits (labs, vital signs, CPT `99211`) without a provider note.
  * **Emergency visits and admissions:** a burden-driven self-exciting Hawkes
    process; the presenting complaint is drawn with weights from that day's
    latent state and labs (fever more likely with inflammation above 1 or ANC <
    1.0 k/uL; neutropenia only with ANC < 1.0 k/uL; acute kidney injury only with
    creatinine ≥ 1.5 × the patient's median; fatigue and shortness of breath more
    likely with hemoglobin < 9.0 g/dL; shortness of breath and cough with COPD or
    heart failure). That day's vital signs follow the complaint: fever sets a
    temperature of 38.1–39.4 °C, shortness of breath adds 7 breaths per minute
    and removes 6 points of oxygen saturation, cough, abdominal pain, nausea and
    vomiting, and acute kidney injury shift pulse, respiratory rate, saturation,
    or systolic pressure (`COMPLAINT_VITALS`), and during an admission these
    changes decay by `exp(−(hospital day − 1) / 1.5)`. An emergency visit on or before day `−10` leads to an admission
    with probability `min(0.75, 0.38 + 0.12 F + 0.08 B)`, lasting 3–7 days
    (discharge by day `−2`). Admissions never span the consultation or the final
    visit, and no outpatient or emergency visit falls inside a stay. An
    admission writes the emergency note and an admission history and physical on
    its first day, an inpatient progress note on each later hospital day, and a
    discharge summary on the discharge day.
  * **No telephone or portal notes:** real pipelines filter them out before a
    model reads a record, so the simulation writes none.
  * **Nursing and social work:** a nursing intake note on the consultation day
    (60%); a social-work assessment at one later oncology visit with probability
    `expit(−1 + 0.6 ses_barrier_score)`.
  * **Diagnosis:** the pathology report falls 5–21 days before the
    consultation and the imaging report between it and the consultation (2–14
    days before the consultation without a pathology report); only report types
    that carry a context feature are written. The earliest report day is the
    diagnosis day: notes before it never mention the cancer, and the cancer's
    ICD-10-CM code appears on encounters only from it on.
  * **Calibration:** about 13 notes per patient at the median (mean about 17,
    90th percentile about 33, 99th about 67, and a tail past 100 for patients
    with repeated admissions); about 40% of notes come from emergency visits and
    admissions, 23% are oncology progress notes, and 15% primary care notes.
* **What the notes state:** a note on a lab day states that day's drawn core
  labs (creatinine, albumin, hemoglobin, platelets, ANC, LDH, bilirubin, ALT);
  oncology clinic notes state that day's ECOG; the final oncology note states
  the body weight, the only weight a `notes_only` record writes (so no weight
  trend is written and `weight_loss_pct` stays partially documented). The latest
  result of every core lab falls on a lab-reporting note's day (the final visit
  draws every panel, and later results come only from emergency visits), so a
  `notes_only` record's latest stated value is the simulation's latest value.
  The `notes_only` table's labs, ECOG, and weight are the values its notes
  state; its note-cadence columns count its notes; it has no stream summaries.
* **SES-coupled MNAR documentation:** Partially documented history (`pack_years`,
  `drinks_per_week`, `weight_loss_pct`) depends on both the true clinical value
  and `ses_barrier_score` (each barrier lowers routine history capture).
* **Longitudinal streams (`streams.py`):**
  * **Outpatient visits:** labs at oncology visits (CBC_DIFF 90%, CMP 70% or
    else BMP 25%, LDH 60%, every panel at the final visit) and at primary care
    visits (CBC_DIFF 45%, CMP 35% or else BMP 30%, never LDH), vital signs, and
    an outpatient encounter at every visit, lab-and-nurse visits included.
  * **Daily inpatient bursts:** emergency visits emit CBC_DIFF, BMP, and vitals;
    admissions emit **daily** `CBC_DIFF`, `BMP`, and `vitals` (and an inpatient
    encounter at discharge), generating authentic high-density bursts
    (`lab_burst_14d`, `lab_cadence_ratio`, `cross_modal_burst_7d`) with a note
    on every hospital day.
  * **Informative & MCAR PRO dropout:** Outpatient PRO-CTCAE capture plus
    biweekly portal check-ins depend on burden `B`, frailty `F`, symptom
    fatigue, `ses_barrier_score`, and independent MCAR dropout — intentionally
    leaving a subset of patients with **zero PROs** (`has_pro_stream = 0`),
    others with recent drop-off
    (`pro_dropoff_60d`), and others with dense symptom bursts (`pro_burst_14d`).
  * **Observed presence & PRO-only summaries:**
    * `PRESENCE_FEATURES`: `lab_burst_14d`, `lab_cadence_ratio`,
      `pro_dropoff_60d`, `pro_completion_rate`, `has_pro_stream`,
      `cross_modal_burst_7d` (over `{labs, vitals, encounters, notes}` only),
      `note_burst_14d`, `note_count_180`.
    * `PRO_ONLY_FEATURES`: `pro_fatigue`, `pro_pain_mean`, `pro_dyspnea_mean`,
      `pro_appetite_mean`, `pro_fatigue_slope`, `pro_dropoff_60d`,
      `pro_burst_14d`, `has_pro_stream`, `pro_count_180`, `pro_recency_days`.
* **Note cadence (both generators):** `note_count_180` and `note_burst_14d`
  count every note the corpus delivers, one per note event of the record,
  reports included (two notes on the same day count twice). Every note day is
  fixed by the record simulation before any note is planned, and the plans use
  those days. `note_count_180` is the number of notes dated on days `−180..−1`. Every `*_burst_14d` and `*_burst_7d`
  feature is the largest number of events whose days lie within 14 (or 7) days
  of each other: the maximum over all windows `[d, d + 14]` (`max_window_count`),
  not a count over the last 14 days. `cross_modal_burst_7d` uses each stream's
  distinct event days (labs, vitals, encounters, and notes including reports).
  Rendering keeps or drops whole patients: a patient is exported only when every
  planned note passed QC, and export refuses a kept patient whose planned note
  days differ from the days the features count.

## 4. Nonlinear & interacting mechanisms (`mechanisms.py`)

Each draw fixes one mechanism over a corpus's 5,200 retained patients and
samples factual `(T, Y)` with corpus standardization constants stored in the
draw JSON.

* **Nonlinear main-effect shapes (`Term.shape`):** Every treatment confounder
  and outcome covariate term draws a nonlinear shape in addition to linear:
  `linear`, `quadratic`, `tanh`, `hinge_pos`, `hinge_neg`, `step`, or `band`
  (with continuous/count/presence features sampling nonlinear shapes heavily,
  while binary indicators stay linear).
* **Pairwise nuisance interactions (`InteractionTerm`):** Draws add 1–3 pairwise
  interactions (`treatment_interactions`, `outcome_interactions`) combining
  confounders, prognostic variables, SES barriers, and presence/burst features
  (including product and positive-hinge conjunctions).
* **Nonlinear & interacting effect modifiers (`modifier_value`):** Beyond
  threshold and scaled modifiers, mechanisms sample `quadratic`, `saturating`,
  `band`, `interact` (presence/SES × clinical product), and `conjunction`
  (binary gate × clinical/presence threshold) modifier forms so heterogeneous
  treatment effects span non-monotone, saturating, and cross-feature surfaces.
* **Robust modifier scaling:** Continuous modifier forms read count and day
  sources (`LOG1P_MODIFIER_SOURCES`) on the `log1p` scale and the log-scaled
  labs and `lab_cadence_ratio` on the `log` scale, winsorize the transformed
  source (and an `interact` form its product) at the corpus 5th and 95th
  percentiles (`MODIFIER_WINSOR_PERCENTILES`), and map the winsorized range onto
  `[0, 1]`; the constants are stored in the draw JSON. A few patients in a heavy
  tail therefore cannot dominate the ITE.
* **Effect-scale cap:** The effect solver searches link-scale effect scales up
  to `MAX_EFFECT_SCALE = 6`, so with modifiers in `[0, 1]` and effect ratios at
  most 1, `|τ| ≤ 12` on the logit scale.
* **Presence and SES roles:** Each presence class forces one class-specific
  column into the nuisance equations. `P1_burst` and `P2_dropout` make it a
  confounder, prognostic-only, or treatment-only (instrument) column with
  probabilities 55/25/20%; `P2_pro_only` and `P3_cross` put it in $T$ always and
  in $Y_0$ in 75% of draws. `E1` and `E2` force two or three SES columns into
  both $T$ and $Y_0$, and one cadence column into $T$ always and $Y_0$ in 70% of
  draws. A forced treatment column that is not also a forced outcome column
  never enters the outcome equation.
* **Regimes:** Benefit, harm, crossover, and null (`τ ≡ 0` with aligned
  confounding giving expected naive ATE bias ≥ 0.04) cycle across shuffled draws.
* **Secondary cells** (reported separately, never pooled with primary):
  `secondary_mnar`, `secondary_latent`, and `secondary_positivity` live directly
  inside `draw_schedule` (no separate supplement step is required). `projection.py`
  includes `ses_barrier_score` in `DOCUMENTED_DERIVED` and evaluates the full
  nonlinear/interacting `draw.outcome_linear_predictor(table)` when computing
  `true_ite_identified`. Its simulated patients come from the corpus's own
  record simulation (`sample_notes_only` for `notes_only`,
  `sample_longitudinal` otherwise, in chunks of 5,000), so documented
  note-cadence features have the corpus distribution.

## 5. Notes, prompts, deterministic QC, and rendering (`scaffold.py`, `prompts.py`, `qc.py`, `render.py`)

The record realism targets in
[`record_realism_targets_2026-12-11.md`](record_realism_targets_2026-12-11.md) (note types
including telephone, portal, nursing, and social work; per-type rates and lengths; narrative,
copied-forward, and imported sections) supersede this section's note counts and lengths.
This section describes the generator's code, which is being rebuilt to those targets.

* `scaffold.build_plan` turns a record into a note plan for both generators,
  one note per note event: primary care notes, the oncology consultation and
  progress notes, nursing intake and social-work notes, emergency notes,
  admission histories and physicals, inpatient progress
  notes, discharge summaries, and the pathology and imaging reports. Lab, ECOG,
  and weight facts follow section 3 (the latest value is `causal`, earlier ones
  `superseded`). Static facts are placed once: age, sex, height, comorbidities,
  neuropathy, medication count, and smoking and alcohol history on the
  consultation; the eight frailty deficits on the nursing intake, else on
  random oncology clinic notes; `insurance_fact` and all three `SES_BINARY` facts
  (`transport_barrier`, `financial_distress`, `outside_fragmented_care`), as
  affirmed or explicitly negated facts, on the social-work note, else the
  nursing intake, else the consultation; a documented weight-loss percentage on
  a random oncology clinic note; each context feature on its report, else the
  consultation. Admission histories and physicals (50%), primary care notes
  (60%), and copy-forward progress notes (30%) restate comorbidity history as
  unchecked carried facts. The plan's random generator picks only styles,
  distractors, carried history, and static-fact placement; every encounter, day,
  and value comes from the record.
* `prompts.py` requests one note at a time with: the note type; the diagnosis
  (or, for notes before the diagnosis day, an instruction not to mention cancer);
  the patient's age and sex; the note's day; unchecked encounter details
  (reason for the visit, presenting complaint and disposition,
  hospital day, and vital signs other than weight); a timeline of the 40 most
  recent earlier notes (day and type or reason, never a value); a style card
  with a per-type length (90–230 words for inpatient progress notes up to
  250–480 for consultations); and the facts. Its rules forbid inventing conditions,
  medication names, stages, grades, subtypes, or biomarker results; writing any
  lab value, performance status, weight, or vital sign that is not listed;
  writing about any deficit or SES topic that is not listed (including
  insurance, financial, transportation, or outside-care details); and
  treatment names, plans, outcomes, derived scores, or calendar dates.
* `qc.py` verifies every checked fact, flags any unlisted lab, ECOG, or weight
  value and any value of the other laboratory tests, scans for forbidden
  content, and runs contradiction checks across all notes: a note without a
  finding's fact must not deny a present comorbidity, deficit, or SES barrier,
  must not affirm an absent comorbidity, and must not name an insurance tier
  other than the patient's (any `INSURANCE_PATTERNS` pattern of another tier).
  `present_patterns` strictly exclude negated phrasing (e.g., `"no financial
  distress"` never triggers an affirmed match).
* `render.py` gives a failing note up to 3 repair requests that list its
  problems, then up to 2 fresh attempts with new seeds, each with its own
  repairs. A patient is kept only when every note passes; `qc_detail.json` and
  `report` give the kept fraction by planned-note count, since longer records
  have more chances to fail.

## 6. Export, zero-cost partial-stream derivation, and sealing (`export.py`, `cli.py`)

```text
INPUT_ROOT/{arm}/manifest.json
INPUT_ROOT/{arm}/{generator}/{corpus}/patients.parquet
INPUT_ROOT/{arm}/{generator}/{corpus}/context.json
INPUT_ROOT/{arm}/{generator}/{corpus}/episodes.json
INPUT_ROOT/{arm}/{generator}/{corpus}/labels/{dgp}.parquet
INPUT_ROOT/{arm}/{generator}/{corpus}/corpus.json
ORACLE/{arm}/{generator}/{corpus}/oracle/{dgp}.parquet
ORACLE/{arm}/{generator}/{corpus}/oracle/{dgp}.json
ORACLE/{arm}/{generator}/{corpus}/oracle/world.parquet
```

* Default input root: `artifacts/heldout_2026-12-09`.
* Sealed test-arm oracle, cache, entropy, and sealed results root:
  `$OCI_HELDOUT_ORACLE_ROOT/heldout_2026-12-09` (marked `SEALED`).
* `python -m heldout_bench.cli generate --arm <arm> --generator all` renders
  `notes_only` and `longitudinal`, then automatically calls
  `derive_partial_stream_corpora()` to export `longitudinal_no_pros` and
  `pros_only` from the rendered `longitudinal` corpora with independent
  generator-coded seeds (`GENERATOR_CODES`: `notes_only=1`, `longitudinal=2`,
  `longitudinal_no_pros=3`, `pros_only=4`).

### Program draws (`program_schema.py`, `program_draws.py`)

A second draw source, `program`, reuses finished corpora (no rendering, no LLM
cost) with mechanisms written as `kind: "record"`, `cell: "primary"` causal
programs (`causal_programs`, the one first-party package `heldout_bench` may
import).

* `python -m heldout_bench.cli schema [--generator G] [--json|--markdown]` lists
  the columns such a program may read: per generator, the values every
  patient's record documents (clinical facts, labs, comorbidities and deficits,
  documented SES items and `ses_barrier_score`, deterministic derived values,
  note cadence, and for the stream generators the longitudinal, presence, and
  PRO summaries; `pros_only` has only the PRO summaries), plus each context's
  disease features as `{context}.{feature}` for the generators with notes.
  Latent factors, partially documented history, and documentation flags are
  never listed. Strings are encoded (insurance tier 0/1/2, ordered disease
  categories as level codes, two-level categories as 0/1, other categories as
  level codes read with `col(name, level)`).
* `python -m heldout_bench.cli add-draws --arm ARM --specs DIR --prefix PREFIX
  [--draws-per-spec K] [--generators LIST] [--input-root R] [--oracle-root O]
  [--plugins DIR]` adds `K` draws (default 2) named
  `{PREFIX}{program_sha256[:12]}_d{k:02d}` to every finished corpus whose
  generator and context document a spec's `requires`. Each draw runs
  `causal_programs.simulate_on_records` over all of the corpus's patients with
  only the documented columns observed, writes context-row labels, appends
  context cohorts (the corpus's query rows; disjoint pool blocks per context
  size, each with both arms) to `episodes.json` with `"draw_source": "program"`,
  keeping a cohort only when each arm of its context has at least two patients
  and both outcome values (a draw with no usable cohort is counted as
  degenerate and not written), and writes the oracle (`true_ite_identified` equals `true_ite`; every row in
  overlap) and metadata (`mechanism` and `draw_source` `"program"`, `cell`,
  `program_sha256`, the spec's `meta.tag`; never the spec) under the arm's
  oracle directory, the sealed root for test arms. Seeds combine the arm's
  entropy (the sealed test entropy for test arms), the generator, the corpus,
  the prefix, the program hash, and the draw index (`program_labels`,
  `program_context` purposes). Existing draws are skipped, so reruns are no-ops,
  and the arm manifest is rewritten when an input file changed. Specs that fail
  validation against the documented columns, non-primary record specs, test arms
  without the sealed root, and arms without rendered corpora are refused; output
  is counts and hashes only.

## 7. Metrics & pre-registration

Scoring uses `oci/evaluation/cate_metrics.py` via `python -m oci.evaluation.sealed`
(equal cohort weights, two-stage cluster bootstrap over patient world then draw:
a `longitudinal` corpus and the `longitudinal_no_pros` and `pros_only` corpora
derived from it, which name it in `corpus.json` `derived_from`, form one cluster).
Single-run sealed protocol, primary endpoints (`P1`, `P2`, `P4`), mechanism-family
subgroups, generator slices, SES-barrier equity strata (`equity_ses_low`,
`equity_ses_high`), and post-unseal ceilings are fixed in
[`docs/design_notes/pfn_sealed_preregistration_2026-12-09.md`](pfn_sealed_preregistration_2026-12-09.md).
