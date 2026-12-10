# Held-out benchmark specification (`heldout_2026-12-09`)

Status: **draft for review (2026-12-09)**. Nothing in the test arms is generated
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

1. **`notes_only`** (rendered with Claude Haiku 5.5): dated clinical notes only
   (`notes`, `clinical_text`); structured streams are empty lists. Notes include
   explicit SES/access documentation and visit-cadence/burstiness variation
   governed by a `Burden → Density/Burst ← Access` collider plus independent
   MCAR variation.
2. **`longitudinal`** (rendered with Claude Haiku 5.5): all five streams
   (`notes`, `labs`, `encounters`, `vitals`, `pros`) from a latent physiological
   and healthcare-access simulation; every number written in a note equals the
   stream value on that day. Includes daily inpatient `CBC_DIFF`/`BMP`/`vitals`
   bursts and informative/MCAR PRO completion and dropout (including 0-PRO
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
| `E1` | `notes_only`, `longitudinal`, `longitudinal_no_pros` | **SES-confounded note/access collider (clinical modifier):** Explicit note-documented SES barriers (`insurance_tier`, `transport_barrier`, `financial_distress`, `outside_fragmented_care`, `ses_barrier_score`) confound $T$ and $Y_0$ with nonlinear shapes and interactions with clinical burden/labs, while the true modifier is purely clinical (CrCl / frailty / LDH / albumin) — testing whether models adjust for SES confounding without hallucinating spurious SES-driven CATE disparities or collider bias from visit density. |
| `E2` | `notes_only`, `longitudinal`, `longitudinal_no_pros` | **SES × clinical heterogeneous treatment effect:** Explicit SES/access barriers interact nonlinearly or via conjunction with clinical disease burden / renal function / frailty to modify $\tau(x)$ (e.g., adherence/toxicity-monitoring sensitivity under high transport or financial barriers), testing true detection of SES-clinical effect modification. |
| `P1_burst` | `longitudinal`, `longitudinal_no_pros` | **Acute lab/vital burstiness (daily inpatient & ED surges):** Causal nuisance and/or CATE mechanisms driven nonlinearly (hinge, step, band, quadratic, or interaction with clinical state) by `lab_burst_14d`, `lab_cadence_ratio`, and `ed_visits_90` (from daily inpatient `CBC_DIFF`/`BMP`/`vitals` runs and Hawkes ED surges) vs. unconfounded MCAR spacing. |
| `P2_dropout` | `longitudinal` | **Informative vs. MCAR PRO dropout & sparsity:** Causal nuisance and/or CATE mechanisms involving `pro_dropoff_60d`, `pro_completion_rate`, `has_pro_stream`, `pro_count_180`, `pro_recency_days`, and `pro_burst_14d` interacting with symptom severity (`pro_fatigue`) and SES barriers. |
| `P2_pro_only` | `pros_only` | **Strictly PRO-stream-identifiable mechanisms:** Uses **only** `PRO_ONLY_FEATURES` (`pro_fatigue`, `pro_pain_mean`, `pro_dyspnea_mean`, `pro_appetite_mean`, `pro_fatigue_slope`, `pro_dropoff_60d`, `pro_burst_14d`, `has_pro_stream`, `pro_count_180`, `pro_recency_days` — never `pro_completion_rate` or unobserved outpatient denominators) with nonlinear/interacting nuisance and modifier equations, including 0-PRO patients. |
| `P3_cross` | `notes_only`, `longitudinal`, `longitudinal_no_pros` | **Cross-modal cadence / temporal clustering:** On `longitudinal` and `longitudinal_no_pros`, driven by `cross_modal_burst_7d` (computed strictly over `{labs, vitals, encounters, notes}`, excluding PROs so `P3_cross` stays invariant across `longitudinal` and `longitudinal_no_pros`), `note_burst_14d`, and `note_count_180` interacting with clinical state. On `notes_only`, driven by `note_count_180`, `note_burst_14d`, and `ses_barrier_score` under the `Burden → Density/Burst ← Access` collider. |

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
imports only the standard library, `numpy`, `scipy`, `pandas`, `pyarrow`, and
`scikit-learn` (never `oci` or `synthetic_data`; verified by bidirectional
import-boundary tests). All notes are rendered by **Claude Haiku 5.5**
(`claude-haiku-5-5`) via Databricks Unity AI Gateway (`--writer databricks`),
guarded by `writer_guard.py` and cached by canonical request SHA-256.

## 3. World model, SES/access latent, and streams (`world.py`, `streams.py`)

Each corpus simulates patients in blocks of `1,100` (`registry.BLOCK_SIZE`) until
`5,200` pass QC (200 fixed query + 5,000 context pool; context sizes
`100, 200, 400, 800, 2000, 5000`).

### Four latent factors (`world.py`)

Every patient draws four `N(0, 1)` latent variables:

* Frailty `F` (`latent_frailty`)
* Disease burden `B` (`latent_burden`, `corr(F, B) = 0.30`)
* Renal reserve `R` (`latent_renal`)
* Healthcare access / socioeconomic advantage `A` (`latent_access`, mild
  correlation with `F` and `B`: higher `A` = better access, lower barriers)

### Explicit note-documented SES & access variables (`world.py`)

Written for **every** patient on consultation or nursing/social-work notes (as
present or explicitly absent, verified by deterministic QC):

* **`insurance_tier`** (categorical ordered 0–2): `"commercial"` (0, private
  insurance), `"medicare"` (1, standard public coverage), or
  `"medicaid_uninsured"` (2, Medicaid / uninsured / charity care; driven by
  `-A` and age).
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

### `Burden → Density/Burst ← Access` collider & MCAR cadence

* **Notes-only (`_visit_days_collider`):** Clinic visit count (`1..7` visits over
  days `−180..−1`, final visit `−10..−1`) and burst clustering in the last 14
  days (`note_burst_14d`) increase with disease burden `B` **and** with better
  access `A` (while fragmented care / transport barriers thin earlier visits),
  plus an independent random MCAR cadence factor so density is neither a pure
  deterministic proxy for `B` nor purely noise.
* **SES-coupled MNAR documentation:** Partially documented history (`pack_years`,
  `drinks_per_week`, `weight_loss_pct`) depends on both the true clinical value
  and `A` (higher access raises routine history capture).
* **Longitudinal streams (`streams.py`):**
  * **Outpatient visits:** Inhomogeneous Poisson process modulated by burden `B`,
    access `A`, and independent MCAR rate variation.
  * **Daily inpatient bursts:** ED visits follow a burden-driven self-exciting
    Hawkes process; admissions lasting `3–7` days emit **daily** `CBC_DIFF`,
    `BMP`, and `vitals` (plus admission/discharge encounters), generating
    authentic high-density bursts (`lab_burst_14d`, `lab_cadence_ratio`,
    `cross_modal_burst_7d`).
  * **Informative & MCAR PRO dropout:** Outpatient PRO-CTCAE capture plus
    biweekly portal check-ins depend on burden `B`, frailty `F`, access `A`,
    and independent MCAR dropout — intentionally leaving a subset of patients
    with **zero PROs** (`has_pro_stream = 0`), others with recent drop-off
    (`pro_dropoff_60d`), and others with dense symptom bursts (`pro_burst_14d`).
  * **Observed presence & PRO-only summaries:**
    * `PRESENCE_FEATURES`: `lab_burst_14d`, `lab_cadence_ratio`,
      `pro_dropoff_60d`, `pro_completion_rate`, `has_pro_stream`,
      `cross_modal_burst_7d` (over `{labs, vitals, encounters, notes}` only),
      `note_burst_14d`, `note_count_180`.
    * `PRO_ONLY_FEATURES`: `pro_fatigue`, `pro_pain_mean`, `pro_dyspnea_mean`,
      `pro_appetite_mean`, `pro_fatigue_slope`, `pro_dropoff_60d`,
      `pro_burst_14d`, `has_pro_stream`, `pro_count_180`, `pro_recency_days`.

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
* **Regimes:** Benefit, harm, crossover, and null (`τ ≡ 0` with aligned
  confounding giving expected naive ATE bias ≥ 0.04) cycle across shuffled draws.
* **Secondary cells** (reported separately, never pooled with primary):
  `secondary_mnar`, `secondary_latent`, and `secondary_positivity` live directly
  inside `draw_schedule` (no separate supplement step is required). `projection.py`
  includes `ses_barrier_score` in `DOCUMENTED_DERIVED` and evaluates the full
  nonlinear/interacting `draw.outcome_linear_predictor(table)` when computing
  `true_ite_identified`.

## 5. Notes, prompts, and deterministic QC (`scaffold.py`, `prompts.py`, `qc.py`)

* `scaffold.py` places `insurance_fact` and all three `SES_BINARY` facts
  (`transport_barrier`, `financial_distress`, `outside_fragmented_care`) as
  affirmed or explicitly negated facts on consultation or nursing/social-work
  notes.
* `prompts.py` forbids hallucinating insurance, financial, transportation, or
  outside-care details on notes that do not list them, alongside all clinical
  and forbidden-content guardrails (no treatment names, plans, outcomes, derived
  scores, or calendar dates).
* `qc.py` verifies every SES fact (present or negated) and runs contradiction
  checks across all notes so a note without an SES fact cannot deny a present
  barrier. `present_patterns` strictly exclude negated phrasing (e.g., `"no
  financial distress"` never triggers an affirmed match).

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

## 7. Metrics & pre-registration

Scoring uses `oci/evaluation/cate_metrics.py` via `python -m oci.evaluation.sealed`
(equal cohort weights, two-stage cluster bootstrap over corpus then draw).
Single-run sealed protocol, primary endpoints (`P1`, `P2`, `P4`), mechanism-family
subgroups, generator slices, SES-barrier equity strata (`equity_ses_low`,
`equity_ses_high`), and post-unseal ceilings are fixed in
[`docs/design_notes/pfn_sealed_preregistration_2026-12-09.md`](pfn_sealed_preregistration_2026-12-09.md).
