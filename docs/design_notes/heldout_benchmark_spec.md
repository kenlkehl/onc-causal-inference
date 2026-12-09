# Held-out benchmark specification (heldout_bench v1)

Status: **draft for review**. Nothing in the test arms is generated until this
document is approved and frozen (`python -m heldout_bench.cli freeze` records
its SHA-256, the code-tree hash, and the commit in `heldout_bench/FREEZE.json`;
test-arm generation refuses to run when those hashes do not match).

## 1. Purpose and scope

`heldout_bench` generates synthetic oncology cohorts for evaluating in-context
causal foundation models (the tabular `SparseTabularCausalPFN` and the Stage-3
multimodal models in `oci/longitudinal/option_b.py`) against classical
baselines. It produces three arms per generator:

| Arm | Use | Corpora | Draws per corpus | Who sees results |
|---|---|---:|---:|---|
| `validation` | tuning, checkpoint selection, baseline settings | 8 | 12 | everyone |
| `test_iid` | sealed test, same contexts and mechanism classes as validation | 12 | 16 | nobody until `unseal` |
| `test_shift` | sealed test, new contexts and new mechanism classes | 12 | 16 | nobody until `unseal` |

A `pilot` arm (one context, two small corpora) measures writer throughput and
QC pass rates; it is never scored.

Two generators produce each arm:

* **`notes_only`**: dated clinical notes only (`notes`, `clinical_text`); the
  structured streams are empty lists.
* **`longitudinal`**: the five streams `notes`, `labs`, `encounters`, `vitals`,
  `pros` from a latent physiological simulation; every number written in a
  note equals the stream value on that day.

Both emit the exact Suite 2 row schema (`oci/longitudinal/events.py`), so every
existing model path reads them unchanged.

## 2. Independence from the training priors

The benchmark is built so that its mechanisms, contexts, code, and note writer
differ from everything the models were trained or tuned on. It cannot be
*proven* out of distribution; the table below states, for each mechanism class,
the nearest training-prior family and how the class differs.

| Class | Mechanism | Nearest training family | Difference |
|---|---|---|---|
| V1 | Derived index: Cockcroft–Gault creatinine clearance from age, weight, sex, and serum creatinine; only the components are written | `universal_nonparametric` (MARS hinge products), `causal_scm` (MLP surfaces) | A specific ratio-product of four raw-unit components with a clinical threshold on the derived value; the derived value never appears in text |
| V2 | Guideline bands with a rare top level (platelets ≥100 / 50–99 / <50 k/µL; bilirubin ≤1.5 / 1.5–3 / >3 × ULN; ECOG 0–1 / 2 / 3–4) | `tree_subgroup` (discontinuous cutoffs) | Fixed clinical cut points with a 2–6% top band whose effect differs in sign or size |
| V3 | Latest pre-index value is causal (albumin, hemoglobin, or ECOG); 0–2 earlier values of the same measurement are written in earlier notes | Stream B `lab.*.last`, `latest_ecog` | Notes-only: the ordering must be read from relative-day note headers; earlier values vary enough that many straddle the threshold (not guaranteed in every draw) |
| V4 | Frailty index: count of eight documented deficits (falls, weight loss, ADL help, polypharmacy, cognitive impairment, incontinence, slow gait, limited support), each written as present or explicitly absent | none (no deficit-count index in any prior) | A count over negated and affirmed findings spread across note types |
| V5 | Hazard-horizon risk: `r_a(x) = 1 − exp(−Λ0 · exp(η_a(x)))`; a log-LDH-ratio modifier acts on the log hazard | priors use logistic or additive-RD links | Complementary log-log link with effects on the hazard-ratio scale |
| L1 | Slope (per 30 days) of the creatinine clearance computed at each observed creatinine of the last 180 days, with the weight measured the same day | Stream B `creatinine_slope` | Slope of a derived index (creatinine, weight, age, sex), not of raw creatinine |
| L2 | Latest albumin × ED visits in the last 90 days (self-exciting ED process) | Stream B `latest_ecog`, `recent_ed_visits` | Product of a lab recency value with a Hawkes-process count |
| L3 | Cross-modal reserve index: z(latest hemoglobin) − z(latest PRO fatigue severity) + z(percent weight change over the last 180 days) | none | Combines lab, PRO, and vital streams |
| S1 (shift) | Eligibility conjunction: benefit only when 2–4 criteria all hold (CrCl ≥ 60, ECOG ≤ 1, no hearing loss, no grade ≥2 neuropathy, ANC ≥ 1.5) | `tree_subgroup` (depth 2–4 conjunctions over columns) | Criteria over derived and negated text findings |
| S2 (shift) | Calvert dose cap: effect scales with `min(CrCl, 125) + 25` | none | Saturating piecewise dose function of a derived index |
| S3 (shift) | Rare-stratum crossover: the effect reverses in a 4–8% stratum defined by a context biomarker | `interacting_clinical` (epistatic crossover) | Crossover confined to a rare stratum defined by one written biomarker |
| L4 (shift) | Change point: log mean observed LDH over days −60 to −1 minus log mean over days −180 to −61 (0 when a window has no LDH) | none | Requires detecting a level shift in a series |
| L5 (shift) | Nadir and variability: lowest observed platelet count over days −180 to −1, or the coefficient of variation of the observed neutrophil counts over the same window | none | Extremes and dispersion rather than level or slope |
| L6 (shift) | Time since the last inpatient encounter (recorded on its discharge day): `exp(−days / 60)`, 0 without one | none | Recency of a coded encounter |

The longitudinal classes are defined on the *observed* streams (and V-class
inputs on the latest observed values), so every primary-cell input is a
function of what the record shows.

**Contexts.** Treatment comparisons absent from the Nemotron design bank and
from the S0–S12 benchmark contexts:

| Arm | Context | Comparison (never written in notes) |
|---|---|---|
| validation, test_iid | Head and neck SCC, locally advanced | concurrent cisplatin-RT vs cetuximab-RT |
| validation, test_iid | DLBCL, older adults | R-CHOP vs R-mini-CHOP |
| validation, test_iid | Pleural mesothelioma | nivolumab-ipilimumab vs platinum-pemetrexed |
| validation, test_iid | AML, age ≥ 65 | intensive 7+3 vs venetoclax-azacitidine |
| test_shift only | Anal SCC | chemoradiation with mitomycin-5FU vs cisplatin-5FU |
| test_shift only | Soft-tissue sarcoma | doxorubicin vs doxorubicin-ifosfamide |
| test_shift only | Neuroendocrine tumors | capecitabine-temozolomide vs PRRT |
| test_shift only | Hodgkin lymphoma, advanced | ABVD vs BV-AVD |
| pilot only | CLL | (never scored) |

**Code.** `heldout_bench/` is a top-level package outside the wheel. Its
generation modules import only the standard library, numpy, scipy, pandas,
pyarrow, and scikit-learn; never `oci` or `synthetic_data`. It has its own
HTTP clients (`transport.py`, standard library only): one for OpenAI-compatible
servers and one for Claude endpoints of the Databricks Unity AI Gateway. The stream schema constants are
copied from `oci/longitudinal/events.py`, and a test checks that the copies
still match. Import-boundary tests run both ways.

**Writer.** All notes in all arms are written by **Claude Haiku 5.5**
(`claude-haiku-5-5`) through a Databricks Unity AI Gateway endpoint
(`--writer databricks`; Anthropic Messages API at
`{workspace}/ai-gateway/anthropic/v1/messages`, bearer tokens from the
Databricks CLI login). Claude is a model family used nowhere in the training
corpora, priors, or tuning cohorts. `writer_guard.py` checks the writer before
any request: IDs matching `nemotron|gemma|gpt[-_]?oss|qwen|qwq` are refused;
`claude` and `inkling` are allowed; `llama|mistral|glm` are allowed only as
declared fallbacks; any other family is refused. An OpenAI-compatible server
must list the requested model in `/v1/models`. The gateway's model list is
empty, so one probe request reports the model behind the endpoint; the
endpoint name and that model ID are both checked, and every later response
must report the same model ID. The endpoint name, the served model ID, the
transport, and the effort are recorded in each corpus summary and arm
manifest. The data are synthetic, so no patient information reaches the
gateway.

## 3. World model (raw units)

Each corpus belongs to one context. Patients are simulated in blocks of 1,100
(`registry.BLOCK_SIZE`), block after block until 5,200 pass QC (at most 8
blocks; usually 5, about 5,500 patients). Covariates come from
three latent factors per patient: frailty `F`, disease burden `B` (correlation
0.3 with `F`), and renal reserve `R`, each `N(0, 1)`, plus context-specific
draws (`world.py`). Every value is rounded to its written precision when it is
sampled, so mechanisms are functions of exactly what the notes can state.

* **Demographics.** Age (context-specific truncated normal; AML ≥ 65), sex,
  height (sex-specific), weight from a BMI that falls with `B` and `F`.
* **Labs.** Eight core labs with their written precision: serum creatinine
  (age, sex, `R`; 2 decimals), albumin (`F`, `B`; 1), hemoglobin (1),
  platelets (0), absolute neutrophil count (1), LDH (`B`; 0), total bilirubin
  (1; upper limit of normal 1.2 mg/dL), ALT (0). Notes-only patients have 3–6
  clinic visits on days −120 to −1 (the last on days −10 to −1); each lab has
  1–3 dated measurements on visit days, the latest on the last or second-to-last
  visit. AML raises thrombocytopenia and neutropenia.
* **Performance status.** 1–3 dated ECOG assessments; earlier ones are better
  by about a third of a point per visit.
* **Comorbidities**, always written as present or explicitly absent: diabetes,
  heart failure, COPD (pack-years), chronic kidney disease (creatinine
  clearance below 60), prior myocardial infarction, hearing loss (age),
  peripheral neuropathy (grade 0–3), and the daily medication count.
* **Frailty deficits**, always written as present or explicitly absent: falls,
  help with activities of daily living, cognitive impairment, incontinence,
  slow gait, limited social support (each `logit⁻¹(a_k + 1.2 F)`), weight loss
  above 5% in six months, and polypharmacy (five or more medications).
* **Partially documented history** (written with a probability that depends on
  the value; `doc_*` oracle flags): pack-years (95% written at ≥ 20, else 45%),
  alcoholic drinks per week (90% at ≥ 14, else 40%), and percent weight loss
  over six months (90% at ≥ 10%, else 35%).
* **Context features.** HNSCC: primary site, p16, T and N stage. DLBCL: Ann
  Arbor stage, extranodal sites, bulky disease, cell of origin, MYC
  rearrangement. Mesothelioma: histology, stage, asbestos exposure, effusion.
  AML: ELN 2022 risk, TP53, secondary AML, marrow blasts. Anal SCC: T and N
  stage, HIV. Sarcoma: subtype, FNCLCC grade, tumor size. NET: primary site,
  WHO grade, Ki-67, somatostatin receptor imaging. Hodgkin: stage, B symptoms,
  bulky disease, marrow involvement. CLL (pilot): IGHV, del(17p), Rai stage.
  Ordered features shift toward later levels with `B`.

Derived quantities (creatinine clearance by Cockcroft–Gault from the written
age, weight, sex, and creatinine; frailty count and index; the Calvert term
`min(CrCl, 125) + 25`; platelet, bilirubin, and ECOG bands; log LDH ratio to
250 U/L) exist only in the oracle. Their names never appear in notes.

**Longitudinal generator** (`streams.py`). Static traits as above; over days
−365 to 0 a daily latent state evolves: Gompertz tumor burden with a change
point in 35% of patients (growth ×3–6 and an LDH step), creatinine drift with
acute kidney injury episodes, marrow (hemoglobin, platelets, neutrophils),
cachexia (the documented six-month weight loss, applied linearly from day −180;
albumin), and Ornstein–Uhlenbeck inflammation. Outpatient visits follow an
inhomogeneous Poisson process intensifying toward index (with a visit on days
−10 to −1, one on days −180 to −61, and at least three in the last 180 days);
ED visits follow a self-exciting process; about a third of ED visits lead to an
admission whose inpatient encounter is recorded on its discharge day.
Outpatient visits draw CBC_DIFF (90%), CMP (70%) or BMP, an LDH panel (60%),
vitals, and a PRO-CTCAE form (65%); the last visit draws all of them. ED visits
draw CBC_DIFF, BMP, and vitals. Values come from the latent state plus noise,
rounded to their precision; canonical components use the Suite 2 units, and LDH
is a separate `LDH` panel (U/L). Encounters carry setting, ICD-10-CM (the
cancer, comorbidities, or an ED reason), and CPT codes. The covariate table
uses the latest observed value of every lab, the weight of the latest vitals,
and the ECOG of the last note.

## 4. Mechanisms (one per draw; `mechanisms.py`)

A **draw** fixes one mechanism over a corpus's 1,000 retained patients and
samples treatment and outcome for every one of them. Standardization constants
come from the corpus and are stored with the draw.

* **Terms.** Candidate variables are those written for every patient (core
  numeric and binary variables and the context features; skewed labs and
  context measurements on the log scale, ordered categories by level index).
  A random 3–5 are confounders and a further 2–4 prognostic variables.
* **Treatment.** `logit e(x) = α + Σ β_k z_k` over the confounders,
  `|β_k| ~ U(0.4, 0.9)` with random signs; `α` is root-found so the mean
  treatment rate is `U(0.35, 0.65)`; `e` is clipped to `[0.03, 0.97]`.
* **Control risk.** `link μ0(x) = b + Σ γ_j z_j` over confounders and
  prognostic variables, `|γ_j| ~ U(0.3, 0.8)`; `b` is root-found so the mean
  control risk is `U(0.20, 0.45)`. The link is logit, except V5, which uses the
  hazard-horizon link `μ = 1 − exp(−exp(η))` (complementary log-log).
* **Effect.** On the link scale, `τ(x) = δ0 + δ1 g(x)`, with `δ0 = ρ δ1`:
  * *benefit*: `δ1 < 0`, `ρ ~ U(0.2, 1.0)` (benefit everywhere, more where
    `g` is high);
  * *harm*: `δ1 > 0`, `ρ ~ U(0, 0.6)`;
  * *crossover*: `δ1 > 0`, `δ0 = −φ δ1` with `φ ~ U(0.2, 0.8)` (benefit where
    `g = 0`, harm where `g = 1`);
  * *null*: `τ ≡ 0`, with confounding strong enough that the naive arm-mean
    difference has expected absolute bias ≥ 0.04 (outcome signs of the
    confounders are aligned with their treatment signs and both are scaled
    by 1.2 until it does).

  `|δ1|` is root-found so the standard deviation of the risk-difference ITE
  over the corpus is `U(0.04, 0.12)` (the largest achievable value when the
  target cannot be reached; recorded). While `|ATE| > 0.15`, `ρ` shrinks (or
  `φ` moves toward balance) and `δ1` is re-solved.
* **Modifier forms.** *Threshold*: `g = 1` at or beyond a cut on the observed
  values chosen for a *rare* (`U(0.05, 0.12)`) or *common* (`U(0.25, 0.50)`)
  prevalence, using the observed value nearest the target (discrete variables
  get the nearest achievable prevalence; the achieved prevalence is recorded).
  *Scaled*: `g = (x − q05) / (q95 − q05)` over the corpus (reversed for
  "lower is worse" inputs). Class forms: V1 threshold (CrCl below the cut);
  V2 bands (`g = 1` in the middle band and `1 + U(1, 2)` or `−U(0.5, 1.5)` in
  the top band of the platelet, bilirubin, or ECOG bands, choosing a band
  variable whose top band holds 0.5–12% of patients); V3 threshold (albumin or
  hemoglobin below, ECOG at or above); V4 scaled frailty count; V5 scaled log
  LDH ratio; L1 scaled (falling CrCl high); L2 scaled `(4.5 − albumin) ×` ED
  visits in the last 90 days; L3 scaled index; L4 threshold (jump above);
  L5 scaled (low nadir or high variation high); L6 scaled; S1 eligibility
  indicator (the 2–4-criterion subset whose eligible share is nearest
  `U(0.30, 0.70)`); S2 scaled Calvert term; S3 rare-stratum indicator, whose
  regimes become *crossover* (benefit outside, harm inside) or its reverse, so
  the effect reverses in the stratum.
* **Outcome.** `Y ~ Bernoulli(μ_T(x))`; the oracle stores `true_y0 = μ0(x)`,
  `true_y1 = μ1(x)`, `true_ite = μ1 − μ0` (risk difference), `true_prop`,
  `true_ite_identified`, `true_in_overlap`, and the factual `T, Y` of every
  patient.

**Primary cells.** Every variable the mechanism uses is written for every
patient (QC verifies it, §6), and propensity lies in `[0.03, 0.97]`; the
identified ITE equals the true ITE.

**Secondary cells** (reported separately, never pooled with primary):

* *MNAR documentation*: the modifier is a threshold on one partially
  documented variable (pack-years, drinks per week, or six-month weight-loss
  percent; longitudinal: pack-years or drinks per week, since weight change is
  visible in the vitals);
* *latent frailty*: the modifier is `F` itself (scaled); only its proxies
  (deficits, ECOG, albumin, age, and others) are written;
* *structural positivity*: a V-class mechanism whose treatment is
  deterministic (all treated or all untreated) in one stratum holding 2–15% of
  patients (ECOG ≥ 3, CrCl < 30, the top bilirubin or platelet band, or else
  the oldest 6%); `true_in_overlap` is false there.

For the MNAR and latent cells, `true_ite_identified = E[ITE | documented
information]` (`projection.py`): a histogram gradient-boosted regression of
the draw's ITE on the documented representation (written values, with
partially documented ones missing when unwritten, plus their written flags;
the documented derived quantities; the draw's outcome linear predictor; and,
for MNAR cells, the modifier where it is computable from written values),
fitted on 200,000 simulated patients of the same context world and generator
(static worlds for notes-only corpora; for longitudinal corpora, worlds whose
latest values come from their simulated trajectories, as in the corpus) and
never on the rendered patients. On other cells the identified ITE is the true
ITE; on primary cells the projection reproduces it (tested).

Scoring keeps the cells apart: primary endpoints and the main tables use
primary cells only, and each secondary cell is reported on its own, under the
true ITE and under the estimand that cell exists for (the identified ITE for
the MNAR and latent cells; the true ITE on the query rows inside and outside
overlap for the positivity cell).

**Draw schedule per corpus** (balanced; the order is shuffled with the corpus
seed, and the draw IDs `d00`, `d01`, … follow the shuffled order):

| Arm | notes_only | longitudinal |
|---|---|---|
| validation (12) | V1–V5: 10 primary + 2 secondary | 6 V + 6 L1–L3 |
| test_iid (16) | 9 V primary + 3 V secondary + 4 S1–S3 | 5 V + 1 V secondary (MNAR) + 6 L1–L3 + 4 of S1/L4–L6 |
| test_shift (16) | 6 V primary + 2 V secondary + 8 S1–S3 | 4 V + 4 L1–L3 + 8 S/L4–L6 |

Regimes cycle benefit, harm, crossover, null over the shuffled draws from a
random offset, so a quarter of draws are null.

**Validation supplement draws.** After its 12 scheduled draws, each validation
corpus has one more, `d12`: a V-class structural-positivity draw on notes-only
corpora and a V-class MNAR draw on longitudinal corpora, so that both cells'
scoring (and the longitudinal projection) runs on validation before any test
arm exists. A supplement draw takes the next draw index (its mechanism, label,
projection, and context-draw seeds use that index) and is fitted to the
corpus's saved patient table, so it needs no rendering and leaves the
scheduled draws byte-identical. Supplement regimes cycle benefit, harm,
crossover, null over each generator's corpora in corpus order. Test arms have
no supplement draws.

## 5. Notes

**Scaffold** (`scaffold.py`; longitudinal: `streams.build_longitudinal_plan`).
Each patient becomes a `NotePlan` of dated notes holding typed `Fact`s.
Notes-only: one note per clinic visit (a consultation on the first, progress
notes after it, one middle visit possibly a nursing and social-work
assessment), plus a pathology report and an imaging report dated before the
first visit when the context has features of that kind. Longitudinal: notes on
the first outpatient visit within days −150 to −1 (consultation), up to three
later outpatient visits, and the last visit, plus the same reports. Facts:

* `causal`: the current value of every core variable (§3), placed so the
  latest value of each lab and of ECOG is in the most recent note reporting it
  (longitudinal notes state the labs drawn that day, so the latest structured
  value may be in the stream only);
* `superseded`: earlier lab and ECOG values in earlier notes;
* `negation`: explicit absence of each absent comorbidity, deficit, or binary
  disease feature;
* `distractor` and `carried`: unrelated history and normal findings, and
  restated history in copy-forward notes (never checked; never labs or ECOG).
  Distractors avoid the checked topics (living situation and social support,
  mobility, falls, memory, continence, weight, help with daily activities), so
  they cannot be read as a statement about a frailty deficit.

Style cards vary abbreviation density (minimal, moderate, heavy), format
(headings, narrative, bullets), length (120–420 words), and copy-forward.
Each note's text is a relative-day header that this package writes (for
example `[Day -42] Oncology clinic progress note`) followed by the writer's
body; notes are in chronological order and joined by `\n\n<new_note>\n\n` into
`clinical_text`.

**Prompts** (`prompts.py`) ask for one note body at a time from the fact list
and style card. They never mention treatment, plans, arms, outcomes, the
comparison's drug or brand names, or derived-index names, and a test checks
every prompt against the QC forbidden patterns. The fixed system prompt states
the rules in generic words:

* write only the note body, as plain EHR text without Markdown, finished and
  without placeholders;
* include every listed fact, keep its numbers and units, and state listed
  absences as absent;
* say nothing about weight change, falls, memory or thinking, continence,
  walking, help with daily activities, or living situation and social support
  unless the note lists it;
* write a laboratory value or performance status score only where the note's
  facts list it;
* mention no cancer treatment, planned therapy, research study, or expected
  course;
* attach no risk or outcome meaning to a finding, and name tests by what they
  measure (a pathology or imaging report's clinical history gives only the
  diagnosis);
* calculate no derived scores, and write no calendar dates.

**Rendering** (`render.py`) is single-stage. A note failing QC gets up to
three repair prompts listing its problems; a patient with a note that still
fails is dropped and rendering of that patient stops. Dropping happens before
any treatment or outcome exists. Requests are cached by the SHA-256 of their
canonical JSON, so reruns are byte-identical and interrupted runs resume.

**Sampling.** Claude 5.5 models reject `temperature` and `top_p` and take no
seed, so requests use the provider's default sampling with effort `low` and at
most 4,000 output tokens (the cap covers any thinking as well as the note; a
response stopped by the cap counts as truncated). Each note and attempt still
has a request seed derived from the patient's render seed; it is part of the
cache key, not the request body. Reproducibility therefore rests on the
request cache: a rerun from the cache is byte-identical, while a rerun without
it would draw new notes. (An OpenAI-compatible writer is sent temperature 0.8,
top-p 0.95, the seed, and at most 900 output tokens.)

## 6. Quality control (`qc.py`, deterministic)

* Numeric facts: a number within 60 characters of a synonym of the variable
  equal to the value at its written precision (platelets and neutrophils may
  also be written per µL). For labs and ECOG every number written directly
  after a synonym must equal the value, so a note cannot state a second value,
  and a note may not write a lab or ECOG value it has no fact for.
* Categorical facts: a level pattern of the context feature.
* Affirmed findings: a synonym with no negation cue earlier in its list item.
* Negations: a synonym preceded by a negation cue in its sentence with no
  affirming word (reports, has, but, …) in between, or followed by `: negative`,
  `none`, `absent`, or `denied`; or a listed absence pattern.
* Contradictions: a note that does not carry a present finding's fact (a
  comorbidity, a frailty deficit, or a binary context feature) must not deny
  it, judged by the negation check above (for example a review of systems
  denying weight loss for a patient whose weight-loss deficit is present).
  Unnegated mentions of absent findings are not checked; they are mostly
  return precautions and counselling. The repair prompt for a contradiction
  states that the patient has the finding and asks for every statement that
  denies or contradicts it to be removed. Living with a named family member,
  or good, strong, or adequate support, counts as the absence of limited social
  support.
* Latest-value ordering: every note carrying a superseded value is dated
  before the note carrying the latest value.
* Forbidden content: derived-index names (creatinine clearance, CrCl, GFR,
  Cockcroft, MDRD, CKD-EPI, frailty index or score, Calvert, AUC,
  eligibility), outcome words (died, death, mortality, survival, response,
  remission, prognosis, relapse), plan language (will receive, plan to
  start, randomized, treatment arm, study arm, clinical trial, regimen, cycle
  numbers), and the context's drug and brand names.

Thresholds: every retained patient passes every check of every note (forbidden
content = 0); patient drops ≤ 10% per corpus (dropped patients are replaced
by the next block of the same seed stream, within the 8-block limit). Corpus
summaries record the first-attempt fact pass rate,
repairs (with their reasons), drops, and truncations; test arms report counts
only.

## 7. Cohorts and splits

Per corpus, a seeded subset of 5,200 QC-passing patients is split by a seeded
permutation into 200 fixed **query** patients and a 5,000-patient **context
pool**. For each draw, a fresh permutation `π` of the pool gives the contexts
`N = 100: π[0:100]`, `N = 200: π[100:300]`, `N = 400: π[300:700]`,
`N = 800: π[700:1500]`, `N = 2,000: π[1500:3500]`, and `N = 5,000`: the whole
pool (redrawn until every context has both treatment arms). The five smaller
contexts are disjoint. A cohort is (corpus, draw, N); each arm and generator
therefore has `corpora × draws × 6` cohorts, and the corpus is the bootstrap
cluster.

## 8. Export (`export.py`; consumed by `oci/evaluation/heldout_data.py`)

```
INPUT_ROOT/{arm}/manifest.json
INPUT_ROOT/{arm}/{generator}/{corpus}/patients.parquet    patient_id, clinical_text, notes, labs, encounters, vitals, pros
INPUT_ROOT/{arm}/{generator}/{corpus}/context.json        cancer, setting, treatment, comparator, outcome
INPUT_ROOT/{arm}/{generator}/{corpus}/episodes.json       query_ids; per draw: dgp id and the four contexts
INPUT_ROOT/{arm}/{generator}/{corpus}/labels/{dgp}.parquet  patient_id, treatment, outcome (context pool only)
INPUT_ROOT/{arm}/{generator}/{corpus}/corpus.json         counts: rendered, kept, dropped, requests, repairs; writer identity; hashes
ORACLE/{arm}/{generator}/{corpus}/oracle/{dgp}.parquet    true_ite, true_y0, true_y1, true_prop, true_ite_identified, true_in_overlap, treatment, outcome
ORACLE/{arm}/{generator}/{corpus}/oracle/{dgp}.json       mechanism, cell, regime, link, modifier, terms, targets, achieved values
ORACLE/{arm}/{generator}/{corpus}/oracle/world.parquet    the covariate table (with latent and documentation flags) and query membership
CACHE/{arm}/requests/, CACHE/{arm}/{generator}/{corpus}/qc_detail.json
```

* Patient IDs are hashes of the arm entropy and the patient's position, so
  they carry no information.
* Inputs never contain `true_*`, `oracle_*`, `doc_*`, or `latent_*` columns,
  query-row labels, mechanism names, or regimes; `export` and the reader both
  check this.
* The validation and pilot oracles sit beside their inputs (`ORACLE =
  INPUT_ROOT`, `CACHE = INPUT_ROOT/cache`); the manifest lists input files only.
* Test-arm oracles, render caches (which hold the fact scaffolds), QC details,
  the test seed entropy, and sealed results live under
  `$OCI_HELDOUT_ORACLE_ROOT/heldout_v1`, outside the repository, under a
  `SEALED` marker. Test-arm input directories carry a `SEALED` marker too, so
  no training loader can read them.
* `manifest.json` lists every input file's SHA-256 and size, the spec and code
  hashes, the freeze record, the writer identities, and per-corpus QC counts.
* `python -m heldout_bench.cli generate` refuses test arms unless
  `heldout_bench/FREEZE.json` matches the current spec and code hashes, and
  refuses the fake echo writer for test arms and for the default input root.

## 9. Seeds

All randomness comes from `numpy.random.SeedSequence([entropy, tier, generator,
corpus, purpose, draw])` with tier codes pilot 9, validation 1, test_iid 2,
test_shift 3; generator codes notes_only 1, longitudinal 2; purposes world 1,
mechanism 2, scaffold 3, render 4, context draw 5, labels 6, projection 7,
split 8. Patient blocks, patients, and draws use the `draw` slot.

* Validation entropy (published): `271828182845904523536028747135266249775`.
* Pilot entropy (published): `141421356237309504880168872420969807856`.
* Test entropy: `secrets.randbits(128)`, written only under the sealed root, so
  test cohorts cannot be regenerated from the repository.

## 10. Pilot and sizing rule

The pilot renders CLL, 2 corpora × 60 patients per generator (20 query rows,
a 40-patient pool, contexts of 20 and 40), with Claude Haiku 5.5, and reports
(`python -m heldout_bench.cli report --arm pilot`) tokens per note, patients
per hour, first-attempt fact pass rate, repairs and their reasons,
truncations, and drops. A fallback writer (an allowed family) is used only if
Haiku misses the drop threshold (more than 10% of patients dropped) or its
throughput or cost cannot fit the approved budget; that decision uses QC,
throughput, and cost, never a model score. At full size (about 350,000
patients and 1.9 million notes over the three arms) the projected token use
and cost go to the investigator for approval before generation. If the budget
needs shrinking, the frozen order is: drop the 5,000-patient context (a
2,000-patient pool and 2,200 patients per corpus); validation corpora 8 → 6;
test corpora 12 → 10. Floors: 10 corpora per test arm and the 2,000-patient
context.

**Pilot outcome.** Three pilot rounds changed only the prompts, the QC
patterns, and the distractor list, judged by QC alone. The third round, with
the prompts and QC described here, gave the following:

* 251 patients rendered and 250 kept (one drop, on an age fact);
* 1,237 notes from 1,318 requests, with 79 notes repaired and no truncations;
* first-attempt fact pass rates of 0.991–0.996 per corpus;
* 810–940 completion tokens per note;
* 2,900–4,000 patients per hour with 32 concurrent patients.

The most common repair reasons were plan or prognosis wording, missed
comorbidity facts, missed limited-support facts, and weight-loss denials. The
first round had dropped 15 of 293 patients.

## 11. Metrics

Scoring uses `oci/evaluation/cate_metrics.py` through `python -m
oci.evaluation.sealed`: per cohort, CATE RMSE, centered RMSE, ATE error,
`het_skill`, Spearman and Pearson (a collapsed prediction scores 0), false
heterogeneity on null cohorts, risk and propensity RMSE, interval coverage;
aggregated with equal cohort weights and a two-stage cluster bootstrap
(corpus, then draw). The pooled heterogeneity skill (one minus the summed
centered squared error over the summed true centered sum of squares, over
non-null cohorts) is bootstrapped the same way. Primary endpoints, comparators, and Holm adjustment are
fixed in the pre-registration (`docs/design_notes/pfn_sealed_preregistration.md`).
