# Predicting treatment effects from oncology records

**Held-out benchmark · Draft for review · 13 December 2026**

Benchmark ID `heldout_2026-12-09`. Validation is open for development. Both test arms require approval and a frozen specification before generation.

## 1. What is being measured?

Suppose a clinician has records for 800 patients with the same cancer who received one of two treatments. Each record includes the patient's history before treatment, which treatment they received and whether the outcome occurred. For 200 additional patients, only the pretreatment history is available. Can a model use the first 800 examples to estimate how much **each new patient's risk would change** under one treatment versus the other?

The benchmark simulates this study many times. The simulator knows each patient's probability of the outcome under both treatments. The model sees one observed treatment and outcome per example patient and neither for the 200 patients it must score.

Let $r_1(x)$ be a patient's risk under the treatment listed first in a comparison and $r_0(x)$ the risk under its comparator. The target is the **conditional average treatment effect** (CATE) on the risk-difference scale,

$$
\Delta(x) = r_1(x) - r_0(x).
$$

Every endpoint is adverse. Risks of 20% and 30% give an effect of −0.10, or a 10 percentage point reduction in risk with treatment. The benchmark can therefore distinguish a model that ranks patients by benefit from one that also estimates the size of that benefit accurately.

These are synthetic risks. The clinical comparisons give the tasks meaning, while the simulator determines the effects. Results describe generalization across the specified studies. They do not establish treatment efficacy or accuracy in a real health system.

## 2. Study design

A **corpus** is one independently sampled group of patients in a clinical setting. Its **context pool** provides labeled examples. Its **query set** contains the same 200 patients at every sample size. A **draw** is one set of equations for treatment choice and outcome risk, together with the labels sampled from those equations. An **episode** combines a draw, a particular set of labeled examples and the query set. Each method receives the same clinical question, records and labels for that episode.

### Patient populations

| Arm | Clinical settings | Corpora | Unique patients | Use |
|---|---|---:|---:|---|
| `validation` | A–D, two groups per setting | 8 | 67,820 | Tune comparators, inspect errors and check data quality |
| `test_iid` | A–D, three fresh groups per setting | 12 | 99,710 | Evaluate new patients in familiar settings |
| `test_shift` | E–H, three groups per setting | 12 | 99,710 | Evaluate different cancers and a different mixture of mechanisms |

The term `test_iid` refers to the clinical settings shared with validation. The mix of mechanisms can differ. The shifted arm changes both the clinical population and the mechanism mix, so its performance gap alone cannot separate those effects.

| Setting | Treatment | Comparator | Adverse outcome and horizon |
|---|---|---|---|
| A. Locally advanced head and neck squamous cell carcinoma | Cisplatin with radiation | Cetuximab with radiation | Death or locoregional failure by 2 years |
| B. Newly diagnosed diffuse large B-cell lymphoma in older adults | Full-dose R-CHOP | R-mini-CHOP | Death or progression by 2 years |
| C. Unresectable pleural mesothelioma, first line | Nivolumab with ipilimumab | Platinum with pemetrexed | Death by 18 months |
| D. Newly diagnosed acute myeloid leukemia, age 65 or older | Intensive induction (7+3) | Venetoclax with azacitidine | Death by 1 year |
| E. Localized anal squamous cell carcinoma | Mitomycin and 5-FU with radiation | Cisplatin and 5-FU with radiation | Colostomy, recurrence or death by 3 years |
| F. Advanced soft-tissue sarcoma, first line | Doxorubicin | Doxorubicin with ifosfamide | Death by 18 months |
| G. Advanced, progressing, well-differentiated neuroendocrine tumor | Capecitabine with temozolomide | Peptide receptor radionuclide therapy | Progression or death by 2 years |
| H. Advanced classical Hodgkin lymphoma, first line | ABVD | Brentuximab vedotin with AVD | Progression or death by 3 years |

Pool sizes span 2,000 to 20,000 patients, spaced geometrically and rounded to tens. Each setting receives one pool from each size tier. Each draw uses every size in **100, 200, 400, 800, 2,000, 5,000, 10,000** below the pool size, plus the entire pool. The generator shuffles the pool and takes disjoint groups while possible, then uses prefixes of that shuffle for larger groups. It redraws if any group lacks a treatment arm. Query patients never enter the pool.

A separate unscored pilot uses two groups of 60 patients with chronic lymphocytic leukemia to check writing speed and quality.

### Four views of the same patients

The generator builds each chart once. Removing selected data gives four views with common patient IDs and identical query membership. A patient with no symptom forms still participates in the forms-only view, with an empty record.

| View | What the model can read | Designed draws per corpus in validation | In each test arm |
|---|---|---:|---:|
| `longitudinal` | Notes, laboratory results, encounters, vital signs and patient-reported outcomes (PROs) | 16 | 20 |
| `notes_only` | The same dated notes and their concatenated text | 16 | 20 |
| `longitudinal_no_pros` | Notes, laboratory results, encounters and vital signs | 12 | 12 |
| `pros_only` | Patient-reported symptom forms alone | 8 | 8 |

Each view has its own treatment and outcome draws. For example, a forms-only draw cannot depend on the number of office visits. **A comparison of scores across views changes both the available information and the simulated study.** To measure the effect of losing information alone, use a paired analysis with the same patients, labels and target risks.

## 3. What a patient record contains

Day zero is the treatment decision. All dated inputs precede it. The generator first simulates care, then determines which records are available, and finally measures the features used in the causal equations. Treatment and outcomes are drawn after the records pass quality checks.

### Clinical history

Patients differ in frailty, disease burden, renal reserve and access to care. These correlated factors influence demographics, comorbidities, cancer findings, laboratory trajectories and use of care. The daily simulation covers days −365 through −1. It includes outpatient visits, diagnostic reports, oncology follow-up, calls, messages, emergency visits and hospital stays. A triage call can precede an emergency visit. Admissions create daily bursts of laboratory tests and vital signs. The simulation avoids overlapping stays and schedules outpatient visits outside them.

The structured data include dated laboratory panels, encounter diagnoses and procedures, vital signs and patient-reported symptom forms. Symptom reporting varies with clinical condition, access barriers and random nonresponse. Some patients stop responding. Others never submit a form. Cadence therefore carries information even when individual measurements look similar.

The record documents insurance category, transportation barriers, financial distress and fragmented outside care. The access-barrier score counts Medicaid or uninsured status and the three reported barriers, giving a range of 0–4. Smoking history, alcohol use and the amount of weight loss can be missing in ways that depend on the underlying value and the patient's circumstances.

### Which documentation reaches the chart?

The held-out generator independently draws a history window, a set of available note types and a writing style for **each patient**. The weights below are design choices for testing generalization. They are not estimates of prevalence in clinical practice. The draws use a random stream separate from the clinical simulation and from treatment and outcome assignment. The profile labels are private to the generator.

| History | Probability | Source coverage |
|---|---:|---|
| Recent | 40% | Draw 60–240 days uniformly. Keep the diagnostic workup and the full hospitalization if the boundary falls within a stay. Apply the boundary to notes and all structured feeds. |
| One year | 35% | Retain the full year of linked care. |
| Extended archive | 25% | Draw 540–1,095 days uniformly. Add older primary care documents to the year of linked care. The most recent archived visit falls 366–515 days before index, with earlier visits spaced 90–270 days apart. |

The oldest actual note depends on when the patient received care. Archived notes describe background care before diagnosis. They have no linked laboratory panels, vital signs or billing events. The archive does not extend the simulated oncology trajectory.

Each of four note feeds has probability 25%.

| Feed | Documentation available within the window |
|---|---|
| Integrated | All simulated note types |
| No messages | All except telephone and patient portal notes |
| Provider only | All except nursing, social work and portal notes |
| Partial interfaces | All except social work and interval imaging reports |

Omitting a note leaves its structured encounter in place. Calls notifying a patient of results require a retained source result. The generator keeps admissions and discharges together and retains the diagnostic reports, oncology consultation and final oncology visit.

Each writing style has probability one third and persists across the patient's clinician notes. The writer uses the preferred abbreviation level on 80% of those notes and draws uniformly from the three levels otherwise. Portal exchanges retain a patient voice.

| Style | Narrative direction | Target length multiplier | Uppercase headings | Lab results in tables | History rewrite multiplier | Carry pathology into progress notes |
|---|---|---:|---:|---:|---:|---:|
| Dictated | Chronological sentences, minimal abbreviations | 1.10 | 20% | 45% | 1.7 | 25% |
| Problem-oriented | Short phrases, frequent abbreviations | 0.80 | 85% | 90% | 0.5 | 75% |
| Standard | Concise paragraphs, moderate abbreviations | 1.00 | 50% | 70% | 1.0 | 50% |

Headings and the decision to carry pathology forward are drawn once per chart. Lab-table placement is drawn per eligible note. The base probabilities of rewriting a history section are 25% in primary care, 40% in consultations, 5% in oncology progress notes and 15% in emergency or admission notes. A first occurrence always needs fresh text. The consultation always restates past medical and social history.

### Which facts can a model recover?

The consultation documents age, sex, height, medication count and comorbidities. Eight frailty deficits are recorded at nursing intake or in the consultation when nursing notes are unavailable. Insurance and access barriers appear in the social work assessment, nursing intake or consultation, in that order of availability. Required binary facts include explicit negatives.

Oncology notes state performance status. The final oncology visit documents body weight and includes a complete laboratory panel. Later emergency or hospital results can supersede earlier values. A notes-only draw uses the weight actually stated in the notes. A longitudinal draw can use the latest structured weight. The final oncology visit determines the recorded six-month weight loss and whether it exceeds 5%.

Counts of calls, nursing contacts and other notes, time trends and clusters of measurements are calculated **after** source selection. Removing the message feed therefore gives zero documented calls even if the underlying patient called. This matters when the equations use recorded contact frequency to predict treatment choice or risk.

The primary tasks preserve key information so an effect can in principle be recovered from the assigned view. That makes them more favorable than referral records missing the diagnostic workup, patients with no notes, or sites that omit functional or social history. Those failures require separate stress tests. The three documentation draws also do not simulate a whole hospital changing its record system.

## 4. How the simulator assigns treatment and outcomes

### Designed studies

For each draw the simulator chooses variables from the patient's assigned view and constructs three functions. Let $x$ denote the patient's features, $e(x)$ the probability of receiving treatment, $b(x)$ a baseline risk score and $g(x)$ an effect modifier. A modifier describes how the treatment contrast varies with patient characteristics. For example, a draw might use kidney function as its modifier while both kidney function and access to care influence treatment choice.

$$
\begin{aligned}
e(x) &= \operatorname{clip}\big(\operatorname{logistic}(a(x)), 0.03, 0.97\big), \\
r_0(x) &= f(b(x)), \\
r_1(x) &= f\big(b(x) + \delta_0 + \delta_1 g(x)\big).
\end{aligned}
$$

Here $a(x)$ is a treatment selection score. Both scores can include linear terms, curves, thresholds, bands, hinges and pairwise interactions. Shared predictors of treatment and outcome create confounding. The risk function $f$ is logistic except for the hazard-based study, which uses $1-\exp[-\exp(z)]$. The difference on that link scale can be constant even as the risk difference varies with baseline risk.

The simulator samples treatment from a Bernoulli distribution with probability $e(x)$, then samples the observed outcome with probability $r_T(x)$. It stores both risks and their difference for scoring. Each patient's observed outcome is a binary event. The stored difference compares the two **probabilities**.

Draws target a treatment rate of 35–65% and a mean comparator risk of 20–45%. The schedule cycles through benefit, harm, crossover and null effects from a random starting point. Crossover means the better treatment depends on the patient's features. For non-null draws the solver targets a standard deviation of 0.04–0.12 in risk differences and aims to keep the absolute average effect at or below 0.15. These are calibration targets. The draw metadata record the achieved values. A null draw sets both effect coefficients to zero and seeks at least four percentage points of confounding bias in the unadjusted comparison.

The simulator standardizes variables within a corpus. Continuous modifier scores use logarithms for selected skewed variables, clip extreme values at the 5th and 95th percentiles and rescale the range to [0, 1]. The solver caps the magnitude of the modifier coefficient at 6.

### What varies between designed studies?

| Code | Information the study requires |
|---|---|
| V1 | Derive Cockcroft–Gault creatinine clearance from age, sex, weight and serum creatinine. |
| V2 | Apply clinical cut points to platelets, bilirubin or performance status. |
| V3 | Resolve which albumin, hemoglobin or performance status value is most recent. |
| V4 | Count eight frailty deficits, respecting explicit negative findings. |
| V5 | Combine a log lactate dehydrogenase (LDH) ratio with a hazard-based risk model. |
| L1 | Estimate the 180-day slope of creatinine clearance from measurements on matching days. |
| L2 | Combine latest albumin with emergency visits in the previous 90 days. |
| L3 | Combine hemoglobin, patient-reported fatigue and weight change. |
| L4 | Compare mean LDH in the most recent 60 days with the preceding 120 days on a log scale. |
| L5 | Use a platelet nadir or variability in neutrophil count over 180 days. |
| L6 | Weight time since discharge with exponential decay over 60 days. |
| S1 | Evaluate a conjunction of two to four eligibility criteria. |
| S2 | Derive a capped kidney function term, $\min(\mathrm{CrCl},125)+25$. |
| S3 | Recognize a rare biomarker subgroup with a reversal of treatment effect in non-null draws. |
| E1 | Adjust for social barriers and care frequency when a clinical feature modifies the link-scale effect. |
| E2 | Detect modification by an interaction between social barriers and clinical state. |
| P1_burst | Interpret clusters of lab testing, changes in testing frequency and emergency visits. |
| P2_dropout | Interpret symptom severity alongside declining or sparse reporting and access barriers. |
| P2_pro_only | Use symptoms, trajectories and reporting times observable in the forms alone. |
| P3_cross | Use note timing and, where present, clusters across notes, labs, vital signs and encounters. This measure excludes PROs. |

In the E1 and E2 studies, two or three access variables influence both treatment and comparator risk. A frequency measure influences treatment choice and enters the baseline risk equation in 70% of draws. In P1_burst and P2_dropout, the designated frequency variable influences both scores, only risk or only treatment with probabilities 55%, 25% and 20%. In P2_pro_only and P3_cross, it enters treatment choice and, in 75% of draws, the baseline risk score. These assignments describe the selected terms. Correlation with other predictors can still make a feature informative about risk.

### Primary and secondary questions

In **primary** studies, the simulator uses features documented in the assigned view for treatment and both risks. The design assumes a model could extract those features perfectly. Estimating effects from a finite group of examples and imperfect text extraction still presents a challenge.

The following secondary studies are reported separately.

| Study | What becomes difficult | Reference for interpretation |
|---|---|---|
| Missing not at random | A modifier such as smoking history is documented selectively. | Compare the full effect with the effect averaged over values compatible with the observed chart. |
| Latent modifier | Underlying frailty can change the effect even when the record provides only indirect evidence. | Use the same conditional averaging to quantify loss of information. |
| Lack of overlap | A subgroup always receives one treatment. | Flag the subgroup and report performance inside and outside overlap separately. |

For the first two studies a gradient-boosted regression estimates the conditional mean of the simulated risk difference given documented information. It fits on 200,000 independent simulated patients for that draw, using the same source documentation process. This is an approximate reference. In the overlap study, both simulated risks are known to the evaluator, while the missing treatment arm makes recovery in the excluded subgroup an extrapolation.

### Additional studies defined by causal programs

A causal program specifies equations for treatment and outcomes using a declared set of documented variables. Each compatible corpus can receive new labels and risks without rewriting the records. A program can read only fields available in its view. Hidden factors, partially documented history and indicators known only to the generator are excluded.

Each program normally supplies two draws per compatible corpus. A usable context for a program draw needs at least two patients in each treatment arm and both outcome values within each arm. The generator records draws with no usable contexts as degenerate. Coverage accounting includes those draws so a method comparison cannot silently omit a difficult program.

## 5. How notes are written and checked

The held-out simulator has its own clinical models, sampling code, prompts and writer. It shares an interface for evaluating causal programs with the training system. The validation and test arms use **Inkling 2 Mini** with a common set of sampling settings. The writer guard checks advertised model names and underlying model identities, and rejects the training writer families. Independence of implementation and writer reduces shared artifacts. It cannot guarantee that every scientific assumption differs from training.

The simulator builds a dated outline for every note. It assigns the checked facts, laboratory tables, vital signs, medication lists and sections copied from earlier notes. The writer produces narrative sections using that outline and earlier information available by the note date. A copied section retains its original text. The writer receives neither future outcomes nor treatment assignment.

Production requests use temperature 1.0 and top-p 1.0, with a limit of 4,096 output tokens and no reasoning text. The [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json) sets the temperature and leaves top-p unrestricted. The renderer sends both values explicitly for the first attempt and all repairs. After the style adjustment, the requested narrative word counts use these multipliers to account for the writer's typical output lengths.

| Note type | Multiplier |
|---|---:|
| Consultation | 3.00 |
| Admission | 1.45 |
| Emergency visit, pathology | 1.30 |
| Discharge | 1.25 |
| Inpatient progress, diagnostic and interval imaging, nursing | 1.20 |
| Oncology progress | 1.15 |
| Social work | 1.00 |
| Primary care | 0.95 |
| Telephone, portal | 0.75 |

Automated checks look for missing facts, contradictions, unsupported values, disclosures before diagnosis, future treatment information and invalid section structure. A failing note can receive three repair requests per attempt and up to six fresh attempts after the first. These checks can miss errors in free prose.

If reasoning markers appear in an answer, or the server returns only reasoning, the renderer discards the entire reply. It retries the same note from the original prompt with a new seed, using the same six-restart budget. This applies to both initial and repair requests. An exhausted budget counts as a failed note. The startup probe and model identity checks must pass before any response can be used.

A patient qualifies only when every planned note passes. The generator draws patients in blocks of 1,100, renders additional patients if needed and randomly samples the target number from those who pass. The maximum allowed loss is **10% of rendered patients in each corpus**. A corpus above that limit prevents the arm from being finalized. The validation review should also compare loss by history window, note feed, style and planned note count. Longer charts offer more opportunities for a note to fail, so a low overall loss alone does not rule out selection bias.

## 6. Scoring and interpretation

The main comparisons ask whether the model can recover variation in treatment effect and whether its risk differences are accurate in absolute terms.

- **Heterogeneity skill** centers predictions and true effects within each episode. For non-null episodes the pooled score is one minus the sum of squared errors of those centered predictions divided by the sum of squared centered true effects. A constant prediction scores zero. One is perfect. Negative scores mean the estimated variation introduces more error than a constant prediction. Episodes with more true variation contribute more to the pooled ratio.
- **CATE root mean squared error** measures the size of the patient-level errors on the original risk-difference scale. It penalizes a systematic shift that centering removes.
- **Ranking and calibration** answer different questions. Report within-study rank correlation, calibration and error in the mean treatment effect alongside the main scores. For a null effect, inspect the spread of predicted effects. A ranking of patients with identical effects has no meaningful interpretation.

Report results by record view, clinical setting, mechanism family and number of examples. For access-barrier comparisons, contrast patients scoring zero with patients scoring two or more. Keep secondary studies separate throughout. Results across multiple views, sample sizes and draws from one group of patients are correlated.

For each development round, compare the model's pooled skill with zero and with the prespecified comparator. From the second round onward, compare skill and CATE error with the previous model on the same episodes. The main uncertainty interval resamples programs and then patient groups within programs. Designed studies cluster by patient group. A secondary interval resamples patient groups conditional on the programs. All four record views share a patient group. Paired comparisons preserve common episodes. The round's main tests use two-sided bootstrap p-values with Holm adjustment. Subgroup analyses are exploratory.

## 7. Access, reproducibility and approval

**Validation** is visible. Use its designed studies for baseline tuning and its round-specific programs for development diagnostics. The two sealed arms serve different roles in the model-development process.

- A round's test uses that round's programs applied to the familiar-setting test patients. Results may inform subsequent model development after the round is unsealed.
- The **reserve** includes separate programs on the shifted patient groups and the designed studies from both test arms. Reserve results stay sealed across rounds. The familiar-setting test patients therefore also contribute to the reserve through different draws. The shifted patient groups provide the independent population check.

Methods receive the clinical question, dated records, context and query membership, and context labels. The evaluator freezes and hashes predictions before accessing hidden reference values. The sealed area holds test seeds, request caches, simulation tables, both risks, treatment probabilities and scores. Opening an individual round does not open the reserve.

### Review decision

Before authorizing the test arms, review the patient populations and estimand in sections 1–2, the chart availability assumptions in section 3, the causal mechanisms in section 4 and the validation quality report described in section 5. In particular, decide whether retaining a diagnostic workup and explicit social and functional history is appropriate for the intended primary comparison.

Approval fixes the benchmark specification and generator for **both** test arms. The freeze records the specification hash, generator code hash and Git commit. Test generation checks the hashes. Approval to generate records is separate from permission to reveal results.

### Reproducing the benchmark

The benchmark ID determines the artifact directory. The source documentation version is `heldout_documentation_v1`. Random streams are keyed by arm, view, corpus, purpose and draw or block. Validation uses a published seed. Test generation uses secret entropy. Request caching allows interrupted rendering to resume.

| What to inspect | Location |
|---|---|
| Study layout and exact draw counts by mechanism | [Registry](../../heldout_bench/registry.py) and [clinical settings](../../heldout_bench/contexts.py) |
| Patient traits, event timing and source selection | [World](../../heldout_bench/world.py), [modalities](../../heldout_bench/modalities.py) and [documentation](../../heldout_bench/documentation.py) |
| Treatment and risk functions | [Mechanisms](../../heldout_bench/mechanisms.py) and [conditional projection](../../heldout_bench/projection.py) |
| Writer configuration and checks | [Serving settings](../note_writer_servers.md), [note plans](../../heldout_bench/scaffold.py) and [quality checks](../../heldout_bench/qc.py) |
| Round-specific evaluation rules | [Prior rounds protocol](prior_rounds_protocol.md) |

Run the following read-only commands from the repository root to inspect the schedule and permitted program variables. The last two commands inspect a completed validation export.

```bash
python -m heldout_bench.cli layout --arm validation
python -m heldout_bench.cli schema --markdown
python -m heldout_bench.cli report --arm validation
python -m heldout_bench.cli verify --arm validation
```

The default root is `artifacts/heldout_2026-12-09`. Each arm has a `manifest.json` with file hashes and quality counts. Within each view and corpus, `patients.parquet` stores the records, `context.json` the clinical question, `episodes.json` the membership lists, `labels/` the example labels and `corpus.json` the generation settings. The validation cache includes per-corpus `qc_detail.json` files. The test oracle is stored separately under `$OCI_HELDOUT_ORACLE_ROOT/heldout_2026-12-09`.
