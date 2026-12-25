# How the swarm branch estimates treatment effects at the close of Round 7

**Use the corrected `UnifiedCausalPipelineV35` reference for new work on `swarm/bounds-and-hillclimb`.** This is the branch's working production choice for research. A round is an experiment. It does not increment the Python model version. Both Round 7 entrants instantiate the same class, and only the challenger enables the six additions. Name the commit and configuration alongside “V3.5” to make the choice reproducible.

This guide is a historical snapshot through `370c4012`. See [the audit response](../round7_response/report.md) for subsequent changes to support and opt-in features. Round 8 will test encounter histories separately. Use the commit and settings for any comparison.

The pipeline fits a new set of causal models for each study. It reuses a frozen language encoder. Its two main decisions are how large the population effect is and whether differences in treatment response across histories are credible enough to report.

## Which version to use

| Question | Answer |
|---|---|
| What would I run today on the branch? | [V3.5](../../../oci/swarm_pipeline/unified_v3.py) with the shared fixes and [reference settings](using_v35.md). The shortest way to match the reference's execution choices is `UnifiedCausalPipelineV35(neural_device="cpu", n_fold_jobs=1)`, then `fit_predict(study, seed=0)`. |
| What does the bare constructor change? | Its device is automatic and it requests five concurrent fold jobs. Comparing the instantiated settings showed only those two differences. Five folds and five jobs are separate choices. |
| Which model gave the reported Round 7 results? | The [lock](lock.json) at `70d2350a` set both methods. The disclosed tree was `0872ac6f`. The [report](report.md) at `b2c24298` records that comparison. The subsequent [compatibility](legacy.md) and [support](support_order.md) changes at `9d81748b` and `fb99b854` were applied after scoring. The latter can change release decisions. The retired cases stay retired. |
| Which additions are off? | [Round 4](../round4_response/report.md) left centered kernels, extra signed kernel interactions and neural multiple-instance learning (MIL) off. [Round 7](selection.md) left phrase adjustment, phrase transport, sparse assignment, a sparse effect prior and extra joint-treatment and follow-up screens off. Ordinary text kernels, a causal forest, sparse regression, treatment support and follow-up checks still exist in the reference. |

## What enters the model

A [FactualStudy](../../../oci/swarm_pipeline/schema.py) contains a **context** cohort with observed treatment A and outcome Y and a **query** cohort with baseline histories only. The contrast is always arm 1 minus arm 0. The sign refers to the coded outcome. A positive difference in an adverse event means greater risk. The context cohort defines the population mix for standardization. Queries may have a different mix.

| Input | What the reference uses |
|---|---|
| Baseline columns | Aligned numeric matrices for both cohorts. The model can use missingness indicators and imputation fitted on training data. |
| Labs, vitals and patient-reported outcomes (PROs) | Each named channel in `PatientHistory.labs`, `.vitals` or `.pros` is a sequence of (day, value) pairs. A separate `longitudinal_ts` feature block represents trajectories. |
| Observation patterns | The `cadence` block includes measurement counts, recency, spacing and note activity. It is enabled by default. How often a patient is measured can reflect health status or care processes. |
| Notes | Wording, negation and uncertainty, narrative numbers, change over time, frozen TinyOncBERT outputs and comparisons of sentence sets. The model can group numeric mentions using surrounding language. |
| Encounter diagnoses and procedures | No native field in the swarm schema. The [external cohort adapter](../../../scripts/swarm/eval_external_oci_cohorts.py) reads notes, labs, vitals and PROs and omits encounter events. Baseline columns could carry separately constructed counts, with their definitions and timing documented. |

**Time matters even without any text.** The [V2 featurizer](../../../oci/swarm_pipeline/featurizer_v2.py) is still the front end of V3.5. It sorts observations within channels and starts with 20 trajectory summaries, including first, last, minimum, maximum, slope per 30 days, early versus late, 30-day versus earlier, variability, recent median and 30- and 180-day weighted averages. It can add recency-adjusted deviations, select channels by training prevalence, impute some missing summaries and remove constant columns. Compression loses some event order and cross-channel timing. Rare channels may disappear.

**Separate learned event models remain in the repository.** [PatientEncoder](../../../oci/longitudinal/model.py) and [StructuredTemporalEncoder](../../../oci/longitudinal/multimodal_pfn.py) have event transformers and a cross-modality timeline. Their [encounter mapping](../../../oci/longitudinal/events.py) includes setting, ICD-10-CM and CPT codes and category prefixes. V3.5 does not invoke either encoder. Switching on neural numeric processing in V3.5 targets numbers in narrative text. It does not enable encounter events.

**Text representation.** TinyOncBERT averages token representations, takes an elementwise maximum across chunks of a long note, then uses mean and maximum summaries across notes when available. The defaults allow up to 16 chunks of 256 tokens with 24-token overlap. The [text code](../../../oci/swarm_pipeline/neural_text.py) also exposes recency and change features. No SPLADE, sharp MIL or encoder fine-tuning runs in this configuration. Check `neural_text_active` and `neural_fallback_reason` in the result. Use these fields to confirm what ran.

**Timing and coding remain the caller's responsibility.** Day zero passes the schema. Check actual availability before assignment, copied notes, result times, compatible units and repeated patients. The external adapter currently defaults an omitted day to zero in several streams. It groups lab results by component and PROs by symptom and attribute. Validate missing dates, lab units and instrument scales upstream.

### A check using histories alone

I ran V3.5 at `fb99b854` on 96 invented training rows and four queries, without any notes or manual columns. Each query had a lab, a vital and a PRO at days −61, −31 and −1. Each series contained the same three values. The baseline ordering was 1, 3, 2. In each variant, exactly one channel changed to 3, 1, 2. The latest reading, mean, dates and number of observations stayed fixed.

| Earlier readings swapped | Predicted mean under arm 0 | Predicted mean under arm 1 |
|---|---:|---:|
| None | 16.024 | 16.507 |
| Lab | 14.023 | 14.506 |
| Vital | 12.008 | 12.491 |
| PRO | 10.024 | 10.507 |

All three channels reached the final predictions. The training response was deliberately constructed from those trends with a constant treatment shift of 0.5. The model chose a flat 0.483 effect. This checks data flow only. It gives no independent estimate of accuracy. The [example](trajectory_example.py) uses invented rows only. From the lab root, run `PYTHONPATH=. ~/thisenv/bin/python -B docs/swarm/round7/trajectory_example.py` in the single-threaded environment in the [verification guide](verify.md).

## How one study becomes an estimate

1. **Check support and split patients.** Both arms are required. With the default settings the smaller arm determines the number of outer folds. At least 20 gives five, 10–19 gives three, 4–9 gives two and fewer than four leads to withholding. The splits balance treatment counts. Follow-up checks can stop a survival fit early. Additional support checks use the fitted assignment probabilities, observed subgroups and optional prespecified strata. A patient warning and withholding the entire result have different meanings.
2. **Fit on the other folds.** Each outer training set fits its own feature transformations and models, predicts the held-out patients and predicts every query. Nested splits inside training generate residuals and estimate weights for model combinations. Fixed per-patient parsing and frozen embeddings can be cached. The [cross-fitting notes](auxiliary.md) describe which internal fits are isolated. The final population correction and choice of varying effects deliberately use observed context outcomes.
3. **Learn assignment and balancing weights.** A mixture of regression, tree, kernel and other predictors estimates the chance each patient receives arm 1. Probabilities can be recalibrated and clipped. Starting from inverse probabilities, [separate calibration models](../../../oci/swarm_pipeline/round3_components.py) learn weights for each arm so its observed patients better represent the whole context. These are called Riesz weights. The general balance display uses inverse propensities. Inspect the actual targeting weights too.
4. **Predict outcomes in each arm.** For binary and continuous outcomes, models fitted within each arm compete with pooled models that can use treatment interactions. For restricted mean survival time (RMST), the model uses observed times, event indicators and a horizon. It models events and censoring, integrates survival through the horizon and builds a censoring-adjusted outcome for the observed arm. A patient followed to the horizon contributes the full restricted time. Early loss to follow-up requires assumptions.
5. **Estimate the population contrast.** A targeted update corrects each arm's held-out predictions using the weighted errors among people who actually received that arm. For continuous outcomes this adds a normalized weighted residual. Binary and rescaled survival outcomes use bounded updates. Average each corrected arm over the context, then subtract. The interval uses influence values, variation across folds and safeguards for sparse or boundary cases. It refers to the ATE. See [targeting and intervals](estimands.md).
6. **Decide how much effect variation to keep.** Within each training split, models including residual regressions, trees, splines, kernels, an X-learner and a signed causal forest propose departures from a constant effect. Their combination includes a zero option. Holding the fitted prognostic midpoint fixed, V3.5 tries 0%, 25%, 50%, 75% and 100% of the learned variation. A nonzero choice must improve held-out factual loss and a second loss using residual treatment `A − estimated propensity`. It also checks each sufficiently large arm for harm and rejects apparent variation confined to differences between folds. This is a prediction screen. It cannot test individual causal truth.
7. **Return coherent predictions.** Average query predictions across folds and apply adjustments learned on the context to align with the targeted population means and respect physical bounds. Return probabilities, outcome units or time through the RMST horizon. A new query population need not average to the context ATE.

## How to read the result

Check `result.extra` for `abstained`, `point_estimate_withheld`, the reason and support warnings before interpreting any number. Withholding suppresses the estimate and interval. A warning can accompany a finite estimate. Available completion bounds on a withheld result have no nominal confidence level. For treatment, a false `query_positivity_supported` entry flags a patient. For follow-up, a true `followup_unsupported_query_mask` entry flags a patient. A missing check provides no assurance.

On release, `ate` is the population effect. `mu0` and `mu1` are conditional mean outcomes for query patients, and `cate` is their difference. For example, predicted risks of 10% and 16% for one patient and 40% and 46% for another give both a six-percentage-point effect. When `selected_alpha` is zero, everyone gets the same contrast despite different baseline risks. A positive value can still produce very little spread. `propensity_q` describes treatment assignment. It is not a treatment recommendation.

## What Round 7 establishes

The [eight multimodal scenarios](../../../benchmarks/swarm_bench_v1/adversarial_healthcare_r7_dgps.py) supplied six baseline columns, two notes and one PRO channel with up to two readings. They supplied no dedicated lab, vital or encounter streams. The remaining two scenarios were tabular. This evaluates a narrow slice of longitudinal input.

Against the corrected reference, the challenger reduced scaled absolute ATE error by 21.2% and powered conditional-effect error by 8.5%. Removing one scenario erased the second advantage. Both methods failed all five irrelevant-column checks. The reference missed zero on 9 of 15 null intervals and the challenger on 7 of 15. Six challenger misses occurred with constant effects. The [error analysis](interpretation.md) points to residual bias in adjustment as a priority. Cross-fitting cannot recover omitted confounders or create treatment or follow-up support. The branch decision is an engineering choice for further research. Clinical validity remains unestablished.
