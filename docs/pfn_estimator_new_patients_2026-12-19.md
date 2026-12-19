# Additional clinical-text comparison on new synthetic patients

**Question.** Can a learned reader find information about individual treatment benefit in a cancer population it has never trained on? Clinical features, the intervention and outcome of the new patients, and the data-generating formula are unavailable to the reader. A downstream estimator uses the representations, observed treatment and one observed outcome in the context. The [comparator](../research_models/study_effects/README.md) also uses dates and content of the supplied histories.

## Design fixed before generating outcomes

Use eight more synthetic training cohorts. These particular patients are disjoint from the other development panels, reader training, the [frozen comparison](pfn_estimator_confirmation_2026-12-18.md) and the project's sealed evaluation. The cancers occur in development and the writers and chart generator are familiar. This comparison tests new patients and new treatment mechanisms within those constraints.

| Cohorts | Context patients per cohort | New patients per cohort |
|---|---:|---:|
| breast_q03, breast_q05, liver_q03, lung_q04, lung_q05, rectum_q01, rectum_q05, testis_q01 | 1,200 | 288 |

Use the same pre-index notes in each comparison. Remove the repeated structured summary from all charts. We chose the two learned readers below on other development data. The original reader and a separate comparison using the recorded table receive the same treatment estimator. A fifth comparator assigns everyone the two marginal estimates for the arms. It uses arm means for complete outcomes and arm-specific Kaplan–Meier areas for RMST. The covariates of the structured comparator are supplied in random column order without roles, clinical names or signed effects. It can have information absent from text.

### Patient outcomes

Each cohort supplies 30 synthetic scenarios. Within a scenario all methods see the same observational sample. For each of five effect laws, generate binary, continuous and survival endpoints with either randomized or confounded treatment assignment. The paired assignment experiments share both true conditional means, treatment uniforms and outcome random draws. The same context and query patients recur, so the 240 scenarios give eight patient groups across five cancers. We report paired results and variation across cohorts. Treating all 240 scenarios as independent replications would overstate precision.

- Draw a bounded nonlinear baseline from general and local measurements, with varying average risk, scale and coefficients. The treatment difference is either zero, constant and nonzero, a single measurement, a product of two measurements or a product of three. Components can be thresholds or saturating curves. Single terms alternate between common and cancer-specific measurements. The products allow correlation among factors and can have marginal signals.
- Define the two target means directly on the outcome scale as the baseline plus or minus half the difference. The effect and baseline have a joint range constraint to keep probabilities and restricted means feasible. This construction bounds the interaction order of each additive term on the clinical scale. The constant effect remains constant even when baseline risk varies.
- Use a Bernoulli draw for binary outcomes. For continuous outcomes apply a common shift and scale to both means and add heavy-tailed, heteroskedastic noise. Report continuous errors in units of the study's reference noise multiplier.
- For survival vary the horizon from one to five years. The event time is a mixture. Early failures have mean 0.08 of the horizon. In the late group 70% survive through the horizon, and otherwise fail at an average of 0.8 of it. That group's expected restricted fraction is 0.94. If a patient's target fraction is $m$, the mixing probability for the late group is $(m-0.08)/0.86$. This yields exactly $m$ with no shared hazard assumption. Arm-specific beta concentrations vary the shapes. Independent arm-specific exponential censoring allows differential follow-up while retaining support. The estimator sees time, event status and horizon. Results use percentage points of the horizon.
- In randomized scenarios one treatment probability is drawn per study. In observational scenarios a nonlinear selection process uses recorded variables including risk predictors. The propensity has bounds of 0.055 and 0.945. Even within those bounds a learned reader can miss relevant information. Residual confounding remains possible.

We evaluate patient effect RMSE, average effect RMSE for the query population, conditional arm RMSE and calibration of each arm. The personalization gain is the reduction in the sum of centered effect errors relative to assigning the same effect to everyone. A useful gain can coexist with bias in the cohort average. A zero or constant effect has no variation to explain. We instead examine the spread of predicted effects in those scenarios. The evaluation targets condition on the simulator's recorded measurements. Losing information when writing the notes contributes to error even with a perfect reader.

## Separation of roles

[Extraction](../scripts/estimator_lab/extra_histories.py) verifies row separation, produces encoded histories and stores the original reader's outputs. It does not open the recorded clinical variables. [Scoring](../scripts/estimator_lab/extra_panel.py) first freezes the complete input features, model identity and evaluation code. Only after that does the [simulator](../scripts/estimator_lab/extra_studies.py) create treatments and outcomes. The estimator receives a factual Study object. Protocol digests detect changes and support reproducibility. They do not create a blinded data enclave.

## Reader selection

The primary [portable reader](pfn_estimator_learned_inference_2026-12-19.md) combines 64 [correlated directions](pfn_estimator_correlated_2026-12-19.md) shared across studies with 64 local coordinates learned from the context histories. I chose this version because it has already improved both patient effect estimates and average effects in two development cohorts. The alternative keeps the shared model and replaces local compression with up to 160 smoothed [vocabulary measurements](../oci/note_learning/volume.py). Its appeal is the retention of signals in individual local coordinates. Its larger dimension makes this a comparison of complete readers. Either method can learn to rely on a writer's shortcuts.

Both use the same trained weights and FP32 predictions. Each fits its local representation to the 1,200 patients before transforming the other 288. The following SHA-256 values identify the manifests used in the [feature export](../scripts/estimator_lab/extra_views.py). Each manifest includes the digest of every trained file.

- Primary `0e6df58eedc4e9ae72459f8945466d3f94b308990a03326c5d85a49a4eb43fdf`
- Alternative `a00c833f0f889a6b60922e96475f487398e313bca80a99589562a8bf4b7fc7e8`

The outcome generation and reporting protocol remains fixed for both. We make no switches between the two after seeing their performance on these patients.

## Frozen inputs

On December 19, before drawing treatments or outcomes on this panel, the [input and code manifest](pfn_estimator_new_patients_lock_2026-12-19.json) gave protocol identifier `57d2dd93bb3b88c40a8f104c495ead53f074b33991a39c2d9d130ab1e9330888`. It contains only file digests, model identifiers, counts, cohort labels and dimensions. The learned readers supply 128 and 224 columns. The hybrid supplies 204.

To rerun with these exact feature files and the fixed joint predictor, put the manifest at `lab/extra_tests/protocol.json` and run the following from the artifact directory.

~~~bash
id=57d2dd93bb3b88c40a8f104c495ead53f074b33991a39c2d9d130ab1e9330888
python -m scripts.estimator_lab.extra_panel lab/extra_tests --bundle lab/release --frozen "$id"
python -m scripts.estimator_lab.extra_panel lab/extra_tests --bundle lab/release --frozen "$id" \
    --report lab/extra_results
~~~

New extractions on other hardware can legitimately have different hashes. In a fresh directory first omit `--frozen` to create a new manifest, inspect its contents and use its own identifier for both commands.

## Findings on the eight additional cohorts

The learned reader kept much of the information about the study average. **It missed almost all the variation in binary and survival benefit that depended on two or three features together.** Supplying the original recorded variables helped substantially with those interactions. Keeping more local vocabulary features helped little here. The [apparent improvement in development](pfn_estimator_local_measurements_2026-12-19.md) did not consistently carry over.

Each row aggregates 80 scenarios. Gain measures the percentage reduction in squared error after centering each study's predicted and true effects. The remaining columns show root mean squared errors. Arm error compares both patient predictions with their conditional means. The last two columns compare predictions with truth within up to ten equal-count groups of predictions for each arm, keeping ties together. A constant prediction has one group and an easier calibration task.

| Endpoint | Representation | Gain | CATE | ATE | Arm error | Control calibration | Treated calibration |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary | Arm means | 0% | 10.39 | 3.08 | 7.39 | 2.40 | 2.29 |
| | Primary | 8.0% | 9.95 | 2.90 | 7.12 | 2.96 | 2.81 |
| | Wider | 7.8% | 9.98 | 2.96 | 7.14 | 3.00 | 2.86 |
| | Hybrid | 14.2% | 9.69 | 3.05 | 6.92 | 3.17 | 3.12 |
| | Recorded | 29.5% | 8.86 | 3.03 | 6.27 | 3.69 | 3.60 |
| Continuous | Arm means | 0% | .60 | .10 | .43 | .068 | .066 |
| | Primary | 23.6% | .53 | .08 | .38 | .113 | .112 |
| | Wider | 27.7% | .51 | .07 | .38 | 0.121 | 0.118 |
| | Hybrid | 42.7% | .46 | .09 | .33 | .123 | .115 |
| | Recorded | 72.8% | .32 | .09 | .22 | 0.109 | 0.099 |
| RMST | Arm means | 0% | 10.29 | 2.70 | 7.25 | 1.71 | 1.95 |
| | Primary | 13.8% | 9.58 | 2.61 | 6.89 | 2.53 | 2.70 |
| | Wider | 13.8% | 9.62 | 2.75 | 6.93 | 2.47 | 2.85 |
| | Hybrid | 13.0% | 9.67 | 2.78 | 6.82 | 2.69 | 2.93 |
| | Recorded | 33.1% | 8.52 | 2.58 | 5.98 | 2.85 | 3.21 |

The average effect result is modest. The primary reader beat the hybrid on that metric in 5 of 8 cohorts for binary, 3 of 8 for continuous and 4 of 8 for RMST. Under random allocation its ATE errors were 2.76, .072 and 2.55 respectively. With confounding those errors were 3.03, .085 and 2.66. Good calibration in the large does not imply calibration of individual estimates. For example, the primary reader's binary arm calibration slopes were .77 and .90, which suggests predictions spread too far apart, especially in the control arm.

### When did personalization work?

Each percentage below measures gain on 16 scenarios. Within each cell the order is **primary learned reader / hybrid / recorded variables**.

| Endpoint | One feature | Two together | Three together |
|---|---:|---:|---:|
| Binary | 32 / 32 / 51 | 0.02 / 16 / 21 | 0.14 / 1.6 / 24 |
| Continuous | 64 / 59 / 89 | 11 / 47 / 73 | 10 / 35 / 63 |
| RMST | 52 / 48 / 75 | 0.74 / 0.72 / 13 | 1.6 / 2.7 / 24 |

For binary triples the true within-study effect SD was 14.30 percentage points. The primary reader's predictions varied by only 0.10 percentage points. When there really was no binary effect the prediction SD was 0.11. This is strong shrinkage even in the presence of substantial heterogeneity. Simply rescaling the outputs would also amplify variation where none exists.

Leaving one cohort out at a time gave aggregate primary gains of 4.4–9.1%, 20.1–26.8% and 10.5–15.3%. The corresponding hybrid ranges were 8.8–16.2%, 30.6–46.6% and 8.4–15.1%. These are sensitivity ranges for the same small panel. Both representations and the downstream estimator can fail here. The gap to the recorded table includes missing or distorted evidence in the text, ambiguity in the representation and difficulty learning an interaction from the context.
