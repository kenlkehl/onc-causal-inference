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
