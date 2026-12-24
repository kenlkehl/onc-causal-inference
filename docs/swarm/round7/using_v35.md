# Which V3.5 ran in Round 7?

Both methods use [UnifiedCausalPipelineV35](../../../oci/swarm_pipeline/unified_v3.py) with [shared corrections](repairs.md). The reference represents the corrected pipeline. A comparison against the pre-round estimator would require a separate experiment. The [lock](lock.json) and [prediction and score history](preflight.md) distinguish the trial version from changes made after scoring.

## Settings for a new research study

For a new, independent factual dataset, the following constructs the **reference** settings on the checked-out source. Use the recorded Python and offline model environment for comparable execution. Do not reuse retired studies. See the [factual worker](../../../scripts/swarm/round7_factual.py) for the exact dictionaries and the [archive verifier](../../../scripts/swarm/verify_round7.py) to check the original results without fitting.

```python
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

reference = UnifiedCausalPipelineV35(
    n_folds=5, n_fold_jobs=1, neural_device="cpu",
    use_neural_text=True, use_neural_numeric=True, use_neural_mil=False,
    use_centered_tensor=False, use_mkl_signed_interactions=False,
)
result = reference.fit_predict(study, seed=0)
result.validate(study.n_q, study.outcome_type, horizon=study.rmst_horizon)
```

The constructor alone defaults to automatic device selection and five parallel fold jobs. We pinned CPU and one fold worker in both methods, used fresh processes per study, and provided no prespecified strata. For adequate arm sizes the reference uses five outer folds. Small arms can reduce the number of folds or cause withholding. The [input contract](../../../oci/swarm_pipeline/schema.py) requires both arms. The treatment contrast is arm 1 minus arm 0.

Both settings use the same frozen TinyOncBERT pathway where applicable. Token pooling is a mean, long-note chunk pooling a maximum and the longitudinal setting is mean plus maximum. Neural numeric processing requires usable mentions. The trial did not fine-tune the encoder, use SPLADE, enable the multiple-instance learner or run an encoder ablation. Verify actual activation when using other cohorts or environments.

Only the candidate enables the six options below. All six remain **off by default**.

| Option | Intended role | Important limitation |
|---|---|---|
| [`use_phrase_adjustment`](adjustment.md) | Repeated phrases and products for assignment and pooled binary or continuous outcomes | Repeated wording can miss paraphrases. The RMST outcome model has no direct phrase expert. |
| [`use_phrase_transport`](transport.md) | Map unseen wording into the learned phrase basis using frozen embeddings | Requires phrase adjustment and the usual neural text pathway. Similarity is insufficient evidence of support. |
| [`use_sparse_prior`](noise_theory.md) | Add a sparse effect expert with shared prognostic adjustment | The gate may flatten an informative direction. Dense effects can remain difficult. |
| [`use_sparse_propensity`](tabular_sensitivity.md) | Add an assignment model for baseline measurements and products | Improving assignment prediction alone need not reduce treatment effect error. |
| [`use_joint_support`](support.md) | Check treatment availability across text and structured subgroups | Rare assignment and unavailable treatment can look alike. |
| [`use_followup_support`](followup.md) | Inspect timing of withdrawals and flag possible affected queries | Ties affect the reference distribution. Ambiguous histories can generate false alarms. |

Direct sparse effect regression, phrase balance and residual midpoint adjustment are off in both methods. A positive mixture coefficient can accompany very little variation in the final predicted contrast. The [theory checks](theory.md) give counterexamples to interpreting a gate or predictive gain as a guarantee of causal validity.

## Before interpreting a result

1. **Check the study design.** A valid timestamp does not establish that the contents were available when treatment was assigned. The shared schema accepts day zero. Round 7 used strictly earlier notes. Check copied text, manually supplied fields, repeated patients and the time at which results became known. For RMST, reconcile the horizon, event indicator and observed times before constructing the object. The worker imposes additional checks on the serialized payload. Ordinary calls to `fit_predict` bypass that worker.
2. **Check release status first.** In `result.extra`, `abstained` and `point_estimate_withheld` together indicate suppression. The arm arrays, effect, SE and interval must be missing. Check `abstention_reason`. An advisory with finite estimates counts as a release for safety and is excluded from primary accuracy comparisons. The [partial identification](estimands.md) diagnostics can include empirical bounds. Those bounds have no nominal confidence level.
3. **Separate population and query questions.** The ATE targets the context population. Its interval does not describe individual patients. The query arrays `mu0`, `mu1` and `cate` concern conditional means given the available history. Their average can differ from the population ATE. The coefficient `selected_alpha` measures the selected amount of variation. A closed gate can coexist with a biased ATE. Prognostic error and heterogeneous treatment effect error are separate.
4. **Check patient warnings by mechanism.** A false entry in `query_positivity_supported` flags treatment support. A true entry in `followup_unsupported_query_mask` flags follow-up. The scorer treats an unavailable mask as no warning for counting, which does not establish safety. An early exit can prevent a later check. The [finite search](support_order.md) can miss a real interaction even after the post-trial fixes.
5. **Examine uncertainty and failure paths.** Treat the nominal interval as a model-based estimate. Inspect [arm masses, effective sizes, influence values, targeting, sparse outcomes and boundaries](diagnostics.md). Check [shared implementation changes](auxiliary.md), warnings and any unexpected forest or encoder fallback. Predictive diagnostics and repeated-sample intervals require evidence on the intended population.

A study still needs defensible treatment and follow-up support, adjustment for common causes, well-defined interventions and transport assumptions for new histories. None follows from successful computation. These synthetic experiments cannot establish clinical validity.
