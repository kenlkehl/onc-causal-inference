# Using encounter histories in the swarm version of V3.5

The branch entry point is [UnifiedCausalPipelineV35](../../../oci/swarm_pipeline/unified_v3.py). This is the repaired V3.5 estimator. Round numbers identify development and evaluation cycles. The following settings make both the modality and the CPU execution policy explicit.

## Where the gap began

The swarm benchmark introduced `PatientHistory` in `336d7f04` with notes, labs, vitals and PROs. The move into `oci/swarm_pipeline/schema.py` in `1d0a2da3` retained those four streams. At the Round 8 starting revision `60fe614d`, the separate [longitudinal PFN](../../../oci/longitudinal/multimodal_pfn.py#L1201) already had a structured temporal encoder and [encounter code handling](../../../oci/longitudinal/events.py#L365). I found no call from the unified swarm estimator to that encoder. This looks like a gap at the original interface. I found no later commit removing encounters from that interface.

Round 8 adds dated records to the swarm schema and passes them through its own [fold-specific representation](representation.md). The full input can contain repeated visits, ties and missing code systems. The estimator learns features of that sequence including recency, relative position and persistence. Different sequences can map to the same features. This path does not train a visit transformer or import pretrained PFN weights.

## Supply the observation process

Use [PatientHistory and PatientEncounter](../../../oci/swarm_pipeline/schema.py) for both context and query patients. Join histories to patients before constructing the study, preserving row alignment across all modalities. Keep baseline manual covariates in the two manual matrices. This illustrative patient has labs, vital signs, a patient-reported score, a narrative and two dated encounters.

```python
from oci.swarm_pipeline.schema import PatientEncounter, PatientHistory, PatientNote

patient = PatientHistory(
    notes=(PatientNote(-19, "clinic", "Walking daily. Fatigue improving."),),
    labs={"hemoglobin": ((-58, 10.4), (-18, 11.2))},
    vitals={"pulse": ((-18, 84.0),)},
    pros={"fatigue": ((-44, 6.0), (-18, 4.0))},
    encounters=(
        PatientEncounter(-58, "clinic", ("D50.9",), ("99213",), available_day=-55),
        PatientEncounter(-18, "clinic", (), None, available_day=-16),
    ),
)
patient.validate()
```

The second visit has an observed empty diagnosis list and unavailable procedure data. For the entire stream, `encounters=None` means no access to the feed and `encounters=()` means an observed feed containing zero visits. These distinctions can be informative. They do not identify the reason for a gap.

A service date alone may predate coding. Only include values and missingness states knowable when treatment was chosen. The last availability time of a supplied record must lie between its service date and baseline. Omitting it asserts access at service. Day zero requires a known order within the day. A late finalized record cannot be passed just because service preceded baseline. Use a baseline snapshot of fields already available. Apply the same rule to corrections, backfilled narrative, labs, vitals and PROs. The [Parquet adapter](adapter.md) documents the external layouts and what upstream code must establish.

## Fit a new research study

```python
from oci.swarm_pipeline.unified_v3 import UnifiedCausalPipelineV35

def estimate(study, mode="off"):
    model = UnifiedCausalPipelineV35(
        n_folds=5,
        n_fold_jobs=1,
        neural_device="cpu",
        use_neural_text=True,
        use_neural_numeric=True,
        use_neural_mil=False,
        use_centered_tensor=False,
        use_mkl_signed_interactions=False,
        encounter_mode=mode,
        use_wide_screen=False,
    )
    return model.fit_predict(study, seed=0)

reference = estimate(study)
with_visits = estimate(study, "sequence")
```

Use a factual study with context treatment and observed outcome, plus unlabeled query rows. Use observed time, event status and horizon for restricted mean survival time. Do not put treatment, outcome, enrollment after baseline, administrative finalization after baseline, patient identifiers or simulator fields into any covariate. For each modality fix the observation window and eligibility before looking at outcomes.

The reference ignores encounters. Supplying a feed without setting a mode emits a warning. An explicit `"off"` is useful for matched comparisons. `"presence"` adds observation and utilization features. `"bag"` adds unordered code and setting information. `"sequence"` includes all three tiers, including order, recency and adjacent-date overlap. These bounded summaries can miss rare codes and different histories can map to the same vector. They do not use a learned visit encoder. The [representation note](representation.md) gives the feature definitions and pruning limits.

## What the fit does

1. The estimator checks the factual schema, resolves the frozen local clinical text encoder and prepares numerical mentions and history features. The [evaluation settings](../../../scripts/swarm/round8_factual.py) turn off sharp MIL, unfrozen fine-tuning and the experimental phrase, sparse, support and midpoint options. The ordinary V3.5 text path pools tokens by mean, chunks by maximum and notes by mean and maximum. Numerical note anchors complement the separate typed trajectories.
2. For each outer training set it learns a vocabulary, centers and scales the encounter columns and applies the same map to held-out and query patients. Explicit inner and deeper splits learn fresh encounter maps. The [split implementation](../../../oci/swarm_pipeline/encounter_splits.py) caches only identical ordered training sets within the current fit. Existing base-learner tuning can reuse its enclosing feature map. Some upstream text and numeric transforms retain their enclosing training map during tuning.
3. The resulting feature blocks are available to the common assignment, outcome, balancing and conditional-effect fits. Candidate-specific filters, shrinkage and gates can still remove their influence. The gated query rule may be constant even when an encounter feature improves adjustment. The population estimate uses held-out nuisance fits, with separate targeting and uncertainty calculations. Its value can differ from the average of the query contrasts.
4. The support screens use label-free context-wide features for descriptive groups. They use treatment or follow-up observations to diagnose gaps. Exact categorical scans keep native manual levels and defined encounter values before prediction scaling or clipping. Auxiliary regression and tree proposals retain their own numerical inputs. A follow-up failure can end a survival fit before treatment support is assessed. Treat an absent mask as an unperformed check.

## Inspect the result

Start with `result.extra["point_estimate_withheld"]`, `abstained` and `abstention_reason`. Suppression requires missing estimates and a reason. An advisory can accompany a point. The [protocol](protocol.md) counts finite advisories as releases for safety. Check the treatment support vector, the follow-up warning vector for survival, small-cell warnings and any identification bounds. A localized warning is an empirical flag. A clean screen cannot establish exchangeability or adequate support.

Use `result.extra["encounters"]` for separate absent, empty and populated feed counts, diagnostic widths and the outer training traces. Use `fold_activity` for widths actually attached and the separate inner map counts. The recorded number of available columns does not measure their predictive contribution. If the query feed is unavailable in a population where all training feeds were available, missingness can be outside the observed training support. Inspect the source and window by patient group. A model cannot recover unobserved histories simply from an availability indicator. Compare conditional targets on information actually available to the intended user.

The optional [wide screen](wide_method.md) is a separate experiment on manual inputs. It does not repair a missing feed. The Round 8 comparison never combines that option with the encounter intervention.

## Check for a new capture state

A treatment overlap diagnostic can stay quiet when a whole data feed disappears. In the [public deletion example](development.md), the model saw dated visits during training and none for any new patient. The following check uses the diagnostic counts and can also be run before fitting using the original histories.

```python
def new_encounter_states(result):
    counts = result.extra["encounters"]
    return {
        state: counts["query"][state]
        for state in ("missing", "empty", "populated")
        if counts["context"][state] == 0 and counts["query"][state] > 0
    }

new_states = new_encounter_states(with_visits)
```

A nonempty result warrants investigating source coverage, coding delays and the intended target population. This simple comparison does not detect changes within a state. For example, a site can have similar visit counts while excluding a procedure code system or using a different lookback period.
