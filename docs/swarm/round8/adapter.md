# Round 8 external encounter adapter

`load_factual_study` in `scripts/swarm/eval_external_oci_cohorts.py` reads an optional
`encounters` column from single-file histories (`llm_eval`, `llm_complex`), episode
patient files (`heldout_val`), and narrative plus extracted-covariate files
(`example_multimodal`). Tabular-only sources do not supply encounters.

## Capture and timing

| Parquet value | Meaning in `PatientHistory` |
| --- | --- |
| No column, or a row with a null list | `encounters=None` means the feed is unobserved |
| Empty list | `encounters=()` means the feed was observed with zero visits |
| List of visit structs | One `PatientEncounter` per visit, including repeated visits on one day |
| Missing or null `setting`, `icd10cm`, or `cpt` | That field is unavailable for this visit |
| Empty `icd10cm` or `cpt` list | That system was observed with no listed codes |

For example, one patient could have the following two visits.

```json
[
  {"day_from_index": -12, "available_day_from_index": -8, "setting": "clinic",
   "icd10cm": ["A00.1", "A00.1"], "cpt": []},
  {"day_from_index": -12, "setting": null, "icd10cm": null, "cpt": ["00123"]}
]
```

The adapter preserves row order, ties, duplicates, case and leading zeros. A
same-day tie conveys no within-day sequence. Settings must be nonempty, printable,
trimmed strings. Each code must be a string of ASCII letters and digits with
at most one internal decimal point. Validation checks syntax only. Exclude
identifiers upstream. If an exporter uses an empty list for a missing feed, the
adapter cannot recover the distinction.

Every event in any of the five feeds requires a finite numeric
`day_from_index <= 0`, even for an empty note or panel. The optional
`available_day_from_index` is the latest time any supplied field became known.
It must fall between service and index inclusive. Omission or null attests
availability at service. Day zero attests availability before the decision.
Withhold later coding and billing information upstream. Availability is stored
on encounters and checked on all other events.

When included, `delta_years` measures elapsed time since the preceding **visible**
event in that feed. A first gap must be absent or null. Each supplied gap must
be finite, nonnegative and agree with the service-day difference using 365.25
days per year and a 0.0001-day absolute tolerance. A feed with any supplied
gap must be chronological. Otherwise order is unrestricted. Recompute or drop
gaps after filtering events.

## Projection and labels

The adapter inspects the Parquet schema before reading projected values. At least
one recognized feed is required on a history row source. In addition to the
three time fields above, event structs accept only the following fields.

| Feed | Fields |
| --- | --- |
| Encounters | `setting`, `icd10cm`, `cpt` |
| Notes | `text`, `note_type`, `event_type`, `title`, `note_title` |
| Labs | `panel`, `results` containing `component`, `unit`, `value` |
| Vitals | `weight_kg`, `temperature_c`, `systolic_mmhg`, `diastolic_mmhg`, `pulse_bpm`, `respirations_per_min`, `spo2_pct` |
| PROs | `instrument`, `recall_days`, `responses` containing `symptom`, `attribute`, `score` |

Unknown nested fields and nested objects in scalar slots fail before data
projection. Map source-specific fields upstream, including any availability
times on individual lab results or responses. For the legacy undated
`clinical_text` path, the source must attest the entire narrative and extracted
covariates are pre-decision. Its existing 14-day ordinal spacing is synthetic
and does not supply encounter dates. The adapter rejects extracted columns
named for the patient ID, treatment or outcome indicator, or a reserved
oracle field. It cannot verify the meaning of free text or arbitrary covariate
names.

For episode files the adapter filters labels to context IDs, checks one-to-one
alignment, then restores episode order. For single files it gathers context
labels by the same row indices as the baseline split. Arrow can decode shared
row groups internally. Only context labels reach Python. Use physically separate
files when storage-level isolation is required. All Stage 1 treatment indicators
reach `FactualStudy` without rounding or integer coercion.

## V3.5 mode selection

Loading the factual feed is independent of estimator mode. Leaving
`encounter_mode` unspecified preserves the V3.5 default of `off`. Use the existing
`--estimators` option with distinct aliases when comparing modes in an authorized
evaluation. Quote each specification so the shell preserves the ampersand.

```sh
--estimators \
  'oci.swarm_pipeline.unified_v3:UnifiedCausalPipelineV35?encounter_mode=off&_name=v35_off' \
  'oci.swarm_pipeline.unified_v3:UnifiedCausalPipelineV35?encounter_mode=presence&_name=v35_presence' \
  'oci.swarm_pipeline.unified_v3:UnifiedCausalPipelineV35?encounter_mode=bag&_name=v35_bag' \
  'oci.swarm_pipeline.unified_v3:UnifiedCausalPipelineV35?encounter_mode=sequence&_name=v35_sequence'
```

The adapter checks in `tests/test_round8_external_encounters.py` use temporary
invented Parquet files only. They verify factual conversion and label selection.
They do not score estimators or establish performance on a cohort.
