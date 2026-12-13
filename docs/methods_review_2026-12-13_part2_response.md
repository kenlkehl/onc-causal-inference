# December 13 methods audit, part 2 — fixes and verification

## Decisions for the current runs

**Stream C production.** The history simulator, QC and writer fixes affect the
charts themselves. The production controller received the revised source before
its first generation request. No production corpus needed deletion or migration.
A run records the generator source digest, models and settings. Resume with
matching source and writer settings, even when the replica count changes.

**Inkling validation.** Keep the existing charts. The revised 16-token probe
passed on the live server with the run's configured template. Of 59,373 cached
validation replies inspected, none were blank or contained visible reasoning
markers. Seven had separate reasoning discarded by the client. The cache held
479 token-limit finishes, including possible repair attempts. These are request
counts. A chart's acceptance still depends on note and patient QC. The cache
contains cleaned responses and cannot establish what every raw reply contained.
The running renderer retains its original source snapshot. The new transport
checks apply to future launches from this checkout.

**Training.** The Round 1 preset uses partial observation as a robustness
experiment. The full chart determines the target. Deleting evidence can make
that target unidentifiable to the learner. The chart encoder can still receive
a gradient, while the tabular head is frozen on these studies. This choice
retains paired full and partial charts. An ablation with capture disabled is
needed to measure the effect on calibration.

## Findings and changes

| Audit items | Change |
|---|---|
| 1, 18 | Round 1 allocates 35% to pre-program note thinning and 15% of eligible studies to post-program capture. They cannot overlap. Fragmented practices vary drivers, signs and strengths. Profiling reproduces the draw. Inactive capture normalizes to zero on resume. |
| 2, 12 | A referral packet keeps every panel on the latest day of each feed. Redaction retains unrelated sentences and can repeat a prior functional score without a synthetic label. The benchmark ends on day −1 because within-day treatment order is unknown. |
| 3 | Method hashes cover distributed training, the multimodal prediction entry point, chart capture and documentation views. |
| 4 | Emergency visits have separate annual caps. Remote routine visits and calls are sparser, creatinine drift is bounded, and recent documentation features use a fixed one-year window. |
| 5 | Cohort and cancer draws select among eligible pools with capped weighting toward smaller pools. Split draws balance cohort counts before randomizing context and query membership. |
| 6 | Ambulatory capture removes acute encounters and linked lab and vital days. Draws retain all panels together. With workers enabled, a background thread prepares one study ahead per rank. Device projection remains on the training thread. |
| 7, 22 | Transport QC checks positive assertions, marker parsing accepts joined endings with two or three closing brackets, the CLI names both writers, and planned word counts reflect style. |
| 8–10 | Shard writes use file locks and repair interrupted JSON or UTF-8 tails. Blank replies retry and cannot poison caches. Replica counts are independent of writer identity. The VM warms each distinct model once and supervises each GPU independently. |
| 11, 21 | The reasoning probe rejects incomplete or tagged answers, including prompt-opened channels. Gateway cache reads and writes reject empty answers. Python render settings validate note types and lengths. |
| 13–15 | Each 30 charts includes all three styles in seeded ten-chart groups. Style instructions stay in the note prompt. The writer ceiling is 3,072 tokens. Completed shards flush independently. Pilot summaries report drop rates, repairs and API completion tokens by source. |
| 16, 20 | Scoring checks selected modality columns across files, warns only for active temporal encoding and computes overlap flags from exported float32 propensity scores. |
| 17, 19 | Large repeated sentence and numeric occurrences trigger chunked projection. Context and query temporal batches are independent. Prediction releases intermediate device tensors before cross-fitting. |

## Checks and remaining uncertainty

* Across 5,000 seeded draws using the planned 195,000 training patients and
  128 queries, 1,573 studies used one cohort (31.5%). Of 722 draws with over
  10,000 context patients, 221 used one cohort (30.6%). The two 25,000-patient
  questions supplied 2.82% of pooled rows. These are sampling checks before QC
  and program binding. Large single-cohort studies still rely on few questions.
* Across 600 simulated patients per history length, mean emergency visits in
  the last 90 days were 0.745, 0.775 and 0.708 for one, two and five years.
  Median prediagnosis calls were 2, 3 and 5. These are descriptive checks.
* A four-chart offline run on the shared filesystem wrote the second shard
  first, resumed with zero pending shards and recovered a cut UTF-8 record.
* The review used synthetic fixtures and visible validation responses. It left
  ongoing training, frozen libraries, sealed data and historical ledgers alone.
  Live B200 startup, GPU peak memory and the wall-clock benefit of prefetching
  at 20,000 patients remain unmeasured.

See the [Stream C operating notes](design_notes/stream_c_documentation.md) for
the sampling policy and generation commands.
