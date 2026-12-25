# Round 8 independence and leakage checks

This public review covers the V3.5 baseline at `60fe614d` and the proposed encounter contract. It sets checks for launch. It does not certify a private design, fit or result.

## Before disclosure

- Give method developers and private designers separate fresh conversations and source exports. Share only the agreed interface, estimands and study requirements. Keep the private reviewer separate from method development. Before lock, route only commitments, administrative status or a veto through the coordinator. Keep designs, tests, observations, failure details, score expectations, logs and even tactical suggestions on their own side. Record each crossing and suspend the independence claim after accidental exposure. Shared accounts provide procedural separation. File hashes alone cannot establish who read what or exclude unlogged attempts.
- Record exposed material, invented fixtures, seeds, variants, failed checks and selection reasons. Review branches, thresholds, code lists and defaults for dependence on a particular case, generator formula, vocabulary, dimension or ordering. Require a general rationale and tests on unrelated inputs. The independent private review should check for the reverse dependency, including design changes or redraws selected for an estimator. Keep design calibration separate from scored draws.
- Freeze source inventories, worker imports, environment, encoder files, effective settings, seeds, all four modes and scoring code. Prespecify targets, contrasts, denominators, weights, uncertainty, gates and failure handling. Obtain the independent design commitment before disclosure. Verify both inventories and every subsequent change.

## Factual boundary

Use invented patients only. Check every supplied field against what was knowable before assignment, including delayed coding, corrected records, missingness flags and observation windows. Require finite service day ≤ availability day ≤ 0. Omitted availability attests knowledge at service. Day zero needs within-day justification. Exclude data whose absence can only be inferred after index. Review strings, dates, ordering and precision for identifiers, treatment or outcome hints and simulation labels. Anonymous column names and code syntax alone provide no such assurance.

Keep separate states for absent feed, observed empty feed, missing setting, unavailable code system and observed empty code list. The private reviewer should verify that the target conditions on observable histories and that informative recording, selection or changes in measurement do not silently invalidate adjustment. A predictive observation pattern can also introduce selection bias.

On public fixtures, check the following before launch.

| Check | Required evidence |
|---|---|
| Transport | Strict non-executable payload, exact nested keys, no unknown fields or query labels. Compare original stripped and reconstructed histories field by field in both cohorts, including tied visits, repeats, leading zeros and availability. Change each field and verify the raw identity changes. |
| Modes | Off ignores valid encounters. Presence is invariant to setting and code identities with availability and utilization fixed. Bag can use identities but is invariant to swapping content across dates with identical missingness. Sequence can distinguish that swap. All modes ignore record permutation and within-day order. Separate visits survive ties. |
| Isolation | Change one held-out row and check the corresponding training map and vocabulary. Separately, change one query and check all other predictions and context decisions. No training feeds means zero new columns even with populated queries. Limit warm starts to the same training rows and encoding within a job. State which nesting levels refit maps. |
| Activation | Verify missing, empty and populated counts separately in context and query. Reconstruct training counts by fold. Check actual attached widths by tier, zero-width reasons, pre-fit exits and post-fit withholding. Test with and without notes, numeric canonicalization, cached paths, encounters alone and alongside manual columns. Distinguish emitted columns from learner selection and paired prediction changes. |

The retired Round 7 reader recognized only notes, labs, vitals and PROs. Its receipts did not check encounter activation. V3.5 also rebuilds histories during note normalization and cadence removal, filters compact blocks and constructs separate support and balance inputs. Check each claimed path. Record which screens omit encounters. Keep the retired launch disabled.

## From launch to replication

Bind the full roster and mode schedule to one attempt with original, anonymous, payload and truth fingerprints. For each fit, start a fresh offline worker with verified minimal source, isolated caches and only one anonymous payload. Give all modes identical payload bytes. Exclude the scorer, generator and prior outputs. Verify imports, effective settings and input integrity after fitting. Test refusal of altered payloads, wrong methods, omitted jobs and duplicate outputs.

Freeze all prediction bytes, diagnostics, out-of-fold arrays, receipts, logs and failures before opening scores. Reconcile every scheduled cell, regenerate truth, independently recount paired losses and safety outcomes, and report missing pairs, withdrawals and deviations. Keep originals and document technical retries. A score-guided change consumes the evaluation.

Retire the suite after scoring. For a blinded replication, retain the locked method and analysis, commission independent unseen controls, check overlap, and issue a new suite identity, manifest, launch, output directory and prediction lock. Label archived replay and new draws from exposed mechanisms separately.
