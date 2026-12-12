# PFN evaluation bugs for implementation

Initial review at `eac3528`, paths rechecked at `df4ae1d` on 2026-12-11. All paths below are relative to the repository root. These are open findings. The reproductions used synthetic development examples. No sealed results were inspected.

Start with items 1–4 before scoring a round. Use temporary round fixtures and visible validation data for regression tests. Preserve the existing separation of predictions from oracle data. Leave ongoing training, frozen libraries, sealed data, historical results and preregistered endpoints unchanged.

## Before round scoring

### 1. Partial generation can be mistaken for a complete split

**Code inspection.** `oci/rounds/heldout.py` (`submit`, `generate`), `oci/rounds/evaluation.py` (`RoundRunKind.sources`, `evaluate_val`, `seal_run`), `oci/rounds/prereg.py` (`_split_block`, `part_b`) and `heldout_bench/program_draws.py` around lines 214–253.

Generating tabular and record cohorts in separate passes is intentional. A generation event for either part can satisfy the split check. The reader selects available manifests and nonempty sources, while preregistration counts all assigned specs. A tabular-only run can therefore appear complete. Once scored, the split cannot be completed through normal generation. On the reserve, existing standard draws can also conceal missing program draws.

Record submission checks required columns against their union. A combination can pass even if no eligible corpus supplies all the columns together. Generation skips incompatible corpora and reports unused programs without requiring resolution.

**Fix.** Share a completeness check across validation, preregistration and sealing, before prediction or a scored ledger event. Derive expected parts from the assigned specs and configured reserve arms. Reconcile them against generated parts, manifests, draw prefixes and actual program coverage. Account explicitly for incompatible programs and prespecified unusable contexts. Keep identities and diagnostics for blinded specs inside the appropriate trust boundary. Report safe counts outside it.

**Regression tests** in `tests/test_rounds.py` and `tests/test_rounds_heldout.py`

- A mixed split generated with only `--part tabular` fails the completeness check and can still be completed with `--part heldout`. A complete mixed split passes.
- A deliberately single-source split passes. Standard reserve draws alone cannot satisfy an assigned reserve record program.
- A spec with no compatible corpus cannot silently disappear. Legitimately skipped contexts remain accounted for without requiring every context size to be usable.

### 2. Secondary programs can enter primary tabular results

**Reproduced at schema validation.** See `docs/prior_rounds_challenger.md` around line 36, `oci/rounds/heldout.py` around lines 304–349, `oci/rounds/tabular.py` (`ORACLE_META_KEYS`, generation and oracle loading), and `oci/rounds/report.py` (`is_primary`).

The general schema permits secondary cells. A valid `secondary_latent` example with a hidden confounder and observed noise passed validation and was outside grammar support. The round novelty rule can accept such programs. Tabular export drops the cell, and reporting defaults a missing cell to primary. The record path rejects secondary programs much later in `heldout_bench/program_draws.py`.

**Fix and test.** Enforce `canonical["cell"] == "primary"` for both kinds at round and reserve submission, before novelty acceptance or slot consumption. Preserve the cell through tabular oracle metadata and scored records. Reject missing or invalid cell metadata on newly generated round data. Keep intentional secondary cells in other benchmark paths working. Test both secondary cell types, an otherwise eligible out-of-support primary program, and a primary metadata round trip.

### 3. Baselines drop informative missingness and can crash on zero features

**Reproduced.** In `oci/evaluation/cate_baselines.py`, `ContextPreprocessor.fit` filters value columns before constructing missingness indicators. A single column `[1, NaN, 1, NaN]` yields a matrix of shape `(4, 0)`. On a 400-row context with both outcome classes in both arms, the raw-X T-, R-, DR-learners and forest all raised zero-feature errors. With other features present, the indicator is silently lost.

**Fix and test.** Select varying masks independently of observed-value variance. Store their indices in the original feature space and apply context-fitted statistics at query time. Provide a deterministic intercept-only fallback when no usable values or masks remain. Cover the shared forest fitting path as well as individual fits. In `tests/test_cate_baselines.py`, verify one retained indicator for the example, stable query alignment with mixed columns, and finite constant predictions for entirely constant or entirely missing contexts.

### 4. Fixed leaf sizes prevent the main comparators from splitting

**Reproduced for the forest.** Check `benchmarks/prior_rounds/baseline_hparams_raw_x.json`, `benchmarks/baseline_hparams_explicit.json`, `oci/models/causal_forest_head.py` around line 482 and `oci/evaluation/cate_baselines.py` (`resolve_params`, `CausalForest.fit`).

With honest splitting, 45% subsampling and `min_samples_leaf=25`, a 200-row context supplies about 45 split-selection rows. Two leaves require 50. The forest cannot split at 50, 100 or 200 patients. The R- and DR-learner final boosting stages also require 100 rows per leaf before accounting for validation holdout.

Use this fixture with the raw-X forest and fit seed 1.

```python
import numpy as np
from oci.evaluation.cate_baselines import build_baselines, load_baseline_spec

x = np.repeat([0, 1], 100)
t = np.arange(200) % 2
y = x ^ t
y[::5] ^= 1
X = x[:, None]
X_query = np.array([[0], [1]])

spec, _ = load_baseline_spec("benchmarks/prior_rounds/baseline_hparams_raw_x.json")
for leaf in (25, 5):
    spec["learners"]["forest_leaf25"]["min_samples_leaf"] = leaf
    forest = next(b for b in build_baselines(spec) if b.name == "causal_forest_raw_x")
    print(leaf, forest.fit(X, t, y, seed=1).predict(X_query)["cate"])
```

The group effects are +0.60 and −0.60. The configured forest returned approximately +0.009 for both groups. Changing only the leaf size to 5 gave +0.614 and −0.600. The latter is a diagnostic setting.

**Fix and test.** Use the existing row-scaled parameter support and validate split feasibility over the configured context grid, including subsampling and early-stopping holdouts. Select settings only on visible validation data. Both files were marked `interim_untuned` and the round preregistration path checks hashes without requiring tuned status. Surface unresolved settings before sealing. Test that the crossover fixture produces distinct estimates in the correct order. Avoid requiring variation on genuine null data.

## Reporting and development evaluation

### 5. The training monitor uses a different definition of null heterogeneity

**Reproduced.** `causal_programs/program.py` (`_is_null_hte`) describes the effect on the link scale. `oci/tabular_pfn/training.py` (`evaluate_tabular`, around lines 445–457) uses that flag to group risk-difference errors and exclude studies from within-study correlation. A constant log odds ratio can produce varying risk differences. Clipping can do the same for additive effects.

Recreating the Round 1 monitoring episodes with 800 context and 128 query rows, 9 of 19 main and 9 of 21 small-P episodes flagged null had query risk-difference SD above `1e-4`.

**Fix and test.** For risk-difference diagnostics use the same query-truth SD, `NULL_TOL` and constant-prediction handling as `oci/evaluation/cate_metrics.py`. Preserve the structural flag separately. Test a constant log odds ratio with varying baseline risk, a constant risk difference, a zero effect and a collapsed predictor. Verify overall CATE RMSE and the training objective remain unchanged.

### 6. The multimodal development suite silently omits note features

**Code inspection.** `scripts/eval_multimodal_suite.py` (`run_multimodal_cohort_suite`, around line 529) passes `need_presence` but omits `need_note_meta`, `need_note_cadence` and `note_day_from_index`. Their defaults are false. The presence presets request a 26-column timeline and cadence block. Assembly silently skips it when `pre.x_note_meta` is absent.

**Fix and test.** Match the feature requirements in `oci/longitudinal/multimodal_pfn.py` and the reference adapter in `oci/evaluation/sealed_fm_methods.py` around line 291. Partition incompatible presets or fail clearly. Compare feature names, widths and values for the same dated records in both paths. Include legacy and presence presets. Missing required metadata should produce an explicit error.

### 7. The N5000 raw-note evaluator can use the wrong note representation

**Code inspection.** `scripts/eval_n5000_raw_notes.py` (`_feature_sig`, `_sig_tag` and the encoding call around lines 477–523) omits `note_chunk_tokens` from feature identity and encoding. The encoder defaults to legacy capped processing. The script also assigns every note an artificial 30-day interval ending on day zero, which can enter cadence features.

**Fix and test.** Include the note unit in feature identity and pass the configured chunk length to `encode_cohort_notes_and_numbers`. Separate incompatible encodings or reject mixed requests. Use verified pretreatment dates when available. If dates are unavailable, explicitly flag or skip timing-dependent evaluations. Test a long chart with both legacy and 64-token presets, irregular dates and missing dates.

### 8. Missing Stage-2 folds can leave uninitialized predictions in scored arrays

**Code inspection.** In `scripts/eval_n5000_raw_notes.py` around lines 832–904 a missing fold CSV causes `continue`. If any other fold exists, four `np.empty` prediction arrays are filled only for available folds and then frozen as full-cohort predictions. Unwritten values can be finite.

**Fix and test.** Preflight all expected folds per variant. A wholly absent optional variant can be skipped explicitly. Reject partial coverage before freezing or scoring. Initialize with NaNs, track assignment counts and require exactly one finite prediction per patient per output. Test a missing middle fold, duplicate coverage and a complete five-fold run.

### 9. Role summaries divide by the number of preprocessing configurations

**Code inspection.** In `scripts/eval_multimodal_suite.py` (`run_stage2_suite`, around lines 315, 358 and 407–425), `fold_data` is keyed by the small-P flag. Its length is one or two, even with five folds. Dividing accumulated probabilities by that length can produce probabilities above one and labels such as `5/1`. This affects role summaries.

**Fix and test.** Take the fold count from the selected model's fold list. Preserve the existing convention for features absent from some folds. With five folds and a constant per-fold probability of 0.8, the report should show 0.8 and `5/5` whether one or both preprocessing modes run. Check that all probabilities stay in range.

### 10. Record bootstrap loses the identity of a program reused across corpora

**Reproduced with synthetic score records.** `heldout_bench/program_draws.py` applies each compatible program to multiple patient worlds. In `oci/evaluation/heldout_data.py`, `dgp_key` includes the corpus. In `oci/evaluation/cate_metrics.py`, `_cluster_index` groups by patient world and then draw. The same program's draws in different worlds are resampled independently, which can make intervals for generalization across programs too narrow.

**Fix and test.** Preserve `dgp_program_sha256` as a separate grouping key for program-level uncertainty. Keep paired methods, repeated context sizes and shared patient worlds aligned. Distinguish the existing intervals conditional on a fixed set of programs from intervals covering program variation. Preserve the existing tabular and designed-draw behavior. In `tests/test_cate_metrics.py`, repeat seven distinct programs across 12 worlds, with three draws and six context sizes each. Give four programs skill +0.30 and three −0.25, with equal denominators. Verify that the program count stays seven and that duplicating identical draws cannot manufacture more independent programs.
