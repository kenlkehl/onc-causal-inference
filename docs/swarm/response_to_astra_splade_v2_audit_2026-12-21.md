# Response to Independent Audit of UnifiedCausalPipelineV35 and Clinical SPLADE v2

**Date:** 2026-12-21 · **Branch:** `swarm/bounds-and-hillclimb` · **Audited range:** `1add35f4` to `d177593e`

## Executive Decision & Honest Scope

We **agree** with Astra's core decision: **keep V3.5 research-only and keep Clinical SPLADE opt-in.**

Every code-level Critical, High, and Engineering finding in [independent_unified_pipeline_splade_v2_audit_2026-12-21.md](independent_unified_pipeline_splade_v2_audit_2026-12-21.md) has been fixed and verified against Astra's exact reproduction probes plus non-regression controls in [results_astra_splade_v2_audit_verification.json](results_astra_splade_v2_audit_verification.json) (strict RFC-8259 JSON).

We deliberately did **not** retrain the Clinical SPLADE v2 checkpoint weights (`artifacts/clinical_splade_v2_biomedbert`). Consequently, we distinguish strictly between:
1. **Immediate pipeline/inference fixes (live now):** §1.1, §1.2, §1.3, §3.2, §3.4, §4, §5 (JSON hygiene), §6 (typed comparators, curation reuse guard, strict withheld/bounds validation).
2. **Training-code fixes taking effect only on future training runs:** §2.3 (deterministic `PYTHONHASHSEED`-invariant collator & truncated-span alignment) and §3.1 (expanded weak-labeler assertion grammar).
3. **Accepted frozen-checkpoint limitations (unchanged without retraining):** §2.1 (cross-split boilerplate reuse in curated windows), §2.2 (synthetic mixture consistency vs. real clinical assertion adjudication), §3.1/§3.3 (frozen v2 weights on unseen elliptical/symbolic denial grammars), and §5 (single-cohort adaptive reuse). Our independent `hnscc_01` diagnostic showed that even noiseless oracle-label linear regression on all 19,266 lexical + SPLADE features peaks at `ITE R² = 0.142` (`r = 0.380`), indicating a frozen-encoder / patient-pooling representation bottleneck rather than a `p >> n` regularization limit; accordingly, rather than spending another multi-GPU pretraining cycle on SPLADE v2, our next research direction is a narrow cross-fitted MIL attention bottleneck over cached chunk embeddings.

---

## Section-by-Section Disposition

### §1.1 (Critical) — Early events concealing complete RMST follow-up loss
- **Diagnosis confirmed:** `_check_conditional_rmst_support_and_bounds` checked `n_cens >= 0.85 * n_leaf` against the *original* leaf size, so `k = 20, 40, 60` early failures at `t = 0.10` masked 100% censoring of the remaining risk set at `t = 0.20`.
- **Fix ([unified_v3.py](../../oci/swarm_pipeline/unified_v3.py)):** Evaluated censoring support strictly in the **evolving event-free risk set** (`n_ef_l = n_cens_l + n_risk_l`), explicitly separating exhaustion by observed events (`tail_width_l = km_hi - km_lo <= 1e-3 * H`) from censoring exhaustion (`n_cens_l >= max(min_n_ef, ceil(0.85 * n_ef_l))`, Bonferroni binomial tail against `p_arm_ef`), and fitting the depth-2 residual censoring tree on event-free subjects only (`ef_mask_a`). Failed-leaf diagnostics now report `n_event_free_oof`, `t_max_supported`, `unidentified_rmst_width`, and `pop_weight`.
- **Verification:** `risk0`, `risk15`, `risk20`, `risk40`, `risk60`, `risk80` all abstain with `insufficient_conditional_followup_support` (`ate = NaN`); the matched pure-event exhaustion control (`risk_all_events`, zero censoring) does **not** abstain (`abstained = False`, `ate = -0.0001`).
- **Remaining caveat acknowledged:** Checking marginal/low-cardinality covariates and shallow trees still cannot certify conditional support across arbitrary high-dimensional text subspaces.

### §1.2 (Critical) — Residual-confounding screen certifying false-sign standardized RMST bounds
- **Diagnosis confirmed:** Depth-3 tree partitioning (max 8 leaves) cannot resolve 16-cell 4-bit parity, and ExtraTrees `R² > 0.05` on treatment fails whenever propensity `R²` is small (`0.01` at `55/45`) yet strong outcome separation produces `+0.09` bias.
- **Fix ([unified_v3.py](../../oci/swarm_pipeline/unified_v3.py)):** Removed the approximate depth-3 tree partition and `R² > 0.05` screen completely. Standardized RMST sensitivity bounds are now emitted **only** when covariates resolve into **exact discrete design cells** (`<= 12` columns, `<= 4` unique values per column, `<= 64` unique covariate rows, zero partition approximation) with explicit metadata `certified_assumption_free: False`, `standardized_bounds_assumptions: "exact_cell_exchangeability_and_independent_censoring_within_cell"`, and `method: "exact_cell_standardized_rmst_sensitivity"`. For continuous or high-cardinality covariates, `ate_bound_low = None`, `ate_bound_high = None`, and only the assumption-free `manski_ate_bound` is emitted.
- **Verification:** On Astra's 16-cell 4-bit parity stress tests at both `80/20` and `55/45`, standardized sensitivity bounds are exact `[-0.005, +0.005]` (covering true `0.0`), with separate assumption-free Manski bounds `[-0.234, +0.771]` and `[-0.45775, +0.54725]`. On a matched continuous confounded RMST study (`bounds_cont`), `ate_bound_low = None` and only the valid assumption-free Manski bound `[-0.3594, +0.6659]` is returned.

### §1.3 (High) — Discontinuous 15% positivity gate cliff
- **Diagnosis confirmed:** The one-sided unrepresented-tail check required `share >= 0.15`, allowing fully treated 10% (`40/400`) and 14% (`56/400`) subgroups to slip through.
- **Fix ([unified_v3.py](../../oci/swarm_pipeline/unified_v3.py)):** Replaced the `0.15` prevalence cliff with an exact zero-counterfactual tail detector (`n_clip >= 15`, `share >= 0.03`, `opposite_arm == 0`, and exact binomial zero-probability tail `< 1e-4` under marginal arm prevalence), and exported `unsupported_mass_ctx`, `n_clipped_low_ctx`, `n_clipped_high_ctx`, `n_unsupported_queries`, and `unsupported_query_share` in `extra` on **every** fit (including non-abstained fits).
- **Verification:** `partial20` (5%), `partial40` (10%), `partial56` (14%), `partial60` (15%), and `partial64` (16%) all abstain with `treatment_positivity_violation` and exact `unsupported_mass_ctx` (`0.05..0.16`), while standard overlap controls (`law02_linear_conf_null`, `law04_rare_event_binary`, `law06_nonph_diff_censor_rmst`) do **not** false-abstain (`unsupported_mass_ctx = 0.0`).

### §2.1–§2.3 — Split overlap, synthetic mixture metrics, and `PYTHONHASHSEED` reproducibility
- **§2.1 & §2.2 (Accepted / documented):** Confirmed zero patient-group and row-ID intersections, and accepted Astra's finding of substantial boilerplate/window content reuse across partitions and the limitation that `mix_tok_acc = 0.991` measures synthetic mixture consistency rather than adjudicated natural-syntax assertion status. Any future encoder cycle will separate evaluation by duplication burden, reserve unseen source/template families, and freeze an immutable hashed evaluation suite before training.
- **§2.3 (Fixed in code for future runs — [clinical_splade_v2.py](../../oci/longitudinal/clinical_splade_v2.py), [run_clinical_splade_v2_a6000.sh](../../scripts/run_clinical_splade_v2_a6000.sh)):** Replaced Python's salted `hash(...)` in `_make_v2_sentence_collator` with deterministic SHA-256 seeding, aligned `mix_comp_indices` to spans visible inside `mix_max_len`, and exported `PYTHONHASHSEED=0` in the launcher script.
- **Verification (Probe D):** Independent subprocesses with `PYTHONHASHSEED=1` vs. `PYTHONHASHSEED=2` produced bit-for-bit identical 768-mixture tensor digests (`973411c8cc8ff665f265f9ca712d3bf67363664cb0a1bb3e2f1dc019afdbb710`).

### §3.1, §3.2, §3.3, §3.4 — Assertion grammar, chunk-boundary scope, and buried-sentence retention
- **§3.1 (Weak-labeler code fixed; frozen checkpoint NOT retrained — [clinical_splade_v2.py](../../oci/longitudinal/clinical_splade_v2.py)):** Upgraded `label_char_spans_assertions` to cover elliptical denial (`but not Y`, `, not Y`), signed ROS (`X (+), Y (-)`), colon yes/no (`X: yes. Y: no.`), modal uncertainty (`may/might/could have Y`), post-target `Y cannot be ruled out/excluded`, and abstention (`-100`) on `no change/worsening/progression in X`. Verified 7/7 in Probe E. **Important:** Because the v2 weights were not retrained, the frozen checkpoint itself still fails on those four unseen denial patterns (§3.1/§3.3).
- **§3.2 & §3.4 (Fixed live at inference — [clinical_splade.py](../../oci/longitudinal/clinical_splade.py), [neural_splade.py](../../oci/swarm_pipeline/neural_splade.py)):**
  - Added optional `pool_mask` to `BiomedClinicalSpladeModel.encode_splade_tokens` (BERT attends across full `attention_mask`; max-pooling aggregates only interior tokens where `content_mask & (pool_mask > 0)`).
  - Replaced blind 62-token raw slicing with **sentence-level chunking** (preserving colon-header/abbreviation continuity, with exact within-batch chunk deduplication and adaptive packing only when unique sentences exceed `max_chunks_per_note`) plus **core-margin overlapping sub-chunks** whenever a single unpunctuated run exceeds `inner_len`. Bumped `encoder_fingerprint` (`|ch=sc3`).
- **Verification (Probe F):**
  - Routine prose offsets `42..50`: **`27/27`** on every offset for both `chunk_overlap = 16` and `chunk_overlap = 12` (previously dipped to `21/27`).
  - Extreme unpunctuated filler offsets `40..50` **and** `55, 58, 60, 62, 65` (crossing the 62-token split): **`27/27`** on all 16 offsets (previously `1/27` at offset 43).
  - Buried-sentence retention: restored to **`1.00` (10/10) at `0.70x`** AND **`1.00` (10/10) at `0.55x`** (`falls_ratio = 1.000`, `falls_filler = 0.0`, `filler_fp = 0.20`). Both `0.70x` and `0.55x` assertions are now explicitly enforced in `tests/test_clinical_splade.py`.

### §4 (High) — Paired numeric layout binding & slash-notation reversal
- **Diagnosis confirmed:** `AST/ALT x/y U/L` reversed column identity (`(0, 1)` and `(1, 0)`), space-adjacent `ALT y U/L AST x U/L` dropped ALT to constant, `left lesion x mm and right lesion y mm` dropped below `0.70`, and space-padded slash separators (`left lesion x mm / right lesion y mm`) caused `_NO_TRAIL_DIV` to suppress the first unit.
- **Fix ([neural_numeric.py](../../oci/swarm_pipeline/neural_numeric.py)):**
  - Added strictly syntactic (zero-lexicon) `_expand_parallel_slash_pairs` (`L1/L2 v1/v2 [unit]` → `L1 v1 [unit], L2 v2 [unit]` for exact `k`-to-`k` distinct non-unit labels) and `_propagate_shared_head_trailing_unit` (propagating a trailing unit across parallel pairs sharing the exact same trailing alphabetic head noun, never firing on heterogeneous pairs like `"Grade 2, lesion 15 mm"` or `"ECOG 1, Hgb 12.1 g/dL"`).
  - Tightened `_NO_TRAIL_DIV` so space-padded clause slashes (`" / right"`, `" / ALT"`) preserve units while compound units (`ng/mL/hr`, `ng / mL / hr`, `mg/kg/day`, `mm/hr`, `cm2`) remain strictly excluded.
  - Updated `_encode_missing_splade_local` to split multi-slot clauses on punctuation, slashes, coordinating conjunctions (`and`, `vs`, `versus`, `while`), and space-separated left-labeled adjacent slots (`ALT [MASK] AST [MASK]`).
- **Verification (Probe H):** All **18/18** query layouts for **both** `AST/ALT` and `left lesion/right lesion` achieved exact `(1.0, 0.0)` and `(0.0, 1.0)` training-identity recovery (0 swaps, 0 drops) at **both** `sim_threshold = 0.70` and `0.35`.

### §5 & §6 — Strict JSON, typed comparators, curation reuse guard, and schema validation
- **§5 Strict JSON ([results_clinical_splade_v2_eval.json](results_clinical_splade_v2_eval.json)):** Sanitized all bare `NaN` values to RFC-8259 `null` (verified under `json.loads(..., parse_constant=...)`). Accepted §5's methodological critique on adaptive reuse and single-cohort interpretation.
- **§6 Typed comparators ([neural_numeric.py](../../oci/swarm_pipeline/neural_numeric.py)):** Added `comparator: str = "="` (`=`, `<`, `<=`, `>`, `>=`) to `_ParsedSpanMention` and `RawPatientMention`, tagged censored anchors as `<unit_family>:cens_lt` / `:cens_gt`, and updated `_units_compatible` so censored values (`Hgb <0.5 g/dL`, `Hgb >0.5 g/dL`) never merge with exact values or opposite censoring directions.
- **§6.1 Curation & training artifact guards ([clinical_splade_v2.py](../../oci/longitudinal/clinical_splade_v2.py)):** Added `_verify_curated_manifest_for_cfg` (validates `format_version`, `all_zero_verified`, `source_parquet`, `seed`, max lengths, all 6 partition quotas, and every shard's existence + SHA-256 digest) and cross-artifact `corpus_signature` + row-count verification in `train_clinical_splade_v2`. Verified in Probe I (stale manifest rejected; real manifest verified).
- **§6.2 Withheld & bounds validation ([schema.py](../../oci/swarm_pipeline/schema.py)):** Tightened `CausalPrediction.validate()` to require strict `NaN` (rejecting `±inf`) on withheld predictions and to verify finiteness, `lo <= hi` ordering, outcome-domain range (`[-1, 1]` binary, `[-H, H]` RMST), and consistency of `identification_bounds` with top-level bound fields. Verified in Probe I.

---

## Automated Regression Coverage

New permanent unit & integration tests added across [test_unified_v35.py](../../tests/test_unified_v35.py), [test_clinical_splade.py](../../tests/test_clinical_splade.py), and [test_neural_numeric.py](../../tests/test_neural_numeric.py) covering every repaired failure mode above, alongside the full targeted 8-file suite (`test_clinical_splade`, `test_unified_v35`, `test_neural_numeric`, `test_unified_v34`, `test_unified_v33`, `test_numeric_notes_transfer_eval`, `test_repeated_draw_eval`, `test_swarm_bench_v1`).
