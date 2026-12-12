# Code & Methodology Review Handoff (`8bc347c..3755b61`, 2026-12-12 Part 2)

Audit of the 7 commits since the prior review (`b46dc5b`, `4cf4071`, `3a58ecf`, `f38b9fc`, `d3558ff`, `befd197`, `3755b61` on `feature/pfn-sealed-evaluation`). All paths below are relative to the repository root (`/data1/ken/pcori_dev/onc-causal-inference`). Inspection was strictly read-only on tracked source, configs, and docs; no sealed roots, oracle directories, or `/tmp/oci_rounds/` workspaces were accessed.

**Operational guardrails when fixing:** Leave ongoing training runs, frozen libraries (`round_01.json` and any frozen round), sealed data, and historical ledger entries untouched. Use temporary round fixtures, synthetic cohorts, and visible validation data for regression tests. Preserve the worker blinding firewall (`SCRUBBED_ENV`, `FORBIDDEN_MODULES`), `oci_prior_feedback_v1` allowlist, zero-oracle Stream C cache boundaries, and all checkpoint state-dict keys. Note that fixing `rich_cache.py` format changes (Items 2, 9, 10) should bump the rich cache format version or remain cleanly version-checked so stale caches fail fast with a clear rebuild message.

---

## Priority 1: Critical — Before Rendering `rich_records` or Running Stage-3 Stream C Training

### 1. Duplicate `_CLAUSE_BREAK` global in `synthetic_data/rich_records/qc.py` silently breaks `value_mentions()` (regression in `d3558ff`)
- **Locations:** `synthetic_data/rich_records/qc.py:55, 104, 423, 442`.
- **Cause:** Line 55 defines `_CLAUSE_BREAK = re.compile(r"[.;!?\n]")` for `value_mentions()` (`L104`). Commit `d3558ff` added a second module-global definition at line 423 (`_CLAUSE_BREAK = re.compile(r"[,:]|\bbut\b|\bhowever\b")`) for `negated()` (`L442`), silently overwriting the first regex at import time.
- **Reproduced impact:**
  1. Every colon-separated measurement fails extraction: `value_mentions("ECOG: 1")`, `value_mentions("Hemoglobin: 11.4")`, and `value_mentions("Creatinine: 1.4")` all return `[]` — causing false-positive `facts_present` failures **and** silently bypassing `unlisted_values` / `value_free_sections` checks on colon-formatted hallucinations.
  2. Sentence breaks (`.`, `;`, `!`, `?`, `\n`) no longer terminate `before`: `value_mentions("Hemoglobin is stable.\nHe walked 3 blocks.")` returns `[Mention(kind='lab', component='hemoglobin', value=3.0)]` — triggering spurious `unlisted_values` rejections and patient drops.
- **Fix:** Rename the line-423 regex to `_NEG_CLAUSE_BREAK` and update line 442 to use `_NEG_CLAUSE_BREAK`, keeping `_CLAUSE_BREAK = re.compile(r"[.;!?\n]")` exclusively for `value_mentions()`.
- **Regression tests (`tests/test_rich_records.py`):** Assert `value_mentions("ECOG: 1")`, `value_mentions("Hemoglobin: 11.4")`, and `value_mentions("Creatinine: 1.4")` extract the expected `Mention`s, and `value_mentions("Hemoglobin is stable.\nHe walked 3 blocks.") == []`.

### 2. Un-deduplicated `topk(max_pool=4096)` in `project_cached_sent_km()` causes boilerplate centroid collapse and severe `SentKM` train–eval skew
- **Locations:** `oci/longitudinal/mmai_v23.py:2190-2326` (`L2250-2275`, `L2278-2301`), `oci/longitudinal/rich_cache.py:415-417, 1186-1189`; contrast with live eval `oci/longitudinal/model.py:1021-1063` (`_fit_sentence_concepts`, `L1028`).
- **Cause:** At evaluation time, `_fit_sentence_concepts` operates on deduplicated unique chunk embeddings (`pool = ctx_sent.unique_embs.float()`), so any verbatim boilerplate or copied-forward section occupies at most **1 of 4,096** slots in `topk(dist, max_pool=4096)` and receives weight `1` in `mean_v`. In `rich_cache.py`, every chunk occurrence is stored un-deduplicated (`sent_embs`), and `project_cached_sent_km()` computes occurrence-weighted `mean_v` and runs `torch.topk(cand_d, max_pool=4096)` directly over raw repeated rows.
- **Reproduced impact:** `rich_records` repeats verbatim `BOILERPLATE` paragraphs (`compose.py:1540-1611`) and copied-forward history sections across dozens of notes per patient. At `N_ctx = 500..4000`, repeated boilerplate chunks that sit farther from the clinical-narrative `mean_v` exceed `4,096` total occurrences and fill **all 4,096 slots** of `pool_embs`, collapsing `SentKM` centroids onto a few identical boilerplate vectors (empirically verified: 500 patients × 40 clinical + 9 repeated boilerplate chunks collapsed all 64 `SentKM` columns to `1` unique constant column with `max_col_std = 0.0`). Even below full collapse, `mean_v` and centroid coverage are heavily skewed relative to live evaluation.
- **Fix:** Store split-level unique chunk embeddings (`unique_sent_embs.fp16.npy`) + per-unit integer IDs (`sent_emb_id.int32.npy`) in `rich_cache.py` (mirroring `SentenceBatch`, which also reduces cache disk/RAM footprint), and deduplicate context chunk IDs in `project_cached_sent_km()` (or deduplicate exact fp16 rows / unique IDs across chunks) before computing `mean_v` and `topk(max_pool=4096)`.
- **Regression test (`tests/test_rich_cache.py` / `tests/test_mmai_v23.py`):** Construct a 500-patient synthetic cache with 40 diverse clinical chunks + 9 identical distant boilerplate chunks per patient and verify `project_cached_sent_km()` produces the same unique-chunk centroids as `_fit_sentence_concepts()` without collapsing.

---

## Priority 2: High — Before Running `library optimize` for Round 2+

### 3. Screening collapses (`step_score -> None` for every proposal) whenever `mixture.p_le_5` or `mixture.p_le_10` is outside its band in coverage mode
- **Locations:** `oci/rounds/optimizer.py:98, 1127-1150, 1508-1509, 1544-1549, 1591-1608`, `benchmarks/prior_rounds/update_policy.json:113-126`.
- **Cause:** `SCREEN_SKIP = ("mixture", "realized", "stream_b", "stream_c")` skips `mixture` during screening, and line 1549 restricts `screen_policy = restricted_policy(policy, available)` (dropping `mixture.p_le_5` and `mixture.p_le_10` from `screen_policy["targets"]`). **However, line 1596 passes the unfiltered `goals["steps"][lab]` into `step_score()`**. Whenever `mixture.p_le_5` or `mixture.p_le_10` is outside its band in coverage mode (or any future feedback event targets a `SCREEN_SKIP` metric), `metrics.get(metric)` is `None` (`L1145-1147`), so `step_score()` returns `None` for **every proposal**.
- **Reproduced impact:** Confirmed directly against `update_policy.json` (`base_m["mixture.p_le_5"] = 0.01`, `base_m["grammar.effect_ge2"] = 0.15` -> `{'step_2pp': None, 'step_5pp': None}`). `ranked()` drops all proposals with `score is None`, generating zero joints, zero refinements, empty `shortlist` and `explore`, and silently exiting `keep_control` (`"no shortlisted proposal passed the exploration checks"`). Existing tests missed this because `unit_policy()`/`e2e_policy()` strip `mixture.*` from `policy["targets"]`.
- **Fix:** Filter `goals["steps"][lab]` during screening to `{m: g for m, g in goals["steps"][lab].items() if m in available}` (and in feedback mode, if any selected event lives in a `SCREEN_SKIP` layer, remove that layer from the screening skip tuple).
- **Regression test (`tests/test_rounds_optimizer.py`):** Run coverage-mode screening with the full `update_policy.json` targets when `mixture.p_le_5` is outside its band alongside a missed `grammar.*` target, and verify proposals receive finite screening scores and populate `shortlist`/`explore`.

### 4. `tie_order()` discards score differences on equal `size` (picking by random SHA-256) and has a 2-ULP IEEE-754 bias favoring `0.8` over `1.25`
- **Locations:** `oci/rounds/optimizer.py:642-645` (`change_size`), `1175-1187` (`tie_order`), `1608, 1627, 1646, 1662, 1678, 1743`; `benchmarks/prior_rounds/update_policy.json:285, 659-662`.
- **Cause:**
  1. Line 1184 selects `min(tied, key=lambda it: (float(it["size"]), it["content_sha256"]))` — omitting `float(it[key])`. Among any equal-`size` candidates within `practical_tie = 0.25` of `best`, score order is discarded and the winner is picked by lexicographically smallest `content_sha256` (effectively random).
  2. `change_size()` sums `abs(math.log(f))`. In IEEE-754 binary64, `abs(math.log(0.8)) = 0.2231435513142097 < abs(math.log(1.25)) = 0.22314355131420976` (strictly smaller by 2 ULPs, `5.55e-17`).
- **Reproduced impact:** Every `0.8` single-parameter move strictly beats every `1.25` single-parameter move within `0.25` score units (up to 1.25 pp on a 0.05-tolerance target), even when `1.25` has a better score; the same bias cascades to pairs (`(0.8, 0.8) < (0.8, 1.25) < (1.25, 1.25)`). Because `tie_order()` drives `joint_top`, refinement base, `shortlist`, `finalists`, and final confirmation `winner`, this distorts both search and winner selection.
- **Fix:** Quantize `change_size()` (e.g., `round(sum(abs(math.log(float(f))) for _, f in changes), 9)`) so reciprocal factors `0.8` and `1.25` have identical size, and sort by `(round(float(it["size"]), 9), float(it[key]), it["content_sha256"])`. Also consider whether `practical_tie` should apply only to final selection rather than screening `joint_top`/refinement.
- **Regression test (`tests/test_rounds_optimizer.py`):** Assert `change_size([("a", 0.8)]) == change_size([("a", 1.25)])`, and assert `tie_order` ranks a lower-scoring `1.25` candidate ahead of a higher-scoring `0.8` candidate (and ranks equal-size candidates by score, not hash).

### 5. Dead/shadowed `base.*` search parameters in `update_policy.json` against frozen `round_01.json`
- **Locations:** `benchmarks/prior_rounds/update_policy.json:452-487, 524-537`, `benchmarks/prior_rounds/library/round_01.json:1137-1284`, `oci/rounds/optimizer.py:554-588` (`parameter_space`), `1554-1584` (`propose`).
- **Cause:** In frozen `round_01.json`, all three regimes (`simple`, `medium`, `complex`) explicitly define all 6 role specs (`confounder`, `dual`, `modifier`, `prognostic`, `instrument`, `noise`). Consequently:
  - `base.roles.modifier.b` (`effect_roles`) is **100% shadowed in every regime**.
  - `base.roles.dual.b` (`effect_roles`) is **100% shadowed in every regime** — and is the *only* `dual` parameter in `update_policy.json`, making `dual` role counts unreachable in any regime.
  - `base.roles.confounder.b` (`confounder_roles`) is **100% shadowed in every regime**.
  - `base.expressions.op_alpha.mul` (`interaction_ops`) is shadowed by both `medium` (`L1223`) and `complex` (`L1279`), affecting only `simple` (`leaf_prior=(9, 1)`, 90% leaves).
  `parameter_space()` treats these as active, and `propose()` checks only `library_content_sha256(lib) == control_sha` (which changes even though the resolved per-regime sampling law is bit-for-bit identical to control).
- **Impact:** Wastes 2 screening proposals per dead parameter out of `max_proposals_per_step = 32`, leaves `dual` unsearchable, and puts exact-control no-ops into `singles` / `joint_top`. Existing tests only check against `default_grammar.json`, not `round_01.json`.
- **Fix:** (1) In `parameter_space()`, detect `base.*` paths overridden in every regime (reporting them in `absent` as `"shadowed in every regime"`) and/or deduplicate proposals by resolved per-regime grammar; (2) update `update_policy.json` (`effect_roles`, `confounder_roles`, `interaction_ops`) to target active regime paths (`regimes.{simple,medium,complex}.roles.dual.b`, `regimes.{medium,complex}.expressions.op_alpha.mul`, etc.).
- **Regression test (`tests/test_rounds_optimizer.py`):** Validate `update_policy.json`'s `parameter_groups` against `benchmarks/prior_rounds/library/round_01.json` and assert zero active parameters are 100%-shadowed no-ops.

### 6. Global `causal_programs.expr.OPS` pollution in `register_plugins()` breaks plugin isolation and can let a broken library pass `library freeze`
- **Locations:** `oci/rounds/optimizer.py:299, 455-475, 763-801, 1442, 1925`, `oci/rounds/cli.py:459-469`, `causal_programs/plugins.py:133-135`.
- **Cause:** `register_plugins(b)` loads every plugin directory in `b.plugins` (previous library + all folded specs, including excluded/deferred ones) into the process-global `causal_programs.expr.OPS` dict and never unloads them.
- **Impact:**
  1. **Load-order collision:** `write_bundle()` sorts `b.plugins` by `canonical_dir` (`"../burned/..."` sorts before `"../plugins/..."`). A folded spec defining the same `plugin.<stem>.<op>` with different bytes loads first and crashes `previous_library`'s plugin load (`OptimizerInputError`), or an excluded folded spec collides with and blocks a valid spec.
  2. **Cross-spec leakage & broken freeze:** Because all folded plugins stay globally registered in `OPS` during `build_replay()`, a folded spec declaring `plugin_ops: []` (or omitting a plugin) that references another spec's op passes `cp.validate(spec)` without adding that plugin to `lib["plugins"]`, succeeds at `jobs == 1` (polluted process) while crashing at `jobs > 1` (fresh worker processes), and even passes `library freeze` because `profile_readiness()` -> `optimizer.verify()` pollutes `OPS` right before `training_library(path)` (`cli.py:466`), only failing later when Stage-2/3 training loads the library in a fresh process.
- **Fix:** (1) Register `previous_library` plugins first; (2) validate each folded spec inside a scoped context with only `previous_library` + that spec's own plugin loaded (unloading afterward, as `state.plugins_loaded` does) and assert every custom op used by the spec belongs to `previous_library` or its own `entry["plugin_ops"]`; (3) restore/unload `OPS` in a `finally:` block around `run_pipeline()` (especially in `verify()`).
- **Regression test (`tests/test_rounds_optimizer.py`):** Test two folded specs with colliding `ops.py` op names (one excluded, one valid) and a folded spec using an undeclared op from another folded spec; assert the undeclared spec is excluded and `OPS` is clean after `verify()`.

### 7. `library optimize --round N --verify` permanently breaks once round N is frozen
- **Locations:** `oci/rounds/cli.py:611-612` (`export_optimizer_inputs`), `712-730` (`_stale_inputs`), `761-777` (`optimizer_verification`), `841-854` (`library_optimize`).
- **Cause:** `library optimize --round N --verify` calls `optimizer_verification()` -> `_stale_inputs()` -> `export_optimizer_inputs()`, which unconditionally raises `RoundsError(f"the {round_label(n)} library is already frozen")` at lines 611–612.
- **Impact:** Any post-freeze verification replay (`python -m oci.rounds library optimize --round N --verify`), explicitly documented in `docs/prior_rounds.md:408-409` and `docs/design_notes/pfn_prior_optimizer_plan_2026-12-12.md:34`, fails non-zero.
- **Fix:** Add `allow_frozen: bool = False` to `export_optimizer_inputs()` and `_stale_inputs()`, passing `allow_frozen=True` from `optimizer_verification()` (while keeping `False` for `library optimize` run mode and pre-freeze exports).
- **Regression test (`tests/test_rounds_optimizer.py`):** Freeze round 2 in a temporary fixture, then run `library optimize --round 2 --verify` and assert it exits `0` with `problems == []`.

### 8. `min_gain = 0.5` makes `step_2pp` mathematically unreachable in coverage mode for wide-tolerance targets
- **Locations:** `benchmarks/prior_rounds/update_policy.json:93, 105, 284`, `oci/rounds/optimizer.py:1204-1208`.
- **Cause:** `optimizer.objective.min_gain = 0.5`, while standing targets `grammar.ge4_inputs` (`L93`) and `grammar.zero_among_crossover` (`L105`) have `tolerance = 0.05` (with `standing_weight = 1.0`).
- **Impact:** Achieving the full `+2 pp` (`step_2pp`) goal yields a maximum objective gain of `0.02 / 0.05 = 0.40 < 0.50` — mathematically impossible to pass `judge()`. Moreover, any single-target shortfall `< 2.5 pp` outside its band can **never** pass even if a candidate brings it completely inside its band (`gain <= 0.49 < 0.50`).
- **Fix:** Either lower `min_gain` for coverage mode (or allow any candidate that reduces all standing distances to `0` with `gain > 0` to qualify), or tighten `tolerance` on those two standing targets so a `step_2pp` move clears `min_gain`.
- **Regression test (`tests/test_rounds_optimizer.py`):** Verify a candidate that moves `grammar.ge4_inputs` by `+2 pp` into its band can qualify in coverage mode.

---

## Priority 3: High — Before Next Stage-3 Multimodal Training / Rich-Records Generation

### 9. `project_cached_num_km()` diverges from online `fit_and_project_num_km()` (`NumKM` train–eval skew)
- **Locations:** `oci/longitudinal/note_numbers.py:1513-1624` (`L1571-1589`) vs `1400-1509` (`L1432-1454`), `oci/longitudinal/rich_cache.py:1193`.
- **Cause:** Online `fit_and_project_num_km()` deduplicates unique `[MASK]` anchor templates, weights each by `log1p(mention_count)`, selects the top `max_pool // 2` (`4096`) by support plus a strided remainder over unique templates, and fits **weighted** spherical k-means. Cached `project_cached_num_km()` uniformly strides over **raw un-deduplicated mention occurrences** and fits **unweighted** k-means (`weights=None`), weighting templates linearly by frequency.
- **Impact:** In `rich_records`, full imported lab tables with reference ranges appear 10–40× per patient and dominate `NumKM` centroids at the expense of once-per-chart clinical measurements (`age`, `height`, `weight_loss`, `ECOG`, staging), causing train–eval skew on the 128-d `NumKM` block.
- **Fix:** Store unique anchor embeddings + per-mention integer template IDs in `rich_cache.py` (mirroring `NumberMentionBatch`), and update `project_cached_num_km()` to aggregate counts per unique anchor and run `fit_and_project_num_km()`'s exact `log1p(count)` top-half + strided-remainder + weighted spherical k-means.
- **Regression test (`tests/test_rich_cache.py` / `tests/test_note_numbers.py`):** Assert `project_cached_num_km()` reproduces `fit_and_project_num_km()` centroids/outputs on a synthetic multi-patient cache with heavy repeated lab templates.

### 10. Stream C `obs_mode="longitudinal"` calls `StructuredTemporalEncoder` with `rows=None` (notes-only), contradicting `X_ctx` structured/presence features
- **Locations:** `oci/longitudinal/multimodal_pfn.py:4502-4533`, `oci/longitudinal/rich_cache.py:1220-1222, 1307-1311`, `oci/longitudinal/multimodal_pfn.py:1499-1512`; contrast with `oci/evaluation/sealed_fm_methods.py:524-543, 629-643`.
- **Cause:** 40% of Stream C episodes (`rich_longitudinal_prob=0.40`) populate `X_ctx`/`X_q` with the full 220-d structured summary + 64-d presence block (`n_struct_present == 4`), yet both `train_multimodal_pfn` (`L4508`) and `evaluate_on_rich` (`L1308`) unconditionally call `model.forward_notes_only_from_explicit(...)`, which calls `temporal_encoder(None, note_stream=...)`. Inside `_encode_chunk`, all 4 structured `EventTransformer` streams receive empty lists `[]`, `CrossModalTimeline` sees only notes, and `xm_vecs` computes `n_struct_present == 0`, directly contradicting `X_ctx`. Meanwhile `detach_head_now` is `False` on `obs_mode="longitudinal"`, so `tabular_head` updates on mismatched `(X_longitudinal, Z_notes_only)` pairs and `aux_z_loss` pushes notes-only `Z` to predict PRO/structured-driven mechanisms absent from notes.
- **Impact:** Train–eval skew on `heldout_bench` longitudinal cohorts (`MultimodalTabularPFNMethod` feeds real structured events into `temporal_encoder(rows, note_stream=...)`), while `StructuredTemporalEncoder`'s structured streams never train on `rich_records` trajectories.
- **Fix:** Store compact structured events (`labs`, `vitals`, `encounters`, `pros`) in the rich cache and route `obs_mode="longitudinal"` through `forward_multimodal_from_explicit(...)` (or, if structured events are intentionally omitted from the cache, do not pass `rows=None` + `aux_z_loss` on `obs_mode="longitudinal"`).
- **Regression test (`tests/test_rich_cache.py` / `tests/test_multimodal_pfn.py`):** Verify `obs_mode="longitudinal"` episodes supply non-empty structured events to `StructuredTemporalEncoder` with `xm_vecs` matching `X_ctx`'s structured modality presence.

### 11. `RichRecordsEpisodeStore.select_patients()` silently collapses `within_cohort_prob` to `scope="split"` whenever `n_ctx + n_q > cohort_size`, dropping `disease_0..7`
- **Locations:** `oci/longitudinal/rich_cache.py:966-994`, `oci/longitudinal/multimodal_pfn_presets.py:225-231`, `synthetic_data/rich_records/corpus.py:53`, `oci/longitudinal/multimodal_pfn.py:3966-3974`, `oci/longitudinal/rich_cache.py:1051`.
- **Cause:** `select_patients()` filters `cohorts_ok = [c for c, idx in self.cohort_to_indices.items() if len(idx) >= n_tot]`. Under `MultimodalTabularPFN_programs_round01` (`rich_min_context=120`, `rich_max_context=4000`, `rich_query_size=128`) and default `patients_per_cohort=500` (~450–500 after QC), `cohorts_ok` is empty whenever `n_ctx > ~372` (~68% of log-uniform draws), leaving only ~10% single-cohort training episodes (all confounded with tiny `N_ctx`) and **0%** single-cohort monitor episodes (`rich_eval_context=800` -> `n_tot=928`). Because `episode_columns()` unlocks `disease_0..disease_7` only when every patient is from one cohort, disease-specific features are dropped across ~90% of training and 100% of monitoring. Furthermore, if a future `stream_c.record_programs` entry references `disease_k`, startup validation accepts it (`documented_columns` includes `disease_0..7`), but `_program_outcomes` rejects it as `record_unreadable` on every multi-cohort episode.
- **Fix:** When drawing a single-cohort episode under `within_cohort_prob`, select a cohort first and cap `n_tot = min(n_ctx + n_q, len(pool))` (and/or generate larger cohorts where feasible); in `_program_outcomes()`, filter `record_programs` to those readable in `table` before sampling (falling back cleanly to `tabular_bound` when none are readable on a multi-cohort episode).
- **Regression test (`tests/test_rich_cache.py`):** On a 500-patient/cohort store with `n_ctx=800, n_q=128, within_cohort_prob=0.65`, verify single-cohort episodes still occur at the configured rate and unlock `disease_0..7`, and a `disease_0` `record_program` never causes episode skip storms on multi-cohort episodes.

### 12. `[Day -N]` note headers in `heldout_bench` leak into `NumKM` & `numeric_mention_count`, and `ChunkNumberSummary.encode_values()` clamps negative values to `0.0`
- **Locations:** `heldout_bench/scaffold.py:354-357, 1216, 1241-1249`, `heldout_bench/render.py:142`, `oci/longitudinal/note_numbers.py:54-90, 100-164`, `oci/models/htr_number_summary.py:127-134`.
- **Reproduced cause:** `heldout_bench` prepends `[Day -N] <Title>` (whereas `rich_records` has no `[Day -N]` prefix). `_excluded_spans()` does not exclude `[Day -N]` or `Day -N:`, so `extract_sentence_number_mentions("[Day -12] Oncology Progress Note")` emits `('[Day [MASK] ] Oncology Progress Note', (-12.0,))`.
  1. Because `NumKM` sorts centroids by descending context coverage (`note_numbers.py:1481-1482`) and `[Day [MASK] ] <Title>` occurs in ~100% of `heldout_bench` patients, synthetic day-header concepts crowd top `NumKM` columns at eval time while never appearing in `rich_records` training, and every note gains +1 spurious `numeric_mention_count`.
  2. `ChunkNumberSummary.encode_values()` clamps `values.clamp(min=0.0, max=HTR_NUMBER_MAX_VALUE)` (`htr_number_summary.py:128`). Empirically, `encode_values(tensor([-12.0, -3.5, 0.0]))` yields bit-identical embeddings (`max_abs_diff = 0.0`), discarding all negative clinical magnitudes (e.g., `"-3.5 kg"` weight change).
- **Fix:** Add regexes for `\[Day\s+-?\d+\]` and `\bDay\s+-?\d+:` to `_excluded_spans()` in `note_numbers.py` (note timestamps already flow via `day_from_index`), and preserve sign in `ChunkNumberSummary.encode_values()` (e.g., `log1p(values.abs())` + sign feature; guard backward checkpoint compatibility if changing input width, or use a signed transform `sign(v) * log1p(|v|)` keeping the exact feature width).
- **Regression tests (`tests/test_note_numbers.py`):** Assert `extract_sentence_number_mentions("[Day -12] Oncology Progress Note")` extracts `()`, and `ChunkNumberSummary.encode_values` distinguishes `-3.5`, `0.0`, and `+3.5`.

### 13. Comma-list `negated()` in `synthetic_data/rich_records/qc.py` over-suppresses contradiction checks on absent conditions (`d3558ff`)
- **Locations:** `synthetic_data/rich_records/qc.py:424-457`.
- **Reproduced cause:** When walking backward across comma-separated segments, if `segments[-1]` is empty or `<= 3` `_LIST_LEAD` words, reaching `i == 0` returns `True` if `re.search(cue, segments[0])` matches anywhere in `segments[0]`. Verified directly:
  - `negated("Patient is not married, lives alone.", start("lives alone")) -> True`
  - `negated("In no acute distress, type 2 diabetes mellitus and COPD.", start("type 2 diabetes mellitus")) -> True`
  - `negated("No drug allergies, walks with a cane.", start("walks with a cane")) -> True`
  - `negated("She does not smoke, COPD is mild.", start("COPD")) -> True`
- **Impact:** Hallucinated comorbidities/deficits placed after any unrelated negated lead clause silently evade `absent_conditions` QC.
- **Fix:** Require the negation cue in `segments[0]` to directly govern the comma-separated list (e.g., the tail of `segments[0]` after the cue must itself be a short noun/list item without an unrelated negated subject/verb like `not married`, `no acute distress`, `does not smoke`, `no drug allergies`).
- **Regression test (`tests/test_rich_records.py`):** Assert all 4 examples above return `False`, while true negated lists like `"Denies fever, chills, or weight loss."` and `"No history of diabetes, hypertension, or COPD."` return `True`.

### 14. Incomplete Fix #1 from `4cf4071`: `Composer._history()` can emit an empty `COPIED` section and crash corpus generation with `CodeBuiltError`
- **Locations:** `synthetic_data/rich_records/compose.py:303-309, 593-595`, `synthetic_data/rich_records/qc.py:468-469`, `synthetic_data/rich_records/corpus.py:153-155`.
- **Cause:** Unlike `_imp()` (`compose.py:315-318`), which returns `None` when `self.clean(text)` strips the entire section, `_history()` (`L303-309`) does not check for empty `cleaned`. On any cohort with e.g. `"rash"` in `outcome_terms`, a patient whose sole allergy is `("penicillin", "rash")` (~4.2% of patients) gets `allergies_text() -> self.clean() == ""` saved into `self.last["allergies"]`, emitting an empty `COPIED` section on note 2 -> `qc.code_problems` fails `copied_verbatim` (`"copied section allergies is empty"`) -> fatal `CodeBuiltError` crashing the corpus run.
- **Fix:** In `Composer._history()`, return `None` when `cleaned` is empty (and never store empty strings in `self.last[key]`; or fall back to `"No known drug allergies."` / omit the section).
- **Regression test (`tests/test_rich_records.py`):** Render a patient whose sole allergy is `("penicillin", "rash")` on a cohort with `outcome_terms=("rash",)` across ≥2 oncology notes and assert `code_problems()` is empty.

---

## Priority 4: Moderate — Optimizer Methodology, Blinding Hardening, Stream C / Tooling, & `4cf4071` Residuals

### 15. Designer sandbox omits `library_candidates/` from `denyRead` and denies writes to symlink paths instead of resolved cache targets
- **Locations:** `oci/rounds/barriers.py:104-106, 452-490, 524-547, 902-934`, `docs/prior_rounds.md:528-529`.
- **Cause:**
  1. `designer_denied_paths()` denies `env.feedback_dir` and `env.artifacts / "*" / "{test,val}"`, but omits `env.artifacts / "library_candidates"`. Because the designer's sandboxed Bash can read the main checkout (`cat-main-checkout-file`), it can read `<main_repo>/artifacts/prior_rounds/library_candidates/round_NN/{inputs,confirmation_*,libraries,override.json}`, violating `barriers.py:104-106` and `docs/prior_rounds.md:528-529`.
  2. `designer_settings()` (`L484`) puts the clone symlink `root / "artifacts" / name` in `denyWrite` instead of also adding `Path(os.path.realpath(root / "artifacts" / name))` (`<main_repo>/artifacts/rich_records_cache_*`), and `designer_probes()` has no read/write probe for linked rich caches. Additionally, `link_rich_caches()` (`L539`) skips `if src.is_symlink()`, silently omitting any host cache symlinked into `artifacts/`.
- **Fix:** Add `env.artifacts / "library_candidates"` to `designer_denied_paths()`, include resolved realpaths of linked caches in `deny_write`, add read/write probes for a linked rich cache in `designer_probes()`, and optionally allow symlinked caches in `link_rich_caches()` whose resolved target is outside sealed roots.
- **Regression test (`tests/test_barriers.py`):** Verify `library_candidates` is in `designer_denied_paths()`, resolved rich-cache realpaths are in `denyWrite`, and `selftest` probes both.

### 16. Scaling `base.effect_regime.crossover` drains `null`, colliding with the `grammar.intended_null` (`max_abs_change: 0.02`) guardrail
- **Locations:** `oci/rounds/optimizer.py:604-616`, `benchmarks/prior_rounds/update_policy.json:129-132, 290-301, 446-451`, `benchmarks/prior_rounds/library/round_01.json:775-780`.
- **Cause:** `apply_changes()` renormalizes the entire `base.effect_regime` vector (`{benefit: 0.35, harm: 0.20, crossover: 0.20, null: 0.25}`) when scaling `crossover`. At `1.25×`, `null` drops to `0.2381` (`Δ = -1.19 pp`, ~30% noisy rejection at screening $n=1500$ and ~56% 3-set confirmation pass); at `squared` refinement `1.5625×` (needed for `+5 pp` crossover), `null` drops to `0.2247` (`Δ = -2.53 pp`, **violating `max_abs_change: 0.02` in expectation**, ~1.9% 3-set pass).
- **Fix:** Support protected sibling keys on probability-vector parameter specs (e.g., `"hold_fixed": ["null"]` on `base.effect_regime.crossover`) so renormalization redistributes mass only among non-null regimes.
- **Regression test (`tests/test_rounds_optimizer.py`):** Verify scaling `base.effect_regime.crossover` by `1.25` and `1.5625` keeps `base.effect_regime.null` exactly unchanged while keeping the vector summing to `1.0`.

### 17. Confirmation underpowering for `effective.conf_ge4` (and `step_2pp`) across 3 independent sets, plus noisy `effective_draws = 150` screening
- **Locations:** `benchmarks/prior_rounds/update_policy.json:189-205, 251, 348-359, 666-675`, `oci/rounds/optimizer.py:1213-1217, 1542-1545, 1732`.
- **Cause:** `effective.conf_ge4` is estimated from `effective_draws = 500` (not `5000`). Requiring Newcombe 95% CI `lo > 0` on **all 3** confirmation sets (`diff SE ≈ 2.40 pp` at $p_0=0.15$) gives ~17% power for a true `+5 pp` shift and ~0.2% power for `+2 pp`. Even at `grammar_draws = 5000` ($p_0=0.20$), a true `+2 pp` shift has only ~33% power to pass all 3 sets simultaneously. During screening (`effective_draws = 150`), `effective.d_ge1` has `diff SE = 5.8 pp` vs a `5 pp` guardrail, falsely rejecting good candidates before exploration.
- **Fix:** Increase `effective_draws` for confirmation and screening (or pool confirmation draws for the Newcombe significance test while still requiring guardrails and positive direction on each individual confirmation set), and align `steps_pp` with minimum detectable effect sizes.

### 18. `apply_changes()` compounds base + inheriting-regime edits and logs stale pre-renormalization values in `decision.json`
- **Locations:** `oci/rounds/optimizer.py:591-639`.
- **Reproduced cause:**
  1. Lines 618–622 read `old = float(effective_value(g, path))` from the **mutated** `g` instead of original `grammar`. If a joint proposal edits both `base.X` and an inheriting `regimes.R.X` (`sorted()` puts `base.*` first), `regimes.R.X` is multiplied by `f_base * f_regime` (`1.25 * 1.25 = 1.5625`) while `records` logs `factor = 1.25`.
  2. Lines 604–616 log `value = vec[key]` immediately inside the loop; when two keys of the same probability vector (`base.link.cloglog`, `base.link.probit`) are edited together, the second renormalization shrinks the first, so `records[0]["value"]` (`0.180723`) disagrees with the final `round_NN.json` value (`0.176471`).
- **Fix:** Read `old` from the original `grammar`, batch all multipliers on the same probability vector before renormalizing once, and populate `records[i]["value"]` from the final `effective_value(g, path)` after all changes apply.
- **Regression test (`tests/test_rounds_optimizer.py`):** Test joint edits to `(base.X, regimes.R.X)` (no compounding) and `(base.link.cloglog, base.link.probit)` (every `record["value"]` equals the final grammar value and is order-independent).

### 19. `_identity_problems()` omits `round` and `stream_c.cache` checks; `load_bundle()` / `RunProfiler` resolve `rich_cache_dir` against `pr.REPO_ROOT` instead of `env.repo_root`
- **Locations:** `oci/rounds/optimizer.py:440-442, 1280-1301, 1337-1340`, `oci/rounds/cli.py:689`, `oci/rounds/profile.py:1891-1893`.
- **Cause:**
  1. `_identity_problems()` never verifies `data.get("round") == b.round`, nor `(data.get("stream_c") or {}).get("cache", {}).get("manifest_sha256") == (b.rich_cache or {}).get("manifest_sha256")` / `source == "multimodal_preset"` when `b.stream_c_active` and `"stream_c" not in skip`. A saved profile produced against a different valid rich cache passes verification/reuse.
  2. `cli.py:689` resolves relative `mm_preset["rich_cache_dir"]` against `env.repo_root`, whereas `optimizer.py:440, 1337` omit `root` (defaulting to `pr.REPO_ROOT`), diverging in separate worktrees/fixtures. Also `L441` allows `None == None` if a malformed bundle omits `manifest_sha256` when no cache exists.
- **Fix:** Check `round`, non-empty 64-hex `rich_cache.manifest_sha256`, and `stream_c.cache.source == "multimodal_preset"` in `_identity_problems()` and `load_bundle()`; resolve/pass the cache root consistently between `cli.py` and `optimizer.py`.
- **Regression test (`tests/test_rounds_optimizer.py`):** Verify `_identity_problems()` flags mismatched `round` and mismatched `stream_c.cache.manifest_sha256`.

### 20. `build_replay()` does not re-check carried-over `stream_c.record_programs` against new cache / `stream_c_active`, and skips `cell == "primary"` for `record` specs
- **Locations:** `oci/rounds/optimizer.py:737-741, 809-830, 886-888`.
- **Cause:** Carried-over `prev["stream_c"]["record_programs"]` are copied unconditionally without checking `set(record_requires(e["program"])) - documented` (so a cache schema change aborts the whole run with `review_required` instead of deferring the incompatible program) and remain enabled with `record_program_prob = 0.10` even if a later round sets `rich_prob == 0`. Line 810 checks `(program.get("cell") or "primary") != "primary"` only for `tabular` specs, not `record` specs.
- **Fix:** Re-check carried-over `record_programs` against `b.documented`, preserve/zero `record_program_prob` when `not b.stream_c_active`, and enforce `cell == "primary"` on both `tabular` and `record` folded specs.
- **Regression test (`tests/test_rounds_optimizer.py`):** Test carried-over `record_programs` with a dropped documented column, with `rich_prob == 0`, and a non-primary `record` folded spec.

### 21. Defense-in-depth blinding: `report.feedback_json()` stamps `"split": "test"` without verifying `summary["label"]` or `summary["round"]`
- **Locations:** `oci/rounds/report.py:443-453, 549-585`.
- **Cause:** Unlike `feedback_markdown()`, `feedback_json()` never checks `_section_role()` or `summary.get("round")`, so passing a `val` or `reserve` summary silently emits a schema-valid `oci_prior_feedback_v1` stamped `"split": "test"`.
- **Fix:** Raise `FeedbackError` in `feedback_json()` if `summary.get("label")` is present and `_section_role("", summary) != "test"`, or if `summary.get("round")` is present and `int(summary["round"]) != int(round_number)`.
- **Regression test (`tests/test_rounds_report.py`):** Assert `feedback_json()` raises `FeedbackError` on `val`, `reserve`, and wrong-round summaries.

### 22. `rich_note_presence_prob` is ignored as a probability (boolean `> 0` check hardcoded to 40%), and thinned Stream C episodes bind DGPs to unthinned `note_derived` columns
- **Locations:** `oci/longitudinal/rich_cache.py:1128-1129, 1157-1178, 1225`, `oci/longitudinal/multimodal_pfn.py:3582-3583, 3622-3623`, `oci/longitudinal/multimodal_pfn_presets.py:232`.
- **Cause:** The preset sets `rich_note_presence_prob: 0.35` and `train_multimodal_pfn`'s docstring states *"with probability `rich_note_presence_prob`"*, yet `rich_cache.py:1157-1163` only checks `> 0.0` and hardcodes 15% MCAR + 25% access collider = 40%. Furthermore, on thinned episodes (`kept is not None`), `obs_mode="documented"` hides the 9 `note_derived` columns (`L1225`), yet `_program_outcomes` (`L1178`) still lets DGPs read those 9 **unthinned** columns while every observed note channel reflects the **thinned** notes.
- **Fix:** Scale thinning probability by `note_presence_prob` (e.g., `if thin_u < note_presence_prob:` with 37.5% MCAR / 62.5% access collider split), and exclude `self.note_derived` from `col_idx` (or recompute them from `kept`) before `_program_outcomes` on thinned episodes.
- **Regression test (`tests/test_rich_cache.py`):** Verify thinning rate tracks `note_presence_prob` and thinned episodes never bind programs to unthinned `note_derived` columns.

### 23. `record_programs` binding checks `table` instead of bindable `columns`, allowing all-NaN or constant slots to silently zero out
- **Locations:** `oci/longitudinal/rich_cache.py:1032-1056, 1069`.
- **Cause:** `tabular_bound` programs only bind to `columns` (non-constant and `>= min_obs` finite), whereas `record_programs` (`L1051`) only checks `r in table`. Reading an unused `disease_k` slot (all-NaN when a cohort has `< 8` disease features) or a sparse/constant nullable column silently evaluates to all-zeros via `robust_scale`.
- **Fix:** Require every `col`/`level` reference of a `record_program` (via `iter_refs`) to be in `columns`, not merely `table`.
- **Regression test (`tests/test_rich_cache.py`):** Verify a `record_program` reading an all-NaN `disease_7` slot is rejected rather than bound to all-zeros.

### 24. Stage-3 CLI, tier registry, eval gating, and training-script preflight gaps
- **Locations:**
  - `oci/longitudinal/mmai_v23.py:3664-3692` (`evaluate` CLI): omits `check_v23_cache_note_units()`, `include_chunk_stream=bool(mm_m.feature_cfg.note_chunk_stream)`, and `note_type_vocab=mm_m.feature_cfg.note_type_vocab`, silently evaluating rich-preset checkpoints on legacy 16-d timelines with `chunk_embs=None` and unknown note types.
  - `oci/evaluation/tiers.py:51-62` & `oci/longitudinal/multimodal_pfn.py:3195-3198, 4155-4167`: `TrainingStream.seed_range()` raises `ValueError` for `"rich_records"` (registered in `benchmarks/pfn_tiers.json:22-29`), and `_rich_selection_seed()` bypasses `TierRegistry.episode_seeds()` / `max_studies=256`.
  - `oci/longitudinal/multimodal_pfn.py:4092, 4238, 4277-4288`: no validation that `v23_prob + rich_prob + multimodal_prob <= 1.0`, and `_run_dual_eval()` is gated strictly on `eval_studies > 0` (so `--eval-studies 0 --rich-eval-studies 32` silently skips `tab_ev`, `v23_ev`, and `rich_ev`).
  - `scripts/train_programs_round.sh:106-109, 196-238` & `oci/longitudinal/multimodal_pfn_presets.py:193, 214-220`: `CODE_PATHS` omits `synthetic_data/rich_records/contract.py` (hashed by `multimodal_pfn.py:5069`); pre-Stage-2 preflight checks neither `rich_cache_dir` nor `v23_cache_dir`'s `note_chunk_tokens` (risking failure after 45k Stage-2 steps); and `MultimodalTabularPFN_programs_round01` pairs a `max_sentences=320` v23 cache with `max_sentences=2048` / `min_chunk_retention=0.95` without checking v23 retention.
- **Fix:** Pass rich kwargs + cache-unit check in `mmai_v23.py evaluate`; add `"rich_records"` to `TrainingStream.seed_range()` and enforce `max_studies`; validate stream probabilities sum `<= 1.0`; gate `_run_dual_eval()` on any eval study count `> 0` (guarding `long_ev` on `eval_studies > 0`); add `rich_cache_dir`, `note_chunk_tokens`, and `contract.py` checks to `train_programs_round.sh`.

### 25. Incomplete Fix #18d from `4cf4071`: Tabular paired endpoints still emit `"programs": 0` in summary JSON
- **Locations:** `oci/evaluation/cate_metrics.py:646-648, 723-731`.
- **Cause:** `4cf4071` copied `program_key` (`dgp_program_sha256`) into `paired` rows (fixing `program_clusters` / `independent_programs`, so Markdown and `library optimize` are unaffected), but omitted `TABULAR_SPEC_KEY` (`dgp_spec_sha256`). Thus `"programs"` in summary JSON remains `0` for all tabular paired endpoints (`E2`, `G1`, `G2`) and `paired_differences`.
- **Fix:** Copy `TABULAR_SPEC_KEY` alongside `program_key` when constructing `paired` dicts in `paired_pooled_skill_difference()` and `paired_difference()`.
- **Regression test (`tests/test_cate_metrics.py`):** Assert tabular `paired_pooled_skill_difference()` and `paired_difference()` emit `programs == len(unique_specs) > 0`.

### 26. Residual from Fix #13 (`4cf4071`): `weight_loss` binary column is computed at unobserved day `0` while notes end at day `<= -1`
- **Locations:** `synthetic_data/rich_records/simulate.py:444-446`, `synthetic_data/rich_records/documented.py:80`, `heldout_bench/modalities.py:1046-1058`, `heldout_bench/scaffold.py:1058-1080`.
- **Cause:** `weight_loss` (`> 5%`) is evaluated on day `0`, whereas rendered notes end by day `<= -1` and evaluate `weight_loss` on note days. For a patient crossing 5% between `final.day` and day `0` (e.g., `4.9%` at day `-10`, `5.2%` at day `0`), `notes_only_world.parquet` stores `weight_loss_pct = 4.9` alongside `weight_loss = True` while every note shows/denies `<5%` loss.
- **Fix:** Evaluate `weight_loss` from the last documented pre-index weight (`<= -1`) consistently across table and notes.
- **Regression test (`tests/test_heldout_bench_records.py` / `tests/test_rich_records.py`):** Construct a boundary patient (`4.9%` at final note day, `5.2%` at day `0`) and assert table `weight_loss` agrees with `weight_loss_pct > 5` and note text.

---

## Priority 5: Low — Crash Hardening, Edge Cases, & Doc Drift

### 27. Edge cases & minor fixes
- **Uncaught crashes in `optimizer.verify()` (`oci/rounds/optimizer.py:1400, 1407, 1947`):** Wrap `json.loads` on `finalists.json` / `confirmation_k/lock.json` and `library_content_sha256(committed)` in `try/except (OSError, ValueError, KeyError, TypeError)` so corrupted files produce clean verification problems instead of tracebacks.
- **Optimizer signal & policy validation edge cases:**
  - `oci/rounds/optimizer.py:965`: include `row["simulator"]` in the probe grouping key (and `sig`) so two distinct simulators are not merged together.
  - `oci/rounds/optimizer.py:998`: check `entry["independent_programs"] >= min_programs` (matching `L1011`) instead of baked `not entry["too_small"]` so changing `weaknesses.min_independent_programs` applies consistently to G1/G2 regressions.
  - `oci/rounds/optimizer.py:1218-1225` & `oci/rounds/profile.py:2558-2559`: add and validate `functional_direction` (`"same" | "opposite"`) whenever an `event_specs` entry defines `functional` (currently hardcoded to same-direction; also note none of the 12 events in `update_policy.json` set `"functional"` yet).
  - `oci/rounds/profile.py:2592-2613`: validate confirmation seed sets are pairwise distinct and disjoint from `seeds.exploration`, and probe tolerances satisfy `min <= max`. (Consider also whether confirmation seeds should incorporate a round salt in later rounds to avoid multi-round overfitting to the same 3 seed sets.)
  - `oci/rounds/profile.py:2786`: pass `inapplicable_layers=inapplicable_layers(profile)` to `evaluate_targets()` in standalone `profile_library()` for consistency with `compare()` and `optimizer.evaluate()`.
- **Note / retention / CLI edge cases:**
  - `oci/longitudinal/note_numbers.py:652, 707`: `check_chunk_retention()` uses linear-interpolated `np.quantile(ret, 0.10)`. With 9/10 patients at `1.0` and 1/10 at `0.4`, `p10 = 0.94 < 0.95` fails closed even though **90%** of patients meet `>= 0.95`. Check `(ret >= float(min_retention)).mean() >= RETENTION_PATIENT_SHARE` (or `method="higher"`).
  - `oci/longitudinal/note_types.py:300-307`: filter empty-text notes (`[n for n in notes if note_text(n)]`) in `extract_rich_note_timeline()` to match `note_numbers.py` and `rich_cache.py`.
  - `oci/longitudinal/note_types.py:214-222`: in `note_type_index()`, if `event_type` is not in `V23_EVENT_TYPE_TO_CANONICAL`, check `NOTE_TYPE_TO_ID` and fall back to `classify_note_title(note_title(text))` instead of returning `-1`.
  - `oci/longitudinal/rich_cache.py:642-650`: guard `_event_times()` against empty `day` (`len(day) == 0`) to avoid a NumPy broadcast `ValueError`.
  - `synthetic_data/rich_records/cli.py:142, 172` & `corpus.py:70`: reject non-finite `--narrative-length-scale` / `--narrative-length-scale-type` (`not (math.isfinite(scale) and scale > 0)`) so `inf` doesn't crash later with `OverflowError`.
- **Doc drift:** Update `docs/design_notes/prior_rounds_protocol.md:63` (`A round` summary table, `Freeze` row) to mention the `library optimize` verification / `override.json` freeze gate (already documented in Deviations `L652-L656` and `docs/prior_rounds.md:361-364`).

---

## Prior Review (`4cf4071`) Verification Summary
- **15 of 19** items and **all 5** documentation mismatches from `docs/methods_review_2026-12-12.md` verified cleanly fixed.
- The **4 remaining exceptions** are captured above: **#1** (empty `COPIED` section crash — Item 14), **#13** (`weight_loss` day-0 boundary — Item 26), **#18d** (tabular paired `"programs": 0` — Item 25), and **#19** (followed by `d3558ff`'s `_CLAUSE_BREAK` & `negated()` regressions — Items 1 & 13).

## Key Invariants Verified Clean (Preserve During Fixes)
- **Optimizer worker blinding & firewall:** Subprocess strips `OCI_HELDOUT_ORACLE_ROOT` and `OCI_ROUNDS_WORKSPACE`, enforces `FORBIDDEN_MODULES` before/after execution, and never touches git, ledger, canonical libraries, or LLM APIs; `validate_feedback()` strictly allowlists `oci_prior_feedback_v1`; finalist locks, confirmation immutability, replay top-level mass conservation (`top_level_mass_moved = 0`), and `override.json` SHA-256 accountability are sound.
- **Stream C zero-oracle & profiler parity:** `rich_cache.py` never opens `oracle/` and rejects forbidden prefixes; `train` vs `monitor` splits are cohort-disjoint with even/odd seed separation; `oci/rounds/profile.py` shares `RichRecordsEpisodeStore.episode_mechanism()` directly with Stage-3 training.
- **Lossless chunking, note-type coverage, & sealed-tier leak safety:** Multi-window encoding in `note_chunks.py` is lossless; all `heldout_bench`, `rich_records`, and MMAI v23 note titles/types map cleanly to the 15 canonical types; `ChunkRetentionError.counts_message()` and `sealed.py` keep floats off sealed-tier consoles; backward checkpoint compatibility and micro-step mixing allocations (`v23=1, rich=2, mm=2, tab=3`) verify clean.
