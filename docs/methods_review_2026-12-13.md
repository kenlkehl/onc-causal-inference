# Historical Iterative Review (Antigravity / Gemini): Code & Methodology Audit (`3755b61..8813ede`, 2026-12-13)

> **Historical Iteration Record — Do Not Treat as Current Documentation or Open Issues**
> - **Reviewer:** Antigravity (Gemini), independent code & methodology audit pass 3 in the December 2026 iterative review-and-fix cycle (following `docs/methods_review_2026-12-12.md` and `docs/methods_review_2026-12-12_part2.md`).
> - **Reviewed Snapshot:** Commits `3755b61..8813ede` (line numbers verified against `HEAD = 6af0643`, 2026-12-13).
> - **Resolution Status:** Addressed in commits `2322ea0` (*"Fix PFN training, sampling and evaluation issues from the methods audit"*) and `fc9c557` (*"Break Stream-A vocabulary frequency ties by name"*); fixes verified in the subsequent pass (`docs/methods_review_2026-12-13_part2.md`).
> - **Purpose in Repository:** Archived as part of the development and audit trail; original review text is preserved verbatim below.

Audit of the 11 commits since the Part-2 review (`95c5b11`, `21ec21a`, `e23cde7`, `289f770`, `05ed0ea`, `21bcf73`, `97d08ca`, `f6766d8`, `dfa058d`, `6db8e2d`, `8813ede` on `feature/pfn-sealed-evaluation`; line numbers verified against `HEAD = 6af0643`). All paths below are relative to the repository root (`/data1/ken/pcori_dev/onc-causal-inference`). Inspection was strictly read-only on tracked source, configs, and docs; no sealed roots, oracle directories, or `/tmp/oci_rounds/` workspaces were accessed.

**Operational guardrails when fixing:** Leave ongoing training runs, frozen libraries (`round_01.json` and any frozen round), sealed data, and historical ledger entries untouched. Use temporary round fixtures, synthetic cohorts, and visible validation data for regression tests. Preserve the worker blinding firewall (`SCRUBBED_ENV`, `FORBIDDEN_MODULES`), `oci_prior_feedback_v1` allowlist, zero-oracle Stream C cache boundaries, and all checkpoint state-dict keys.

---

## Multi-GPU (`6db8e2d`) Assessment

The core `torchrun` implementation in `oci/tabular_pfn/distributed.py` is sound — **do not rewrite it into DDP**:
- Explicit gradient summation at the optimizer boundary (`TrainingGroup.sum_gradients`) avoids DDP autograd-hook deadlocks across Stage 3's per-episode head detaching, heterogeneous Stream A/B/C/tabular forwards, and skipped episodes, while keeping `grad=None` for globally unused parameters (preventing spurious AdamW weight decay).
- L2-SP `anchor_loss` runs once per replica *after* `sum_gradients` (`oci/longitudinal/multimodal_pfn.py:4935-4948`), episode worker pools use `spawn` under distributed execution (`oci/tabular_pfn/training.py:60-64`), `PCG64` advances deterministically on resume (`oci/tabular_pfn/training.py:809-810`), barriers pair 1-to-1 with a 2-hour NCCL timeout, and `--standalone` picks an ephemeral port.
- Empirically verified: `torchrun --nproc-per-node=2` with `num_workers=1` (`spawn`), `benchmarks/prior_rounds/library/round_01.json`, and `grad_accum_steps=1` (one idle rank) completed cleanly and exited `0`.

Only two targeted multi-GPU fixes are needed (Items 12 and 13 below): fixing the failing `test_torchrun_matches_single_process` thread mismatch under plain `pytest`, and balancing Stage-3 micro-step assignment across ranks to prevent `N=20,000` stragglers.

---

## Priority 1: High — Before Running `N = 20,000` Evaluation, Round Reporting, Stream-C Training, or Held-Out Note Rendering

### 1. Evaluation-time GPU VRAM & host RAM explosion at `N = 20,200` (5 compounding copies/leaks)
- **Locations:**
  - `oci/longitudinal/note_numbers.py:1028-1047` (`encode_cohort_notes_and_numbers`)
  - `oci/evaluation/sealed_fm_methods.py:134-216` (`merge_sentence_batches`, `merge_number_batches`), `263-383` (`precomputed_to`, `merge_precomputed`, `PatientEncodingCache`), `666-685` (`MultimodalTabularPFNMethod.features`)
  - `oci/longitudinal/multimodal_pfn.py:582-602` (`slice_sentence_batch`), `900-936` (`assemble_explicit_features_from_precomputed`)
- **Cause:** Five allocations compound at `N = 20,200` on rich LLM charts (`max_sentences=2048`, 64-token chunks → ~4M–8M unique chunks/corpus):
  1. `encode_cohort_notes_and_numbers` (`L1041-1047`) sets `sb_latest.unique_embs = sent_unique_embs` and `sb_latest.unique_texts = uniq_texts` (the patient's **entire** chart, not just the latest note).
  2. `PatientEncodingCache.encode_patient` (`L371`) calls `precomputed_to(pre, "cpu")`, which calls `move_batch()` independently on `sb_all` and `sb_latest` (`L291-292`), breaking tensor sharing and **doubling host cache RAM** across all 20,200 patients.
  3. `merge_precomputed` (`L311-312`) calls `merge_sentence_batches` twice — building 4M–8M-entry Python dicts, sorting millions of strings, and running `torch.stack` on millions of 1D tensors **twice** per cohort (plus `merge_number_batches` doing the same over millions of masked templates).
  4. `PatientEncodingCache.cohort` (`L382`) moves `sb_all`, uncompacted `sb_latest`, and `nb` onto GPU simultaneously in `float32` (only `note_stream` stays on host). Then `assemble_explicit_features_from_precomputed` calls `slice_sentence_batch(pre.sb_all, ...)` (`L903`) and `slice_number_mention_batch(pre.nb, ...)` (`L928`), allocating a **third** full GPU copy of sentence embeddings (and a second copy of `nb.unique_embs`) while `pre` stays alive. In addition, `L919-920` call `_project_sentence_maxsim(ctx_lat, centroids)` and `_project_sentence_maxsim(q_lat, centroids)` **without `block=block`** (default `block=0`), materializing unblocked `(U_lat, K)` / `(M_lat, K)` tensors on GPU.
  5. `MultimodalTabularPFNMethod.features` (`L673-685`) holds `pre` (with `sb_all`, `sb_latest`, `nb` on GPU) alive across `multimodal_pfn_learned_columns(...)`.
- **Impact:** ~25–55+ GB peak GPU VRAM during `N = 20,200` held-out featurization (tripping OOM on 24–48 GB GPUs and threatening 80 GB GPUs alongside model + temporal-encoder allocations), ~2× host cache RAM, and heavy per-cohort Python merge latency.
- **Fix:**
  1. Compact `sb_latest` in `encode_cohort_notes_and_numbers` to only the unique texts/embeddings referenced by `lf_idx` (remapping `lf_idx` to `0..len(used)-1`).
  2. Pass `block=block` at `oci/longitudinal/multimodal_pfn.py:919-920`.
  3. In `MultimodalTabularPFNMethod.features`, extract `note_stream = pre.note_stream` and drop `pre` (or clear `sb_all`/`sb_latest`/`nb`) immediately after `assemble_explicit_features_from_precomputed`, before calling `multimodal_pfn_learned_columns`.
  4. Keep `sb_all`/`sb_latest`/`nb` `unique_embs` on host (or cast to `float16` in `PatientEncodingCache` and move/project onto GPU in blocks, matching `rich_cache.py`), and replace `torch.stack` over millions of 1D tensors in `merge_sentence_batches`/`merge_number_batches` with `torch.cat` + index gather.
- **Regression tests (`tests/test_sealed_fm_methods.py` / `tests/test_multimodal_programs.py`):**
  - Assert `sb_latest.unique_embs.shape[0] <= len(set(sb_latest.flat_idx.tolist()))` on multi-note patients (and numeric parity with uncompacted `sb_latest`).
  - Assert `assemble_explicit_features_from_precomputed` passes `block=block` on `sent_latest_km` with exact parity between `block=0` and `block=MAXSIM_BLOCK`.
  - Assert `merge_sentence_batches` and `merge_number_batches` match exact output on multi-patient batches after replacing `torch.stack`.

### 2. Stream C `select_patients()` severely over-samples the single largest cohort and truncates large-`N` training & the `N = 20,000` monitor (`289f770`, `21bcf73`)
- **Locations:**
  - `oci/longitudinal/rich_cache.py:1055-1085` (`RichRecordsEpisodeStore.select_patients`), `1430-1504` (`evaluate_on_rich`)
  - `oci/longitudinal/multimodal_pfn.py:4083`, `4271-4318` (`_large_context_eval`), `4463-4493` (`_run_dual_eval`), `4498-4499`
  - `oci/longitudinal/mmai_v23.py:2909-2922` (contrast: pan-cancer fallback), `3470-3491` (`evaluate_on_v23`)
- **Cause:** With `within_cohort_prob = 0.65`, `select_patients` chooses `cohort:*` (50%) or `cancer:*` (50%), filters `eligible = np.flatnonzero(sizes >= n_req)`, and when empty falls back to `eligible = np.flatnonzero(sizes == sizes.max())` (`L1076-1077`) — never falling back to `"split"` unless `len(pool) < 2`.
- **Reproduced impact:**
  1. **Severe cohort-size skew & memorization:** Simulated across 50,000 draws with `n_ctx` log-uniform in `[120, 20000]` + `n_q = 64`:
     - On 80 variable cohorts `[500, 5200]` (geometrically spaced): **26.5%** of `cohort:*` draws silently truncate to `5,200`; the **single largest cohort gets 29.8%** of all `cohort:*` episodes (top 5 get **38.9%**), while the smallest gets **0.26%** (**115× skew**).
     - On 80 fixed-500 cohorts with typical 0–5 QC drops (1 cohort at 500, 79 at 495–499): that **one 500-patient cohort captures 75.0%** of all `cohort:*` training draws (vs **0.32%** average for the other 79 — a **234× skew**) and **100%** of `eval_context = 800` `cohort:*` monitor draws.
  2. **Truncated `N = 20,000` training & monitor:** Unlike `mmai_v23.py:2909-2922` (which falls back to `"pan_cancer"` when no single cancer holds `n_tot`), ~65% of large-`N` Stream-C draws shrink to `max_cohort_size` or `max_cancer_size`. On the ~8-cohort `monitor` split, `_large_context_eval` (`N=20,000`, `4` studies) collapses most episodes to the single largest monitor cohort/cancer.
  3. **Four secondary `_large_context_eval` defects:**
     - `multimodal_pfn.py:4278, 4298` reuse `_rich_selection_seed()` / `_v23_selection_seed()`, giving the 4 large-context studies identical seeds to studies `0..3` of the `N=800` monitor (unlike Stage 2's disjoint `LARGE_CONTEXT_MONITOR_SEED_OFFSET = 384`).
     - `multimodal_pfn.py:4083` only loads `v23_val_store` when `v23_eval_studies > 0` (unlike `rich_val_store`, `L4173`, which checks `rich_eval_studies > 0 or eval_large_studies > 0`). If `rich_val_store is None`, `v23_eval_studies == 0`, and `eval_large_studies > 0`, `any_eval` is `True` (`L4499`) yet `_large_context_eval()` silently returns `None`.
     - `evaluate_on_v23` (`mmai_v23.py:3470-3491`) omits `"mean_n_ctx"`, so `metrics.jsonl` logs `eval_large_context_size: 20000` with `eval_large_mean_n_ctx: null` even when clamped to v23 validation size.
     - `_run_dual_eval` (`multimodal_pfn.py:4463-4493`) never formats `eval_large_*` into the stderr summary line.
- **Fix:**
  1. In `select_patients()`, fall back to `"split"` whenever `not len(eligible)` (matching `mmai_v23.py`'s pan-cancer fallback), so large-`N` requests (`N=20,000`) actually achieve `N=20,000` and a single largest cohort never absorbs out-of-range draws.
  2. Eliminate size-conditioned skew among eligible cohorts: either (a) draw scope/cohort first and cap `n_ctx` (or reject/resample) according to a balanced schedule, or (b) weight each eligible cohort inversely by its eligibility probability across `[rich_min_context, rich_max_context]` (keeping within-cohort sampling near-uniform across cohorts when `n_req` fits).
  3. Use a disjoint seed offset for `_large_context_eval` (validating against `TierRegistry`), load `v23_val_store` when `(v23_eval_studies > 0 or eval_large_studies > 0)`, return `"mean_n_ctx"` from `evaluate_on_v23`, and print `eval_large_cate` / `eval_large_mean_n_ctx` in `_run_dual_eval`.
- **Regression tests (`tests/test_rich_cache.py`, `tests/test_multimodal_programs.py`):**
  - On a fixed-500 store with 1 cohort at 500 and 10 cohorts at 496, assert `select_patients(n_ctx=800, n_q=64)` falls back to `"split"` (not 100% on the single 500-patient cohort) and achieves `len(sel) == min(864, num_patients)`.
  - On a variable-size store, assert max-to-min cohort draw ratio stays bounded rather than >100×.
  - Assert `_large_context_eval` uses seeds disjoint from the `N=800` monitor and returns finite `mean_n_ctx` on both rich and v23 stores.

### 3. `oci/rounds/report.py` lower-inclusive `n_ctx_bucket` creates an un-bootstrappable singleton `heldout:n:20000` bucket, 2× double-counts intermediate-pool worlds, and corrupts `in_prior_gap` (`21bcf73`)
- **Locations:** `oci/rounds/report.py:108` (`N_CTX_BUCKET_EDGES`), `120-127` (`n_ctx_bucket`), `301-309` (`summarize_round`), `340-349` (`in_prior_gap`), `388-390` (`GAP_NOTE`). Contrast with `oci/evaluation/sealed_report.py:56, 71-83` (`CONTEXT_SIZE_EDGES`, `context_size_label`) and `heldout_bench/registry.py:61-88` (`POOL_RANGE`, `CONTEXT_SIZES`, `cohort_sizes_for_pool`).
- **Cause:** `n_ctx_bucket(n)` computes `max((e for e in (50, 100, 200, 400, 800, 2000, 5000, 10000, 20000) if e <= n), default=n)` — lower-inclusive `[e, next_e)` buckets — directly opposite `sealed_report.py`'s upper-inclusive `(lo, hi]` buckets (`n801-2000`, `n2001-5000`, `n5001-10000`, `n10001-20000`).
- **Reproduced impact (verified against `heldout_bench/registry.py` pool schedules):**
  - **Singleton `heldout:n:20000` bucket (zero CIs/p-values):** Both `validation` (8 pools) and `test_iid`/`test_shift` (12 pools) have only **1 patient world** with `pool == 20000`. Because `1 < MIN_BOOTSTRAP_CLUSTERS (2)` (`oci/evaluation/cate_metrics.py:86`), every cluster-bootstrap CI and p-value in `heldout:n:20000` is `None` (`—`), and for designed draws `program_clusters == 1` so `program_ci_*` is also `None`.
  - **2× double-counting of intermediate-pool worlds:**
    - `validation`: `n:2000` has **10 cohorts from 8 worlds** (2 worlds counted twice: both their `n=2000` grid cohort and their full-pool cohort `2780`/`3860`), `n:5000` has **7 cohorts from 5 worlds** (2 double-counted: `5370`/`7460`), `n:10000` has **5 cohorts from 3 worlds** (2 double-counted: `10360`/`14390`).
    - `test_iid`/`test_shift`: `n:2000` has **16 cohorts from 12 worlds** (4 double-counted), `n:5000` has **10 cohorts from 7 worlds** (3 double-counted), `n:10000` has **7 cohorts from 4 worlds** (3 double-counted).
  - **Corrupted `in_prior_gap` contradicting `GAP_NOTE`:** Line 345 reads `groups[f"{source}:n:{n_ctx_bucket(size)}"]`. For `MultimodalTabularPFN_programs_round01` (`eval_context_size=5000`), `in_prior_gap` compares in-prior `N=5000` against `heldout:n:5000`, which mixes `N ∈ {5000, 5370, 7460}` (and double-counts the `5370`/`7460` worlds), contradicting `GAP_NOTE` (`L388-389`: *"this split's cohorts of that context size only"*).
- **Fix:**
  1. Switch `n_ctx_bucket` (or slice labels) to upper-inclusive `(lo, hi]` buckets matching `oci/evaluation/sealed_report.py:context_size_label` (`n100`, `n200`, `n400`, `n800`, `n801-2000`, `n2001-5000`, `n5001-10000`, `n10001-20000`), so every world contributes at most one cohort per draw per bucket and the top bucket pools 3 worlds on `validation` / 4 worlds on `test`.
  2. Compute `in_prior_gap` directly over exact `int(r["n_ctx"]) == int(size)` primary cohorts (explicitly noting bucket fallback only if no exact-size cohorts exist).
- **Regression tests (`tests/test_rounds_report.py`):**
  - Generate cohort records over `geometric_pool_sizes(8, 2000, 20000)` and `geometric_pool_sizes(12, 2000, 20000)` via `cohort_sizes_for_pool`; assert zero world double-counting in any `n:` bucket, >= 3 worlds in the top bucket (non-`None` bootstrap CIs), and `in_prior_gap` matching strictly `n_ctx == eval_context_size`.

### 4. `heldout_bench/transport.py` (`skip_reasoning`, `f6766d8`): silent permanent caching of empty/reasoning-only completions & incomplete reasoning stripping
- **Locations:** `heldout_bench/transport.py:51-53` (`THINK`, `SKIP_REASONING_FIELDS`), `82-83` (`clean_text`), `142-160` (`OpenAIChatClient.__post_init__`, `_extra`, `_messages`, `describe`), `210-234` (`complete`); `tests/test_heldout_bench.py` (no tests for `skip_reasoning`).
- **Cause:**
  1. **Silent cache poisoning on empty/reasoning-only replies (`L224-231`):** `record["text"] = clean_text(choice["message"].get("content") or "")` coerces `content: None` into `""` and writes it permanently into `RequestCache` without inspecting `choice["message"].get("reasoning_content")` / `reasoning` or raising. If a server runs `--reasoning-parser`, ignores vLLM's `continue_final_message`/`add_generation_prompt`, or exhausts `max_tokens` inside reasoning, every empty reply is cached permanently as valid `""`, burning repair retries and silently dropping patients.
  2. **Incomplete reasoning-tag stripping (`L51, L82-83`):** `THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)` misses: (a) completions where the chat template placed `<think>` in the prompt so output starts mid-thought and only emits `...</think>` (leaking the entire reasoning trace into the clinical note); (b) unclosed `<think>...` truncated at `max_tokens`; and (c) Harmony-style `<|channel|>analysis...<|message|>` traces.
  3. **Missing input/server guards & zero unit tests:** `_messages()` unconditionally appends `{"role": "assistant", "content": ""}` without asserting `bool(messages) and messages[-1].get("role") != "assistant"`, `__post_init__` does not copy `extra_body`, `check_writer` only runs `GET /models` (never probing `skip_reasoning`), and `tests/test_heldout_bench.py` has no coverage of `skip_reasoning`, `extra_body`, or `describe()`.
- **Fix:**
  1. In `complete()`, raise an error (without writing to `RequestCache`) if `record["text"] == ""` and (`choice["message"].get("reasoning_content")` or `choice["message"].get("reasoning")` or `completion_tokens > 0`), or when `skip_reasoning=True` and non-empty `reasoning_content` is returned.
  2. Extend `clean_text()` to strip leading `.*?</think>`, unclosed `<think>.*$`, and `<|channel|>analysis...<|message|>` prefixes.
  3. Validate `bool(messages) and messages[-1].get("role") != "assistant"` in `_messages()`, defensively copy `extra_body` in `__post_init__`, and add a lightweight 1-token probe on startup when `skip_reasoning=True`.
- **Regression tests (`tests/test_heldout_bench.py`):** Test `skip_reasoning` payload fields, cache-key separation vs `skip_reasoning=False`, conflict rejection against `extra_body`, `describe()`, refusal to cache empty/reasoning-only responses, and `clean_text()` on closing-only `...</think>`, unclosed `<think>...`, and Harmony channel prefixes.

### 5. Part-2 Item 12 (unfixed): `ChunkNumberSummary.encode_values()` still clamps negative numbers to `0.0`
- **Locations:** `oci/models/htr_number_summary.py:127-134` (`ChunkNumberSummary.encode_values`).
- **Cause:** `21ec21a` did not touch `htr_number_summary.py`. Line 128 still runs `torch.log1p(values.clamp(min=0.0, max=HTR_NUMBER_MAX_VALUE))`, silently collapsing all negative clinical measurements (e.g., weight loss `-3.5 kg`, base excess `-6`, negative troponin/lab deltas) to `0.0`.
- **Fix:** Use a signed log transform (`torch.sign(v) * torch.log1p(v.abs().clamp(max=HTR_NUMBER_MAX_VALUE))`) — or append a sign feature alongside `log1p(|v|)` — without breaking existing checkpoint input widths (`features` keeps the same `(M, 1 + 2 * num_freqs)` shape if `signed_log` replaces `log_value`, keeping weights 100% compatible for non-negative inputs while distinguishing negative values).
- **Regression test (`tests/test_htr_number_summary.py` or `tests/test_multimodal_programs.py`):** Assert `encode_values(torch.tensor([-3.5]))` differs from `encode_values(torch.tensor([0.0]))` and `encode_values(torch.tensor([3.5]))`, while non-negative inputs remain exact.

### 6. Part-2 Item 12 (incomplete): Held-out body `- Day -N:` timeline bullets still leak into `NumKM`
- **Locations:** `oci/longitudinal/note_types.py:229-256` (`strip_day_marker`, `strip_note_day_markers`), `heldout_bench/scaffold.py:1211-1253` (`recent_encounters_text`, `oncologic_history_text`), `oci/longitudinal/note_numbers.py:54-90`.
- **Cause:** `strip_day_marker()` only strips a leading `^[Day -N]` header at the start of a note, and is only called when `note_type_vocab` is set. However, `heldout_bench/scaffold.py` emits body lines like `- Day -12: oncology clinic visit` (`L1216`) and `- Day -45: tissue biopsy; pathology diagnostic of ...` (`L1241-1249`) on ~100% of held-out patients. Those relative day numbers are parsed as numeric mentions, leaking `"- Day [MASK] : ..."` templates into coverage-sorted `NumKM` and inflating `numeric_mention_count` on held-out corpora relative to training caches. Non-rich presets (without `note_type_vocab`) also still leak leading `[Day -N]` headers.
- **Fix:** Exclude synthetic `Day -?\d+` timeline markers (both leading `[Day -N]` headers unconditionally and `- Day -N:` / `Day -N:` administrative bullets) from numeric-mention extraction in `note_numbers.py` (or strip them before mention extraction), so `NumKM` and `numeric_mention_count` reflect clinical measurements consistently across training and held-out records.
- **Regression test (`tests/test_note_numbers.py`):** Feed notes containing `[Day -12]` headers and `Recent encounters:\n- Day -12: oncology clinic visit\n- Day -45: tissue biopsy` alongside `"Hemoglobin 10.4 g/dL"` and assert only `10.4` is extracted as a numeric mention.

### 7. Part-2 Item 26 (incomplete): Day-0 `weight_loss` / `weight_loss_pct` still leaks into longitudinal `observed_features()` (`95c5b11`)
- **Locations:** `heldout_bench/modalities.py:922-1030` (`observed_features`, `sample_longitudinal`) vs `1058-1059` (`notes_only_table`); `heldout_bench/world.py:423, 446`.
- **Cause:** `95c5b11` updated `notes_only_table()` and `synthetic_data/rich_records/simulate.py` to compute `weight_loss_pct` / `weight_loss` at `final_visit`, but missed `observed_features()` / `sample_longitudinal()`, which still inherit the day-0 `weight_loss_pct`, `weight_loss`, and derived `frailty_count`/`frailty_index` from `world.py`.
- **Fix:** Recompute `weight_loss_pct` and `weight_loss` (and refresh `frailty_count`/`frailty_index` consistently) from the pre-index final observed weight in `observed_features()` / `sample_longitudinal()`, matching `notes_only_table()` and `rich_records/simulate.py` so longitudinal and notes-only projections agree on pre-index weight loss.
- **Regression test (`tests/test_heldout_bench.py`):** Construct a patient whose weight drops between day `-180` and `final_visit` vs day `0`, and assert `observed_features()` and `notes_only_table()` report the exact same pre-index `weight_loss_pct` and `weight_loss` without using post-index/day-0 weight.

---

## Priority 2: Moderate — Training Peak VRAM, Optimizer, Profiler, Multi-GPU Polish, and QC

### 8. Unprofiled dual-graph VRAM peak (~60–67+ GB) during Stage-3 warmup (`aux_z_loss_weight=0.35`, steps 1..250) & profiler blind spots (`21bcf73`, `97d08ca`)
- **Locations:**
  - `oci/longitudinal/multimodal_pfn.py:2752-2760` (`forward_multimodal_from_explicit`), `2813-2821` (`forward_notes_only_from_explicit`), `4735-4745`, `4796-4806`, `4859-4869`
  - `oci/tabular_pfn/model.py:212-243` (`_exact_loo_residuals`), `1120-1122` (`_build_patient_slots`)
  - `oci/models/htr_number_summary.py:163-181` (`ChunkNumberSummary.forward`)
  - `scripts/profile_pfn_context_scaling.py:282-311` (`synthetic_note_stream`), `318-427` (`profile_multimodal`)
- **Cause:**
  1. When `cur_aux_z_weight > 0` (steps `1..250`), both forward methods run `_condition_and_query_hybrid` **twice** on `(Z_ctx, Z_q)` — once with `(X_exp, Z)` and once with `(empty, Z)` — holding both full `N=20,000` autograd graphs simultaneously (fp64 `solve_triangular` LOO graphs + 15 checkpointed `(20000, 65, 320)` bf16 inputs + 8 attention memories; note `_build_patient_slots` still zero-pads `aux_z`'s `k_act=32` up to full `attn_slots=64` → `S=65`) until `(ep_loss + cur_aux_z_weight * z_loss).backward()`. Peak VRAM during warmup jumps to ~60–67+ GB on top of encoder/optimizer state.
  2. `profile_pfn_context_scaling.py` profiles `StructuredTemporalEncoder` and `SparseTabularCausalPFN` in isolated loops (never measuring connected hybrid + `aux_z`) and spreads mentions uniformly across notes (`L295-297`), hiding `ChunkNumberSummary.forward`'s dense `(total_notes, max_mentions_in_any_note, 128)` padding spike (`L165-180`): a single lab/discharge note with ~250 mentions inside a 1024-patient chunk (~40k notes) allocates ~15–20+ GB in a single chunk.
- **Fix:**
  1. Backpropagate main and `aux_z` head losses sequentially via detached leaves `Z_c_leaf = Z_ctx.detach().requires_grad_(True)`, `Z_q_leaf = Z_q.detach().requires_grad_(True)`: run Call #1 → `(ep_loss / grad_accum_steps).backward()` (frees Call #1's ~27 GB graph), run Call #2 → `(cur_aux_z_weight * z_loss / grad_accum_steps).backward()` (accumulates into `Z_*_leaf.grad`, frees Call #2's graph), then `torch.autograd.backward([Z_ctx, Z_q], [Z_c_leaf.grad, Z_q_leaf.grad])`. Exact gradients, ~50% lower warmup head VRAM.
  2. Add a connected hybrid + `aux_z` cell and heavy-tailed per-note mention distribution to `profile_pfn_context_scaling.py`, and consider bucketed/segment-softmax pooling in `ChunkNumberSummary.forward` (or splitting high-mention outlier notes) to bound the `max_mentions_in_any_note` peak.
- **Regression test (`tests/test_multimodal_programs.py`):** Verify sequential leaf-detached `aux_z` backward matches joint `(ep_loss + w * z_loss).backward()` gradients bit-for-bit (within fp32 tolerance) for both encoder and tabular head parameters.

### 9. Stream-C `_keyed_anchor_pool()` copies ALL distinct context anchor embeddings to GPU as `float32` *before* subsampling (`21ec21a` + `21bcf73`)
- **Locations:** `oci/longitudinal/note_numbers.py:1548-1569` (`_keyed_anchor_pool`).
- **Cause:** Line 1553 does `pool_embs = torch.from_numpy(np.asarray(num_embs_mm[rows])).to(device=device, dtype=torch.float32)` for **every** unique context anchor row before computing `sel_idx` (`<= max_pool = 8192`) solely from `counts` (already a CPU NumPy array).
- **Impact:** At `N_ctx = 20,000`, hundreds of thousands to millions of unique LLM numeric anchor rows trigger a multi-GB transient host-RAM + GPU-VRAM spike on every Stream-C episode, when only `<= 8,192` rows (`<= 12 MB`) are needed.
- **Fix:** Compute `sel_idx` on CPU directly from `counts` (`np.argpartition` / `torch.topk` on CPU `log1p(counts)` + stride over remainder), slice `rows = rows[sel_idx]` and `counts = counts[sel_idx]`, and only then index `num_embs_mm[rows]` and transfer `<= 8,192` rows to GPU.
- **Regression test (`tests/test_rich_cache.py` / `tests/test_note_numbers.py`):** Verify CPU-first subsampling produces exact identical `(pool_embs, pool_w)` as the current implementation for `len(rows) > max_pool` (including ties in `counts`).

### 10. `oci/rounds/profile.py` Stream-B profiling ignores `simulated_max_context = 5000`, profiling up to `20,000` (`21bcf73` / `97d08ca`)
- **Locations:** `oci/rounds/profile.py:1173-1178` (`MULTIMODAL_DEFAULTS`), `1494-1503` (`stream_b_sizes`). Compare `oci/longitudinal/multimodal_pfn_presets.py:243-244` (`context_size: 20000`, `simulated_max_context: 5000`) and `oci/longitudinal/multimodal_pfn.py:3784-3786, 4578`.
- **Cause:** `MULTIMODAL_DEFAULTS` omits `"simulated_max_context"`, so `stream_b_sizes()` sets `hi = int(mm["context_size"]) = 20000`.
- **Impact:** `library profile` and `library optimize` profile Stream B log-uniformly on `[100, 20000]` instead of Stage-3 training's actual `[100, 5000]`, distorting `stream_b.bound_rate` / realized metrics and wasting ~3× profiling CPU time and RAM.
- **Fix:** Add `"simulated_max_context": None` to `MULTIMODAL_DEFAULTS` (`L1173-1178`) and cap `hi = min(hi, int(sim_hi))` in `stream_b_sizes()` when `mm.get("simulated_max_context")` is set.
- **Regression test (`tests/test_rounds_profile.py`):** Assert `stream_b_sizes()` on `MultimodalTabularPFN_programs_round01` produces all sizes `<= 5000` (not up to `20000`).

### 11. Library optimizer `required_gain()` collapses on near-band goals and can make even `objective == 0.0` impossible to adopt (`e23cde7`)
- **Locations:** `oci/rounds/optimizer.py:1388-1401` (`required_gain`), `1457-1488` (`confirm`).
- **Cause:**
  1. `required_gain()` takes `min([min_gain, *reach])` across individual searched goals. Whenever *any* missed target sits barely outside its band (e.g., `reach = 0.01`) while another target has a large shortfall (`0.667`), the entire required gain collapses to `0.01`, letting Monte Carlo noise pass confirmation.
  2. `required_gain()` uses the un-discounted exploration `reach` with zero noise headroom. A true `step_2pp` candidate fails confirmation ~50% of the time due to sampling variance; worse, whenever confirmation `control_objective < exploration reach`, **even a theoretically optimal candidate achieving `objective == 0.0` on all 3 confirmation sets has `gain = control_objective < need` and is mathematically impossible to adopt**.
- **Fix:** Cap the adoption gate per confirmation set by the actual achievable improvement (e.g., adopt if `gain >= need` OR the candidate brings all searched goals into band / achieves `objective == 0.0` with `gain > 0`), compute `reach` from the *sum* (or budgeted total) of searched goals rather than `min` over single near-band goals, and include a clear noise discount factor (e.g. `0.5 * reach` bounded above by `min_gain`) so a true `step_2pp` improvement passes confirmation reliably without letting pure noise win.
- **Regression test (`tests/test_rounds_optimizer.py`):**
  - Test a scenario with one near-band target (`reach = 0.01`) and one far target (`reach = 0.67`): verify `required_gain()` does not collapse to `0.01`.
  - Test a scenario where confirmation `control_objective < exploration reach` and candidate achieves `objective == 0.0` on all 3 confirmation sets: verify `confirm()` adopts the candidate.

### 12. `tests/test_pfn_distributed.py` fails under plain `pytest` (`6db8e2d`)
- **Locations:** `tests/test_pfn_distributed.py:52-68` (`test_torchrun_matches_single_process`).
- **Cause:** The 2-rank `torchrun` subprocess forces `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` (`L59`), whereas the 1-rank baseline (`L54`) runs in the multi-threaded parent `pytest` process. `out_proj.4.bias` (`LayerNorm.bias`) has analytically zero gradient through `Z - Z.mean()`, so AdamW amplifies `~1e-9` BLAS thread-reduction differences into `~7.20e-6` weight divergence (`abs diff 7.20e-6 > 2e-6`, `rel diff 2.26 > 1e-5`), failing plain `pytest -q tests/test_pfn_distributed.py` (while passing under `OMP_NUM_THREADS=1`).
- **Fix:** Run the 1-rank baseline under matching single-threaded execution (either `torch.set_num_threads(1)` restored in `finally:`, or a matching 1-rank subprocess with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`). Also consider adding a test covering `num_workers=1` (`spawn`) and `detach_head_on_notes_only=True` + `anchor_weight > 0` across 2 ranks.

### 13. Stage-3 multi-GPU straggler imbalance across shuffled `N <= 20,000` micro-steps (`6db8e2d`)
- **Locations:** `oci/longitudinal/multimodal_pfn.py:4558-4566` (`_step_kinds`), `4571-4575` (`_train_jobs`), `4674-4677`.
- **Cause:** `_step_kinds(step)` shuffles all 8 micro-steps (`1 v23, 2 rich, 2 mm, 3 tab`) and shards by `micro_idx % world_size` while `n_ctx` spans `[100, 20000]` log-uniformly (>100× compute variance). Under `NPROC_PER_NODE=2`, one GPU can draw both large `20k` rich/v23 episodes while the other draws small tabular episodes and idles at `sum_gradients`.
- **Fix:** Precompute the step's 8 `(micro_idx, kind, n_ctx)` tuples deterministically (preserving each episode's exact seed `(seed, step, micro_idx)` for 100% mathematical parity with single-GPU runs), sort them by a rough cost key (e.g. heavy multimodal/rich/v23 first, descending `n_ctx`), and assign ranks via snake/round-robin ordering (e.g. `[0, 1, 1, 0, ...]` for `world_size=2`). Also consider calling `_record_or_check_train_args()` before loading checkpoints/TinyOncBERT so a bad resume fails fast on all ranks.

### 14. Part-2 Item 13 (incomplete): Closed-negation phrases still trigger false-positive `negated() == True` in `rich_records/qc.py` (`95c5b11`)
- **Locations:** `synthetic_data/rich_records/qc.py:442-489` (`_heads_list`, `negated`).
- **Reproduced impact:** All four clinical note patterns below still return `negated(text, pos) == True`, silently suppressing `absent_conditions` QC if an LLM hallucinates a comorbid condition after a standard closed negation:
  - `"No drug allergies, type 2 diabetes mellitus and COPD."` → `negated=True` for `"type 2 diabetes mellitus"`
  - `"No acute distress, type 2 diabetes mellitus."` → `negated=True` for `"type 2 diabetes mellitus"`
  - `"No tobacco use, COPD."` → `negated=True` for `"COPD"`
  - `"No prior surgeries, heart failure."` → `negated=True` for `"heart failure"`
- **Fix:** Tighten `_heads_list()` / `negated()` so closed clinical negation phrases (`no drug allergies`, `no known allergies`, `no acute distress`, `no tobacco/alcohol/drug use`, `no prior surgeries`, etc.) terminate negation scope at the comma instead of treating following comma-separated diagnoses as negated list items.
- **Regression test (`tests/test_rich_records.py`):** Assert `negated() == False` on the four strings above while keeping `negated() == True` on genuine negated comorbidity lists (e.g., `"No history of hypertension, type 2 diabetes mellitus, or COPD."`).

---

## Priority 3: Low — Minor Cleanup & Guard Consistency

### 15. `V23EpisodeStore._gather_note_stream()` upcasts `num_embs` to `float32` on CPU even when `host_note_stream=True`
- **Location:** `oci/longitudinal/mmai_v23.py:2569` vs `2578`.
- **Detail:** Line 2569 preserves on-disk `float16` for `sent_embs`, whereas line 2578 forces `np.asarray(self.num_embs[m0:m1], dtype=np.float32)` even when `device.type == "cpu"`, doubling Stream-A host RAM for `mention_ctx` at `N = 20,000` (unlike `rich_cache.py:902-909`, which keeps host `mention_ctx` in `float16` and upcasts per 1024-patient GPU block).
- **Fix:** Keep `self.num_embs[m0:m1]` in `float16` when `device.type == "cpu"` (matching `sent_embs` on `L2569` and `rich_cache.py`).

### 16. `differences_from_preset` in `oci/tabular_pfn/cli.py` drops CLI overrides to keys omitted from archived presets
- **Location:** `oci/tabular_pfn/cli.py:388-393` (`_write_train_args`).
- **Detail:** `differences_from_preset` iterates `for key in preset[part]`. Archived presets (e.g. `SparseTabularCausalPFN_2026-12-09`) omit newer `run` keys (`eval_large_context_size`, `eval_large_studies`), so CLI overrides to them are omitted from `differences_from_preset` in `train_args.json`.
- **Fix:** Iterate `sorted(set(preset[part]) | set(record[part]))` (recording `"preset": preset[part].get(key)` when a key is newly overridden from its default).

### 17. Part-2 Item 24 minor guard residuals (`multimodal_pfn.py`, `train_programs_round.sh`)
- **Locations:** `oci/longitudinal/multimodal_pfn.py:3768-3774`, `scripts/train_programs_round.sh:339`.
- **Detail:**
  - `multimodal_pfn.py:3768-3774` wraps the stream-probability sum validation inside `if rich_prob > 0.0:`, still allowing `v23_prob + multimodal_prob > 1.0` when `rich_prob == 0.0`.
  - `scripts/train_programs_round.sh:339` exits `0` when `rich_cache_dir` is empty/unset even if `use_rich` (`rich_prob > 0`) is true.
- **Fix:** Always validate `v23_prob + rich_prob + multimodal_prob <= 1.0 + 1e-9` unconditionally, and fail in `train_programs_round.sh` if `use_rich` is true with no `rich_cache_dir`.

### 18. `scripts/profile_pfn_context_scaling.py` `fit_quadratic()` docstring contradicts implementation
- **Location:** `scripts/profile_pfn_context_scaling.py:83-95`.
- **Detail:** Docstring states *"non-negative `c` when the data allow"*, but line 92 runs unconstrained `np.linalg.lstsq`, which can produce negative `c` on noisy measurements and under-project large-`N` runtime.
- **Fix:** Clamp `c >= 0` (refitting linear `a + b N` when unconstrained `c < 0`) or update the docstring.

---

## Verification Summary & Clean Invariants

- **Part-2 review fixes (`methods_review_2026-12-12_part2.md`):** **21 of 27** items verified cleanly resolved; only Items 5, 6, 7, 14, and 17 above remain.
- **Verified clean across `3755b61..8813ede`:**
  - Zero context/query leakage across `slice_sentence_batch`, `slice_number_mention_batch`, `_fit_sentence_concepts`, `fit_and_project_num_km`, `extract_dedup_tfidf_features`, `_standardize_context`, and `ContextPreprocessor`.
  - `StructuredTemporalEncoder` gradient checkpointing (`use_reentrant=False` with `requires_grad=True` dummy tensor), `_pool_note_chunks` empty-note masking (`torch.where`), and `host_note_stream` numeric parity.
  - Held-out export disjoint small cohorts, both-arm guarantees, `max_blocks(20200, 1100) == 23`, `program_draws.py` pool-size assertions, and `heldout_bench/cli.py` `--skip-reasoning` guards on `--writer databricks`.
  - Multi-GPU gradient synchronization, `grad=None` preservation, `spawn` pools, `PCG64` deterministic resume, L2-SP anchor application, and barrier pairing.
