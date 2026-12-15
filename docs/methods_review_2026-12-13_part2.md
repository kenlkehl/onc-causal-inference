# Historical Iterative Review (Antigravity / Gemini): Code & Methodology Audit (`8813ede..04052ad`, 2026-12-13 Part 2)

> **Historical Iteration Record — Do Not Treat as Current Documentation or Open Issues**
> - **Reviewer:** Antigravity (Gemini), independent code & methodology audit pass 4 in the December 2026 iterative review-and-fix cycle (following `docs/methods_review_2026-12-13.md`).
> - **Reviewed Snapshot:** Commits `8813ede..04052ad` (line numbers verified against `HEAD = 04052ad`, 2026-12-13).
> - **Resolution Status:** Addressed in commit `d0ea04d` (*"Address December 13 audit of chart generation, Stream C training and multimodal prediction"*); see the companion response and verification summary in [`docs/methods_review_2026-12-13_part2_response.md`](methods_review_2026-12-13_part2_response.md).
> - **Purpose in Repository:** Archived as part of the development and audit trail; original review text is preserved verbatim below.

Audit of the 15 commits since `docs/methods_review_2026-12-13.md` (`8813ede..04052ad` on `feature/pfn-sealed-evaluation`; line numbers verified against `HEAD = 04052ad`), covering the Stream C synthetic text generation & chart-capture revamp (`a42e651`, `04052ad`, `d18977f`), paired documentation-shift validation (`a42e651`), streaming multimodal PFN inference & Parquet scoring (`1315f8c`), and the accompanying audit/writer commits (`2322ea0`, `68ae5e3`, `d985756`, `fc9c557`, `87fff1d`). All paths below are relative to the repository root (`/data1/ken/pcori_dev/onc-causal-inference`). Inspection was strictly read-only on tracked source, configs, and docs; no sealed roots, oracle directories, or `/tmp/oci_rounds/` workspaces were accessed.

**Operational guardrails when fixing:** Leave ongoing training runs, frozen libraries (`round_01.json` and any frozen round), sealed data, and historical ledger entries untouched. Use temporary fixtures, synthetic cohorts, and visible validation data for regression tests. Preserve the worker blinding firewall (`SCRUBBED_ENV`, `FORBIDDEN_MODULES`), `oci_prior_feedback_v1` allowlist, zero-oracle Stream C cache boundaries, and all checkpoint state-dict keys.

---

## Executive Summary & Prior Audit Verification

**What is verified clean:**
- **All `2322ea0` fixes from `docs/methods_review_2026-12-13.md` landed cleanly** (`107 passed` across `tests/test_rich_records.py`, `tests/test_rich_stream_c.py`, `tests/test_multimodal_inference.py`, and `tests/test_htr_number_summary.py`; `9 passed` across `tests/test_documentation_shift.py` and `tests/test_stream_c_spot.py`): `_SequentialAux` gradient parity, LPT DDP load balancing, disjoint `_large_selection_seed`, upper-inclusive `n_ctx_bucket` and exact `in_prior_gap`, signed-log and power-of-2 bucketed `ChunkNumberSummary`, `_DAY_MARKER_RE`, `sb_latest.compact()`, `_keyed_anchor_pool`, `_merge_tables`, `observed_features` `weight_loss_pct` + `add_derived`, `required_gain` / `objective_score`, `_CLOSED_NEGATION`, and Stream-A tie-breaking (`fc9c557`).
- **Streaming PFN attention core (`1315f8c`)** in `oci/tabular_pfn/model.py:1179-1245` (`_host_slots`, `_stream_study`) and zero-note channel safety (`project_cached_sent_km`, `project_cached_num_km`, `tfidf_from_term_counts`, `StructuredTemporalEncoder` with 0 notes) are mathematically exact, leak-free (zero query→context or query→query leakage), and finite.
- **Per-note-type length calibration (`d985756`)** is byte-identical at `scale == 1.0` with clean cache-key separation.

**What blocks the 220k corpus render (`~$5.7k–$7.5k`) and Stage-3 training with `rich_capture_prob=0.65`:**
- **Before Stage-3 training / validation:** Items 1–3 (Critical) and Items 5–6 (High).
- **Before launching the 220k B200 Spot generation run:** Items 4, 7, 8, 9, 10 (High) and Items 13–15 (Moderate).
- **Before held-out note rendering with `--skip-reasoning` or small-GPU Parquet scoring:** Item 11 (High) and Items 16–17 (Moderate).

---

## Priority 1: Critical — Fix Before Stage-3 Training, Documentation-Shift Validation, or Merging

### 1. Post-DGP `record_capture` trains `tabular_head` on unidentifiable full-chart targets, violates `episode_columns`, adds an MNAR shortcut, and double-thins notes (`a42e651`)
- **Locations:**
  - `oci/longitudinal/rich_cache.py:1287-1327` (`RichRecordsEpisodeStore.sample_episode`)
  - `oci/longitudinal/record_capture.py:46-88` (`draw_capture`)
  - `oci/longitudinal/multimodal_pfn.py:4829-4865` (`train_multimodal_pfn`)
  - `oci/longitudinal/multimodal_pfn_presets.py:237-241` (`rich_capture_prob=0.65`)
  - `oci/rounds/profile.py:1173-1179, 1618-1635` (`MULTIMODAL_DEFAULTS`, `stream_c_episode`)
- **Cause:** `sample_episode` evaluates the causal DGP `(t, y, true_y0, true_y1, true_prop)` from the **full** documented chart (`rich_cache.py:1306`), and only *afterwards* (`L1320-1326`) draws a `Capture` profile with `capture_prob = 0.65` that can erase 1–3 structured feeds (`limited_feeds`), drop 100% PROs + clip history to 30–150 days (`referral`, often excising pathology/imaging/consult), or drop notes and feeds heavily (`fragmented`). Four compounding issues result:
  1. **Unidentifiable supervision on `tabular_head`:** `multimodal_pfn.py:4837-4841` only sets `detach_head_now = True` when `ep_meta["obs_mode"] == "notes_only"`, **not** when `obs_mode == "longitudinal"` and `ep_meta["capture"] != "reference"` (`0.40 × 0.65 = 26%` of all Stream C episodes). Consequently, `tabular_head` (ARD column gates, LOO-CV ridge regularization, and calibration heads) is directly trained to match full-chart oracle `true_y0`, `true_y1`, and `true_prop` *after* the true confounders/modifiers were deleted from the input features — pushing the tabular head toward biased CATE shrinkage under hidden confounding.
  2. **Exploitable synthetic MNAR shortcut:** `draw_capture` (`record_capture.py:72-77`) hardcodes:
     ```python
     availability *= 0.15 + 0.85 / (1 + np.exp(0.9 * barriers - 0.5 * ecog - 1))
     ```
     and applies `availability[i]` simultaneously to note retention and every structured feed's keep rate (`L86, L88`). On `fragmented` episodes, missingness/event-count intensity becomes a direct monotonic proxy for unmeasured `ses_barrier_score` and `ecog` with fixed coefficients across every training episode, which the PFN can memorize rather than learning genuine confounding adjustment.
  3. **Broken `episode_columns` invariant:** `rich_cache.py:1303` passes `thinned=(thin_mode != "none")` to `episode_columns()`, stripping `note_derived_documented_columns` only when `note_presence` fired — **not** when `capture` deletes notes (`0.65 × 0.65 = 42.25%` of non-thinned `notes_only`/`longitudinal` episodes) or erases structured feeds (`labs`/`vitals`/`encounters`/`pros`).
  4. **Double note thinning & invisible to `oci.rounds.profile`:** `rich_note_presence_prob = 0.35` (`L1287`) and `rich_capture_prob = 0.65` (`L1324`) fire independently and compose multiplicatively (`L82`), double-thinning notes on `22.75%` of episodes. Meanwhile `oci/rounds/profile.py:1173-1179` (`MULTIMODAL_DEFAULTS`) omits `rich_capture_prob` entirely.
- **Fix:**
  1. **Primary (recommended for identifiability):** Draw `capture` *before* `episode_columns()` / `_program_outcomes()`, and exclude columns whose backing feed or notes were dropped by `capture` from `episode_columns` so every training target remains identifiable from the observed chart (matching how `thin_mode` already restricts `episode_columns`).
  2. **If intentionally training on a partial-observability robustness mixture:** Keep post-DGP unidentifiable capture to a small explicit fraction (`<= 0.15`), set `detach_head_now = True` whenever `ep_meta["capture"] != "reference"` (or route gradients only to the temporal encoder), make `note_presence` and `capture` mutually exclusive rather than stacked, and randomize the `fragmented` MNAR driver columns/signs/magnitudes per episode instead of hardcoding `0.9 * barriers - 0.5 * ecog - 1`.
  3. Add `"rich_capture_prob": 0.0` to `MULTIMODAL_DEFAULTS` in `oci/rounds/profile.py` and forward it through Stream-C profiling if capture affects episode binding.
- **Regression tests (`tests/test_rich_stream_c.py`, `tests/test_multimodal_pfn.py`):**
  - Assert that when `capture` drops a feed (e.g., `pros=0` or `labs=0`), either `dgp["program_columns"]` excludes columns exclusively backed by that feed (pre-DGP mode) or `detach_head_now` is `True` on captured longitudinal episodes (post-DGP robustness mode).
  - Assert `thin_mode != "none"` and `capture != "reference"` do not double-thin the same episode when mutually exclusive.

### 2. `referral_packet` validation view slices `row["labs"][-1:]`, dropping `CBC_DIFF` and `CMP` from the last blood draw (`a42e651`)
- **Locations:**
  - `oci/evaluation/documentation_shift.py:70-74` (`documentation_view`)
  - Contrast: `heldout_bench/modalities.py:711-719, 749-750` and `synthetic_data/rich_records/record.py:64-71`
  - `tests/test_documentation_shift.py:42-43`
- **Cause:** Both `heldout_bench` and `rich_records` emit **one `labs` event per panel per draw day** (`CBC_DIFF`, `CMP`, `LDH` in order on a final oncology visit; `CBC_DIFF`, `BMP` on ED/inpatient days). `row["labs"] = row["labs"][-1:]` keeps only the final single panel (almost always the 1-component `LDH` panel on oncology visits, or `BMP` alone on ED/inpatient days), silently discarding `CBC_DIFF` and `CMP` from the exact same blood draw. `tests/test_documentation_shift.py:42-43` mocked only one lab event per day and missed it.
- **Impact:** The `referral_packet` paired validation view in `benchmarks/documentation_shift_validation.json` does not test "latest lab panel set"; it tests a degenerate single-component (`LDH`-only) lab feed that misrepresents a referral packet.
- **Fix:** For `labs` (and defensively `vitals`/`pros` if multiple entries can share the last day), retain all events on the latest draw day:
  ```python
  for key in ("labs", "pros", "vitals"):
      if row[key]:
          last_day = max(e["day_from_index"] for e in row[key])
          row[key] = [e for e in row[key] if e["day_from_index"] == last_day]
  ```
- **Regression test (`tests/test_documentation_shift.py`):** Construct a patient whose final day (`day_from_index = -5`) has three lab events (`CBC_DIFF`, `CMP`, `LDH`) and an earlier day (`-30`) has `CBC_DIFF`; assert `referral_packet` keeps all three `-5` panels and drops `-30`.

### 3. `METHOD_CODE_FILES` omits 3 newly added `oci` modules — `tests/test_sealed_eval.py` fails on `HEAD`
- **Locations:**
  - `oci/evaluation/sealed.py:119-148` (`METHOD_CODE_FILES`)
  - `oci/tabular_pfn/training.py:22`, `oci/longitudinal/multimodal_pfn.py:73, 5587`, `oci/longitudinal/rich_cache.py:1321`
  - `tests/test_sealed_eval.py:812-851`
- **Reproduced failure (`pytest -q tests/test_sealed_eval.py` on `HEAD = 04052ad`: 2 failed, 23 passed):**
  - `test_method_code_hash_covers_every_module_the_methods_load`: missing `'oci/tabular_pfn/distributed.py'`.
  - `test_method_code_hash_covers_lazily_imported_modules`: missing `'oci/tabular_pfn/distributed.py'`, `'oci/longitudinal/multimodal_predict.py'`, and `'oci/longitudinal/record_capture.py'`.
- **Fix:** Add `"oci/tabular_pfn/distributed.py"`, `"oci/longitudinal/multimodal_predict.py"`, and `"oci/longitudinal/record_capture.py"` (and consider `"oci/evaluation/documentation_shift.py"` if used by sealed validation) to `METHOD_CODE_FILES` in `oci/evaluation/sealed.py`.
- **Verification:** Re-run `pytest -q tests/test_sealed_eval.py` and confirm all 25 pass.

---

## Priority 2: High — Fix Before the 220k Corpus Render, Stage-3 Training, or Held-Out Generation

### 4. Multi-year (`2y`/`5y`) simulation & documented-column bugs: chronological 9-ED cap censors late ED visits, 5 documented covariates drift, `cr_drift` extrapolates backward, and 5y notes bloat (`a42e651`)
- **Locations:**
  - `synthetic_data/rich_records/simulate.py:445, 480-481, 497-501, 560-588, 814`
  - `synthetic_data/rich_records/documented.py:101, 128-129, 132-133, 137-140, 160-161`
- **Empirically reproduced (100 `1y` vs 100 `5y` simulated patients, same cohort/seed):**
  1. **Chronological 9-ED cap censors late ED visits (`simulate.py:497`):** `len(ed_visits) < 9` caps total ED visits chronologically starting from `-1825`. **13.0%** of `5y` patients hit the cap (vs **3.0%** of `1y`), dropping late pre-index ED visits: overall `mean(ed_visits_90)` drops **`0.80 -> 0.62`**, and among capped patients it collapses **`5.50 -> 1.19`**.
  2. **History-length drift across 5 documented covariates (`documented.py:101, 128-161`):**
     - `pro_completion_rate`: drops **`-29%` (`0.288 -> 0.204`)** because `len(outpatient_days)` counts all 5 years of primary-care visits while PROs only start post-consult.
     - `days_since_discharge`: jumps **`87.4 (61% NaN) -> 433.6 (44% NaN)`** because admissions from years `-5..-2` populate it.
     - `cross_modal_burst_7d`: **`13.90 -> 15.71`**, `lab_burst_14d`: **`4.83 -> 5.47`**, `note_burst_14d`: **`8.13 -> 8.76`** (max-over-window scans 5× more days).
  3. **Backward `cr_drift` extrapolation (`simulate.py:560`):** `cr_drift * (day + 365) / 365` extrapolates linearly to `-4.0 * cr_drift` at day `-1825`, dragging `min_creatinine` down **`1.134 -> 0.799`** (1% hitting the `0.35` floor).
  4. **5-year pre-diagnosis note bloat (`simulate.py:445, 480-481`):** Pre-dx phone calls jump from median **`2` (max `13`)** in `1y` to median **`14` (max `59`)** in `5y`; total notes jump from median **`37` (max `78`)** to **`68` (max `119`)**; planned narrative words double (**`12.0k -> 26.7k`**, max **`47.6k`**), concentrating token cost, truncation risk, and QC drop probability disproportionately on `5y` patients (potentially tripping the 5% cohort drop rule).
- **Fix:**
  1. Cap ED visits per rolling year (or generate the final `[-365, -1]` year's ED visits with their own cap first, then earlier years separately) so pre-index `ed_visits_90` is invariant to `history_days`.
  2. In `documented.py`, compute `pro_completion_rate` over post-consult (or `[-365, -1]`) outpatient days, and window `days_since_discharge`, `note_burst_14d`, `lab_burst_14d`, and `cross_modal_burst_7d` to a fixed pre-index horizon (`[-365, -1]`) so documented-column distributions do not shift purely from `history_days`.
  3. Clamp or damp `cr_drift` for `day < -365` (e.g., `max(day, -365)` or bounded logistic/tanh trajectory).
  4. Thin/cap routine pre-diagnosis phone calls (and routine PC follow-ups) before day `-365` so `5y` charts add longitudinal depth without 60-call bloat.
- **Regression tests (`tests/test_rich_records.py`):** Simulate 200 `1y` and 200 `5y` patients; assert `mean(ed_visits_90)`, `pro_completion_rate`, `min_creatinine`, and `days_since_discharge` show no systematic horizon artifact, and `max(len(notes))` stays bounded on `5y` charts.

### 5. `select_patients` + `stream_c_220k.json` collapses single-cohort (`disease_0..7`) episodes to `13.6%` (`1.0%` at `N > 10k`) while 2 GI cohorts dominate `25.6%` of `"split"` rows (`a42e651`, `2322ea0`)
- **Locations:**
  - `oci/longitudinal/rich_cache.py:1055-1091` (`RichRecordsEpisodeStore.select_patients`)
  - `example_configs/stream_c_220k.json` (`train=195,000` across 71 cohorts: `2×25k`, `5×10k`, `8×5k`, `10×2.5k`, `10×1.2k`, `36×500`; `monitor=25,000` across 9 cohorts)
- **Monte Carlo reproduction (`40,000` episodes with `rich_min_context=120`, `rich_max_context=20000`, `rich_query_size=128`, `within_cohort_prob=0.65`):**
  - Because `select_patients` picks one of 71 cohorts uniformly *before* checking `len(pool) >= n_req` and falls back to `"split"`, spending **100k / 220k (~45%)** of the generation budget on 7 large training cohorts yields only **13.6%** single-cohort (`cohort:*`) episodes overall: **29.0%** at `N ≤ 500`, **15.0%** at `501–1,500`, **7.4%** at `1,501–5,000`, **3.0%** at `5,001–10,000`, and **`1.0%` at `N > 10,000`**. Thus 97–99% of large-`N` Stream C episodes cannot use `disease_0..7` columns.
  - On the **57.8%** `"split"` fallback, `rng.choice(self.num_patients, ...)` draws proportional to cohort size: just **2 GI cohorts** (`esophagus_q01` 25k + `pancreas_q03` 25k) supply **25.6%** of all split rows; the top 7 cohorts supply **51.3%**, while all 36 size-500 cohorts combined supply only **9.2%**.
- **Fix:**
  1. Either draw `scope` (`cohort:` / `cancer:` / `split`) *before* `n_ctx` and draw `n_ctx` log-uniformly within `[rich_min_context, min(rich_max_context, len(pool) - n_q)]` (when `cohort:`/`cancer:` is selected, optionally weighting large cohorts modestly at large `N` so 25k/10k cohorts actually serve large-`N` single-cohort episodes), **or** keep `n_ctx` first and draw among eligible pools with capped inverse-eligibility weighting while reserving `"split"` only when no pool qualifies.
  2. On `"split"` draws, sample balanced across cohorts or cancer types (e.g., inverse cohort-size patient weights capped so no cohort exceeds ~2–3× average share) so 2 GI cohorts do not supply a quarter of every pooled episode.
- **Regression test (`tests/test_rich_stream_c.py`):** On a mock `stream_c_220k` size distribution, assert single-cohort rate at `N > 5,000` is substantial (not 1–3%), max-to-min cohort draw ratio stays bounded, and no two cohorts exceed 15% of `"split"` patients.

### 6. Cross-modal feed desynchronization in `record_capture.py` + synchronous `32.8s` main-thread CPU stall at `N = 20k` (`a42e651`)
- **Locations:**
  - `oci/longitudinal/record_capture.py:29-43, 57-68` (`Capture.structured`, `draw_capture`)
  - `oci/longitudinal/rich_cache.py:1364-1376` (`RichRecordsEpisodeStore.sample_episode`)
  - `oci/longitudinal/multimodal_pfn.py:4658, 4829` (`train_multimodal_pfn`)
- **Causes:**
  1. **Cross-modal feed desynchronization:**
     - `ambulatory` omits all `emergency`, `admission_hp`, `discharge_summary`, and `inpatient_progress` notes (`L62`), yet `Capture.structured` retains **100% of `emergency`/`inpatient` encounters**, **90% of inpatient daily vitals**, and **80% of inpatient daily labs** — creating a biologically/administratively impossible EHR where hospital billing and inpatient daily vitals arrive without any hospital notes.
     - `referral` drops lab events independently per panel (`L34`) rather than per draw day (splitting a single day's `CBC_DIFF`/`CMP`/`LDH` randomly), and keeps `vitals=1.0`.
  2. **Synchronous `32.8s` main-thread GPU stall at `N = 20,128`:** Stream C episodes run synchronously on the main GPU process (outside `_MixedEpisodePrefetcher`). On captured `longitudinal` episodes (`26%` of Stream C), `rich_cache.py:1366-1373` runs `json.loads` on every patient's structured blob, `capture.structured()`, and Python `patient_summary_vector()` + `patient_presence_vector()`. Benchmarked on `K = 1,000` patients and scaled linearly to `N = 20,128`: **`32.8s` pure CPU stall per episode** (`16.5s` `json.loads` + `2.1s` `capture.structured` + `14.2s` Python summary/presence), stalling GPU execution and blocking peer `torchrun` ranks at the gradient barrier.
- **Fix:**
  1. In `Capture.structured`, when `profile == "ambulatory"`, exclude `encounters` with `setting in ("emergency", "inpatient")` and drop `labs`/`vitals` falling on excluded inpatient/ED days; in `referral`, sample lab retention per draw day rather than per panel.
  2. Move Stream C episode sampling (or at minimum JSON decoding + `capture.structured` + `patient_summary_vector` / `patient_presence_vector`) into background worker processes in `_MixedEpisodePrefetcher` (or store pre-decoded compact binary/numpy structured event tables in the cache instead of per-patient JSON strings).
- **Regression tests (`tests/test_rich_stream_c.py`):** Assert `ambulatory` retains zero `emergency`/`inpatient` encounters and `referral` keeps/drops all panels of a draw day together.

### 7. `_TRANSPORT_AVAILABLE` contradiction regex still false-fails standard negations & social-work goals, causing MNAR QC attrition on `transport_barrier=1` (`a42e651`)
- **Locations:** `synthetic_data/rich_records/vocab.py:144-147, 200-202`, `synthetic_data/rich_records/qc.py:404-408`
- **Reproduced directly against `vocab.CONDITION_PATTERNS["transport_barrier"]`:** All 5 standard barrier/goal phrases still match `_TRANSPORT_AVAILABLE` as denial contradictions when `transport_barrier=1`:
  - `"does not have reliable transportation"` → **matches denial**
  - `"Lack of reliable transportation"` → **matches denial**
  - `"arranging reliable transportation"` → **matches denial**
  - `"establishing reliable transportation"` → **matches denial**
  - `"requires reliable transportation"` → **matches denial**
- **Impact:** Selectively inflates repair counts and QC patient drops among `transport_barrier=1` patients (MNAR sample attrition directly correlated with `ses_barrier_score`).
- **Fix:** Replace the brittle fixed-width lookbehind list in `_TRANSPORT_AVAILABLE` with explicit positive-assertion matching (e.g., `(?:has|reports|confirmed|with)\s+reliable transportation` with negation guard `(?<!\bnot\s)(?<!\bno\s)` — or check clause-level negation/goal cues including `not have`, `does not have`, `lack of`, `lacking`, `arranging`, `establishing`, `requiring`, `requires`, `need for`, `barriers? to`, `difficulty (?:with|getting|finding)`).
- **Regression test (`tests/test_rich_records.py`):** Assert all 5 phrases above do *not* trigger a `transport_barrier` contradiction when `transport_barrier=1`, while `"has reliable transportation"` and `"denies transportation barriers"` still fail QC.

### 8. `ShardCache` corrupts the next appended record after an interrupted write and permanently bricks resume on truncated UTF-8 (`d18977f`)
- **Locations:** `synthetic_data/rich_records/writer.py:390-423` (`ShardCache._load`, `ShardCache.complete`), `tests/test_rich_records.py:628-633`
- **Cause (directly affects Spot preemption):**
  1. **Corrupted append onto truncated EOF tail (`L394-399`, `L414-421`):** When preemption/SIGKILL cuts a write mid-line without a trailing `\n` (`{"key":"abc","response":"...`), `_load()` skips the malformed line in memory (`L398-399`) but leaves the unterminated bytes at EOF on disk. On the first subsequent cache miss, `complete()` opens `self.path.open("a", encoding="utf-8")` (`L418`) and appends directly onto those bytes, producing `{"key":"abc","response":"...{"key":"new","response":"..."}\n` — corrupting the newly paid LLM response so it is silently lost on the next resume. (`tests/test_rich_records.py:628-633` only tested cache hits after appending `'{"key": "cut off'`, never a new miss.)
  2. **Permanent `UnicodeDecodeError` (`L394`):** `self.path.read_text(encoding="utf-8").splitlines()` executes *outside* the `try/except` loop. If Spot preemption slices a multi-byte UTF-8 character (`—`, `•`, `°`, `µ`) at EOF, `_load()` raises `UnicodeDecodeError` and every subsequent resume crashes until manually fixed.
  3. *(Note)* `ShardCache` synchronizes only with a process-local `threading.Lock()` (`L385`); if two processes ever target the same shard file, >4 KB JSON lines can interleave without `fcntl.flock`.
- **Fix:** Read `raw = self.path.read_bytes()`, iterate `raw.splitlines(keepends=True)`, decode each line with `line.decode("utf-8")` inside `try/except (UnicodeDecodeError, ValueError, KeyError, TypeError)`, and track the byte offset `good_end` of the end of the last valid `\n`-terminated record (or if trailing bytes lack `\n` or failed parsing, truncate `self.path` to `good_end` before opening in `"a"` mode; or if valid lines follow an interior bad line, ensure the file ends with `b"\n"` before appending).
- **Regression tests (`tests/test_rich_records.py`):**
  - Truncate a shard `.jsonl` mid-line *without* `\n`, write a new cache miss, close, reopen a fresh `ShardCache`, and assert the new miss is a cache hit.
  - Truncate a shard `.jsonl` mid-UTF-8 byte sequence (`b'{"key":"x","response":"\xe2\x80'`), reopen, write a new miss, and assert clean recovery without `UnicodeDecodeError`.

### 9. `HTTPWriter.identity()` embeds `"servers": len(self.base_urls)`, breaking `--output` resume across G4 vs B200 or changed replica counts (`a42e651`, `04052ad`)
- **Locations:**
  - `synthetic_data/rich_records/writer.py:152-158` (`HTTPWriter.identity`, `cache_identity`), `300-302` (`MixedWriter.identity`)
  - `synthetic_data/rich_records/corpus.py:450, 470-475` (`run_identity`, `generate`)
- **Cause:** `HTTPWriter.cache_identity()` intentionally strips `"servers": len(self.base_urls)` so cache keys are replica-count-invariant, yet `HTTPWriter.identity()` retains `"servers"` and `run_identity()` stores `writer.identity()` into `run.json`. On resume, `generate()` (`L472-475`) aborts if `existing != identity` (`diff = ['writer']`).
- **Impact:** Resuming an interrupted Spot build into the same `--output` directory with a different number of vLLM replicas (e.g., 4× G4 ↔ 8× B200, or 7 healthy GPUs after 1 dies) fails closed even though `"servers"` only affects round-robin routing.
- **Fix:** Store/compare `writer.cache_identity()` in `run_identity()` (or strip `"servers"` recursively from `writer` when comparing `run.json` on resume, keeping server count purely informational in `manifest.json`).
- **Regression test (`tests/test_rich_records.py`):** Resume a partial corpus build with an `HTTPWriter`/`MixedWriter` having a different `len(base_urls)` and assert `generate()` resumes cleanly.

### 10. B200 Spot startup script cold-cache 8-replica stampede & `wait -n` bug; `HTTPWriter` can permanently cache blank `content` (`04052ad`)
- **Locations:**
  - `scripts/stream_c_spot_startup.sh:29-38`
  - `synthetic_data/rich_records/writer.py:199-200, 414-421` (`HTTPWriter.complete`, `ShardCache.complete`)
- **Causes:**
  1. **Cold-cache stampede (`stream_c_spot_startup.sh:29-36`):** Launches 4× Nemotron 120B + 4× Gemma 31B simultaneously against shared cold Hugging Face / vLLM / Triton / TorchInductor caches, causing multi-process download/lock/compile contention that eats into `--minutes 60`.
  2. **`wait -n` lifecycle bug (`L38`):** Under `set -euo pipefail`, `wait -n` keeps the GCE `google-startup-scripts` service blocked forever until a server exits, and if any single GPU replica crashes, the script exits non-zero while leaving the other 7 background processes orphaned/unmanaged.
  3. **Blank-response cache poisoning (`writer.py:199-200, 414-421`):** `HTTPWriter.complete` returns `msg.get("content") or ""` without checking `reasoning_content` or raising when `content` is empty/whitespace. `ShardCache.complete` immediately persists `""` to `shards/{name}.jsonl`, permanently caching a transient empty/reasoning-only failure on disk.
- **Fix:**
  1. In `stream_c_spot_startup.sh`, pre-download the two unique models once sequentially (`huggingface-cli download` / Python `snapshot_download`) before spawning replicas, and launch each GPU server as an independent `systemd-run` unit (or detach cleanly without blocking `google-startup-scripts` on `wait -n`).
  2. In `HTTPWriter.complete`, treat empty/whitespace `content` as a retryable `WriterError` (with distinct logging if `reasoning_content` is non-empty) so blank replies are retried and never written to `ShardCache` or `CachedWriter`.
- **Regression tests (`tests/test_rich_records.py`):** Assert `HTTPWriter.complete` raises `WriterError` on `{"content": ""}` or `{"content": None, "reasoning_content": "..."}` and `ShardCache` does not persist empty responses.

### 11. `skip_reasoning` startup probe (`max_tokens=1`) false-passes split tags and false-fails leading whitespace; prompt-opened Harmony channels escape refusal (`68ae5e3`)
- **Locations:**
  - `heldout_bench/transport.py:92-104` (`clean_text`), `252-283` (`OpenAIChatClient.probe_skip_reasoning`, `_generate`), `443-464` (`DatabricksGatewayClient.complete`)
  - `heldout_bench/cli.py:87-90` (`_make_client`)
- **Causes:**
  1. **`max_tokens=1` probe (`transport.py:255`)** is both too short and brittle (compare `DatabricksGatewayClient.served_models()` at `L432`, which uses `max_tokens=16` for the exact same `PROBE_PROMPT`):
     - If a reasoning model emits `<think>` or `<|channel|>analysis` across ≥2 tokens (`"<"` + `"think>"`), token 1 misses `re.search(r"</?think>|<\|channel\|>analysis", ...)` (`L268`) and `clean_text("<")` is non-empty, false-passing the startup check.
     - If a valid model emits a single leading newline/space token under `continue_final_message=True`, `clean_text(content)` is `""`, raising `RuntimeError` (`L273`). `heldout_bench/cli.py:89` only catches `(GatewayError, WriterRefused)`, leaving `RuntimeError` unhandled.
  2. **Prompt-opened Harmony channel escapes refusal & counting (`L268`):** When a chat template opens `<|channel|>analysis<|message|>` inside the prompt, the completion emits `<|end|><|start|>assistant<|channel|>final<|message|>...` without literal `<|channel|>analysis` in `content`. `L268` does not match, `WriterRefused` is never raised, `clean_text()` silently strips the trace, and `reasoning_dropped` stays `False`.
  3. **Case sensitivity (`L95` vs `L59, L268`):** `clean_text()` checks case-sensitive `if "<|channel|>" in text:` while `CHANNEL` and `_generate()` use `re.IGNORECASE`.
  4. **Gateway parity (`L443-464`):** `DatabricksGatewayClient.complete()` still caches and returns empty `record["text"] == ""` permanently.
- **Fix:**
  1. Raise `probe_skip_reasoning()` `max_tokens` from `1` to `16`, and raise `WriterRefused` when `strict=True` and `not visible` (and catch `RuntimeError` or raise `WriterRefused` cleanly for `cli.py:89`).
  2. Broaden `transport.py:268` to `r"</?think>|<\|channel\|>"` and change `L95` to `if "<|channel|>" in text.lower():`.
  3. Reject empty `visible` (and ignore empty cached entries) in `DatabricksGatewayClient.complete()`, matching `OpenAIChatClient`.
- **Regression tests (`tests/test_heldout_bench.py`):** Test split-token `<think>` probe, leading-whitespace valid reply on probe, prompt-opened `<|end|><|start|>assistant<|channel|>final<|message|>OK` refusal under `skip_reasoning=True`, uppercase `<|CHANNEL|>`, and empty `DatabricksGatewayClient` reply rejection.

---

## Priority 3: Moderate — Correctness, Realism, Throughput & Memory Robustness

### 12. `incomplete_documentation` drops whole paragraphs via `splitlines()`, misses common ECOG forms, injects OOD copied-forward text, and `_clock` rejects `day_from_index == 0` (`a42e651`)
- **Locations:** `oci/evaluation/documentation_shift.py:27-55`, `heldout_bench/render.py:149-151`
- **Cause:**
  - `text.splitlines()` (`L48`) deletes an entire multi-sentence HPI/Assessment paragraph whenever any single `_STATUS` keyword (`ECOG`, `falls`, `financial`, `transportation`, `insurance`) appears anywhere in that paragraph — removing unrelated clinical narrative (comorbidities, symptoms, staging, labs).
  - `_ECOG` (`L28`) only matches `ECOG(?: performance status)? [: =]? [0-4]`, missing common phrasings like `"PS 1"`, `"performance status: 2"`, `"ECOG is 1"`, or `"Karnofsky 80%"`.
  - Appending `"Prior assessment (copied forward): {previous}."` (`L50`) on every `oncology_progress` note injects a synthetic phrase never seen in training or real EHRs (creating an OOD lexical artifact).
  - `_clock()` (`L36`) raises `ValueError` on `day >= 0`; while `heldout_bench` and `rich_records` stop at `-1`, this rejects valid baseline `day_from_index == 0` events if applied to other longitudinal cohorts.
- **Fix:** Split at sentence boundaries (preserving section headers) when stripping `_STATUS` mentions; broaden `_ECOG` to cover `"PS [0-4]"`, `"performance status (?:is |of |[:=]\\s*)[0-4]"`, and `"ECOG (?:is |score |[:=]\\s*)[0-4]"`; use natural clinical carry-forward phrasing (or reuse the stripped sentence itself) rather than a hardcoded meta-prefix; and decide explicitly whether `_clock` should enforce `day > 0` vs `day >= 0`.

### 13. Block-of-100 style assignment confounds pilots, omits styles in `38.3%` of size-500 cohorts, busts vLLM prefix caching on portal notes, and risks `max_tokens=2048` truncation (`a42e651`, `04052ad`)
- **Locations:** `synthetic_data/rich_records/corpus.py:197-208, 248-251`, `synthetic_data/rich_records/writer.py:75`, `scripts/generate_stream_c.sh:29-30`
- **Cause:**
  - `index // 100` (`corpus.py:207`) assigns one of the **3** styles (`concise`, `narrative`, `standard`) per block of 100 patients. Both `PILOT_N=40` and `PILOT_N=100` therefore test only **one** style per cohort, and `38.3%` (`93 / 243`) of size-500 cohorts randomly miss at least one of the 3 styles entirely.
  - `corpus.py:250-251` appends the clinician style directive to `base[0]["content"]` (the **system prompt**) on clinician notes but omits it on patient portal notes (`any(section.voice == "patient" ...)`). Whenever a `concise` or `narrative` patient has a portal note, the system prompt mutates mid-patient, **busting vLLM KV prefix caching** for that request.
  - `narrative` scales requested words by `1.12×`, pushing long `social_work` and `oncology_consult` notes close to `max_tokens = 2048` (`writer.py:75`).
- **Fix:** Use smaller balanced style blocks (e.g., cyclic/shuffled blocks of 10–25 patients so every pilot and size-500 cohort covers all 3 styles evenly); place the clinician-style instruction in the per-note user suffix (or phrase it in a fixed system prompt as *"for clinician-authored sections only"*) so the system prompt stays 100% constant across all notes of a patient; and raise `max_tokens` to `3072` (matching `heldout_bench`) or cap per-section targets.

### 14. FIFO head-of-line blocking in shard `flush()` stalls up to 191 B200 workers behind 5-year stragglers (`a42e651`)
- **Locations:** `synthetic_data/rich_records/corpus.py:492-511` (`generate`)
- **Cause:** `flush()` unconditionally waits on `queue[0]` (the oldest shard) in FIFO order (`[f.result() for f in futs]`), and `generate()` stops submitting new shards whenever `len(queue) >= 1 + ceil(workers / shard_size)`. With 192 workers across 8× B200 GPUs and `5y` charts taking 2–3× longer (plus repairs), a single slow patient in shard `k` stalls submission of new shards and starves up to 191 workers.
- **Fix:** Track active futures across a larger bounded window of pending patients (or flush whichever shard in `queue` completes first via `as_completed` / ready-check while preserving deterministic shard-internal patient ordering on write).

### 15. `scripts/report_stream_c_pilot.py` drops `history_days` and `style` from `summary["source"]`, masking differential attrition (`a42e651`)
- **Locations:** `scripts/report_stream_c_pilot.py:23`
- **Cause:** Aggregates pilot pass rate, repairs, and token counts without stratifying by `history_days` (`365`/`730`/`1825`) or `style` (`concise`/`standard`/`narrative`), hiding `5y` and `narrative`-style drop rates during pilot checks.
- **Fix:** Report kept/dropped counts, drop rate, mean repairs, and mean tokens broken down by `history_days`, `style`, and `writer_family`.

### 16. `multimodal_predict._read_inputs` silently accepts mismatched modality schemas between `context` and `queries` Parquets (`1315f8c`)
- **Locations:** `oci/longitudinal/multimodal_predict.py:22-48` (`_read_inputs`)
- **Cause:** `available = [name for name in fields if name in dataset.schema.names]` (`L28`) is evaluated independently for `context` and `queries`, and absent modalities are silently filled with `None` (`[]` downstream). If `context.parquet` and `queries.parquet` disagree on available modality columns (e.g., one omits `labs` or `pros`), scoring runs silently under severe train/query modality mismatch.
- **Fix:** Check `available_ctx == available_q` and raise `ValueError` naming the mismatched columns (unless an explicit allow-flag is passed).
- **Regression test (`tests/test_multimodal_inference.py`):** Pass a `context.parquet` with `(notes, vitals)` and `queries.parquet` with `(notes,)` in longitudinal mode and assert `_read_inputs` raises `ValueError`.

### 17. `PatientEncodingCache.cohort` OOM guard checks unique table rows `U` but ignores occurrence count `M` (`1315f8c`, `2322ea0`)
- **Locations:**
  - `oci/evaluation/sealed_fm_methods.py:404-407` (`PatientEncodingCache.cohort`)
  - `oci/longitudinal/model.py:1014-1035` (`_project_sentence_maxsim`)
  - `oci/longitudinal/note_numbers.py:1474-1495` (`fit_and_project_num_km`)
  - `oci/longitudinal/multimodal_pfn.py:907, 934-937` (`assemble_explicit_features_from_precomputed`)
- **Cause:** `sealed_fm_methods.py:404-407` enables `host_embeddings` only when `len(batch.unique_embs) > MAXSIM_BLOCK` (`U > 131,072`). For non-rich presets (`note_chunk_stream == False`, e.g., `multimodal_presence_2026-12-09` or `multimodal_presence_chunks64_2026-12-10`) running without `inference_batch_size` (standard sealed runs and explicit baselines), templated cohorts with high boilerplate reuse (`U <= 131,072`, but total occurrences `M` in the millions) leave `block = 0` and `gather_chunks = False`, allocating multi-GB `(M, K)` (`sim_uniq[sent_batch.flat_idx]`) and `(M, D)` (`unique_embs[flat_emb_idx]`) GPU tensors.
- **Fix:** Trigger `block = MAXSIM_BLOCK` in `_project_sentence_maxsim` whenever `not block and (table.device != device or len(sent_batch.flat_idx) > MAXSIM_BLOCK)`, and take the chunked branch in `fit_and_project_num_km` whenever `gather_chunks or table.device != dev or len(ctx_nb.flat_emb_idx) > MAXSIM_BLOCK or len(q_nb.flat_emb_idx) > MAXSIM_BLOCK`.
- **Regression test (`tests/test_multimodal_inference.py`):** Verify parity between blocked and unblocked projection when `U < MAXSIM_BLOCK < M` (using monkeypatched smaller `MAXSIM_BLOCK`).

---

## Priority 4: Low — Cleanups & Polish

### 18. Resume settings mismatch when `rich_cache_dir is None` and `rich_capture_prob > 0` (`a42e651`)
- **Locations:** `oci/longitudinal/multimodal_pfn.py:3947, 3962, 4060-4075`
- **Fix:** Normalize `eff_rich_capture_prob = float(rich_capture_prob) if rich_cache_dir is not None and rich_prob > 0 else 0.0` before both settings persistence and resume comparison (matching how `rich_note_presence_prob` / other Stream-C knobs are handled).

### 19. `multimodal_pfn_learned_columns` encodes longitudinal context + query together; `MultimodalTabularPFNMethod.predict` retains duplicate GPU tensors (`1315f8c`)
- **Locations:** `oci/evaluation/sealed_fm_methods.py:608-615, 754-764`
- **Cause:** (a) For `notes_only=False` (`L613`), `enc(rows, note_stream=note_stream)` mixes context and query rows in the boundary `temporal_chunk_size` batch when `n_ctx % temporal_chunk_size != 0`, which can perturb trailing context rows' `Z_ctx` under bf16 padding differences. (b) `predict()` keeps CUDA tensors `X_ctx, X_q, Z_ctx, Z_q` alive while `Xc, Xq` are copied to NumPy and re-uploaded inside `multimodal_pfn_predictor` across all cross-fit folds.
- **Fix:** Encode context and query slices separately in longitudinal mode (`enc(rows[:n_ctx], note_stream=note_stream.slice_patients(0, n_ctx))` and `enc(rows[n_ctx:], note_stream=note_stream.slice_patients(n_ctx, total))`), and `del X_ctx, X_q, Z_ctx, Z_q` immediately after building `Xc, Xq` in `predict()`.

### 20. `predict_multimodal` spurious `temporal_batch_size` warning & `outside_overlap` fp64/fp32 mismatch (`1315f8c`)
- **Locations:** `oci/longitudinal/multimodal_predict.py:74-76, 84-88`
- **Fix:** Guard the `temporal_batch_size` warning with `method.model.temporal_encoder is not None and (not notes_only or method.uses_note_stream)`, and compute `outside_overlap` from `prop_f32 = np.asarray(pred.prop, dtype=np.float32)` so it is consistent with the saved `float32` `propensity_score` column.

### 21. `RenderSettings` lacks `__post_init__` validation on length scales (`d985756`)
- **Locations:** `heldout_bench/render.py:43-56` vs `heldout_bench/cli.py:93-116`
- **Fix:** Add `RenderSettings.__post_init__` validating finite positive `narrative_length_scale`, finite positive per-type values, and note-type keys in `NOTE_TYPES` so direct Python callers get the same fail-closed guarantees as CLI users.

### 22. Minor `rich_records` rough edges (`a42e651`, `04052ad`)
- **Locations:**
  - `synthetic_data/rich_records/cli.py:130-131`: prints `mixed/None` for `MixedWriter` (inspect member writer names/families instead).
  - `synthetic_data/rich_records/qc.py:25`: `_JOINED_MARKER` misses truncated `<<<end>>` and punctuation-glued `."<<<end>>>` variants.
  - `synthetic_data/rich_records/corpus.py:304, 661-664`: `planned_narrative_words` and `plan_profile` omit the style length multiplier (`0.78` / `1.12`), biasing planned-vs-actual word-count calibration metrics.

---

## Suggested Fix Order

1. **Unblock CI & paired validation immediately:** Item 3 (`METHOD_CODE_FILES`), Item 2 (`referral_packet` last-day lab panels), Item 12 (`incomplete_documentation`).
2. **Fix before launching the 220k B200 Spot generation run:** Item 4 (`2y`/`5y` ED cap, `documented_row` drift, `cr_drift`, pre-dx call bloat), Item 7 (`_TRANSPORT_AVAILABLE`), Item 8 (`ShardCache` truncation/UTF-8 safety), Item 9 (`HTTPWriter` resume across server counts), Item 10 (`stream_c_spot_startup.sh` pre-warm/lifecycle + blank `content` guard), Items 13–15 (style blocks/prefix cache/`max_tokens`, FIFO `flush()`, pilot report stratification), Item 22.
3. **Fix before Stage-3 training with `rich_capture_prob > 0`:** Item 1 (`record_capture` DGP ordering / head detach / MNAR shortcut / double thinning), Item 5 (`select_patients` single-cohort collapse & `"split"` GI dominance), Item 6 (`ambulatory`/`referral` feed sync + background CPU prefetch/vectorization for `N=20k`), Item 18.
4. **Fix before held-out note rendering & small-GPU Parquet scoring:** Item 11 (`skip_reasoning` probe + Harmony + gateway empty guard), Items 16–17, 19–21.
