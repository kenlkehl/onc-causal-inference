# Code & Methodology Review Handoff (`43df850..8bc347c`, 2026-12-12)

Audit of the 11 commits since `43df850` (`562ae1d` through `8bc347c` on `feature/pfn-sealed-evaluation`). All paths below are relative to the repository root (`/data1/ken/pcori_dev/onc-causal-inference`). Inspection was strictly read-only on tracked source, configs, and docs; no sealed roots, oracle directories, or `/tmp/oci_rounds/` workspaces were accessed.

**Operational guardrails when fixing:** Leave ongoing training runs, frozen libraries, sealed data, and historical ledger entries untouched. Use temporary round fixtures, synthetic cohorts, and visible validation data for regression tests. Preserve the existing separation of predictions from oracle data and all checkpoint state-dict keys (`self.streams`, `text_stream_v2`).

---

## Priority 1: Before Rendering `rich_records_v1` or `heldout_2026-12-09` Corpora (Critical)

### 1. `rich_records` code-built boilerplate and ROS deterministically fail `outcome_terms` QC — dropping hospitalized patients
- **Locations:** `synthetic_data/rich_records/qc.py:350`, `synthetic_data/rich_records/compose.py:395-404, 1090, 1128, 1227, 1355, 1367, 1450-1462`, `synthetic_data/rich_records/corpus.py:43, 387-395`, `synthetic_data/rich_records/cohorts.py:273-288`.
- **Cause:** `qc.py:350` searches `truth._outcome` across `full_text` (which includes deterministic `IMPORTED` sections) rather than `narrative_text`, and `CODE_CHECKS = ("copied_verbatim", "imported_exact")` (`corpus.py:43`) omits `"outcome_terms"`. Meanwhile, `compose.py:1454` (`BOILERPLATE["discharge_followup"]`, attached to every `discharge_summary`) literally states:
  > `"The primary care office was notified of the hospitalization through the electronic record."`
  And `ros_text` / `BOILERPLATE` contain literal strings `"bleeding"`, `"rash"`, `"chest pain"`, `"venous thromboembolism"`, `"emergency department"`, `"depression"`, and `"delirium"`. Multiple training questions in `synthetic_data/designs/questions.json` use `"hospitalization"` (and similar terms outside `_DOCUMENTED_OUTCOME_CONCEPTS`) as `outcome`.
- **Impact:** On any cohort whose outcome is `"hospitalization"` (or `"venous thromboembolism"` / `"bleeding"` / `"rash"` / `"chest pain"`), hospitalized patients deterministically fail `outcome_terms` on every discharge summary, burn LLM repair/restart attempts on text the writer cannot edit, and are dropped without top-up (`corpus.py:387-395`) — causing severe acuity-correlated selection bias.
- **Fix:** Check `outcome_terms` on `narrative_text` (or sanitize all `IMPORTED`/`COPIED` templates against `cohort.outcome_terms`). Treat any QC failure originating in `IMPORTED`/`COPIED` text as a fatal programming error (`CODE_CHECKS`) instead of retrying and dropping patients.
- **Regression test (`tests/test_rich_records.py`):** Iterate over all 80 training cohorts with `FakeWriter` (including simulated hospitalized patients with discharge summaries and full ROS) and assert every code-built section passes `check_note` with zero `outcome_terms` hits.

### 2. `heldout_bench` cross-note contradiction check + repair prompt leaks post-diagnosis disease features into `pre_diagnosis` notes
- **Locations:** `heldout_bench/qc.py:307-345, 399-402`, `heldout_bench/render.py:97-105, 146, 160`, `heldout_bench/contexts.py:316`.
- **Cause:** `contradiction_checks(plan)` collects one patient-wide `opposite` dict across all notes — including post-diagnosis `context.features` (e.g., Hodgkin's `b_symptoms` with `terms = ("B symptoms", "night sweats", "fevers")`, `pleural_effusion`, etc.) — and passes it to `check_note` on **every** note, including `pre_diagnosis` notes. If an afebrile pre-diagnosis PCP or ED note writes *"denies fevers"*, `problems_for` (`render.py:104-105`) instructs the repair LLM writing the **pre-diagnosis** note:
  > `"The patient has this finding: B symptoms (drenching night sweats, fevers). Remove every statement that denies or contradicts it"`
- **Impact:** Direct temporal/causal leakage of post-diagnosis disease features into pre-diagnosis notes, plus confounder-correlated QC drop bias (`b_symptoms == 1`).
- **Fix:** Split chronic patient-level contradiction checks (comorbidities, insurance tier, documented pack-years/alcohol) from post-diagnosis disease-feature checks; never apply post-diagnosis `context.features` contradiction checks to `pre_diagnosis` notes, and exclude acute episodic symptoms (`"fevers"`) from global cross-note denial checks outside post-diagnosis oncology notes.
- **Regression test (`tests/test_heldout_bench_records.py`):** Verify an afebrile `pre_diagnosis` PCP/ED note stating *"denies fevers"* passes `check_note` for a Hodgkin patient with `b_symptoms = True`, and never receives a repair prompt naming `B symptoms`.

### 3. `ROUND_FEATURE_PRESET` (`multimodal_presence_chunks64_2026-12-10`) silently truncates 50–70% of note chunks on `record_realism_v1` records
- **Locations:** `oci/longitudinal/multimodal_pfn.py:232, 344-360`, `oci/rounds/methods.py:50`, `benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json:102`, vs. `docs/design_notes/record_realism_targets_2026-12-11.md:290-292`.
- **Cause:** `ExplicitFeatureConfig.max_sentences` defaults to `320` and is not overridden in `multimodal_presence_chunks64_2026-12-10`, with zero per-patient chunk-retention tracking or fail-closed check. Under `record_realism_v1`, median patients have 11,000–18,000 words (~250–400 64-token chunks) and p90 patients have 28,000–50,000+ words (~650–1,100+ chunks). The contract (`record_realism_targets_2026-12-11.md:290-292`) requires keeping ≥95% of 64-token chunks for the p90 patient and failing closed below that.
- **Impact:** `SparseTabularCausalPFN`, `MultimodalTabularPFN`, and `baselines_explicit_multimodal` on `record_realism_v1` heldout corpora (and validation tuning) silently drop >50% of p90 patients' text, and verbatim copy-forward history sections can displace clinical facts.
- **Fix:** Create a new `record_realism_v1` explicit feature preset (leaving the existing preset immutable if already referenced) with an elevated/uncapped `max_sentences` (e.g., `>= 1200` or `0 = uncapped`, optionally deduplicating identical copied-forward chunks across notes while keeping provenance/dates), return `(total_chunks, kept_chunks)` per patient from `note_clauses_with_notes`, report retention quantiles, and fail closed (`ValueError`) if p90 retention `< 0.95`.
- **Regression test (`tests/test_note_chunks.py` / `tests/test_multimodal_pfn.py`):** Construct synthetic 1,000-chunk `record_realism_v1`-length records and verify p90 retention ≥ 0.95 on the new preset and fail-closed `ValueError` when the cap forces retention `< 0.95`.

---

## Priority 2: Before Registering / Pre-Registering / Sealing Round 1 or Launching Round 2 Designer (High)

### 4. `register`, `prereg`, and `seal-run` never refuse a checkpoint trained on the wrong/discarded prior library
- **Locations:** `oci/rounds/methods.py:140-191` (specifically line 183), `oci/rounds/prereg.py:218-272, 390-507`, `oci/rounds/cli.py:434-436`, `docs/design_notes/prior_rounds_protocol.md:164-165`.
- **Cause:** `cli.py:435-436` (`library_reset`) and `prior_rounds_protocol.md:164-165` state that `register` refuses any checkpoint whose `prior_library_sha256` disagrees with the frozen round library. In reality, `methods.py:183` only logs `library_matches = current_tab.get("prior_library_sha256") == frozen["library_sha256"]` without raising, never checks `current_mm.get("prior_library_sha256")`, and neither `prereg` nor `seal-run` checks `library_matches`.
- **Impact:** Immediately relevant after the Round 1 restart (`8bc347c`): registering the superseded Round 1 checkpoint or a mismatched Stage-3 checkpoint silently succeeds through `register → prereg → seal-run`.
- **Fix:** Raise `RoundsError` in `methods.register` unless `current_tab.get("prior_library_sha256") == frozen["library_sha256"]` and (when provided) `current_mm.get("prior_library_sha256") == frozen["library_sha256"]` (allowing test stand-ins only when `tabular_methods`/`heldout_methods` are explicitly passed). Also assert `library_matches is True` in `prereg.part_b` and `verify_round_preregistration`.
- **Regression test (`tests/test_rounds.py`):** Registering a tabular or multimodal checkpoint with a mismatched/missing `prior_library_sha256` raises `RoundsError`; tampering with the ledger registration so `library_matches=False` causes `prereg` and `seal-run` to refuse.

### 5. Library profiler `eff_d` counts pure outcome-equation variables (confounders/prognostics) as effective effect inputs via nonlinear link curvature; `tol_score` is dead code
- **Locations:** `oci/rounds/profile.py:163, 191-194, 768-799, 980-983`, `benchmarks/prior_rounds/update_policy.json:99, 142-145, 171`.
- **Cause:** `profile.py:786` defines `eff_d = rms["effect"] > s.tol_effect` (`0.005`), measuring RMS change in `d = p1 - p0`. Under nonlinear links (`logit`, `probit`, `cloglog`), even when `effect = const(0)` (zero modifiers/duals, homogeneous log-OR `tau != 0`), permuting a pure prognostic/confounder shifts `lin_y` and changes `p1 - p0` by ~0.05 (10× `tol_effect`). Meanwhile, `rms["s_effect"]` (`780`) and `s.tol_score = 0.05` (`163, 192`) are computed/loaded and completely unused.
- **Impact:** Inflates `effective.d_ge1` (guardrail) and `effective.d_ge2` (functional counterpart of `grammar.effect_ge2`) purely through baseline-risk link curvature, allowing a candidate with inert effect-slot inputs to pass by strengthening outcome terms; also makes `eff_d > reads["effect"]`, corrupting `fewer_effective_than_read["effect"]`.
- **Fix:** Define effect-equation functional sensitivity via `rms["s_effect"] > s.tol_score` (optionally requiring `rms["effect"] > s.tol_effect` as well) for `effective.d_ge1`, `effective.d_ge2`, and `fewer_effective_than_read["effect"]`. Expose total RD sensitivity (`rms["effect"] > s.tol_effect`, including link curvature) as a separate diagnostic (`eff_rd_ge*`) and include `s_treatment`/`s_outcome`/`s_effect` in `rms_read`.
- **Regression test (`tests/test_library_profile.py`):** A logit-link program with 2 strong confounders, `effect = const(0)`, and `effect_size = 0.6` must report `eff_d == 0` (effect-slot sensitivity) while total RD sensitivity detects the baseline-risk curvature separately.

### 6. `library profile --against N-1 --library unchanged=round_{N-1}.json` silently drops `unchanged`
- **Locations:** `oci/rounds/cli.py:292-296, 320`, `benchmarks/prior_rounds/update_policy.json:5`, `benchmarks/prior_rounds/agents/prior-designer.md:49`.
- **Cause:** `targets = [(f"baseline_{round_label(int(args.against))}", base_path)] + [t for t in targets if t[1] != base_path.resolve()]` strips any explicit `--library` whose resolved path equals `round_{N-1}.json` (and does not guard against an explicit `--library` label colliding with `baseline_{round}`).
- **Impact:** Running the exact documented command in `update_policy.json:5` drops `unchanged` from `comparison["candidates"]` and `comparison["ranking"]`; running the standalone command in `prior-designer.md:49` leaves `len(results) == 1`, so `comparison.json` and `comparison.md` are never written.
- **Fix:** Only deduplicate against `base_path.resolve()` when `--library` is omitted. When `--library` entries are provided explicitly, keep them all (reusing the baseline's profile dict under the candidate label when paths match to avoid recomputation) and reject any explicit label equal to `f"baseline_{round_label(int(args.against))}"`.
- **Regression test (`tests/test_library_profile.py`):** Verify `--against 1 --library unchanged=benchmarks/prior_rounds/library/round_01.json` includes `unchanged` in `comparison["candidates"]` and `comparison["ranking"]` and writes `comparison.json`.

### 7. `profile_readiness` (`library freeze` audit gate), `compare()`, and `evaluate_targets()` can be bypassed via skipped layers / fallback presets, and have a sign-reversal bug on two-sided bands
- **Locations:** `oci/rounds/profile.py:1498-1521, 1589-1676, 1707-1737, 1765`, `oci/rounds/cli.py:345-380`.
- **Cause:**
  1. In `evaluate_targets`, skipped target metrics return `dist = None` (contributing `0` to `sum_scaled_distance`), and skipped guardrails/counterparts return `ok = None`, which `rank_candidates` does not reject (`if g["ok"] is False`).
  2. `compare()` does not verify matching `skipped`, `preset` (or resolved `context_sizes`), or `multimodal_preset`.
  3. `profile_status()` / `profile_readiness()` never verify `skipped == []`, `preset["definitive"] is True`, `multimodal_preset`, `policy["sha256"]`, minimum draw counts, or `comparison.json` schema/settings/guardrail validity.
  4. `profile.py:1619` (`c_value - c_prev >= -slack`) permits zero functional gain (`0.0 >= 0.0`) and reverses direction on two-sided bands (`grammar.ge4_inputs`, `[0.20, 0.35]`): reducing `ge4_inputs` from `0.42` down to `0.30` moves toward the band, yet line 1619 demands `effective.any_ge4` *increase*.
- **Fix:**
  1. Treat any `None` policy target, guardrail, or functional metric as incomplete/rejected in `evaluate_targets` and `rank_candidates`.
  2. Require identical `skipped`, `preset`, resolved `context_sizes`, and `multimodal_preset` in `compare()`.
  3. Require `skipped == []`, `preset["definitive"] is True`, matching `multimodal_preset`, current `update_policy.json` SHA-256, and full draw counts/seed set in `profile_status()` and `profile_readiness()` (including `comparison.json`).
  4. Make functional counterpart checks direction-aware (explicit `"direction": "same"|"opposite"` in `update_policy.json`, multiplied by `sign(value - prev)` for two-sided bands) and require strict improvement (`> 0`) when `functional_slack == 0`.
- **Regression tests (`tests/test_library_profile.py`):** Confirm skipped layers cannot win `rank_candidates` or pass `library freeze`; confirm downward move of `ge4_inputs` from `0.42 → 0.30` expects `effective.any_ge4` to decrease; confirm zero-gain counterpart fails at `slack = 0`.

### 8. Prior designer barrier leaks `*_challenger.md`, leaves per-spec `val/results.json` readable via Bash, and allows Bash edits to `update_policy.json` in the clone
- **Locations:** `oci/rounds/barriers.py:90-92, 434-468, 490-496, 807-811`.
- **Cause:**
  1. `barriers.py:493` copies `env.feedback_dir.glob("*.md")` — pulling `round_NN_challenger.md` into the designer clone (unlike line 234, which filters `*_challenger.md` for the challenger).
  2. `designer_denied_paths` (`451-454`) omits `artifacts/prior_rounds/round_*/val/` and `env.feedback_dir` in the main checkout. Because the designer's sandboxed Bash can read non-denied files in the main checkout (tested by `cat-main-checkout-file` at line 791), it can read `artifacts/prior_rounds/round_{N-1}/val/results.json`, exposing per-spec scores keyed by `spec_sha256` and `dgp_program_sha256`.
  3. `DESIGNER_NO_EDIT` (which includes `update_policy.json`) blocks only the `Edit` tool and patch export, not Bash writes inside the clone, and `designer_probes` (`807-811`) has no selftest probe for `update_policy.json`.
- **Fix:** Filter `barriers.py:493` to `*_designer.md`; add `env.feedback_dir` and `sorted(p / "val" for p in env.artifacts.iterdir() if p.is_dir())` to `designer_denied_paths`; `chmod 0444` `DESIGNER_NO_EDIT` files in the designer clone; verify `update_policy.json` SHA-256 in `profile_readiness`; add selftest probes for `val/results.json` read-denial and `update_policy.json` write-denial.
- **Regression test (`tests/test_barriers.py`):** Verify `build_designer_checkout` excludes `*_challenger.md`, `designer_denied_paths` includes `round_01/val` and `feedback`, and `update_policy.json` is read-only in the clone.

### 9. Single-program / single-cluster groups emit zero-width (or within-program-only) CIs and spurious `p ≈ 0.0002`
- **Locations:** `oci/evaluation/cate_metrics.py:401-410, 511-517, 561-567, 617-625`.
- **Cause:** `_program_fields`, `aggregate`, `aggregate_pooled_skill`, and `paired_pooled_skill_difference` all gate bootstrapping on `len(records) > 1` (cohorts) rather than `len(clusters) >= 2` (programs/clusters). A single program produces multiple context sizes/draws (`len(records) > 1`, `len(clusters) == 1`): with 1 draw/world this yields identical replicates, a zero-width CI `[mean, mean]`, and `p = 2 / (n_boot + 1) ≈ 0.0002`; with `k > 1` draws/worlds it emits within-program-only variance labeled as a program-level 95% CI.
- **Fix:** Require `len(clusters) >= 2` in `_program_fields` (otherwise return `None` for `program_ci_low`, `program_ci_high`, `program_p_value`), and likewise require `len(clusters) >= 2` before emitting top-level cluster-bootstrap CIs/p-values.
- **Regression test (`tests/test_cate_metrics.py`):** Pass 1 program with 6 context sizes (1 draw and 3 draws) and verify `program_ci_low is None`, `program_ci_high is None`, and `program_p_value is None`.

---

## Priority 3: Cross-Generator Realism, Writer Guards & Note-Timing Alignment (High)

### 10. Encounter-definition divergence between `heldout_bench` and `rich_records` shifts `pro_completion_rate`, `cross_modal_burst_7d`, and `events.py` features
- **Locations:** `heldout_bench/modalities.py:714-753, 957-959, 986-992` vs. `synthetic_data/rich_records/simulate.py:856-889` & `documented.py:129-141, 161-162`; `oci/longitudinal/events.py:513, 683, 723, 766`.
- **Cause:** `heldout_bench` emits `outpatient` encounters only for primary care, oncology consult/progress, and `lab_only` visits, and emits **one** `inpatient` encounter per stay (discharge day, CPT `99238`). `rich_records` emits `outpatient` encounters for imaging, pathology, nursing symptom visits, social work, and `lab_only` (which can collide same-day with clinic visits, double-counting rows in `documented.py:161`), and emits **one `inpatient` encounter per hospital day** (`99223`/`99232`/`99239`).
- **Impact:** Systematically shifts `pro_completion_rate`, `cross_modal_burst_7d`, and downstream `events.py` features (`inpt_total`, `inpt_180`, `pres_encounters_*`, `xm_burst7`, `xm_pro_per_outpt`) between `rich_records` training and `heldout_bench` evaluation.
- **Fix:** Specify exact encounter-emission rules in `docs/design_notes/record_realism_targets_2026-12-11.md` and align both generators (computing `pro_completion_rate` on distinct clinic-visit days, never raw row counts). Add a cross-generator contract test.

### 11. `heldout_bench` timeline collisions, `social_work` QC contradiction bypass, and OpenAI writer-guard alias bypass
- **Timeline collisions (`heldout_bench/modalities.py:664-669, 776, 783, 797`, `scaffold.py:1365-1370`):**
  - `inpatient_days` is `range(d + 1, discharge + 1)` — omitting ED/admission day `d`. Subsequent placement of `phone`, `result` calls, `social_work` follow-ups, and `interval_imaging` excludes `inpatient_days`, not `ed_days`, creating same-day collisions with emergency admissions.
  - Line 664 checks only `first_oncology` and `final`, not `diagnosis_day` or `report_days.values()`, allowing a stay to start before `diagnosis_day` and discharge on/after it — emitting post-diagnosis oncology follow-up boilerplate before any consultation exists.
  - **Fix:** Exclude `inpatient_days | set(ed_days)` from outpatient ancillary/phone events and guard stays against `diagnosis_day` and `report_days.values()`.
- **`social_work` contradiction bypass (`heldout_bench/qc.py:399-402`, `scaffold.py:837-853, 1057-1059`):**
  - `_sw_screening` attaches `insurance_tier`, `transport_barrier`, `financial_distress`, and `outside_fragmented_care` with `placement="imported"`, but `qc.py:399` sets `carried = {f.variable for f in note.facts}` without filtering `f.placement == "narrative"`, exempting the LLM narrative of `social_work:psychosocial assessment` from contradiction checking on all 4 SES variables.
  - **Fix:** Filter `carried = {f.variable for f in note.facts if f.placement == "narrative"}` (matching `stated` on line 386).
- **OpenAI writer-guard bypass (`heldout_bench/transport.py:156-158, 176`):**
  - `OpenAIChatClient.served_models()` reads only `item["id"]`, ignoring `item.get("root")` and response `data.get("model")` (unlike `rich_records/writer.py:135, 142`). Serving a denied family with `--served-model-name inkling-...` bypasses `writer_guard.py`.
  - **Fix:** Inspect both `item["id"]` and `item.get("root")` in `served_models()` and verify `data.get("model")` in `complete()` against `writer_guard.classify()`.

### 12. `compute_note_days` (`fa54ee1`) silently clamps post-index notes (`day_from_index > 0`), breaks `prepare_v23_cache` on undated rows, and diverges from `_note_relative_days`
- **Locations:** `oci/longitudinal/note_numbers.py:245-281`, `oci/longitudinal/mmai_v23.py:655-677, 1755-1775`, `oci/longitudinal/multimodal_pfn.py:569`.
- **Cause:**
  1. `compute_note_days` runs `min(0.0, float(v))` on `day_from_index > 0` instead of raising `ValueError` like `events.py:392`, silently masking post-index leakage whenever notes are encoded without `patient_presence_vector`.
  2. `mmai_v23.prepare_v23_cache` (`1766`) calls `note_clauses_with_notes(...)` with the new default `undated_note_days="error"` (and exposes no override), crashing if any row in `all_synthetic_notes.parquet` lacks a date despite lines `119, 690, 1757` explicitly handling undated notes.
  3. `mmai_v23._note_relative_days` (`655-677`) bypasses `compute_note_days`, silently returning `[]` for undated notes and ignoring ISO dates when mixed.
  4. `precompute_cohort_raw_features` (`multimodal_pfn.py:569`) does not thread `undated_note_days`, blocking the documented explicit opt-in (`note_numbers.py:263`).
- **Fix:** Raise `ValueError` on `day_from_index > 0` in `compute_note_days`; unify `_note_relative_days` with `compute_note_days`; thread `undated_note_days` (default `"error"`) through `prepare_v23_cache` and `precompute_cohort_raw_features`.

### 13. `rich_records` pre-biopsy cancer coding, staging-only PCP orders, and temporal/clinical incoherencies
- **Locations:** `synthetic_data/rich_records/simulate.py:402-409, 426-430, 467, 561-606, 755, 763, 807-815, 859`, `compose.py:239, 305-311, 335, 430, 553`, `cohorts.py:79, 150`.
- **Issues:**
  1. `diagnosis = min(pathology_day, imaging_day) = imaging_day` for 16/17 cancers (`pathology_first=False`), stamping malignant ICD-10 codes and confirmed cancer PMH before tissue biopsy; pre-diagnosis PCP notes also order staging-only scans (`PET/CT` for melanoma, skeletal survey for myeloma).
  2. `static.deficits["weight_loss"]` is evaluated at `consult_day` (up to day `-300`), not index, contradicting imported vital-sign weights and `weight_change_180` in later notes.
  3. `simulate.py:755` has a dead disjunct (`day in fever_days or (... and day in fever_days)`), and `807/815` only attach `complaint` on admission day so acute inpatient vitals snap back to normal on hospital day 2 rather than decaying.
  4. `call_days` (`467`) samples with replacement across all `DAYS`, and `_place(..., set(), ...)` (`579, 592, 600, 606`) never excludes ED visits or diagnostic anchors; `lab_only` (`604-607`) can occur after the final oncology note (leaving latest core labs unmentioned in notes).
  5. `compose.py:430` hardcodes `"Neck: Supple, no lymphadenopathy."` on every full physical exam regardless of nodal disease features; `creatinine` (`763`) has zero chronic renal drift.
- **Fix:** Anchor confirmed malignancy diagnosis/ICD-10 at `pathology_day` and separate initial workup vs. staging imaging; compute `weight_loss` dynamically / at index; propagate stay `complaint` with `acute` decay into inpatient vitals and fix the dead `infection` branch; exclude `ed_days | anchors | clinic_days` from ancillary placements; condition neck exam on nodal features and add chronic creatinine drift.

---

## Priority 4: Moderate Protocol, Completeness, QC, and Reporting Issues

### 14. Record programs can inflate DL by `+6 bits` via `"level"` on non-categorical columns and can read unordered categoricals without `"level"`
- **Locations:** `oci/rounds/heldout.py:372-385`, `causal_programs/program.py:300-311`, `causal_programs/grammar.py:847-853`.
- **Cause:** `heldout.py:377-378` only checks `level >= column_levels[name]` when `name in column_levels`. Columns without `levels` in `schema_json` (all continuous, count, binary like `diabetes`, and ordinal like `ecog`) accept arbitrary `level ∈ 0..63`, pricing each leaf at `+6.0 bits` (`levels = 64`) while `expr.py:174-175` evaluates `{"op": "col", "name": "diabetes", "level": 1}` identically to `{"op": "col", "name": "diabetes"}`. Conversely, bare `col` reads (missing `"level"`) on unordered `categorical` columns (e.g., `hnscc.primary_site`) are accepted and treated as continuous integers.
- **Fix:** In `heldout.submit` for `kind == "record"`, reject any `level` read on a column not declared `type == "categorical"` (or missing from `column_levels`), and reject any bare `col` read missing `"level"` on a `categorical` column.

### 15. `_heldout_completeness` accepts partial/interrupted record-program generation
- **Locations:** `oci/rounds/heldout.py:744-785`.
- **Cause:** Line 764 marks a record spec `covered` if *any single cohort* with its prefix exists on the arm, without checking that `coverage.json` exists, matches the arm's current finished corpora/generators, or satisfies `draws_added + draws_present + draws_degenerate == compatible_corpora * draws_per_spec`.
- **Fix:** Require a valid `coverage.json` matching the arm's finished corpora across expected generators when `record_specs` is non-empty, and verify exact expected draw accounting per spec.

### 16. `state.library_grammar` loads all burned plugins instead of `library["plugins"]`
- **Locations:** `oci/rounds/state.py:241`, `oci/tabular_pfn/program_prior.py:287-322`, `causal_programs/plugins.py:133-136`.
- **Cause:** Training loads only hash-verified directories declared in `library["plugins"]`, whereas `state.library_grammar` loads every directory under `benchmarks/prior_rounds/burned/round_*/plugins/*`.
- **Impact:** Two burned rounds defining the same `plugin.<stem>.<op>` name with different bytes will crash `library freeze`, `heldout submit`, and `reserve submit` (`ValueError: op ... is already registered`) even when the library did not promote both; promoted plugins outside `burned/` fail at submit time.
- **Fix:** Load and SHA-256-verify only `library.get("plugins")` in `state.library_grammar`, matching `program_prior._register_library_plugins`.

### 17. `provenance.evidence` omits `preprocessing` & featurizer verification; rolling `baseline_hparams_raw_x.json` overwrites earlier rounds
- **Locations:** `oci/rounds/provenance.py:150, 203-297`, `oci/rounds/methods.py:162-164`, `benchmarks/prior_rounds/baseline_tuning_rounds_2026-12-11.json:77`.
- **Cause:** `_check_record` does not verify `record.get("preprocessing") == cate_baselines.PREPROCESSING_VERSION` or check that `methods_spec`'s baseline `featurizer` matches `grid["suites"][suite]["featurizer"]`. Additionally, all rounds' `methods_round_NN.json` point to a single rolling `baseline_hparams_raw_x.json`, so Round 2 tuning breaks Round 1's on-disk provenance alignment (even though `raw_x_round_01.json` is stored per round).
- **Fix:** Check `preprocessing` and normalized `featurizer` equality in `provenance.evidence` and pin `"preprocessing"` in Part B; either store per-round raw-X settings (`baseline_hparams_raw_x_round_NN.json`) or document the rolling-file convention explicitly.

### 18. Non-monotonic `pro_recency_days` sentinel; ceiling missing 6 contact columns; `sealed_fm_methods` `cluster_key`; secondary-group `program_key`
- **`pro_recency_days` (`heldout_bench/modalities.py:962`, `rich_records/documented.py:165`, `record_realism_targets_2026-12-11.md:271`):** Returns `180` for 0 PROs while patients whose last PRO occurred before day `-180` receive values `> 180` (appearing less recent than 0-PRO patients). Filter `d >= -180` before defaulting to `180` (matching `days_since_triage_call`), or use `366`/`NaN`.
- **`documented_covariate_ceiling` (`oci/evaluation/sealed_ceiling.py:70-100, 234-244, 295-309`):** Drops the 6 note-contact columns from `documented_frame`, relying on `mmai_v23.extract_note_timeline_and_cadence_features` which only counts `("clinical_note", "imaging_report", "pathology_report", "ngs_report")` (`mmai_v23.py:319`), understating the notes-observable ceiling on contact-cadence mechanisms. Keep the 6 deterministic note-contact columns in `documented_frame` or parse note headers.
- **`sealed_fm_methods.py:334`:** Passes `corpus_id=spec.corpus_key` instead of `spec.cluster_key` (overwritten inside `sealed.py`, but inconsistent for direct callers).
- **Secondary groups & tabular `"programs"` (`oci/rounds/report.py:290, 295`, `oci/evaluation/cate_metrics.py:396, 719`):** `cell:` and `equity:` groups omit `program_key=PROGRAM_KEY`; tabular JSON emits `"programs": 0` because tabular metadata stores `spec_sha256` rather than `program_sha256` (Markdown uses `program_clusters`). Also document that on the combined Reserve `heldout` pool, `_program_cluster_index` treats record programs and designed draws on shared `test_shift` worlds as independent top-level clusters (nested approximation to a crossed programs × worlds design).

### 19. QC regex false positives/blind spots, unenforced drop-rate gates, and Stream B profiler mismatch
- **`heldout_bench/qc.py:72, 76`:** `OUTCOME_PATTERNS` (`\bresponse\b`) and `PLAN_PATTERNS` (`plan(?:s|ned)? to (?:start|begin|initiate|treat|give)`) false-positive on supportive inpatient care (*"good response to IV fluids"*, *"plan to start antibiotics"*), biasing drops toward sicker/hospitalized patients. Tighten to oncologic phrases.
- **`rich_records/qc.py:39, 461-464`:** `_NUMBER` fails on comma-grouped numbers (`LDH 1,250 U/L` parses as `1`), causing false failures on high-LDH patients (`>= 1,000 U/L`), and `truth_for.conditions` omits `weight_loss`, `adl_help`, and `outside_fragmented_care`.
- **Drop-rate gates (`heldout_bench/export.py:418, 760, 786-820`; `rich_records/corpus.py:387-395`):** `drop_rule_met` (`<= 10%`) is logged without failing closed in `generate_corpus` / `verify_arm`; `rich_records` has neither top-up nor drop-rate checks.
- **Stream B profiling (`oci/rounds/profile.py:1318-1322, 1440`):** When Round *N* has no multimodal preset yet, `training_library_share` falls back to Round 1's `0.5` instead of reading `library.stream_b["library_prob"]` like `scripts/train_programs_round.sh:184-191`; line 1320 uses canonical SHA-256 lookup to label `"named"`, misclassifying grammar draws that canonically equal a small named anchor (use `library.named_label(program) is not None`).

---

## Documentation vs. Implementation Mismatches

| Document / Location | Code / Location | Discrepancy |
|---|---|---|
| `docs/design_notes/prior_rounds_protocol.md:64, 96` | `oci/rounds/config.py`, `heldout.py`, `benchmarks/prior_rounds/program.json` | Still says `--kind tabular\|table` and `targets.table`; code uses `record` and rejects `table`. |
| `docs/design_notes/prior_rounds_protocol.md:164-165` & `oci/rounds/cli.py:435-436` | `oci/rounds/methods.py:183-190` | Claims `register` refuses mismatched checkpoint library hashes (see Item 4). |
| `oci/rounds/prereg.py:306-307` | `oci/evaluation/cate_metrics.py:629-635` & `prior_rounds_protocol.md:263` | Part A writes one-sided inequalities (`> 0`), while `bootstrap_p_value` computes a two-sided p-value (`2 * min(below, above)`). |
| `oci/rounds/barriers.py:942` | `oci/rounds/heldout.py:326-327, 343-344` | `barrier run --role reserve-author` requires `round_01` frozen; direct `reserve submit` falls back to `default_grammar.json` if no round library is frozen (e.g., after `library reset --round 1`). |
| `docs/design_notes/prior_rounds_protocol.md:252` | `oci/rounds/report.py:290, 295` | States every group aggregate carries both intervals; `cell:` and `equity:` omit `program_key`. |

---

## Verified Clean (No Changes Needed)

- **`modalities` rename (`df4ae1d`):** Clean across `events.py`, `model.py`, `multimodal_pfn.py`, `synthetic_data/`, `heldout_bench/`, and `oci/evaluation/`; zero lingering `has_pro_stream` references; checkpoint state-dict keys (`self.streams`) and `text_stream_v2` featurizer identity cleanly preserved.
- **`FrozenEvaluator` vs. `causal_programs/expr.py`:** Operator and frozen-statistics replay semantics match.
- **`ContextPreprocessor` v2 + elastic-net wrappers (`cate_baselines.py`, `elastic_net_nuisance.py`):** Constant/all-missing columns, independent missingness indicators, and `intercept_only_` fallback are sound.
- **Row-scaled `oci_baseline_tuning_v3` & `split_feasibility`:** Candidates resolve identically across `tune_cate_baselines.py` and `cate_baselines.py`; `FOREST_MAX_SAMPLES = 0.45` matches `CausalForestDML`.
- **`provenance.designed_inputs_sha256` stability:** Adding val program draws does not alter `designed_inputs_sha256` (`export.py:742-750` excludes `oracle/` from `manifest["files"]`).
- **`notes_only` derivation & `cluster_key` grouping (`export.py`, `heldout_data.py`, `sealed.py`):** `notes_only` uses `notes_only_world.parquet`, and `sealed.py` forces `corpus_id = spec.cluster_key` for all derived views.
- **`program_prior.py` named-program validation & `state.effective_ledger` reset filtering:** Strictly rejects `kind != "tabular"` named macros and filters pre-reset pool/library events deterministically.
