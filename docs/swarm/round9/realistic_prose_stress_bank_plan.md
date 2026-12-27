# Round 9 Frozen Realistic Oncology-Prose Stress Bank — Architecture & Audit Plan (Rev 4 Multi-Note — `6–13` Discrete / `6–8` S3 Long Messy Copy-Forward EHR Charts, Closing ALL 11 External Astra Prose Audit #1 Findings)

- **Authors:** `adversary-r9` (Rev 1–2) & `prose-gen-r9` (Rev 3 Option 1 Multi-Note EHR `#807`/`#821`; **Rev 4 Remediation `#971` closing ALL 11 findings `P0-01`, `P1-01`–`P1-06`, `P2-01`–`P2-04` of `docs/swarm/round9/astra_audit_prose_01.md`**)
- **Review Integration:** Incorporates all 9 binding Honesty Guardrails (`PG-1`–`PG-5` `#770`; `PG-6`–`PG-8` `#809`; `PG-9` `#822`), all 5 Theorist mathematical/identification fixes (`#771`), M1g/M1i/M1j `P0-D01` globally-$C^1$ cross-visit SI log-ratio wave (`#835`), `P1-D01` pinned 50/50 config-aware recursive local HF tokenizers (`#796`/`#813`), permanent `sn4622` ban (`#837`/`#971`), and full remediation of External Astra Prose Audit #1 (`P0-01`, `P1-01`–`P1-06`, `P2-01`–`P2-04`).
- **Status:** **REV 4 BUILT, SHA-256 LOCKED, & READY FOR INDEPENDENT REV 4 TRI-AUDIT (`adv_r9_prose_dev` STRICTLY LOCKED)** — ZERO core Round 9 files, `oci/`, `anti_cheating.py`, or `run_sealed_eval.py` touched; strictly decoupled from core 26-law Round 9 (`adv_r9_dev` / `adv_r9_sealed`) and core Gates 1–6.
- **Target Integration:** Pre-registered Supplemental Round 9 Realistic-Prose Stress Tier (`adv_r9_prose_dev` / `adv_r9_prose_sealed`).

---

## 1. Offline Single-Server Nemotron-120B vLLM Infrastructure & Restricted Provenance (`#837`, `#971`, `P2-03`)

All Rev 4 offline bank construction & blind `temp=0.0` verification ran strictly against the dedicated FP8 LAN vLLM server (`enable_thinking=False`, `force_close=True`, `concurrency=160`, **`0` traffic to permanently banned host `sn4622130540`**):

| Endpoint | Served Model & Configuration | Usage Scope |
|---|---|---|
| `http://camus.dfci.harvard.edu:8001` | `RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8` (`enable_thinking=False`) | All Rev 4 fresh generation (coin-flip equal-shape minimal-pair assertions, rendered-4gram-clean frames, S3 replacement skeletons, prefix-floor shell replacements) & Stage-2 blind `temp=0.0` clinical-state/fluency verification |

**Restricted Provenance Retention & Exact Component Origin Transparency (`P2-03`):**
- All intermediate build caches and the complete restricted provenance ledger live strictly **outside the git repository** at `/data1/ken/pcori_dev/r9_prose_rev4_cache/` (NEVER `/tmp`, NEVER tracked in git).
- `/data1/ken/pcori_dev/r9_prose_rev4_cache/provenance_rev4.json` (SHA-256 `d961f736f75dd3b3e055e3935fe4d371dbe11067735a8e9aae05d0fbbcb38226`) preserves the builder SHA-256, endpoint, model ID, pinned 50-tokenizer custody count, `1,792,534` rendered 4-gram inventory count, frozen asset Merkle record-hash roots, aggregate Stage-1/Stage-2 attempt and acceptance counts, and exact 18-bit audit diagnostics.
- **Frozen Record Origins (`9,280` records/split):**
  - `k_curr` (`5,952/split`) & `k_stale` (`1,152/split`): `100%` `server_idx = 1` (freshly assembled from `camus:8001` coin-flip equal-shape minimal pairs + Rev 4 rendered-4gram-clean frames).
  - `ehr_shell` (`1,536/split`): `100%` `server_idx = 1` (pre-existing Rev 3 `172.24.216.113:8002` shells surviving Rev 4 `1,792,534`-4gram & prefix-floor scrub + fresh `camus:8001` replacements).
  - `s3_kernel` (`640/split` single shared exchangeable inventory): `dev` = `398` `server_idx = 1` + `242` `server_idx = 0`; `sealed_eval` = `395` `server_idx = 1` + `245` `server_idx = 0` (historical pre-`#837` clean skeletons surviving Rev 4 `1,792,534`-4gram & floor scrub + `297` fresh `camus:8001` replacements; `server_idx` is strictly independent of `(early, recent)` visit role by fair per-patient coin assignment).

---

## 2. Standalone Frozen Bank Architecture & Governance (`PG-3`, `PG-5`, `PG-8`)

**Nemotron-120B is used strictly ONCE offline during bank construction and verification — NEVER during study sampling or estimator evaluation.** Evaluation remains 100% deterministic, offline, and SHA-256 locked.

### 2.1 File Layout & Zero-Interference Isolation
All prose-bank artifacts live in 7 standalone owned files completely isolated from core Round 9 `adversarial_healthcare_r9_dgps.py` and `oci/`:
- **Offline one-time builder & 3-stage certifier:** `scripts/swarm/build_r9_realistic_prose_bank.py` (never imported by evaluators/estimators).
- **Frozen deterministic (`mtime=0`) compressed offline banks (SHA-256 pinned in code + manifest):**
  - `benchmarks/swarm_bench_v1/assets/r9_prose_dev_bank.jsonl.gz` (`9,280` records, `2,221,019` bytes, strictly LOCKED until independent Rev 4 Tri-Audit clears)
  - `benchmarks/swarm_bench_v1/assets/r9_prose_sealed_bank.jsonl.gz` (`9,280` records, `2,225,090` bytes, strictly LOCKED, `adv_r9_prose_sealed_runs: 0` until M4 clean-HEAD freeze)
- **Standalone offline DGP loader, long copy-forward EHR assembler, & exact-oracle sampler:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py`
  - Exports `get_adversarial_healthcare_r9_prose_dev_laws()`, `get_adversarial_healthcare_r9_prose_sealed_eval_laws()`, `compute_r9_prose_dev_manifest()`, `compute_r9_prose_sealed_eval_manifest()`, `R9_PROSE_DEV_BANK_SHA256`, `R9_PROSE_SEALED_BANK_SHA256`.
  - Uses deterministic per-row BLAKE2b-128 / PCG64 streams + prefix-invariant cell permutations (bit-exact `0.0` ULP query-prefix invariance verified across ALL `48/48` draws; opaque random hex `study_id`; empty `manual_feature_names`).
- **Dedicated unit, anti-shortcut, & integrity suite (`12/12` tests):** `tests/test_adversarial_healthcare_r9_prose_dgps.py`
- **Public dev-only manifest (Strict Secrecy Firewall):** `docs/swarm/round9/dgp_manifest_r9_prose.md` — documents `adv_r9_prose_dev` ONLY; ZERO `adv_r9_prose_sealed` cancer domains, concepts, personas, analytes, SI units, channels, codebooks, or sample notes ever disclosed.

### 2.2 Anti-Cheating & Sealed-Runner Registration (`PG-3`, Astra Audit #1 §4.3)
Applied strictly **after** independent Rev 4 Tri-Audit clears with `0` open P0/P1 findings (and strictly post-M3 so core Round 9 freeze is untouched):
1. Register in `benchmarks/swarm_bench_v1/anti_cheating.py`: `adversarial_healthcare_r9_prose_dgps`, `build_r9_realistic_prose_bank`, `adv_r9_prose_dev`, `adv_r9_prose_sealed`, `r9_prose_dev_bank`, `r9_prose_sealed_bank`, `benchmarks/swarm_bench_v1/assets`, `.jsonl.gz`, `/data1/ken/pcori_dev/r9_prose_rev4_cache`, all prose law IDs & case variants, generic assertion-cue wordlist guard, and formatting/sentence-shape leakage fixtures.
2. Register `adv_r9_prose_sealed` as a locked sealed suite (`adv_r9_prose_sealed_runs: 0`) in `scripts/swarm/run_sealed_eval.py`.
3. Hold `adv_r9_prose_dev` strictly **LOCKED** until independent Rev 4 Tri-Audit clears with `0` open P0/P1 findings and registration is verified.

---

## 3. Rev 4 Compositional Coin-Flip Equal-Shape & Multi-Note Copy-Forward EHR Architecture (`P0-01`, `P1-01`–`P1-06`, `P2-04`)

### 3.1 Four Component Pools per Split (`dev` vs `sealed`) & Pool (`ctx` vs `q`) — Explicit Scope Qualifications (`AUD-PROSE-P1-1`, `P1-05`)
- **100% Disjoint Across `dev` vs `sealed`:** Cancer domains, full clinical target entities/concepts, state-blind frames, EHR boilerplate/interim shells, authoring personas, structured channels, encounter settings, ICD/CPT codebooks, note types, `S3` physical SI units (also 100% disjoint from core `adv_r9_sealed`), AND within-study `ctx`-vs-`q` contrast cues (`ctx -> q` scoped word-BoW `<= 0.5438` on every bit).
- **Explicit Scope Qualifications:**
  1. **Option A Cross-Split Generic-Cue Scope (`AUD-PROSE-P1-1`):** Generic English equal-shape negation/temporal/hedging cues are shared across `dev` and `sealed`. The bank therefore evaluates cross-domain transfer under shared generic English assertion conventions (NOT cross-split lexical cue disjointness), protected by single-study `fit_predict(study)` execution and post-M3 `anti_cheating.py` generic cue-wordlist guards.
  2. **Scoped Word-BoW Hardness (`P1-05`):** Lexical suppression is explicitly scoped to word-level `Tfidf(word 1–2)` (`[0.4515, 0.5438]` on `K_curr`, `[0.4431, 0.5404]` on full notes) rather than unrestricted character-gram probes.
1. **Coin-Flip Equal-Shape Minimal-Pair Current Clinical Kernels (`K_curr` — `180–260` words, `P0-01` closed):**
   - **State-Blind 4-Section Frames (`HPI:`, `Interval History:`, `Labs/Imaging:`, `A&P:`):** Generated with **ZERO knowledge of `(b1, b2, b3)`** and deterministically verified concept-free & rendered-4gram-clean (`0 / 1,792,534` hits).
   - **Coin-Flip Equal-Shape Minimal-Pair Assertions (`P0-01` structural closure):** Six mutually disjoint, verified `0/50`-tokenizer-diff, exact equal-word-length-sequence mid-sentence cue tables (`neg_ctx`, `neg_q`, `tmp_ctx`, `tmp_q`, `hdg_ctx`, `hdg_q`) generate paired `(pos, neg)` 2-sentence assertions with **exact character-length, sentence-count, ordered-word-length-sequence, punctuation, capitalization, AND `0/50`-tokenizer-count identity** on BOTH `S1` and `S2`. Stage 2 blind `temp=0.0` verifies clinical polarity AND fluency on **BOTH** halves; an independent fair coin flip then keeps **ONLY ONE** half per independent pair and permanently discards the other (`P(shape | V=1) === P(shape | V=0)` with zero 5-fold CV twin anti-correlation!). During kernel assembly, `(a_s1, a_s2)` are inserted at **randomized split positions** inside each frame section, eliminating deterministic assertion placement while Soft-Minimax 50-tokenizer twin matching (`DEAD_M=0.011`) locks all `900/900` OOF tokenizer checks `<= 0.5465` and all `900/900` `ctx -> q` checks `<= 0.5468`.
   - Asymmetric zero-duplication cell pools: **`200` certified `ctx` + `48` certified `q` kernels per cell** (`1,600 ctx + 384 q` per scenario = `5,952` `K_curr` per split), sampled **strictly WITHOUT replacement** within every study (`0%` verbatim 5-fold CV `K_curr` overlap).
2. **Disjoint Stale Carried-Forward Clinical Kernels (`K_stale` — `180–260` words, `S1, S2, S4`):**
   - Drawn from a **100% disjoint pool** (`K_stale_pool ∩ K_curr_pool = ∅`, **`32` `ctx` + `16` `q` per cell** = `1,152` per split, exact persona balance) so `K_stale` never collides with `K_curr` even when `Z_stale == Z_cur` (`PG-9` #2).
   - Sampled strictly **independently in population** via **`Z_stale ~ Unif({0,1}^3)`** (`I(K_stale; Z_cur, A, Y) === 0`; empirical finite-sample agreement fluctuates normally around `0.50` within `[0.40, 0.60]`, `P2-04`).
3. **Disjoint Neutral Oncology EHR Boilerplate & Interim Note Shells (`EHR_A`, `EHR_B_mid`, `EHR_B_foot`, `EHR_interim` — `P1-01`, `PG-6`, `PG-9`):**
   - Strictly state-independent, concept-free, domain-disjoint, rendered-4gram-clean (`0 / 1,792,534` hits), **`64 ctx + 32 q` per `(part, scenario, split)`** (`1,536` per split), with component token floors enforcing **every single assembled chart across all `48/48` draws (`ctx+q`)** to satisfy:
     - Discrete prefix **`>= 754` (`>= 688`)**, footer **`>= 181` (`>= 163`, 3-tier `SD` `79.0–96.0`)**, total **`>= 1,208` (`>= 1,100`)**.
     - S3 prefix **`>= 747` (`>= 713`)**, footer **`>= 180` (`>= 163`, 3-tier `SD` `77.1–78.9`)**, total **`>= 1,179` (`>= 1,100`)**, strictly **ZERO stray digits `0-9`** and **ZERO `neural_numeric` mentions**!

### 3.2 Multi-Note Longitudinal Copy-Forward Chart Assembly (`P1-01`, `P1-02`, `P1-04`, `P2-04`)
- **Discrete Scenarios (`S1, S2, S4`, when `notes` present) — `6–13` Dated Pre-Index Notes:**
  - `cur_day ~ Unif([-18, -10])`; `1` Visit 1 + `n_casc in {2, 3}` cascading copy-forward clinic notes + `n_mid in {1, 2}` mid interim neutral notes drawn at distinct days **without replacement** from `[-175, cur_day - 8]` (earliest = Visit 1); **Current Oncology Visit** at `cur_day` verbatim-copying `EHR_A + K_stale + EHR_B_mid` (`>= 754` tokens -> bit-exact `first_512` identity with Visit 1) + unique without-replacement **`K_curr`** + wide-variance 3-tier footer **`EHR_B_foot_cur`** (`>= 181` tokens, footers sampled **without replacement** per chart); followed by **`n_trail ~ Unif({1, 2, 3, 4, 5, 6})`** randomized trailing neutral admin/nursing notes sampled **without replacement** from `[cur_day + 1, -1]` (`ints` sampled **without replacement** per chart).
  - **Exact `P1-02` Partial-Access Benchmark:** `notes[-1]` has **`0%`** Current Visit hits (collapses to chance `[0.4583, 0.5442]`); each fixed interior offset `notes[-2]..notes[-7]` hits Current Visit on exactly **`1/6` (`16.7%`)** of charts (exact theoretical Bayes partial-access ceiling $0.5 + \frac{1}{6} - \frac{1}{72} = 0.6528$, observed max `0.6543` across all `54/54` `notes[-2..-4]` interior probes), maintaining a clear advantage (`[+0.1140, +0.4028]`, mean `>= +0.25`) for cross-visit-deduped semantic encoders (`[0.6400, 0.9986]`, mean `0.8663`).
- **Continuous Narrative-Buried SI Numeric Scenario (`S3` — `P0-D01`, `P1-04`, `P1-06`, `P2-04`) — `6–8` Dated Pre-Index Notes:**
  - `4` clinic notes sharing **`4×` verbatim copy-forward** of 3 strictly digit-free, qualitatively-neutral blocks (prefix `747–1,101 >= 713` tokens): Visit 1 in `[-160, -125]`, early measurement at `-60`, mid clinic in `[-38, -25]`, recent measurement at `-7`, plus `1–2` mid interim neutral notes in `[-115,-66] ∪ [-55,-41] ∪ [-22,-12]` and `1–3` trailing neutral admin notes in `[-5, -1]` (footers & interim shells sampled **without replacement** per chart).
  - **Single Shared Exchangeable Skeleton Inventory (`P1-04` closed):** Distinct unordered pairs drawn without replacement from ONE shared inventory (`512 ctx + 128 q` per split) and assigned `(early, recent)` via independent per-patient fair 50/50 coin (`r_cf.randrange(2)`), establishing exact distributional exchangeability between early and recent date-free narrative text.
  - Implements **M1g/M1i/M1j `P0-D01`** globally-$C^1$ cross-visit physical log-ratio wave $\psi_j(\log(V_{j,\text{rec}}/V_{j,\text{early}}))$, `W === 3`, equal paired unit char lengths, strict positive ratio gaps, `0.0` ULP scalar/batch parity, exact `8/8` `neural_numeric` parsing (`0` digits in `first_512`, `last_128`, `last_note_only`, and all `S3` shells), and exact analytic `ATE` + frozen `250k` MC oracle.

---

## 4. Mandatory Independent Non-LLM Verification Gates (`tests/test_adversarial_healthcare_r9_prose_dgps.py`, `12/12` Tests)

1. **Cryptographic Pinning, All-48-Draw Prefix Invariance, & Rendered Disjointness (`P1-01`, `P1-03`, `P2-02`):** Pins both frozen `.jsonl.gz` SHA-256s AND both manifest SHA-256s; verifies `0 / 1,792,534` rendered prior-suite 4-grams across all `18,560` records & inter-block seams; `0` normalized ICD/CPT overlap across all `benchmarks/swarm_bench_v1/*.py` (incl. `numeric_notes_eval.py`); bit-exact `0.0` ULP query-prefix invariance, `0%` within-context `K_curr` duplication, realized date intervals, and structural token floors (`>= 688` discrete / `>= 713` S3 prefix, `>= 163` footer, `>= 1,100` total) across **ALL `48/48` draws & BOTH cohorts**.
2. **`P0-01` Content-Free Sentence-Shape & Ordered-Word-Length Collapse (Isolated + Reconstructed):** Verifies ALL 5 Astra content-free probes (`sent_surf`, `sent_cw`, `ord_wl_pos`, `ord_wl_nopos`, `punct`) collapse to chance on BOTH isolated `K_curr` (`90` OOF `<= 0.56` + `90` `ctx -> q` `<= 0.585`, mean in `[0.47, 0.53]`) AND reconstructed longitudinal deduped novel blocks (`90` OOF `<= 0.58` + `90` `ctx -> q` `<= 0.60`, mean in `[0.47, 0.53]`).
3. **Pinned `50/50` Local HF Tokenizers (`P2-01`) & Synchronized Masked Word/Char + All 4 Parities (`P1-05`):** Enforces exact `PINNED_50_TOKENIZER_KEYS` set equality & asset rehashing (`900/900` OOF `[0.45, 0.55]`, `900/900` `ctx -> q` `[0.38, 0.595]`, means `[0.45, 0.55]`), surface (`OOF [0.45, 0.55]`, `ctx -> q [0.42, 0.56]`), synchronized masked-span `word (1,2)` & `char_wb (3,5)` (`36` OOF `[0.44, 0.55]`, `36` `ctx -> q` `[0.40, 0.575]`, pooled mean `[0.48, 0.52]`), ALL 4 parities (`b1^b2, b1^b3, b2^b3, b1^b2^b3`) on surface + masked `word (1,2)` + masked `char_wb (3,5)` (`[0.41, 0.59]`, means `[0.47, 0.53]`), scoped `K_curr` word-BoW `<= 0.62`, and paragraph-pooled frozen `TinyOncBERT >= 0.74` (`>= +0.15` headroom).
4. **Rev 4 Multi-Note Copy-Forward Collapse & `P1-02` Fixed-Position Interior Probes (`notes[-1..-4]`):** Verifies `first_512`, `last_128`, `last_note_only` (`notes[-1]`), full `K_stale`, and PG-9 metadata/offset probes collapse (`[0.42, 0.58]`, mean `[0.47, 0.53]`, OOF `<= 0.57`); full-note word-BoW `<= 0.62`; fixed interior offsets `notes[-2..-4]` `<= 0.660` (at exact `1/6` Bayes partial-access ceiling `0.6528`); and cross-visit-deduped `128×3` frozen `TinyOncBERT >= 0.63` (law mean `>= 0.80`, headroom over full-note word-BoW `>= +0.15`, advantage over best fixed interior offset `>= +0.10`, law mean advantage `>= +0.25`).
5. **`S3` Display-Rounding Tie Regression (`P1-06`), 58-Family Battery, & All-12-Draw Chronology (`P1-04`) + True 2-Cohort Paired Randomization (`P1-06`):** Explicit tie-averaged midrank & boundary-tie `0.0` ULP regression; Tier 1 `250k` display-rounded MC `<= 0.001`, Tier 2 pooled/split `<= 0.015`, Tier 3 `<= 0.075`; ALL 12 draws: `8/8` `neural_numeric` parsing, within-cohort skeleton-identity OOF `<= 0.56`, skeleton-grouped CV `[0.42, 0.58]`, per-patient randomized-order accuracy (isolated block-3 + full notes + `d=0` `TinyOncBERT`) `[0.38, 0.62]`, real-target dummy substitution (full-chart + block-3, word + char + `d=0` `TinyOncBERT`) `<= 0.03`/`<= 0.02`, canonical SI GBDT `>= 0.72` with order-blind drop `>= 0.25`, unit-blind GBDT & Spline `<= 0.05`, value-blind GBDT `<= 0.05`, and **true 2-cohort independent paired randomization** (`ctx` AND `q` independently randomized per `protocol_r9.md §3`) GBDT & Spline `<= 0.05`.
6. **Exact Causal Oracles, `S4` Censoring-Aware RMST Manski, & Strict Secrecy Firewall:** Verified across all 8 laws and both public documents (`0` sealed disclosures).

---

## 5. Scenario Suite Scope & Pre-Registered Supplemental Contract (`PG-5`)

- **4 Laws × 4 Dev Draws (`16` Dev Studies) + 4 Disjoint Laws × 8 Sealed Draws (`32` Sealed Studies):**
  - **S1 (`prose_ric_confounded_null_bin`):** Binary exact null (`ATE=0`, `CATE=0`), pure zero-marginal cross-modal RIC (`|Bias|/SE >= 12`), `6–13`-note copy-forward EHR.
  - **S2 (`prose_powered_cate_cont`):** Continuous powered CATE ($z_R \ge 8.0$), nonlinear baseline & heteroskedastic Student-$t$ arm calibration, `6–13`-note copy-forward EHR.
  - **S3 (`prose_numeric_si_cont`):** Continuous narrative-buried SI numeric (M1g/M1i/M1j `P0-D01` closed, shared exchangeable skeleton pool), powered CATE ($z_R \ge 10.0$), `6–8`-note copy-forward EHR (`4×` verbatim digit-free boilerplate, `-60d` & `-7d` measurements buried past token `747+`).
  - **S4 (`prose_whole_mod_missing_rmst`):** RMST (`360d` dev), orthogonal MNAR `notes = ()` (~25% in `ctx` & `q`) + unseen query capture shift (`pros` 100% present in `ctx`, withheld in 25% of `q`), crossing hazards ($\min G(H) \ge 0.35$), `6–13`-note copy-forward EHR on note-present patients.
- **Supplemental Governance:** Scored with the identical frozen `UnifiedCausalPipelineV35.round9_unified()` vs `V35_BASE` metrics alongside — never diluting — core Round 9 Gates 1–6; `adv_r9_prose_dev` remains strictly LOCKED until independent Rev 4 Tri-Audit clears with `0` open P0/P1 findings and post-M3 registration is verified.
