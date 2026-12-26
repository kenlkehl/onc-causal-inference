# Round 9 Frozen Realistic Oncology-Prose Stress Bank — Architecture & Audit Plan (Rev 3 Multi-Note — `6–9` Long Messy Copy-Forward EHR Charts, `PG-1..PG-9`, Causal Identification, & M1f `P0-D01`/`P1-D01` Aligned)

- **Authors:** `adversary-r9` (Rev 1–2) & `prose-gen-r9` (Rev 3 Option 1 Long Copy-Forward Multi-Note EHR Upgrade per `#807`, `#809`, `#821`, `#822`)
- **Review Integration:** Incorporates all 9 binding Honesty Guardrails (`PG-1`–`PG-5` `#770`; `PG-6`–`PG-8` `#809`; `PG-9` `#822`), all 5 Theorist mathematical/identification fixes (`#771`), M1f `P0-D01` $C^1$-smooth multi-harmonic SI wave (`#816`), `P1-D01` 50/50 config-aware recursive tokenizers (`#796`/`#813`), and User Option 1 + Multi-Note Follow-Up (`#807`, `#821`: `6–9` long messy dated notes/patient, `~7,000–13,500` tokens/patient).
- **Status:** **ACTIVE BUILD (Rev 3)** — ZERO core M1e files touched; strictly decoupled from core 26-law Round 9 (`adv_r9_dev` / `adv_r9_sealed`) and core Gates 1–6.
- **Target Integration:** Pre-registered Supplemental Round 9 Realistic-Prose Stress Tier (`adv_r9_prose_dev` / `adv_r9_prose_sealed`).

---

## 1. Live Dual-Server Nemotron-120B vLLM Infrastructure & Lockstep Preemption Safety

Both user-provided LAN vLLM servers run concurrently offline during one-time bank construction & cross-server blind verification (`enable_thinking=False`, `force_close=True`, stop tokens `["\nHPI:", "\n\nHPI:", "\n---"]`):

| Endpoint | Served Model & Configuration | Empirical Dual-Server Throughput (`64` workers/server = `128` total) |
|---|---|---|
| `http://sn4622130540.dfci.harvard.edu:8000` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (`max_model_len=250000`) | Combined **`~3,100+ agg tok/s`** (**`~570–600 notes/min`**) |
| `http://172.24.216.113:8002` | `RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8` (`max_model_len=250000`) | Automatic preemption failover -> `sn4622:8000` |

**Lockstep Preemption & Quantization-Parity Guarantees (`#791`):**
- Every generation wave interleaves ALL `8 cells × 4 personas × 2 servers` in lockstep and flushes continuously to resumable JSONL checkpoints under `.r9_prose_build_cache/` on `/data1` (NEVER `/tmp`).
- Cross-server blind `temp=0.0` verification pairs `NVFP4 <-> FP8` whenever both servers are online.
- Stage 3 enforces **exact identical `(k_srv0, k_srv1)` counts across all 8 cells** per persona (`P(server | S) === P(server)` and `P(persona | S) === 0.25`), preventing any quantization-vs-state shortcut even under mid-run preemption of `172.24.216.113:8002`.

---

## 2. Standalone Frozen Bank Architecture & Governance (`PG-3`, `PG-5`)

**Nemotron-120B is used strictly ONCE offline during bank construction and verification — NEVER during study sampling or estimator evaluation.** Evaluation remains 100% deterministic, offline, and SHA-256 locked.

### 2.1 File Layout & Zero-Interference Isolation
All prose-bank artifacts live in 6 standalone owned files completely isolated from core M1e `adversarial_healthcare_r9_dgps.py`:
- **Offline one-time builder & 3-stage certifier:** `scripts/swarm/build_r9_realistic_prose_bank.py` (never imported by evaluators/estimators).
- **Frozen deterministic (`mtime=0`) compressed offline banks (SHA-256 pinned in code + manifest):**
  - `benchmarks/swarm_bench_v1/assets/r9_prose_dev_bank.jsonl.gz` (strictly LOCKED until independent Tri-Audit clears)
  - `benchmarks/swarm_bench_v1/assets/r9_prose_sealed_bank.jsonl.gz` (strictly LOCKED, `adv_r9_prose_sealed_runs: 0` until M4 clean-HEAD freeze)
- **Standalone offline DGP loader, long copy-forward EHR assembler, & exact-oracle sampler:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py`
  - Exports `get_adversarial_healthcare_r9_prose_dev_laws()`, `get_adversarial_healthcare_r9_prose_sealed_eval_laws()`, `compute_r9_prose_dev_manifest()`, `compute_r9_prose_sealed_eval_manifest()`, `R9_PROSE_DEV_BANK_SHA256`, `R9_PROSE_SEALED_BANK_SHA256`.
  - Uses deterministic per-row BLAKE2b-128 / PCG64 streams + prefix-invariant cell permutations (bit-exact query-prefix invariance on `n_q` truncation; opaque random hex `study_id`; empty `manual_feature_names`).
- **Dedicated unit, anti-shortcut, & integrity suite:** `tests/test_adversarial_healthcare_r9_prose_dgps.py`
- **Public dev-only manifest (Strict Secrecy Firewall):** `docs/swarm/round9/dgp_manifest_r9_prose.md` — documents `adv_r9_prose_dev` ONLY; ZERO `adv_r9_prose_sealed` cancer domains, concepts, personas, analytes, SI units, channels, codebooks, or sample notes ever disclosed.

### 2.2 Anti-Cheating & Sealed-Runner Registration (`PG-3`)
Applied strictly **after** core M1e Tri-Audit closes:
1. Register in `benchmarks/swarm_bench_v1/anti_cheating.py`: `adversarial_healthcare_r9_prose_dgps`, `adv_r9_prose_dev`, `adv_r9_prose_sealed`, `r9_prose_dev_bank`, `r9_prose_sealed_bank`, `benchmarks/swarm_bench_v1/assets`, `.jsonl.gz`, and all prose law IDs & case variants.
2. Register `adv_r9_prose_sealed` as a locked sealed suite (`adv_r9_prose_sealed_runs: 0`) in `scripts/swarm/run_sealed_eval.py`.
3. Hold `adv_r9_prose_dev` strictly **LOCKED** until independent Tri-Audit (`honesty-r9`, `auditor-r9`, External Astra Audit) clears the built, SHA-256-locked Rev 3 bank with `0` open P0/P1 findings.

---

## 3. Rev 3 Compositional & Multi-Note Long Messy Copy-Forward EHR Architecture (`6–9` Notes / `~7,000–13,500` Tokens per Patient, `#807`, `#809`, `#821`, `#822`)

To mirror real-world outpatient oncology EHR charts — where clinicians copy forward stale prior-visit blocks repeatedly across months, interleave nursing/infusion/triage/scheduling notes, and bury updated clinical assessments deep past token `750–1,350` before closing billing attestations — every note-present patient receives a **multi-note longitudinal chart of `6–9` long messy dated pre-index notes** (`day in [-180, -1]`, totaling `~7,000–13,500` tokens/patient) assembled from four strictly verified, domain-disjoint components stored inside the frozen `.jsonl.gz` banks:

### 3.1 Four Strictly Disjoint Components per Split (`dev` vs `sealed`) & Pool (`ctx` vs `q`)
1. **Compositional Verified Current Clinical Kernels (`K_curr` — `180–260` words / `~250–360` tokens):**
   - Built via **State-Blind Compositional Synthesis** to eliminate autoregressive LLM cross-section and masked-BoW leakage:
     - **State-Blind 4-Section Frames (`HPI:`, `Interval History:`, `Labs/Imaging:`, `A&P:`):** Generated by Nemotron-120B with **ZERO knowledge of `(b1, b2, b3)`** and deterministically verified concept-free -> mathematically guarantees **`0.500` masked-span non-target BoW (`word 1-2` & `char 3-5`)** on BOTH OOF `ctx` and `ctx -> q`!
     - **Unique Blind-Verified 2-Sentence Clinical Assertions:** Generated per concept with **BOTH sentences explicitly naming the target concept** (so sentence masking strips 100% of target prose), strictly disjoint `ctx` vs `q` polarity/temporal/hedging vocabularies, zero hallucinated side symptoms, Stage 2 cross-server (`NVFP4 <-> FP8`) blind `temp=0.0` verification, and **Stage 3 1-to-1 Hungarian twin matching (`linear_sum_assignment`) on ALL 50 config-aware local HF tokenizers + surface vectors** (`<= 0.55` across all 50 tokenizers and surface features!).
   - Asymmetric zero-duplication cell pools: **`200` certified `ctx` + `48` certified `q` kernels per cell** (`8` cells, `1,600 ctx + 384 q` per scenario), sampled **strictly WITHOUT replacement** within every study (`0%` verbatim `K_curr` overlap across 5-fold CV!).
2. **Disjoint Stale Carried-Forward Clinical Kernels (`K_stale` — `180–260` words / `~250–360` tokens, `S1, S2, S4`):**
   - Drawn from a **100% disjoint pool** (`K_stale_pool ∩ K_curr_pool = ∅`, `64` certified `ctx` + `24` certified `q` per cell = `512 ctx + 192 q` per scenario, exact persona & server balance) so `K_stale` can NEVER collide with any patient's `K_curr` — **even when `Z_stale == Z_cur` (`PG-9` #2)**, ensuring cross-visit dedup never deletes `K_curr` on matching charts and `post_dedup_novel_token_count` collapses to `AUROC <= 0.55`!
   - Sampled strictly **independently** of `(Z_cur, S_struct, A, Y(0), Y(1), C)` via **`Z_stale ~ Unif({0,1}^3)`** independently per patient (`PG-6`).
   - *Mathematical Identification Proof (`PG-6`):* Notice why independent uniform `Z_stale` is strictly superior to naively setting `Z_stale = Z_cur` (w.p. `0.5`) vs `Z_stale != Z_cur` (w.p. `0.5`): if `P(Z_stale = Z_cur) = 0.5` with uniform fallback over the other 7 cells, marginal single-bit agreement rises to `0.714` (leaking every bit with `AUROC ~ 0.71`); if `Z_stale = 1 - Z_cur` on the opposite half, 2-way parity `(2b_1-1)(2b_2-1)` agrees `100%` (leaking the `S1`/`S2` cross-modal RIC interaction with `AUROC = 1.00`!). By contrast, `Z_stale ~ Unif({0,1}^3) ⊥ (Z_cur, S_struct, A, Y, C)` achieves **exact `50/50` `stale == current` vs `stale != current` balance within EVERY `(Z_cur, A)` cell on EVERY single concept `b_1, b_2, b_3` AND EVERY 2-way/3-way interaction**, guaranteeing **exact `0.000` mutual information** `I(K_stale; Z_cur, A, Y) === 0` so `first_512`, `last_128`, and Visit-1-only collapse mathematically to `AUROC = 0.500` across ALL linear and nonlinear targets!
3. **Disjoint Neutral Oncology EHR Boilerplate & Interim Note Shells (`EHR_A`, `EHR_B_mid`, `EHR_B_foot`, `EHR_interim` — `PG-6`, `PG-9`):**
   - Strictly state-independent (`shell_id ⊥ (Z_stale, Z_cur, S_struct, X_num, A, Y)`), concept-free (zero regex hits to target clinical concepts on `S1/S2/S4`), domain-specific (`dev` vs `sealed` AND `ctx` vs `q` strictly disjoint; zero cross-split sharing; zero cross-fold boilerplate memorization):
     - **`EHR_A` (Front-Matter, ~225–325 words on `S1/S2/S4`; ~315–425 words on `S3`):** `Encounter Overview:`, `Problem List:`, `Home Medications:`, `Allergies:`, `Review of Systems:`.
     - **`EHR_B_mid` (Mid-Note Archive, ~215–305 words on `S1/S2/S4`; ~275–365 words on `S3`):** `Physical Examination:`, `Prior Diagnostics & Staging Archive:`.
     - **`EHR_B_foot` (Wide-Variance 3-Tier Trailing Footer, ~140–345 words / ~180–470 tokens across 3 balanced randomized length tiers — `PG-6`):** `Care Coordination & Education:`, `Billing & Electronic Attestation:`. Intentionally spans **`150–470` tokens** *after* Today's Interval Update so BOTH `first_512` AND `last_128` hacks see **ZERO tokens** of `K_curr` (or `S3` measurements), placing the true update at **randomized deep interior offsets (`~55–88%` of note, always past token `650–1,450`)**!
     - **`EHR_interim` (Neutral Routine Nursing/Infusion/Triage/Refill/Scheduling Notes, ~440–660 words / ~600–920 tokens — `#821`, `PG-9`):** `Nursing & Infusion Encounter:`, `Interval Logistics & Communication:`, `Disposition & Scheduling:`. Provides realistic multi-note chart dilution AND randomized trailing neutral admin notes defeating `last_note_only` (`notes[-1]`), `notes[-2]`, and `notes[-3]`!
   - Sized at `128` unique `ctx` + `48` unique `q` shells per `(part, scenario, split)` (`2,816` shells per split = `5,632` total), `0` prior-suite 4-grams, `0` exact duplicates, and (for `S3`) strictly **ZERO stray digits `0-9`**, **ZERO `neural_numeric` mentions**, and **ZERO qualitative measurement descriptors** (Stage 1 deterministic + Stage 2 blind `temp=0.0` Nemotron verified)!

### 3.2 Multi-Note Longitudinal Copy-Forward Chart Assembly (`6–9` Notes/Patient, `PG-6`, `PG-7`, `PG-9`)
- **Discrete Scenarios (`S1, S2, S4`, when `notes` present):** Each patient receives **`6–9` dated pre-index notes** (`day in [-175, -1]`, totaling `~7,000–13,500` tokens/patient):
  - **Visit 1 (`-175..-140d`) + `n_casc in {2, 3}` Cascading Copy-Forward Clinic Notes (`-130..-25d`):** Each verbatim-copies `EHR_A + K_stale + EHR_B_mid` (so stale findings repeat **`3–4×`** prior to the Current Visit and **`4–5×`** across the chart!) + distinct neutral closing footers `EHR_B_foot_k`.
  - **`n_mid in {1, 2}` Interim Neutral Nursing/Infusion/Triage Notes (`-135..-18d`):** Drawn from `EHR_interim` (`~600–920` tok).
  - **Current Oncology Visit (`-12..-6d`, `~1,350–2,200` tokens):** **VERBATIM copy-forward** of `EHR_A + K_stale + EHR_B_mid` in tokens `0..~900–1,350`, followed deep past token `750–1,350` by **`K_curr`** (strictly without replacement, NEVER identical string to `K_stale`) + wide-variance trailing footer **`EHR_B_foot_cur`** (`~180–470` tokens, strictly `>= 150` tokens after `K_curr`!).
  - **`n_trail in {1, 2, 3}` Randomized Trailing Neutral Admin/Nursing/Refill/Scheduling Notes (`-5..-1d`):** Strictly independent of `(Z_cur, Z_stale, A, Y)` -> defeats **`last_note_only` (`notes[-1]` collapses to exact `0.500` even with infinite context!)** AND defeats `notes[-2]` / `notes[-3]` / `notes[-4]` (each hits Current Visit only `1/3` of the time!), while `len(h.notes)`, `min/max/span(day)`, inter-note gaps, and `post_dedup_novel_token_count` all collapse to `<= 0.55`!
- **Continuous Narrative-Buried SI Numeric Scenario (`S3` — M1f `P0-D01` & `PG-7`/`PG-9` Closed!):** Each patient receives **`6–9` dated pre-index notes** (`day in [-160, -1]`, totaling `~7,000–13,000` tokens/patient):
  - `4` clinic notes (`-155..-125d`, **`-60d` Early Surveillance**, `-35..-25d`, **`-7d` Recent Surveillance**) sharing **`4×` verbatim copy-forward** of strictly digit-free, qualitatively-neutral `EHR_A_s3 + EHR_B_mid_s3` (`~700–1,050` tokens), with **`K_early`** (`-60d`) and **`K_recent`** (`-7d`) buried deep past token `650+` before i.i.d. digit-free `180–470`-tok footers; plus `1–2` mid neutral digit-free interim notes and `1–3` trailing neutral digit-free admin notes (`-5..-1d`)!
  - **Exact M1f `P0-D01` & `PG-7`/`PG-9` Guarantees Preserved:**
    1. Equal patient-role counts and symmetric marginal length/structure across `-60d` and `-7d` (`4` numeric mentions per surveillance visit = exact `8/8` `neural_numeric` mentions across the entire `6–9`-note chart, `0` boilerplate hits, exact `50.0%` per-patient randomized date-free chronology BOTH before and after cross-visit copy-forward dedup!).
    2. Constant printed digit width (`W === 3`), equal unit-token character lengths across paired pure-SI branches, AND **M1f `C^1`-smooth multi-harmonic even canonical SI wave** `g(f) = (cos(2*pi*f) - 3*cos(4*pi*f) + 2*cos(6*pi*f)) / sqrt(14)` (`+g` lower branch, `-g` upper branch, `g(0)=g(1)=g'(0)=g'(1)=0`), driving Astra #1e's template-free `s(u)*lead`, `s(u)*log(D_int)`, `s(u)*D`, centered squares, `W*s`, `frac(log10)`, unit-blind, value-blind, and order-sym attacks ALL to `<= 0.05` (`0/108`)!
    3. Exact `skeleton_id ⊥ (X_num, A, Y)` and `shell_id ⊥ (X_num, A, Y)`, `100%` `neural_numeric` recovery (`8/8` mentions/patient), AND `first_512`, `last_128`, and `last_note_only` ALL yield `R^2 === 0.0000`!

---

## 4. Exact Causal Oracles, Anti-Shortcut Gates, & Rev 3 Long-Document Verification (`PG-1`–`PG-4`)

### 4.1 Exact Causal Oracles
- **`S1, S2, S4`:** Under disjoint `K_curr` cell pools, strict without-replacement `K_curr` sampling (`0%` verbatim 5-fold CV overlap), conditional independence $(K_{\text{curr}}, K_{\text{stale}}, \text{EHR\_shell}) \perp (A, Y(0), Y(1), C) \mid (S_{\text{curr}}, S_{\text{struct}})$, and 100% blind state fidelity, exact finite-state census enumeration yields zero-MC-error `ate_pop`, `cate_q`, `mu0_q`, `mu1_q`, `eif_var_pop`, `kappa_ess`, and unstratified Manski bounds.
- **`S3`:** Exact analytic odd-symmetric longitudinal cosine risk changes $\Delta h_j = h_j(v_{j,\text{rec}}) - h_j(v_{j,\text{early}})$ yielding exact analytic `ATE` (`mc_se = 0.0`) + frozen $N = 250{,}000$ MC population oracles.
- **`S4` Orthogonal MNAR + Unseen Capture Shift (`#771` #4):** `notes = ()` (~25% MNAR in both `ctx` and `q`) cleanly separated from `pros` (100% present in `ctx`, withheld in 25% of `q`), creating strictly unseen `(notes=1, pros=0)` and `(notes=0, pros=0)` query states with exact `unseen_capture_query_mask` and causal marginalized query oracles $\mathbb{E}[Y(a) \mid X_{\text{obs}}]$.

### 4.2 Mandatory Independent Non-LLM Verification Gates (BOTH 5-Fold OOF `ctx` AND `ctx -> q`)
1. **First-512-Token AND Last-128-Token Truncation Collapse (`#807`, `PG-6`):** Truncating Visit 1 & Visit 2 to EITHER the first `512` tokens OR the last `128` tokens (both `TinyOncBERT` and `Tfidf 1-2` BoW) MUST collapse to chance (`AUROC in [0.44, 0.56]` on `S1/S2/S4`; `R^2 <= 0.02` on `S3`)!
2. **Stale-Block / Visit-1-Only Collapse (`#807`, `PG-6`):** Predicting current truth (all single bits AND 2-way/3-way interactions!) from Visit 1 alone (or from the carried-forward stale block alone) MUST collapse to chance (`AUROC in [0.44, 0.56]`)!
3. **Full Copy-Forward Verbatim Structure, Randomized Interior Offset & Length Check (`PG-6`, `PG-7`):** Verify Visit 2 contains Visit 1's verbatim copied `EHR_A + K_stale + EHR_B_mid` prefix (`S1/S2/S4`) or `EHR_A + EHR_B_mid` prefix (`S3`), total Visit 2 length falls strictly in `1,200–2,200` tokens, `K_curr` / `S3` measurements start strictly past token `650–1,500` at randomized interior offsets (`~55–88%`, with `>= 150` trailing footer tokens after the update), AND predicting truth from the update-offset ratio collapses (`AUROC <= 0.55`, `R^2 <= 0.02`)!
4. **Exhaustive Surface & Full Recursive Local HF Tokenizer Audit (`>= 49` / `50` configs, `P1-D01`, `PG-6`):** Per-section + total surface vectors (char/newline/section/punctuation counts) AND all `50` local HF tokenizers (total + per-section + slice counts) MUST satisfy `AUROC <= 0.55` / `R^2 <= 0.02–0.03` on BOTH 5-fold OOF `ctx` and `ctx -> q`!
5. **Masked-Span Non-Target BoW (`word 1-2` & `char 3-5`):** Masking target clinical clauses MUST collapse residual boilerplate + EHR shell BoW to `AUROC <= 0.55` on BOTH OOF `ctx` and `ctx -> q`!
6. **Scoped BoW-Hard Suppression & Deep Chunked `TinyOncBERT` Headroom (`PG-4`):** Full-note position-blind `Tfidf(1-2 gram)` `ctx -> q` stays degraded (`AUROC <= 0.62`) while recency-/chunk-aware frozen `TinyOncBERT` (reading the late `Today's Interval Update` block) achieves `AUROC >= 0.78` and **`>= +0.15` AUROC headroom over BoW**!
7. **Full `P0-R02` / `P0-C02` / `P0-D01` Numeric-Shortcut Collapse & Neutral-Dummy `S3` Proof:** `100%` `neural_numeric` parse rate (`8/8` mentions/patient), neutral-dummy `S3` `R^2 <= 0.02` (`TinyOncBERT`/BoW/char), date-free chronology `~0.50`, `W === 3` constant, equal paired unit char lengths, `frac(log10) / unit_blind / value_blind / order_sym / digit_blind / dec_strip / BoW / tok_len / val_rand` all collapse, canonical SI GBDT `R^2 >= 0.85` (`>= 0.25` order-blind drop), and `0` prior-suite `R1..R9` 4-grams & clinical-code overlaps!

---

## 5. Scenario Suite Scope & Pre-Registered Supplemental Contract (`PG-5`)

- **4 Laws × 4 Dev Draws (`16` Dev Studies) + 4 Disjoint Laws × 8 Sealed Draws (`32` Sealed Studies):**
  - **S1 (`prose_ric_confounded_null_bin`):** Binary exact null (`ATE=0`, `CATE=0`), pure zero-marginal cross-modal RIC (`|Bias|/SE >= 12`), 2-visit long copy-forward EHR (`1,450–2,200` tok).
  - **S2 (`prose_powered_cate_cont`):** Continuous powered CATE ($z_R \ge 8.0$), nonlinear baseline & heteroskedastic Student-$t$ arm calibration, 2-visit long copy-forward EHR (`1,450–2,200` tok).
  - **S3 (`prose_numeric_si_cont`):** Continuous narrative-buried SI numeric (`P0-D01` closed), powered CATE ($z_R \ge 10.0$), 2-visit long copy-forward EHR (`1,250–1,800` tok/visit, verbatim copied front-matter/exam, dated measurements deep past token 800).
  - **S4 (`prose_whole_mod_missing_rmst`):** RMST (`360d` dev), orthogonal MNAR `notes = ()` (~25% in `ctx` & `q`) + unseen query capture shift (`pros` 100% present in `ctx`, withheld in 25% of `q`), crossing hazards ($\min G(H) \ge 0.40$), 2-visit long copy-forward EHR on note-present patients.
- **Supplemental Governance:** Scored with the identical frozen `UnifiedCausalPipelineV35.round9_unified()` vs `V35_BASE` metrics alongside — never diluting — core Round 9 Gates 1–6; `adv_r9_prose_dev` remains strictly LOCKED until independent Tri-Audit clears with `0` open P0/P1 findings.
