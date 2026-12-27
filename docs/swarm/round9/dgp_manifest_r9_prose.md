# Round 9 Supplemental Realistic Oncology-Prose Stress Bank Manifest (`dgp_manifest_r9_prose.md`)

- **Author:** `prose-gen-r9` (Round 9 Realistic Prose Stress Bank Builder)
- **Plan Alignment:** `docs/swarm/round9/realistic_prose_stress_bank_plan.md` (**Rev 4 Long Copy-Forward Multi-Note EHR** — `6–13` discrete / `6–8` S3 long messy copy-forward oncology notes, closing ALL 11 External Astra Prose Audit #1 findings `P0-01`, `P1-01`–`P1-06`, `P2-01`–`P2-04` from `docs/swarm/round9/astra_audit_prose_01.md`, plus all `PG-1`–`PG-9` Honesty Guardrails `#770`/`#809`/`#822`, all 5 Theorist mathematical/identification fixes `#771`, M1g/M1i/M1j `P0-D01` globally-$C^1$ cross-visit SI log-ratio wave `#835`, `P1-D01` pinned 50/50 config-aware recursive local HF tokenizers, and permanent `sn4622` ban `#837`/`#971`)
- **Offline Builder (one-time offline generation & 3-stage certification ONLY):** `scripts/swarm/build_r9_realistic_prose_bank.py`
- **Standalone Offline Loader & Exact-Oracle Sampler:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py`
- **Frozen Compressed Assets (`mtime=0` deterministic gzip JSONL):**
  - `benchmarks/swarm_bench_v1/assets/r9_prose_dev_bank.jsonl.gz` (`2,221,019` bytes, `9,280` records)
  - `benchmarks/swarm_bench_v1/assets/r9_prose_sealed_bank.jsonl.gz` (`2,225,090` bytes, `9,280` records)
- **Dedicated Unit, Anti-Shortcut, & Integrity Suite:** `tests/test_adversarial_healthcare_r9_prose_dgps.py`
- **Restricted Offline Provenance Archive (outside git, `P2-03`):** `/data1/ken/pcori_dev/r9_prose_rev4_cache/provenance_rev4.json`

> **STRICT GOVERNANCE & SEALED-SPLIT SECRECY FIREWALL (`PG-3`, `PG-5`, `PG-8`):**
> This manifest documents **`adv_r9_prose_dev`** scenarios, the shared factual/oracle data contract, and aggregate cross-split audit metadata **ONLY**. It intentionally omits all `adv_r9_prose_sealed` law IDs, cancer subspecialties, clinical concepts, physician personas, numeric analytes, physical SI units, structured channel names, encounter settings, ICD/CPT codebooks, note types, sample-size schedules, survival schedules, manual widths, RNG roots, functional coefficients, and sample notes.
> **`adv_r9_prose_dev` remains STRICTLY LOCKED** until independent Rev 4 Tri-Audit (`honesty-r9`, `auditor-r9`, External Astra Audit) clears the SHA-256-locked Rev 4 bank with `0` open P0/P1 findings and post-M3 `anti_cheating.py` / `run_sealed_eval.py` registration is completed.
> **`adv_r9_prose_sealed` remains STRICTLY SEALED (`adv_r9_prose_sealed_runs: 0`)** until clean-HEAD freeze and unanimous pre-freeze sign-off.
> **Zero Interference with Core Round 9:** Core 26-law Round 9 (`adv_r9_dev` / `adv_r9_sealed`), core Gates 1–6, `oci/`, `anti_cheating.py`, and `run_sealed_eval.py` remain 100% untouched (`0` edits).

---

## 1. Cryptographic Commitments (Rev 4 Frozen Release)

| Artifact | Value |
|---|---|
| `benchmarks/swarm_bench_v1/assets/r9_prose_dev_bank.jsonl.gz` SHA-256 | `4413c9ccd4a1729bfbde6d917969730f2cae9eee16a6d53c6df884606cb33070` |
| `benchmarks/swarm_bench_v1/assets/r9_prose_sealed_bank.jsonl.gz` SHA-256 | `9e329d22e7c2ff803624b61113bf4e5dd9cba50cd6da012a6eee104ebec00a5c` |
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_prose_dgps.py` SHA-256 | `e49dd96674e27debe28963d40cce8c4e9cc96dc156dee455cf70d64aa4dae8ac` |
| `tests/test_adversarial_healthcare_r9_prose_dgps.py` SHA-256 | `a6313455905c01cc389ff68fb1692f6cfa2b94ec3732b7aa5aa3093faf8f73b1` |
| `scripts/swarm/build_r9_realistic_prose_bank.py` SHA-256 | `f07069b292b4b275257eab76a20d91eb0181956ae02479020a83319e1e7d4334` |
| `adv_r9_prose_dev` Manifest SHA-256 (`compute_r9_prose_dev_manifest()`) | `a80ab312f167e91a1171bf2002b0665946122c551e19fffdb9225e41651a64a3` |
| `adv_r9_prose_sealed` Manifest SHA-256 (`compute_r9_prose_sealed_eval_manifest()`) | `9172bcefdef25efe2e96da61b4a8e70789c1d4f2726338c614a92a1c29a856fa` |
| Restricted Provenance Archive (`provenance_rev4.json`, outside git, `P2-03`) SHA-256 | `d961f736f75dd3b3e055e3935fe4d371dbe11067735a8e9aae05d0fbbcb38226` |
| Frozen Record-Hash Merkle Roots (`dev` / `sealed_eval`) | `d255d76c73a2ff46726c726893b5156a3c009286d9c8c1da359144348d7ec6ad` / `0470f22cdd99cedcbb6eab38bb147e0ca3ce05cfd91bad3bde41edea3333e146` |
| Manifest Version | `round9-realistic-prose-stress-bank-v1-rev4-long-copy-forward` |
| Bank Footprint | `18,560` total certified records (`9,280` dev + `9,280` sealed; per split: `5,952` `K_curr` kernels, `1,152` strictly disjoint `K_stale` kernels, `640` single-inventory exchangeable `S3` surveillance skeletons [`512 ctx + 128 q`], `1,536` neutral EHR boilerplate/interim shells; deterministic `mtime=0` gzip JSONL) |
| Suite Study Count | `adv_r9_prose_dev`: `4` laws × `4` draws = `16` dev studies; `adv_r9_prose_sealed`: `4` strictly disjoint laws × `8` draws = `32` sealed studies (`0` estimator runs) |

---

## 2. Public API, Exact Identification Conditions, & Data Contract

### 2.1 Entry Points
- **Development (strictly LOCKED until independent Rev 4 Tri-Audit clears):**
  - `get_adversarial_healthcare_r9_prose_dev_laws() -> tuple[R9ProseLaw, ...]`
  - `compute_r9_prose_dev_manifest() -> dict[str, Any]`
- **Sealed Evaluation (strictly forbidden for implementors; post-M3 AST-blocked in `oci/`):**
  - `get_adversarial_healthcare_r9_prose_sealed_eval_laws() -> tuple[R9ProseLaw, ...]`
  - `compute_r9_prose_sealed_eval_manifest() -> dict[str, Any]`
- Calling `law.sample_draw(draw_idx)` returns `(study: FactualStudy, truth: OracleTruth)` offline (`< 0.3s` load, fail-closed SHA-256 asset check, zero LLM/network calls).
  - `study.study_id` is an opaque random hex ID (`r9p_<20hex>`); `study.manual_feature_names` is `()`.
  - Deterministic per-row BLAKE2b-128 / PCG64 streams plus per-cell prefix-invariant permutations guarantee **bit-for-bit query-prefix invariance** on `n_q` truncation even under strict without-replacement note sampling (`0.0` ULP drift, verified across all `48/48` draws).

### 2.2 Exact Causal Identification Conditions (`PG-1`, `PG-6`–`PG-9`, `#771` #3, M1g/M1i/M1j `P0-D01`, Rev 4 `P0-01`/`P1-01`–`P1-06`/`P2-04`)
- **Discrete Scenarios (`S1, S2, S4`) — `6–13`-Note Long Messy Copy-Forward EHR Charts (`day in [-175, -1]`):**
  1. **Four Component Pools per Split (`dev` vs `sealed`) & Pool (`ctx` vs `q`), with Transparent Cross-Split Scope (`AUD-PROSE-P1-1`):**
     - **100% Disjoint Between `dev` and `sealed`:** Cancer domains, full clinical target concepts/entities, state-blind note frames, EHR boilerplate & interim shells, authoring personas, structured channels, encounter settings, ICD/CPT codebooks, note types, `S3` physical SI units (also 100% disjoint from core `adv_r9_sealed`), AND within-study `ctx`-vs-`q` contrast cues (`ctx -> q` scoped word-BoW `<= 0.5438` on every bit).
     - **Explicit Cross-Split Generic-Cue & Lexical-Hardness Scope Qualifications (`AUD-PROSE-P1-1` Option A, `P1-05`):** Generic English equal-shape negation/temporal/hedging contrast cues are shared across `dev` and `sealed` (so this supplemental suite evaluates transfer across disjoint clinical domains under shared generic English assertion conventions, NOT cross-split lexical cue disjointness; single-study `fit_predict(study)` plus post-M3 `anti_cheating.py` generic cue-wordlist guards prevent exploiting cross-split cue sharing). Likewise, lexical suppression is explicitly scoped to **word-level BoW (`Tfidf word 1–2`)** (`[0.4515, 0.5438]` on `K_curr`, `[0.4431, 0.5404]` on full notes), NOT unrestricted character-gram probes.
     - `K_curr` (**Rev 4 Coin-Flip Equal-Shape Minimal-Pair Synthesis, `P0-01` closed**): **`200` certified `ctx` + `48` certified `q` unique 4-section kernels per cell** (`1,600 ctx + 384 q` per scenario, $\text{pool}[s] \cap \text{pool}[s'] = \emptyset$), exact persona balance ($P(\text{persona}\mid S) \equiv 0.25$), built from state-blind frames + coin-flip-selected halves of blind-verified equal-shape minimal pairs (exact char/sentence/ordered-word-length/punctuation/capitalization identity & verified `0/50`-tokenizer-diff between positive and negative halves, permanently discarding the unselected half, with randomized split-position insertion of `(a_s1, a_s2)` inside each frame section) + Soft-Minimax 50-tokenizer twin matching.
     - `K_stale`: **`32` certified `ctx` + `16` certified `q` unique 4-section kernels per cell** (`256 ctx + 128 q` per scenario), **100% disjoint** from `K_curr` ($K_{\text{stale}} \cap K_{\text{curr}} = \emptyset$) even when $Z_{\text{stale}} = Z_{\text{cur}}$ (`PG-9` #2).
     - Neutral EHR Boilerplate & Interim Note Shells (`EHR_A`, `EHR_B_mid`, wide-variance 3-tier `EHR_B_foot` spanning `181–505` tokens on discrete / `180–464` on S3, `EHR_interim` routine nursing/infusion/admin notes): **`64 ctx + 32 q`** unique concept-free shells per `(part, scenario, split)`, with component token floors enforcing every assembled discrete prefix `>= 754` (`>= 688`) and S3 prefix `>= 747` (`>= 713`) across all `48/48` draws (`P1-01`).
  2. **Multi-Note Cascading Copy-Forward, Exact Population Independence, & Realized Date Support (`PG-6`, `PG-9`, `P1-02`, `P2-04`):**
     - **Realized Date Support (`P2-04`):** Current Oncology Visit day `cur_day` is drawn uniformly from **`[-18, -10]`**; `1` Visit 1 + `n_casc in {2, 3}` cascading copy-forward clinic notes + `n_mid in {1, 2}` mid interim neutral notes are assigned distinct days sampled **without replacement** from **`[-175, cur_day - 8]`** (earliest slot = Visit 1); `n_trail in {1, 2, 3, 4, 5, 6}` randomized trailing neutral admin/nursing notes are assigned distinct days sampled **without replacement** from **`[cur_day + 1, -1]`**, yielding **`6–13` strictly ordered pre-index notes per note-present chart**.
     - **Without-Replacement Exchangeable Shell Selection (`P2-04`):** Closing footers (`foots = r_cf.sample(sh_foot, n_clin_prior + 1)`) and interim/trailing notes (`ints = r_cf.sample(sh_int, n_mid + n_trail)`) are drawn **without replacement** within each patient chart (exchangeable and strictly independent of `(Z_cur, Z_stale, S_struct, A, Y, C)`).
     - **Population Independence vs Empirical Agreement (`P2-04`):** $Z_{\text{stale}} \sim \text{Unif}(\{0,1\}^3)$ is sampled strictly **independently in population** of $(Z_{\text{cur}}, S_{\text{struct}}, A, Y(0), Y(1), C)$ ($I(K_{\text{stale}}; Z_{\text{cur}}, A, Y) \equiv 0$, population agreement `0.50` on every bit and interaction; finite-sample draw agreement fluctuates normally around `0.50` within `[0.40, 0.60]`), collapsing `first_512`, `last_128`, `last_note_only` (`notes[-1]`), Visit-1-only, and full `K_stale` probes to chance.
     - **Fixed-Position Partial-Access Qualification (`P1-02`):** Because `n_trail ~ Unif({1, 2, 3, 4, 5, 6})`, `notes[-1]` is **0% Current Visit** (strictly chance), while each fixed interior offset `notes[-2]..notes[-7]` hits Current Visit on exactly **`1/6` (`16.7%`)** of charts (exact theoretical Bayes partial-access ceiling $0.5 + \frac{1}{6} - \frac{1}{72} = 0.6528$ under an ideal single-note semantic oracle), staying substantially below cross-visit-deduped semantic encoders.
  3. **Exact Observable Round-Trip:** `_read_discrete_record` verifies Current Visit's verbatim copied prefix, disjoint `K_stale` membership, exact `K_curr` cell decode, and exact structured decoding on every patient before sampling $A, Y, C$; exact finite-state census enumeration yields zero-MC-error `ate_pop`, `cate_q`, `mu0_q`, `mu1_q`, `eif_var_pop`, `kappa_ess`, and censoring-aware unstratified Manski bounds (`_rmst_observed_manski_endpoints` on `PROSE_S4` RMST, matching core Round 9).
- **Continuous Numeric Scenario (`S3`) — `6–8`-Note Long Copy-Forward EHR Surveillance (`P0-D01`, `P1-04`, `P1-06`, `PG-7`, `PG-9`, `P2-04`):**
  - **Realized Date Support (`P2-04`):** `4` clinic notes sharing **`4×` verbatim copy-forward** of 3 digit-free, qualitatively-neutral blocks (`EHR_A_s3 + EHR_B_mid_s3 + EHR_BG_s3`, prefix `747–1,101 >= 713` tokens): Visit 1 in `[-160, -125]`, early surveillance at **`-60`**, mid clinic in `[-38, -25]`, recent surveillance at **`-7`**, plus `n_mid in {1, 2}` neutral digit-free interim notes sampled without replacement from `[-115,-66] ∪ [-55,-41] ∪ [-22,-12]` and `n_trail in {1, 2, 3}` trailing neutral digit-free admin notes sampled without replacement from `[-5, -1]` (with `n_mid = 1` when `n_trail = 3`, yielding `6–8` notes/patient; footers & interim shells drawn without replacement per chart).
  - **Single Shared Exchangeable Skeleton Inventory (`P1-04` closed):** Both `-60d` (`K_early`) and `-7d` (`K_recent`) draw distinct unordered skeleton pairs without replacement from ONE shared exchangeable inventory (`512 ctx`, `128 q` per split) and assign `(early, recent)` via an independent per-patient fair 50/50 coin flip (`r_cf.randrange(2)`), establishing **exact distributional exchangeability** between early and recent date-free narrative skeletons (`skeleton_id ⊥ (role, X_num, A, Y)`).
  - Implements **M1g/M1i/M1j `P0-D01`** globally-$C^1$ cross-visit physical log-ratio wave $\psi_j(\log(V_{j,\text{rec}}/V_{j,\text{early}}))$ built on $u_2(t) = (2\sin(2\pi t) - \sin(4\pi t))/\sqrt{2.5}$ with exact continuous-wave orthogonality $\mathbb{E}[T\,u_2(T)] \equiv 0$, display-rounded 3-digit grid $N=250{,}000$ MC tolerance $r^2 \le 0.001$ across all 58 template-free families on final nonlinear targets (`protocol_r9.md §1.3`), constant printed digit width (`W === 3`), equal paired unit-token character lengths, `0.0` ULP scalar/batch canonicalization parity (including explicit boundary-tie regression), strict positive ratio gaps across paired pure-SI branches (100% disjoint between `prose_dev`, `prose_sealed`, and core `adv_r9_sealed`), exact analytic `ATE` (`mc_se = 0.0`), and frozen $N = 250{,}000$ MC population oracle.

---

## 3. Offline 3-Stage Certification & Exact Aggregate Independent Non-LLM Verification (`dev` & `sealed_eval`)

*(Every metric below is auto-computed directly from the final frozen Rev 4 `.jsonl.gz` banks, `provenance_rev4.json`, and dedicated pytest suite across all `18` discrete bits [`9 dev + 9 sealed`] and all `48` draws; zero sealed strings or attributes disclosed.)*

- **Offline Generation Provenance & Retained Restricted Archive (`#837`, `#971`, `P2-03`):**
  - All Rev 4 fresh generation & blind `temp=0.0` verification ran strictly on dedicated `http://camus.dfci.harvard.edu:8001/v1/chat/completions` (`RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-FP8`, `enable_thinking=False`, **`0` requests to permanently banned host `sn4622130540`**).
  - Restricted provenance archive preserved outside git at `/data1/ken/pcori_dev/r9_prose_rev4_cache/provenance_rev4.json` (SHA-256 `d961f736f75dd3b3e055e3935fe4d371dbe11067735a8e9aae05d0fbbcb38226`), recording builder SHA-256, endpoint, model ID, Merkle record-hash roots, aggregate Stage-1/Stage-2 counts (`frames`: `6,419` gen attempts / `2,626` ok / `8,978` clean-scrubbed seed; `assertions`: `35,267` Stage-1 attempts / `28,021` Stage-1 equal-shape ok / `44,794` Stage-2 blind-verified halves; `s3_shared`: `2,382` gen attempts / `297` ok / `984` clean-scrubbed seed; `shells`: `6,568` gen attempts / `2,180` ok / `976` clean-scrubbed seed), and exact 18-bit audits.
  - **Exact Frozen Record-Origin Transparency (`server_idx` tags across `9,280` records/split):**
    - `k_curr` (`5,952/split`) & `k_stale` (`1,152/split`): `100%` `server_idx = 1` (freshly assembled from `camus:8001` coin-flip equal-shape minimal-pair assertions + Rev 4 rendered-4gram-clean frames).
    - `ehr_shell` (`1,536/split`): `100%` `server_idx = 1` (Rev 3 `172.24.216.113:8002` shells surviving Rev 4 `1,792,534` rendered 4-gram & prefix-floor scrub + fresh `camus:8001` replacements).
    - `s3_kernel` (`640/split` single shared exchangeable pool): `dev` = `398` `server_idx = 1` + `242` `server_idx = 0`; `sealed_eval` = `395` `server_idx = 1` + `245` `server_idx = 0` (pre-`#837` clean skeletons surviving Rev 4 `1,792,534`-4gram & floor scrub + `297` fresh `camus:8001` replacements; `server_idx` is strictly independent of `(early, recent)` visit role by fair per-patient coin assignment).
- **Stage 1 (Deterministic Hygiene, Rendered Prior 4-Grams, & Equal-Shape Enforcement, `P0-01`/`P1-01`/`P1-03`):** Exact 4-section clinical note structure (`180–260` words), zero markdown/bullets, **`0` rendered prior-suite `R1..R9` + `numeric_notes_eval.py` 4-gram hits across all `18,560` frozen records AND inter-block seams** (scanned against `1,792,534` conservative rendered 4-grams), **`0` exact duplicates globally**, **`0` internal `\n\n` breaks**, exact `0` stray digits & `0` `neural_numeric` shell hits on `S3`, and **`0`** normalized ICD/CPT code overlap across ALL `benchmarks/swarm_bench_v1/*.py` files (incl. `numeric_notes_eval.py`) and across splits.
- **Stage 2 (Blind `temp=0.0` Verifier):** `100.0%` blind polarity & clinical fluency verification on BOTH positive and negative halves of every coin-flip minimal pair prior to fair half-selection (`S1/S2/S4`) and `100.0%` qualitative neutrality verification on all `S3` skeletons & shells.
- **Stage 3 (Soft-Minimax Pinned-50-Tokenizer Twin Matching):** 40-pass Soft-Minimax coordinate descent across all **`50/50` pinned** config-aware local HF tokenizers + `8` surface features (`DEAD_M=0.011`), selecting `K_curr` prior to strictly disjoint `K_stale`, with exact persona parity (`exact_balance_ctx = True`, `exact_balance_q = True` on `100%` of scenarios).
- **Exact Aggregate Independent Non-LLM Verification (`12/12` dedicated Rev 4 pytest tests PASS across BOTH splits & all `48/48` draws):**
  - **`P0-01` Content-Free Sentence-Shape & Ordered-Word-Length Probes (ALL 5 Astra representations):**
    - **Isolated `K_curr` (`90` OOF + `90` `ctx -> q` checks across 18 bits):**
      - `sent_surf`: OOF **`[0.4591, 0.5280]`** (mean `0.4993`), `ctx -> q` **`[0.4634, 0.5465]`** (mean `0.4959`).
      - `sent_cw`: OOF **`[0.4653, 0.5266]`** (mean `0.4985`), `ctx -> q` **`[0.4286, 0.5787]`** (mean `0.4983`).
      - `ord_wl_pos`: OOF **`[0.4599, 0.5357]`** (mean `0.4998`), `ctx -> q` **`[0.4559, 0.5483]`** (mean `0.4941`).
      - `ord_wl_nopos`: OOF **`[0.4541, 0.5250]`** (mean `0.4893`), `ctx -> q` **`[0.4518, 0.5549]`** (mean `0.4893`).
      - `punct`: OOF **`[0.4529, 0.5330]`** (mean `0.4985`), `ctx -> q` **`[0.4370, 0.5434]`** (mean `0.5016`).
    - **Reconstructed Longitudinal Deduped Novel Block (`90` OOF + `90` `ctx -> q` checks across 6 laws × 3 bits × 5 probes):** OOF **`[0.4250, 0.5538]`** (mean `0.4961`, `0/90 > 0.554`), `ctx -> q` **`[0.4050, 0.5920]`** (mean `0.4928`, `0/90 > 0.592`).
  - **Per-Section + Total Surface Vectors (`18/18` bits):** 5-fold OOF `ctx` AUROC **`[0.4620, 0.5319]`** (mean `0.5004`); `ctx -> q` AUROC **`[0.4449, 0.5529]`** (mean `0.4973`).
  - **ALL `50/50` Pinned Config-Aware Recursive Local HF Tokenizers (`P1-D01`, `P2-01` exact `PINNED_50_TOKENIZER_KEYS` set equality & asset rehashing; `900` OOF + `900` `ctx -> q` checks):**
    - 5-fold OOF `ctx` across ALL `900/900` checks: strictly inside `[0.45, 0.55]` (`max_50tok_oof` across 18 bits in **`[0.5151, 0.5465]`**, global max **`0.5465`**!).
    - Out-of-sample `ctx -> q` across ALL `900/900` checks: positive-transfer ceiling **`<= 0.5468`** (`max_50tok_q` in **`[0.5000, 0.5468]`**), 50-tokenizer mean in **`[0.4536, 0.5369]`** (mean `0.5020`).
  - **Synchronized Masked-Span Non-Target BoW & All 4 Parities (`P1-05`, thresholds synchronized across plan/manifest/builder/tests: OOF `[0.44, 0.55]`, single-bit `ctx -> q` `[0.40, 0.575]`, parity `ctx -> q` `[0.41, 0.59]`):**
    - Masked `word (1,2)` (`18` bits): OOF **`[0.4461, 0.5350]`** (mean `0.4952`); `ctx -> q` **`[0.4547, 0.5413]`** (mean `0.4928`).
    - Masked `char_wb (3,5)` (`18` bits): OOF **`[0.4540, 0.5133]`** (mean `0.4940`); `ctx -> q` **`[0.4391, 0.5581]`** (mean `0.4967`).
    - All `4` parities (`b1^b2, b1^b3, b2^b3, b1^b2^b3`, `24` checks each): surface **`[0.4657, 0.5602]`** (mean `0.4996`), masked `word (1,2)` **`[0.4513, 0.5623]`** (mean `0.4931`), masked `char_wb (3,5)` **`[0.4597, 0.5607]`** (mean `0.4967`).
  - **Scoped Word-BoW Suppression vs Frozen `TinyOncBERT` Headroom (`18/18` bits on isolated `K_curr`):**
    - Scoped `K_curr` `Tfidf(word 1–2)` `ctx -> q` AUROC: **`[0.4515, 0.5438]`** (mean `0.4977`, `18/18 <= 0.62`).
    - Paragraph-pooled frozen `TinyOncBERT` `ctx -> q` AUROC: **`[0.7456, 0.9859]`** (mean **`0.8955`**, `18/18 >= 0.74`), headroom over word-BoW **`[+0.2115, +0.5127]`** (mean **`+0.3978`**, `18/18 >= +0.15`).
  - **Rev 4 Multi-Note Long Copy-Forward Structural Floors (`P1-01`) & Fixed-Position Partial-Access Verification (`P1-02`, all `48/48` draws & all `6` discrete laws across `b1, b2, b3, b1_xor_b2`):**
    - All `36` discrete draws (`ctx+q`): `6–13` notes, prefix **`[754, 1,094]`** (`>= 688`), footer **`[181, 505]`** (`>= 163`, `SD` in `[79.0, 96.0]`), total **`[1,208, 1,856]`** (`>= 1,100`), offset **`[0.5910, 0.7869]`**.
    - All `12` S3 draws (`ctx+q`): `6–8` notes, prefix **`[747, 1,101]`** (`>= 713`), footer **`[180, 464]`** (`>= 163`, `SD` in `[77.1, 78.9]`), total **`[1,179, 1,784]`** (`>= 1,100`), offset **`[0.6029, 0.7960]`**.
    - `first_512` (bit-exact identical on Visit 1 & Current Visit), `last_128`, `last_note_only` (`notes[-1]` interior encoder **`[0.4583, 0.5442]`**), full `K_stale`, and PG-9 chart-metadata/offset/post-dedup-length probes ALL collapse to chance (`[0.42, 0.58]`, mean in `[0.47, 0.53]`, OOF `<= 0.57`).
    - Full-note `Tfidf(word 1–2)` stays suppressed (**`[0.4431, 0.5404]`**), fixed interior single-note offsets `notes[-2..-4]` (`128×2` frozen `TinyOncBERT`, `54/54` checks) stay bounded at **`[0.4490, 0.6543]`** (at the exact `1/6` Bayes partial-access ceiling `0.6528`), while cross-visit-deduped domain-general `128×3` frozen `TinyOncBERT` achieves **`[0.6400, 0.9986]`** (mean **`0.8663`**, headroom over full-note word-BoW **`[+0.1534, +0.5537]`** mean **`+0.3709`**, advantage over best fixed interior offset **`[+0.1140, +0.4028]`**).
  - **`S3` All-12-Draw Chronology (`P1-04`), Real-Target Dummy & True 2-Cohort Paired Randomization (`P1-06`), & Full M1j `P0-D01` 58-Family Battery (`P2-02` exact):**
    - **Chronology across ALL `12/12` draws (`P1-04`):** within-cohort skeleton-identity 5-fold OOF **`[0.4553, 0.5114]`** (mean `0.4913`), skeleton-grouped 5-fold CV **`[0.4719, 0.5117]`** (mean `0.4931`), per-patient randomized-order accuracy on isolated block-3 **`[0.4500, 0.5650]`** (mean `0.5096`) and full notes **`[0.4250, 0.6150]`** (mean `0.5113`), plus `TinyOncBERT` randomized-order check on `d=0`.
    - **All-12-draw parsing & negative controls (`P1-06`):** exact **`8/8`** `neural_numeric` mentions/patient (`0` digits in `first_512`, `last_128`, `last_note_only`, and all `S3` EHR shells); `W === 3` constant & equal paired unit char lengths; exact `0.0` ULP scalar/batch parity across 100% of display grids + explicit display-rounding tie midrank & boundary-tie regression test; real-target (`prop, mu0, cate`) dummy-substituted full-chart & block-3 `R^2 <= 0.03` (word + char across all 12 draws; `TinyOncBERT <= 0.02` on `d=0`); canonical SI GBDT `R^2 >= 0.72` with order-blind drop `>= 0.25`; unit-blind GBDT & Spline `<= 0.05`; value-blind GBDT `<= 0.05`; and **true 2-cohort independent paired randomization** (`ctx` AND `q` independently randomized per `protocol_r9.md §3` / `R:122`) GBDT & Spline `<= 0.05` across all 12 draws & 3 targets.
    - **Full M1j `protocol_r9.md §1.3` 58-family template-free context-only battery:** **Tier 1** (`1,044` comps, `250k` display-rounded MC) max **`0.00004279`** (`<= 0.001`), **Tier 2** (`58` pooled 12-draw family means) max **`0.006303`** (`<= 0.015`) & within-split max **`0.010513`** (`<= 0.015`), **Tier 3** (`6,264` single comps) max **`0.067426`** (`<= 0.075`, `0/6,264` exceedances).
  - **`S4` Causal Oracle & Secrecy Firewall:** Exact RMST event×censoring cross-product EIF identity (`<= 1e-10`), censoring-aware Manski parity (exact `<= 1e-11` + `N=100k` MC), shifted-query Bayes marginal (`<= 1e-12`), and `0` sealed token disclosures in both public documents.

---

## 4. `adv_r9_prose_dev` Scenario Catalog (`4` Laws × `4` Draws = `16` Dev Studies)

| Law ID | Stress Fam | Outcome | Notes / Pat | `n_ctx / n_q` | `ATE_pop` | `CATE SD` | `Scale` ($\sigma_Y$) | `|Bias|/SE` | $\kappa_{\text{ESS}}$ | Oracle $z_R$ | Unstratified Manski | Oracle Type |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `r9_prose_dev_s1_ric_confounded_null_bin` | `PROSE_S1` | binary | `6–13` (copy-fwd, 1.24k–1.78k/cur) | 1024 / 200 | +0.0000 | 0.0000 | 0.5000 | 15.59 | 0.655 | 0.00 | [-0.3088, 0.6912] | Exact Census |
| `r9_prose_dev_s2_powered_cate_cont` | `PROSE_S2` | continuous | `6–13` (copy-fwd, 1.25k–1.79k/cur) | 1024 / 200 | +2.6091 | 8.2086 | 13.9927 | 20.65 | 0.779 | 24.42 | `None` | Exact Census |
| `r9_prose_dev_s3_numeric_si_cont` | `PROSE_S3` | continuous | `6–8` (`-60d,-7d`, 1.20k–1.72k/surv) | 1024 / 200 | +1.2500 | 9.4661 | 12.6612 | 20.16 | 0.756 | 30.93 | `None` | Exact ATE + MC(250k) |
| `r9_prose_dev_s4_whole_mod_missing_rmst` | `PROSE_S4` | rmst (`360d`) | `6–13` (~25% MNAR `()`, 1.31k–1.86k/cur) | 1024 / 200 | -32.1263 | 73.7205 | 131.2516 | 2.36 | 0.761 | 8.57 | [-234.0681, 180.0598] | Exact Census (censor-aware Manski) |

### `adv_r9_prose_dev` Clinical Domains, Concepts, & Authoring Personas
- **Structured Channels (`dev` only, zero duplication of `S3` analytes):** `labs`: `crp_mg_l` (`sodium_mmol_l`, `magnesium_mg_dl`); `vitals`: `pulse_ox_pct` (`hr_rest_bpm`, `dbp_mmhg`); `pros`: `symptom_burden_0_10` (`appetite_0_10`, `activity_0_10`); `X_manual`: $d = 10$ (1 randomized active binary col on `S1/S2/S4` via exact 6-decimal truncated-$\mathcal{N}(0,1)$ midpoint cutoff, analytic TV $< 5 \times 10^{-7}$; `0` active cols on `S3`); routine encounters from 15 fresh ICD (including `"C34.11"`, replacing `"C34.90"` per `P1-03`) + 9 fresh CPT codes (`0` overlap across ALL `benchmarks/swarm_bench_v1/*.py` files incl. `numeric_notes_eval.py`).
- **S1 (`r9_prose_dev_s1_ric_confounded_null_bin` — Thoracic Oncology / Stage IV NSCLC):**
  - `b1` (Entity-bound negation): current hemoptysis / blood-streaked sputum (with symmetric neutral return precautions in `A&P`).
  - `b2` (Historical-vs-current temporal contrast): immune-related pneumonitis (historical resolved vs active current).
  - `b3` (Epistemic hedging): pericardial effusion (indeterminate/equivocal vs confirmed definite).
  - Exact zero-effect null (`ATE = 0`, `CATE = 0`), three variable-disjoint 2-way cross-modal interactions (`max |marg_cov| < 1e-17`, `|Bias|/SE = 15.59`).
- **S2 (`r9_prose_dev_s2_powered_cate_cont` — GI Oncology / Metastatic Colorectal Cancer):**
  - `b1` (Entity-bound negation): peripheral sensory neuropathy / paresthesia.
  - `b2` (Epistemic hedging): hepatic metastatic lesion enlargement.
  - `b3` (Historical-vs-current temporal contrast): treatment-associated oral mucositis.
  - Powered CATE ($z_R = 24.42$), nonlinear baseline, heteroskedastic Student-$t_5$ arm calibration, exact `1/8` marginal across text cells.
- **S3 (`r9_prose_dev_s3_numeric_si_cont` — Thoracic Oncology Longitudinal Surveillance, `-60d` & `-7d`):**
  - Narrative-buried continuous SI measurements with equal patient-role counts across visits, constant printed digit width `W === 3`, equal unit-token char lengths across paired branches, strict positive cross-visit ratio gaps, and matched-unit non-patient calibration distractors:
    - Standing body weight (`lb` <-> `kg`, `[40.0, 58.0]`, `R = 2.20462`, 2-char units)
    - Index pulmonary nodule diameter (`mm` <-> `cm`, `[3.00, 9.00]`, `R = 10.0`, 2-char units)
    - Pleural fluid drainage volume (`mL` <-> `dL`, `[2.00, 9.60]`, `R = 100.0`, 2-char units)
- **S4 (`r9_prose_dev_s4_whole_mod_missing_rmst` — Breast Oncology / HR+ Metastatic Breast Cancer, RMST `360d`):**
  - `b1` (Entity-bound negation): skeletal bone pain; `b2` (Temporal contrast): palmar-plantar erythrodysesthesia (hand-foot syndrome); `b3` (Epistemic hedging): calf deep venous thrombosis.
  - **Orthogonal MNAR + Unseen Capture Shift:** `notes = ()` (~25% MNAR in both `ctx` and `q` driven by latent severity) cleanly separated from `pros` (100% present in `ctx`, withheld in 25% of `q`, producing strictly unseen `(notes=1, pros=0)` and `(notes=0, pros=0)` query states with exact `unseen_capture_query_mask` and marginalized causal query oracles $\mathbb{E}[Y(a)\mid X_{\text{obs}}]$), crossing arm hazards over `(45, 120, 225, 315)` days, $\min G(H) = 0.525 \ge 0.35$.
- **Disjoint `ctx` vs `q` Authoring Personas (`dev` only):**
  - `ctx` (`4` personas per specialty): academic medical center attending, senior university hospital fellow, tertiary clinic nurse practitioner, multidisciplinary tumor board specialist.
  - `q` (`4` disjoint personas per specialty): regional community cancer center physician, satellite infusion clinic physician assistant, rural tele-oncology clinician, multispecialty ambulatory group physician.
