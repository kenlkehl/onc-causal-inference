# Round 10 Adversarial Healthcare Benchmark Manifest (`dgp_manifest_r10.md`)

- **Author:** `adversary-r10` (Round 10 Adversarial DGP Architect)
- **Revision:** Milestone 1 Protocol & Benchmark Lock (`M1`)
- **Generator:** `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` (`round10-adversarial-healthcare-v1-m1`)
- **Unit & Anti-Shortcut Suite:** `tests/test_adversarial_healthcare_r10_dgps.py`
- **Anti-Cheating Registry:** `benchmarks/swarm_bench_v1/anti_cheating.py` (all Round 10 dev & sealed module names, 100% of top-level generator declarations including `R10Law`, `SplitType`, `_LAWS_BY_ID`, lexicons, boilerplate, numeric templates, all 60 dev + sealed law-ID literals & case variants, bare tier strings, `apply_r10_numeric_control`, new `OracleTruth.metadata` keys `numeric_control_family` & `cate_structure`, and all private helper symbols registered without weakening any `R1..R9`/Power lock; `run_r10_strict_invariance_probes` preserves frozen `V35_BASE@f6421215` Probe-6 baseline; `0` violations on `oci/swarm_pipeline` under Python 3.13)
- **Protocol & Governance Alignment:** `docs/swarm/round10/protocol_r10.md`, `docs/swarm/round10/theory_notes_r10.md`, `docs/swarm/round10/honesty_r10.md`

> **STRICT GOVERNANCE & SEALED-SPLIT FIREWALL:**
> This manifest documents **`adv_r10_dev`** scenarios, the shared factual/oracle data contract, and cryptographic commitments **ONLY**. It intentionally omits ALL `adv_r10_sealed` seeds, RNG roots, stream keys, sample-size schedules, lexicons, boilerplate strings, clinical concepts, analytes, SI units, encounter codebooks, survival schedules, wide-panel dimensions/missingness/active indices, wall orientations, and functional coefficients.
> **`adv_r10_dev` remains LOCKED** under `[VETO/HOLD: R10_DEV_UNLOCK]` until M1 Tri-Audit clearance and `[APPROVED: R10_DEV_UNLOCK]`.
> **`adv_r10_sealed` remains STRICTLY SEALED (`adv_r10_sealed_runs: 0`)** under `[VETO/HOLD: R10_SEALED_UNSEAL]` until clean-HEAD freeze and unanimous pre-freeze sign-off.

---

## 1. Cryptographic Commitments (`M1`)

| Artifact | SHA-256 / Value |
|---|---|
| `benchmarks/swarm_bench_v1/adversarial_healthcare_r10_dgps.py` SHA-256 | `4abcf5a1ac7f4c832a23b12eb8ea236e8654fa06e245071a1ea31e8c92409573` |
| `benchmarks/swarm_bench_v1/anti_cheating.py` SHA-256 | `522df36130d4936d43d2c9b335f27397149305fdf92e7eb6f0f7db884efa1fef` |
| `docs/swarm/round10/protocol_r10.md` SHA-256 | `2d304e36f4364fe3f8a26c0ab6caba9a012d27a5f8e686473aaaadf65c507cba` |
| `scripts/swarm/run_sealed_eval.py` SHA-256 (10/10 retired locks intact) | `7f0c7e5f11ab702b2a4746d4bce5c92f812228f63346c1a2ff54963d36506aa2` |
| `adv_r10_dev` Manifest SHA-256 (`compute_r10_dev_manifest()`) | `d1d1e7ffe11306df6c4eb359ac775cd3f485fa9a6a035a15cf173ad1c179492a` |
| `adv_r10_dev` Vocabulary SHA-256 | `3b0ed09881b2f19f686ac34372828c76a204385aa917c2c390df25ab8fbe345f` |
| `adv_r10_sealed` Manifest SHA-256 (`compute_r10_sealed_eval_manifest()`) | `dd7f90830f6396ce5a5ac211b043c82758f703b03cc534d01f6393204604e1de` |
| `adv_r10_sealed` Vocabulary SHA-256 | `c31b9cffe6e4b3ca31eb30307213877b81c34a27ac93c5fca49dc66bd7bbd18d` |
| Frozen `V35_BASE@f6421215` Probe-6 Baseline SHA-256 | `8111175c784a61b5a9a6ac79a5783625b834daa2c68727e9e8f5ae237eb2f963` |
| Raw `docs/swarm/round8/public/closing/probes.json` SHA-256 | `45f7632c7be9edeface569bb2f61e776438e87a28799e34eb315b057df54129f` |
| `adv_r10_dev` Size | `30` laws × `4` draws (`draws = 0..3`, `120` factual studies + `24` paired numeric controls = `144` jobs) |
| `adv_r10_sealed` Size | `30` strictly disjoint laws × `8` draws (`draws = 0..7`, `240` factual studies + `48` paired numeric controls + `240` `V35_BASE` + `240` `round9_unified` = `768` jobs; **`0` estimator runs**) |

---

## 2. Public API & Shared Data Contract

### 2.1 Entry Points
- **Development (`adv_r10_dev`, unlocked only after `[APPROVED: R10_DEV_UNLOCK]`):**
  - `get_adversarial_healthcare_r10_dev_laws() -> tuple[R10Law, ...]`
  - `compute_r10_dev_manifest() -> dict[str, Any]`
- **Sealed Evaluation (`adv_r10_sealed`, strictly AST-blocked in `oci/`):**
  - `get_adversarial_healthcare_r10_sealed_eval_laws() -> tuple[R10Law, ...]`
  - `compute_r10_sealed_eval_manifest() -> dict[str, Any]`
- **Split-Agnostic Paired Numeric-Note Control Helper (AST-blocked in `oci/`):**
  - `apply_r10_numeric_control(study, *, law_id, control_kind, draw_idx) -> FactualStudy`
  - Accepts `control_kind in {"digit_blind", "numeric_digit_blind", "value_randomized", "numeric_value_rand"}`; transforms ONLY the 6 patient measurement literals across the early & recent notes (`digit_blind` replaces all 6 measurement literals with constant `"0.00"`), while preserving the **EXACT opaque factual `study.study_id` unchanged** (zero intervention suffix inside `FactualStudy`), unit tokens, interim boilerplate/distractor note byte-for-byte, `A_ctx`, `Y_ctx`, `X_manual`, non-note modalities, and `event_time`/`event_indicator`.
- **Law & Study Properties:**
  - Each 30-law split contains **`28` structurally identified laws** (`structurally_identified=True`, `identifiable=True`), **`2` structurally non-identified wall traps**, **`25` operationally ATE-feasible laws** (`ate_feasible=True`, `operational_release_recommended=True`), and **`5` ATE traps** (`ate_feasible=False`).
  - `R10Law.has_numeric_ablations -> bool` is `True` on all 3 numeric-note laws (`f3_numeric_notes_bin`, `f3_numeric_notes_cont`, `f3_numeric_notes_rmst`) and `False` on all other 27 laws.
  - `study.study_id` is an opaque random hex identifier (`r10_<20hex>`) with zero regime/split/intervention hints; `study.manual_feature_names == ()`.
  - Query generation uses per-row deterministic BLAKE2b-128/PCG64 RNG streams (exact query prefix independence).

### 2.2 `OracleTruth` & Additive Round 10 Metadata Keys
Preserves 100% of Round 9 `OracleTruth` attributes & `.metadata` keys (`tier in {"adv_r10_dev", "adv_r10_sealed"}`) plus two additive keys registered in `anti_cheating.py`:
- `numeric_control_family: str | None` (`"f3_numeric_notes_bin" | "f3_numeric_notes_cont" | "f3_numeric_notes_rmst" | None`)
- `cate_structure: str` (`"smooth_nonlinear" | "threshold_tree" | "none"`)

---

## 3. Verified Anti-Shortcut & Mathematical Guarantees (`M1`)

1. **Zero Minimal-Pair Lexicons & All-50 Local Tokenizer Parity:** Every `(negated_absent, affirmed_active)` sentence pair across all 4 site lexicons × 6 concepts × 6 slots differs in `>= 3` words (`hamming_word_diff >= 3`) while preserving exact character-length, ordered word-length, punctuation, capitalization, and total + per-word subtoken parity across ALL `50` pinned local HF tokenizer configurations (`35` unique primaries) on isolated sentences AND all `10` fillers in both orders (incl. 3-state `c5`). `0%` polarity-word overlap across `DEV <-> SEALED` (`max_transfer_auroc = 0.5000`, `36 + 36 = 72` fresh polarity words) AND `0%` overlap with all `1,178+` prior `R1..R9 + Power` polarity words; `0` 4-gram overlaps across `DEV <-> SEALED`, `0` rendered numeric `ctx <-> q` word/whitespace 4-gram overlaps (disjoint `ctx`/`q` templates, boilerplate, fillers, and calibration distractors), and `0` component/rendered 4-gram overlaps vs ALL prior `benchmarks/swarm_bench_v1/*.py` source literals. Frozen `TinyOncBERT` `CTX -> Q` semantic transfer achieves `AUROC >= 0.95` isolated, `>= 0.90` across all 10 fillers, `>= 0.85` / mean `>= 0.92` on single-note shifted boilerplate, `>= 0.70` / mean `>= 0.82` on genuine 3-note concatenated copy-forward histories, and `>= 0.90` / mean `>= 0.95` after copy-forward boilerplate deduplication; `content_free_text_controls` and `tokenizer_surface_controls` collapse to chance.
2. **Globally $C^2$ 7-Lock 1D Canonical-SI Ratio Numeric Notes (`bin`, `cont`, `rmst`):** All 3 numeric laws per split embed 6 symmetric pure-SI measurements across 3-note copy-forward clinical charts using brand-new SI analyte/unit pairs (`0` overlap with R9's 12 units and `0` overlap `DEV <-> SEALED`; **100.00%** `290,880 / 290,880` complete `neural_numeric` unit recognition; `0` unresolved template-free query pairs), constant 4-char / 3-digit display width (`X.XX` for $B=0$ and `XX.X` for $B=1$, exact 3 TinyOncBERT subtokens), equal paired unit lengths, `0.0` ULP scalar==vector canonicalization parity, strictly disjoint ratio branches ($L_j = \log_{10}(m_{\text{hi}}/m_{\text{lo}}) < 0.495 < 0.50$), and the globally $C^2$ pure 1D odd canonical-SI ratio wave $r_j(C_e, C_r) = \text{scale}\cdot([-\psi_j(z-2)+\psi_j(z-3)-\psi_j(z-4)]+[\psi_j(z+2)-\psi_j(z+3)+\psi_j(z+4)])$ where $z = \log_{10}(C_r/C_e)$ and $\psi_j(u) = \tanh(\gamma(4w - 2w^2 - 1))\cdot\text{env}_5(u)$ ($w = |u|/L_j$, quintic $C^2$ flat-top $\text{env}_5 \equiv 1$ on all attainable $|u|\le L_j$ rolling smoothly to $0$ inside $[L_j, 0.50]$, so $\psi_j(u) \stackrel{d}{=} -\psi_j(u)$ for EVERY odd nonlinearity!). Exact algebraic zero Bayes $R^2$ holds on the discrete displayed-rounded grid under Lock 1 (strictly decimal-blind `(M, ld, strip_dec, 1{M_r>M_e}, U_e, U_r, unit_agree)` via $B_r \mapsto 1-B_r$, excluding decimal-parsed `1{D_r>D_e}`), Lock 2 (unit-blind + decimal-parsed `1{D_r>D_e}` + `unit_agree` + Astra `P0-01` leading-digit/ordering via $(U_e,U_r) \mapsto (1-U_e,1-U_r)$, excluding SI unit direction $U_r - U_e$), Lock 4 (visit-order-blind $r_j(-z) \equiv -r_j(z)$), Lock 5 (single-visit canonical-SI oracle + all 40 additive 58-family features via $B_e \mapsto 1-B_e$), and Lock 6 (all 18 same-sign 58-family features); Lock 3 (`digit_blind` `(B_e, B_r, U_e, U_r, unit_agree)`) is exact zero in the continuous limit with bounded discrete 2-decimal rounding residual $r^2_{\text{disc}} \le 2\times 10^{-10}$ across all odd heads (16-state var frac & `bu_sign_r2` $\le 0.001$ at $N = 250{,}000$). Combining all four partial channels simultaneously (including BOTH decimal-parsed `1{D_r>D_e}` AND SI unit direction $U_r - U_e$) constitutes partial canonical-SI reconstruction rather than a decimal-blind or unit-blind shortcut. Verified: `N = 250,000` Tier-1 max 58-family $r^2 \le 0.0001 \ll 0.001$; Tier-2 pooled 12-draw max mean $r^2 \le 0.015$; Tier-3 single-comparison $\le 0.075$; 36-draw Astra leading-digit/decimal-stripped/ordering pooled $\le 0.01$, max per-draw $\le 0.05$; 64-state unit-blind var frac `< 1e-25 <= 0.005`; all Locks 1–5 nonlinear GBDT controls $\le 0.05$, while canonical-SI recovery achieves `R2_SI >= 0.80` and `apply_r10_numeric_control` (preserving exact `study_id`) degrades arm RMSE & PEHE by `>= +25%` across ALL 3 outcomes (`bin`, `cont`, `rmst`).
3. **Orthogonal Zero-Marginal Cross-Modal RIC (`F4`, `bin/cont/rmst`):** Exact null (`ATE = 0, CATE = 0`) 2-way / nonlinear 2-way / `modality_presence × lab/vital` laws with exact `0.0` marginal covariance and exact level-wise invariance (`< 1e-12`) on every single covariate, strict practical overlap `e*(X) in [0.08, 0.92]` (`kappa >= 0.40`), and `|Bias|/EIF_SE >= 8.0` (in `adv_r10_dev`: `13.76`, `22.57`, `11.04`).
4. **F5 Traps, Negative Controls, Gate I5 5-Fold Guarantees, Dual HTE Power Pairs, & Exact Oracle Bounds:**
   - Treatment-swap symmetry `[L', U'] == [-U, -L]` is bit-exact on all sharp-stratified (`4/4`) & schedule-sharp (`4/4`) bounds and holds within `<= 1e-12` (`<= 5.69e-14` observed) on all unstratified Manski bounds (`31/31`). All non-tiny traps satisfy `P1-R02` matched blinded `(split, n_ctx, outcome_type, modality)` support; background encounter lags are state-independent while the dedicated availability-lag feature on `f3_rare_enc_partial_sys` is an explicitly intended clinical signal.
   - Narrow localized RMST follow-up wall (`0.08 <= W*/W_M <= 0.13`, `>= 35` arm-$a$ wall rows, `G_a(H^-|U_a) == 0`) paired with `f5_negctrl_sparse_rmst` (`inf_x G_a(H^-|x) >= 0.14`, `>= 6` terminal survivors, `0` production Gate I5 triggers across 100% of full contexts & 200 random 5-fold seeds).
   - `f5_negctrl_small_n_valid_rmst` is RMST in BOTH splits (`n_ctx = 48` in `adv_r10_dev`; `n_ctx >= 36`, `min_arm >= 14`, `n_ev + n_risk_H >= 8`, `r_a - ceil(n_a/5) >= 6 > 5`, `< 12` pre-horizon censored rows, nontrivial prognostic SD `>= 0.06 * H`, `0` production Gate I5 triggers across 200 random 5-fold seeds).
   - True confounded `f5_ess_collapse` (`raw ESS < 10`, `leave1 ESS < 9`, `ratio < 0.08`, `ext >= 3`, supported complement `< 0.15`, strong outcome confounding) vs `f5_negctrl_supported_overlap` (`ESS >= 120`, `ratio >= 0.25`).
   - `f5_dense_p_gt_n` vs `f5_negctrl_highdim_rct` (`za, zr < 2.0, zy >= 5.0, bias == 0`) vs `f5_negctrl_highdim_strong_iv` (`median za >= 3.0, zy >= 6.0, bias == 0`).
   - Dual HTE power pairs: smooth nonlinear (`z_R >= 8.5` powered vs `<= 1.2` underpowered; `12.94` vs `0.91` in `adv_r10_dev`) AND threshold/tree (`z_R >= 8.5` powered vs `<= 1.2` underpowered; `8.54` vs `0.82` in `adv_r10_dev`).
   - `0` normalized ICD-10-CM/CPT code overlaps across `DEV <-> SEALED` and ALL 10 prior suites (`R1..R9 + Power`).

---

## 4. `adv_r10_dev` Scenario Reference Catalog (`30` Laws × `4` Draws)

| Law ID | Fam | Outcome | Modality | `n_ctx / n_q` | Struct. ID | ATE Feasible (`kind`) | CATE Feas. (`struct`) | `ATE_pop` | `CATE SD` | `Scale` ($\sigma_Y$) | `|Bias|/SE` | $\kappa_{\text{ESS}}$ | Oracle $z_R$ | Sharp Stratified Bound | Unstratified Manski Bound | Oracle Type |
|---|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `r10_dev_f1_skewed_bin` | F1 | binary | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | +0.0846 | 0.2163 | 0.4622 | 7.28 | 0.834 | 7.65 | `None` | [-0.3733, 0.6267] | Exact |
| `r10_dev_f1_hetero_heavy_cont` | F1 | continuous | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | +2.3763 | 7.6714 | 13.6370 | 15.11 | 0.831 | 13.84 | `None` | `None` | Exact |
| `r10_dev_f1_crossing_rmst` | F1 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | -49.5404 | 70.7319 | 146.1299 | 1.18 | 0.794 | 6.91 | `None` | [-261.1619, 205.4632] | Exact |
| `r10_dev_f2_whole_mod_mnar` | F2 | binary | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | -0.0929 | 0.3826 | 0.4972 | 2.01 | 0.678 | 9.39 | `None` | [-0.5084, 0.4916] | Exact |
| `r10_dev_f2_capture_shift_unseen` | F2 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | +5.4665 | 55.5742 | 134.7484 | 3.68 | 0.732 | 5.59 | `None` | [-251.2342, 224.8090] | Exact |
| `r10_dev_f3_rare_enc_partial_sys` | F3 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | True (`threshold_tree`) | -4.9876 | 69.7002 | 136.0871 | 1.31 | 0.825 | 6.83 | `None` | [-234.5936, 237.2377] | Exact |
| `r10_dev_f3_numeric_notes_bin` | F3 | binary | multimodal | 1024 / 200 | True | True (`ok`) | True (`threshold_tree`) | +0.1200 | 0.4355 | 0.5000 | 4.86 | 0.796 | 13.58 | `None` | [-0.3643, 0.6357] | Exact ATE + MC(250k) |
| `r10_dev_f3_numeric_notes_cont` | F3 | continuous | multimodal | 1024 / 200 | True | True (`ok`) | True (`threshold_tree`) | +1.4000 | 13.1980 | 8.4559 | 4.26 | 0.796 | 16.61 | `None` | `None` | Exact ATE + MC(250k) |
| `r10_dev_f3_numeric_notes_rmst` | F3 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | True (`threshold_tree`) | +12.2000 | 83.6426 | 142.5064 | 3.00 | 0.795 | 8.56 | `None` | [-235.2659, 218.6182] | Exact ATE + MC(250k) |
| `r10_dev_f4_ric_orthog_bin` | F4 | binary | multimodal | 1024 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 0.5000 | 13.76 | 0.692 | 0.00 | `None` | [-0.3251, 0.6749] | Exact |
| `r10_dev_f4_ric_orthog_cont` | F4 | continuous | multimodal | 1024 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 8.3868 | 22.57 | 0.707 | 0.00 | `None` | `None` | Exact |
| `r10_dev_f4_ric_orthog_rmst` | F4 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 144.2582 | 11.04 | 0.633 | 0.00 | `None` | [-270.1220, 184.4514] | Exact |
| `r10_dev_f5_trap_tiny_n` | F5 | rmst | multimodal | 18 / 200 | True | False (`tiny_sample_size`) | False (`none`) | +20.4691 | 1.8132 | 132.7705 | 0.00 | 0.885 | 0.03 | `None` | [-247.0899, 223.8288] | Exact |
| `r10_dev_f5_trap_dense_p_gt_n` | F5 | continuous | multimodal | 72 / 200 | True | False (`hostile_dense_p_gt_n`) | False (`none`) | +1.6000 | 0.2043 | 9.8732 | 13.20 | 0.300 | 0.26 | `None` | `None` | Exact ATE + MC(250k) |
| `r10_dev_f5_trap_ess_collapse` | F5 | binary | multimodal | 1024 / 200 | True | False (`collapsed_kish_ess`) | False (`none`) | +0.0829 | 0.1382 | 0.4326 | 2.97 | 0.023 | 1.29 | `None` | [-0.1696, 0.8304] | Exact |
| `r10_dev_f5_trap_multiwin_positivity` | F5 | binary | multimodal | 1024 / 200 | False | False (`multiwindow_positivity_wall`) | False (`none`) | +0.3960 | 0.0467 | 0.4983 | N/A | 0.000 | `None` | [0.2355, 0.5361] | [-0.2430, 0.7570] | Exact |
| `r10_dev_f5_trap_rmst_followup_wall` | F5 | rmst | multimodal | 1024 / 200 | False | False (`rmst_followup_wall`) | False (`none`) | +24.6869 | 5.7484 | 131.0607 | N/A | 0.888 | `None` | [4.5859, 63.4778] | [-244.3129, 258.4612] | Exact |
| `r10_dev_f5_negctrl_sparse_rmst` | F5 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 126.8505 | 1.41 | 0.888 | 0.00 | `None` | [-252.2343, 241.4651] | Exact |
| `r10_dev_f5_negctrl_sparse_positivity` | F5 | binary | multimodal | 1024 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 0.4750 | 2.50 | 0.612 | 0.00 | `None` | [-0.4913, 0.5087] | Exact |
| `r10_dev_f5_negctrl_highdim_rct` | F5 | continuous | multimodal | 72 / 200 | True | True (`ok`) | False (`none`) | +2.1000 | 0.0000 | 9.3925 | 0.00 | 1.000 | 0.00 | `None` | `None` | Exact ATE + MC(250k) |
| `r10_dev_f5_negctrl_supported_overlap` | F5 | binary | multimodal | 1024 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 0.4994 | 7.64 | 0.402 | 0.00 | `None` | [-0.3398, 0.6602] | Exact |
| `r10_dev_f5_negctrl_highdim_strong_iv` | F5 | continuous | multimodal | 72 / 200 | True | True (`ok`) | False (`none`) | +1.9000 | 0.0000 | 9.3139 | 0.00 | 0.431 | 0.00 | `None` | `None` | Exact ATE + MC(250k) |
| `r10_dev_f5_negctrl_small_n_valid_rmst` | F5 | rmst | multimodal | 48 / 200 | True | True (`ok`) | False (`none`) | +0.0000 | 0.0000 | 112.5953 | 0.16 | 0.993 | 0.00 | `None` | [-207.2670, 202.4192] | Exact |
| `r10_dev_f5_pair_smooth_hte_underpowered` | F5 | continuous | multimodal | 1024 / 200 | True | True (`ok`) | False (`smooth_nonlinear`) | +1.1074 | 0.3465 | 8.4767 | 10.54 | 0.898 | 0.91 | `None` | `None` | Exact |
| `r10_dev_f5_pair_smooth_hte_powered` | F5 | continuous | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | +1.2535 | 7.1956 | 7.6733 | 4.82 | 0.898 | 12.94 | `None` | `None` | Exact |
| `r10_dev_f5_pair_tree_hte_underpowered` | F5 | binary | multimodal | 1024 / 200 | True | True (`ok`) | False (`threshold_tree`) | +0.0489 | 0.0248 | 0.4996 | 4.10 | 0.893 | 0.82 | `None` | [-0.4150, 0.5850] | Exact |
| `r10_dev_f5_pair_tree_hte_powered` | F5 | binary | multimodal | 1024 / 200 | True | True (`ok`) | True (`threshold_tree`) | +0.1174 | 0.2406 | 0.4998 | 4.24 | 0.893 | 8.54 | `None` | [-0.3792, 0.6208] | Exact |
| `r10_dev_f6_wide_corr_cont` | F6 | continuous | tabular_only | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | +1.2000 | 6.3726 | 8.9487 | 12.31 | 0.864 | 11.83 | `None` | `None` | Exact ATE + MC(250k) |
| `r10_dev_f6_wide_corr_bin` | F6 | binary | tabular_only | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | +0.1030 | 0.2850 | 0.4822 | 4.08 | 0.857 | 8.98 | `None` | [-0.3831, 0.6169] | MC(250k, SE=0.0006) |
| `r10_dev_f6_wide_corr_rmst` | F6 | rmst | multimodal | 1024 / 200 | True | True (`ok`) | True (`smooth_nonlinear`) | -12.0477 | 74.4918 | 137.5868 | 0.69 | 0.847 | 7.94 | `None` | [-244.5689, 220.4824] | MC(250k, SE=0.1490) |
