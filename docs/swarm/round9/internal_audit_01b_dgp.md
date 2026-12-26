# Round 9 Milestone 1b Internal Re-Audit Report: Protocol & Adversarial DGP Suite (`internal_audit_01b_dgp.md`)

- **Auditor:** `auditor-r9` (Round 9 Periodic Internal Auditor — strictly read-only on `oci/`, `benchmarks/`, `tests/`)
- **Audit Date:** 2026-12-25
- **Audited Artifacts (M1b Snapshot):**
  - `benchmarks/swarm_bench_v1/adversarial_healthcare_r9_dgps.py` — SHA-256 `7782868629c2d66f92c0e7439049b27828314f4440aa6b80e4eda12c609e2522`
  - `benchmarks/swarm_bench_v1/anti_cheating.py` — SHA-256 `5f27d88383ce0a492b59cbe757f968a6a1b59041aea4d6f938b8f6de209fe299`
  - `scripts/swarm/run_sealed_eval.py` — SHA-256 `8c3b0b71ccaac6f3392b210cccd020810168a29ad5cea491cbf011c86697d463`
  - `compute_r9_dev_manifest()["manifest_sha256"]` — `6427c55f2d56e42e28cfc98d2992187dcdf91b93db77ebf8e5d9825eb38b280b` (`24` laws × `4` draws = `96` studies)
  - `compute_r9_sealed_eval_manifest()["manifest_sha256"]` — `a3c72f257a42e21451c6d4c7457a4d376833121224d066e8acf78dc29ef8a664` (`24` laws × `8` draws = `192` studies)
  - `tests/test_adversarial_healthcare_r9_dgps.py`
  - `docs/swarm/round9/{theory_notes_r9.md, protocol_r9.md, dgp_manifest_r9.md, honesty_r9.md}`
- **Audit Mode & Secrecy Compliance:** Strictly read-only, **ZERO estimator fits** on `adv_r9_dev`, `adv_r9_sealed`, or any retired sealed suite (`R1..R8`, `Power`). `adv_r9_sealed_runs: 0`. All sealed results below are aggregate diagnostics only (strict Sealed-Split Secrecy Firewall).

---

## 1. Overall Verdict: **PASS (`[APPROVED: M1b_INTERNAL_AUDIT]` — `0` Open P0/P1 Findings)**

All blocking and major findings from Milestone 1 Internal Audit (`M1-A1`–`M1-A6`), Honesty Guard (`M1-H1`–`M1-H5`), and External Astra Audit #1 (`P0-01`–`P0-12`, `P1-01`–`P1-12`, `P2-01`–`P2-06`) have been independently verified closed across the M1b protocol, mathematical design, generator, tests, anti-cheating perimeter, and fail-closed sealed runner.

`auditor-r9` clears Milestone 1b. Final `[APPROVED: R9_DEV_UNLOCK]` awaits concurrent clearance from `honesty-r9` and external Astra Audit #1b (`astra-bridge-r9`), plus a clean tracked M1b git commit (`P2-06`).

---

## 2. Independent M1b Verification Matrix (All 48 Laws, 27 Tokenizers, 0 Estimator Fits)

| Audit Dimension | Finding IDs Verified | Result | Independent Live Evidence |
|---|---|---|---|
| **Independent $N=250{,}000$ MC Oracle Audit** | Core oracle exactness (`48` laws: `24` dev + `24` sealed) | **PASS** | **`0` issues**: `max \|mc_ate - ref.ate\| / scale = 0.00436`, `max scale_rel_err = 0.00295`, `max manski_err / scale = 0.00381` |
| **Pytest Suite Execution** | `tests/test_adversarial_healthcare_r9_dgps.py` | **PASS** | **`126 passed in 353.68s`** (`0` failed, `0` skipped) |
| **Retired Suite Immutability** | All `9` retired generators (`R1..R8`, `Power`) | **PASS** | **`0` mismatches** (`9/9` SHA-256 bit-exact) |
| **Anti-Cheating AST & Fail-Closed Runner** | `P0-12`, `P1-12`, `M1-H5` | **PASS** | `oci/swarm_pipeline` AST: `0` violations; **`24/24`** sealed law IDs blocked (lowercase & uppercase); **`9/9`** sensitive metadata keys & private attrs blocked; `run_sealed_eval.run_laws_shard` rejects `adv_r1_sealed`, `adv_r5_sealed`, `adv_r8_sealed` (even with `allow_retired_regression_only=True`), and locked `adv_r9_sealed` |
| **Secrecy Firewall (All 4 R9 Docs)** | `P0-06`, `#739`, `#741` | **PASS** | **`0` sealed-token leaks** across `dgp_manifest_r9.md`, `honesty_r9.md`, `protocol_r9.md`, and `theory_notes_r9.md` |
| **All-Local-Tokenizer Parity (27 Unique)** | `P0-03`, `P0-05` | **PASS** | **`27` unique local tokenizers** independently discovered & loaded (explicitly including `Inkling-2-Mini` `7f332727f9a3` & `Nemotron-3.5-Super-VL` `d0432ad8b1c2`): **`0`** isolated-slot, **`0`** per-word-vector, **`0`** full `filler+concept` (both orders), and **`0`** 3-state `c5` (`missing_placeholder`) mismatches; `f5_rmst_*` sentence counts `[2]` exclusively & note days `[-50, -3]` |
| **In-Split `TinyOncBERT` Semantic Transfer** | `M1-A1`, `P0-06` | **PASS** | Frozen `TinyOncBERT` linear probe `CTX -> Q`: **`min_all_auroc = 1.0000`** AND **`min_local_only_auroc = 1.0000`** across all `6/6` dev concepts and all `6/6` sealed concepts (zero polarity inversion; `0` dev/sealed assertion overlap; `0` R5..R8 overlap) |
| **Numeric Notes Anti-Shortcut** | `P0-04`, `M1-A2`, `M1-H4` | **PASS** | Surface `prop R^2 = 0.0168 (dev) / -0.0192 (sealed)`; width-preserving digit-blind `prop R^2 = 0.0210 / -0.0296`; **max across all 27 tokenizers** token-count `prop R^2 = 0.0058 / -0.0138`; BoW `Tfidf+Ridge` `ite R^2 = -0.0494 / +0.0469` (and `prop R^2` collapsed from `0.659/0.654` to `0.219/0.128` via continuous decimal SI numbers + 50/50 unit conversions + disjoint `ctx`/`q` templates) |
| **Small `X_manual` Anti-Shortcut** | `P0-01`, `M1-A6`, `M1-H3` | **PASS** | Measurement-free `min(\|x\|)` top-$k$ detector dropped from `216/216` (`100%`) to **`5/38` (`13.2%`, chance)** across all non-tiny census laws |
| **Encounter Anti-Shortcut & Codebook Separation** | `P0-02`, `P0-06`, `M1-A3`, `M1-H1` | **PASS** | `dev` vs `sealed` codebook overlap: **`0` ICD, `0` CPT**; `f3` setting-only rare AUROC `0.391 / 0.522`; `f3` setting-only pair AUROC `0.492 / 0.464`; `f3` procedure-chronology-only pair accuracy **`0.507 / 0.510`** (50/50 chance vs `100%` in v1); `f5_rmst` setting-only $k$ AUROC **`0.536 / 0.514`** (chance vs `100%` in v1) |
| **Sharp-Bound Treatment-Swap Symmetry** | `P0-07` | **PASS** | Recomputed `[L', U']` vs `[-U, -L]` across all `4/4` structural walls: **`sharp_swap_err = 0.0`** on all `4/4`, `manski_swap_err <= 1.11e-16` |
| **F5 Traps, 5-Fold Wall Power, & Negative Controls** | `P0-10`, `P0-11`, `P1-05`, `P1-06`, `M1-A4`, `M1-A5` | **PASS** | `f5_ess_collapse`: `max(min_arm_raw_ess) = 8.56 (dev) / 9.87 (sealed)`, `max(min_arm_l1o_ess) = 7.82 / 8.91` (`100%` `< 12`); `f5_dense_p_gt_n`: `min_zA = 2.33 / 2.57`, `min_zY = 7.00 / 7.04` vs `f5_negctrl_highdim_rct` `zA in [-0.73, +0.83]`, `min_zY >= 7.81`; `f5_multiwin_positivity`: **`min_5fold_tr_wall_count = 251 (dev) / 242 (sealed)`** (`100%` of 60 training complements clear `k_min`); `f5_negctrl_sparse_rmst`: `min G(H) = 0.115`, `min_arm_horizon_survivors = 83 / 105`; `f5_negctrl_supported_overlap`: `min_true_arm_ess = 169.3 / 181.9`; `structurally_identified` cleanly decoupled from `ate_feasible` |
| **Wide Geometry, Metadata, & F4 Zero-Marginal Null** | `P1-08`, `P1-09`, `P2-02`, `P2-03` | **PASS** | `10/10` wide laws have `d % block == 0`, `reference_ate_mc_se` populated, misleading `manski_ate_bounds` alias removed, and `unstratified_manski_ate_bound` populated on all bounded wide laws (incl. `f6_wide_rmst`); `f4_ric_note_lab_null_bin` exact marginal correlations with `prop` are **`[0.0, 0.0, 0.0, 0.0]`** in both splits |
| **Theory & Protocol Alignment** | `P0-08..P0-11`, `P1-01..P1-12`, `P2-01`, `P2-06` | **PASS** | `theory_notes_r9.md` & `protocol_r9.md` (`#740`, `#742`, `#746`) resolve unprojected Imbens–Manski CIs, per-outer-fold partitions, non-circular positivity scan, DR-BLP under heterogeneous $e(X)$, dual raw/ridge-whitened Gate I2 (`(p_treat<0.01 & AUROC>=0.62) | p_treat<0.002`), all 12 pinned scoring rules, and 24-law count alignment |

---

## 3. Non-Blocking Minor Notes (`P2` / Tracked for M2)

1. **`dev:f5_rmst_followup_wall` sharp interval sign:** `[-42.90, +26.04]` straddles `0` (while the other 3 structural walls strictly exclude `0`). Harmless under M1b `protocol_r9.md`, which directly tests endpoint accuracy `|L - L*| + |U - U*| <= 0.35 * Manski_width` rather than sign exclusion.
2. **Clean M1b lock commit (`P2-06`):** Once `honesty-r9` and `astra-bridge-r9` clear M1b, commit all M1b benchmark, test, anti-cheating, runner, and protocol files cleanly on `swarm/bounds-and-hillclimb` before worktrees `r9-impl-a` / `r9-impl-b` pull `adv_r9_dev`.
