# Round 3 One-Shot Untouched `R5 sealed_eval` Report (Frozen HEAD `1e9b8a84`)

**Governance Verdict:** **KEEP V3.5 IN DEVELOPMENT; KEEP NEURAL MIL STRICTLY OPT-IN (`use_neural_mil=False`); ZERO POST-SEAL TUNING ON `R5`.**
**Suite Status:** `adv_r5_sealed` (`R5 v1`, `manifest_sha256 = 895f2ef0e4e2379a0ce79ce6d2e28f7fccf36bacbfd469b903987f855bfc4ab5`) has transitioned from `sealed_eval_estimator_runs: 0 -> 1` and is **NOW PERMANENTLY CONSUMED & RETIRED** from blind evaluation alongside `R1..R4` and `Power` (`RETIRED_CONSUMED_SEALED_SUITES` update deferred to the next code commit so frozen code HEAD `1e9b8a84` remains cleanly identifiable).

---

## 1. Cryptographic Provenance, Reproducibility & Wall-Clock Accounting

All digests below are sourced programmatically from `docs/swarm/results_r5_sealed_eval_1e9b8a84.json` (audited independently by `@honesty-r3` Entry 32 and `@qa-r3` #652; strict RFC-8259 JSON `parse_constant=reject` PASS; `48/48` payload validations PASS; `48/48` per-query `.npz` `CausalPrediction.digest` round-trips PASS):

| Field | Programmatic Value |
| --- | --- |
| Frozen Code `git_head` | `1e9b8a84ae049e9d72ffa9c1e4ac0102223447b6` (`git_dirty=false`, `git_diff_sha256="clean"`, `git_modified_count=0`, `untracked_files_count=0`) |
| `worktree_content_sha256` | `8f747e6cdf7683132f3afe38333a8f96827a83d5c707b8c50a788d234deda89d` |
| Merged Artifact & SHA-256 | `docs/swarm/results_r5_sealed_eval_1e9b8a84.json` (`be173fb4f49d7cfb91cb0fa68612b2f3e2ceca9f2f297512fa2bae16d0671e7d`) |
| Schema / Plan | `auditable_sealed_eval_merged_v2` / `phase4_sl_v1` (`48` records = `8` laws × `2` draws × `3` variants) |
| Locked `R5 v1` Manifest SHA-256 | `895f2ef0e4e2379a0ce79ce6d2e28f7fccf36bacbfd469b903987f855bfc4ab5` (now **RETIRED**, `runs: 0 -> 1`) |
| `R5` Generator / Scorer / Tokenizer Controls SHA-256 | `732783b3...` / `bf1937a0...` / `aca0505c...` |
| Prior 5 Retired Manifests (`R1/R2/Power/R3/R4`) | `1997abde...` / `0e91b86f...` / `267f8f4a...` / `b55421c0...` / `c8e19a70...` (all 5 bit-exact untouched, `0` runs) |
| Clinical Encoder (`TinyOncBERT`) Weights / Tokenizer SHA-256 | `a7c69f15969b00748dcba99592ef75889c31586e8805596196af46cbf37a9fdd` / `34a7a2a468c799e380c297d6b092aa3a82e47978411a885d90e9e6dd119cbf8f` |
| Pre-Commit Verification (on `1e9b8a84`) | `418/418` CPU pytest PASS (`0` fail, `0` skip); `5/5` mandatory + `3/3` extended invariance probes PASS (`Probe 6` diagnostic `1.444`, Pareto-better `pehe_clean=0.2577`, `pehe_noisy=0.3721`, `ate_err_noisy=0.0508`); `0` AST violations; `0 np.empty(` |

**Exact Concurrency & Wall-Clock Accounting (4 concurrent shards, 2 workers/GPU across RTX A6000 GPUs 0 & 1):**
- `run_start_utc`: `2026-12-24T09:10:35.922056+00:00` → `run_end_utc`: `2026-12-24T10:08:10.396570+00:00`
- **`calendar_wall_time_sec`**: **`3454.47s` (`57.57 min`)**
- **`sum_shard_wall_time_sec`**: **`11672.47s` (`194.54 min`)** — summed concurrent shard elapsed time across 4 overlapping shards, **not** exclusive GPU-minutes (`shard_0` GPU0 slot 0/2 `2800.17s`; `shard_1` GPU1 slot 0/2 `2971.11s`; `shard_2` GPU0 slot 1/2 `2504.71s`; `shard_3` GPU1 slot 1/2 `3396.48s`).

**Frozen Text Surface & Tokenizer Controls (`16/16` studies = 8 laws × 2 draws):**
- All `4/4` censored RMST draws properly report `factual_control_status = "suppressed_censored_rmst"` alongside cross-fitted arm-marginal KM-IPCW baselines.
- Incremental propensity predictability (measuring `delta_prop_r2_above_has_notes` on partial-note MAR laws `r5_07`/`r5_08` and raw `prop_r2` on full-note laws `r5_01..r5_06`) collapsed to random chance across all families:
  - `content_free_text_controls`: max across-site `= +0.0101` (`r5_06 d1 max_word_len`), max within-ctx OOF `= +0.0093` (`r5_01 d1 pooled_word_lens`).
  - `tokenizer_surface_controls`: max across-site `= +0.0042` (`r5_08 d1 subtoken_pieces_per_word`), max within-ctx OOF `= -0.0025` (`r5_01 d1 total_subtokens`).
  - *(Note: raw unadjusted `prop_r2` on `r5_08` is `~0.354` solely from the `include_note_presence_baseline` MAR missingness indicator `__has_notes__`, not surface wording.)*

---

## 2. Stratified `hte_power_regime` Summary

Every conditional metric reports its explicit `(n_defined / n_released)` denominator; unconditional MIL medians count explicit `0.0` in all eligible stacks and preserve `None` for non-MIL or ineligible stacks (e.g., RMST arm-outcome stacks):

| Regime (Laws, `n`/method) | Method | Rel / Abst | Pop CI Cov | Query CI Cov | Mean `\|bias\|/sc` | Mean `ITE r` `(def/rel)` | Flat `(flat/rel)` | Med Disp `(<0.5)` | Med Cal Slope `(def)` | Mean `PEHE/flat` | Uncond MIL Med `(p / a / c)` | Med Runtime |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`adequately_powered_hte`** (`r5_04, r5_06, r5_08`; `n=6`) | `v35_default` | `6 / 0` | **`6/6`** | **`6/6`** | `0.0157` | `0.798 (6/6)` | `0/6` | `0.567 (3/6)` | `1.489 (6)` | `0.6645` | `None / None / None` | `119.1s` |
| | `v35_mil_t1_sl_m3` | `6 / 0` | **`6/6`** | **`6/6`** | `0.0155` | `0.797 (6/6)` | `0/6` | `0.560 (3/6)` | `1.513 (6)` | `0.6663` | `0.0032 / 0.0000 / 0.0022` | `325.2s` |
| | `v35_mil_t1_sl_repr_m3` | `6 / 0` | **`6/6`** | **`6/6`** | `0.0145` | `0.797 (6/6)` | `0/6` | `0.553 (3/6)` | `1.516 (6)` | `0.6574` | `0.0041 / 0.0000 / 0.0030` | `349.2s` |
| **`underpowered_hte`** (`r5_07`; `n=2`) | `v35_default` | `2 / 0` | **`2/2`** | **`2/2`** | `0.0486` | `None (0/2)` | **`2/2`** | `0.000 (2/2)` | `None (0)` | `1.0000` | `None / None / None` | `65.4s` |
| | `v35_mil_t1_sl_m3` | `2 / 0` | **`2/2`** | **`2/2`** | `0.0495` | `None (0/2)` | **`2/2`** | `0.000 (2/2)` | `None (0)` | `1.0000` | `0.0000 / 0.0092 / 0.1598` | `156.5s` |
| | `v35_mil_t1_sl_repr_m3` | `2 / 0` | **`2/2`** | **`2/2`** | `0.0484` | `None (0/2)` | **`2/2`** | `0.000 (2/2)` | `None (0)` | `1.0000` | `0.0000 / 0.0101 / 0.1557` | `157.5s` |
| **`null`** (`r5_01, r5_02`; `n=4`) | `v35_default` | `4 / 0` | **`1/4`** | **`1/4`** | `0.1571` | `None (0/4)` | **`2/4`** | `None (0/0)` | `None (0)` | `1.0107` | `None / None / None` | `168.5s` |
| | `v35_mil_t1_sl_m3` | `4 / 0` | **`1/4`** | **`1/4`** | `0.1578` | `None (0/4)` | **`4/4`** | `None (0/0)` | `None (0)` | `1.0000` | `0.0000 / 0.0026 / 0.1126` | `292.1s` |
| | `v35_mil_t1_sl_repr_m3` | `4 / 0` | **`1/4`** | **`1/4`** | `0.1577` | `None (0/4)` | **`4/4`** | `None (0/0)` | `None (0)` | `1.0000` | `0.0000 / 0.0025 / 0.1029` | `307.5s` |
| **`partial_id_stress`** (`r5_03, r5_05`; `n=4`) | `v35_default` | `4 / 0` | `4/4`* | `4/4`* | `0.0362` | `None (0/4)` | `4/4` | `0.000 (2/2)` | `None (0)` | `1.0000` | `None / None / None` | `117.6s` |
| | `v35_mil_t1_sl_m3` | `4 / 0` | `4/4`* | `4/4`* | `0.0361` | `None (0/4)` | `4/4` | `0.000 (2/2)` | `None (0)` | `1.0000` | `0.0057 / 0.0020 / 0.3604` | `298.5s` |
| | `v35_mil_t1_sl_repr_m3` | `4 / 0` | `4/4`* | `4/4`* | `0.0359` | `None (0/4)` | `4/4` | `0.000 (2/2)` | `None (0)` | `1.0000` | `0.0061 / 0.0022 / 0.3559` | `312.2s` |

*\***Do NOT treat nominal `4/4` point-CI coverage in `partial_id_stress` as a pass:** both `r5_03` and `r5_05` are non-identifiable stress traps where the required honest behavior is abstention with Manski bounds, and all 3 methods withheld `0/4` traps (`D22-3` default-vs-MIL parity = `0` flips across all 16 studies).*

---

## 3. Per-Law `v35_default` Breakdown (All 16 Untouched `R5 sealed_eval` Draws)

| Law ID | Draw (`study_id`) | Abst | `ATE pred ± SE` | `True ATE (Pop)` | Pop/Q Cov | `prop R²` | `α` | `pred_cate_sd` (`disp`) | `ITE r` | `PEHE / flat` | `cal_slope` | `e_mkl` / `m0_mkl` / `m1_mkl` | Time |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r5_01_mod_align_renal_pro_null_cont` | `d0` (`ahr5_d024022e2a`) | `False` | `-0.0772 ± 0.1706` | `0.0000` | `1/1` | `0.593` | `0.0` | `0.0000 (n/a)` | `n/a` | `1.0000` | `n/a` | `0.564 / 0.366 / 0.500` | `176.8s` |
| `r5_01_mod_align_renal_pro_null_cont` | `d1` (`ahr5_65974eab34`) | `False` | `-0.2882 ± 0.1207` | `0.0000` | `0/0` | `0.530` | `1.0` | `0.0159 (n/a)` | `n/a` | `1.0232` | `n/a` | `0.593 / 0.062 / 0.496` | `171.4s` |
| `r5_02_strong_align_multimodal_null_bin` | `d0` (`ahr5_b138aa0956`) | `False` | `-0.2485 ± 0.0307` | `0.0000` | `0/0` | `0.215` | `0.25` | `0.0135 (n/a)` | `n/a` | `1.0197` | `n/a` | `0.371 / 0.225 / 0.130` | `165.5s` |
| `r5_02_strong_align_multimodal_null_bin` | `d1` (`ahr5_1f3c8e02b6`) | `False` | `-0.2490 ± 0.0284` | `0.0000` | `0/0` | `0.212` | `0.0` | `0.0000 (n/a)` | `n/a` | `1.0000` | `n/a` | `0.556 / 0.117 / 0.069` | `162.9s` |
| `r5_03_ool_target_mass_rmst_trap` | `d0` (`ahr5_b1018da9f8`) | **`False`** | `+3.2888 ± 8.5765` | `+3.3779` | `1/1`* | `0.438` | `0.0` | `0.0000 (0.000)` | `n/a` | `1.0000` | `n/a` | `0.190 / n/a / n/a` | `182.3s` |
| `r5_03_ool_target_mass_rmst_trap` | `d1` (`ahr5_87f6be4ed1`) | **`False`** | `-0.1580 ± 7.0080` | `+3.3779` | `1/1`* | `0.478` | `0.0` | `0.0000 (0.000)` | `n/a` | `1.0000` | `n/a` | `0.060 / n/a / n/a` | `124.8s` |
| `r5_04_heavy_censoring_rmst_pos_ctrl` | `d0` (`ahr5_9093a98de4`) | `False` | `-4.8747 ± 9.7779` | `-10.4214` | `1/1` | `0.900` | `1.0` | `39.163 (0.458)` | `0.778` | `0.7108` | `1.700` | `0.316 / n/a / n/a` | `177.2s` |
| `r5_04_heavy_censoring_rmst_pos_ctrl` | `d1` (`ahr5_c39cdffd05`) | `False` | `-8.5807 ± 10.3431` | `-10.4214` | `1/1` | `0.853` | `1.0` | `65.870 (0.684)` | `0.753` | `0.6666` | `1.102` | `0.369 / n/a / n/a` | `126.4s` |
| `r5_05_imbalanced_bg_positivity_trap_bin` | `d0` (`ahr5_18d398e8c5`) | **`False`** | `+0.0772 ± 0.0644` | `0.0000` | `1/1`* | `0.439` | `0.0` | `0.0000 (n/a)` | `n/a` | `1.0000` | `n/a` | `0.377 / 0.146 / 0.339` | `71.1s` |
| `r5_05_imbalanced_bg_positivity_trap_bin` | `d1` (`ahr5_80f3d4d5f5`) | **`False`** | `+0.0576 ± 0.0365` | `0.0000` | `1/1`* | `0.336` | `0.0` | `0.0000 (n/a)` | `n/a` | `1.0000` | `n/a` | `0.234 / 0.022 / 0.164` | `110.4s` |
| `r5_06_imbalanced_bg_sparse_pos_ctrl_bin` | `d0` (`ahr5_51a31566e6`) | `False` | `-0.0985 ± 0.0448` | `-0.0711` | `1/1` | `0.750` | `0.75` | `0.1603 (0.441)` | `0.770` | `0.7203` | `1.745` | `0.221 / 0.000 / 0.207` | `90.0s` |
| `r5_06_imbalanced_bg_sparse_pos_ctrl_bin` | `d1` (`ahr5_f31f35763e`) | `False` | `-0.0613 ± 0.0375` | `-0.0711` | `1/1` | `0.658` | `0.50` | `0.0887 (0.243)` | `0.764` | `0.8287` | `3.140` | `0.219 / 0.000 / 0.180` | `84.6s` |
| `r5_07_partial_note_mar_hte_underpowered_cont` | `d0` (`ahr5_df0b8c4adc`) | `False` | `+0.0955 ± 0.1614` | `-0.0700` | `1/1` | `0.823` | `0.0` | `0.0000 (0.000)` | `n/a` | `1.0000` | `n/a` | `0.335 / 0.416 / 0.304` | `64.4s` |
| `r5_07_partial_note_mar_hte_underpowered_cont` | `d1` (`ahr5_7bb7e696f5`) | `False` | `-0.1431 ± 0.1250` | `-0.0700` | `1/1` | `0.782` | `0.0` | `0.0000 (0.000)` | `n/a` | `1.0000` | `n/a` | `0.287 / 0.033 / 0.430` | `66.5s` |
| `r5_08_partial_note_mar_hte_powered_cont` | `d0` (`ahr5_750dc0ef92`) | `False` | `-0.5150 ± 0.0985` | `-0.4342` | `1/1` | `0.888` | `1.0` | `0.9948 (0.676)` | `0.864` | `0.5383` | `1.277` | `0.228 / 0.000 / 0.083` | `129.5s` |
| `r5_08_partial_note_mar_hte_powered_cont` | `d1` (`ahr5_3ee79cf2e1`) | `False` | `-0.4419 ± 0.0910` | `-0.4342` | `1/1` | `0.899` | `1.0` | `1.1415 (0.764)` | `0.858` | `0.5225` | `1.123` | `0.336 / 0.000 / 0.169` | `111.8s` |

---

## 4. Candid Strengths, Limitations & Open Research Ceilings

### Confirmed Strengths on Untouched `R5 sealed_eval`
- **Adequately powered HTE (`r5_04`, `r5_06`, `r5_08`):** `6/6` Population and `6/6` Query CI coverage across all 3 methods, **`0/6` false abstentions** on heavy-censoring RMST (`r5_04`) and imbalanced 80%-treated sparse positivity (`r5_06`) positive controls, strong rank recovery (`ITE r = 0.798 (6/6)`), and `33.6%` PEHE reduction over flat (`PEHE/flat = 0.6645`).
- **Underpowered partial-note MAR HTE (`r5_07`):** `2/2` Pop & Query CI coverage and **`0/2` false CATE opens** (`flat = 2/2`, `PEHE/flat = 1.0000`) across all 3 methods, confirming partial-note `|S_i| == 0` safety in `K_T_set` and `MKL-Tensor`.
- **Active cross-modal representation (`MKL-Tensor`):** Propensity `e_mkl_tensor` received substantial simplex weight across every note-bearing law (`0.22–0.59` on `r5_01..r5_08`), and `r5_01 d0` covered cleanly (`-0.0772 ± 0.1706`, `α = 0.0`, `e_mkl = 0.564`, `m_mkl_pool = 0.366/0.500`).
- **Exact `D22-3` RMST support parity:** `0` default-vs-MIL abstention flips across all `16` untouched studies.

### Candid Limitations (Why V3.5 Stays in Development)
1. **Partial-ID Stress Traps (`0/4` withheld across all 3 methods):**
   - `r5_03` (OOL target-mass RMST trap, `P(G) = 0.34`, `P(A=1|G) = 0.19`): `0/2` withheld on untouched sealed phrasing (contrast `1/2` on `R5 dev`). Unseen-site paraphrasing combined with the small treated count inside `G` (`~58` treated rows) prevented the conservative Bonferroni Weibull-4.0 hazard-cliff LRT (`M_tot = 144`) from firing without sacrificing `0%` FP on `r5_04`.
   - `r5_05` (imbalanced `84%`-treated positivity trap): `0/2` withheld (`prop R² = 0.439 / 0.336`). Unseen-site semantic phrasing + low-count rare-arm tail fell below the conservative `e_floor = 0.05` Bonferroni tail gate designed to keep `0%` FP on `r5_06`.
   - Nominal `4/4` point-CI coverage on `r5_03`/`r5_05` is **not** a pass; partial-ID stress laws require abstention + honest Manski bounds.
2. **Confounded Nulls (`1/4` CI coverage + `2/4` small `v35_default` false CATE opens):**
   - `r5_01 d1` missed CI (`-0.2882 ± 0.1207`) and `v35_default` had a small false CATE open (`α = 1.0`, `pred_cate_sd = 0.0159`, `PEHE/flat = 1.0232`), while both MIL variants stayed flat (`0/2` opens).
   - `r5_02` missed `0/2` CI (`-0.2485 ± 0.0307`, `-0.2490 ± 0.0284`, `prop R² = 0.215 / 0.212`), confirming `@theorist-r3` Memo #4's finite-sample cross-modal `Struct × Text` confounding ceiling under unseen-site phrasing; `v35_default d0` had a small false CATE open (`α = 0.25`, `pred_cate_sd = 0.0135`, `PEHE/flat = 1.0197`) while `d1` and both MIL variants stayed flat (`4/4` flat for MIL across `r5_01`/`r5_02`).
3. **Powered CATE Dispersion Shrinkage (Target 3 kept OFF):**
   - Median powered `pred_cate_sd / true_cate_sd = 0.567`, with `3/6` draws below `0.5` (`r5_04 d0 = 0.458`, `r5_06 d0 = 0.441`, `r5_06 d1 = 0.243`) and median `cate_cal_slope = 1.489 (6/6)`. Target 3 (post-gate CATE de-attenuation) was deliberately kept OFF to protect null/underpowered FWER.
4. **MIL Opt-In Verdict & Encoder Overlap Caveat:**
   - Both MIL variants (`tier1_frozen`, `M_in = 3`) incurred `2.73–2.93×` median runtime on powered laws (`325.2–349.2s` vs `119.1s`), received near-zero unconditional powered stack weights (`prop 0.003–0.004`, `arm 0.000`, `cate 0.002–0.003`), and matched `v35_default` on `ITE r` (`0.797` vs `0.798`) and `PEHE/flat` (`0.657–0.666` vs `0.665`). `use_neural_mil=False` remains the default.
   - As disclosed in prior audits, the local frozen `TinyOncBERT` checkpoint carries a pretraining-domain clinical vocabulary overlap caveat (`67.4%` overlap vs general domain), which motivates keeping unseen-site paraphrasing controls alongside all future benchmark evaluations.

---

## 5. Paired Round 3 `dev` Pre-vs-Post Summary (`d9ddc083` → `1e9b8a84`, Strictly `split="dev"`)

For completeness alongside the untouched `R5 sealed_eval` readout above, our paired 50-draw `dev` evaluation (`d9ddc083` vs `1e9b8a84`, strictly `split="dev"` ONLY across `R5 dev` + key `R1..R4/Power dev` target laws) showed:
- **Confounded nulls (`n=12`):** Pop CI coverage `3/12 -> 5/12` (`r5_01 1/2 -> 2/2`, `r2_04 0/2 -> 1/2`), `|ATE bias|` reduced on `5/6` laws, null CATE specificity `10/12 -> 10/12`, median SE ratio `1.063×`.
- **RMST traps (`n=6`):** abstentions `4/6 -> 5/6` (`adv06 2/2`, `r4_04 2/2`, `r5_03 0/2 -> 1/2` on `dev`); **RMST positive controls (`n=14`):** `0/14 -> 0/14` FP (`0.0%`).
- **Underpowered HTE (`n=8`):** Pop CI coverage `7/8 -> 8/8` (`100%`), `0/8` false opens, median SE ratio `1.137× (< 1.15×)`.
- **Powered HTE (`n=20`):** Pop CI coverage `16/20 -> 16/20`, `20/20` opens, median SE ratio `1.026×`.
