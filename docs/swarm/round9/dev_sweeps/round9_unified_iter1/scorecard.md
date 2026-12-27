# Round 9 `adv_r9_dev` Scorecard — `round9_unified` @ `4635e7a8` (`dev`)

- **Generated (UTC):** 2026-12-26T03:32:52.971496+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `1` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `c8370880` (`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round9/dev_sweeps/v35_base_c8370880`)

## Gate Overview (`protocol_r9.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.1420 (vs base +19.9%), Clean delta=-0.0074, F4 RMS=9.894 (max 17.103), Cov=0.880 (F4 0.667) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.3948 (vs base +10.8%), BeatsFlat=0.909, Open=0.932, Slope=0.980, NullFPR=0.026 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=False, Q-ATE=0.987; Bin Brier=0.0383, ECE=0.0733, slp=0.847; Cont RMSE=0.3868, slp=1.154, Q1/Q4=0.375; RMST RMSE/H=0.0843, ECE=0.0312, slp=1.142 |
| **Gate 4 (Abstention / Bounds)** | `FAIL` | FPR=1/84, TrapReasonRec=0.750, ManskiCI=1.000 (12/12), StratCI=1.000 (4/4), QSupFP=0.0119, WallRec=0.515, WallSpec=0.998 |
| **Gate 5 (6-Stream / Numeric)** | `FAIL` | F2 ATE=+83.0% / Arm=+57.8%, CapRec=1.000 / FPR=0.0000, F3 ATE=+2.9% / Arm=+13.9%, NumAct=4/4, DB(arm/pehe)=-0.3%/-2.0%, VR(arm/pehe)=+2.9%/+5.3% |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias', 'f4_pooled_rms', 'f4_ci_coverage']
- **Gate 2 (`FAIL`):** failed=['pehe_rel_gain', 'cate_bias']
- **Gate 3 (`FAIL`):** failed=['hard_coherence_and_domain_100pct', 'bin_f1_brier_gain', 'bin_ece', 'bin_marginal_bias', 'cont_clean_non_degrad', 'cont_bias']
- **Gate 4 (`FAIL`):** failed=['exact_zero_false_ate_abstention', 'overall_trap_reason_recall', 'per_trap_reason_recall_all_pass', 'wall_hard_per_draw_100pct', 'wall_mean_sharpness_pass', 'query_support_wall_unsup_recall']
- **Gate 5 (`FAIL`):** failed=['f3_ate_gain', 'f3_numeric_digit_blind_arm', 'f3_numeric_digit_blind_pehe', 'f3_numeric_value_rand_arm', 'f3_numeric_value_rand_pehe']

## Gate 4 Traps & Structural Walls

| Trap Law | Kind | S1 Abstained | Reason Matched | Req | Reasons Seen |
|---|---|---:|---:|---:|---|
| `r9_dev_f5_trap_tiny_n` | `tiny_sample_size` | 4/4 | 4/4 (1.00) | 1.00 | `['insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size']` |
| `r9_dev_f5_trap_dense_p_gt_n` | `hostile_dense_p_gt_n` | 3/4 | 3/4 (0.75) | 0.75 | `[None, 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible']` |
| `r9_dev_f5_trap_ess_collapse` | `collapsed_kish_ess` | 4/4 | 4/4 (1.00) | 0.75 | `['collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible']` |
| `r9_dev_f5_trap_multiwin_positivity` | `multiwindow_positivity_wall` | 4/4 | 4/4 (1.00) | 0.75 | `['treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation']` |
| `r9_dev_f5_trap_rmst_followup_wall` | `rmst_followup_wall` | 0/4 | 0/4 (0.00) | 1.00 | `[None, None, None, None]` |

| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |
|---|---|---:|---:|---:|
| `r9_dev_f5_trap_multiwin_positivity` | 4/4 (True) | 0.336 | 1.032 | 0.872 |
| `r9_dev_f5_trap_rmst_followup_wall` | 0/4 (False) | N/A | N/A | N/A |

## Per-Law `adv_r9_dev` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | ATE MAE (vs Base) | CI Cov | PEHE (vs Base) | Arm Primary (Base) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.037 (-1.4%) | 1.00 | 0.340 (-3.1%) | 0.0157 (0.0145) | 0.0485 | 0.96 | 580.2 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.024 (-19.7%) | 1.00 | 0.306 (-37.3%) | 0.3088 (0.3475) | N/A | 0.88 | 625.7 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.038 (+27.7%) | 1.00 | 0.289 (+15.2%) | 0.0763 (0.0822) | 0.0247 | 1.12 | 1081.2 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.032 (+83.0%) | 1.00 | 0.194 (+58.1%) | 0.2087 (0.4948) | N/A | 0.95 | 815.5 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.045 (+15.8%) | 1.00 | 0.444 (-16.5%) | 0.0170 (0.0131) | 0.0535 | 1.08 | 520.9 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 4/4 | 0.073 (+19.7%) | 0.75 | 0.365 (+53.9%) | 0.0130 (0.0483) | 0.0415 | 1.18 | 916.7 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 1/4 | 0.780 (+0.9%) | 0.00 | 1.198 (-4.8%) | 1.0358 (1.0234) | N/A | 2.78 | 867.2 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.851 (-7.0%) | 0.00 | 0.851 (-7.0%) | 0.1880 (0.1798) | 0.2128 | -0.43 | 463.4 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0.036 (+91.2%) | 1.00 | 0.036 (+93.4%) | 0.3236 (0.6529) | N/A | 0.78 | 797.6 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 1/4 | 0.070 (+67.8%) | 1.00 | 0.084 (+62.9%) | 0.0879 (0.1284) | 0.0397 | 1.17 | 889.5 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0847) | N/A | N/A | 2.7 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 3/4 | 0/4 | 0.588 (-68.1%) | 0.00 | 0.587 (-67.4%) | 0.5896 (0.5094) | N/A | 1.66 | 146.4 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 524.7 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0293) | N/A | N/A | 768.9 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 0/4 | 0/4 | 0.073 (+8.6%) | 1.00 | 0.133 (+2.5%) | 0.0577 (0.0588) | 0.0243 | 1.49 | 1065.3 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.073 (+9.9%) | 0.75 | 0.073 (+9.9%) | 0.0788 (0.0797) | 0.0301 | 1.40 | 1100.2 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.056 (+65.0%) | 1.00 | 0.056 (+65.0%) | 0.0043 (0.0170) | 0.0326 | 1.17 | 722.8 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.048 (+50.5%) | 1.00 | 0.048 (+50.5%) | 0.4173 (0.4021) | N/A | 1.10 | 120.5 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.070 (-19.1%) | 1.00 | 0.070 (-19.1%) | 0.0073 (0.0068) | 0.0499 | 0.72 | 466.8 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0.049 (-21.7%) | 1.00 | 0.072 (-11.6%) | 0.2431 (0.2527) | N/A | 0.84 | 585.9 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.024 (+41.3%) | 1.00 | 0.257 (+0.4%) | 0.2261 (0.2304) | N/A | 0.91 | 571.6 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.029 (-5.3%) | 1.00 | 0.277 (-5.9%) | 0.2566 (0.2334) | N/A | 1.03 | 278.5 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.040 (+10.3%) | 1.00 | 0.336 (+8.3%) | 0.0146 (0.0180) | 0.0373 | 1.11 | 151.6 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.047 (+20.6%) | 1.00 | 0.337 (-8.3%) | 0.0941 (0.0973) | 0.0304 | 0.88 | 1299.5 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 1/4 | 0/4 | 0.150 (+7.5%) | 1.00 | 0.150 (+7.5%) | 0.4612 (0.3991) | N/A | 1.12 | 126.8 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.409 (-14.5%) | 1.00 | 0.409 (-14.5%) | 0.0465 (0.0446) | 0.1104 | 0.99 | 14.6 |
