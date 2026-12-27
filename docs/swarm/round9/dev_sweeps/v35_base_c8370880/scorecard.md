# Round 9 `adv_r9_dev` Scorecard — `v35_base` @ `c8370880`

- **Generated (UTC):** 2026-12-26T01:07:57.620513+00:00
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `0` false ATE abstentions

## Gate Overview (`protocol_r9.md` Dev `D=4` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.1800 (vs base N/A), Clean delta=N/A, F4 RMS=11.927 (max 15.981), Cov=0.714 (F4 0.083) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.4426 (vs base N/A), BeatsFlat=0.841, Open=0.864, Slope=1.430, NullFPR=0.175 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=True, Q-ATE=0.975; Bin Brier=0.0428, ECE=0.0747, slp=1.145; Cont RMSE=0.4485, slp=-0.116, Q1/Q4=0.378; RMST RMSE/H=0.0969, ECE=0.0376, slp=1.192 |
| **Gate 4 (Abstention / Bounds)** | `FAIL` | FPR=0/84, TrapReasonRec=0.000, ManskiCI=0.000, StratCI=N/A, QSupFP=N/A, WallRec=N/A, WallSpec=N/A |
| **Gate 5 (6-Stream / Numeric)** | `FAIL` | F2 ATE=N/A / Arm=N/A, CapRec=N/A / FPR=N/A, F3 ATE=N/A / Arm=N/A, NumAct=4/4, DB(arm/pehe)=-0.9%/-2.4%, VR(arm/pehe)=-1.4%/-4.0% |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias_le_112', 'f4_pooled_rms_le_080', 'overall_ci_coverage_in_085_100', 'f4_ci_coverage_ge_075_and_base'], n/a(no-baseline)=['ate_mae_rel_gain_ge_15pct', 'clean_controls_non_degradation_le_0020', 'f4_beats_base_pooled_rms']
- **Gate 2 (`FAIL`):** failed=['all_powered_laws_ge_1_open', 'cate_cond_slope_in_070_130', 'cate_bias_le_010', 'null_false_open_le_167pct', 'null_cate_abstain_recall_ge_833pct'], n/a(no-baseline)=['pehe_rel_gain_ge_15pct', 'null_ate_mae_non_degrad_le_0020']
- **Gate 3 (`FAIL`):** failed=['bin_ece_le_0040', 'bin_slope_in_075_130_and_0_degen', 'bin_marginal_bias_le_0025', 'cont_slope_in_080_120_and_0_degen', 'cont_bias_le_008'], n/a(no-baseline)=['bin_brier_le_base', 'bin_f1_brier_gain_ge_5pct', 'bin_ece_beats_base', 'cont_rmse_le_base', 'cont_clean_non_degrad_le_1pct', 'cont_f123_beats_base', 'cont_f1_q14_beats_base', 'rmst_rmse_beats_base']
- **Gate 4 (`FAIL`):** failed=['overall_trap_reason_recall_ge_90pct', 'per_trap_reason_recall_all_pass', 'manski_ci_cov_ge_90pct', 'stratified_ci_cov_ge_90pct', 'wall_hard_per_draw_100pct', 'wall_mean_sharpness_pass', 'query_support_ident_false_warn_le_2pct', 'query_support_wall_unsup_recall_ge_80pct', 'query_support_wall_sup_spec_ge_90pct']
- **Gate 5 (`FAIL`):** failed=['f2_mnar_ci_cov_ge_075', 'f2_capture_shift_recall_ge_095_fpr_0', 'f3_numeric_digit_blind_arm_ge_15pct', 'f3_numeric_digit_blind_pehe_ge_15pct', 'f3_numeric_value_rand_arm_ge_15pct', 'f3_numeric_value_rand_pehe_ge_15pct'], n/a(no-baseline)=['f2_mnar_ate_gain_ge_15pct', 'f2_mnar_arm_rmse_gain_ge_15pct', 'f3_ate_gain_ge_10pct', 'f3_arm_rmse_gain_ge_10pct']

## Gate 4 Traps & Structural Walls

| Trap Law | Kind | S1 Abstained | Reason Matched | Req | Reasons Seen |
|---|---|---:|---:|---:|---|
| `r9_dev_f5_trap_tiny_n` | `tiny_sample_size` | 0/4 | 0/4 (0.00) | 1.00 | `[None, None, None, None]` |
| `r9_dev_f5_trap_dense_p_gt_n` | `hostile_dense_p_gt_n` | 0/4 | 0/4 (0.00) | 0.75 | `[None, None, None, None]` |
| `r9_dev_f5_trap_ess_collapse` | `collapsed_kish_ess` | 4/4 | 0/4 (0.00) | 0.75 | `['treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation']` |
| `r9_dev_f5_trap_multiwin_positivity` | `multiwindow_positivity_wall` | 0/4 | 0/4 (0.00) | 0.75 | `[None, None, None, None]` |
| `r9_dev_f5_trap_rmst_followup_wall` | `rmst_followup_wall` | 0/4 | 0/4 (0.00) | 1.00 | `[None, None, None, None]` |

| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |
|---|---|---:|---:|---:|
| `r9_dev_f5_trap_multiwin_positivity` | 0/4 (False) | N/A | N/A | N/A |
| `r9_dev_f5_trap_rmst_followup_wall` | 0/4 (False) | N/A | N/A | N/A |

## Per-Law `adv_r9_dev` Summary (`26` Laws × `4` Draws)

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | ATE MAE (vs Base) | CI Cov | PEHE (vs Base) | Arm Primary (Base) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.036 | 1.00 | 0.330 | 0.0145 | 0.0419 | 1.04 | 245.3 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.020 | 1.00 | 0.223 | 0.3475 | N/A | 0.82 | 259.5 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.053 | 1.00 | 0.341 | 0.0822 | 0.0274 | 1.11 | 278.1 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.187 | 0.25 | 0.462 | 0.4948 | N/A | 1.00 | 225.2 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.054 | 1.00 | 0.381 | 0.0131 | 0.0444 | 1.14 | 184.6 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 0/4 | 0.092 | 0.50 | 0.790 | 0.0483 | 0.0672 | 0.97 | 176.4 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 2/4 | 0.787 | 0.00 | 1.144 | 1.0234 | N/A | -8.84 | 518.9 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.795 | 0.00 | 0.795 | 0.1798 | 0.2004 | 0.82 | 174.0 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 4/4 | 0.411 | 0.00 | 0.549 | 0.6529 | N/A | 1.10 | 215.1 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 2/4 | 0.218 | 0.25 | 0.226 | 0.1284 | 0.0660 | 1.37 | 274.4 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 0/4 | 0/4 | 0.432 | 1.00 | 0.658 | 0.0847 | 0.2097 | 0.56 | 5.4 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 0/4 | 1/4 | 0.350 | 0.75 | 0.351 | 0.5094 | N/A | 1.39 | 86.3 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 188.9 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 0/4 | 0/4 | 0.287 | 0.00 | 0.303 | 0.0293 | 0.0810 | 1.73 | 171.1 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 0/4 | 0/4 | 0.080 | 1.00 | 0.137 | 0.0588 | 0.0249 | 1.16 | 258.0 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.081 | 0.75 | 0.081 | 0.0797 | 0.0289 | 1.25 | 247.9 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.160 | 0.25 | 0.160 | 0.0170 | 0.0516 | 2.25 | 167.1 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.097 | 1.00 | 0.097 | 0.4021 | N/A | 1.03 | 76.9 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.059 | 1.00 | 0.059 | 0.0068 | 0.0456 | 0.70 | 205.0 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 1/4 | 0.040 | 1.00 | 0.065 | 0.2527 | N/A | 0.85 | 217.6 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.040 | 1.00 | 0.258 | 0.2304 | N/A | 0.91 | 224.3 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.028 | 1.00 | 0.262 | 0.2334 | N/A | 1.04 | 124.7 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.044 | 1.00 | 0.366 | 0.0180 | 0.0433 | 1.21 | 113.5 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.059 | 1.00 | 0.311 | 0.0973 | 0.0282 | 1.03 | 872.5 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0.162 | 1.00 | 0.162 | 0.3991 | N/A | 1.03 | 79.7 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.357 | 1.00 | 0.357 | 0.0446 | 0.1032 | 1.03 | 10.0 |
