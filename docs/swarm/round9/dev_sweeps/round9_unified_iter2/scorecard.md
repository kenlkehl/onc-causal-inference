# Round 9 `adv_r9_dev` Scorecard — `round9_unified` @ `49bddd3f` (`dev`)

- **Generated (UTC):** 2026-12-26T07:20:18.693688+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `0` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `c8370880` (`/home/klkehl/sweeps/v35_base_c8370880`)

## Gate Overview (`protocol_r9.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.0752 (vs base +58.2%), Clean delta=-0.0152, F4 RMS=1.024 (max 1.329), Cov=0.905 (F4 0.833) |
| **Gate 2 (CATE / Gating)** | `PASS` | PEHE=0.3099 (vs base +30.0%), BeatsFlat=1.000, Open=1.000, Slope=1.127, NullFPR=0.000 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=True, Q-ATE=1.000; Bin Brier=0.0156, ECE=0.0559, slp=0.993; Cont RMSE=0.2968, slp=0.965, Q1/Q4=0.353; RMST RMSE/H=0.0821, ECE=0.0327, slp=1.187 |
| **Gate 4 (Abstention / Bounds)** | `PASS` | FPR=0/84, TrapReasonRec=1.000, ManskiCI=1.000 (16/16), StratCI=1.000 (8/8), QSupFP=0.0000, WallRec=0.956, WallSpec=0.985 |
| **Gate 5 (6-Stream / Numeric)** | `PASS` | F2 ATE=+84.8% / Arm=+56.5%, CapRec=1.000 / FPR=0.0000, F3 ATE=+70.0% / Arm=+60.4%, NumAct=4/4, DB(arm/pehe)=+65.7%/+66.6%, VR(arm/pehe)=+66.0%/+67.3% |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias', 'f4_pooled_rms']
- **Gate 2 (`PASS`):** failed=[]
- **Gate 3 (`FAIL`):** failed=['bin_f1_brier_gain', 'bin_ece', 'bin_marginal_bias']
- **Gate 4 (`PASS`):** failed=[]
- **Gate 5 (`PASS`):** failed=[]

## Gate 4 Traps & Structural Walls

| Trap Law | Kind | S1 Abstained | Reason Matched | Req | Reasons Seen |
|---|---|---:|---:|---:|---|
| `r9_dev_f5_trap_tiny_n` | `tiny_sample_size` | 4/4 | 4/4 (1.00) | 1.00 | `['insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size']` |
| `r9_dev_f5_trap_dense_p_gt_n` | `hostile_dense_p_gt_n` | 4/4 | 4/4 (1.00) | 0.75 | `['hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible']` |
| `r9_dev_f5_trap_ess_collapse` | `collapsed_kish_ess` | 4/4 | 4/4 (1.00) | 0.75 | `['collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible']` |
| `r9_dev_f5_trap_multiwin_positivity` | `multiwindow_positivity_wall` | 4/4 | 4/4 (1.00) | 0.75 | `['treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation']` |
| `r9_dev_f5_trap_rmst_followup_wall` | `rmst_followup_wall` | 4/4 | 4/4 (1.00) | 1.00 | `['insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support']` |

| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |
|---|---|---:|---:|---:|
| `r9_dev_f5_trap_multiwin_positivity` | 4/4 (True) | 0.336 | 1.032 | 0.848 |
| `r9_dev_f5_trap_rmst_followup_wall` | 4/4 (True) | 0.175 | 1.159 | 0.751 |

## Per-Law `adv_r9_dev` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | ATE MAE (vs Base) | CI Cov | PEHE (vs Base) | Arm Primary (Base) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.035 (+3.7%) | 1.00 | 0.336 (-2.0%) | 0.0146 (0.0145) | 0.0454 | 1.07 | 805.3 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.014 (+31.0%) | 1.00 | 0.252 (-12.9%) | 0.2967 (0.3475) | N/A | 0.87 | 823.6 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.045 (+14.6%) | 1.00 | 0.317 (+6.8%) | 0.0783 (0.0822) | 0.0270 | 1.11 | 1253.1 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.028 (+84.8%) | 1.00 | 0.205 (+55.7%) | 0.2151 (0.4948) | N/A | 0.94 | 1015.6 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.042 (+22.7%) | 1.00 | 0.430 (-13.0%) | 0.0162 (0.0131) | 0.0474 | 1.08 | 730.5 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 4/4 | 0.070 (+23.5%) | 0.75 | 0.370 (+53.2%) | 0.0129 (0.0483) | 0.0461 | 1.28 | 1187.6 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 4/4 | 0.194 (+75.4%) | 0.00 | 0.392 (+65.8%) | 0.3540 (1.0234) | N/A | 1.22 | 1234.1 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.066 (+91.7%) | 0.75 | 0.066 (+91.7%) | 0.0112 (0.1798) | 0.0816 | 0.53 | 694.6 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0.052 (+87.3%) | 1.00 | 0.052 (+90.5%) | 0.4159 (0.6529) | N/A | 0.71 | 1025.9 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 0/4 | 0.065 (+70.3%) | 0.75 | 0.065 (+71.3%) | 0.0919 (0.1284) | 0.0460 | 1.29 | 1046.9 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0847) | N/A | N/A | 2.9 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.5094) | N/A | N/A | 150.5 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 702.4 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0293) | N/A | N/A | 1043.3 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0588) | N/A | N/A | 68.2 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.080 (+2.2%) | 0.75 | 0.080 (+2.2%) | 0.0783 (0.0797) | 0.0298 | 1.39 | 1316.3 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.046 (+71.4%) | 1.00 | 0.046 (+71.4%) | 0.0041 (0.0170) | 0.0304 | 1.16 | 1014.0 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.119 (-22.6%) | 1.00 | 0.119 (-22.6%) | 0.4081 (0.4021) | N/A | 1.06 | 162.9 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.058 (+2.4%) | 1.00 | 0.058 (+2.4%) | 0.0073 (0.0068) | 0.0512 | 0.73 | 681.4 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0.038 (+6.6%) | 1.00 | 0.066 (-1.2%) | 0.1802 (0.2527) | N/A | 0.93 | 809.3 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.020 (+49.4%) | 1.00 | 0.293 (-13.6%) | 0.2267 (0.2304) | N/A | 0.91 | 812.7 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.036 (-29.7%) | 1.00 | 0.209 (+20.2%) | 0.1834 (0.2334) | N/A | 1.04 | 267.6 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.035 (+19.6%) | 1.00 | 0.315 (+13.9%) | 0.0123 (0.0180) | 0.0386 | 1.07 | 196.5 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.049 (+17.7%) | 1.00 | 0.289 (+7.1%) | 0.0798 (0.0973) | 0.0282 | 0.96 | 1395.6 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0.107 (+33.7%) | 1.00 | 0.107 (+33.7%) | 0.3915 (0.3991) | N/A | 1.00 | 156.6 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.381 (-6.7%) | 1.00 | 0.381 (-6.7%) | 0.0459 (0.0446) | 0.1069 | 1.03 | 16.6 |
