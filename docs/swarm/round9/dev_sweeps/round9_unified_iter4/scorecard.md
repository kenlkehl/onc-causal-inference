# Round 9 `adv_r9_dev` Scorecard — `round9_unified` @ `cb2227a9` (`dev`)

- **Generated (UTC):** 2026-12-27T00:03:22.696985+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `0` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `c8370880` (`/home/klkehl/sweeps/v35_base_c8370880`)

## Gate Overview (`protocol_r9.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.0790 (vs base +56.1%), Clean delta=-0.0106, F4 RMS=0.833 (max 1.060), Cov=0.917 (F4 0.917) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.3215 (vs base +27.4%), BeatsFlat=1.000, Open=1.000, Slope=1.459, NullFPR=0.000 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=True, Q-ATE=1.000; Bin Brier=0.0147, ECE=0.0461, slp=1.091; Cont RMSE=0.3006, slp=0.965, Q1/Q4=0.333; RMST RMSE/H=0.0804, ECE=0.0300, slp=1.207 |
| **Gate 4 (Abstention / Bounds)** | `PASS` | FPR=0/84, TrapReasonRec=1.000, ManskiCI=1.000 (16/16), StratCI=1.000 (8/8), QSupFP=0.0000, WallRec=0.956, WallSpec=0.985 |
| **Gate 5 (6-Stream / Numeric)** | `PASS` | F2 ATE=+83.4% / Arm=+56.5%, CapRec=1.000 / FPR=0.0000, F3 ATE=+68.7% / Arm=+57.2%, NumAct=4/4, DB(arm/pehe)=+62.0%/+47.8%, VR(arm/pehe)=+62.0%/+47.7% |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_pooled_rms']
- **Gate 2 (`FAIL`):** failed=['cate_cond_slope']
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
| `r9_dev_f5_trap_multiwin_positivity` | 4/4 (True) | 0.334 | 1.026 | 0.832 |
| `r9_dev_f5_trap_rmst_followup_wall` | 4/4 (True) | 0.142 | 0.940 | 0.771 |

## Per-Law `adv_r9_dev` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | ATE MAE (vs Base) | CI Cov | PEHE (vs Base) | Arm Primary (Base) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.033 (+8.6%) | 1.00 | 0.332 (-0.7%) | 0.0141 (0.0145) | 0.0432 | 1.04 | 795.7 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.019 (+3.6%) | 1.00 | 0.226 (-1.4%) | 0.2905 (0.3475) | N/A | 0.88 | 873.7 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.041 (+22.7%) | 1.00 | 0.289 (+15.1%) | 0.0756 (0.0822) | 0.0231 | 1.18 | 1266.3 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.031 (+83.4%) | 1.00 | 0.209 (+54.8%) | 0.2152 (0.4948) | N/A | 0.94 | 1071.5 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.048 (+11.1%) | 1.00 | 0.412 (-8.3%) | 0.0146 (0.0131) | 0.0560 | 1.20 | 740.9 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 4/4 | 0.070 (+24.0%) | 0.75 | 0.389 (+50.8%) | 0.0153 (0.0483) | 0.0470 | 1.28 | 1234.4 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 4/4 | 0.206 (+73.8%) | 0.00 | 0.569 (+50.3%) | 0.3814 (1.0234) | N/A | 1.18 | 1309.2 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.053 (+93.4%) | 1.00 | 0.053 (+93.4%) | 0.0087 (0.1798) | 0.0494 | 0.78 | 744.3 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0.037 (+91.0%) | 1.00 | 0.037 (+93.2%) | 0.4046 (0.6529) | N/A | 0.72 | 1081.1 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 0/4 | 0.099 (+54.9%) | 0.75 | 0.099 (+56.5%) | 0.0893 (0.1284) | 0.0421 | 1.23 | 1054.9 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0847) | N/A | N/A | 3.8 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.5094) | N/A | N/A | 178.5 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 733.0 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0293) | N/A | N/A | 1063.4 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0588) | N/A | N/A | 99.9 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.077 (+5.0%) | 0.75 | 0.077 (+5.0%) | 0.0771 (0.0797) | 0.0278 | 1.33 | 1345.8 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.051 (+68.1%) | 1.00 | 0.051 (+68.1%) | 0.0044 (0.0170) | 0.0330 | 1.11 | 1013.4 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.157 (-61.6%) | 1.00 | 0.157 (-61.6%) | 0.3951 (0.4021) | N/A | 1.06 | 157.6 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.068 (-16.2%) | 1.00 | 0.068 (-16.2%) | 0.0061 (0.0068) | 0.0305 | 1.09 | 715.8 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0.036 (+11.0%) | 1.00 | 0.064 (+2.0%) | 0.1926 (0.2527) | N/A | 0.91 | 856.5 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.037 (+8.4%) | 1.00 | 0.275 (-6.4%) | 0.2225 (0.2304) | N/A | 0.92 | 871.1 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.036 (-29.7%) | 1.00 | 0.223 (+14.7%) | 0.1873 (0.2334) | N/A | 1.05 | 290.1 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.038 (+12.7%) | 1.00 | 0.340 (+7.2%) | 0.0124 (0.0180) | 0.0291 | 1.04 | 194.6 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.052 (+12.1%) | 1.00 | 0.272 (+12.7%) | 0.0797 (0.0973) | 0.0269 | 1.09 | 1406.2 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0.228 (-40.6%) | 1.00 | 0.228 (-40.6%) | 0.4165 (0.3991) | N/A | 1.03 | 192.9 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.244 (+31.7%) | 1.00 | 0.244 (+31.7%) | 0.0419 (0.0446) | 0.0804 | 1.19 | 19.1 |
