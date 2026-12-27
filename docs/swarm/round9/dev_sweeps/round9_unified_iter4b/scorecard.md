# Round 9 `adv_r9_dev` Scorecard — `round9_unified` @ `40b35db5` (`dev`)

- **Generated (UTC):** 2026-12-27T02:28:12.950817+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `0` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `c8370880` (`/home/klkehl/sweeps/v35_base_c8370880`)

## Gate Overview (`protocol_r9.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.0792 (vs base +56.0%), Clean delta=-0.0110, F4 RMS=0.927 (max 1.166), Cov=0.917 (F4 0.917) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.3197 (vs base +27.8%), BeatsFlat=1.000, Open=1.000, Slope=1.442, NullFPR=0.000 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=True, Q-ATE=1.000; Bin Brier=0.0147, ECE=0.0476, slp=1.081; Cont RMSE=0.3006, slp=0.965, Q1/Q4=0.333; RMST RMSE/H=0.0804, ECE=0.0299, slp=1.207 |
| **Gate 4 (Abstention / Bounds)** | `PASS` | FPR=0/84, TrapReasonRec=1.000, ManskiCI=1.000 (16/16), StratCI=1.000 (8/8), QSupFP=0.0000, WallRec=0.956, WallSpec=0.985 |
| **Gate 5 (6-Stream / Numeric)** | `PASS` | F2 ATE=+88.8% / Arm=+56.7%, CapRec=1.000 / FPR=0.0000, F3 ATE=+68.6% / Arm=+57.2%, NumAct=4/4, DB(arm/pehe)=+62.0%/+47.8%, VR(arm/pehe)=+62.0%/+47.6% |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias', 'f4_pooled_rms']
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
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.034 (+7.4%) | 1.00 | 0.333 (-0.9%) | 0.0145 (0.0145) | 0.0462 | 1.14 | 783.7 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.018 (+12.7%) | 1.00 | 0.226 (-1.5%) | 0.2905 (0.3475) | N/A | 0.88 | 866.1 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.042 (+20.3%) | 1.00 | 0.289 (+15.1%) | 0.0756 (0.0822) | 0.0232 | 1.18 | 1221.3 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.021 (+88.8%) | 1.00 | 0.206 (+55.4%) | 0.2141 (0.4948) | N/A | 0.94 | 1052.7 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.052 (+4.4%) | 1.00 | 0.413 (-8.3%) | 0.0145 (0.0131) | 0.0568 | 1.22 | 734.9 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 4/4 | 0.070 (+23.5%) | 0.75 | 0.389 (+50.8%) | 0.0153 (0.0483) | 0.0479 | 1.29 | 1218.0 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 4/4 | 0.206 (+73.8%) | 0.00 | 0.569 (+50.2%) | 0.3814 (1.0234) | N/A | 1.18 | 1317.1 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.052 (+93.4%) | 1.00 | 0.052 (+93.4%) | 0.0089 (0.1798) | 0.0514 | 0.76 | 718.8 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0.037 (+90.9%) | 1.00 | 0.037 (+93.2%) | 0.4059 (0.6529) | N/A | 0.72 | 1054.1 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 0/4 | 0.112 (+48.8%) | 0.75 | 0.112 (+50.5%) | 0.0892 (0.1284) | 0.0420 | 1.23 | 1079.4 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0847) | N/A | N/A | 4.1 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.5094) | N/A | N/A | 162.1 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 722.9 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0293) | N/A | N/A | 1056.9 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0588) | N/A | N/A | 99.9 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.077 (+5.0%) | 0.75 | 0.077 (+5.0%) | 0.0771 (0.0797) | 0.0278 | 1.33 | 1371.3 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.047 (+70.4%) | 1.00 | 0.047 (+70.4%) | 0.0044 (0.0170) | 0.0330 | 1.18 | 1014.6 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.157 (-61.6%) | 1.00 | 0.157 (-61.6%) | 0.3951 (0.4021) | N/A | 1.06 | 163.3 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.073 (-23.9%) | 1.00 | 0.073 (-23.9%) | 0.0060 (0.0068) | 0.0306 | 1.10 | 712.1 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0.035 (+12.0%) | 1.00 | 0.063 (+2.4%) | 0.1929 (0.2527) | N/A | 0.91 | 833.1 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.037 (+8.1%) | 1.00 | 0.275 (-6.4%) | 0.2225 (0.2304) | N/A | 0.92 | 827.2 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.036 (-29.7%) | 1.00 | 0.223 (+14.7%) | 0.1873 (0.2334) | N/A | 1.05 | 279.5 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.038 (+12.7%) | 1.00 | 0.324 (+11.5%) | 0.0118 (0.0180) | 0.0331 | 1.14 | 185.3 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.050 (+16.1%) | 1.00 | 0.271 (+13.1%) | 0.0796 (0.0973) | 0.0268 | 1.09 | 1415.2 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0.226 (-39.2%) | 1.00 | 0.226 (-39.2%) | 0.4160 (0.3991) | N/A | 1.03 | 164.0 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.244 (+31.7%) | 1.00 | 0.244 (+31.7%) | 0.0420 (0.0446) | 0.0822 | 0.82 | 17.6 |
