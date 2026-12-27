# Round 9 `adv_r9_dev` Scorecard — `round9_unified` @ `d0297c63` (`dev`)

- **Generated (UTC):** 2026-12-26T17:07:31.958273+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `0` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `c8370880` (`/home/klkehl/sweeps/v35_base_c8370880`)

## Gate Overview (`protocol_r9.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.0785 (vs base +56.4%), Clean delta=-0.0090, F4 RMS=0.865 (max 1.146), Cov=0.917 (F4 0.917) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.3148 (vs base +28.9%), BeatsFlat=1.000, Open=1.000, Slope=1.427, NullFPR=0.025 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=True, Q-ATE=1.000; Bin Brier=0.0145, ECE=0.0461, slp=1.113; Cont RMSE=0.2995, slp=0.965, Q1/Q4=0.339; RMST RMSE/H=0.0786, ECE=0.0290, slp=1.204 |
| **Gate 4 (Abstention / Bounds)** | `PASS` | FPR=0/84, TrapReasonRec=1.000, ManskiCI=1.000 (16/16), StratCI=1.000 (8/8), QSupFP=0.0000, WallRec=0.956, WallSpec=0.985 |
| **Gate 5 (6-Stream / Numeric)** | `PASS` | F2 ATE=+83.0% / Arm=+56.4%, CapRec=1.000 / FPR=0.0000, F3 ATE=+68.6% / Arm=+57.5%, NumAct=4/4, DB(arm/pehe)=+62.7%/+49.0%, VR(arm/pehe)=+62.9%/+49.9% |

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
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.032 (+12.6%) | 1.00 | 0.338 (-2.5%) | 0.0154 (0.0145) | 0.0486 | 1.22 | 805.4 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.015 (+24.4%) | 1.00 | 0.227 (-1.8%) | 0.2912 (0.3475) | N/A | 0.88 | 890.4 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.038 (+28.7%) | 1.00 | 0.281 (+17.4%) | 0.0742 (0.0822) | 0.0255 | 1.21 | 1241.7 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.032 (+83.0%) | 1.00 | 0.209 (+54.9%) | 0.2156 (0.4948) | N/A | 0.94 | 1051.9 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.051 (+5.4%) | 1.00 | 0.366 (+3.8%) | 0.0120 (0.0131) | 0.0421 | 1.11 | 738.6 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 4/4 | 0.070 (+23.3%) | 0.75 | 0.402 (+49.2%) | 0.0157 (0.0483) | 0.0489 | 1.30 | 1210.0 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 4/4 | 0.206 (+73.8%) | 0.00 | 0.555 (+51.5%) | 0.3752 (1.0234) | N/A | 1.18 | 1300.6 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.057 (+92.8%) | 1.00 | 0.057 (+92.8%) | 0.0080 (0.1798) | 0.0433 | 0.84 | 720.9 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0.047 (+88.7%) | 1.00 | 0.047 (+91.5%) | 0.4000 (0.6529) | N/A | 0.72 | 1074.0 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 1/4 | 0.064 (+70.5%) | 0.75 | 0.069 (+69.4%) | 0.0832 (0.1284) | 0.0363 | 1.18 | 1044.0 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0847) | N/A | N/A | 3.7 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.5094) | N/A | N/A | 161.1 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 713.8 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0293) | N/A | N/A | 1042.5 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0588) | N/A | N/A | 89.8 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.077 (+5.3%) | 0.75 | 0.077 (+5.3%) | 0.0771 (0.0797) | 0.0272 | 1.34 | 1351.3 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.053 (+66.8%) | 1.00 | 0.053 (+66.8%) | 0.0045 (0.0170) | 0.0328 | 1.18 | 1021.6 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.159 (-63.8%) | 1.00 | 0.159 (-63.8%) | 0.3954 (0.4021) | N/A | 1.06 | 163.4 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.057 (+3.0%) | 1.00 | 0.057 (+3.0%) | 0.0063 (0.0068) | 0.0334 | 1.17 | 713.3 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0.034 (+14.5%) | 1.00 | 0.063 (+3.2%) | 0.1928 (0.2527) | N/A | 0.91 | 857.1 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.037 (+7.5%) | 1.00 | 0.270 (-4.3%) | 0.2212 (0.2304) | N/A | 0.92 | 852.4 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.035 (-28.2%) | 1.00 | 0.224 (+14.5%) | 0.1874 (0.2334) | N/A | 1.05 | 301.1 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.035 (+19.6%) | 1.00 | 0.321 (+12.5%) | 0.0115 (0.0180) | 0.0312 | 1.12 | 223.2 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.052 (+12.0%) | 1.00 | 0.272 (+12.7%) | 0.0798 (0.0973) | 0.0271 | 1.09 | 1398.7 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0.228 (-40.9%) | 1.00 | 0.228 (-40.9%) | 0.4165 (0.3991) | N/A | 1.03 | 185.7 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.268 (+24.8%) | 1.00 | 0.268 (+24.8%) | 0.0428 (0.0446) | 0.0883 | 0.96 | 20.4 |
