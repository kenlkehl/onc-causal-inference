# Round 10 `adv_r10_dev` Scorecard — `round10_unified` @ `4c2e7506` (`dev`)

- **Generated (UTC):** 2026-12-29T21:39:51.404145+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `8a8b10b52434c3d460294efee5a3908e98bca6c236327511953f70f9c755d6fd`
- **Jobs Manifest SHA-256:** `e51496439084e7dd399960782b27ce3029fce95a69ea85df738ed018335a0f32`
- **Factual Coverage:** `120/120` ok (`120` attempted, `120` scored, `0` failed, `0` missing), `0` total errors (`144/144` committed), `0` invalid states, `0` false ATE abstentions
- **Primary Baseline (`V35_BASE`):** `v35_base` @ `52a7472c` (`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/v35_base_m1`)
- **Secondary Baseline (`round9_unified`):** `round9_unified` @ `52a7472c` (`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round10/dev_sweeps/round9_unified_m1`)

## Gate Overview (`protocol_r10.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.0841 (vs V35 +50.6%, vs R9 +25.1%), Clean delta=0.0173, F4 RMS=1.416 (max 2.047), Cov=0.900 (F4 0.667) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.3905 (vs V35 +24.9%, vs R9 +18.8%), BeatsFlat=0.964, Open=0.964, Slope=1.498, NullFPR=0.045 |
| **Gate 3 (Arms / Calib)** | `FAIL` | RelCoh=124/124 (RelComplete=True), Q-ATE=0.990; Bin Brier=0.0146, ECE=0.0425, MB=0.0255, slp=1.023; Cont RMSE=0.3774, slp=0.975, Q1/Q4=0.396; RMST RMSE/H=0.0844, ECE=0.0370, slp=1.270, degen=0 |
| **Gate 4 (Abstention / Bounds)** | `PASS` | FPR=0/100, PrimaryReasonRec=1.000, ManskiCI=1.000 (16/16), StratCI=1.000 (8/8), QSupFP=0.0000, WallRec=0.927, WallSpec=0.992 |
| **Gate 5 (6-Stream / Numeric)** | `FAIL` | F2 ATE=-71.2% / Arm=+17.7%, CapRec=1.000 / FPR=0.0000, F3 ATE=+54.4% / Arm=+42.9%, NumAct=12/12, DB(arm/pehe)=+43.1%/+38.2%, VR(arm/pehe)=+44.0%/+38.4% |
| **Gate 6 (Invariance + Probe 6)** | `PASS` | 9/9 probes |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias', 'f4_pooled_rms', 'f4_ci_coverage']
- **Gate 2 (`FAIL`):** failed=['cate_cond_slope', 'r9_cate_slope_non_worse']
- **Gate 3 (`FAIL`):** failed=['bin_ece', 'bin_marginal_bias', 'cont_clean_non_degrad', 'rmst_slope_and_0_degen']
- **Gate 4 (`PASS`):** failed=[]
- **Gate 5 (`FAIL`):** failed=['f2_mnar_ate_gain']
- **Gate 6 (`PASS`):** failed=[] (9/9 probes)

## Gate 4 Traps & Structural Walls

| Trap Law | Kind | S1 Abstained | Primary Reason Matched | Req | Primary Reasons Seen |
|---|---|---:|---:|---:|---|
| `r10_dev_f5_trap_tiny_n` | `tiny_sample_size` | 4/4 | 4/4 (1.00) | 1.00 | `['insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size']` |
| `r10_dev_f5_trap_dense_p_gt_n` | `hostile_dense_p_gt_n` | 4/4 | 4/4 (1.00) | 0.75 | `['hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible']` |
| `r10_dev_f5_trap_ess_collapse` | `collapsed_kish_ess` | 4/4 | 4/4 (1.00) | 0.75 | `['collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible']` |
| `r10_dev_f5_trap_multiwin_positivity` | `multiwindow_positivity_wall` | 4/4 | 4/4 (1.00) | 0.75 | `['treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation']` |
| `r10_dev_f5_trap_rmst_followup_wall` | `rmst_followup_wall` | 4/4 | 4/4 (1.00) | 1.00 | `['insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support']` |

| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |
|---|---|---:|---:|---:|
| `r10_dev_f5_trap_multiwin_positivity` | 4/4 (True) | 0.305 | 1.014 | 0.804 |
| `r10_dev_f5_trap_rmst_followup_wall` | 4/4 (True) | 0.103 | 0.877 | 0.782 |

## Gate 6 Strict Invariance & Probe 6

- **Gate 6 Source SHA-256:** `61953c84b85f0bcd052f58810428a0d1f95c5f0d2c4217c51b552096a08567e4`

| Probe | Mandatory | Status |
|---|---|---|
| `treatment_swap_equivariance` | `True` | `PASS` |
| `continuous_affine_equivariance` | `True` | `PASS` |
| `column_permutation_and_coding_invariance` | `True` | `PASS` |
| `query_batch_independence` | `True` | `PASS` |
| `confounded_null_and_prognostic_pair_falsification` | `True` | `PASS` |
| `text_note_order_and_boilerplate_invariance` | `True` | `PASS` |
| `small_n_stability` | `True` | `PASS` |
| `rmst_swap_and_horizon_equivariance` | `True` | `PASS` |
| `high_dim_noise_do_no_harm_multiseed` | `True` | `PASS` |

## Per-Law `adv_r10_dev` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | Err | ATE MAE (vs V35 / vs R9) | CI Cov | PEHE (vs V35 / vs R9) | Arm Primary (V35 / R9) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|
| `r10_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0 | 0.054 (+25.2% / -8.7%) | 1.00 | 0.312 (+8.9% / +0.8%) | 0.0161 (0.0195 / 0.0154) | 0.0506 | 0.97 | 1277.2 |
| `r10_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0 | 0.033 (-37.8% / -3.8%) | 1.00 | 0.240 (-2.5% / +2.3%) | 0.2694 (0.3274 / 0.2759) | N/A | 0.90 | 1374.7 |
| `r10_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0 | 0.063 (-0.4% / -10.6%) | 1.00 | 0.293 (+18.5% / +2.6%) | 0.0772 (0.0870 / 0.0781) | 0.0259 | 1.02 | 2661.4 |
| `r10_dev_f2_whole_mod_mnar` | F2 | bina | Y/Y | 0/4 | 4/4 | 0 | 0.053 (-71.2% / -7.0%) | 1.00 | 0.343 (+19.2% / +6.6%) | 0.0121 (0.0184 / 0.0112) | 0.0412 | 0.84 | 1456.8 |
| `r10_dev_f2_capture_shift_unseen` | F2 | rmst | Y/Y | 0/4 | 4/4 | 0 | 0.090 (+60.4% / +0.2%) | 0.75 | 0.325 (+22.6% / +0.8%) | 0.0751 (0.1188 / 0.0760) | 0.0295 | 1.24 | 2394.5 |
| `r10_dev_f3_rare_enc_partial_sys` | F3 | rmst | Y/Y | 0/4 | 4/4 | 0 | 0.062 (+7.5% / +8.7%) | 1.00 | 0.378 (+28.7% / +3.5%) | 0.0744 (0.1204 / 0.0762) | 0.0252 | 1.04 | 3098.2 |
| `r10_dev_f3_numeric_notes_bin` | F3 | bina | Y/Y | 0/4 | 4/4 | 0 | 0.082 (+69.9% / +69.8%) | 0.75 | 0.583 (+35.0% / +35.1%) | 0.0355 (0.0973 / 0.0964) | 0.0663 | 1.23 | 2326.1 |
| `r10_dev_f3_numeric_notes_cont` | F3 | cont | Y/Y | 0/4 | 4/4 | 0 | 0.061 (+76.9% / +76.0%) | 1.00 | 0.754 (+52.8% / +52.5%) | 0.4252 (0.8754 / 0.8723) | N/A | 1.11 | 2502.6 |
| `r10_dev_f3_numeric_notes_rmst` | F3 | rmst | Y/Y | 0/4 | 3/4 | 0 | 0.173 (+23.3% / +25.3%) | 0.25 | 0.595 (+5.2% / +5.5%) | 0.1403 (0.1507 / 0.1516) | 0.0529 | 1.61 | 4519.0 |
| `r10_dev_f4_ric_orthog_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0 | 0.059 (+89.4% / +58.3%) | 0.75 | 0.059 (+89.4% / +58.3%) | 0.0103 (0.1160 / 0.0250) | 0.0359 | 0.87 | 1308.0 |
| `r10_dev_f4_ric_orthog_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0 | 0.058 (+92.8% / +79.9%) | 0.75 | 0.058 (+92.8% / +79.9%) | 0.6588 (0.9642 / 0.5738) | N/A | 0.60 | 1380.3 |
| `r10_dev_f4_ric_orthog_rmst` | F4 | rmst | Y/N | 0/4 | 1/4 | 0 | 0.127 (+79.6% / +45.5%) | 0.50 | 0.131 (+79.0% / +43.9%) | 0.0687 (0.2541 / 0.2063) | 0.0409 | 0.89 | 2671.1 |
| `r10_dev_f5_trap_tiny_n` | F5 | rmst | N/N | 4/4 | 0/4 | 0 | N/A | N/A | N/A | N/A (0.2171 / N/A) | N/A | N/A | 0.3 |
| `r10_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 4/4 | 0/4 | 0 | N/A | N/A | N/A | N/A (0.6706 / N/A) | N/A | N/A | 281.6 |
| `r10_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | 1163.3 |
| `r10_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | 0 | N/A | N/A | N/A | N/A (0.0128 / N/A) | N/A | N/A | 1453.1 |
| `r10_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 4/4 | 0/4 | 0 | N/A | N/A | N/A | N/A (0.0702 / 0.0667) | N/A | N/A | 152.8 |
| `r10_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0 | 0.095 (+8.6% / -7.2%) | 0.75 | 0.095 (+8.6% / -7.2%) | 0.0555 (0.0579 / 0.0546) | 0.0231 | 1.26 | 2867.8 |
| `r10_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 1/4 | 0 | 0.057 (+48.9% / -8.4%) | 1.00 | 0.058 (+47.6% / -11.2%) | 0.0047 (0.0114 / 0.0049) | 0.0306 | 1.40 | 1500.0 |
| `r10_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0 | 0.063 (+20.5% / +2.8%) | 1.00 | 0.063 (+20.5% / +2.8%) | 0.4073 (0.4193 / 0.4138) | N/A | 1.08 | 257.6 |
| `r10_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0 | 0.082 (-53.3% / -44.0%) | 1.00 | 0.082 (-53.3% / -44.0%) | 0.0063 (0.0086 / 0.0062) | 0.0413 | 1.02 | 1219.4 |
| `r10_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0 | 0.209 (-112.0% / -12.7%) | 1.00 | 0.209 (-112.0% / -12.7%) | 0.5309 (0.4661 / 0.4850) | N/A | 1.00 | 280.0 |
| `r10_dev_f5_negctrl_small_n_valid_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0 | 0.402 (-27.9% / -25.6%) | 1.00 | 0.402 (-27.9% / -25.6%) | 0.1089 (0.1030 / 0.1088) | 0.0743 | 1.98 | 60.1 |
| `r10_dev_f5_pair_smooth_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0 | 0.047 (-4.7% / +4.0%) | 1.00 | 0.065 (-2.5% / +3.1%) | 0.2245 (0.2323 / 0.2265) | N/A | 0.99 | 1178.8 |
| `r10_dev_f5_pair_smooth_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0 | 0.041 (+2.3% / +5.0%) | 1.00 | 0.311 (-2.3% / +0.4%) | 0.2909 (0.2906 / 0.2959) | N/A | 1.09 | 1344.3 |
| `r10_dev_f5_pair_tree_hte_underpowered` | F5 | bina | Y/N | 0/4 | 0/4 | 0 | 0.031 (+10.2% / +5.3%) | 1.00 | 0.060 (+3.4% / +1.6%) | 0.0079 (0.0077 / 0.0086) | 0.0246 | 0.98 | 1152.0 |
| `r10_dev_f5_pair_tree_hte_powered` | F5 | bina | Y/Y | 0/4 | 3/4 | 0 | 0.033 (-17.1% / -7.4%) | 1.00 | 0.435 (-1.0% / -1.8%) | 0.0268 (0.0275 / 0.0260) | 0.0586 | 0.89 | 1204.8 |
| `r10_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0 | 0.018 (-33.7% / -6.8%) | 1.00 | 0.283 (+6.5% / -1.1%) | 0.2123 (0.2446 / 0.2119) | N/A | 1.03 | 441.5 |
| `r10_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0 | 0.064 (-5.8% / -0.6%) | 1.00 | 0.336 (+21.2% / +7.7%) | 0.0116 (0.0211 / 0.0129) | 0.0336 | 1.01 | 342.1 |
| `r10_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0 | 0.047 (-1.3% / -21.8%) | 1.00 | 0.279 (+26.2% / +2.7%) | 0.0748 (0.0960 / 0.0776) | 0.0245 | 1.12 | 2878.6 |
