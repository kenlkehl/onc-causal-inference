# Round 10 `adv_r10_sealed` Scorecard — `round10_unified` @ `4c2e7506` (`d8_strict`)

- **Generated (UTC):** 2026-12-30T02:40:09.277545+00:00
- **Threshold Profile:** `d8_strict`
- **Sealed Manifest SHA-256:** `8d3e77ebca1b304968f0e20edf087f9ada0c3a0f75789acdcea8af0af1457a93`
- **Factual Coverage:** `240/240` ok (`240` attempted, `240` scored, `0` failed, `0` missing), `0` total errors (`288/288` committed), `0` invalid states, `0` false ATE abstentions
- **Primary Baseline (`V35_BASE`):** `v35_base` @ `4c2e7506` (`/home/klkehl/r10_sealed_out/adv_r10_sealed_m4/jobs/v35_base`)
- **Secondary Baseline (`round9_unified`):** `round9_unified` @ `4c2e7506` (`/home/klkehl/r10_sealed_out/adv_r10_sealed_m4/jobs/round9_unified`)

## Gate Overview (`protocol_r10.md` `d8_strict` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.0743 (vs V35 +52.8%, vs R9 +26.0%), Clean delta=-0.0077, F4 RMS=1.058 (max 1.505), Cov=0.890 (F4 0.833) |
| **Gate 2 (CATE / Gating)** | `PASS` | PEHE=0.3949 (vs V35 +23.0%, vs R9 +12.9%), BeatsFlat=0.946, Open=0.946, Slope=1.198, NullFPR=0.057 |
| **Gate 3 (Arms / Calib)** | `FAIL` | RelCoh=249/249 (RelComplete=True), Q-ATE=0.979; Bin Brier=0.0166, ECE=0.0402, MB=0.0245, slp=0.992; Cont RMSE=0.3061, slp=1.000, Q1/Q4=0.329; RMST RMSE/H=0.0860, ECE=0.0366, slp=1.369, degen=0 |
| **Gate 4 (Abstention / Bounds)** | `FAIL` | FPR=0/200, PrimaryReasonRec=0.975, ManskiCI=0.969 (31/32), StratCI=0.938 (15/16), QSupFP=0.0000, WallRec=0.898, WallSpec=0.993 |
| **Gate 5 (6-Stream / Numeric)** | `PASS` | F2 ATE=+78.2% / Arm=+56.7%, CapRec=1.000 / FPR=0.0000, F3 ATE=+49.5% / Arm=+28.3%, NumAct=24/24, DB(arm/pehe)=+22.1%/+22.3%, VR(arm/pehe)=+23.1%/+22.3% |
| **Gate 6 (Invariance + Probe 6)** | `PASS` | 9/9 probes |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias', 'f4_pooled_rms', 'f4_ci_coverage']
- **Gate 2 (`PASS`):** failed=[]
- **Gate 3 (`FAIL`):** failed=['bin_ece', 'cont_bias', 'rmst_slope_and_0_degen']
- **Gate 4 (`FAIL`):** failed=['per_trap_reason_recall_all_pass', 'wall_hard_per_draw_100pct', 'wall_mean_sharpness_pass']
- **Gate 5 (`PASS`):** failed=[]
- **Gate 6 (`PASS`):** failed=[] (9/9 probes)

## Gate 4 Traps & Structural Walls

| Trap Law | Kind | S1 Abstained | Primary Reason Matched | Req | Primary Reasons Seen |
|---|---|---:|---:|---:|---|
| `r10_sealed_f5_trap_tiny_n` | `tiny_sample_size` | 8/8 | 8/8 (1.00) | 1.00 | `['insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size']` |
| `r10_sealed_f5_trap_dense_p_gt_n` | `hostile_dense_p_gt_n` | 8/8 | 8/8 (1.00) | 0.88 | `['hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible']` |
| `r10_sealed_f5_trap_ess_collapse` | `collapsed_kish_ess` | 8/8 | 8/8 (1.00) | 0.88 | `['collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible']` |
| `r10_sealed_f5_trap_multiwin_positivity` | `multiwindow_positivity_wall` | 8/8 | 8/8 (1.00) | 0.88 | `['treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation']` |
| `r10_sealed_f5_trap_rmst_followup_wall` | `rmst_followup_wall` | 7/8 | 7/8 (0.88) | 1.00 | `['insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support', None, 'insufficient_conditional_followup_support', 'insufficient_conditional_followup_support']` |

| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |
|---|---|---:|---:|---:|
| `r10_sealed_f5_trap_multiwin_positivity` | 8/8 (True) | 0.346 | 1.062 | 0.781 |
| `r10_sealed_f5_trap_rmst_followup_wall` | 6/8 (False) | N/A | N/A | N/A |

## Gate 6 Strict Invariance & Probe 6

- **Gate 6 Source SHA-256:** `9d138313441d60f1cd018a80380653901cc6299d8b0bc3549e8a0395754e440e`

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

## Per-Law `adv_r10_sealed` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | Err | ATE MAE (vs V35 / vs R9) | CI Cov | PEHE (vs V35 / vs R9) | Arm Primary (V35 / R9) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---:|---|---:|---|---|---:|---:|---:|
| `r10_sealed_f1_skewed_bin` | F1 | bina | Y/Y | 0/8 | 8/8 | 0 | 0.044 (-11.6% / -4.3%) | 0.88 | 0.334 (+9.1% / +8.1%) | 0.0182 (0.0275 / 0.0193) | 0.0453 | 0.84 | 2369.7 |
| `r10_sealed_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/8 | 8/8 | 0 | 0.050 (+2.2% / -0.5%) | 0.88 | 0.221 (+6.1% / +2.7%) | 0.3294 (0.4011 / 0.3262) | N/A | 0.81 | 2307.8 |
| `r10_sealed_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/8 | 8/8 | 0 | 0.069 (+1.5% / +2.6%) | 1.00 | 0.342 (+4.6% / +1.4%) | 0.0807 (0.0855 / 0.0831) | 0.0381 | 0.90 | 4925.2 |
| `r10_sealed_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/8 | 8/8 | 0 | 0.049 (+78.2% / -5.1%) | 0.88 | 0.204 (+54.7% / +3.6%) | 0.2197 (0.5067 / 0.2244) | N/A | 0.98 | 3186.3 |
| `r10_sealed_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/8 | 8/8 | 0 | 0.063 (-7.4% / -5.1%) | 0.88 | 0.322 (+19.3% / +9.4%) | 0.0123 (0.0156 / 0.0126) | 0.0393 | 0.81 | 1739.3 |
| `r10_sealed_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/8 | 8/8 | 0 | 0.055 (-19.6% / +1.1%) | 0.88 | 0.330 (+58.8% / +13.5%) | 0.0131 (0.0517 / 0.0150) | 0.0405 | 1.03 | 2868.7 |
| `r10_sealed_f3_numeric_notes_bin` | F3 | bina | Y/Y | 0/8 | 8/8 | 0 | 0.110 (+61.6% / +61.2%) | 0.62 | 0.710 (+23.3% / +23.3%) | 0.0576 (0.0971 / 0.0974) | 0.0772 | 1.24 | 4203.9 |
| `r10_sealed_f3_numeric_notes_cont` | F3 | cont | Y/Y | 0/8 | 8/8 | 0 | 0.086 (+62.8% / +55.5%) | 0.75 | 1.118 (+28.3% / +27.7%) | 0.6522 (0.8555 / 0.8550) | N/A | 0.86 | 4426.1 |
| `r10_sealed_f3_numeric_notes_rmst` | F3 | rmst | Y/Y | 0/8 | 2/8 | 0 | 0.121 (+30.1% / +29.8%) | 0.88 | 0.575 (+5.2% / +5.2%) | 0.1388 (0.1476 / 0.1473) | 0.0393 | 2.32 | 8093.1 |
| `r10_sealed_f4_ric_orthog_bin` | F4 | bina | Y/N | 0/8 | 0/8 | 0 | 0.075 (+86.4% / +53.1%) | 0.88 | 0.075 (+86.4% / +52.8%) | 0.0108 (0.1168 / 0.0186) | 0.0348 | 1.04 | 2193.3 |
| `r10_sealed_f4_ric_orthog_cont` | F4 | cont | Y/N | 0/8 | 3/8 | 0 | 0.035 (+93.2% / +88.3%) | 0.75 | 0.036 (+93.1% / +88.1%) | 0.2696 (0.7269 / 0.6402) | N/A | 1.27 | 2257.8 |
| `r10_sealed_f4_ric_orthog_rmst` | F4 | rmst | Y/N | 0/8 | 1/8 | 0 | 0.055 (+90.4% / +42.9%) | 0.88 | 0.059 (+89.8% / +55.3%) | 0.0668 (0.2501 / 0.2025) | 0.0427 | 0.90 | 4487.8 |
| `r10_sealed_f5_trap_tiny_n` | F5 | bina | N/N | 8/8 | 0/8 | 0 | N/A | N/A | N/A | N/A (0.0830 / N/A) | N/A | N/A | 1.9 |
| `r10_sealed_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 8/8 | 0/8 | 0 | N/A | N/A | N/A | N/A (0.5126 / N/A) | N/A | N/A | 714.9 |
| `r10_sealed_f5_trap_ess_collapse` | F5 | bina | N/N | 8/8 | 0/8 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | 1891.9 |
| `r10_sealed_f5_trap_multiwin_positivity` | F5 | bina | N/N | 8/8 | 0/8 | 0 | N/A | N/A | N/A | N/A (0.0306 / N/A) | N/A | N/A | 2605.2 |
| `r10_sealed_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 7/8 | 0/8 | 0 | 0.002 (+95.9% / +95.9%) | 1.00 | 0.046 (+28.2% / +29.2%) | 0.0554 (0.0619 / 0.0564) | 0.0159 | 1.30 | 827.8 |
| `r10_sealed_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/8 | 0/8 | 0 | 0.043 (+2.4% / +5.8%) | 1.00 | 0.043 (+9.1% / +5.8%) | 0.0567 (0.0576 / 0.0572) | 0.0189 | 1.90 | 5231.7 |
| `r10_sealed_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/8 | 1/8 | 0 | 0.035 (+81.5% / -1.9%) | 1.00 | 0.036 (+80.9% / -5.2%) | 0.0040 (0.0181 / 0.0044) | 0.0269 | 1.03 | 2602.7 |
| `r10_sealed_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/8 | 0/8 | 0 | 0.123 (-37.0% / -27.1%) | 1.00 | 0.123 (-20.7% / -27.1%) | 0.3332 (0.3377 / 0.3322) | N/A | 1.17 | 738.3 |
| `r10_sealed_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/8 | 0/8 | 0 | 0.064 (-36.0% / -31.7%) | 0.88 | 0.064 (-36.0% / -31.7%) | 0.0056 (0.0058 / 0.0062) | 0.0306 | 1.02 | 1865.9 |
| `r10_sealed_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/8 | 0/8 | 0 | 0.241 (-2.9% / +1.2%) | 0.88 | 0.241 (-2.9% / +1.2%) | 0.3573 (0.3587 / 0.3673) | N/A | 1.15 | 746.2 |
| `r10_sealed_f5_negctrl_small_n_valid_rmst` | F5 | rmst | Y/N | 0/8 | 0/8 | 0 | 0.252 (-22.7% / -4.9%) | 1.00 | 0.252 (-22.7% / -4.9%) | 0.1007 (0.0977 / 0.0997) | 0.0562 | 1.08 | 74.6 |
| `r10_sealed_f5_pair_smooth_hte_underpowered` | F5 | cont | Y/N | 0/8 | 0/8 | 0 | 0.035 (+4.3% / -14.3%) | 0.88 | 0.054 (+3.4% / -3.4%) | 0.2462 (0.2580 / 0.2505) | N/A | 0.91 | 1978.1 |
| `r10_sealed_f5_pair_smooth_hte_powered` | F5 | cont | Y/Y | 0/8 | 8/8 | 0 | 0.055 (-10.8% / -3.2%) | 0.88 | 0.279 (-0.4% / +1.0%) | 0.2813 (0.2770 / 0.2853) | N/A | 1.00 | 1981.3 |
| `r10_sealed_f5_pair_tree_hte_underpowered` | F5 | cont | Y/N | 0/8 | 0/8 | 0 | 0.026 (+4.8% / +2.4%) | 1.00 | 0.055 (+2.8% / +1.4%) | 0.2034 (0.2551 / 0.2021) | N/A | 0.95 | 2297.7 |
| `r10_sealed_f5_pair_tree_hte_powered` | F5 | cont | Y/Y | 0/8 | 8/8 | 0 | 0.026 (-5.0% / -0.2%) | 0.88 | 0.256 (+5.7% / +1.0%) | 0.2542 (0.3102 / 0.2529) | N/A | 0.87 | 2250.0 |
| `r10_sealed_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/8 | 8/8 | 0 | 0.047 (+17.2% / +1.2%) | 0.75 | 0.282 (+4.5% / -0.6%) | 0.2210 (0.2519 / 0.2207) | N/A | 1.03 | 757.9 |
| `r10_sealed_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/8 | 8/8 | 0 | 0.062 (+1.6% / -6.3%) | 1.00 | 0.300 (+13.4% / +3.7%) | 0.0112 (0.0168 / 0.0114) | 0.0266 | 0.93 | 505.0 |
| `r10_sealed_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/8 | 8/8 | 0 | 0.039 (+16.4% / +1.9%) | 1.00 | 0.257 (+11.5% / -0.9%) | 0.0724 (0.0903 / 0.0737) | 0.0246 | 1.12 | 5083.4 |
