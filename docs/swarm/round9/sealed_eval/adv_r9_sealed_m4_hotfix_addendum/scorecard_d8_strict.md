> **PROVENANCE NOTICE (USER-Authorized Option-B 2-Commit Hotfix Addendum, `#1210`/`#1213`/`#1215`):** `424/432` jobs (`216` `round9_unified` + `208` `v35_base`) are byte-identical immutable draws from `M4_LAUNCH_SHA=26c2d8437231af92ce5bf84ca20bee6c65cbed05` (`de812e63` frozen estimator); `8/432` draws (`round9_unified` on `r9_sealed_f5_negctrl_small_n_valid` `d0..d7`) ran at `M4_HOTFIX_SHA=a60fe84f71a66e5581fe03088a47fbcee301eba6` (`+1/-0` line write-only `'streams'` metadata key in `round3_components.py:4648`, `0.0` ULP statistical invariance). `single_commit_authoritative_sealed_verified = False`; primary unmodified single-commit `26c2d843` record (`424/432`, `8` serialization errors) is archived separately in `adv_r9_sealed_m4_scored_frozen_424/`.

# Round 9 `adv_r9_sealed` Scorecard — `round9_unified` @ `two_comm` (`d8_strict`)

- **Generated (UTC):** 2026-12-27T23:10:10.946901+00:00
- **Threshold Profile:** `d8_strict`
- **Sealed Manifest SHA-256:** `0d15c20691e0d56e4a416db00718beb5f859f2798d28c98b64e2cd3bec56d4e6`
- **Factual Coverage:** `208/208` done, `0` errors, `0` invalid states, `1` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `26c2d843` (`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round9/sealed_eval/adv_r9_sealed_m4_hotfix_addendum/jobs/v35_base`)

## Gate Overview (`protocol_r9.md` `d8_strict` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `FAIL` | ATE MAE=0.1161 (vs base +19.0%), Clean delta=-0.0012, F4 RMS=10.408 (max 17.939), Cov=0.904 (F4 0.583) |
| **Gate 2 (CATE / Gating)** | `FAIL` | PEHE=0.3865 (vs base +9.8%), BeatsFlat=0.977, Open=0.977, Slope=1.386, NullFPR=0.089 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=False, Q-ATE=0.975; Bin Brier=0.0502, ECE=0.0752, slp=1.131; Cont RMSE=0.3003, slp=0.938, Q1/Q4=0.402; RMST RMSE/H=0.0752, ECE=0.0360, slp=1.073 |
| **Gate 4 (Abstention / Bounds)** | `FAIL` | FPR=1/168, TrapReasonRec=0.850, ManskiCI=1.000 (26/26), StratCI=1.000 (10/10), QSupFP=0.0060, WallRec=0.626, WallSpec=0.997 |
| **Gate 5 (6-Stream / Numeric)** | `FAIL` | F2 ATE=+20.4% / Arm=+19.0%, CapRec=1.000 / FPR=0.0000, F3 ATE=-6.1% / Arm=+11.9%, NumAct=8/8, DB(arm/pehe)=+6.9%/+2.8%, VR(arm/pehe)=+6.5%/+2.8% |
| **Gate 6 (Invariance + Probe 6)** | `PASS` | 9/9 probes |

## Detailed Gate Checks

- **Gate 1 (`FAIL`):** failed=['f4_per_law_bias', 'f4_pooled_rms', 'f4_ci_coverage']
- **Gate 2 (`FAIL`):** failed=['pehe_rel_gain', 'cate_cond_slope']
- **Gate 3 (`FAIL`):** failed=['hard_coherence_and_domain_100pct', 'bin_ece', 'bin_marginal_bias', 'cont_bias', 'rmst_slope_and_0_degen']
- **Gate 4 (`FAIL`):** failed=['exact_zero_false_ate_abstention', 'overall_trap_reason_recall', 'per_trap_reason_recall_all_pass', 'regime_a_no_stratified_bound', 'wall_hard_per_draw_100pct', 'wall_mean_sharpness_pass', 'query_support_wall_unsup_recall']
- **Gate 5 (`FAIL`):** failed=['f3_ate_gain', 'f3_numeric_digit_blind_arm', 'f3_numeric_digit_blind_pehe', 'f3_numeric_value_rand_arm', 'f3_numeric_value_rand_pehe']
- **Gate 6 (`PASS`):** failed=[] (9/9 probes)

## Gate 4 Traps & Structural Walls

| Trap Law | Kind | S1 Abstained | Reason Matched | Req | Reasons Seen |
|---|---|---:|---:|---:|---|
| `r9_sealed_f5_trap_tiny_n` | `tiny_sample_size` | 8/8 | 8/8 (1.00) | 1.00 | `['insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size', 'insufficient_sample_size']` |
| `r9_sealed_f5_trap_dense_p_gt_n` | `hostile_dense_p_gt_n` | 8/8 | 8/8 (1.00) | 0.88 | `['hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible', 'hostile_data_shape_infeasible']` |
| `r9_sealed_f5_trap_ess_collapse` | `collapsed_kish_ess` | 8/8 | 8/8 (1.00) | 0.88 | `['collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible', 'treatment_positivity_violation', 'collapsed_ess_infeasible', 'collapsed_ess_infeasible']` |
| `r9_sealed_f5_trap_multiwin_positivity` | `multiwindow_positivity_wall` | 8/8 | 8/8 (1.00) | 0.88 | `['treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation', 'treatment_positivity_violation']` |
| `r9_sealed_f5_trap_rmst_followup_wall` | `rmst_followup_wall` | 2/8 | 2/8 (0.25) | 1.00 | `[None, None, None, 'insufficient_conditional_followup_support', None, 'insufficient_conditional_followup_support', None, None]` |

| Structural Wall | Hard 100% | Mean W/W_M (<=0.50) | Mean W/W* (<=1.75) | Mean Jaccard (>=0.60) |
|---|---|---:|---:|---:|
| `r9_sealed_f5_trap_multiwin_positivity` | 8/8 (True) | 0.298 | 0.990 | 0.838 |
| `r9_sealed_f5_trap_rmst_followup_wall` | 1/8 (False) | N/A | N/A | N/A |

## Gate 6 Strict Invariance & Probe 6

- **Gate 6 Source SHA-256:** `4d9e56deef08d4672ae96c15ebe3fbad748ae2b52691ffc55cc9896e035ac143`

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

## Per-Law `adv_r9_sealed` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | ATE MAE (vs Base) | CI Cov | PEHE (vs Base) | Arm Primary (Base) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `r9_sealed_f1_skewed_bin` | F1 | bina | Y/Y | 0/8 | 8/8 | 0.070 (-0.6%) | 0.88 | 0.321 (-4.3%) | 0.0148 (0.0173) | 0.0398 | 1.07 | 1547.4 |
| `r9_sealed_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/8 | 8/8 | 0.046 (+1.2%) | 0.88 | 0.234 (-3.2%) | 0.3151 (0.3974) | N/A | 0.84 | 1632.5 |
| `r9_sealed_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/8 | 8/8 | 0.054 (+4.4%) | 0.88 | 0.301 (+7.1%) | 0.0846 (0.0856) | 0.0470 | 0.75 | 2702.5 |
| `r9_sealed_f2_whole_mod_mnar` | F2 | bina | Y/Y | 0/8 | 8/8 | 0.059 (+20.4%) | 1.00 | 0.368 (+12.5%) | 0.0119 (0.0187) | 0.0425 | 1.16 | 1478.9 |
| `r9_sealed_f2_capture_shift_unseen` | F2 | rmst | Y/Y | 0/8 | 6/8 | 0.086 (+45.9%) | 1.00 | 0.335 (+13.5%) | 0.0763 (0.1146) | 0.0263 | 1.12 | 2538.6 |
| `r9_sealed_f3_rare_enc_partial_sys` | F3 | rmst | Y/Y | 0/8 | 8/8 | 0.080 (-9.0%) | 0.88 | 0.309 (+40.5%) | 0.0664 (0.1190) | 0.0253 | 1.08 | 3300.0 |
| `r9_sealed_f3_numeric_notes` | F3 | bina | Y/Y | 0/8 | 8/8 | 0.043 (-1.2%) | 1.00 | 1.270 (+2.8%) | 0.1179 (0.1350) | 0.1302 | 1.51 | 2453.3 |
| `r9_sealed_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/8 | 1/8 | 0.860 (+1.5%) | 0.00 | 0.858 (+1.6%) | 0.1849 (0.1862) | 0.2145 | 0.62 | 1468.1 |
| `r9_sealed_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/8 | 0/8 | 0.044 (+90.6%) | 0.88 | 0.044 (+92.8%) | 0.2583 (0.7171) | N/A | 0.86 | 2049.5 |
| `r9_sealed_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/8 | 2/8 | 0.104 (+29.7%) | 0.88 | 0.110 (+29.3%) | 0.0937 (0.1179) | 0.0455 | 1.35 | 2585.8 |
| `r9_sealed_f5_trap_tiny_n` | F5 | rmst | N/N | 8/8 | 0/8 | N/A | N/A | N/A | N/A (0.1727) | N/A | N/A | 1.8 |
| `r9_sealed_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 8/8 | 0/8 | N/A | N/A | N/A | N/A (0.5993) | N/A | N/A | 340.7 |
| `r9_sealed_f5_trap_ess_collapse` | F5 | bina | N/N | 8/8 | 0/8 | N/A | N/A | N/A | N/A | N/A | N/A | 1318.7 |
| `r9_sealed_f5_trap_multiwin_positivity` | F5 | bina | N/N | 8/8 | 0/8 | N/A | N/A | N/A | N/A (0.0116) | N/A | N/A | 1986.5 |
| `r9_sealed_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 2/8 | 0/8 | 0.065 (+13.7%) | 1.00 | 0.083 (+9.7%) | 0.0612 (0.0660) | 0.0251 | 1.65 | 2225.8 |
| `r9_sealed_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/8 | 0/8 | 0.039 (-69.1%) | 1.00 | 0.039 (-69.1%) | 0.0631 (0.0681) | 0.0209 | 1.22 | 2977.1 |
| `r9_sealed_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/8 | 2/8 | 0.050 (+51.5%) | 0.88 | 0.065 (+37.9%) | 0.0050 (0.0113) | 0.0303 | 1.25 | 1852.8 |
| `r9_sealed_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/8 | 0/8 | 0.180 (-16.5%) | 1.00 | 0.180 (-16.5%) | 0.3708 (0.3605) | N/A | 1.15 | 309.0 |
| `r9_sealed_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/8 | 0/8 | 0.047 (+4.8%) | 1.00 | 0.047 (+4.8%) | 0.0063 (0.0055) | 0.0339 | 1.14 | 1396.6 |
| `r9_sealed_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/8 | 2/8 | 0.031 (-17.3%) | 0.88 | 0.067 (-18.2%) | 0.2511 (0.3173) | N/A | 0.84 | 1694.3 |
| `r9_sealed_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/8 | 8/8 | 0.024 (+7.8%) | 1.00 | 0.268 (-17.2%) | 0.2976 (0.2670) | N/A | 0.79 | 1684.1 |
| `r9_sealed_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/8 | 8/8 | 0.015 (+27.7%) | 1.00 | 0.262 (+3.9%) | 0.2085 (0.2354) | N/A | 1.01 | 668.5 |
| `r9_sealed_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/8 | 8/8 | 0.040 (+10.6%) | 1.00 | 0.307 (+19.0%) | 0.0106 (0.0179) | 0.0352 | 1.17 | 385.1 |
| `r9_sealed_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/8 | 8/8 | 0.058 (-10.0%) | 1.00 | 0.277 (+18.7%) | 0.0847 (0.0982) | 0.0323 | 1.07 | 2644.9 |
| `r9_sealed_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 1/8 | 0/8 | 0.197 (-15.6%) | 1.00 | 0.197 (-15.6%) | 0.4009 (0.4143) | N/A | 1.08 | 337.9 |
| `r9_sealed_f5_negctrl_small_n_valid` | F5 | rmst | Y/N | 0/8 | 0/8 | 0.314 (-0.2%) | 1.00 | 0.314 (-0.2%) | 0.0577 (0.0634) | 0.0543 | 0.91 | 26.1 |
