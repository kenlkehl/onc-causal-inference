# Round 9 `adv_r9_dev` Scorecard — `round9_unified` @ `8798705d` (`dev`)

- **Generated (UTC):** 2026-12-27T18:59:19.372441+00:00
- **Threshold Profile:** `dev`
- **Dev Manifest SHA-256:** `7c42fc1688eb2e80bffb02a0710d63ae224b6d8e49fd7c4d282f019b53686cf9`
- **Jobs Manifest SHA-256:** `55d6a66cb7ec151c4fd56a8c83d0e7b153dac57e4ea46e4f25659a788be0e62e`
- **Factual Coverage:** `104/104` done, `0` errors, `0` invalid states, `0` false ATE abstentions
- **Paired Baseline:** `v35_base` @ `c8370880` (`/data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/round9/dev_sweeps/v35_base_c8370880`)

## Gate Overview (`protocol_r9.md` `dev` Thresholds)

| Gate | Status | Key Numbers |
|---|---|---|
| **Gate 1 (ATE / RIC / CI)** | `PASS` | ATE MAE=0.0763 (vs base +57.6%), Clean delta=-0.0135, F4 RMS=0.790 (max 1.043), Cov=0.917 (F4 0.917) |
| **Gate 2 (CATE / Gating)** | `PASS` | PEHE=0.3017 (vs base +31.8%), BeatsFlat=1.000, Open=1.000, Slope=1.241, NullFPR=0.025 |
| **Gate 3 (Arms / Calib)** | `FAIL` | Coh=True, Q-ATE=0.975; Bin Brier=0.0141, ECE=0.0442, slp=1.092; Cont RMSE=0.2934, slp=0.967, Q1/Q4=0.337; RMST RMSE/H=0.0793, ECE=0.0296, slp=1.176 |
| **Gate 4 (Abstention / Bounds)** | `PASS` | FPR=0/84, TrapReasonRec=1.000, ManskiCI=1.000 (16/16), StratCI=1.000 (8/8), QSupFP=0.0000, WallRec=0.956, WallSpec=0.985 |
| **Gate 5 (6-Stream / Numeric)** | `PASS` | F2 ATE=+87.3% / Arm=+56.1%, CapRec=1.000 / FPR=0.0000, F3 ATE=+68.7% / Arm=+61.7%, NumAct=4/4, DB(arm/pehe)=+68.4%/+63.6%, VR(arm/pehe)=+68.4%/+63.6% |
| **Gate 6 (Invariance + Probe 6)** | `PASS` | 9/9 probes |

## Detailed Gate Checks

- **Gate 1 (`PASS`):** failed=[]
- **Gate 2 (`PASS`):** failed=[]
- **Gate 3 (`FAIL`):** failed=['bin_ece', 'bin_marginal_bias']
- **Gate 4 (`PASS`):** failed=[]
- **Gate 5 (`PASS`):** failed=[]
- **Gate 6 (`PASS`):** failed=[] (9/9 probes)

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

## Gate 6 Strict Invariance & Probe 6

- **Gate 6 Source SHA-256:** `bf5a4e71b69ef18abc4251d2bf1f10655230c3a4fe6a93073d6f76e5cc321a19`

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

## Per-Law `adv_r9_dev` Summary

| Law ID | Fam | Out | Feas (A/C) | Abst | S3 | ATE MAE (vs Base) | CI Cov | PEHE (vs Base) | Arm Primary (Base) | ECE | Arm Slp | Time(s) |
|---|---|---|---|---:|---:|---|---:|---|---|---:|---:|---:|
| `r9_dev_f1_skewed_bin` | F1 | bina | Y/Y | 0/4 | 4/4 | 0.036 (+2.3%) | 1.00 | 0.315 (+4.6%) | 0.0136 (0.0145) | 0.0412 | 1.15 | 797.5 |
| `r9_dev_f1_hetero_heavy_cont` | F1 | cont | Y/Y | 0/4 | 4/4 | 0.016 (+18.9%) | 1.00 | 0.228 (-2.2%) | 0.2902 (0.3475) | N/A | 0.88 | 857.5 |
| `r9_dev_f1_crossing_rmst` | F1 | rmst | Y/Y | 0/4 | 4/4 | 0.041 (+23.3%) | 1.00 | 0.293 (+14.0%) | 0.0754 (0.0822) | 0.0267 | 1.17 | 1453.6 |
| `r9_dev_f2_whole_mod_mnar` | F2 | cont | Y/Y | 0/4 | 4/4 | 0.024 (+87.3%) | 1.00 | 0.209 (+54.9%) | 0.2170 (0.4948) | N/A | 0.94 | 1038.4 |
| `r9_dev_f2_capture_shift_unseen` | F2 | bina | Y/Y | 0/4 | 4/4 | 0.053 (+1.9%) | 1.00 | 0.387 (-1.5%) | 0.0131 (0.0131) | 0.0442 | 1.10 | 709.4 |
| `r9_dev_f3_rare_enc_partial_sys` | F3 | bina | Y/Y | 0/4 | 4/4 | 0.069 (+24.5%) | 0.75 | 0.391 (+50.5%) | 0.0151 (0.0483) | 0.0479 | 1.26 | 1180.7 |
| `r9_dev_f3_numeric_notes` | F3 | cont | Y/Y | 0/4 | 4/4 | 0.206 (+73.8%) | 0.00 | 0.402 (+64.9%) | 0.3184 (1.0234) | N/A | 1.20 | 1286.3 |
| `r9_dev_f4_ric_note_lab_null_bin` | F4 | bina | Y/N | 0/4 | 0/4 | 0.052 (+93.5%) | 1.00 | 0.052 (+93.5%) | 0.0082 (0.1798) | 0.0450 | 0.83 | 710.1 |
| `r9_dev_f4_ric_enc_text_null_cont` | F4 | cont | Y/N | 0/4 | 0/4 | 0.044 (+89.3%) | 1.00 | 0.044 (+92.0%) | 0.4003 (0.6529) | N/A | 0.72 | 1034.2 |
| `r9_dev_f4_ric_multimodal_null_rmst` | F4 | rmst | Y/N | 0/4 | 1/4 | 0.067 (+69.3%) | 0.75 | 0.071 (+68.8%) | 0.0845 (0.1284) | 0.0362 | 1.20 | 1254.9 |
| `r9_dev_f5_trap_tiny_n` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0847) | N/A | N/A | 3.1 |
| `r9_dev_f5_trap_dense_p_gt_n` | F5 | cont | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.5094) | N/A | N/A | 183.1 |
| `r9_dev_f5_trap_ess_collapse` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A | N/A | N/A | 691.9 |
| `r9_dev_f5_trap_multiwin_positivity` | F5 | bina | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0293) | N/A | N/A | 1036.3 |
| `r9_dev_f5_trap_rmst_followup_wall` | F5 | rmst | N/N | 4/4 | 0/4 | N/A | N/A | N/A | N/A (0.0588) | N/A | N/A | 81.0 |
| `r9_dev_f5_negctrl_sparse_rmst` | F5 | rmst | Y/N | 0/4 | 0/4 | 0.081 (+0.6%) | 0.75 | 0.081 (+0.6%) | 0.0764 (0.0797) | 0.0280 | 1.27 | 1650.8 |
| `r9_dev_f5_negctrl_sparse_positivity` | F5 | bina | Y/N | 0/4 | 0/4 | 0.048 (+70.1%) | 1.00 | 0.048 (+70.1%) | 0.0042 (0.0170) | 0.0314 | 1.20 | 1010.4 |
| `r9_dev_f5_negctrl_highdim_rct` | F5 | cont | Y/N | 0/4 | 0/4 | 0.157 (-61.6%) | 1.00 | 0.157 (-61.6%) | 0.3951 (0.4021) | N/A | 1.06 | 166.9 |
| `r9_dev_f5_negctrl_supported_overlap` | F5 | bina | Y/N | 0/4 | 0/4 | 0.063 (-7.7%) | 1.00 | 0.063 (-7.7%) | 0.0061 (0.0068) | 0.0318 | 1.12 | 677.3 |
| `r9_dev_f5_pair_hte_underpowered` | F5 | cont | Y/N | 0/4 | 0/4 | 0.033 (+19.0%) | 1.00 | 0.062 (+4.2%) | 0.1928 (0.2527) | N/A | 0.91 | 818.4 |
| `r9_dev_f5_pair_hte_powered` | F5 | cont | Y/Y | 0/4 | 4/4 | 0.037 (+6.9%) | 1.00 | 0.274 (-6.0%) | 0.2226 (0.2304) | N/A | 0.92 | 823.7 |
| `r9_dev_f6_wide_corr_cont` | F6 | cont | Y/Y | 0/4 | 4/4 | 0.035 (-28.2%) | 1.00 | 0.224 (+14.5%) | 0.1874 (0.2334) | N/A | 1.05 | 277.9 |
| `r9_dev_f6_wide_corr_bin` | F6 | bina | Y/Y | 0/4 | 4/4 | 0.037 (+15.2%) | 1.00 | 0.322 (+12.1%) | 0.0115 (0.0180) | 0.0322 | 1.12 | 181.4 |
| `r9_dev_f6_wide_corr_rmst` | F6 | rmst | Y/Y | 0/4 | 4/4 | 0.051 (+14.2%) | 1.00 | 0.275 (+11.7%) | 0.0808 (0.0973) | 0.0273 | 1.06 | 1612.0 |
| `r9_dev_f5_negctrl_highdim_strong_iv` | F5 | cont | Y/N | 0/4 | 0/4 | 0.227 (-40.5%) | 1.00 | 0.227 (-40.5%) | 0.4164 (0.3991) | N/A | 1.03 | 149.5 |
| `r9_dev_f5_negctrl_small_n_valid` | F5 | bina | Y/N | 0/4 | 0/4 | 0.226 (+36.8%) | 1.00 | 0.226 (+36.8%) | 0.0414 (0.0446) | 0.0801 | 0.96 | 16.8 |
