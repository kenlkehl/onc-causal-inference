# Historical Prior-Dev Backward-Regression Dashboard — `REVIEW_REQUIRED`

- **Diagnostic Status:** **`REVIEW_REQUIRED`**
- **Generated (UTC):** `2026-12-29T07:51:55Z`
- **Candidate Preset:** `round10_unified`
- **Reference Baselines:** `V35_BASE`, `round9_unified`
- **Approved Suites Evaluated (`*_dev` ONLY):** 7 (`adv_r1_dev, adv_r2_dev, adv_power_dev, adv_r3_dev, adv_r4_dev, adv_r5_dev, adv_r9_dev`)
- **Jobs Accounted:** `867 / 867` (errors=`0`, invalid=`0`)
- **Verified Sealed Jobs Executed:** **`0`** (hard-blocked `11` retired suites)
- **Pre-Registered Review Thresholds:** relative error increase `>5.0%`; rate drop `>5.0 pp`; calibration slope-error increase `>0.050` (boundary eps `1e-12`)

> **⚠️ HUMAN REVIEW REQUIRED:** Complete valid evidence detected **`87`** paired common-support regression(s) exceeding pre-registered review thresholds. Record explicit human disposition before approving pre-freeze unsealing.

## Flagged Regressions (>Threshold)

| Scope | Metric | Reference | Common n | Ref Value | Cand Value | Paired Delta |
|---|---|---|---:|---:|---:|---|
| `suite:adv_r1_dev` | Scaled ATE MAE | `round9_unified` | 35 | 0.0293 | 0.0317 | **+8.1% error** |
| `law:adv_r1_dev/adv03_cross_modal_3way_interaction_bin` | Scaled ATE MAE | `round9_unified` | 5 | 0.0270 | 0.0286 | **+6.0% error** |
| `law:adv_r1_dev/adv04_copy_forward_late_onset_text_bin` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0358 | 0.0434 | **+21.1% error** |
| `law:adv_r1_dev/adv04_copy_forward_late_onset_text_bin` | CATE Calibration Slope Error | `V35_BASE` | 1 | 0.1691 | 0.3599 | **+0.191 slope-err** |
| `law:adv_r1_dev/adv04_copy_forward_late_onset_text_bin` | Scaled ATE MAE | `round9_unified` | 5 | 0.0280 | 0.0434 | **+54.6% error** |
| `law:adv_r1_dev/adv07_outlier_artifacts_nonlinear_thresholds_cont` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0225 | 0.0403 | **+78.9% error** |
| `law:adv_r1_dev/adv07_outlier_artifacts_nonlinear_thresholds_cont` | Scaled Arm ECE | `V35_BASE` | 5 | 0.0534 | 0.0597 | **+12.0% error** |
| `law:adv_r1_dev/adv07_outlier_artifacts_nonlinear_thresholds_cont` | Scaled ATE MAE | `round9_unified` | 5 | 0.0304 | 0.0403 | **+32.6% error** |
| `law:adv_r1_dev/adv08_messy_multimodal_true_null_bin` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0439 | 0.0504 | **+14.6% error** |
| `law:adv_r1_dev/adv08_messy_multimodal_true_null_bin` | Scaled Arm ECE | `V35_BASE` | 5 | 0.0289 | 0.0330 | **+14.1% error** |
| `law:adv_r1_dev/adv08_messy_multimodal_true_null_bin` | Binary Excess Brier | `V35_BASE` | 5 | 0.0139 | 0.0149 | **+7.3% error** |
| `law:adv_r1_dev/adv08_messy_multimodal_true_null_bin` | Scaled ATE MAE | `round9_unified` | 5 | 0.0470 | 0.0504 | **+7.3% error** |
| `suite:adv_r2_dev` | 95% CI Coverage | `round9_unified` | 25 | 0.8800 | 0.8000 | **−8.0 pp** |
| `law:adv_r2_dev/r2_03_delayed_separation_nonlinear_rmst` | Scaled Arm ECE | `round9_unified` | 5 | 0.0204 | 0.0220 | **+7.9% error** |
| `law:adv_r2_dev/r2_04_prognostic_3way_copyforward_null_bin` | Scaled ATE MAE | `V35_BASE` | 5 | 0.1296 | 0.1399 | **+8.0% error** |
| `law:adv_r2_dev/r2_04_prognostic_3way_copyforward_null_bin` | Scaled ATE MAE | `round9_unified` | 5 | 0.1311 | 0.1399 | **+6.7% error** |
| `law:adv_r2_dev/r2_04_prognostic_3way_copyforward_null_bin` | 95% CI Coverage | `round9_unified` | 5 | 0.4000 | 0.0000 | **−40.0 pp** |
| `law:adv_r2_dev/r2_05_same_unit_prose_cross_modal_skew_cont` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0347 | 0.0394 | **+13.6% error** |
| `law:adv_r2_dev/r2_05_same_unit_prose_cross_modal_skew_cont` | Scaled PEHE | `V35_BASE` | 5 | 0.2894 | 0.3232 | **+11.7% error** |
| `law:adv_r2_dev/r2_05_same_unit_prose_cross_modal_skew_cont` | Scaled Arm RMSE | `V35_BASE` | 5 | 0.2272 | 0.2480 | **+9.1% error** |
| `law:adv_r2_dev/r2_05_same_unit_prose_cross_modal_skew_cont` | Scaled Arm ECE | `V35_BASE` | 5 | 0.0372 | 0.0446 | **+19.8% error** |
| `law:adv_r2_dev/r2_05_same_unit_prose_cross_modal_skew_cont` | Scaled Arm ECE | `round9_unified` | 5 | 0.0410 | 0.0446 | **+8.7% error** |
| `suite:adv_power_dev` | Scaled ATE MAE | `round9_unified` | 30 | 0.0415 | 0.0442 | **+6.7% error** |
| `law:adv_power_dev/pwr01a_cross_modal_3way_bin_underpowered` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0374 | 0.0430 | **+14.9% error** |
| `law:adv_power_dev/pwr01a_cross_modal_3way_bin_underpowered` | Binary Excess Brier | `V35_BASE` | 5 | 0.0142 | 0.0150 | **+5.9% error** |
| `law:adv_power_dev/pwr02a_messy_notes_cont_underpowered` | Scaled ATE MAE | `V35_BASE` | 5 | 0.1107 | 0.1232 | **+11.3% error** |
| `law:adv_power_dev/pwr02a_messy_notes_cont_underpowered` | Scaled ATE MAE | `round9_unified` | 5 | 0.1067 | 0.1232 | **+15.5% error** |
| `law:adv_power_dev/pwr02b_messy_notes_cont_powered` | Scaled ATE MAE | `round9_unified` | 5 | 0.0355 | 0.0418 | **+17.7% error** |
| `law:adv_power_dev/pwr03b_informative_rmst_powered` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0184 | 0.0208 | **+12.8% error** |
| `law:adv_power_dev/pwr03b_informative_rmst_powered` | Scaled PEHE | `V35_BASE` | 5 | 0.0867 | 0.0940 | **+8.4% error** |
| `law:adv_power_dev/pwr03b_informative_rmst_powered` | Scaled ATE MAE | `round9_unified` | 5 | 0.0166 | 0.0208 | **+25.1% error** |
| `law:adv_power_dev/pwr03b_informative_rmst_powered` | Scaled Arm ECE | `round9_unified` | 5 | 0.0202 | 0.0216 | **+6.7% error** |
| `law:adv_power_dev/pwr03b_informative_rmst_powered` | 95% CI Coverage | `round9_unified` | 5 | 1.0000 | 0.8000 | **−20.0 pp** |
| `law:adv_r3_dev/r3_02_unseen_site_copyforward_late_null_bin` | Scaled Arm ECE | `round9_unified` | 5 | 0.0333 | 0.0373 | **+12.0% error** |
| `law:adv_r3_dev/r3_03_partial_notes_informative_presence_cross_modal_bin` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0353 | 0.0387 | **+9.6% error** |
| `law:adv_r3_dev/r3_04_unseen_site_informative_rmst_multimodal` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0156 | 0.0178 | **+14.2% error** |
| `law:adv_r3_dev/r3_04_unseen_site_informative_rmst_multimodal` | CATE Calibration Slope Error | `V35_BASE` | 5 | 0.2888 | 0.4149 | **+0.126 slope-err** |
| `law:adv_r3_dev/r3_04_unseen_site_informative_rmst_multimodal` | Scaled ATE MAE | `round9_unified` | 5 | 0.0155 | 0.0178 | **+15.4% error** |
| `suite:adv_r5_dev` | Scaled ATE MAE | `round9_unified` | 30 | 0.0747 | 0.0795 | **+6.4% error** |
| `law:adv_r5_dev/r5_01_mod_align_renal_pro_null_cont` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0451 | 0.0824 | **+82.8% error** |
| `law:adv_r5_dev/r5_01_mod_align_renal_pro_null_cont` | 95% CI Coverage | `V35_BASE` | 5 | 0.8000 | 0.6000 | **−20.0 pp** |
| `law:adv_r5_dev/r5_01_mod_align_renal_pro_null_cont` | Scaled ATE MAE | `round9_unified` | 5 | 0.0473 | 0.0824 | **+74.3% error** |
| `law:adv_r5_dev/r5_01_mod_align_renal_pro_null_cont` | 95% CI Coverage | `round9_unified` | 5 | 0.8000 | 0.6000 | **−20.0 pp** |
| `law:adv_r5_dev/r5_06_imbalanced_bg_sparse_pos_ctrl_bin` | Scaled ATE MAE | `round9_unified` | 5 | 0.0170 | 0.0224 | **+31.4% error** |
| `law:adv_r5_dev/r5_07_partial_note_mar_hte_underpowered_cont` | CATE Calibration Slope Error | `round9_unified` | 1 | 0.0389 | 0.6933 | **+0.654 slope-err** |
| `law:adv_r5_dev/r5_08_partial_note_mar_hte_powered_cont` | Scaled ATE MAE | `V35_BASE` | 5 | 0.0405 | 0.0435 | **+7.2% error** |
| `law:adv_r5_dev/r5_08_partial_note_mar_hte_powered_cont` | Scaled Arm ECE | `V35_BASE` | 5 | 0.0669 | 0.0717 | **+7.2% error** |
| `law:adv_r5_dev/r5_08_partial_note_mar_hte_powered_cont` | Scaled Arm ECE | `round9_unified` | 5 | 0.0668 | 0.0717 | **+7.3% error** |
| `suite:adv_r9_dev` | Scaled ATE MAE | `round9_unified` | 84 | 0.0763 | 0.0833 | **+9.1% error** |
| `suite:adv_r9_dev` | Scaled Arm RMSE | `round9_unified` | 84 | 0.2578 | 0.2767 | **+7.3% error** |
| `suite:adv_r9_dev` | Scaled Arm ECE | `round9_unified` | 84 | 0.0965 | 0.1057 | **+9.5% error** |
| `law:adv_r9_dev/r9_dev_f1_crossing_rmst` | Scaled Arm ECE | `V35_BASE` | 4 | 0.0555 | 0.0612 | **+10.4% error** |
| `law:adv_r9_dev/r9_dev_f1_crossing_rmst` | CATE Calibration Slope Error | `V35_BASE` | 4 | 0.3184 | 0.4379 | **+0.119 slope-err** |
| `law:adv_r9_dev/r9_dev_f1_crossing_rmst` | Scaled ATE MAE | `round9_unified` | 4 | 0.0406 | 0.0528 | **+30.1% error** |
| `law:adv_r9_dev/r9_dev_f1_crossing_rmst` | Scaled Arm ECE | `round9_unified` | 4 | 0.0534 | 0.0612 | **+14.8% error** |
| `law:adv_r9_dev/r9_dev_f1_crossing_rmst` | CATE Calibration Slope Error | `round9_unified` | 4 | 0.2367 | 0.4379 | **+0.201 slope-err** |
| `law:adv_r9_dev/r9_dev_f1_skewed_bin` | Scaled ATE MAE | `V35_BASE` | 4 | 0.0363 | 0.0410 | **+12.7% error** |
| `law:adv_r9_dev/r9_dev_f1_skewed_bin` | Scaled ATE MAE | `round9_unified` | 4 | 0.0355 | 0.0410 | **+15.3% error** |
| `law:adv_r9_dev/r9_dev_f2_capture_shift_unseen` | Scaled Arm ECE | `V35_BASE` | 4 | 0.0646 | 0.0682 | **+5.5% error** |
| `law:adv_r9_dev/r9_dev_f2_capture_shift_unseen` | Scaled Arm ECE | `round9_unified` | 4 | 0.0627 | 0.0682 | **+8.8% error** |
| `law:adv_r9_dev/r9_dev_f2_whole_mod_mnar` | Scaled ATE MAE | `round9_unified` | 4 | 0.0236 | 0.0295 | **+24.8% error** |
| `law:adv_r9_dev/r9_dev_f3_numeric_notes` | Scaled PEHE | `round9_unified` | 4 | 0.4016 | 0.5740 | **+42.9% error** |
| `law:adv_r9_dev/r9_dev_f3_numeric_notes` | Scaled Arm RMSE | `round9_unified` | 4 | 0.3453 | 0.7798 | **+125.8% error** |
| `law:adv_r9_dev/r9_dev_f3_numeric_notes` | Scaled Arm ECE | `round9_unified` | 4 | 0.1372 | 0.3233 | **+135.6% error** |
| `law:adv_r9_dev/r9_dev_f3_numeric_notes` | CATE Calibration Slope Error | `round9_unified` | 4 | 0.3147 | 0.7038 | **+0.389 slope-err** |
| `law:adv_r9_dev/r9_dev_f4_ric_enc_text_null_cont` | Scaled Arm ECE | `V35_BASE` | 4 | 0.1442 | 0.2916 | **+102.2% error** |
| `law:adv_r9_dev/r9_dev_f4_ric_enc_text_null_cont` | 95% CI Coverage | `round9_unified` | 4 | 1.0000 | 0.7500 | **−25.0 pp** |
| `law:adv_r9_dev/r9_dev_f4_ric_multimodal_null_rmst` | Scaled Arm ECE | `round9_unified` | 4 | 0.0933 | 0.1078 | **+15.5% error** |
| `law:adv_r9_dev/r9_dev_f4_ric_note_lab_null_bin` | Scaled Arm ECE | `round9_unified` | 4 | 0.0892 | 0.1161 | **+30.1% error** |
| `law:adv_r9_dev/r9_dev_f4_ric_note_lab_null_bin` | 95% CI Coverage | `round9_unified` | 4 | 1.0000 | 0.7500 | **−25.0 pp** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_highdim_rct` | Scaled ATE MAE | `V35_BASE` | 4 | 0.0969 | 0.2029 | **+109.2% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_highdim_rct` | Scaled ATE MAE | `round9_unified` | 4 | 0.1567 | 0.2029 | **+29.5% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_highdim_strong_iv` | Scaled ATE MAE | `V35_BASE` | 4 | 0.1620 | 0.2131 | **+31.5% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_highdim_strong_iv` | Scaled Arm ECE | `V35_BASE` | 4 | 0.1370 | 0.1567 | **+14.4% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_small_n_valid` | Scaled ATE MAE | `round9_unified` | 4 | 0.2256 | 0.3250 | **+44.1% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_small_n_valid` | Scaled Arm ECE | `round9_unified` | 4 | 0.1475 | 0.1620 | **+9.9% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_supported_overlap` | Scaled ATE MAE | `V35_BASE` | 4 | 0.0589 | 0.0669 | **+13.6% error** |
| `law:adv_r9_dev/r9_dev_f5_negctrl_supported_overlap` | Scaled ATE MAE | `round9_unified` | 4 | 0.0635 | 0.0669 | **+5.5% error** |
| `law:adv_r9_dev/r9_dev_f5_pair_hte_powered` | Scaled ATE MAE | `V35_BASE` | 4 | 0.0402 | 0.0448 | **+11.6% error** |
| `law:adv_r9_dev/r9_dev_f5_pair_hte_powered` | Scaled PEHE | `V35_BASE` | 4 | 0.2585 | 0.2836 | **+9.7% error** |
| `law:adv_r9_dev/r9_dev_f5_pair_hte_powered` | CATE Calibration Slope Error | `V35_BASE` | 4 | 0.0831 | 0.1750 | **+0.092 slope-err** |
| `law:adv_r9_dev/r9_dev_f5_pair_hte_powered` | Scaled ATE MAE | `round9_unified` | 4 | 0.0374 | 0.0448 | **+19.8% error** |
| `law:adv_r9_dev/r9_dev_f5_pair_hte_powered` | CATE Calibration Slope Error | `round9_unified` | 4 | 0.0886 | 0.1750 | **+0.086 slope-err** |
| `law:adv_r9_dev/r9_dev_f6_wide_corr_bin` | Scaled ATE MAE | `round9_unified` | 4 | 0.0374 | 0.0424 | **+13.5% error** |
| `law:adv_r9_dev/r9_dev_f6_wide_corr_cont` | Scaled ATE MAE | `V35_BASE` | 4 | 0.0275 | 0.0369 | **+34.2% error** |
| `law:adv_r9_dev/r9_dev_f6_wide_corr_rmst` | Scaled Arm ECE | `V35_BASE` | 4 | 0.0488 | 0.0542 | **+11.0% error** |
| `law:adv_r9_dev/r9_dev_f6_wide_corr_rmst` | Scaled ATE MAE | `round9_unified` | 4 | 0.0507 | 0.0569 | **+12.2% error** |

## Paired Common-Support Suite Summary

### `round10_unified` vs `V35_BASE` (Paired Common-Support Draws)

| Suite | Common Draws (Laws) | Cand Rel | Ref Rel | ATE MAE Ref / Cand (↓) | Δ ATE | PEHE Ref / Cand (↓) | Δ PEHE | Arm RMSE Ref / Cand (↓) | Δ Arm RMSE | 95% Cov Ref / Cand (↑) | Δ Cov |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|
| `adv_r1_dev` | 35 (7) | 35/40 | 35/40 | 0.0316 / 0.0317 | +0.2% error | 0.1988 / 0.1966 (n=30) | −1.1% error | 0.1560 / 0.1550 | −0.7% error | 0.914 / 0.971 | +5.7 pp |
| `adv_r2_dev` | 25 (5) | 25/30 | 25/30 | 0.0468 / 0.0482 | +3.2% error | 0.1815 / 0.1769 (n=20) | −2.6% error | 0.1441 / 0.1429 | −0.8% error | 0.800 / 0.800 | 0.0 pp |
| `adv_power_dev` | 30 (6) | 30/30 | 30/30 | 0.0456 / 0.0442 | −3.0% error | 0.1465 / 0.1333 | −9.0% error | 0.1471 / 0.1256 | −14.6% error | 0.833 / 0.900 | +6.7 pp |
| `adv_r3_dev` | 20 (4) | 20/20 | 20/20 | 0.0612 / 0.0622 | +1.6% error | 0.2021 / 0.1959 (n=15) | −3.1% error | 0.1666 / 0.1546 | −7.2% error | 0.700 / 0.700 | 0.0 pp |
| `adv_r4_dev` | 15 (3) | 15/25 | 15/25 | 0.0945 / 0.0847 | −10.4% error | 0.1762 / 0.1685 (n=10) | −4.4% error | 0.1823 / 0.1736 | −4.8% error | 0.600 / 0.667 | +6.7 pp |
| `adv_r5_dev` | 30 (6) | 31/40 | 40/40 | 0.0774 / 0.0795 | +2.7% error | 0.2185 / 0.2121 (n=20) | −2.9% error | 0.2528 / 0.2471 | −2.3% error | 0.733 / 0.700 | −3.3 pp |
| `adv_r9_dev` | 84 (21) | 84/104 | 100/104 | 0.1800 / 0.0833 | −53.7% error | 0.4107 / 0.2907 (n=48) | −29.2% error | 0.3864 / 0.2767 | −28.4% error | 0.714 / 0.905 | +19.0 pp |

### `round10_unified` vs `round9_unified` (Paired Common-Support Draws)

| Suite | Common Draws (Laws) | Cand Rel | Ref Rel | ATE MAE Ref / Cand (↓) | Δ ATE | PEHE Ref / Cand (↓) | Δ PEHE | Arm RMSE Ref / Cand (↓) | Δ Arm RMSE | 95% Cov Ref / Cand (↑) | Δ Cov |
|---|---:|---:|---:|---:|---|---:|---|---:|---|---:|---|
| `adv_r1_dev` | 35 (7) | 35/40 | 35/40 | 0.0293 / 0.0317 | +8.1% error | 0.1989 / 0.1966 (n=30) | −1.2% error | 0.1572 / 0.1550 | −1.4% error | 0.971 / 0.971 | 0.0 pp |
| `adv_r2_dev` | 25 (5) | 25/30 | 25/30 | 0.0500 / 0.0482 | −3.5% error | 0.1850 / 0.1769 (n=20) | −4.4% error | 0.1451 / 0.1429 | −1.5% error | 0.880 / 0.800 | −8.0 pp |
| `adv_power_dev` | 30 (6) | 30/30 | 30/30 | 0.0415 / 0.0442 | +6.7% error | 0.1376 / 0.1333 | −3.2% error | 0.1279 / 0.1256 | −1.8% error | 0.933 / 0.900 | −3.3 pp |
| `adv_r3_dev` | 20 (4) | 20/20 | 20/20 | 0.0613 / 0.0622 | +1.3% error | 0.2022 / 0.1959 (n=15) | −3.1% error | 0.1591 / 0.1546 | −2.8% error | 0.700 / 0.700 | 0.0 pp |
| `adv_r4_dev` | 15 (3) | 15/25 | 15/25 | 0.0863 / 0.0847 | −1.9% error | 0.1772 / 0.1685 (n=10) | −4.9% error | 0.1762 / 0.1736 | −1.5% error | 0.667 / 0.667 | 0.0 pp |
| `adv_r5_dev` | 30 (6) | 31/40 | 35/40 | 0.0747 / 0.0795 | +6.4% error | 0.2150 / 0.2121 (n=20) | −1.4% error | 0.2493 / 0.2471 | −0.9% error | 0.733 / 0.700 | −3.3 pp |
| `adv_r9_dev` | 84 (21) | 84/104 | 84/104 | 0.0763 / 0.0833 | +9.1% error | 0.2816 / 0.2907 (n=48) | +3.2% error | 0.2578 / 0.2767 | +7.3% error | 0.917 / 0.905 | −1.2 pp |

## Explicitly Excluded Historical Rounds

- **`round6`:** No `get_*_dev_laws` suite exists (`adversarial_healthcare_r6_dgps.py` contains only permanently retired `adv_r6_sealed`).
- **`round7`:** No `get_*_dev_laws` suite exists (`adversarial_healthcare_r7_dgps.py` contains only permanently retired `adv_r7_sealed`; `scripts/swarm/round7_development.py` is a standalone synthetic contrast script rather than a comparable `RepeatedDrawLaw` suite).
- **`round8`:** No `get_*_dev_laws` suite exists (`adversarial_healthcare_r8_dgps.py` contains only permanently retired `adv_r8_sealed`; `scripts/swarm/round8_development.py` is a standalone encounter contrast script rather than a comparable `RepeatedDrawLaw` suite).
- **`round9_prose_stress_bank`:** Firewalled external prose stress bank (`adv_r9_prose_dev` / untouched `adv_r9_prose_sealed` on separate branch `swarm/r9-prose-rev4`), excluded from core synthetic prior-dev diagnostics.
