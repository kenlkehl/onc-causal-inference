# Causal & Statistical Theory Notes (`causal-theorist`)

> **Scope & Provenance:** Read-only theoretical analysis of `oci/swarm_pipeline/` (`dd3ae76a` + live `D22-1`–`D22-6` diff) and `dev`-split benchmark artifacts (`results_*_dd3ae76a.json`). Zero edits to `oci/`, `benchmarks/`, `tests/`, `scripts/`, or Astra audit documents. Zero contact with any `sealed_eval` split (`R1 v2`, `R2 v2`, `Power v2`) or `/data1/ken/pcori_dev/fm_heldout/`.

---

## Memo #1 — Pre-Sweep Mathematical Assessment of Post-`D22` Roadmap (`2026-12-22`)

### Executive Summary: Ranked Leverage Before Launching Heavy GPU Sweeps

| Priority | Mechanism | What **Will** Move Metrics (Falsifiable Prediction) | What **Will Spin Wheels** |
|---|---|---|---|
| **1 (Highest)** | **Informative-Censoring RMST Product Bias** (`adv05` `-25d`, `pwr03b` `-11d`, `law06` `+22d`) | Fix collider/competing-risk `_fit_z` (`unified_v3.py:4282-4328`) with full-sample Nelson-Aalen martingale residuals ($M^T, M^C$); add nonlinear interaction + Poisson/cloglog offset + pooled-with-arm-interaction censoring candidate to `_ExactTimeRMSTArmModel`. **Predicts 50%–80% ATE bias reduction** on `adv05`, `pwr03b`, `law06`. | Swapping one-step AIPCW + `_tmle_arm_exact` for longitudinal hazard-fluctuated TMLE *without* upgrading $(\hat S, \hat G)$ (`< 20%` bias reduction). Also: `D22-4` fixes MIL Stage B only, NOT outer-OOF RMST ATE bias. |
| **2 (High)** | **MIL Feature Concatenation vs SuperLearner Stacking** (`t2_6L` `17/49` vs `t2_f0`; `aml02_null` `prop_r2 0.139→0.049`; `t1_rmst_long` `36.7→50.8`) | Move MIL `(e, mu0, mu1, eff)` to **prediction-level SuperLearner base learners** while **keeping frozen `text_embed_*` active** (stop `mil_replace_note_embedder=True`); only expose compressed bottleneck `b` as an *independently penalized* block (never sharing $\lambda$ with calibrated predictions). **Predicts:** eliminates `aml02_null`/`t1_rmst_long`/`r2_01` regressions, cuts MIL runtime `2–3×`, preserves `pwr02b` nonlinear HTE. | Full 6-layer BERT unfreezing (~10.6M params) at `n=600..1600` (`n_grad=130..680`, `n_es=19..37`) — variance-dominated except on high-approximation-gap real notes at $n \ge 2000$ (`hnscc01`). Dropping `b16` while still replacing frozen embeddings fixes `r2_01` but regresses notes-only `pwr02b`. |
| **3 (High)** | **`r2_04` 3-Way Cross-Modal Null Confounding** (`+0.135..+0.171` at `n=750`, oracle AIPW `-0.012 ± 0.031`) | Add **pooled S-learner outcome candidates** (`m_block_pool`, `m_lgb_pool` on full $n_{\text{tr}}$) + **depth-5 regularized trees** + copy-forward sentence deduplication inside frozen embeddings. **Predicts:** cuts `r2_04` bias roughly in half (`~+0.05..+0.08` at `n=750`; `< +0.04` at `n=2000`), while `~0.04–0.07` remains irreducible at `n=750` unless latent flare $R^2 > 0.85$. | Expecting **`D22-1` alone** to fix `r2_04` (`< 0.02` bias change on full multimodal runs because `p_compact > 64` already compressed `Xc_tr_nl` to `32` cols so `scan_idx == 0..31`, and zero-marginal `X1` still misses 1D+2-way pre-screening + `max_depth=3` trees). |
| **4 (Medium)** | **HTE Power & CATE Gate Calibration** (`D22-5` subfolds, `arms_ok` cliff on `r2_01`, `lawT2` null) | Keep `underpowered_hte` / `null` gate thresholds intact (null FWER $\ll 0.02$ when nuisances are consistent). Relax `arms_ok` from `1.0 * se_a` (`16%/arm` false-veto rate!) to `1.96 * se_a`, and allow continuous post-gate R-loss amplitude $\hat\alpha_R$ once `any_gate_passed`. Watch for slight `D22-5` power attenuation on `n=700..800` borderline laws due to `n_tr/6` `mode="small"` subfold nuisances. | Relaxing `z_margin` (`t_{0.95}`) or removing `orth_ok` (would break `0/24` underpowered safety and worsen `lawT2` confounded-null false opens). |

---

### 1. Informative-Censoring RMST ATE Bias (`adv05`, `pwr03b`, `law06`)

#### 1.1 Exact Semiparametric Remainder Decomposition
Let $Y^* = \min(T, H)$, $S_a(u\mid x) = P(T(a)>u\mid x)$, $G_a(u\mid x) = P(C(a)\ge u\mid x)$, $\mu_a(x) = \int_0^H S_a(u\mid x)\,du$, and $m_a(u\mid x) = E[Y^*\mid T(a)>u, x] = u + \frac{1}{S_a(u\mid x)}\int_u^H S_a(v\mid x)\,dv$.

Using $\frac{d}{du}\hat m_a(u\mid x) = \hat h_a(u\mid x)(\hat m_a(u\mid x) - u)$ and integration by parts, the Robins-Rotnitzky AIPCW pseudo-outcome computed in `_ExactTimeRMSTArmModel._predict_mu_and_pseudo_chunk` (`unified_v3.py:5270-5340`) is **algebraically identical** to the continuous-time event-martingale EIF augmentation:
$$
Y_a^{\text{RR}}(\hat S_a, \hat G_a) - \hat\mu_a(X) = -\int_0^H \frac{\hat m_a(u\mid X) - u}{G_{\text{eff},a}(u^-\mid X)}\, d\hat M_a^T(u\mid X),
$$
where $G_{\text{eff},a} = \max(\hat G_a, \eta_g)$ ($\eta_g = 0.03$) and `h_ce_use` enforces the discrete telescoping identity $1/G_{\text{eff}}(u) - 1/G_{\text{eff}}(u^-) = h_{\text{ce,eff}}(u)/G_{\text{eff}}(u)$.

Taking conditional expectations under coarsening at random ($T \perp\!\!\!\perp C \mid X, A$) and combining with outer cross-fitted treatment targeting yields the **exact arm-$a$ second-order bias**:
$$
\begin{aligned}
\text{Bias}(\hat\psi_a)
&= \underbrace{E\!\left[\left(\frac{e_a(X)}{\hat e_a(X)} - 1\right)\big(\mu_a(X) - \hat\mu_a(X)\big)\right]}_{\text{(I) Treatment-confounding product bias}} \\
&\quad + \underbrace{E\!\left[\frac{e_a(X)}{\hat e_a(X)} \int_0^H S_a(u\mid X)\big(m_a(u\mid X) - \hat m_a(u\mid X)\big)\,\frac{G_a(u^-\mid X)}{G_{\text{eff},a}(u\mid X)}\,\big(d\hat\Lambda_{\text{eff},a}^C(u\mid X) - d\Lambda_a^C(u\mid X)\big)\right]}_{\text{(II) Censoring}\times\text{Survival product bias } + \text{ (III) } \eta_g\text{-floor truncation bias}}.
\end{aligned}
$$

#### 1.2 Why the Bias Sign Always Opposes True ATE Across All 3 Laws
Under $\text{corr}(\eta_{\text{ev}}, \eta_{\text{ce}}) = +0.744 > 0$, regularization/underfitting shrinks both $\hat S_a$ and $\hat G_a$ toward marginal survival:
- **High-risk patients** ($\eta_{\text{ev}}, \eta_{\text{ce}} > 0$): $\hat m_a > m_a \implies (m_a - \hat m_a) < 0$ AND $d\hat\Lambda_a^C < d\Lambda_a^C \implies (d\hat\Lambda_a^C - d\Lambda_a^C) < 0$. Product: $(-)\times(-) > 0$.
- **Low-risk patients** ($\eta_{\text{ev}}, \eta_{\text{ce}} < 0$): $(+)\times(+) > 0$.
- Both tails contribute **strictly positive** upward survival bias $\text{Bias}(\hat\psi_a) > 0$, proportional to the arm's failure/censoring hazard dispersion! Thus the worse-prognosis / higher-censoring arm is systematically overestimated MORE than the healthier arm, biasing $\hat\psi_1 - \hat\psi_0$ **opposite to the true ATE**:
  - `adv05` (`n=650`): true `+10.50d`, pred `-12.25..-15.45d` (**bias `-23..-26d`**, `prop_r2=0.85..0.89`).
  - `pwr03b` (`n=1600`): true `+12.36d`, pred `-0.58..+3.73d` (**bias `-9..-13d`**, despite `prop_r2=0.955`, `mu0_r=0.97`, `mu1_r=0.95`!).
  - `law06` (`rd_l06`, `n=600`): true `-7.82d`, pred `+13.29..+14.39d` (**bias `+21..+22d`**, despite `prop_r2=0.966`, `bal_smd=0.081`!).

Because `pwr03b` and `law06` have `prop_r2 >= 0.955` and `bal_smd = 0.081`, Term (I) is negligible; **Term (II) dominates**.

#### 1.3 Exact Code-Level Root Causes in `_ExactTimeRMSTArmModel` (`unified_v3.py:4245-5385`)
1. **Collider & competing-risks bias in `_fit_z` (`L4282-4328`):**
   - Event projection (`is_censor=False`): fits `jb_1, jb_2` and screens `max_cols=24` **strictly on uncensored rows** `unc = (ev == 1) | (t_norm >= 1.0)`. Conditioning on $C \ge \min(T, H)$ under $\text{corr}(\eta_{\text{ev}}, \eta_{\text{ce}}) = +0.744$ drops high-risk survivors while retaining early failures — textbook collider bias on the ONLY pathway from high-dim text blocks into `_ExactTimeRMSTArmModel`.
   - Censoring projection (`is_censor=True`): regresses `jb_1` on the **competing-risks subdistribution** `is_ce = (ev == 0) & (t_norm < 1.0)` ($\mathbb{I}(C < T \wedge H)$) and `jb_2` on `no_ev = (ev == 0)`. Under $+0.744$ correlation, high-$\eta_{\text{ce}}$ patients fail before censoring, attenuating/distorting `Z_ce` screening. (Note: `D22-4` just fixed this exact pathology inside `neural_mil.py` via censoring martingale residuals `M_i^C`, but `_ExactTimeRMSTArmModel._fit_z` still uses raw `unc` / `is_ce`!)
2. **Starved hazard library + split-arm small-$n$ censoring shrinkage (`L4660-4980`):**
   - For `adv05` (`n=650`), outer fold $n_{\text{tr}}=520 \implies n_{\text{arm}} \approx 260 \implies$ 2-fold hazard CV has only $n_{\text{itr}} \approx 130$ rows ($\sim 40$–$60$ censoring events).
   - Unlike binary/continuous nuisances (8–11 families), `_ExactTimeRMSTArmModel` fits ONLY `(KM, linear L2-Cox PH, linear L2-Cox Non-PH, shallow 10-bin depth-3 LGB with reg_lambda~14.5)` on 26d `Z` — **no** 2-way interactions/splines, **no** kernel/MLP, **no** full-block L1/CoxNet, **no** `log(dt)` offset in LGB, and **no** pooled-across-arms censoring candidate to share statistical strength across arms.
3. **One-step AIPCW + `_tmle_arm_exact` vs Longitudinal Hazard-Fluctuated Survival TMLE:**
   - `_tmle_arm_exact` (`L5387`) only fluctuates $\hat\mu_a(X)$ cross-sectionally against $1/\hat e_a(X)$; it never fluctuates $\hat h_a(u\mid X)$ along the survival clever covariate $H_a(u, X) = -\frac{\mathbb{I}(A=a)}{\hat e_a(X)\hat G_a(u^-\mid X)}(\hat m_a(u\mid X) - u)$.
   - **Critical theoretical distinction:** Both cross-fitted one-step AIPCW and longitudinal hazard-fluctuated survival TMLE share the **exact same second-order remainder $R_2$**! Hazard TMLE improves finite-sample stability (guarantees $\hat S^* \in [0, 1]$ when $Y^{\text{RR}}$ exits $[0, 1]$ under small $\hat G$), **but CANNOT remove Term (II) when $\hat S$ and $\hat G$ remain underfit**.

#### 1.4 Concrete Falsifiable Predictions & Recommended Upgrade
- **Prediction 1A:** Replacing `_tmle_arm_exact` with hazard-fluctuated survival TMLE *alone* (keeping current `_fit_z` and 4-model hazard library) removes **`< 20%`** of `adv05`/`pwr03b`/`law06` ATE bias.
- **Prediction 1B:** Replacing `_fit_z` with **exact risk-set Nelson-Aalen martingale residual projections/screening** ($M_i^T = N_i^T - \hat\Lambda_0^T(\tilde T_i)$, $M_i^C = N_i^C - \hat\Lambda_0^C(\tilde T_i)$ on ALL $n_{\text{arm}}$ rows — exact Cox score at $\beta=0$), adding **2-way interaction Cox + Poisson/cloglog exposure-offset (`init_score=log(dt)`) LGB** to both $\hat S$ and $\hat G$, and adding a **pooled-with-arm-interaction censoring candidate $\hat G(u\mid X, A)$** inside CV will remove **50%–80%** of `adv05`/`pwr03b`/`law06` ATE bias (moving `adv05` from `-14d` to `~0..+8d` with CI coverage `>= 75%`, `pwr03b` from `+1d` to `~+8..+12d`, `law06` from `+14d` to `~-3..-9d`).
- **Prediction 1C (Fast dev diagnostic before editing):** On `pwr03b d0` (which already carries exact `true_g_obs_ctx` on `OracleTruth.metadata`!), substituting ONLY $\hat G \to G_{\text{true}}$ will drop ATE bias from `-11.9d` to `within ±3.5d` (`< 0.5 SE`).

---

### 2. MIL Representation vs Prediction-Level Stacking & 6-Layer Unfreezing

#### 2.1 Why 6-Layer Unfreezing Loses `32/49` at `n = 600..1800`
Trace the exact training sample size inside `fit_transform_fold_mil` (`neural_mil.py:2934-3270`):
- Outer fold: $n_{\text{tr}} = 0.80\,n$.
- `Z_tr` OOF units (`M_in = 3`, `80/10/10` split into `grad/es_a/es_b`): $n_{\text{grad}} = 0.427\,n$, $n_{\text{es}} = 0.053\,n$.
- `inner_fold_bundles` (`L3115`, single-fold units $f_u$): **$n_{\text{grad}} = 0.213\,n$, $n_{\text{es}} = 0.027\,n$**!
  - At `n=700` (`r2_01`): `n_grad = 149` (~75/arm!), **`n_es = 19` patients**!
  - At `n=1600` (`pwr02b`): `n_grad = 341`, `n_es = 43`!

`UnfrozenTinyOncBertNuisanceMIL(unfreeze_layers=6)` optimizes **~10.6M parameters** (all 6 transformer blocks of 384d BERT) against early-stopping loss estimated on **19–43 patients** (where validation BCE SE is `0.08–0.15` vs `patience` threshold `1e-4`!). By excess-risk decomposition:
$$
\mathcal{R}(\hat f_{6\text{L}}) - \mathcal{R}(\hat f_{\text{frozen}}) = \underbrace{\big[\mathcal{E}_{\text{approx}}(6\text{L}) - \mathcal{E}_{\text{approx}}(\text{frozen})\big]}_{\le 0} + \underbrace{\big[\mathcal{E}_{\text{est}}(p_{\text{eff},6\text{L}}, n_{\text{grad}}, n_{\text{es}}) - \mathcal{E}_{\text{est}}(p_{\text{eff},\text{frozen}}, n_{\text{grad}}, n_{\text{es}})\big]}_{> 0}.
$$
- On synthetic/templated benchmarks at `n = 450..1800`, frozen embeddings + `SharpTopKMILBackbone` (~50k params) already achieve small approximation error ($R^2 \approx 0.85$–$0.95$), so the variance penalty strictly dominates (`t2_6L` loses `32/49`).
- **Necessary & sufficient regime for unfreezing to beat frozen at `n = 600..2000`:** (i) large frozen approximation gap $\Delta\mathcal{E}_{\text{approx}} \gg \sqrt{d_{\text{eff}} / n_{\text{grad}}}$ (true compositional syntax in messy real clinical notes like `hnscc01` at `n=2000`), AND (ii) **drastically lower effective DOF** (top 1–2 layers or rank-4/8 LoRA with L2-SP anchor $\|\theta - \theta_0\|_2^2$), NOT full 6-layer unfreezing on 150-row inner folds!

#### 2.2 Semiparametric Comparison of Architectures `(a)` vs `(b)` vs `(c)` vs `(c+)`

| Architecture | Mathematical Mechanism | Concrete Falsifiable Predictions |
|---|---|---|
| **(a) Current: Concatenate 30d MIL (`14` named + `16` `b`) & replace `text_embed_*`** | 1. Shares ONE $\lambda_{\text{mil}}$ in `_fit_joint_block_ridge` across calibrated preds and noisy `b00..b15` (small $\lambda$ under-regularizes `b16`).<br>2. Inflates R-loss DOF $\text{tr}(X_W(X_W^\top X_W + \lambda I)^{-1}X_W^\top)$ where effective SNR is $4\times$–$10\times$ lower ($\text{Var}(A\mid X) \le 0.25$).<br>3. Steals `8–12` of `max_k=32` nonlinear screen slots, crowding out `manual`/`ts`.<br>4. Deleting frozen `text_embed_*` throws away label-free full-$n_{\text{tr}}$ representations (`t1_rmst_long`: `36.7→50.8`!). | Explains ALL observed failures: `aml02_null` `prop_r2` drop `0.139→0.049`, `r2_01` `0.105→0.155`, `t1_rmst_long` `36.7→50.8`, while helping notes-only `pwr02b` (`0.482`) where `b16` retains multi-concept interactions. |
| **(b) 4-col calibrated OOF MIL preds ONLY (still replacing `text_embed_*`)** | Removes 10 collinear branch cols + 16 noisy `b` cols, cutting R-loss DOF & crowding. **BUT** collapses a $K$-concept clinical state to scalar summaries; downstream nonlinear learners cannot form within-note ($c_1 \cdot c_2$) or cross-modal ($c_{\text{text}} \cdot X_{\text{tab}}$) CATE interactions when Stage B MIL didn't see $X_{\text{tab}}$ or underfit at $n_{\text{grad}} = 0.427n$. | **Predicts:** improves `r2_01` (`0.155→~0.145`) and `aml02_null` (`prop_r2` partially recovers), **but regresses on notes-only `pwr02b`** (`0.482→~0.61+`, already observed with 14-col named-only: `0.616`!) and **still loses on `t1_rmst_long`**. |
| **(c) Pure prediction-level SuperLearner base learner (keeping frozen `text_embed_*`!)** | By the SuperLearner Oracle Inequality (van der Laan et al. 2007), adding MIL as 1 base candidate adds excess risk only $O(\frac{\log(M+1)}{n})$: when MIL is noisy (`aml02_null`, `dlbcl01`), simplex weight $w_{\text{mil}} \to 0$ automatically; **zero** feature crowding, **zero** R-loss DOF inflation, **zero** `single_fold_bundles` needed (`2–3×` faster!). Limitation: additive combination only — cannot build $X_{\text{tab}} \times c_{\text{mil}}$ interactions beyond what frozen `text_embed_*` + `text_svd` + `NumKM` already provide. | **Predicts:** `aml02_null` `prop_r2` returns to `>= 0.139`; `t1_rmst_long` returns to `~36.7`; `r2_01` improves to `<= 0.115`; **never worse than `default` beyond noise** on any null/weak-text cohort; matches or beats `(a)` on 40+/49 cases at `~2.5×` lower MIL compute! |
| **(c+) Recommended Hybrid** | Use **(c)** (prediction-level SuperLearner stacking + **keep frozen `text_embed_*` active**) for all nuisances & CATE, PLUS optionally expose a tiny **separately penalized** `neural_mil_repr` block (top-6 SVD of `b` orthogonalized against `(e_mil, mu0_mil, mu1_mil)` on `tr`, own $\lambda_{\text{repr}}$ in `ExactJointBlockRidge`, capped at `<= 4` screen slots) strictly when multimodal frozen embeddings miss multi-concept interactions (e.g., notes-only `pwr02b`, `hnscc01`). | Strictly dominates `(a)` and `(b)`: Oracle-inequality safety on `aml02_null`/`dlbcl01`/`r2_01`/`t1_rmst_long` AND retains `pwr02b` (`~0.48`) & `hnscc01` (`~0.10`) gains. |

---

### 3. `r2_04` Exact-Null Finite-Sample Confounding (`+0.135..+0.171` at `n=750`)

#### 3.1 Exact Double-Robustness Product Bias & Minimax Floor
Under exact null ($\mu_1 = \mu_0 = m$), with shared 3-way cross-modal confounder $h_3(X)$ ($\text{SD}(h_3) = 0.907$, `response_to_astra:45`):
$$
\text{Bias}(\hat\psi) = E\!\left[(\hat e - e)\left(\frac{\hat\mu_1 - m}{\hat e} + \frac{\hat\mu_0 - m}{1-\hat e}\right)\right] \approx \beta_e\beta_m \, E\!\left[\frac{e(1-e)}{\hat e(1-\hat e)}\, m(1-m)\, \big(h_3(X) - \hat h_3(X)\big)^2\right].
$$
Because $\beta_e \beta_m > 0$ (same-sign confounding), **every unit of unrecovered variance $\Delta h_3^2$ adds strictly positive bias with zero cancellation**. Astra §5.4 directly measured this product term at `+0.132..+0.157` across draws 0–3 (vs actual pipeline `+0.090..+0.173`, oracle AIPW `-0.012 ± 0.031`).

#### 3.2 Why `D22-1` Alone Will Barely Move `r2_04`
Check the exact code path (`unified_v3.py:6341, 6455`):
1. **`p_compact > 64` already bypassed the index bug:** On full multimodal `r2_04` (~170 features), `v33_deep and Xc_tr.shape[1] > 64` runs `_modality_balanced_screen_cols(..., max_k=32)`, so `Xc_tr_nl` ALREADY had width `<= 32` and `scan_idx == np.arange(d_s)` was already the identity map! (`D22-1`'s index shift only fired in the `33 <= p_compact <= 64` window.)
2. **Zero-marginal blind spot:** `r2_04`'s 3-way interaction involves a zero-marginal covariate `X1` (`honesty_guard_log.md:455`) + longitudinal + deduplicated late-flare text (`text_svd__novel_03`, `|r|=0.369`). Pre-screening (`_interaction_augmented_scores(..., include_3way=False)` -> `max_k=32` -> `D22-1`'s `max_scan=16`) uses ONLY 1D + 2-way scores to pick the 16 candidates; a pure 3-way factor with zero 1D and zero 2-way signal is dropped before `_scan_3way_triples` runs!
3. **Depth-3 trees + confounded split-arm $n/2$ outcome fits:** `e_lgb`/`m_lgb` are hardcoded to `max_depth=3, num_leaves=7` (`L2786`), which cannot accurately partition a continuous 3-way cross-modal interaction. Worse, fitting $\hat\mu_0, \hat\mu_1$ strictly on separate arms halves $n_{\text{tr}} = 600 \to 300$ per arm AND suffers support depletion at opposite ends of $h_3(X)$ under strong confounding!
4. **Finite-sample minimax floor at `n = 750, p = 170`:**
   - Combinatorial triple search over $\binom{170}{3} \approx 8.0 \times 10^5$ has minimax correlation threshold $\sqrt{2\log\binom{170}{3}/750} \approx 0.19$.
   - Even with **noise-free oracle logits** (`response_to_astra:54`), copy-forward text dilution leaves `~25–30%` of confounding logit variance unrecovered at `n=750`, implying an irreducible representation-limited product-bias floor of `~+0.05..+0.08` unless copy-forward text deduplication improves latent flare recovery!

#### 3.3 Falsifiable Predictions for `r2_04`
- **Prediction 3A (`D22-1` alone):** `r2_04` ATE bias moves by **`< 0.02`** (remains `+0.12..+0.16`, `cov0 = False`).
- **Prediction 3B (Principled general nuisance upgrades — zero `r2_04` hacks):**
  1. Add **pooled S-learner outcome candidates** (`m_block_pool`, `m_lgb_pool` on `(X, A)` using all $n_{\text{tr}}$ rows) into `_fit_arm_outcome_models_set`'s inner-CV simplex (automatically weighted up when shared confounding dominates HTE, zero harm when HTE is strong).
  2. Add a **depth-5 regularized tree candidate** (`max_depth=5, num_leaves=15`, stronger `min_child_samples`/`reg_lambda`) to propensity & outcome libraries.
  3. Add **row-independent cross-visit sentence deduplication** inside `FrozenClinicalNoteEmbedder` (general copy-forward EHR hygiene, lifting `text_embed_sem` from `R^2=0.028` toward `text_svd__novel`'s signal).
  - **Predicted impact:** Cuts `r2_04` ATE bias from `+0.15` to **`~+0.05..+0.08` at `n=750`** (borderline `~50%` coverage due to the finite-sample floor) and **`< +0.035` at `n=2000`** (`>= 85%` coverage).

---

### 4. HTE Power & CATE Gate Calibration (`D22-1`–`D22-6` & Planned Optimizations)

#### 4.1 Null & Underpowered Safety of Current Dual Gate
In `_select_deployed_rule_oof` (`unified_v3.py:6154-6280`), expanding paired R-loss around $\alpha = 0$ gives:
$$
L_R(0) - L_R(\alpha) = 2\alpha W R_0 \hat\delta - \alpha^2 W^2 \hat\delta^2.
$$
Under consistent nuisances ($E[W R_0 \mid X] = 0$), the negative quadratic term $-\alpha^2 E[W^2 \hat\delta^2] < 0$ plus Stage 5's unpenalized `null_anchor` makes the effective null FWER **$\ll 0.02$** (`0/24` on `underpowered_hte`, `0/16` on `r2_04`/`adv08`).
- **Only threat to null specificity:** Severe simultaneous propensity AND prognosis failure (`lawT2`: `prop_r2 <= 0`, `mu_r ~ 0.1`), where $E[W R_0 \mid X] = (e-\hat e)(m-\hat m) \ne 0$ mimics a CATE and passes both factual loss and `orth_ok` (`0.5 * 1.645 = 0.823`). This is **NOT** caused by `D22-1`–`D22-6`, and is already suppressed when nuisances are regularized.

#### 4.2 Two Concrete Gate/Power Effects to Watch in `D22-1`–`D22-6` & Next Iteration
1. **`D22-5` subfold nuisance attenuation (`unified_v3.py:8145-8365`):**
   - `_fit_subfold_str_nuisances` now fits Stage 5 subfold nuisances on `n_tr / 6` rows (`0.133 n`, e.g., **93 rows total / ~46 per arm at `n=700`**!) using `mode="small"` only.
   - While final `w_cate_k` (`L8476`) still uses full-$n_{\text{tr}}$ `c_in_base`, `d_in_nested_v34` (which sets `t_het_in` and `gamma_eb_in`!) uses `w_m` fitted on those noisier `n/6` subfold experts.
   - **Falsifiable Prediction 4A:** Zero threat to `underpowered_hte` or `null` (strictly *more* conservative!), minimal impact on strong `adequately_powered_hte` (`pwr01b`/`pwr02b`/`pwr03b`, $Z_R = 16$–$18$), **but expect slight power loss (`+0.01..+0.03` PEHE or occasional `gamma_eb_in == 0` fold collapse)** on borderline moderate-$n$ powered laws (`r2_01 d1`, `adv04`, `t1_rmst_long`).
2. **Power left on the table by `arms_ok` (`1.0 * se_a`) & coarse `alpha` grid (`{0.25, 0.5, 0.75, 1.0}`):**
   - `unified_v3.py:6236` vetoes any $\alpha$ where **either** arm degrades by `> 1.0 * se_a`. On a binary study where one arm is already near-saturated (e.g., `r2_01 d0` where `t2_6L` has `mu1_r = 0.993` and best `ite_r = 0.915`!), a `1.0 * se_a` cutoff has a **15.9% one-sided false-veto rate on the saturated arm**, explaining why `t2_6L` was forced down to `alpha = 0.25` (`PEHE = 0.179` vs `default` `0.105` at `alpha = 1.0`)!
   - **Falsifiable Prediction 4B (Zero-risk power upgrade):** Tightening `arms_ok` veto only to statistically significant arm degradation (`1.96 * se_a` instead of `1.0 * se_a`) while keeping `z_margin` (`t_{0.95}`) and `orth_ok` completely unchanged, plus allowing post-gate continuous/finer $\alpha \in [0, 1.2]$ selection **strictly after `any_gate_passed == True`**, leaves `underpowered_hte` (`0/24`) and `null` (`0/16`) FWER **mathematically unchanged** while recovering `0.03–0.07` PEHE on `r2_01` and `pwr02b`.
3. **`D22-1` and `D22-4` power/safety predictions:**
   - `D22-1`: `_scan_3way_triples` (`thr >= 3.38` on `<= 16` cols) feeds into a separate LOO-gated `"inter"` block -> **safe on nulls/underpowered** (`0` added false opens), modest power upside on 3-way HTE (`pwr01b`, `p in [33, 64]`).
   - `D22-4`: eliminates `-0.1333` Stage B MIL RMST bias and `19/20` KM fallback -> improves RMST `mil__eff_cate` purity on `adv05`/`pwr03b` and null safety on `t1_rmst_null`/`pwr03a`, but does **not** move outer-OOF RMST ATE bias.

---

### Prediction Verification Scoreboard (Updated from `#398`)

| Prediction | Source | Predicted Outcome | Observed (`#398`, `dev` split) | Verdict |
|---|---|---|---|---|
| **1C** (`pwr03b v2 d0` oracle $G$ substitution) | Memo #1 §1.4 | Bias collapses from `-11.9d` to `within ±3.5d` (`< 0.5 SE`) | `fitted_G_AIPCW = -1.50d (err -13.86d)` $\to$ **`oracle_G_IPCW_Y = +15.78d (err +3.42d)`** (`+17.28d` swing!) | **CONFIRMED** (proves Term II `S_hat × G_hat` product bias is the dominant driver) |
| **3A** (`D22-1` alone on `r2_04 v2`) | Memo #1 §3.3 | `< 0.02` ATE bias shift; remains `+0.12..+0.16` | `d0 = +0.1422` (`cov=True`), `d1 = +0.1372` (`cov=False`) | **CONFIRMED** (`-0.025 / -0.008` shift; pooled S-learner + depth-5 + copy-forward dedup needed in Phase 4) |

---

### Pre-Phase-4 Implementation Note on Same-Day-Invariant Cross-Visit Dedup (`neural_text.py`)

For Proposal 3's row-independent cross-visit sentence deduplication inside `FrozenClinicalNoteEmbedder.embed_histories`:
- **Pitfall to avoid:** Deduplicating sentences sequentially in note-list order breaks `text_note_order_invariance` when two notes share the exact same `day` and share a sentence.
- **Exact invariant construction:** Group each patient's pre-index notes strictly by distinct `day` values $d_1 < d_2 < \dots < d_L \le 0$. Let $\mathcal{S}(d_\ell)$ be the canonical set of unique normalized sentences appearing in all notes on day $d_\ell$. Define the **strictly novel sentences on day $d_\ell$** as
  $$\mathcal{N}(d_\ell) = \mathcal{S}(d_\ell) \setminus \bigcup_{r < \ell} \mathcal{S}(d_r),$$
  canonically sorted lexicographically (or encoded per unique sentence / joined in sorted order).
- **Properties:** (1) Exact `0.0` same-day note permutation invariance; (2) exact `0.0` duplicate-visit burst invariance; (3) exact `0.0` cross-row contact; (4) zero clinical vocabulary; (5) isolates late copy-forward clinical flares (`r2_04`, `r2_01`) directly into `novel_embeds` SVD inside `text_embed_drift` without altering whole-note semantic mean embeddings.

---

## Memo #2 — Phase 4 Mathematical Precision Notes (`2026-12-22`)

1. **Exact Piecewise-Exponential MLE for Nonlinear RMST Hazards (Proposal 1 — Holford 1980; Laird & Olivier 1981):**
   - Current `_fit_lgb_discrete_hazard` (`unified_v3.py:4660`) uses `LGBMClassifier(objective="binary")` with fractional `sample_weight = (t - lo)/dt` on partial rows `part_b` and no exposure offset, which biases the bin hazard upward whenever competing events/censoring occur within the bin.
   - **Exact MLE replacement:** Fit `LGBMRegressor(objective="poisson")` with target $y_{ib} = \text{hit}_{ib} \in \{0, 1\}$ and exact offset `init_score = np.log(exposure_{ib})`, where $\text{exposure}_{ib} = \max(\min(t_i, \text{hi}_b) - \text{lo}_b, 10^{-6})$ for **every** at-risk row in bin $b$ (events, censored, partial competing-event rows, AND administrative horizon survivors at $t_i = 1.0$).
   - **Exact equivalence:** The Poisson log-likelihood $\sum_{i,b} \big[y_{ib}\log(\lambda_{ib}\Delta_{ib}) - \lambda_{ib}\Delta_{ib}\big]$ equals the exact continuous-time piecewise-exponential survival log-likelihood up to an additive constant, matches `_eval_interval_density_likelihood` identically, guarantees $\hat\lambda_b(x) > 0$, and yields exact continuous survival $\hat S(t\mid x) = \exp\!\big(-\sum_b \hat\lambda_b(x)\,\max(0, \min(t, \text{hi}_b) - \text{lo}_b)\big)$.
   - **Pooled censoring $\hat G(u\mid X, A)$ swap symmetry:** Fit once on full `tr` using symmetric $s = 2A - 1$ (`[Z_ce, s, s * Z_ce]`), average predictions over `(A, +s)` and `(1-A, -s)` (or train on canonical arm orientation), and feed per-arm OOF survival predictions into each arm's `S_edges` simplex stacker alongside arm-specific candidates.

2. **Root Cause of Non-Mandatory Probe 6 (`high_dim_noise_do_no_harm`, `pehe_ratio = 1.723` in `#405`/`#409`):**
   - Inside `D22-5`'s `_fit_subfold_str_nuisances` (`unified_v3.py:8200-8365`), calling `_fit_propensity_models_set` / `_fit_arm_outcome_models_set` with `mode="small", v33_deep=False` bypasses `_modality_balanced_screen_cols` (which only runs when `v33_deep=True and p > 64`) and omits `e_l1`/`m_sparse`, sending all `p = 208` noise columns into unscreened `iso_rbf` / `et` / `lgb` on `n_tr/6` rows! The resulting noisy `R_s` / `phi_dr_s` attenuates `d_in_nested_v34` -> `t_het_in`/`gamma_eb_in`.
   - **Clean fix in Phase 4:** Inside `_fit_subfold_str_nuisances`, whenever `p_compact > 64`, pass screened `hd_cols` (or enable `v33_deep` screening on `Xc`) so `mode="small"` subfold nuisances stay fast AND noise-immune.

---

## Memo #3 — Informative Modality Presence ($M \in \{0,1\}$) & Cross-Modal Interactions under MIL SuperLearner Stacking (`#425`, `2026-12-22`)

Let $X = (X_s, M, X_t)$, where $X_s$ is structured/longitudinal/PRO covariates (plus their missingness flags), $M = \mathbb{I}(\text{has\_notes}) \in \{0, 1\}$ with $q = P(M=1) \in (0, 1)$, and $X_t = \varnothing$ when $M=0$.

### 1. Global Scalar $w_{\text{MIL}}$ vs Modality-Presence-Gated Stacking

#### 1.1 Exact Mechanism in Current Code (`neural_mil.py:297, 369`; `unified_v3.py:8439, 8831, 9191`)
- On $M=0$, `neural_mil.py` feeds every note-absent patient the identical empty sentinel chunk `(cls, sep)` / `""` at `day=0.0`. Thus text-only MIL outputs a **single constant scalar** $\hat f_{\text{mil}}|_{M=0} \equiv c_\varnothing$ blind to all $X_s$, whereas the structured+multimodal base ensemble $\hat f_{\text{base}}(X_s, M, X_t)$ predicts $f^*(X_s, 0)$ with variance $V_{s|0} = \text{Var}(\hat f_{\text{base}} \mid M=0)$ and residual error $\sigma_{\text{base},0}^2$.
- Under a **single global scalar** $w \in [0, 1]$ blending $\hat f_w = (1-w)\hat f_{\text{base}} + w\hat f_{\text{mil}}$ across pooled $M \in \{0, 1\}$, let $D_1 = E[(\hat f_{\text{base}} - \hat f_{\text{mil}})^2 \mid M=1]$, $w_1^* \in [0, 1]$ be the optimal weight on $M=1$, and $D_0 = E[(\hat f_{\text{base}} - c_\varnothing)^2 \mid M=0] = V_{s|0} + \delta_\varnothing^2$. Then:
  $$
  \mathcal{R}(w) = q\big[\mathcal{R}_1(w_1^*) + D_1(w - w_1^*)^2\big] + (1-q)\big[\mathcal{R}_0(0) + D_0 w^2\big].
  $$
- **Closed-form "Lose-Lose Tax":**
  $$
  w_{\text{global}}^* = \frac{q\,D_1}{q\,D_1 + (1-q)\,D_0}\, w_1^* < w_1^*, \qquad
  \mathcal{R}(w_{\text{global}}^*) - \mathcal{R}_{\text{gated}}^* = \frac{q(1-q)\,D_1 D_0}{q\,D_1 + (1-q)\,D_0}\,(w_1^*)^2 > 0.
  $$
  1. **Simultaneous $M=1$ starvation:** At $q = 0.5$, $D_0 = 0.50$, $D_1 = 0.15$, $w_1^* = 0.60$, global stacking collapses $w_{\text{global}}^* = 0.138$ (losing **77%** of optimal MIL weight on patients who *have* notes!).
  2. **Non-canceling DR confounding bias on $M=0$:** Because global $w_e, w_m > 0$ shrink **both** $\hat e$ and $\hat\mu_a$ toward constants on $M=0$ ($e - \hat e_w \approx +w_e(e - \bar e_0)$, $\mu_a - \hat\mu_{a,w} \approx +w_m(\mu_a - \bar\mu_{a,0})$), their errors have the **same sign** and fail to cancel in AIPW/TMLE:
     $$
     \text{Bias}(\hat\psi_{\text{ATE}} \mid M=0) \approx +w_e w_m\, E\!\left[\frac{(e - \bar e_0)(m - \bar m_0)}{\hat e(1-\hat e)} \,\Big|\, M=0\right] \propto w_e w_m\,\text{Cov}(e, m \mid M=0).
     $$
  3. **Critical simplex trap (do NOT zero-fill `mil` inside one global simplex!):** Setting `mil_eff = 0` on $M=0$ inside a single global simplex $\sum_{j \in \mathcal{B}} w_j + w_{\text{mil}} = 1$ STILL shrinks structured CATE predictions on $M=0$ by $(1 - w_{\text{mil}})$!

#### 1.2 Exact Bayes-Optimal Presence-Gated Stacking Design
By iterated expectations, $E[T \mid X_s, M, X_t] = \mathbb{I}(M=1)\,E[T \mid X_s, X_t, M=1] + \mathbb{I}(M=0)\,E[T \mid X_s, M=0]$ even under strongly **informative presence** ($P(M=1\mid X_s)$ varying or $E[Y\mid X_s, M=1] \ne E[Y\mid X_s, M=0]$):
1. **Stratum-gated simplex (zero extra DOF when $n_{M=0}$ is small):**
   - On $M=0$: deploy **non-MIL base simplex** $w_0 \in \Delta^J$ (EB-shrunk toward full-$n$ non-MIL $w_{\text{base}}$ via $\frac{n_{M=0} w_{0,\text{strat}} + 30 w_{\text{base}}}{n_{M=0} + 30}$, or simply $w_{\text{base}}$ when $n_{M=0} < 40$) $\implies$ **$w_{\text{mil}}(M=0) \equiv 0$, $\sum_{j=1}^J w_{0,j} = 1$, zero attenuation!**
   - On $M=1$: fit simplex $(w_1, w_{1,\text{mil}}) \in \Delta^{J+1}$ **strictly on $M=1$ rows** (when $n_{M=1} \ge 40$, with EB shrinkage toward $(w_{\text{base}}, 0)$ when $n_{M=1} < 120$).
   - **Exact equivalence / special cases:** Reduces **bit-for-bit identically** to `(c)` when $q=1$; eliminates the entire $D_0$ penalty when $q \in (0, 1)$.
2. **Same $M=1$ scoping inside MIL & `(c+)` projector:**
   - In `_fit_mil_repr_projector` (`unified_v3.py:484`), fit orthogonalization + centering + SVD **strictly on $M=1$ rows** and set **`neural_mil_repr[M == 0] = 0.0`**. Then (i) all `<= 6` PCs capture pure within-note content (zero PC wasted on the sentinel point mass), and (ii) $\text{Cov}(\text{neural\_mil\_repr}, M) = 0$ identically!
   - When $n_{M=1}$ is large enough per arm inside `_fit_one_mil_unit`, restricting MIL training/ES loss to $M=1$ also avoids sentinel pollution of `mean_vec` and Stage B early stopping (and saves $(1-q)$ compute).
3. **`exclude_cadence=True` invariance check:** Gating on $M = \mathbb{I}(\ge 1 \text{ pre-index note})$ is a missing-modality support mask, NOT a visit-count/recency/burst feature — it preserves exact `0.0` duplicate-note burst invariance, timestamp-shift invariance, note-order invariance, and arm-swap symmetry.

---

### 2. Cross-Modal Interactions: Residualized MIL vs Context-Conditioned MIL vs `(c+)` (`neural_mil_repr`)

Decompose any target on $M=1$ via functional ANOVA:
$$
f^*(X_s, X_t) = f_0 + f_s(X_s) + f_t(X_t) + f_{st}(X_s, X_t), \qquad f_{st}(X_s, X_t) = \sum_{r=1}^R g_r(X_s)\, h_r(X_t).
$$
Distinguish **Regime I** ($h_r(X_t)$ also has nonzero marginal signal in $e$, $\mu_0$, or $\mu_1$ — e.g., ECOG/biomarker/flare interacting with labs/PRO/missingness) from **Regime II** (pure zero-marginal XOR interaction: $E[g_r(X_s) \mid X_t] = 0$ AND $h_r(X_t)$ has zero marginal effect on $A, Y_0, Y_1$).

| Architecture | Additive $f_t$ | Regime I Cross-Modal ($g(X_s)h(X_t)$, marginal $h \ne 0$) | Regime II Pure XOR Cross-Modal (zero-marginal $h$) | Small-$n$ Variance / Crowding ($n = 600\text{--}1600$) |
|---|---|---|---|---|
| **Pure `(c)` + frozen `text_embed_*`** | Near-optimal ($O(\frac{\log M}{n})$) | Only via frozen `text_embed_*`/`text_svd` $\times X_s$ (misses buried multi-chunk needles) | Only via unsupervised `text_embed_*`/`text_svd` $\times X_s$ | **Lowest variance** (zero crowding, zero R-loss DOF inflation) |
| **Additive Residualized MIL** ($Y - \hat m_s(X_s) \sim X_t$) | Sharper SNR when $\text{Var}(f_s) \gg \text{Var}(f_t)$, **but** suffers $(1-\rho^2)$ collinear attenuation in 1-step backfitting | **Provably FAILS:** $E[Y - m_s(X_s) \mid X_t]$ projects onto $X_t$ alone $\implies$ irreducible error $\ge \|f_{st}\|_{L^2}^2$! | **Provably FAILS** (identically 0) | Heavy: requires 3rd-level nested OOF $\hat m_s$ + logit/hazard offset for binary/RMST |
| **Context-Conditioned MIL** (`[b, Z_s]` or FiLM head) | Risk of **shortcut / modality starvation** ($Z_s$ fits $Y$ before text attention converges!) | Expressive in theory | **Only MIL-internal mechanism** that can capture buried Regime II needles | **Highest variance** at $n \le 1200$ (`n_grad = 0.213n = 130..250`, `n_es = 19..35`) |
| **Presence-Gated `(c+)`** (`superlearner_repr` + frozen `text_embed_*`) | Near-optimal via SuperLearner `(c)` | **Strong:** multimodal trees/splines trained on full $n_{\text{tr}} = 0.8n$ form `mil_repr × X_s / PRO / missingness`! | Falls back on unsupervised frozen `text_embed_*`/`text_svd` (misses only buried multi-chunk Regime II needles) | **Low:** own $\lambda_{\text{repr}}$ in ridge, `cap <= 4` screen slots; only minor risk from `<= 6` supervised cols in trees on pure nulls |

### 3. Pre-Registered Falsifiable Predictions (Before Inspecting Full `part2` Scoreboard)
- **Prediction 5A (`aml02_null`, `dlbcl01`, `t1_rmst_long`):** Both `(c)` and `(c+)` eliminate `concat_legacy`'s crowding regressions; `(c)` is tied or slightly tighter (`~0.005–0.015`) than `(c+)` on pure weak/null-text cohorts due to zero supervised cols entering trees.
- **Prediction 5B (`r2_01`, `pwr02b`, `hnscc01`):** On cross-modal `r2_01`, `(c+)` beats `(c)` (`~0.01–0.03` lower PEHE / tighter ATE) via `mil_repr × X_struct` interactions; on notes-only `pwr02b`, both reach `PEHE ~ 0.47–0.50, ite_r ~ 0.94+` with `(c+)` matching or edging `(c)`.
- **Prediction 5C (Partial-note cohorts, e.g., `t1_partial_mar` or $q \in [0.25, 0.80]$ with structured signal):** Presence-gated `(c)`/`(c+)` strictly dominates global scalar `(c)`/`(c+)` (recovering full $w_1^*$ on $M=1$ and eliminating $w_e w_m \text{Cov}(e, m \mid M=0)$ DR product bias on $M=0$), with `0.0` regression when $q = 1$.
- **Prediction 5D (Residualized MIL):** Additive residualized MIL will underperform `(c+)` on cross-modal cohorts (`r2_01`, `r2_04`). The ONLY justified MIL-internal structured conditioning to explore later (post-Phase 4, if ever needed) is a **detached non-trainable offset** $\hat\eta_{\text{struct}}$ (for extreme $\text{Var}(f_s) \gg \text{Var}(f_t)$ additive regimes) or **no-skip FiLM-only modulation** strictly at $n \ge 1500+$.

---

## Memo #4 — Theory Triage & Formal Self-Corrections After Astra `8cbc0ed6` + Phase 4 Audit (`2026-12-22`)

### 1. Formal Corrections to Memos #1 & #3 (Thanking Astra §2.2, §3, §6.4)
1. **Correction to Memo #3 §1.1 & Prediction 5C (Astra §6.4 — Exact Counterexample Accepted):**
   - On $M=0$, the exact squared-risk expansion is
     $$\mathcal{R}_0(w) = \mathcal{R}_0(0) + 2w\, E\!\big[(\hat f_{\text{base}} - T)(c_\varnothing - \hat f_{\text{base}}) \mid M=0\big] + w^2\, E\!\big[(c_\varnothing - \hat f_{\text{base}})^2 \mid M=0\big].$$
   - Memo #3 dropped the linear cross-term by assuming $\hat f_{\text{base}}$ is well-calibrated on $M=0$, then overclaimed strict dominance for forcing $w_{\text{mil}}(0) = 0$. As Astra's 2-line counterexample proves ($T = 0.5 + 0.2X$, overfit $\hat f_{\text{base}} = 0.5 + 0.4X$, constant $c_\varnothing = 0.5$), a constant sentinel can act as an unintended shrinkage anchor on an overfit base model, giving $w_0^* = 0.5$ and making forced $w(0) = 0$ worse by `0.02` Brier risk.
   - **Corrected Theorem:**
     - An **unrestricted** stratified oracle $(w_0^*, w_1^*)$ always weakly dominates a common weight $w_{\text{global}}^*$.
     - Setting $w_{\text{mil}}(0) = 0$ achieves the unrestricted stratified oracle **if and only if** the base candidate library on $M=0$ explicitly contains a **calibrated constant / shrinkage anchor** (so any James-Stein shrinkage benefit on $M=0$ is captured without coupling it to $w_1$, making the cross-term vanish by KKT optimality of the base simplex!).
     - Even then, in **finite samples**, stratified fitting pays extra estimation variance $O(\frac{\log J}{n_{M=0}} + \frac{\log J}{n_{M=1}})$ vs pooled $O(\frac{\log J}{n})$, so **no distribution-free finite-sample strict dominance holds**; the principled procedure is CV/EB selection across global, stratified, and partially-pooled weights with an explicit constant/shrinkage anchor in the base library.
2. **Correction to Memo #1 Scoreboard Row `1C` (Astra §2.2):**
   - `#398`'s `pwr03b` draw 0 comparison switched from fitted-$G$ **augmented** AIPCW (`-1.50d`) to oracle-$G$ **plain** IPCW (`+15.78d`), changing both $G$ and the censoring compensator simultaneously (Astra Probe 4 shows varying just a mean-zero constant $c$ in the augmentation moves `d0` from `+22.55d` to `+1.24d`). Thus `1C` is **downgraded from "CONFIRMED" to "INDICATIVE ONLY"**; isolating Term (II) requires a full $2 \times 2$ crossing (`fitted G` vs full-curve `oracle G`) $\times$ (`plain IPCW` vs `augmented AIPCW`) with fixed folds, $\hat e$, $\hat S$, and targeting.
3. **Correction to Memo #1 Scoreboard Row `3A` & §3.2 Floor Claim (Astra §3):**
   - Row `3A` is **downgraded from "CONFIRMED" to "INCONCLUSIVE / UNMATCHED"** (draw 0 moved `-0.025 > 0.02` AND compared 5-fold v2 against earlier 3-fold v1).
   - §3.2's phrase "irreducible representation-limited product-bias floor of `~+0.05..+0.08`" is **retracted as a general bound**: DR product bias vanishes whenever *either* $\hat e \to e$ *or* $\hat m \to m$ (or their errors are orthogonal), as Astra Probe 5 confirms (`True e -> +0.030/-0.042/-0.056`, `True m -> -0.007/+0.020/-0.038`). Residual variance of one representation only describes bias conditional on *both* nuisances missing the same $h_3(X)$ with aligned signs.

### 2. Exact Mathematical Repairs for Confirmed Astra Priority-1 & Priority-2 Findings
1. **§2.1 (Priority 1 — Phase 4 RMST Time-Law Mismatch + Inherited `L==0` Bug, `unified_v3.py:5199, 5649, 5738, 5820`):**
   - **Exact linear-mixture unification:** Because $S_{\text{mix}}(t\mid x) = \sum_c w_c S_c(t\mid x)$, both survival AND tail integrals are exact convex combinations of each component's **own exact law**:
     $$S_{\text{mix}}(u^+\mid x) = \sum_c w_c S_c(u^+\mid x), \qquad \int_u^1 S_{\text{mix}}(v\mid x)\,dv = \sum_c w_c \int_u^1 S_c(v\mid x)\,dv,$$
     using exact step integrals for discrete-jump components (`KM`, `Breslow PH/NPH/Inter`, `Pooled Cox` on its **full pooled grid**!) and exact analytical exponential segment integrals $\Delta b\, S_c(a\mid x)\,\frac{1 - e^{-\lambda_b \Delta b}}{\lambda_b \Delta b}$ for continuous piecewise-exponential components (`Poisson LGB`, `Pooled Poisson LGB`).
   - Align `b_eval` in `_eval_interval_density_likelihood` to contain `lgb_model["edges"]` (so Poisson-LGB scoring and deployment match to `~1e-4` regularization floor; and with `w_lgb = 1`, deployed RMST equals `0.125779` identically!).
   - For the censoring martingale compensator $\int_0^{\tilde T} \hat m(u^+\mid x)\, d(1/G_{\text{eff}}(u\mid x))$, evaluate on the **union** of discrete censoring jump grids (arm + pooled) plus continuous-segment quadrature nodes whenever a Poisson-LGB censoring component has weight $> 0$.
   - Fix `L == 0` (`unified_v3.py:5820`) to return `np.where(delta_H > 0.5, t_til, m_row)` (conditional residual life $\hat m(\tilde T^+\mid X)$, NOT unconditional `rmst`!).
2. **§1.1 (Priority 1 — Lower-Order Positivity Strata Skipped when Joint Table `<= 64` Cells, `unified_v3.py:11067`):**
   - Always test `2-way` and `3-way` subsets **alongside** (never mutually exclusive with) the full joint table (all $\binom{d}{2} + \binom{d}{3}$ when $d \le 8$; top-8 screened when $d > 8$), deduplicating identical row masks by keeping the minimal-order parent rule, adjusting Bonferroni honestly over all distinct tested cells, and reporting `excluded_small_cell_mass`.
3. **§4.1 (Priority 2 — Non-3-Fold MIL Internal Split Mismatch, `neural_mil.py:3206` vs `unified_v3.py:8529, 8942, 9511, 9572`):**
   - Share ONE deterministic sub-split `sf_m` across `fit_transform_fold_mil` and `unified_v3.py`'s `M_in != 3` propensity, outcome, and Stage 5 branches, and center `mil_eff`/`mil_t` strictly on the training half `sf_m != s_k`.
4. **§3 (`r2_04` Shared Non-Neural Estimator):**
   - Notice why `m_lgb_d5` and `m_lgb_pool` (`unified_v3.py:7250, 7483`) didn't move `neural=False` `r2_04`: both STILL receive `max_cols=32` hard-screened by 1D+2-way scores (`include_3way=False` at `L7427`), dropping zero-marginal 3-way factor `X1` before depth-5 trees can split on it! Passing a wider compact matrix (e.g., all `manual` + top compact cols up to `96–128`, gated by inner-CV simplex against the 32-col models so high-dim pure noise stays protected!) directly addresses the screening bottleneck without any `r2_04`-specific hack.

---

## Memo #5 — Theory Triage & Formal Precision Correction After Astra `4915faa0` Audit (`2026-12-23`)

### 1. Formal Precision Correction to Memo #4 §1.1 (Astra §6.2 — Accepted Immediately)
- Memo #4 overstated that $w_{\text{mil}}(0) = 0$ matches the unrestricted stratified oracle **"if and only if"** the $M=0$ base library contains an explicit constant anchor.
- **Astra's exact counterexample:** If the base candidate already equals $T = 0.5 + 0.2X$, then $w_{\text{mil}}^*(0) = 0$ (any $w > 0$ adds $0.04w^2$) with no constant in the base library.
- **Exact Necessary vs Sufficient Conditions:**
  - **Necessary & sufficient (for a fixed base ensemble $\hat f_{\text{base}}$ and target $T$):**
    $$w_{\text{mil}}^*(0) = 0 \iff E\!\big[(\hat f_{\text{base}} - T)(c_\varnothing - \hat f_{\text{base}}) \mid M=0\big] \ge 0$$
    (KKT boundary directional inequality — does NOT require equality to zero!).
  - **Sufficient (distribution-free across arbitrary overfit base libraries):** The **actual sentinel prediction $c_\varnothing$** lies in the feasible convex hull of the $M=0$ base library (in which case $\hat f_{\text{base}}^*$ already satisfies the KKT directional inequality above against $c_\varnothing$). Even then, finite-sample stratified estimation incurs extra variance vs pooled weights and must be validated empirically rather than assumed dominant.

### 2. Core Statistical Diagnosis of Astra `4915faa0` Findings
1. **§1.1 Positivity (`jittered 3-bit`, `4-bit conjunction`, `4-bit parity + 3 bits`, `unified_v3.py:11551, 11644, 11737`):**
   - Two distinct repairable bugs + one fundamental computational limit:
     - *Bug A (Jittered 3-bit):* Continuous fallback tree has `max_depth=2` (cannot express a 3-way conjunction, which requires depth $\ge 3$!). Fix: honest OOF-confirmed `max_depth=3, 4` threshold trees.
     - *Bug B (4-bit conjunction `32/512`):* `L11737` requires smoothed `mean_e_c >= 0.75/0.85/0.88`, allowing an underfit propensity model to veto an overwhelming empirical zero-arm cell (`32 vs 0`, exact Fisher $p \sim 10^{-11}$)! Fix: decouple **observed empirical support** from **modeled propensity support** (flag materially empty arms via honest OOF confirmation / empirical zero-arm tests against a positivity floor $e_{\min}$ even when smoothed `e_oof` disagrees), and allow caller-supplied prespecified clinical strata.
     - *Fundamental limit (`4-bit parity + 3 nuisance bits`):* Hidden $k$-bit XOR among $d$ irrelevant bits is the $k$-junta/LPN problem (SQ lower bound $\Omega(d^k)$). Never treat non-detection as a positivity certificate; report `observed_support`, `modeled_support`, and `unassessed_fine_partition_warning` (e.g., when `excluded_small_cell_mass` is large) separately.
2. **§1.2 RMST Follow-Up Support (`0.76 H` / `0.85 H` discarded by `0.75 H` cliff, `unified_v3.py:4083, 4161, 4357`):**
   - Hardcoded `t_cens_max < 0.75 * H` (and tree collector `tc_max < 0.78`) discarded a discovered `39/39` zero-risk-set stratum whose unidentified tail shifts ATE by `-18.66d` (outside reported `[-10.37, +9.99]`) and query CATE by `-83.95d`!
   - **Repair:** Make **unidentified-tail materiality** (`arm_unid_impact` AND query-stratum tail width under `n_risk == 0, G_KM == 0`) decisive across the entire horizon `< 1.0 * H` (remove the arbitrary `0.75 H` cliff), calibrate empirical vs smooth-censoring false-abstention tradeoffs across `(c_time, subgroup_size, event_rate)` directly using survival-curve $G_{\text{KM}}$ bounds (not event-free conditional fractions which conflate early deaths with $1 - G(H^-)$, and drop the uniform-time binomial fallback when `n_rest_tot < 10`), and remove the inaccurate "exact finite-sample valid" comment.
3. **§5.1 Stage 6 Midpoint Internal Validation Contamination (`unified_v3.py:8628, 9455, 9654, 10265, 10281`):**
   - `b_mil` passed `0.0`, while all 5 other candidates leaked `s_va` outcomes via two mechanisms: (i) `ym_raw_m` subtracted `ate_raw` estimated over `s_tr U s_va` (`b_block/b_sparse/b_pair_spline/b_lgb: 0.011–0.014 -> 0.0` when fixed), and (ii) `b_arm_mid` used Stage 3 `mu_mj_out` where half $A$'s weight $w_B$ saw models trained on $A$ (`0.0787`).
   - **Exact repair:** Inside Stage 6's `(s_tr, s_va)` loop, compute `ym_s_tr` using `s_tr`-only `ate_s_tr` (and `s_tr`-only `tau_s_tr` on het path), and compute `mj_oof["b_arm_mid"][s_va]` strictly from `s_tr`-only arm models (`0.5*(sn["mu0_va"] + sn["mu1_va"])`, already cached in Stage 5!). Test ALL 6 candidates on both constant & het paths across `M_in in {2, 3, 5}`.
4. **§4.1 & §4.2 Survival Precision & `adv05` Oracle Decomposition:**
   - **Exact horizon endpoint convention (`t == H, ev == 1`):** For $\text{RMST}(H) = \int_0^H S(u)\,du$, any event at $t \ge H$ contributes full survival $H$ and does not affect $S(u)$ on $[0, H)$. Unify `t >= 1.0 - 1e-12 -> ev = 0` at `L11016`, `L5114`, `L5347`, and unify CV vs refit Poisson bin construction.
   - **`adv05` oracle revelation (§4.2):** Exact continuous oracle AIPCW on `adv05` is `-1.04 ± 11.02d` (draw 0) and `-6.63 ± 11.68d` (draw 1) vs `+10.50d` truth (12-draw oracle mean `+7.25`, SD `13.19`), proving 2 draws conflated large negative sampling noise with estimation bias — multi-draw paired RMST evaluation (`>= 10` draws) is mandatory!
5. **§2.1 & §2.2 MIL Opt-In Verdict & General Confounded-Null Mechanism (`r2_04`, `r3_02`, `lawT2`):**
   - Across 46 matched released synthetic draws, `SL` (`4W/37T/5L`, median `+0.008%`, `m_mil` median weight `0.0000`) and `SL+repr` (`5W/31T/10L`, median `+0.186%`) confirm **MIL must remain opt-in** (and future MIL evaluations must separate fixed-gate vs gate-flipping PEHE effects, plus log signed query mean error per §3.2!).
   - On `r2_04` / `r3_02` (true interaction: `manual × longitudinal pain slope × late text`, NOT `tab_01 * tab_03 * text`) and `lawT2`, **greedy 1D trees** + **64d kernels** + **top-16 1D/2-way pre-filtered 3-way scans** systematically miss pure zero-marginal 3-way factors. General, non-generator-specific candidates to test: (a) **asymmetric 3-way scan** inside `e_pair_spline`/`m_ps_pool` (`i` over all `d_s <= 32` compact cols × `(j, k)` over top-12 scored cols, ~2,100 triples with full Bonferroni!), and (b) **deeper randomized ExtraTrees (`max_depth=10, n_estimators=80`)** whose random thresholds split zero-marginal factors at depth 1 (unlike greedy LGB!).





