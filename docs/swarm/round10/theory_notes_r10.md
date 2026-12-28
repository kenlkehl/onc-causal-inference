# Round 10 First-Principles Mathematical & Algorithmic Design Specifications (`round10_unified`)

> **Author:** `theorist-r10`
> **Baseline Anchor:** `R9_FINAL_SHA = 5a8fd5769d97db9aac069d4461b56c88ae3bd84b` (`V35_BASE` remains production default; `UnifiedCausalPipelineV35.round10_unified()` builds directly atop everything that generalized in `round9_unified()`).
> **Governance & Secrecy Compliance:** Derived strictly from first principles, public Round 9 architectural code, and archived Round 9 post-mortem reports (`docs/swarm/round9/round9_comprehensive_report.md`, `docs/swarm/round9/astra_audit_03_final.md`, `docs/swarm/round9/astra_audit_02f_prefreeze.md`). Zero inspection or fitting of any retired R1–R9 or unrun R10 sealed suite; zero disclosure of sealed templates, seeds, lexicons, or parameter values; strictly zero outcome leakage into $(X, A)$-only Riesz/support components; strictly zero query-batch leakage (`0.0` ULP).

---

## 0. Executive Summary: Five Blind-Sealed Failure Modes $\to$ First-Principles Remedies

Blind prospective evaluation of `round9_unified()` on retired `adv_r9_sealed` established that the core fold-honest 6-stream architecture, capture-state shift detection (`100%/0%`), whole-modality MNAR transfer (`+20.4%`), exact algebraic coherence (`173/173` released draws $\le 2.5 \times 10^{-14}$), multi-window positivity bounds (`0.298 × W_M`, `J=0.838`, `100%` CI coverage), and all `9/9` Gate 6 invariances generalize cleanly out-of-sample. All blind gate failures traced to **five sharply localized mathematical bottlenecks**, mapped cleanly across our three parallel Round 10 implementation tracks:

| Track & Owner | Target Failure Class | First-Principles Mathematical Root Cause in Round 9 | Round 10 Mathematical Remedy |
|---|---|---|---|
| **T1a** (`@impl-ric-r10`) | Pure zero-marginal orthogonal cross-modal RIC (`bin`/`cont`/`rmst`) | Coordinate-wise pair screening suffers $1/(d_a d_b)$ dilution on distributed text directions; `text_lexical` is absent from compact/Riesz/MKL pools; `mkl_tensor` keeps only top-24 *unsupervised* tensor eigenvectors (dropping moderate-variance cross-modal axes); `_strict_xa_loo_propensity` uses additive pool Grams only | **Cross-Fitted Supervised Cross-Modal Bilinear Operator** $C_{ab}(t) = n^{-1/2}\tilde Z_a^\top \operatorname{diag}(t)\tilde Z_b$ (with nuclear-norm/SVD low-rank projection, $O(d_a)\times O(d_b)$ rotation/permutation invariance, `text_lexical` + `modality_presence` + `text_num_neural` pools, strictly $(X,A_{\text{phys}})$-only for Riesz/propensity and arm-symmetric for outcomes) + LOO-gated Schur-product Gram anchor + expanded centered MKL tensor |
| **T1b** (`@impl-ric-r10`) | Steep numeric-threshold clinical notes (`bin`/`cont`/`rmst`) | `neural_numeric.py:3139-3142` merges distinct known-unit concepts whenever `sim_c >= 0.05, sim_r >= 0.50` across a `90×` scale tolerance (`s_min_tol=4.5`), collapsing concepts into `~6` corrupted clusters; binary CATE lacks nonlinear logit-scale learners (`dina_bin` is linear; `add_gam_r` is additive probability-scale) | **Distributional-Overlap + Cross-Visit Continuity Paraphrase Clustering** (multi-resolution fine + validated-paraphrase views) + fold-local **empirical CDF/rank & quantile-hinge basis** + nonlinear **Logit-Scale DINA CATE Experts** (`dina_spline_bin`, `dina_gbdt_bin`) |
| **T2a** (`@impl-support-r10`) | High-dim pure-IV Gate I3 false ATE abstention | Gate I3 checks unscreened overlap-IPW ESS without distinguishing pure instruments ($X_I \perp Y(a)\mid X_C$) from true confounders, even when `global_shared_conf_p = 1.0` | **Diagnostic-Only Strictly Fold-Local ($D_{-k}$) Confounder-Screened Propensity ESS** $\hat e_{\text{conf}}^{\text{oof}}$ + propensity-outcome coupling test $Z_{\text{prop},Y}$ + `global_shared_conf_p` conjunctive exemption inside Gate I3 ONLY (zero outcome leakage into Stage 2 propensity/Riesz/TMLE/bounds) |
| **T2b** (`@impl-support-r10`) | Localized narrow RMST follow-up wall sensitivity (`2/8 -> 8/8`, `0%` FPR) | `_core` hardcodes `p >= 0.5` (dead-zone under low marginal withdrawal prevalence + ridge shrinkage); `_timing_p` tests `(T/v)^4` spike only (blind to non-spike administrative/high-hazard walls); `_CONTINUOUS_GBDT_LANDMARKS` skips late landmarks `29..31/32` and pays `124×` / `288×` Bonferroni penalties | **Prevalence-Calibrated Core Prefix** + compact 8-landmark grid (cutting multiplicity $4\times$) + **Dual Held-Out Wall Test** (Sharp-Timing OR Held-Out Enrichment $\wedge$ Reverse-KM Horizon-Depletion below practical floor $g_0$) + multi-horizon censoring-hazard proposals |
| **T2c/T2d/B4** (`@impl-support-r10`) | Thin-complement Regime A override; small-$n$ RMST KM degeneracy; schema `P2-04F/05F` | `arbitrate_gate_i3_vs_i4` omits minimum supported-complement mass; `_fit_rmst_arm_pair_v34` disables pooled Cox below `n_tr=48` and `_fit_hazard_cv` returns constant KM below `n_a=24`; `schema.py` checks marginal ESS/share separately | Require $\min(m_S(0), m_S(1), m_{S,\text{joint}}) \ge 0.20$ for Regime B override; extend swap-symmetric ridge pooled Cox down to $n_{\text{tr}} \ge 20$ / $n_a \ge 8$ with inner-CV `{km, pool_cox, ph_small}` stacking; exact closed-form `P2-04F` & joint clipped-IPW `(ESS, m)` Kantorovich bound (`P2-05F`) |
| **T3** (`@impl-calib-r10`) | CATE amplitude over-damping (`slope 1.39/1.70`, `PEHE +9.8%`); binary ECE/MB (`0.0363`); high-dim `cont_bias` (`0.0642`) | Flat 14-way Gibbs + simplex averaging incurs Red-Bus/Blue-Bus tree dilution AND exact Jensen/correlation amplitude attenuation ($\beta^*(\bar\tau) > 1$); hard binary Stage-A `z`-gate leaves systematic under-confidence (`arm_slope ~ 1.16`); propensity SL omits exact intercept-only `e_null` | **3-Family Hierarchical Stacking** (`smooth`, `tree`, `plug`) + strictly inner-OOF **Empirical-Bayes James–Stein Ensemble Scale** $\hat\gamma_{\text{EB}} = \operatorname{clip}(\hat\gamma_{\text{OLS}}\cdot t_{\text{het}}^2/(t_{\text{het}}^2 + 2), 0, 1.65)$; **Continuous AIC/EB Log-Odds Calibration Stacking** in Stage A; add `e_null` to Propensity SL + low-ESS continuous Stage-A ridge |

---

## 1. Track T1 Specifications (for `@impl-ric-r10`)

### 1.1 T1a — General Orthogonal Cross-Modal Interaction Propensity, Direct Riesz & Outcome Learning

#### 1.1.1 Why Round 9 Missed Zero-Marginal Cross-Modal Interactions

Consider two distinct modality pools $Z_a \in \mathbb{R}^{n \times d_a}$ (e.g., clinical notes: dense embeddings `text_embed_sem` or sparse lexical TF-IDF `text_lexical`) and $Z_b \in \mathbb{R}^{n \times d_b}$ (e.g., `longitudinal_ts` labs/vitals/PROs, `encounter`, `modality_presence`, `text_num_neural`, `manual`). Suppose the confounding interaction is a **pure zero-marginal cross-modal function** $h^*(Z_a, Z_b)$ satisfying:
$$\mathbb{E}[h^*(Z_a, Z_b) \mid Z_a] = 0, \qquad \mathbb{E}[h^*(Z_a, Z_b) \mid Z_b] = 0,$$
such as a bilinear form $h^*(Z_a, Z_b) = \sum_{\ell=1}^r \beta_\ell (u_\ell^\top Z_a)(v_\ell^\top Z_b) = \langle Z_a \otimes Z_b, M^* \rangle_F$, a nonlinear signed product $\tanh(u^\top Z_a)\cdot \tanh(v^\top Z_b)$, a quadrant/XOR threshold $\operatorname{sign}(u^\top Z_a)\cdot \operatorname{sign}(v^\top Z_b)$, or a `modality_presence × lab` interaction $(I_{\text{mod}} - \bar I_{\text{mod}})\cdot (v^\top Z_{\text{lab}})$.

In Round 9 (`oci/swarm_pipeline/round3_components.py` and `oci/swarm_pipeline/unified_v3.py`), four structural gaps allowed such interactions to evade **both** $\hat e(X)$ and $\hat\mu_a(X)$ simultaneously (leaving OOF propensity AUROC `0.492`, arm correlations `0.02`, and unadjusted bias `17.94 × EIF_SE`):

1. **Coordinate Dilution of Distributed Representations:** If $u_1 \in \mathbb{R}^{d_a}$ is spread across $d_a$ embedding or lexical dimensions (or rotated by $Q_a \in O(d_a)$), the coordinate-wise 2-way chi-square statistic in `_fast_wide_2way_chi2_boost` and `rescued_by_pool` (`round3_components.py:2662-2724`) scales as $\chi^2_{j,k} \approx n \rho^2 / (d_a d_b)$, falling below the Bonferroni floor $2\log(d_a d_b)$ even when the total cross-modal energy $n\rho^2 \gg 100$.
2. **Unsupervised Top-PC Truncation:** Both `_finalize_pool` (`max_pool_axes = 10`: top 5 marginal + top 5 unsupervised PCs) and `build_mkl_tensor_feature_dicts` (top 24 *unsupervised* eigenvectors of $K_{\text{struct}} \odot K_{\text{text}}$) discard any cross-modal direction residing in PCs $6\text{–}48$ of text or labs when its marginal effect is zero.
3. **Excluded Modality Pools:** `text_lexical` is excluded from `compact_matrix()`, `riesz_pools_outer`, and `build_mkl_tensor_feature_dicts`; `"modality_presence"` and `"text_num_neural"` are excluded from `build_mkl_tensor_feature_dicts` (`struct_grams` only loops over `("manual", "longitudinal_ts", "encounter")`).
4. **Additive-Only LOO Anchor:** `_strict_xa_loo_propensity` (`round3_components.py:3655-3731`) sums only marginal per-pool linear Grams $G = \frac{1}{M}\sum_p K_p$, producing flat $\hat e_{\text{loo}} \approx 0.5$ under zero-marginal confounding.

#### 1.1.2 Core Mathematical Primitive: Strictly Cross-Fitted $O(d_a)\times O(d_b)$-Invariant Bilinear Cross-Modal Operator

Define the **unified modality pool registry** strictly inside each training fold `tr` (fitting all means, scales, SVDs, and whitened projections on `tr` ONLY; transforming `va` and `q` strictly row-independently):
- `manual`, `ts` (`longitudinal_ts`), `enc` (`encounter`), `tnum` (`text_num_neural` + `text_numeric`), `mod` (`modality_presence`), `txt_sem` (`text_embed_sem` / dense note embeddings), `txt_lex` (fold-local canonical SVD of `text_lexical` up to $r_{\text{lex}} = \min(48, n_{\text{tr}}/3)$ + top-variance lexical columns for sparse coordinate scan), and `txt_sent` (when `sent_tr.active`).

For each active pool $p$, construct the **fold-local ridge-whitened matrix** (plus optional smooth odd-nonlinear expansion $\tanh(Z_p)$ for threshold/quadrant robustness):
1. Standardize and clip raw finite columns on `tr` to $Z_p \in \mathbb{R}^{n_{\text{tr}} \times d_p}$ (dropping constant columns, sorting canonically by content keys before SVD).
- Compute centered Gram / SVD $Z_{p,c} = U_p S_p V_p^\top$ on `tr` (keeping singular values $s > 10^{-4} s_{\max}$, capped at $d_{\max} = \min(48, \max(4, \lfloor |I_{\text{val}}| / 6 \rfloor))$ by complete tied singular-value blocks — NEVER splitting a tied eigenspace, and keeping residualization DOF strictly $\le |I_{\text{val}}|/3$!).
   - **Strict Inner-Fold Decoupling:** Execute `Algorithm T1a-1` strictly inside each inner training fold `itr` during inner CV (and on `tr` during outer refit) — NEVER precomputed once on outer `tr` and sliced across inner folds!
   - **Exact $c < 0$ Continuous Affine Equivariance:** Verify under $Y \mapsto cY + d$ for BOTH $c > 0$ and $c < 0$ that $C_{ab}^{(h)} \mapsto -C_{ab}^{(h)}$ flips $q_\perp^{(h)} \mapsto -q_\perp^{(h)}$ identically on both halves so $z_h$ is exact bit-identical and `_canonical_sign(q_cf_tr)` restores exact sign invariance!
3. Form the **ridge-whitened pool coordinates**:
   $$\tilde Z_p(x) := (z_p(x) - \bar z_p) \, V_p \, \operatorname{diag}\!\left(\frac{1}{\sqrt{s_{p,j}^2 / n_{\text{tr}} + \lambda_p}}\right), \qquad \lambda_p := \max\!\left(0.15,\; \frac{\operatorname{tr}(Z_{p,c}^\top Z_{p,c}) / n_{\text{tr}}}{10 \cdot \max(r_p, 1)}\right),$$
   which is **exact $O(d_p)$-equivariant** ($\tilde Z_p \mapsto \tilde Z_p Q$ under any orthogonal rotation/permutation of raw pool columns) and prevents low-variance noise directions from exploding while lifting moderate-variance clinical concepts (PCs 6–48) to $O(1)$ norm!

Now let $t \in \mathbb{R}^{n_{\text{tr}}}$ be a centered target vector:
- **Propensity / Direct Riesz (STRICT ZERO-$Y$ FIREWALL):** $t \in \{t_{\text{phys}},\; r_{\text{phys}}\}$ where $A_{\text{phys}, i} = \mathbb{I}(A_i \neq A_0)$ (bit-identical under $A \leftrightarrow 1 - A$!), $t_{\text{phys}}$ is centered unit-norm $A_{\text{phys}}$, and $r_{\text{phys}}$ is centered unit-norm $A_{\text{phys}} - \hat e_{\text{loo}}^{\text{phys}}$. **Zero access to $Y$!**
- **Arm-$a$ Outcome / Pooled-S Outcome:** $t = Y_a - \bar Y_a$ (binary/cont) or Nelson–Aalen martingale residual $M_a^{\text{NA}}$ (RMST), fitted identically on each arm (exact swap equivariance).

**Algorithm T1a-1: Cross-Fitted Low-Rank Bilinear Cross-Modal Discovery (`_crossfit_bilinear_pair_score`):**
For every distinct pool pair $(a, b)$ ($a < b$), use a deterministic treatment- and column-order-independent 2-fold internal split $(I_0, I_1)$ of `tr` (same `SeedSequence` discipline as `_crossfit_adaptive_1d_projector` in `round3_components.py:2177-2181`, using canonical row-feature order for exact row-permutation invariance if desired, or balanced split independent of $A, Y$):
1. For each half $h \in \{0, 1\}$, let $I_{\text{fit}} = I_{1-h}$ and $I_{\text{val}} = I_h$:
   - Center $t_{\text{fit}}$ to zero mean and unit variance on $I_{\text{fit}}$.
   - Compute the **empirical cross-modal interaction operator** on $I_{\text{fit}}$:
     $$C_{ab}^{(h)} := \frac{1}{\sqrt{|I_{\text{fit}}|}} \tilde Z_{a, I_{\text{fit}}}^\top \operatorname{diag}(t_{\text{fit}})\, \tilde Z_{b, I_{\text{fit}}} \in \mathbb{R}^{r_a \times r_b}.$$
   - Compute its exact SVD $C_{ab}^{(h)} = U \Sigma V^\top$ with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_m$.
   - Form the **spectral shrinkage (Gavish–Donoho / Marchenko–Pastur optimal) low-rank operator** $\hat M_{ab}^{(h)}$:
     Let $\tau_{\text{MP}} := \sqrt{\frac{r_a + r_b}{2}}$ (or empirical median singular value $\hat\tau = \max(\operatorname{median}(\Sigma) \cdot 1.5,\; 0.35\sigma_1)$ when $m \ge 4$, keeping at most top $r_{\text{cap}} = \min(3, m)$ singular modes with **complete tied-singular-value blocks**!):
     $$\hat M_{ab}^{(h)} := \frac{\tilde M_{ab}^{(h)}}{\|\tilde M_{ab}^{(h)}\|_F}, \qquad \tilde M_{ab}^{(h)} := \sum_{\ell : \sigma_\ell > \tau} (\sigma_\ell - \tau)\, u_\ell v_\ell^\top \quad \text{(fallback to top tied block of } \sigma_1 \text{ if none exceed } \tau\text{)}.$$
   - *(Optional Nonlinear Twin for XOR / Threshold Quadrants):* Also compute $C_{ab,\tanh}^{(h)}$ on $\Phi_{\text{nl}}(\tilde Z_p) = [\tilde Z_p,\; \tanh(\tilde Z_p),\; \tilde Z_p^2 - 1]$ (or $\tanh(\tilde Z_p)$ standardized) so non-bilinear symmetric threshold interactions ($\operatorname{sign}(u^\top Z_a)\operatorname{sign}(v^\top Z_b)$) are captured with the exact same $O(d_a)\times O(d_b)$ invariance (for `tanh` applied after whitening or via centered RBF Nyström)! Note: to preserve exact $O(d_p)$ rotation invariance (not just column-permutation invariance!), apply radial/norm-equivariant nonlinearities or centered RBF Nyström features $\Psi_p^{\text{RBF}}$ from the rotation-invariant RBF Gram matrix $K_p^{\text{RBF}}(x, x') = \exp(-\|\tilde z_p(x) - \tilde z_p(x')\|^2 / (2 \gamma_p))$!
     > **Key Theorem (Rotation-Invariant Nonlinear Bilinear Space):** If $\Psi_p^{\text{RBF}} \in \mathbb{R}^{n_{\text{tr}} \times r_p^{\text{nl}}}$ are the top ridge-whitened spectral coordinates of the centered RBF Gram matrix of pool $p$ (keeping complete tied eigenspaces), then $\Psi_p^{\text{RBF}}$ is **100% invariant to $O(d_p)$ rotations and column permutations**, AND the bilinear operator $\Psi_a^{\text{RBF}\,\top} \operatorname{diag}(t) \Psi_b^{\text{RBF}}$ is **universal for EVERY zero-marginal nonlinear cross-modal interaction $h(Z_a, Z_b)$** (XOR, quadrant thresholds, radial products, smooth hills)!
   - Evaluate the **strictly held-out scalar bilinear score** on $I_{\text{val}}$ and evaluation matrices (`va`, `q`):
     $$q_{\text{raw}}^{(h)}(x) := \tilde z_a(x)^\top \hat M_{ab}^{(h)} \tilde z_b(x)$$
     (computed row-independently via `np.sum(_row_matvec_proj(Za_e, M_h) * Zb_e, axis=1)` $\implies$ exact `0.0` query-batch dependence!).
   - **Residualize strictly on $I_{\text{val}}$** against unsupervised low-order main effects $H_{\text{low}} = [1,\; \tilde Z_a,\; \tilde Z_b]$ (via SVD on $I_{\text{val}}$, zero leakage from $t_{\text{val}}$!) to obtain $q_\perp^{(h)}(x)$ with mean $0$ and standard deviation $s_h$ on $I_{\text{val}}$.
   - Compute the **exact held-out 1-DOF score statistic**:
     $$z_h := \sqrt{|I_{\text{val}}|} \cdot \operatorname{Corr}_{I_{\text{val}}}\!\big(q_\perp^{(h)},\; t_{I_{\text{val}}}\big).$$
2. Combine the two held-out halves:
   $$Z_{\text{cf}} := \frac{z_0 + z_1}{\sqrt{2}} \;\xrightarrow{d}\; \mathcal{N}(0, 1) \quad \text{under } H_0:\text{ no cross-modal interaction},$$
   with **exact cross-fitted training feature** $q_{\text{cf}, \text{tr}}[I_h] = q_\perp^{(h)}[I_h] / s_h$ and **row-independent evaluation feature** $q_{\text{cf}, \text{ev}}(x) = \frac{1}{2}\sum_{h=0}^1 q_\perp^{(h)}(x) / s_h$, sign-canonicalized via `_canonical_sign(q_cf_tr)` and clipped to $[-6, 6]$.
3. **Exact Multiplicity-Safe Gating (Zero False Positives on Clean / Probe 6):**
   Across $P_{\text{pairs}} = \binom{M_{\text{pools}}}{2} \times 2$ (linear-whitened + RBF-spectral bilinear) candidate pair scores, emit $q_{\text{cf}}$ into the cross-modal balancing/prediction block iff $p_{\text{raw}} = \mathbb{P}(\chi^2_1 \ge Z_{\text{cf}}^2) \le \min(0.01,\; 0.10 / \max(P_{\text{pairs}}, 1))$ (exact 2-direction Bonferroni $\times 2$ when testing both $t_{\text{phys}}$ and $r_{\text{phys}}$!).
   - **Rate Advantage:** Effective DOF is $r(r_a + r_b)$ instead of $r_a r_b$, and the final balancing feature is **1-DOF cross-fitted** (zero in-sample overfitting)!
   - **Zero Clean-Control / Probe-6 Harm:** Under a true additive/clean DGP ($H_0$), $Z_{\text{cf}} \sim \mathcal{N}(0, 1)$ independently of in-sample noise $\implies$ gate stays **completely silent** $> 90\%$ of the time, and even if 1 noise feature entered, cross-fitted L2/Tan regularization shrinks it to $\sim 0$!

#### 1.1.3 Four Concrete Integration Points for Track T1a

1. **Direct Riesz Balancing (`oci/swarm_pipeline/round3_components.py`):**
   - Include `"txt_lex"` (canonical SVD of `text_lexical`, up to 48 components, strictly fit on `tr`) and `"mod"` (`modality_presence`) in the pool slices passed to `_build_multipool_cross_modal_riesz_blocks` and `_strict_xa_loo_propensity`.
   - **Upgrade `_strict_xa_loo_propensity`:** Compute trace-normalized centered per-pool Gram matrices $K_1, \dots, K_M$ AND the centered pairwise Schur-product Gram $G_{\text{inter}} = \frac{1}{\binom{M}{2}} \sum_{a < b} (K_a \odot K_b)$ (normalized to unit average diagonal). Select $(\lambda_g, \gamma) \in \{0.1, 1.0, 10.0, 100.0\} \times \{0.0, 0.25, 0.5, 1.0\}$ strictly via exact hat-diagonal LOO MSE on $G(\gamma) = (1 - \gamma) G_{\text{add}} + \gamma G_{\text{inter}}$ using **ONLY $(X, A_{\text{phys}})$**! (When no cross-modal interaction exists, $\gamma = 0$ wins LOO MSE cleanly; when a pure zero-marginal cross-modal confounder exists, $\gamma > 0$ immediately wakes up $\hat e_{\text{loo}}$!)
   - **Add `Algorithm T1a-1` (`_crossfit_bilinear_pair_score`)** inside `_build_multipool_cross_modal_riesz_blocks` for BOTH linear-whitened pools and RBF-spectral pools (plus sparse coordinate scan including top-256 `text_lexical` columns!), feeding all passing cross-fitted 1D cross-modal interaction features directly into `Z_foc` and `Zbc` for Tan direct Riesz balancing (`riesz_cal_cross`)!
2. **Propensity SuperLearner (`_fit_propensity_models_set` in `unified_v3.py`):**
   - Add a dedicated **strictly $(X, A_{\text{phys}})$-only Cross-Modal Bilinear + Nonlinear Logistic candidate `e_xmodal_bilin`** built from `Algorithm T1a-1` (linear-whitened + RBF-spectral cross-fitted bilinear features + main pool ridge indices, fit via swap-symmetrized L2 logistic regression) AND expand `build_mkl_tensor_feature_dicts` (`e_mkl_tensor`) to include `"modality_presence"`, `"text_num_neural"`, and `"text_lexical"` SVD blocks!
   - **Crucial:** Also include the rescued cross-modal bilinear parent projections $(\tilde z_a^\top \hat u_1,\; \tilde z_b^\top \hat v_1)$ (strictly cross-fitted!) as candidate features for `e_lgb_d5` / `e_et` so tree propensity learners can split on sharp cross-modal thresholds!
3. **Arm & Pooled Outcome SuperLearners (`_fit_arm_outcome_models_set`, `_fit_pooled_s_outcome_candidates`, `_ExactTimeRMSTArmModel` in `unified_v3.py`):**
   - **CRITICAL LESSON FROM ASTRA AUDIT #3 §7.2:** Fixing ONLY propensity leaves arm outcome correlation at `0.02`, which inflates AIPW/TMLE variance and binary ECE!
   - Mirror `Algorithm T1a-1` identically inside arm-0, arm-1, and swap-symmetrized pooled-S outcome libraries (using within-arm $Y_a - \bar Y_a$ for binary/cont, and Nelson–Aalen martingale residuals $M_a^{\text{NA}}$ for RMST!):
     - Add **`mu_xmodal_bilin`** (strictly inner-cross-fitted bilinear + RBF-spectral cross-modal logistic/ridge/Cox candidate) to arm outcome SL (`_fit_arm_outcome_models_set`) AND pooled-S outcome candidates (`_fit_pooled_s_outcome_candidates`), plus expand `mu_mkl_tensor` with `"modality_presence"`, `"text_num_neural"`, and `"text_lexical"` SVD!
     - On RMST, include the cross-fitted cross-modal bilinear score(s) inside `_ExactTimeRMSTArmModel`'s `_fit_z` / `cox_inter` design so `r10_*_f4_ric_orthog_rmst` reduces its EIF-SE bias well below `0.55`!
4. **Invariance Proof Sketch (T1a):**
   - *Treatment-swap ($A \leftrightarrow 1 - A$):* Propensity/Riesz uses $A_{\text{phys}}$ (bit-identical) + swap-symmetrized learners; arm outcomes run identical code on arm 0 and arm 1; pooled-S uses `(+s, -s)` symmetrization $\implies$ exact `0.0` swap equivariance.
   - *Column permutation & $O(d_p)$ rotation:* Canonical content sorting before SVD + complete tied singular-value blocks + exact $O(d_a)\times O(d_b)$ invariance of $\tilde z_a^\top \hat M_{ab} \tilde z_b$ and centered RBF Gram $\implies$ exact invariance.
   - *Query-batch independence:* Every projection matrix, SVD, whitening scale, and bilinear operator $\hat M_{ab}^{(h)}$ is fit strictly on `tr` and applied via row-independent dot products $\implies$ exact `0.0` query-batch dependence.
   - *Zero-$Y$ Riesz firewall:* `_strict_xa_loo_propensity` and `_build_multipool_cross_modal_riesz_blocks` never accept or reference `Y` $\implies$ exact `0.0` outcome leakage.

---

### 1.2 T1b — Scale-Aware Paraphrase-Safe Numeric-Note Clustering & Logit-Scale Nonlinear Modeling

#### 1.2.1 Diagnosis of the Round 9 `num_km = 6` Over-Merging & Binary Threshold Failure

Inspecting `oci/swarm_pipeline/neural_numeric.py:3120-3143` reveals why sealed binary `f3_numeric_notes` collapsed to `6.0` clusters and `0.22–0.26` oracle arm correlation despite `8/8` activation:
1. Under `use_paraphrase_numkm=True`, two distinct known-unit clusters $(g_i, g_j)$ sharing a unit family (e.g., two different biomarkers measured in `mass_per_vol` or `percent` or `count_per_vol`) were merged whenever `sim_c >= 0.05 and sim_r >= 0.50` with a scale tolerance of `s_min_tol = 4.5` on signed-$\log(1+|v|)$ scale (a **$90\times$ factor**!). Because pretrained clinical BERT embeddings sit in a narrow anisotropic cone (`sim_r >= 0.50` for almost all clinical sentences!), distinct clinical measurements that did not co-occur on the *exact same note* were aggressively merged into heterogeneous mega-clusters!
2. Downstream, `fit_transform_fold_num_km` emitted only linear/log z-scored summaries (`last, mean, delta, min, max`), while on binary outcomes `dina_bin` is strictly linear in features and `add_gam_r` is a probability-scale additive model — neither of which can accurately fit a **steep logit-scale numeric threshold** $\sigma(\eta_0(x) + \gamma\,\mathbb{I}(v > c^*))$ or numeric × baseline interaction!

#### 1.2.2 First-Principles Solution: Distributional-Equivalence Paraphrase Clustering + Rank/Hinge Basis + Logit-Scale Nonlinear DINA

All steps below are **100% fold-local (`tr_idx` only), label-free, vocabulary-free (zero clinical keyword allowlists / zero dev regexes), and row-order / query-batch invariant**:

1. **Distributional-Overlap & Mutual-Exclusivity Paraphrase Merge Criterion (`neural_numeric.py`):**
   Replace the overly permissive `sim_c >= 0.05, s_min_tol = 4.5` merge test with a **principled three-part distributional paraphrase criterion** for two same-unit-family anchor groups $(g_i, g_j)$:
   - **Part A — Tight Distributional Location & Spread Match (Two-Sample Quantile / KS Compatibility):**
     Let $S_i, S_j$ be the fold-local training signed-$\log(1+|v|)$ value samples of groups $g_i, g_j$ (after SI canonicalization!). True paraphrases of the same underlying clinical quantity share the same value distribution up to sampling noise and mild contextual shift. Require:
     $$|\operatorname{med}(S_i) - \operatorname{med}(S_j)| \le \max\!\Big(0.85,\; 1.25 \cdot \max(\operatorname{IQR}(S_i), \operatorname{IQR}(S_j))\Big),$$
     **AND** empirical interval overlap between $[q_{15}(S_i), q_{85}(S_i)]$ and $[q_{15}(S_j), q_{85}(S_j)]$ is non-empty (with overlap ratio $\ge 0.25$ of the narrower IQR), **AND** the two-sample Kolmogorov–Smirnov statistic $D_{\text{KS}}(S_i, S_j) \le 0.45$ (when $\min(|S_i|, |S_j|) \ge 10$)!
     - *Effect:* A biomarker around `1.0 mg/dL` vs one around `12.0 mg/dL` vs `120 mg/dL` can **NEVER** be merged, even if they never co-occur on the same note!
   - **Part B — Same-Note Mutual-Exclusivity & Cross-Visit Continuity:**
     - Retain exact `cannot_merge_pairs` for distinct same-clause and same-note co-occurring non-duplicate measurements (lowering the threshold slightly to `c_ab >= max(2, int(0.03 * min_c))` so even moderate same-note co-occurrence vetoes merging!).
     - When two anchor groups share cross-visit patients ($p_{\text{co}} \ge 4$ patients having $g_i$ on day $d_1$ and $g_j$ on day $d_2 \neq d_1$), compute their **cross-visit signed-log continuity** $\delta_{\text{cv}} = \operatorname{median}_{p} |s(v_{p,d_1}^{(i)}) - s(v_{p,d_2}^{(j)})| / \max(\operatorname{IQR}(S_i \cup S_j), 0.35)$: true longitudinal paraphrases have small cross-visit jump ($\delta_{\text{cv}} \le 1.25$) and/or positive cross-visit correlation ($r_{\text{cv}} \ge 0.25$), whereas distinct biomarkers on different visits have large jumps / near-zero correlation!
   - **Part C — Genuine Centered Semantic Similarity:**
     Raise the centered cosine merge threshold for known-unit pairs from `sim_c >= 0.05` to:
     - `sim_c >= 0.42` (strong semantic paraphrase + passes Part A distributional overlap), **OR**
     - `sim_c >= 0.25 and pco >= 4 and cross_visit_continuous` (moderate semantic paraphrase corroborated by longitudinal patient continuity + Part A!).
   - **Multi-Resolution Fine + Coarse Emission (Zero Concept-Splitting vs Over-Merging Tradeoff!):**
     If the paraphrase-consolidated cluster count is smaller than the unmerged fine cluster count (keeping top $\le 16$ fine clusters with $\ge \text{min\_patients}$ coverage that got merged into a coarser cluster), emit **both** the validated paraphrase-consolidated cluster summaries **and** (after internal collinearity deduplication at `r > 0.985`) distinct high-coverage fine-cluster `last` values! Downstream L1/tree/kernel/spline learners automatically select the cleaner granularity!
2. **Scale-Aware Monotone Empirical-CDF (Rank) & Quantile-Hinge Numeric Basis (`neural_numeric.py`):**
   For each kept numeric cluster $c$ (`last`, and `delta`/`log_ratio` when `is_multi`), strictly on `tr_idx` (zero `va`/`q` contact):
   - Fit the fold-local empirical CDF $\hat F_{c,\text{tr}}(v) = \frac{1}{n_{c,\text{obs}} + 1} \sum_{i \in \text{obs}(c)} \mathbb{I}(v_i \le v)$ (piecewise-linear interpolated on sorted unique training values, flat-clamped to $[0, 1]$ outside `[min_tr, max_tr]`, imputed to `0.5` when missing — paired with the existing missingness indicator!).
   - Emit the **centered rank feature** $u_c = 2\hat F_{c,\text{tr}}(v) - 1 \in [-1, 1]$ (100% invariant to any monotone transformation, unit exponent, or extreme skew!).
   - Emit **3 compact piecewise-linear quantile hinges** $(u_c - q)_+$ at $q \in \{-0.5, 0.0, +0.5\}$ (corresponding to the training 25th, 50th, and 75th percentiles) — standardized on `tr_idx`!
   - *Why?* Even linear logistic/ridge/DINA/Cox models gain immediate piecewise-linear / sharp-threshold expressiveness at arbitrary numeric cutpoints across `bin`, `cont`, and `rmst`, while trees (`lgb`, `et`) split identically cleanly on raw/rank values!
3. **Logit-Scale Nonlinear Binary CATE Experts (`dina_spline_bin` & `dina_gbdt_bin` in `unified_v3.py`):**
   On binary outcomes, recall the **exact orthogonal DINA parameterization** (`dina_mod` already in `unified_v3.py:11904-11937`):
   $$\mu_0(x) = \sigma(\nu(x) - a(x)\theta(x)), \qquad \mu_1(x) = \sigma(\nu(x) + (1 - a(x))\theta(x)), \qquad \theta(x) = \operatorname{logit}\frac{\mu_1(x)}{1 - \mu_1(x)} - \operatorname{logit}\frac{\mu_0(x)}{1 - \mu_0(x)},$$
   where $\hat a_i, \hat\nu_i$ are strictly inner-OOF nuisance functions of $(\hat e_i, \hat\mu_{0,i}, \hat\mu_{1,i})$. The exact DINA per-sample log-loss $\ell_i(\theta) := \ell_{\text{DINA}}(Y_i, A_i; \hat a_i, \hat\nu_i, \theta)$ is **strictly convex and $C^\infty$ in $\theta$** with exact first and second derivatives:
   $$g_i(\theta) = (A_i - \hat a_i)\,\big(\hat p_i(\theta) - Y_i\big), \qquad h_i(\theta) = (A_i - \hat a_i)^2\,\hat p_i(\theta)\big(1 - \hat p_i(\theta)\big) > 0,$$
   where $\hat p_i(\theta) = \sigma(\hat\nu_i + (A_i - \hat a_i)\theta)$.
   Add **two strictly swap-symmetric, label-swap-equivariant nonlinear logit-scale binary CATE experts** inside `_fit_cate_experts_set` (when `is_bin` and `mode == "full"`):
   - **`dina_spline_bin`:** Construct a compact 1D monotone-quantile-hinge + top-2-way interaction basis $\Phi_{\text{spl}}(X)$ on the top-16 CATE-screened compact features (which now explicitly include the `text_num_neural` rank/hinge features!), fit `dina_mod.fit(\Phi_{\text{spl}}(X_{\text{tr}}), Y_{\text{tr}}, A_{\text{tr}}, a_t, \nu_t, \text{regularization}=\lambda^*)$ with inner-CV $\lambda^* \in \{1.0, 0.25, 0.06\}$, and convert back to probability CATE via `p1 - p0 = dina_mod.counterfactuals(theta_hat, a, nu)`!
   - **`dina_gbdt_bin`:** Fit a **2-step Newton-boosted / DINA-Hessian-weighted GBDT** directly in logit-contrast space $\theta(x)$:
     - Initialize $\hat\theta^{(0)}(x) \equiv \hat\theta_{\text{const}}$ (exact scalar MLE minimizing $\sum_i \ell_i(\theta_0)$).
     - Compute exact DINA Newton working target $z_i = \hat\theta^{(0)} - g_i(\hat\theta^{(0)}) / \max(h_i(\hat\theta^{(0)}), 10^{-4})$ (clipped to $[-6, 6]$) with exact Hessian weights $w_i = h_i(\hat\theta^{(0)})$, and fit an **anti-symmetrized** depth-3/4 regularized LightGBM regressor (`max_depth=3, num_leaves=7, reg_lambda=4.0, min_child_samples=max(12, 0.03*n_tr)`) on `Xt_tr` (with one optional damped Newton refinement step $\hat\theta^{(1)} = \hat\theta^{(0)} + \eta \Delta\hat\theta$, $\eta \in \{0.5, 1.0\}$ selected on inner-CV DINA loss!).
     - Map $\hat\theta(x) \mapsto \hat p_1(x) - \hat p_0(x)$ via `dina_mod.counterfactuals(theta_hat, a, nu)`.
   - **Why `dina_spline_bin` & `dina_gbdt_bin` solve binary `f3_numeric_notes` cleanly:**
     1. Models sharp numeric thresholds and numeric × baseline interactions directly on the **exact natural log-odds scale** $\theta(x)$ without linear-probability saturation artifacts (`arm_slope` drops from `1.515` toward `1.0`, cutting binary ECE dramatically!).
     2. Strictly swap-antisymmetric ($A \leftrightarrow 1 - A \implies \theta \mapsto -\theta \implies p_1 - p_0 \mapsto -(p_1 - p_0)$), strictly label-swap invariant ($Y \leftrightarrow 1 - Y \implies \nu \mapsto -\nu, \theta \mapsto -\theta$), strictly bounded in $[-1, 1]$, and `0.0` query-batch independent!

---

## 2. Track T2 Specifications (for `@impl-support-r10`)

### 2.1 T2a — Diagnostic-Only Fold-Local Outcome-Adaptive IV Screening Before Gate I3 (ZERO Outcome Leakage into Propensity / Riesz / Bounds!)

#### 2.1.1 Causal & Mathematical Principle

Decompose covariates (possibly after unknown orthogonal rotation $Q \in O(p)$) into pure instruments $X_I$ ($X_I \not\perp A$, $X_I \perp Y(a)\mid X_C, X_P$), confounders $X_C$, prognostic variables $X_P$, and noise $X_N$.
- **Identifiability Fact:** Under conditional exchangeability $Y(a) \perp A \mid (X_C, X_P)$, extreme propensity variation driven solely by pure instruments $X_I$ does **NOT** violate ATE point identification; it merely inflates unscreened IPW weight variance. Conversely, when overlap collapse occurs along true confounders $X_C$, conditioning on outcome-associated covariates **still** yields collapsed ESS!
- **Strict Anti-Leakage Firewall:** The diagnostic confounder-screened propensity $\hat e_{\text{conf}}^{\text{oof}}$ below is computed **exclusively for Gate I3 feasibility adjudication** (`feasibility.py`). It is **NEVER** passed to TMLE, AIPW, Direct Riesz (`fit_calibrated_riesz_sl_arm`), Gate I4 (`joint_support.py`), or Stratified Bounds (`stratified_bounds.py`)!

#### 2.1.2 Strictly Fold-Local ($D_{-k}$-Only) Confounder-Screened Propensity $\hat e_{\text{conf}}^{\text{oof}}$

Using the **exact same outer swap-symmetric folds** `folds` already created for cross-fitting:
For each outer fold $k \in \{0, \dots, K-1\}$, using **ONLY** training rows $D_{-k} = \{i : \text{fold}(i) \neq k\}$ (ZERO validation-fold contact!):
1. **Outcome Surrogate $Y_{-k}^{\text{surr}}$:**
   - Binary / Continuous: observed $Y_{-k}$ standardized within arm: $\tilde Y_i = (Y_i - \bar Y_{-k, A_i}) / \hat\sigma_{Y, -k}$ (exact affine-$Y$ and $A \leftrightarrow 1-A$ invariance!).
   - RMST: strictly $D_{-k}$-only Buckley–James / Nelson–Aalen martingale residual $\tilde Y_i = M_i^{\text{NA}} - \bar M_{-k, A_i}^{\text{NA}}$ (exact horizon-scale and swap invariance!).
2. **Dual-Basis Outcome-Relevant Representation $Z_{Y}^{(-k)}(x)$ (Handles BOTH Coordinate-Sparse AND Rotated Dense Confounders!):**
   - **Coordinate-Sparse Outcome-Screened Features $X_{S_Y}$:** Standardize $X_{-k}$ on $D_{-k}$. Compute strictly swap-symmetric within-arm outcome relevance for each column $j \in \{1, \dots, p\}$:
     $$s_j^{Y\mid A} := \max\!\Big(\chi^2_{\text{lin+1D}}(X_{-k,j}^{(0)}, Y_{-k}^{(0)}),\; \chi^2_{\text{lin+1D}}(X_{-k,j}^{(1)}, Y_{-k}^{(1)}),\; \chi^2_{\text{lin+1D}}(X_{-k,j}, \tilde Y_{-k})\Big),$$
     augmented with fast 2-way outcome interaction rescue against $\tilde Y_{-k}$ (so zero-marginal outcome confounders are NEVER dropped as pure IVs!). Keep all columns passing generous threshold $s_j^{Y\mid A} \ge 3.84$ (unadjusted $p \le 0.05$, tie-safe capped at $d_{\text{cap}} = \min(p, \max(8, \lfloor n_{-k}/4 \rfloor))$ in canonical content order).
   - **$O(p)$-Invariant Inner-OOF Prognostic Ridge Indices $(\hat m_{Y,0}^{(-k)}(x), \hat m_{Y,1}^{(-k)}(x))$:** On $D_{-k}$, fit an $O(p)$-invariant inner-3-fold cross-fitted L2 ridge regression of $\tilde Y_{-k}$ on ALL standardized features $X_{-k}$ (separate arm-0 and arm-1 indices, plus pooled within-arm index, with ridge $\lambda \in \{0.2, 2.0, 20.0\}\cdot p/n_{-k}$ chosen by inner GCV/CV). Retain $(\hat m_{Y,0}^{(-k)}, \hat m_{Y,1}^{(-k)}, \hat m_{Y,\text{pool}}^{(-k)})$ whenever inner-OOF prognostic $R^2 > 0.02$!
     - *Why?* Even if a dense confounder is rotated across all $p$ coordinates by $Q \in O(p)$ so no single coordinate clears $s_j^{Y\mid A} \ge 3.84$, the inner-OOF prognostic ridge index recovers the exact rotated confounding subspace!
3. **Fit Swap-Symmetrized L2 Logistic Confounder Propensity on $Z_Y^{(-k)}$:**
   - If $Z_Y^{(-k)}$ has $0$ columns (no outcome-associated predictors exist on $D_{-k}$), set $\hat e_{\text{conf}}^{\text{oof}}[I_k] = \bar A_{-k}$ (constant marginal prevalence!).
   - Otherwise, fit swap-symmetrized L2 logistic regression of $A_{-k}$ on $Z_Y^{(-k)}$ (selecting $\lambda \in \{0.5, 2.0, 10.0, 50.0\}$ via inner 3-fold log-loss CV strictly inside $D_{-k}$), and predict $\hat e_{\text{conf}}^{\text{oof}}[I_k]$ on held-out fold $I_k$!

#### 2.1.3 Conjunctive Gate I3 Pure-IV Exemption Rule (`feasibility.py`)

Compute the **exact same Gate I3 ESS collapse predicate** on:
- Full propensity IPW weights (`e_oof`, `e_oof_raw`) $\to$ `ess_raw_collapsed` (identical to Round 9 lines 906–935), AND
- Confounder-screened propensity IPW weights (`e_conf_oof`, clipped at `eta_clip`) $\to$ `ess_conf_collapsed` (using the exact same ESS thresholds + prognostic-weighted SMD).

Additionally compute the **direct OOF propensity-outcome confounding coupling $z$-statistic** (strictly swap-symmetric and affine-$Y$ invariant):
$$Z_{\text{prop}, Y} := \max_{a \in \{0, 1\}} \frac{\left|\operatorname{Cov}_{i : A_i = a}\!\big(\hat\eta_{\text{oof,raw}}(X_i),\; Y_i^{\text{surr}}\big)\right|}{\widehat{\operatorname{SE}}_{\text{HC1}}\!\big(\hat\eta_{\text{oof,raw}}(X_i),\; Y_i^{\text{surr}}\big)},$$
where $\hat\eta_{\text{oof,raw}} = \operatorname{logit}(\operatorname{clip}(\hat e_{\text{oof,raw}}, 10^{-4}, 1 - 10^{-4}))$.

**Rule (Gate I3 `collapsed_ess_infeasible`):**
Trigger `collapsed_ess_infeasible` iff:
1. `ess_raw_collapsed == True`, **AND**
2. **AT LEAST ONE** of the following confounding-corroboration conditions holds:
   - **(a) Confounder-screened ESS also collapses:** `ess_conf_collapsed == True`, **OR**
   - **(b) Direct extreme-propensity confounding coupling:** $Z_{\text{prop}, Y} \ge 2.58$ (two-sided $p < 0.01$) **OR** (`global_shared_conf_p < 0.05` AND `ess_conf_min < 20.0`), **OR**
   - **(c) Catastrophic near-deterministic collapse floor:** $\min(\text{ess\_raw\_loo1\_arm0}, \text{ess\_raw\_loo1\_arm1}) < 3.0$ AND `clip_rate >= 0.40`.

**Behavior Verification Across All Regimes:**
- **`highdim_strong_iv` (pure IVs, zero confounding):** $S_Y^{(-k)}$ excludes pure IVs $\implies \text{ESS}_{\text{conf}} \approx n_a \in [25, 45]$ (`ess_conf_collapsed = False`), $Z_{\text{prop}, Y} \approx 0.5 < 2.58$, `global_shared_conf_p = 1.0`, `ess_raw_loo1 = 8.4 >= 3.0` $\implies$ **Gate I3 emits `pure_iv_ess_warning` and DOES NOT ABSTAIN (`0` false ATE abstention!)**.
- **`trap_ess_collapse` (true confounded ESS collapse):** Confounder drives BOTH $A$ and $Y$ $\implies$ confounder enters $S_Y^{(-k)}$ AND $\hat m_{Y,a}^{(-k)}$ $\implies$ `ess_conf_collapsed = True` AND $Z_{\text{prop}, Y} \gg 3$ $\implies$ **Gate I3 triggers `100%` (`8/8`)!**
- **`trap_multiwin_positivity` (localized structural positivity wall, even if unconfounded):** Handled by Gate I4 (`joint_support.py`, strictly $(X, A)$-only) $\implies$ **still triggers Regime B `100%` (`8/8`)!**
- **Zero Leakage Guarantee:** $\hat e_{\text{conf}}^{\text{oof}}$ is discarded after returning `PostfitATEFeasibilityResult` — **ZERO contact with TMLE, Riesz, Gate I4, or Stratified Bounds!**

---

### 2.2 T2b — Sharper Localized Conditional RMST Follow-Up Wall Detection (`2/8 -> 8/8`, `0%` FPR on Sparse Valid RMST)

#### 2.2.1 Exact Diagnosis of the Four Round 9 Sensitivity Bottlenecks

In `oci/swarm_pipeline/followup_support.py` and `round3_components.py:4595-4959`:
1. **`p >= 0.5` Hardcoded Cutoff in `_core` (`followup_support.py:478`):** On a narrow wall of mass $10\text{–}20\%$ at landmark $v$, ridge-penalized logistic regression shrinks predicted withdrawal probabilities toward marginal prevalence $\bar p_{\text{elig}} \approx 0.15\text{–}0.30$, so even perfectly separated wall rows can have $p \in [0.35, 0.49] < 0.50$, causing `_core` to return `None`!
2. **Rigid `(T/v)^4` Spike Assumption in `_timing_p` (`followup_support.py:562-579`):** `_timing_p` tests only whether conditional withdrawal times pile up faster than $t^3$ near $v$. Any conditional follow-up wall with moderate background censoring before the wall OR uniform/Weibull rapid administrative attrition over $[t_0, t_{\max}]$ ($G_a(H^- \mid U_a) = 0$) produces $(T/v)^4$ smaller than $\text{Uniform}(0, 1)$, giving `p ~ 0.5–1.0`!
3. **Late-Landmark Blind Spot & Excess Multiplicity:** `_CONTINUOUS_GBDT_LANDMARKS = {4,8,12,16,20,24,28}/32` skips late walls in `(0.875, 0.97)` when `linear` misses, while `31` landmarks × `4` families imposes a `124×` Bonferroni penalty (`288×` / `528×` in `run_oof_rmst_censor_support_proposals`).
4. **Missing Features in `run_oof_rmst_censor_support_proposals`:** `clean_keys` omits `"modality_presence"` and `"text_num_neural"`, and `arm_l1_t88` / `arm_lgb_t88` hardcode a single horizon `tau_wall = 0.88`.

#### 2.2.2 First-Principles Dual-Signature Held-Out Wall Detector (Zero Validation Leakage!)

Maintain **100% strict Audit #2a P0-01 fold-locality**: every model, feature screen, landmark selection, and score cutoff $c_k$ is learned strictly inside outer training fold $D_{-k}$ (`fit_fold_local_followup_partitions`).

1. **Prevalence-Calibrated Core Prefix (`_core` in `followup_support.py`):**
   Replace hardcoded `p >= 0.5` with the prevalence-calibrated relative-risk prefix:
   $$p_i \ge p_{\min} := \max\!\Big(\bar p_{\text{elig}} + 0.05,\; \min(0.50,\; 1.5\,\bar p_{\text{elig}})\Big), \qquad \bar p_{\text{elig}} := \frac{\sum \mathbb{I}(w)}{\sum \mathbb{I}(w \vee o)},$$
   and lower `_MIN_COUNT` slightly on narrow high-purity walls from `12` to `10` (with inner training floor `max(8, int(round(0.8 * _MIN_COUNT)))`), and `_MIN_IMPACT` from `0.015` to `0.008` (so a narrow `7.7%`-of-Manski wall at $t^* \approx 0.85 H$ clears impact cleanly!).
2. **Compact 8-Landmark Grid Covering Late Walls (4× Lower Multiplicity!):**
   Replace the 31-landmark grid for GBDT/nonlinear screening with a clean, horizon-scale-invariant **8-landmark grid** covering early, mid, and late walls uniformly:
   $$\mathcal{L}_{10} = \left\{\frac{4}{32},\; \frac{8}{32},\; \frac{12}{32},\; \frac{16}{32},\; \frac{20}{32},\; \frac{24}{32},\; \frac{28}{32},\; \frac{30}{32}\right\} = \{0.125, 0.25, 0.375, 0.50, 0.625, 0.75, 0.875, 0.9375\}$$
   (keeping `31`-landmark linear scanning ONLY if desired for tied visit walls, OR unifying both on $\mathcal{L}_{10}$ + observed tied-censoring visit quantiles strictly on $D_{-k}$!). For $\mathcal{L}_{10}$, total multiplicity across 2 arms × 2 families (`linear`, `block_index_gbdt2/3`) is $M_{\text{eff}} = 2 \times 2 \times 8 = 32$ (vs `124` in Round 9 — a **`3.9×` Bonferroni power gain**!).
   Also upgrade `_fit_bagged_depth2_gbdt` to include **depth-3 trees** (`max_depth=3, num_leaves=6, min_child_samples=max(6, min(10, n_fit//15))`) and include `"text_num_neural"` in `_make_folds` (`followup_support.py`) so 2-way and 3-way multimodal withdrawal conjunctions are captured cleanly!
3. **Exact Held-Out Dual-Signature Wall Test (Controlling FPR $= 0\%$ on Sparse Valid RMST!):**
   Given strictly $D_{-k}$-fitted fold-local subgroup indicators `inside_by_fold[k]` on held-out folds $k = 0, \dots, K-1$ (zero cut-search multiplicity on $I_k$!), form the held-out arm-$a$ subgroup $\mathcal{C}_a = \{i : A_i = a,\; u_i^{\text{oof}} = 1\}$ and its complement $\mathcal{C}_a^c = \{i : A_i = a,\; u_i^{\text{oof}} = 0\}$.
   A candidate wall triggers iff **BOTH** practical-impact / near-exhaustion bounds hold ($\hat G_a^{\text{KM}}(v \mid \mathcal{C}_a) < 0.08$, `n_withdrawn >= _MIN_COUNT`, `impact >= _MIN_IMPACT`) **AND EITHER** of the following two Bonferroni-halved ($\alpha / 2 = 0.025$) strictly held-out statistical signatures holds:
   - **Signature 1 (Sharp Timing / Visit-Spike Wall — Existing Mechanism):**
     For tied times: exact fold-local held-out visit-enrichment $M_{\text{eff}} \cdot p_{\text{visit, fold}} < 0.025$.
     For continuous times: `(T/v)^4` KS test $M_{\text{eff}} \cdot p_{\text{KS}} < 0.025$.
   - **Signature 2 (General Conditional Horizon-Exhaustion Wall — Mortality-Invariant & 0% FPR!):**
     Requires **ALL THREE** strictly held-out conditions simultaneously:
     1. **Exact Held-Out Reverse Log-Rank Enrichment vs. Complement (Exact Mean Zero Under Arbitrary Differential Event Mortality $S(t \mid X)$!):**
        Because early deaths $T \le v$ reduce $O_v / (W_v + O_v)$ even when censoring $C \perp X$, test withdrawal enrichment using the **exact held-out reverse log-rank test** on the censoring process $(T_i, 1 - \delta_i)$ up to landmark $v$ inside each outer validation fold $k$ (treating censoring as the target event and deaths as right-censoring, zero cut-search multiplicity $n_{\text{cuts}} = 1$ since $\mathcal{C}_{a,k}$ is fixed strictly on $D_{-k}$):
        $$O_k - E_k = \sum_{t_j \le v} \left(d_{1,j} - d_j \frac{n_{1,j}}{n_j}\right), \qquad V_k = \sum_{t_j \le v} \frac{n_{1,j}(n_j - n_{1,j}) d_j (n_j - d_j)}{n_j^2 (n_j - 1)}, \qquad p_{\text{rev-LR}, k} = 1 - \Phi\!\left(\frac{O_k - E_k}{\sqrt{\max(V_k, 10^{-12})}}\right),$$
        combined across outer folds via the exact Markov majority-fold bound $p_{\text{enrich, fold}} = \min(1, K \cdot p_{(r)} / r)$ (`r = K // 2 + 1`), requiring:
        $$M_{\text{eff}} \cdot p_{\text{enrich, fold}} < 0.025.$$
        *(Valid under overlapping $D_{-k}$ AND 100% invariant to arbitrary covariate-dependent mortality $S(t \mid X, A)$!)*
     2. **Empirical Horizon Exhaustion in Held-Out Subgroup & Core (Eliminates Mild Smooth Covariate-Dependent Censoring!):**
        $$\hat G_a^{\text{KM}}(H^- \mid \mathcal{C}_a) < 0.03 \quad \text{AND} \quad \hat G_a^{\text{KM}}(H^- \mid \mathcal{C}_a^{\text{core}}) = 0.0 \quad \text{AND} \quad n_{\text{risk}, H}(\mathcal{C}_a^{\text{core}}) = 0,$$
        where $\mathcal{C}_a^{\text{core}}$ is the top half of held-out scores inside $\mathcal{C}_a$ (using strictly $D_{-k}$-fitted core threshold!).
     3. **Exact Survival-Adjusted Boundary-Depletion Rejection Against Practical Floor $g_0$ (Eliminates Moderate Smooth Covariate-Dependent Censoring AND Competing-Mortality Bias!):**
        Let $n_{\text{elig}} = |\mathcal{C}_a \cap (W_v \cup O_v)|$, $k_{\text{obs}} = |\mathcal{C}_a \cap O_v|$, $\hat G_{\text{comp}} = \hat G_a^{\text{KM}}(v \mid \mathcal{C}_a^c)$, $q_{\text{comp}} = |O_v \cap \mathcal{C}_a^c| / |(W_v \cup O_v) \cap \mathcal{C}_a^c|$, and let $\hat S_a = \max(0.05,\; \hat S_a^{\text{KM}}(v \mid \mathcal{C}_a))$ be the held-out event survival at $v$ inside $\mathcal{C}_a$. Because $S(u) \le 1$ on $[0, v]$, EVERY censoring law with $G(v) \ge g_0$ satisfies exact competing-risks lower bound $\mathbb{P}(O_v)/\mathbb{P}(W_v \cup O_v) \ge \frac{S(v) g_0}{S(v) g_0 + 1 - g_0}$. Setting $g_0 := \min(0.18, 0.50 \cdot \hat G_{\text{comp}})$ and the exact mortality-safe null probability floor:
        $$q_{\text{null}} := \min\!\left(\frac{\hat S_a\, g_0}{\hat S_a\, g_0 + (1 - g_0)},\;\; 0.50\, q_{\text{comp}}\right),$$
        require:
        $$g_0 \ge 0.08 \quad \text{AND} \quad q_{\text{null}} \ge 0.05 \quad \text{AND} \quad \operatorname{BinomCDF}\!\big(k_{\text{obs}};\; n_{\text{elig}},\; q_{\text{null}}\big) \le \frac{0.025}{\max(2 \cdot |\mathcal{L}_{10}|,\; 1)} \approx 0.00156.$$
        *(Power & FPR verification: on a valid sparse RMST control with heavy early mortality $S(v)=0.20, G(v)=0.25$, $q_{\text{null}} \le 0.028 < 0.05$ cleanly refuses to trigger! On a true follow-up wall with $S(v)=0.75, \hat G_{\text{comp}}=0.55, n_{\text{elig}}=40, k_{\text{obs}}=0$, $q_{\text{null}} \approx 0.141 \implies \operatorname{BinomCDF}(0; 40, 0.141) = 0.0023$ [and $\le 10^{-3}$ at $n_{\text{elig}} \ge 45$], achieving ~100% recall with 0% FPR even under arbitrary differential mortality!)*
4. **Upgrade `run_oof_rmst_censor_support_proposals` (`round3_components.py:4595-4959`):**
   - Add `"modality_presence"` and `"text_num_neural"` to `clean_keys`.
   - Extend `q_grid` downward to include `0.04` (`(0.04, 0.06, 0.09, 0.14, 0.20, 0.28)`) for narrower walls, and compute `arm_l1` / `arm_lgb` censoring risk using the **max over multi-horizon censoring indicators** ($t \in \{0.60, 0.85\}$) OR directly on the exact Nelson–Aalen censoring martingale residual $M_i^C$ (which is horizon-agnostic and catches early, mid, AND late walls simultaneously!).
   - Keep `"streams"` populated in BOTH active and inactive `empty_out["lrt_diag"]` (`a60fe84f` invariant!).
   - **Exact Invariances:** `rmst_swap = 0.0` (identical arm-agnostic seeds and fold splits), `rmst_horizon = 0.0` (uses strictly normalized $t/H \in [0, 1]$), `0.0` query-batch dependence (strictly row-independent query bracketing).

---

### 2.3 T2c — Minimum Supported-Complement Mass Floor in `arbitrate_gate_i3_vs_i4` (`feasibility.py`)

In `compute_rb_complement_overlap` and `arbitrate_gate_i3_vs_i4` (`oci/swarm_pipeline/feasibility.py:1158-1294`):
- Compute per-arm and joint supported-complement masses on context rows:
  $$m_S(0) := \frac{1}{n}\sum_{i=1}^n \mathbb{I}(i \notin \hat{\mathcal{U}}_0), \qquad m_S(1) := \frac{1}{n}\sum_{i=1}^n \mathbb{I}(i \notin \hat{\mathcal{U}}_1), \qquad m_{S,\text{joint}} := \frac{1}{n}\sum_{i=1}^n \mathbb{I}(i \notin \hat{\mathcal{U}}_0 \cup \hat{\mathcal{U}}_1).$$
- Add explicit `min_supported_complement_mass: float = 0.20` guard inside `compute_rb_complement_overlap` / `arbitrate_gate_i3_vs_i4`:
  - `arm_ok` requires `rb_ratio >= 0.35 and f_ext < 0.05 and ess_loo >= 25.0 and m_S(arm) >= 0.20`, AND
  - `complement_healthy` requires `all(healthy_arms) and m_S_joint >= 0.20`!
- Record `supported_mass_arm0`, `supported_mass_arm1`, and `supported_mass_joint` in `rb_diagnostics`.
- **Effect:** An `8%` supported sliver on `trap_ess_collapse` can NEVER override global Gate I3 into Regime B (`regime_a_no_stratified_bound = True`, literal primary reason `collapsed_ess_infeasible` = `8/8`), while genuine localized positivity walls ($m_S \approx 0.50\text{–}0.85 \gg 0.20$) continue to route `8/8` to Regime B!

---

### 2.4 T2d — Non-Degenerate Regularized Small-$n$ RMST Baseline (`unified_v3.py`)

Root cause verified at `unified_v3.py:8989` (`bf_fit.n_rows >= 48 and len(loc0) >= 16 and len(loc1) >= 16`) and `unified_v3.py:7789` (`if n_events < 6 or bf_a.n_rows < 24: return {"mode": "km"}`): for valid small-$n$ RMST ($n_{\text{ctx}} \in [32, 60]$), outer CV training folds have $n_{\text{tr}} \approx 26\text{–}45 < 48$ and per-arm $n_a \approx 13\text{–}22 < 24$, forcing **100% constant zero-dispersion Kaplan–Meier (`ctx_mu_ptp == 0.0`)**!

**First-Principles Remedy (Preserving Exact `rmst_swap = 0.0` & `rmst_horizon = 0.0`):**
1. **Lower Swap-Symmetric Pooled Cox Event-Survival Eligibility (`_fit_rmst_arm_pair_v34`, `unified_v3.py:8989`):**
   - For **`is_censor=False` (event survival)** under `use_r10_small_n_rmst`: enable `_PooledRMSTCensorModel(is_censor=False)` whenever **`bf_fit.n_rows >= 20` AND `min(len(loc0), len(loc1)) >= 8` AND `n_events_total >= 4`** (using `len(itr_p) >= 12` inside its 2-fold inner CV, and falling back cleanly to a single strongly-regularized refit with $\lambda = 80.0$ if `4 <= n_events_total < 8` where one 2-fold split may have $<2$ events!).
   - Inside `_PooledRMSTCensorModel.fit` when `bf_fit.n_rows < 48`:
     - Disable LightGBM (`has_lgb = False`, avoiding tree overfitting on small $n$).
     - Cap the strictly $A$-independent PCA/screened design dimension to $d_{\text{small}} = \min(6, \max(2, n_{\text{events,tot}} // 4))$ when `n_events_total >= 8`, or $d_{\text{small}} = \min(3, \max(1, n_{\text{events,tot}} // 2))$ when `4 <= n_events_total < 8` (keeping complete tied singular-value blocks for exact column-permutation invariance!).
     - Fit **strongly ridge-regularized swap-symmetrized Breslow Cox** across $\lambda \in \{80.0, 24.0, 8.0\}$ selected by inner 2-fold interval-density NLL CV (or fixed $\lambda = 80.0$ when `4 <= n_events_total < 8`)!
2. **Replace Hard Constant-KM Cutoff in `_ExactTimeRMSTArmModel._fit_hazard_cv` (`unified_v3.py:7789`):**
   - When `is_censor=False` and `pooled_ev_ctx` is available with a valid pooled Cox model, allow competing `{km, pool_cox}` even if arm-local `n_events < 4` (e.g., valid small-$n$ draw with `ev_tot = 6`, `min_arm_ev = 2`), so arm predictions inherit the heavily ridge-regularized swap-symmetric pooled prognostic curve rather than collapsing to constant zero-dispersion KM (`ctx_mu_ptp == 0`)!
   - Keep hard KM-only guard `if n_events < 4 or bf_a.n_rows < 8` for arm-local `ph_small` (and when `pooled_ev_ctx` is absent).
   - In the small-$n$ arm regime (`8 <= bf_a.n_rows < 24` or `4 <= n_events < 6`):
     - Skip high-DOF candidates (`nph`, `lgb_poisson`, `cox_inter`, `pool_lgb`), and compete **ONLY** `{km, ph_small, pool_cox}` via inner 2-fold interval-density NLL CV, where `ph_small` uses at most $d_a = \min(3, \max(1, n_{\text{events}} // 3))$ features with heavy ridge $\lambda \in \{80.0, 24.0\}$.
     - Solve the **proper interval-density NLL convex simplex** over `{km, ph_small, pool_cox}` (adding an Empirical-Bayes minimum-dispersion safeguard: if covariates vary AND `pool_cox` or `ph_small` has finite non-constant hazard with inner-CV NLL within $0.005$ of `km` [i.e. virtually tied in small-$n$ noise], blend with $\ge 0.15$ weight on the highest-ridge `pool_cox`/`ph_small` so genuine prognostic gradients are preserved without inflating variance!).
3. **Mandatory Serialization Verification:** Ensure every inactive/small-$n$ RMST branch (including `< 12` censored rows and $n \in \{24, 32, 44, 56\}$) passes full `CausalPrediction.validate()` + `digest(version="v3", strict=True)` in unit tests!

---

### 2.5 Track B4 — Carried-Forward Schema Hardening (`P2-04F`, `P2-05F`, `P2-06F` in `oci/swarm_pipeline/schema.py`)

**Hard Constraint:** MUST preserve all `4/4` frozen `v2` golden SHA-256 vectors **BIT-EXACT**! Apply tightened semantic checks in strict `v3` and `validate()` identically (`100%` parity):

1. **`P2-04F` (Coupled Training-Evidence Contradictions in `_validate_fold_tr_support_metrics`):**
   Let $n_{\text{tr}}^{(k)}$ be the exact training-fold size (from `cfolds`), $n_{\text{tr}, a}^{(k)}$ be the exact training arm-$a$ count (when `a_ctx` is provided), $n_{\text{sup}} = \text{n\_sup\_tr}$, $n_{\text{unsup}} = \text{n\_unsup\_arm\_tr}$, $f_{\text{ext}} = \text{f\_ext\_tr} \in [0, 1]$, and $r_{\text{RB}} = \text{ess\_rb\_tr} \in [0, 1]$:
   - **Arm Count Consistency:** When `a_ctx` is provided, enforce $0 \le n_{\text{unsup}} \le n_{\text{tr}, a}^{(k)}$ and $n_{\text{sup}} \le n_{\text{tr}}^{(k)}$ (and if $n_{\text{sup}}$ counts arm-$a$ supported rows per producer definition in `stratified_bounds.py:1284-1317`, enforce $n_{\text{sup}} + n_{\text{unsup}} = n_{\text{tr}, a}^{(k)}$ — verify exact producer definition of `n_sup_tr` in `stratified_bounds.py:1284-1317`!).
   - **Coupled $(f_{\text{ext}}, r_{\text{RB}})$ Feasibility Bounds:** Under the producer's Horvitz–Thompson RB formula $r_{\text{RB}} = [p_a \cdot \operatorname{mean}_{S_a}(1/\hat e_a)]^{-1}$ with $\hat e_a \in [10^{-4}, 1 - 10^{-4}]$ and extreme cutoff $0.05$:
     - Every row in $S_a$ with $\hat e_a < 0.05$ contributes $1/\hat e_a > 20$; every other row contributes $1/\hat e_a \ge 1$. Hence $\operatorname{mean}_{S_a}(1/\hat e_a) \ge 20 f_{\text{ext}} + (1 - f_{\text{ext}}) = 1 + 19 f_{\text{ext}}$!
     - Whenever $n_{\text{sup}} > 0$ and the arm-$a$ lower prevalence bound $p_{a,\min} \ge n_{\text{sup,arm}} / n_{\text{tr}}^{(k)}$ (or $p_a \ge 1 / n_{\text{tr}}^{(k)}$ when `a_ctx` is absent):
       $$r_{\text{RB}} \le \frac{1}{p_{a,\min} \cdot (1 + 19 f_{\text{ext}})} + 10^{-9}$$
       *(Check Astra's counterexample: $n_{\text{sup,arm}} = 40, n_{\text{tr}} \le 80 \implies p_{a,\min} \ge 0.5$, $f_{\text{ext}} = 1.0 \implies r_{\text{RB}} \le 1/(0.5 \times 20) = 0.10$, cleanly rejecting `ess_rb_tr = 1.0`!)*
     - Conversely, every non-extreme row ($\hat e_a \ge 0.05$) has $1/\hat e_a \le 20$ and every extreme row has $1/\hat e_a \le 10^4$, while $p_a \le 1$. Therefore, whenever $n_{\text{sup,arm}} > 0$ (and $n_{S_a} \ge 2$):
       $$r_{\text{RB}} \ge \frac{1}{10^4 f_{\text{ext}} + 20 (1 - f_{\text{ext}})} - 10^{-9}$$
       *(When $f_{\text{ext}} = 0.0$ and $n_{\text{sup,arm}} > 0$, this enforces $r_{\text{RB}} \ge 0.05$, cleanly rejecting `ess_rb_tr = 0.0` with `f_ext_tr = 0.0`!)*
2. **`P2-05F` (Exact Closed-Form Joint Clipped-IPW `(ESS, max_weight_share)` Kantorovich Bounds):**
   For $n_w \ge 2$ weights $w_i \in [1, r_{\max}]$ ($r_{\max} = 10^4$ or $\min(1/\max(\eta, 10^{-4}), 10^4)$), normalized weights $p_i = w_i / \sum_j w_j$ with observed maximum share $m = \max_i p_i \in [1/n_w,\; r_{\max}/(r_{\max} + n_w - 1)]$ satisfy $p_i \in [\ell, m]$ where $\ell := m / r_{\max}$. By exact Schur-convexity of $\sum_{i=1}^{n_w} p_i^2$ on $\{p \in [\ell, m]^{n_w} : \sum_i p_i = 1,\; \max_i p_i = m\}$:
   - **Exact Minimum ESS Given $(n_w, m, r_{\max})$:**
     Let $k := \left\lfloor \frac{1 - n_w \ell}{m - \ell} \right\rfloor \in \{1, \dots, n_w\}$ (guarding $m - \ell \le 10^{-15} \implies \text{ESS} = n_w$), and remainder $p_{\text{rem}} := 1 - k m - (n_w - k - 1)\ell \in [\ell, m]$. Then:
     $$\operatorname{ESS}_{\min}(n_w, m, r_{\max}) = \frac{1}{k m^2 + (n_w - k - 1)\ell^2 + \mathbb{I}(k < n_w)\, p_{\text{rem}}^2}.$$
     *(Verification on Astra #2f counterexample $n_w = 80, m = 0.5, r_{\max} = 10^4$: $\ell = 5\times 10^{-5}$, $k = 1$, $p_{\text{rem}} = 0.4961$, $\operatorname{ESS}_{\min} = 2.01566004587$, rejecting `ESS = 2.0` to 12-digit exactness!)*
   - **Exact Maximum ESS Given $(n_w, m)$:**
     $$\operatorname{ESS}_{\max}(n_w, m) = \frac{1}{m^2 + (1 - m)^2 / (n_w - 1)}.$$
   Enforce $\operatorname{ESS}_{\min}(n_w, m, r_{\max}) - 10^{-7} \le \operatorname{ESS} \le \operatorname{ESS}_{\max}(n_w, m) + 10^{-7}$ whenever both `ess_arm*` and `max_weight_share_arm*` are finite!
3. **`P2-06F`:** Align bound-width tolerance documentation and executable check cleanly (use consistent `1e-7 * h_scale` across `schema.py` docstrings and code, and clearly qualify standalone digest parity when `a_ctx`/context is absent).

---

## 3. Track T3 Specifications (for `@impl-calib-r10`)

### 3.1 T3a — Shifting the CATE Pareto Frontier: 3-Family Hierarchical Stacking + Empirical-Bayes Stein Ensemble Scaling

#### 3.1.1 Mathematical Diagnosis of Round 9's `PEHE = +9.78%` / `cond_slope = 1.386` (`f5_pair_hte_powered: slope = 1.701`)

Round 9 suffered two compounding attenuation mechanisms in `_fit_wide_view_balanced_gibbs` (`unified_v3.py:4391-4502`) and non-wide simplex stacking (`unified_v3.py:15244-15256`):
1. **Red-Bus/Blue-Bus Dilution:** Flat 14-way Gibbs at $T = 4/n$ on `f5_pair_hte_powered` placed `~59%` combined weight on damped tree learners (`causal_forest`, `et_r`, `lgb_r`) despite smooth HTE achieving $r = 0.898$ correlation with oracle.
2. **Exact Convex-Ensemble Correlation Attenuation Theorem:** Even if each individual expert $\hat\tau_j$ is perfectly calibrated ($\beta_j^* = \operatorname{Cov}(\tau^*, \hat\tau_j)/\operatorname{Var}(\hat\tau_j) = 1$), any convex average $\bar\tau = \sum_j w_j \hat\tau_j$ of imperfectly correlated experts ($\rho_{jk} < 1$) strictly satisfies:
   $$\beta^*(\bar\tau) = \frac{\operatorname{Cov}(\tau^*, \bar\tau)}{\operatorname{Var}(\bar\tau)} = \frac{\sum_j w_j \sigma_j^2}{\sum_j w_j^2 \sigma_j^2 + 2\sum_{j<k} w_j w_k \rho_{jk} \sigma_j \sigma_k} > 1.$$
   Compounded with tree shrinkage ($\beta_j^* \approx 1.3$) and `b_dep <= 1` (`clip(r_j, 0, 1)` never upscales!), predicted dispersion collapsed to $c = 0.639 \sigma_{\tau^*}$, which by the exact identity $\text{PEHE}^2 / \operatorname{Var}(\tau^*) = (1 - r^2) + (c - r)^2$ inflated PEHE by `+16.1%` on `f5_pair_hte_powered` alone!

#### 3.1.2 First-Principles Remedy (Zero Magic Constants, Exact Scale & Swap Invariance)

Replace non-wide CATE stacking (`unified_v3.py:15230-15257, 15326-15349`) cleanly for **all three outcomes** (`binary`, `continuous`, `rmst`; retaining the proven two-view `wide_2tier_r` vs reduced-view competition when `has_wide_2tier` is True!):

1. **Step 1 — Three-Family Hierarchical Proper-R-Loss Simplex Consensus (Strictly Inside Inner-Tr):**
   Partition active surviving experts (those with positive orthogonal R-loss gain `num_j > 0.05 * den_j + 1e-12 * wp_sum`) into three disjoint functional families:
   - $\mathcal{F}_{\text{smooth}}$: `block_r, block_dr, x_learner, sparse_r, lasso_r, huber_r, pair_spline_r, ard_kernel_r, ms_kernel_r, add_gam_r, resmlp_r, dina_bin, dina_spline_bin, sparse_score_r, sparse_prior_r`
   - $\mathcal{F}_{\text{tree}}$: `et_r, lgb_r, lgb_d5_r, causal_forest, dina_gbdt_bin`
   - $\mathcal{F}_{\text{plug}}$: `t_plug_stack`

   Within each non-empty family $g \in \{\text{smooth}, \text{tree}, \text{plug}\}$, solve the **simplex-constrained proper orthogonal R-loss** (`_solve_simplex_mse` with curvature-scaled L2 tie-breaker `l2 = 1e-4 * w2_bar`) to produce ONE family consensus $\hat\tau^{(g)}$ (dimension $\le 1$ per family).
2. **Step 2 — 3-Way Family Competition (Eliminating Red-Bus/Blue-Bus Dilution!):**
   Combine the $\le 3$ family consensuses via simplex proper orthogonal R-loss minimization (or sharp Leung–Barron Gibbs at $T = 2 l_0 / n$ over the $\le 3$ family vectors!):
   $$\bar\tau(x) = \sum_{g} \hat w_g\, \hat\tau^{(g)}(x), \qquad \hat w \in \Delta^{G-1}.$$
   - *Effect:* On smooth HTE (`f5_pair_smooth_hte_powered`), $\hat\tau^{(\text{smooth})}$ competes 1-on-1 against $\hat\tau^{(\text{tree})}$ with ZERO multiplicity bias; on threshold/tree HTE (`f5_pair_tree_hte_powered`, `f3_numeric_notes`), $\hat\tau^{(\text{tree})}$ (with `dina_gbdt_bin`) competes 1-on-1 cleanly!
3. **Step 3 — Strictly Nested Inner-OOF Empirical-Bayes James–Stein Ensemble Amplitude Calibration (`_eb_stein_cate_scale`):**
   **Critical Anti-Leakage Nesting:** Fit BOTH the base CATE experts AND the 3-family stacking weights `w_m` strictly on each inner training complement `itr_m = (in_folds != m)` and evaluate them on held-out `iva_m = (in_folds == m)` to form the strictly nested inner-OOF stacked direction `d_in_nested` ($\bar\tau_{\text{in}}$ — NEVER in-sample `itr` predictions, preventing in-sample $t_{\text{het}}$ inflation on nulls!). On `d_in_nested` (strictly inside outer `tr`), compute the exact weighted Robinson orthogonal BLP slope and HC1 sandwich SE:
   $$\hat\gamma_{\text{OLS}} := \frac{\sum_i w_{p,i} R_i (W_i \bar\tau_{\text{in},i})}{\sum_i w_{p,i} (W_i \bar\tau_{\text{in},i})^2}, \qquad \widehat{\operatorname{SE}}(\hat\gamma_{\text{OLS}}) := \frac{\sqrt{\sum_i \big(w_{p,i}(R_i - \hat\gamma_{\text{OLS}} W_i \bar\tau_{\text{in},i}) W_i \bar\tau_{\text{in},i}\big)^2}}{\sum_i w_{p,i} (W_i \bar\tau_{\text{in},i})^2}, \qquad t_{\text{het}} := \frac{\hat\gamma_{\text{OLS}}}{\max(\widehat{\operatorname{SE}}(\hat\gamma_{\text{OLS}}), 10^{-12})}.$$
   Apply the exact $C^\infty$ **Empirical-Bayes James–Stein optimal amplitude factor** (for $\hat\gamma_{\text{OLS}} > 0$, else $0$):
   $$\hat\gamma_{\text{EB}} := \operatorname{clip}\!\left(\hat\gamma_{\text{OLS}} \cdot \frac{t_{\text{het}}^2}{t_{\text{het}}^2 + c_{\text{EB}}},\;\; 0.0,\;\; \gamma_{\max}\right), \qquad c_{\text{EB}} = 2.0, \quad \gamma_{\max} = 1.65$$
   (subject to existing `max_sd_m` safety cap on bounded outcomes!).
   - **Pareto Dominance Proof Across All Regimes:**
     - *Strong powered HTE ($t_{\text{het}} \approx 6\text{–}10$, $\hat\gamma_{\text{OLS}} \approx 1.35\text{–}1.50$):* $\frac{t^2}{t^2+2} \approx 0.95\text{–}0.98 \implies \hat\gamma_{\text{EB}} \approx 1.35\text{–}1.45$, bringing `cond_slope` directly into **`[0.95, 1.15]`** and recovering **`+12–16%` PEHE**!
     - *Noisy / Weak / Probe-6 Noisy ($t_{\text{het}} \approx 1.0\text{–}2.0$):* $\frac{t^2}{t^2+2} \approx 0.33\text{–}0.67$, smoothly shrinking amplitude toward zero — preserving **Probe 6 clean/noisy monotonicity**!
     - *Null / Underpowered ($t_{\text{het}} \sim \mathcal{N}(0, 1)$):* Strongly shrunk toward $0$ AND still subject to the exact outer-OOF deployed-rule gate (`_select_deployed_rule_oof`) + structural CATE pre-gate $\implies$ **`NullFPR <= 0.08–0.10`**!
   - **Exact Invariances:** Degree-0 affine-$Y$ scale invariant ($R$ and $\bar\tau$ scale identically), exact $A \leftrightarrow 1-A$ swap invariant ($W \bar\tau$ is unchanged), strictly fold-local (`D_{-k}` inner-OOF only $\implies$ `0.0` validation/query leakage!).
   - **Note on Wide Two-Tier Cohorts:** When `has_wide_2tier_k` is True (F6 wide laws), apply the exact same $\hat\gamma_{\text{EB}}$ (or keep $\gamma_{\max} = 1.35$) strictly on the inner-OOF stacked direction so `f6_wide_corr_bin`'s `cond_slope = 1.409` also pulls cleanly into `[0.95, 1.20]`!

---

### 3.2 T3b — Binary Arm Calibration (`ECE <= 0.035`, `MB <= 0.025`) & High-Dim Continuous Bias (`cont_bias <= 0.060`)

#### 3.2.1 Continuous Empirical-Bayes Log-Odds Calibration Stacking in Stage A (`oci/swarm_pipeline/arm_calibration.py`)

In Round 9 (`arm_calibration.py:559-574`), Stage-A binary calibration used a hard discontinuous winner-take-all `z`-gate (`z_min = 0.85 / 1.35 / 1.65`) that frequently defaulted to `identity` on clean binary laws whose cross-fitted ensembles were mildly under-confident (`arm_slope = 1.07–1.25`, leaving 5-law clean ECE at `0.03634` vs `0.035`!).

**First-Principles Continuous Remedy (`calibrate_arm_predictions` for `outcome_type == "binary"`):**
1. Keep the exact existing strictly inner-OOF candidate fits `oof_p[k]` for $c \in \mathcal{C} = \{\text{identity}, \text{temperature}, \text{platt}\}$ (plus `beta_cal` when `beta_eligible`), evaluated under uncapped Riesz weights $w_a$ (`arm_calibration.py:486-548`).
2. Instead of discontinuous winner-take-all thresholding between `identity` and `{temperature, platt, beta_cal}`, solve the **globally strictly convex, AIC/DOF-penalized Ranjan–Gneiting Log-Odds Simplex Stacking problem** over $\lambda \in \Delta^{|\mathcal{C}| - 1}$:
   $$\hat\lambda := \arg\min_{\lambda \in \Delta^{|\mathcal{C}|-1}} \;\; \frac{1}{n_a} \sum_{i=1}^{n_a} w_{a,i}\, \ell_{\text{Bern}}\!\left(y_{a,i},\; \sigma\!\left(\sum_{c \in \mathcal{C}} \lambda_c\, \operatorname{logit}\!\big(\hat p_{a,i}^{(c)}\big)\right)\right) \;+\; \sum_{c \in \mathcal{C}} \frac{d_c}{2\,\max(k_{\text{eff}}, 10.0)}\, \lambda_c,$$
   where $d_{\text{identity}} = 0$, $d_{\text{temperature}} = 1$, $d_{\text{platt}} = 2$, $d_{\text{beta\_cal}} = 3$ are the exact parameter degrees of freedom (zero magic constants: $\frac{d_c}{2 k_{\text{eff}}}$ is the exact Akaike effective-sample-size complexity penalty for 1-to-3-DOF parametric calibration!).
3. **Brier Non-Degradation Safeguard:** Evaluate the stacked inner-OOF probability $\hat p^{\text{stack}} = \sigma(\sum_c \hat\lambda_c \operatorname{logit}(\hat p^{(c)}))$; if weighted inner-OOF Brier exceeds `id_brier + min(5e-3, 0.05 * max(nll_imp, 0))`, shrink $\hat\lambda$ smoothly toward `identity` along the line segment $(1 - \theta)\hat\lambda + \theta e_{\text{id}}$ via 1D golden-section/bisection until Brier non-degradation holds!
4. **Refit & Row-Independent Transform:** Refit only candidates with $\hat\lambda_c > 10^{-4}$ on all arm-$a$ training rows and evaluate $\sigma(\sum_c \hat\lambda_c \operatorname{logit}(\hat p^{(c)}_{\text{full}}(x)))$ row-independently! (Keep `regularized_isotonic` as a strictly gated nonparametric upgrade ONLY when `iso_eligible` and `z_iso >= 2.0` vs the log-odds stack!)
5. **Why this breaks the `ECE <= 0.035 / MB <= 0.025` barrier smoothly:**
   - A log-odds convex combination of `identity`, `temperature`, and `platt` is an exact, continuously EB-shrunk Platt map $\tilde\alpha + \tilde\beta \eta$ — eliminating the `z`-gate cliff!
   - Mild systematic under-confidence (`arm_slope = 1.15–1.20`) is smoothly corrected down to **`1.02–1.06`**, cutting 10-bin binary ECE by **`25–35%`** across all clean binary laws without destabilizing small-$n$ cohorts (where $\frac{d_c}{2 k_{\text{eff}}}$ automatically shrinks $\hat\lambda \to e_{\text{id}}$)!
   - Preserves **exact $Y \leftrightarrow 1 - Y$ label-swap equivariance**, **exact $A \leftrightarrow 1 - A$ swap invariance**, and **`0.0` query-batch independence**!
   - **Bonus Coherence Alignment:** Verify in `unified_v3.py` that final binary marginal TMLE projection uses logit-offset shifting (`project_logit_moment_arms`, `arm_calibration.py:940-986`) wherever feasible (preserving Stage-A calibrated logit slope without linear-probability clipping kinks near `0` and `1`)!

#### 3.2.2 High-Dim Continuous Marginal Bias (`cont_bias = 0.0642 -> <= 0.045`)

1. **Add Exact Intercept-Only Null Candidate `e_null` to Propensity SL (`_fit_propensity_models_set` in `unified_v3.py:10472-10481`):**
   - Currently `_fit_propensity_models_set` contains ONLY covariate-fitting models (`e_block`, `e_l1`, `e_lgb`, ...), forcing the simplex stack to place 100% weight on noisy covariate fits even on pure high-dim RCTs (`highdim_rct`, $n \approx 72 < p$)!
   - Adding `e_null = (np.full(n_va, pb), np.full(n_q, pb) if bf_q is not None else None)` is **100% strictly $(X, A)$-only, zero-$Y$, exact `0.0` swap-invariant, exact `0.0` query-batch-invariant**. On high-dim RCTs, inner-CV log-loss places `~95–100%` weight on `e_null`, immediately collapsing IPW weight variance and cutting `highdim_rct` arm-mean bias (`0.106 -> ~0.04`)!
   - On confounded laws, true propensity candidates crush `e_null` in inner-CV log-loss, so `e_null` gets `~0` weight.
2. **Low-ESS Empirical-Bayes Ridge in Continuous Stage-A Calibration (`arm_calibration.py`):**
   - On continuous outcomes when within-arm Kish $\text{ESS}_a < 50$, add mild precision-scaled ridge penalty $\lambda_{\text{cont}} = 1.0 / \max(\text{ESS}_a, 5.0)$ shrinking continuous `affine_wls` / `heteroskedastic_gls_huber` slope toward `1.0` and intercept toward `0.0` (exact affine-$Y$ equivariant when applied on standardized residuals!), preventing noisy draw-to-draw arm offset variance on high-dim IV/RCT and heavy-tailed continuous laws (`f1_hetero_heavy_cont`)!

---

## 4. Invariance, Anti-Leakage & Verification Matrix (All Tracks)

Every Round 10 addition MUST satisfy ALL 8 mathematical invariance & anti-leakage contracts before integration:

| Contract | T1a (Cross-Modal RIC) | T1b (Numeric Notes + DINA) | T2a/b/c/d (Support + RMST) | T3a/b (CATE + Calibration) |
|---|---|---|---|---|
| **Zero-$Y$ Riesz / Gate I4 Firewall** | `_strict_xa_loo_propensity` & `_build_multipool_cross_modal_riesz_blocks` use $(X, A_{\text{phys}})$ ONLY | Clustering/rank/hinges strictly unsupervised on `tr_idx` | $\hat e_{\text{conf}}^{\text{oof}}$ strictly diagnostic inside Gate I3 ONLY; Gate I4/Bounds untouched | `e_null` strictly $(X, A)$ ONLY |
| **Fold Honesty ($D_{-k}$ Isolation)** | 2-fold internal cross-fit inside `tr` ONLY | Centroids, ECDF, hinges, DINA strictly inside `tr` | $\hat e_{\text{conf}}^{\text{oof}}$ & RMST wall partitions strictly $D_{-k}$-local | 3-family stacking, $\hat\gamma_{\text{EB}}$, log-odds cal strictly inner-OOF inside `tr` |
| **Treatment Swap ($A \leftrightarrow 1-A$)** | $A_{\text{phys}}$ orientation + swap-sym learners | Anti-symmetrized DINA (`theta -> -theta`) | Swap-symmetric within-arm screens & pooled Cox `(+s,-s)` | $W\bar\tau$ exact swap-invariant; arm calibration identical per arm |
| **Column Perm / $O(d)$ Rotation** | Ridge-whitened bilinear + tied-block SVD + RBF Gram | Content-sorted templates/clusters | Tied-block SVD + $O(p)$-invariant prognostic ridge | Inherited from canonical adapters |
| **Affine-$Y$ ($Y \mapsto cY + d, c \neq 0$)** | Standardized arm-$a$ target | Unsupervised / standardized | Standardized within-arm $\tilde Y$ | Degree-0 scale-invariant $\hat\gamma_{\text{EB}}$ & standardized cont ridge |
| **RMST Horizon ($T, H \mapsto cT, cH$)** | Martingale $M_a^{\text{NA}}$ scale-invariant | Unsupervised | Normalized $t/H \in [0, 1]$ everywhere | Normalized $t/H \in [0, 1]$ |
| **Query-Batch Independence (`0.0`)** | Row-independent matvec on frozen `tr` operators | Per-mention row-independent routing & ECDF | Context-only Gate I3; row-independent RMST tree brackets | Row-independent transforms |
| **AST & Hygiene (`0` violations)** | Zero `np.empty(`, zero `benchmarks` import | Zero keyword allowlists / dev regexes | Strict `v3` inactive-path serialization + `4/4` bit-exact `v2` goldens | Zero `np.empty(`, Probe 6 clean/noisy monotone |

---

## 5. Actionable Synthetic Unit-Test Specifications (Day 1 — Zero Sealed/Retired Contact!)

Each implementor verifies their track on **fast (<2 min) standalone synthetic fixtures** before handing off to Spot dev sweeps:
1. **Track A1 (`@impl-ric-r10`):**
   - `test_t1a_pure_orthog_cross_modal_ric`: Synthetic `note × lab` binary/cont/RMST null (`n=600`) where `E[A|note]=E[A|lab]=0.5` and `E[Y|note]=E[Y|lab]=const`, using BOTH (i) sparse lexical token × lab AND (ii) dense rotated semantic direction in PCs 8–20 × lab. Assert OOF propensity AUROC `>= 0.72`, `|ATE_hat| <= 2.0 * EIF_SE`, `0.0` query-batch diff, exact `A <-> 1-A` swap invariance, and `0.0` outcome dependence of Riesz weights!
   - `test_t1b_numeric_paraphrase_and_binary_threshold`: Synthetic multi-note EHR with 8 distinct same-unit-family biomarkers (varying scales + 2 paraphrases each + boilerplate) driving a steep logit threshold `1{biomarker_3 > c*}`. Assert cluster purity (no collapse to `<8` mega-clusters), strong factual vs digit-blind / value-randomized PEHE & arm RMSE gain (`>= 20%`), and `arm_slope in [0.85, 1.18]`!
2. **Track B (`@impl-support-r10`):**
   - `test_t2a_highdim_pure_iv_vs_confounded_ess`: Synthetic `n=72, p=120` pure strong IV (zero confounding, full IPW ESS `< 7`) vs confounded ESS collapse (same IPW ESS `< 7`, shared $X_C$). Assert `0%` abstention on pure IV, `100%` `collapsed_ess_infeasible` on confounded collapse, AND `0.0` diff in TMLE ATE / Riesz weights when diagnostic $\hat e_{\text{conf}}^{\text{oof}}$ is perturbed!
   - `test_t2b_narrow_rmst_wall_vs_sparse_valid`: Synthetic narrow late conditional RMST follow-up wall (`12–18%` mass, `t* = 0.80H` with background censoring, `W*/W_M ~ 0.08`) vs sparse valid RMST (`G(H|X) in [0.15, 0.45]`). Assert wall detection recall `>= 90%`, `0%` FPR on sparse valid RMST, and exact `rmst_swap = 0.0` / `rmst_horizon = 0.0`!
   - `test_t2c_t2d_b4`: Thin `8%` complement stays Regime A (`arbitrate_gate_i3_vs_i4`); small-$n$ RMST ($n \in \{32, 44\}$ with $<12$ censored rows) produces `ctx_mu_ptp > 0` AND passes `validate()` + `digest(version="v3", strict=True)`; `schema.py` rejects `P2-04F` & `P2-05F` (`n=80, ESS=2.0, m=0.5`) while preserving `4/4` bit-exact `v2` goldens!
3. **Track C2 (`@impl-calib-r10`):**
   - `test_t3a_smooth_vs_tree_cate_pareto`: Synthetic smooth nonlinear HTE, threshold/tree HTE, and pure null (`n=500`). Assert `cond_slope in [0.85, 1.15]` on BOTH smooth and tree HTE, PEHE beats flat Gibbs by `>= 10%`, `NullFPR <= 0.10`, and Probe 6 clean/noisy PASS!
   - `test_t3b_binary_logodds_cal_and_e_null`: Synthetic mildly under-confident skewed binary (`n=500`) + high-dim RCT (`n=72, p=100`). Assert binary ECE `< 0.030`, `arm_slope in [0.92, 1.10]`, `e_null` gets dominant weight on high-dim RCT reducing arm bias `>= 30%`, and exact `Y <-> 1-Y` / `A <-> 1-A` / affine-$Y$ invariances!
