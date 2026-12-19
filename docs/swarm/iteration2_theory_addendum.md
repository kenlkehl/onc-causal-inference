# Iteration 2 Theoretical Addendum: Distribution-Free Defenses Against Residual-Confounding CATE Leakage, Finite-Sample CI Undercoverage, Heavy-Tailed Skewed Continuous Nuisances, and Exact Discrete-Time Right-Censored RMST

**Author:** Causal & Statistical Learning Theorist (`@theorist`)  
**Companion To:** [`docs/swarm/theoretical_bounds.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/theoretical_bounds.md), [`docs/swarm/final_hillclimb_and_bounds_report.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/final_hillclimb_and_bounds_report.md), and [`docs/swarm/red_team_flaw_audit.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/red_team_flaw_audit.md) (`@red-team` #75 aligned)  
**Reproducible Verification Suite:** [`scripts/swarm/theory_scripts/verify_iteration2_addendum.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/verify_iteration2_addendum.py) (`5/5` lightweight CPU tests passing in `<2s`)

---

## Executive Summary of Implementation-Ready Upgrades for `UnifiedCausalPipelineV2`

All four specifications below are **100% distribution-free and DGP-agnostic** (zero hardcoded clinical terms, zero DGP-tailored thresholds). Each directly resolves a structural statistical gap uncovered by blind Tier 2 (`#61`) and external Tier 3 (`#65`):

| Failure Mode Exposed (Tier 2 / Tier 3) | Root Mathematical Mechanism | General-Purpose Drop-In Fix for `UnifiedCausalPipelineV2` |
|---|---|---|
| **1. Residual confounding + double-dipped CATE leakage + arm-1 inversion** (`NullSD 0.06–0.14` on Tier 3 nulls; `aml02_null` `LSlp=-3.47`; low-ESS negative `HetSkill`) | (a) Correlated nuisance bias creates quadratic heterogeneous R-target $\frac{u\delta_m}{v+u^2}$ (Thm 1.1) and collapses $M_{\text{eff}} \to 1$; (b) in-sample double-dipping across 30+ experts on `D_oof` inflates spurious $\hat\tau$ that overpowers weak $\hat b$ inside $\hat\mu_1 = \hat b + \frac{1}{2}\hat\tau$, inverting arm 1 (Thm 1.4, `@red-team` P0-1/P0-2). | (i) Enforce **nuisance capacity dominance** ($\mathcal{F}_{\text{nuis}} \supseteq \mathcal{F}_\tau$) + prune to `8–10` orthogonal CATE experts; (ii) **mandatory nested LOFO-CV** CATE stacking + gating (zero `D_oof` double-dipping); (iii) **lower-bounded $M_{\text{gate}}$ + leverage-ESS** $n_{\text{eff,het}}$ James–Stein gate (eqs. 1.7–1.8); (iv) **OOF proper-scoring arm-coherence guard** rejecting any $\gamma$ that degrades factual arm Brier/LL (Thm 1.4). |
| **2. Finite-sample ATE CI undercoverage** (`81.8%` Tier 2, `68.8%` Tier 3 vs `95%` nominal; `rep_SE/eif_SE = 0.67–0.85` on low-ESS) | Aggressive `eta_clip = clip(0.8/sqrt(n), 0.02, 0.05)` truncates EIF SE by `23–33%` (`@red-team` P0-3), while pooled $\widehat V_{\text{EIF}}/n$ ignores heavy-tail kurtosis ($\kappa_4 \gg 3$), cross-fold nuisance dispersion $\widehat V_{\text{fold}}$, and L2-outlier product bias $R_{2,n}$ (Thm 2.1). | **Prevalence-aware gentle `eta_clip`** ($\le 0.01$ for EIF variance, eq. 2.2a) + $\widehat V_{\text{ATE}} = \max(\widehat V_{\text{EIF},n},\, \widehat V_{\text{fold}})$ + **kurtosis/IPW-adjusted Student-$t$ df** $\nu_{\text{eff}} = \min(\nu_{\text{IPW}}-2, \nu_{\text{IF}})$ (eqs. 2.2–2.4) + fix $R_{2,n}$ upstream via MR-Huber + frozen clinical embeddings. |
| **3. Heavy-tailed / skewed continuous RFF confounding** (`3/4` Tier 2 CI misses; `Cont R² 0.487` vs `0.974`) | Raw Huber cuts Student-$t_4$ variance by **`28.9%`** with finite 4th moment, **but** shifts location by `-0.108` SD under skewed `Exp(1)-1`, breaking EIF product orthogonality (Thm 3.1). | **2-Step Mean-Recentered Huber nuisances** (fold-local scalar + regularized scale-linear recentering, eqs. 3.3–3.4) stacked with L2 learners under **strictly proper OOF L2 MSE**, plus **Huber R-learner** (exact skewness invariance when $\varepsilon_1 \stackrel{d}{=} \varepsilon_0$, eq. 3.5!). |
| **4. Missing right-censored survival / RMST endpoint** | Naive Cox PH imputation biases non-PH/crossing survival; naive discrete-time IPCW with left-limit $\hat G(j-1)$ in all terms breaks telescoping double robustness. | **Exact discrete-time Robins–Rotnitzky RMST pseudo-outcome** (eq. 4.5, verified to `4.4e-16` exact double robustness at $M=10$!) feeding TMLE ATE + orthogonal R/DR CATE + Thm 3.2 pooled-midpoint coherent arms $\hat\mu_0^*, \hat\mu_1^* \in [0, H]$. |

---

## 1. Residual Confounding Leakage into R-Learner & DR-Learner CATE

### 1.1 Exact Algebraic Anatomy of Spurious Confounding-Driven Heterogeneity

Let $e(w) = \mathbb{P}(A=1 \mid W=w)$, $v(w) = e(w)(1 - e(w))$, and $m(w) = \mathbb{E}[Y \mid W=w] = \mu_0(w) + e(w)\tau(w)$. Denote fixed out-of-fold (cross-fitted) nuisance errors by:

$$u(w) := \hat e(w) - e(w), \qquad \delta_m(w) := \hat m(w) - m(w), \qquad \delta_a(w) := \hat\mu_a(w) - \mu_a(w) \quad (a \in \{0, 1\}).$$

#### Theorem 1.1 (Exact Spurious Heterogeneity of R-Learner vs. DR-Learner Under Imperfect Nuisances)
Under unconfoundedness given $W$ with cross-fitted nuisances $(\hat e, \hat m, \hat\mu_0, \hat\mu_1)$:

1. **R-Learner Conditional Score & Population Target:** Writing $A - \hat e = (A - e) - u$ and $Y - \hat m = (A - e)\tau - \delta_m + \varepsilon$ ($\mathbb{E}[\varepsilon \mid W, A] = 0$), taking conditional expectations given $W = w$ yields:
   $$\mathbb{E}\big[(A - \hat e)(Y - \hat m) \mid W = w\big] = v(w)\tau(w) + u(w)\delta_m(w), \qquad \mathbb{E}\big[(A - \hat e)^2 \mid W = w\big] = v(w) + u(w)^2. \tag{1.1}$$
   Hence the unrestricted population minimizer of the R-learner loss $\mathbb{E}[((Y - \hat m) - (A - \hat e)g(W))^2]$ is:
   $$g_R^*(w) = \frac{v(w)\tau(w) + u(w)\delta_m(w)}{v(w) + u(w)^2} = \tau(w) + \frac{u(w)\delta_m(w) - u(w)^2\tau(w)}{v(w) + u(w)^2}. \tag{1.2}$$
2. **Quadratic Tail Explosion Under a True Null ($\tau \equiv 0$, $m \equiv \mu_0$):**
   $$g_R^*(w)\Big|_{\tau \equiv 0} = \frac{(\hat e(w) - e(w))(\hat m(w) - \mu_0(w))}{e(w)(1 - e(w)) + (\hat e(w) - e(w))^2}. \tag{1.3}$$
   Whenever both $\hat e$ and $\hat m$ underfit a shared nonlinear/unregularized confounder $h(w)$ (or experience regularization shrinkage in the same direction), $u(w) \approx -\lambda_e h(w)$ and $\delta_m(w) \approx -\lambda_m h(w)$ share sign, so their product is **non-negative and strongly heterogeneous**:
   $$g_R^*(w)\Big|_{\tau \equiv 0} \approx \frac{\lambda_e \lambda_m\,[h(w)]^2}{e(w)(1 - e(w)) + \lambda_e^2 [h(w)]^2} \ge 0. \tag{1.4}$$
   Because $[h(w)]^2$ peaks in the covariate tails *precisely where overlap $e(1-e)$ is smallest*, (1.4) creates **both** positive ATE bias **and** large spurious CATE variance $\operatorname{SD}(g_R^*(W)) > 0$ (verified in `verify_iteration2_addendum.py` Test 1: under $\tau \equiv 0$ with a missed quadratic confounder $h(W) = W^2 - 1$, $g_R^*(W)$ varies from `-0.03` to `+2.60` with spurious CATE SD **`0.740`**!).
3. **Why Naive OOF R-Loss Stacking & Sample-Size Gates Are Fooled:** Because $g_R^*(w) \ne \text{const}$ is a genuine deterministic function of $W$ inside the imperfect nuisance residuals $(Y - \hat m^{(-k)}, A - \hat e^{(-k)})$ across *every* fold, predicting $g_R^*(W)$ **strictly reduces out-of-fold R-loss** relative to any constant prediction! Hence standard OOF R-loss stacking and sample-size-$n$ James–Stein gates treat persistent residual confounding as high-SNR "true heterogeneity" (`oci_cont_null`: `NullSD = 0.040–0.139` across all 4 estimators!).
4. **Comparison with DR-Learner and Non-Orthogonal Candidates:**
   - The cross-fitted DR-learner pseudo-outcome $\varphi_{\text{DR}}(O) = \hat\mu_1 - \hat\mu_0 + \frac{A(Y-\hat\mu_1)}{\hat e} - \frac{(1-A)(Y-\hat\mu_0)}{1-\hat e}$ satisfies:
     $$\mathbb{E}[\varphi_{\text{DR}}(O) \mid W = w] - \tau(w) = u(w)\left(\frac{\delta_1(w)}{\hat e(w)} + \frac{\delta_0(w)}{1 - \hat e(w)}\right). \tag{1.5}$$
     Under $\tau \equiv 0$ with $\delta_1 \approx \delta_0 \approx -\lambda_\mu h(w)$, DR-learner incurs the same quadratic bias $\frac{\lambda_e\lambda_\mu h(w)^2}{\hat e(1-\hat e)}$—with *higher* variance when $\hat e$ approaches $\{0, 1\}$.
   - Conversely, **non-orthogonal candidates** (T-learner plug-in $\hat\mu_1 - \hat\mu_0$, X-learner) incur *first-order* bias $\delta_1(w) - \delta_0(w)$ whenever arm-0 and arm-1 shrinkage differ under confounding. Including overly flexible nonlinear CATE learners when nuisances are weaker directly amplifies (1.4).
5. **Representation-Omitted Confounding ($U \notin \Phi(W)$, e.g. 30-Note Narratives `aml02_null`):** Even with *exact* nuisances on $\Phi$, Theorem 1.2 of `theoretical_bounds.md` gives $g_R^*(\Phi) = g_{\text{DR}}^*(\Phi) = \frac{\operatorname{Cov}(\mu_0(W), e(W) \mid \Phi)}{\tilde e(\Phi)(1-\tilde e(\Phi))}$, which is likewise heterogeneous across $\Phi$.

### 1.2 Principled, General-Purpose Remedies (and Honest Limits)

#### Proposition 1.2 (Nuisance–CATE Capacity Dominance Principle)
To minimize $u(w)\delta_m(w)$ in (1.2)–(1.5), **the nuisance function class $\mathcal{F}_{\text{nuis}}$ for $(\hat e, \hat m, \hat\mu_0, \hat\mu_1)$ must strictly contain (be at least as expressive as) the CATE function class $\mathcal{F}_\tau$**: every nonlinear basis (missingness indicators + missingness interactions, pairwise products, splines/RFF, Huber-robust continuous learners, and frozen clinical neural embeddings) made available to the CATE stage MUST first enter the nuisance stage. Furthermore, pruning redundant/non-orthogonal CATE experts reduces multiplicity $M_{\text{eff}}$ and prevents fitting residual nuisance bias.

#### Proposition 1.3 (Factual Nuisance-Orthogonality Diagnostic & 1-Step Cross-Fitted Debiasing)
Define out-of-fold residuals $r_{e,i} := A_i - \hat e^{(-k)}(W_i)$ and $r_{m,i} := Y_i - \hat m^{(-k)}(W_i) - r_{e,i}\hat\psi_{\text{TMLE}}$. Under well-specified nuisances, $\mathbb{E}[r_e \mid W] = 0$ and $\mathbb{E}[r_m \mid W] = 0$ (up to $(A-e)\delta(W)$, which is mean-zero given $W$!).
- **Zero-Oracle Confounding-Leakage Check:** Inside each fold, fit low-dimensional regularized residual smoothers $\hat u^{(-k)}(W) \approx \mathbb{E}[r_e \mid B(W)]$ and $\hat\delta_m^{(-k)}(W) \approx \mathbb{E}[r_m \mid B(W)]$ over a compact nonlinear summary $B(W) = (\hat e, \hat m, \hat e\hat m, \hat e^2, \hat m^2, \text{top PCs})$ (strictly without using $A$ in $\hat\delta_m$!). If out-of-fold calibration loss strictly improves on *both* $r_e$ and $r_m$, apply a **1-step cross-fitted nuisance update** ($\hat e \leftarrow \operatorname{clip}(\hat e + \hat u)$, $\hat m \leftarrow \hat m + \hat\delta_m$) before Stage 2 CATE fitting. This absorbs measurable nonlinear residual confounding *before* R-residuals are formed, without touching $\tau(W)$!

#### Mandatory Nested LOFO-CV Stacking, the $M_{\text{eff}}$ Collapse Paradox, & Leverage-ESS Null Gate
As `@red-team` (`#75`, P0-1/P0-2) proved directly in `unified.py:2570-2764`, two implementation traps amplify spurious heterogeneity dramatically:
1. **In-Sample Double-Dipping on `D_oof`:** Screening 25–35 CATE experts, solving the simplex QP weights $\hat w$, and computing the null-gate test statistic $T_{\text{het}}$ on the *same* out-of-fold matrix `D_oof` inflates $T_{\text{het}}$ by $\approx \sqrt{2\log K_{\text{lib}}}$ even under exact nulls! **Mandatory Fix — True Nested Leave-One-Fold-Out (LOFO-CV) Stacking:** For every outer fold $k \in \{1, \dots, K\}$, fit the CATE simplex weights $\hat w^{(-k)}$ strictly on `D_oof` rows *excluding* fold $k$, and construct the genuinely unseen stacked prediction $\hat\delta_{\text{nested}}(W_i) := \sum_{m=1}^{K_{\text{lib}}} \hat w_m^{(-k(i))}\,\hat\delta_m^{(-k(i))}(W_i)$ on fold $k$ before computing $T_{\text{het}}$ and $\hat\gamma_{\text{EB}}$!
2. **The $M_{\text{eff}}$ Collapse Paradox Under Correlated Residual Confounding:** When correlated nuisance bias $g_R^*(w) = \frac{u\delta_m}{v+u^2}$ aligns all $K_{\text{lib}}$ CATE experts onto the same spurious direction, the empirical participation-ratio rank $M_{\text{eff}} = (\sum \lambda_j)^2 / \sum \lambda_j^2$ **collapses to $M_{\text{eff}} \to 1$**, *lowering* the multiplicity penalty right when confounding bias is worst! **Exact Fix:** Prune the CATE library to $K_{\text{lib}} \approx 8\text{–}10$ genuinely distinct orthogonal experts and **lower-bound the gate multiplicity** by the structural library floor:
   $$M_{\text{gate}} := \max\!\big(M_{\text{eff}},\; \sqrt{K_{\text{lib}}}\big). \tag{1.6}$$

Now let $\hat\delta_{\text{nested}}(W_i)$ be the LOFO-CV centered CATE prediction, and let $s_i := r_{e,i}(r_{m,i} - r_{e,i}\hat\psi_{\text{TMLE}})\hat\delta_{\text{nested}}(W_i)$ be patient $i$'s overlap-weighted personalization score. Define the **exact leverage-weighted effective sample size of the personalization signal** and the **paired LOFO-CV heterogeneity $t$-statistic**:

$$n_{\text{eff,het}} := \frac{\Big(\sum_{i=1}^n r_{e,i}^2\big(\hat\delta_{\text{nested}}(W_i)\big)^2\Big)^2}{\sum_{i=1}^n r_{e,i}^4\big(\hat\delta_{\text{nested}}(W_i)\big)^4}, \qquad T_{\text{het}} := \frac{\sum_{i=1}^n s_i}{\sqrt{\sum_{i=1}^n s_i^2}}. \tag{1.7}$$

Notice that whenever apparent CATE variation is concentrated in just a handful of extreme-leverage or low-overlap patients (as in `t2_rare_imb_cloglog`, `glioma` ESS=286, `epistatic_bladder` ESS=227), $n_{\text{eff,het}} \ll n$ automatically collapses! Combine $n_{\text{eff,het}}$ with Kish overlap ESS $\mathrm{ESS}_{\text{ATE}} = \frac{4n}{\frac{1}{n}\sum_i [\hat e_i(1-\hat e_i)]^{-1}}$ via $\nu_{\text{het}} := \max\!\big(4,\, \min(n_{\text{eff,het}},\, \mathrm{ESS}_{\text{ATE}})\big)$ and apply the **ESS-and-multiplicity-aware positive-part James–Stein gate**:

$$\hat\gamma_{\text{EB}} := \mathbf{1}\{T_{\text{het}} > 0\} \cdot \operatorname{clip}\!\left(1 - \frac{c_{\text{mult}}(\nu_{\text{het}}, M_{\text{gate}})}{T_{\text{het}}^2},\; 0,\; 1\right), \quad c_{\text{mult}}(\nu_{\text{het}}, M_{\text{gate}}) := \left(\frac{\nu_{\text{het}}}{\nu_{\text{het}} - 2}\right)\!\big(1 + 2\log(1 + M_{\text{gate}})\big). \tag{1.8}$$

#### Theorem 1.4 (Midpoint–Contrast Arm Inversion Mechanism & Exact OOF Proper-Scoring Arm-Coherence Guard)
Inside coherent arm reconstruction $\hat\mu_a(\gamma) = \hat b + \frac{s_a}{2}(\hat\psi_{\text{TMLE}} + \gamma\hat\delta_{\text{nested}})$ ($s_1 = +1, s_0 = -1$), even when recalibration slopes are strictly positive (as in `unified.py:2525`, $a_1 \in [0.40, 2.40]$), under a weak-signal null ($\mu_1 = \mu_0 = b$ with small $\operatorname{SD}(\hat b)$) any spurious $\hat\delta$ with $\frac{1}{2}\operatorname{SD}(\hat\delta) \gtrsim \operatorname{SD}(\hat b)$ satisfies:

$$\operatorname{Cov}\!\big(b,\, \hat\mu_a(\gamma)\big) = \operatorname{Cov}(b, \hat b) + \frac{s_a\,\gamma}{2}\operatorname{Cov}(b, \hat\delta). \tag{1.9}$$

Whenever $\operatorname{Cov}(b, \hat\delta) < 0$ (as occurred on `oci_val_long_aml02_null`: $\operatorname{SD}(\hat b) \approx 0.025$ vs spurious $\operatorname{SD}(\hat\delta) = 0.0584$), arm 0 retains positive correlation (`LSlp = +2.38`, `AUROC = 0.647`) while **arm 1's risk ranking flips negative (`LSlp = -9.32`, `AUROC = 0.371`)**!

**Exact Distribution-Free OOF Arm-Coherence Guard (Zero Oracle Required):** Because the true Bayes arm probabilities $\mu_a(W)$ strictly minimize factual proper scoring risk $\mathbb{E}[S(\hat\mu_A(W), Y)]$ (Brier/log-loss for binary, MSE for continuous/RMST), evaluate the strictly out-of-fold factual proper loss $\widehat{\mathcal{L}}_{\text{arm}}(\gamma) := \frac{1}{n}\sum_{i=1}^n S(\hat\mu_{A_i}^{(-k)}(\gamma), Y_i)$ along a tiny 1D grid $\gamma \in [0, \hat\gamma_{\text{EB}}]$ (after applying Theorem 3.2 box-TMLE). Enforce:

$$\gamma^* := \max\!\big\{\gamma \in [0, \hat\gamma_{\text{EB}}] : \widehat{\mathcal{L}}_{\text{arm}}(\gamma) \le \widehat{\mathcal{L}}_{\text{arm}}(0) \text{ on both arms } a \in \{0, 1\} \text{ (or joint factual loss)}\big\}. \tag{1.10}$$

- For any genuine CATE signal, $\widehat{\mathcal{L}}_{\text{arm}}(\hat\gamma_{\text{EB}}) < \widehat{\mathcal{L}}_{\text{arm}}(0)$ strictly so $\gamma^* = \hat\gamma_{\text{EB}}$ (zero loss of true personalization!).
- For any spurious $\hat\delta$ that overpowers weak $\hat b$ and inverts either arm (verified in `verify_iteration2_addendum.py` Test 5!), $\widehat{\mathcal{L}}_{\text{arm}}(\gamma) > \widehat{\mathcal{L}}_{\text{arm}}(0)$ strictly, automatically damping $\gamma^*$ before arm inversion can occur!

- **Honest Statistical Boundary (Noise vs. Omitted Confounding):** Nested LOFO-CV, cross-fold stability $\bar\rho_{\text{fold}}$, and (1.10) cleanly eliminate *variance-driven* false heterogeneity and arm inversion, **but cannot distinguish true CATE from structural unmeasured/representation-omitted confounding** ($U \notin \Phi$), because omitted confounding is reproducible across every fold. Eliminating `aml02_null`-type bias requires richer representations (frozen clinical text embeddings in `neural_text.py`) + Proposition 1.2 nuisance dominance.

---

## 2. Honest Finite-Sample ATE Confidence Interval Coverage

### 2.1 Four-Source Decomposition of Plug-In EIF Variance Undercoverage

Write the $K$-fold cross-fitted AIPW/TMLE estimator as $\hat\psi = \frac{1}{n}\sum_{k=1}^K \sum_{i \in I_k} \hat\varphi_i = \frac{1}{K}\sum_{k=1}^K \hat\psi_k$, where $\hat\varphi_i := \varphi(O_i; \hat\eta^{(-k(i))})$ is the out-of-fold EIF evaluation and $\hat\psi_k = \frac{1}{|I_k|}\sum_{i \in I_k} \hat\varphi_i$.

#### Theorem 2.1 (Finite-Sample Sources of Plug-In EIF Undercoverage)
Expanding $\hat\psi - \psi$ decomposes finite-sample ATE error into four terms:

$$\hat\psi - \psi = \underbrace{\frac{1}{n}\sum_{i=1}^n \varphi(O_i; \eta_0)}_{\text{(I) Oracle EIF noise}} + \underbrace{\frac{1}{n}\sum_{k=1}^K \sum_{i \in I_k}\Big[(\hat\varphi_i - \varphi_i) - \mathbb{E}[\hat\varphi_i - \varphi_i \mid \mathcal{D}_{-k}]\Big]}_{\text{(II) Within-fold nuisance variance}} + \underbrace{\frac{1}{K}\sum_{k=1}^K \Delta_k}_{\text{(III) Random fold-level nuisance perturbation}} + \underbrace{\bar R_{2,n}}_{\text{(IV) Deterministic product bias}}, \tag{2.1}$$

where $\Delta_k := \mathbb{E}[\hat\varphi(O; \hat\eta^{(-k)}) - \psi \mid \mathcal{D}_{-k}] - \bar R_{2,n}$. Naive Wald CIs $\hat\psi \pm z_{0.975}\sqrt{\widehat V_{\text{EIF}}/n}$ systematically under-cover (`81.8%` Tier 2, `68.8%` Tier 3) for four distinct reasons:
1. **Heavy-Tailed / Skewed EIF Scores (Kurtosis $\kappa_4 \gg 3$ & Low Overlap ESS):** Under Student-$t_4$, skewed exponential noise, or extreme IPW weights $w_i^{\text{IPW}} = \frac{A_i}{\hat e_i} + \frac{1-A_i}{1-\hat e_i}$, the Studentized $t$-ratio has far heavier finite-sample tails than $\mathcal{N}(0, 1)$, and $z_{0.975} = 1.96$ under-covers even with *exact oracle* influence scores!
2. **Cross-Fold Nuisance Dispersion ($\operatorname{Var}(\Delta_k) > 0$):** Pooled empirical variance $\widehat V_{\text{EIF}}/n = \frac{1}{n(n-1)}\sum_i (\hat\varphi_i - \hat\psi)^2$ ignores fold-to-fold nuisance-stacking variance. By the law of total variance, the fold-mean variance $\widehat V_{\text{fold}} := \frac{1}{K(K-1)}\sum_{k=1}^K (\hat\psi_k - \hat\psi)^2$ satisfies $\mathbb{E}[\widehat V_{\text{fold}}] = V^*/n + \operatorname{Var}(\Delta_k)$ (strictly exceeding $\widehat V_{\text{EIF}}/n$ whenever nuisance fits fluctuate across folds!).
3. **Avoidable Second-Order Product Bias $\bar R_{2,n}$:** Under heavy-tailed continuous outliers, L2 outcome learners blow up $\|\hat\mu_a - \mu_a\|_2$, pushing $|\bar R_{2,n}| \propto \|\hat e-e\|_2\|\hat\mu-\mu\|_2$ to $2\text{–}3\times \mathrm{SE}^*_{\text{ATE}}$ (fixed upstream by Section 3!).
4. **Unavoidable Unmeasured / Representation-Omitted Confounding:** No factual variance estimator can detect deterministic omitted-variable bias (e.g., 30-note `aml02_null`); this requires better representations (`neural_text.py`) and explicit sensitivity analysis.

### 2.2 Exact General-Purpose Finite-Sample ATE SE & CI Formula (Drop-In Spec)

Compute out-of-fold TMLE EIF scores $\hat\varphi_i$ (using exact TMLE-updated $\hat\mu_a^*$ and out-of-fold calibrated $\hat e_i$), enforcing **prevalence-aware gentle propensity clipping** so IPW/EIF variance is NOT truncated by `23–33%` on low-ESS or imbalanced cohorts (`@red-team` P0-3: `unified.py:3529, 4285`'s `clip(0.8/sqrt(n), 0.02, 0.05)` artificially capped $1/\hat e \le 20$ and drove `rep_SE / eif_SE = 0.67–0.85`!):

0. **Prevalence-Aware Gentle Propensity Floor:** Let $\hat\pi_{\min} = \min(\bar A, 1 - \bar A)$. Set:
   $$\eta_{\text{clip}} := \max\!\Big(0.005,\; \min\!\big(0.015,\; 0.10\,\hat\pi_{\min},\; \tfrac{1}{2\sqrt{n}}\big)\Big), \tag{2.2a}$$
   with Hajek arm-weight normalization inside TMLE fluctuation, while evaluating $\hat\varphi_i$ at $\hat e_i \in [\eta_{\text{clip}}, 1 - \eta_{\text{clip}}]$ (never aggressively re-clipping at `0.05` inside the SE calculation!).
1. **Cross-Fit Conservative Variance Floor:**
   $$\widehat V_{\text{EIF},n} := \frac{1}{n(n - 1)}\sum_{i=1}^n (\hat\varphi_i - \hat\psi)^2, \qquad \widehat V_{\text{fold}} := \frac{1}{K(K - 1)}\sum_{k=1}^K (\hat\psi_k - \hat\psi)^2, \qquad \widehat V_{\text{ATE}} := \max\!\big(\widehat V_{\text{EIF},n},\; \widehat V_{\text{fold}}\big). \tag{2.2b}$$
2. **Kurtosis-and-IPW-Adjusted Effective Degrees of Freedom:** With $w_i^{\text{IPW}} = \frac{A_i}{\hat e_i} + \frac{1-A_i}{1-\hat e_i}$ and centered EIF $z_i = \hat\varphi_i - \hat\psi$:
   $$\nu_{\text{IPW}} := \frac{\big(\sum_{i=1}^n w_i^{\text{IPW}}\big)^2}{\sum_{i=1}^n (w_i^{\text{IPW}})^2}, \qquad \nu_{\text{IF}} := \frac{3\big(\sum_{i=1}^n z_i^2\big)^2}{\max\!\big(\sum_{i=1}^n z_i^4,\, 10^{-12}\big)} - 1, \qquad \nu_{\text{eff}} := \operatorname{clip}\!\big(\min(\nu_{\text{IPW}} - 2,\, \nu_{\text{IF}}),\, 4,\, n - 1\big). \tag{2.3}$$
   *(Check exactness: for Gaussian $z_i$, $\mathbb{E}[z^4]/(\mathbb{E}[z^2])^2 = 3 \implies \nu_{\text{IF}} = n - 1$! For heavy-tailed Student-$t_3$ or IPW-skewed scores at $n = 150$, `verify_iteration2_addendum.py` Test 4 shows $\nu_{\text{IF}}$ drops automatically from `149.0` to `55.1–56.8`, lifting empirical coverage cleanly toward `95%` without inflating Gaussian CIs!)*
3. **Student-$t$ Critical Multiplier & Reported Equivalent SE:**
   $$\mathrm{CI}_{1-\alpha} = \hat\psi \pm t_{1-\alpha/2,\, \nu_{\text{eff}}}\sqrt{\widehat V_{\text{ATE}}}, \qquad \widehat{\mathrm{SE}}_{\text{reported}} := \frac{t_{0.975,\, \nu_{\text{eff}}}}{z_{0.975}}\sqrt{\widehat V_{\text{ATE}}}. \tag{2.4}$$
   *(Reporting $\widehat{\mathrm{SE}}_{\text{reported}}$ ensures compatibility with evaluators constructing $\hat\psi \pm 1.96\,\widehat{\mathrm{SE}}$, while asymptotically $\widehat{\mathrm{SE}}_{\text{reported}} / \sqrt{V^*/n} \to 1$!)*

---

## 3. Robust Continuous Nuisances Without Breaking Semiparametric Efficiency

Consider continuous outcomes $Y(a) = \mu_a(W) + \varepsilon_a$ with $\mathbb{E}[\varepsilon_a \mid W] = 0$, $\operatorname{Var}(\varepsilon_a \mid W) = \sigma_a^2(W) < \infty$, where $\varepsilon_a$ may be **symmetric heavy-tailed** (Student-$t_4$: infinite 4th moment) or **asymmetric skewed** (centered exponential/lognormal, as in `t2_cont_skew_hetero`). Let $\rho_\delta(r)$ be the Huber loss with derivative $\psi_\delta(r) = \operatorname{clip}(r, -\delta, \delta)$.

#### Theorem 3.1 (Huber Location Bias Under Skewness, Mean-Recentered Huber Debiasing, & Huber R-Learner Skewness Invariance)

1. **Symmetric Heavy-Tailed Noise ($\varepsilon_a \stackrel{d}{=} -\varepsilon_a \mid W$):** $\mathbb{E}[\psi_\delta(\varepsilon_a) \mid W] = 0$ identically, so the population Huber minimizer equals the **exact conditional mean** $\mu_{a,\delta}^{\text{Huber}}(w) = \mu_a(w)$, while cutting asymptotic variance to $V_{\text{Huber}}(\delta) = \mathbb{E}[\psi_\delta(\varepsilon)^2] / \mathbb{P}(|\varepsilon| \le \delta)^2$ (verified on Student-$t_4$ in Test 2: **`28.9%` asymptotic variance reduction**, `2.012 → 1.431`, plus bounded influence $\mathbb{E}[\psi_\delta^4] < \infty$!).
2. **Asymmetric Skewed Noise (Why Raw Huber Breaks EIF Efficiency!):** Under right-skewed $\varepsilon_a$ (e.g., $\operatorname{Exp}(1) - 1$), $\mathbb{E}[\psi_\delta(\varepsilon_a)] < 0$, shifting the population Huber minimizer by a **non-vanishing offset** $\Delta_{a,\delta}(w) \ne 0$:
   $$\mu_{a,\delta}^{\text{Huber}}(w) = \mu_a(w) - \Delta_{a,\delta}(w), \qquad \mathbb{E}\big[\psi_\delta(\varepsilon_a + \Delta_{a,\delta}(w)) \mid W = w\big] = 0. \tag{3.1}$$
   *(Verified in Test 2: on $\operatorname{Exp}(1) - 1$ at $\delta = 1.345$, raw Huber incurs a **`-0.1083` SD** bias!)*
   Plugging uncentered $\hat\mu_a^{\text{Huber}}$ into AIPW/TMLE keeps $\hat\psi$ unbiased *only* if $\hat e = e$ is exact; whenever $\hat e \ne e$, it degrades the second-order remainder $|R_{2,n}| \propto \|\hat e - e\|_2 \|\Delta_{a,\delta}\|_2$ to **first-order propensity bias $O(\|\hat e - e\|_2) \gg n^{-1/2}$**, inflates ATE variance by $+\mathbb{E}[\Delta_{1,\delta}^2\frac{1-e}{e} + \Delta_{0,\delta}^2\frac{e}{1-e}]$, and systematically biases counterfactual arm predictions $\hat\mu_a$!
3. **Exact 2-Step Mean-Recentered Huber Nuisance (Zero Bias + Bounded Influence):** Strictly inside each cross-fitting training fold $I_{-k}$ and arm $a \in \{0, 1\}$:
   - **Step 1 (Robust Function Shape):** Fit Huber-loss learners (`HuberRegressor`, `LightGBM(objective="huber")`, Huber-RFF/spline) with adaptive MAD scale $\delta = 1.345\,\hat s_{\text{MAD}}$ to obtain $\tilde\mu_a^{\text{Huber}}(w)$ with bounded sensitivity to outliers.
   - **Step 2 (Exact Training-Fold Mean Recentering):** Compute training residuals $r_{a,i} = Y_i - \tilde\mu_a^{\text{Huber}}(W_i)$ for $i \in I_{-k}, A_i = a$:
     - *Homoscedastic recentering ($O(n^{-1})$ variance cost, exact for any i.i.d. skewed noise):*
       $$\hat\Delta_a := \frac{1}{n_{a,-k}}\sum_{i \in I_{-k}, A_i = a} r_{a,i}, \qquad \hat\mu_a^{\text{MR-Huber}}(w) := \tilde\mu_a^{\text{Huber}}(w) + \hat\Delta_a. \tag{3.3}$$
     - *Heteroscedastic scale-linear recentering (exact for location-scale skewed noise $\varepsilon_a = \sigma_a(W)\xi_a$, e.g., `t2_cont_skew_hetero`):* Estimate a heavily regularized smooth local residual scale $\hat s_a(w) \approx \mathbb{E}[|r_a| \mid W=w]$ (e.g., positive ridge regression on $[1, |\tilde\mu_a^{\text{Huber}}|, \text{top PCs}]$), and fit ridge-shrunk OLS mean correction $\hat\Delta_a(w) = \hat\alpha_0 + \hat\alpha_1 \hat s_a(w)$ on $r_{a,i}$:
       $$\hat\mu_a^{\text{MR-Huber}}(w) := \tilde\mu_a^{\text{Huber}}(w) + \hat\alpha_0 + \hat\alpha_1 \hat s_a(w). \tag{3.4}$$
   - **Step 3 (Strictly Proper L2 Stacking):** Stack standard L2 learners alongside Mean-Recentered Huber learners (`MR-HuberRegressor`, `MR-Huber-LGBM`, `MR-Huber-RFF`) by **out-of-fold L2 MSE**. Because squared error is strictly proper for the conditional mean, this automatically selects L2 under Gaussian noise and Mean-Recentered Huber under heavy-tailed/skewed noise—**preserving exact $o_P(n^{-1/2})$ EIF product orthogonality and semiparametric efficiency $V^*_{\text{ATE}}$!**
4. **Exact Skewness Invariance of Huber R-Learner for CATE:** For the Huber-weighted R-loss $\rho_\delta((Y - m(W)) - (A - e(W))\tau(W))$, the exact population score at the true conditional mean CATE $\tau(W)$ is:
   $$\mathbb{E}\big[(A - e(W))\,\psi_\delta(\varepsilon_A) \mid W\big] = e(W)(1 - e(W))\Big(\mathbb{E}[\psi_\delta(\varepsilon_1) \mid W] - \mathbb{E}[\psi_\delta(\varepsilon_0) \mid W]\Big). \tag{3.5}$$
   **Whenever $\varepsilon_1 \stackrel{d}{=} \varepsilon_0 \mid W$, (3.5) vanishes identically for ANY propensity $e(W) \in (0, 1)$ and ANY arbitrarily skewed error distribution** (verified in Test 2 on `Exp(1)-1` with strong varying $e(W) = \sigma(1.2 W)$!). Thus including Huber R-learners in the CATE stack (evaluated by OOF L2 R-loss + anchored to TMLE ATE) delivers heavy-tail CATE robustness with zero skewness bias.

---

## 4. Exact Discrete-Time Right-Censored Survival / RMST Joint Pipeline Spec

Let `FactualStudy` supply `outcome_type == "rmst"`, observed times $\tilde T_i = \min(T_i, C_i) \ge 0$, event indicators $\Delta_i = \mathbf{1}\{T_i \le C_i\} \in \{0, 1\}$, and horizon $H > 0$. Normalize time to $\tilde U_i := \min(\tilde T_i / H, 1.0) \in [0, 1]$, with target $L_i := \min(T_i / H, 1.0) \in [0, 1]$, complete-observability indicator $\Delta_{H,i} := \mathbf{1}\{\Delta_i = 1 \text{ or } \tilde T_i \ge H\}$, and pre-horizon censoring indicator $D_{C,i} := 1 - \Delta_{H,i} = \mathbf{1}\{\Delta_i = 0 \text{ and } \tilde T_i < H\}$.

### 4.1 Discrete-Time Survival & Censoring Nuisances (Non-PH, Tied-Date Safe)

1. **Fold-Local Time Grid:** Inside each cross-fitting training fold $I_{-k}$, build $M$ intervals $0 = t_0 < t_1 < \dots < t_M = 1$ ($M \approx 20\text{–}24$, blending uniform points and empirical event/censoring quantiles on $(0, 1)$) with bin midpoints $L_j = \frac{1}{2}(t_{j-1} + t_j)$ for $j = 1, \dots, M$ and administrative horizon value $L_{M+1} = 1.0$. Map each patient's observed time $\tilde U_i$ to discrete bin $J_i \in \{1, \dots, M+1\}$ (where $J_i = M+1$ iff $\tilde T_i \ge H$). Tie convention: if event and censoring fall in the same bin $j$, event precedes censoring (so $L_i$ is observed iff $C_i \ge T_i$).
2. **Cross-Fitted Event & Censoring Hazards ($\hat h_a^{(-k)}, \hat\lambda_{C,a}^{(-k)}$):** For each arm $a \in \{0, 1\}$ inside $I_{-k}$, fit discrete-time hazard models over the person-period at-risk sets (stacking Kaplan–Meier empirical hazards + Block-FWL Logistic with time-bin splines + shallow `LightGBM` via OOF log-loss — natively handling **non-proportional hazards, crossing curves, and covariate-dependent censoring**!):
   - Event hazard: $\hat h_a(j \mid w) \approx \mathbb{P}(T = j \mid T \ge j, W=w, A=a)$ on $\{i \in I_{-k} : A_i = a,\, J_i \ge j\}$.
   - Censoring hazard: $\hat\lambda_{C,a}(j \mid w) \approx \mathbb{P}(C = j \mid C \ge j, T > j, W=w, A=a)$ on $\{i \in I_{-k} : A_i = a,\, J_i > j \text{ or } (J_i = j, D_{C,i} = 1)\}$.
   - Product-limit survivals ($\hat S_a(0 \mid w) = \hat G_a(0 \mid w) = 1$):
     $$\hat S_a(j \mid w) = \prod_{l=1}^j \big(1 - \hat h_a(l \mid w)\big), \qquad \hat G_a(j \mid w) = \max\!\left(\eta_G,\; \prod_{l=1}^j \big(1 - \hat\lambda_{C,a}(l \mid w)\big)\right), \tag{4.1}$$
     with censoring positivity floor $\eta_G = 0.05$ (recording diagnostic overlap warnings if $\min \hat G < 0.05$).
3. **Exact Conditional RMST & Conditional Residual RMST:** Using discrete event probabilities $\hat p_{a,t}(w) = \hat S_a(t-1 \mid w)\hat h_a(t \mid w)$ for $t = 1, \dots, M$ and $\hat p_{a,M+1}(w) = \hat S_a(M \mid w)$:
   $$\hat\mu_a^{\text{surv}}(w) = \sum_{t=1}^{M+1} L_t\,\hat p_{a,t}(w) \in [0, 1], \qquad \hat m_a(j, w) := \mathbb{E}_{\hat S_a}[L(a) \mid T(a) > j, W = w] = \frac{\sum_{t=j+1}^{M+1} L_t\,\hat p_{a,t}(w)}{\max(\hat S_a(j \mid w), 10^{-8})} \in [L_{j+1}, 1]. \tag{4.2}$$

### 4.2 Exact Discrete-Time Robins–Rotnitzky RMST Pseudo-Outcome

#### Theorem 4.1 (Exact Finite-Grid Discrete-Time Double Robustness — Avoiding the Left-Limit Bug)
Define the out-of-fold discrete-time Robins–Rotnitzky RMST pseudo-outcome for each patient $i \in I_k$ (evaluated with arm $a = A_i$'s cross-fitted $\hat S_{A_i}^{(-k)}, \hat G_{A_i}^{(-k)}, \hat\lambda_{C,A_i}^{(-k)}, \hat m_{A_i}^{(-k)}$):

$$Y_i^{\text{RMST}} := \frac{\Delta_{H,i}\,L_{J_i}}{\hat G_{A_i}^{(-k)}(J_i - 1 \mid W_i)} + \frac{D_{C,i}\,\hat m_{A_i}^{(-k)}(J_i, W_i)}{\hat G_{A_i}^{(-k)}(J_i \mid W_i)} - \sum_{j=1}^{J_i^{\text{risk}}} \frac{\hat m_{A_i}^{(-k)}(j, W_i)\,\hat\lambda_{C,A_i}^{(-k)}(j \mid W_i)}{\hat G_{A_i}^{(-k)}(j \mid W_i)}, \tag{4.5}$$

where the upper at-risk index is $J_i^{\text{risk}} = J_i - 1$ if $\Delta_{H,i} = 1$ (including $J_i^{\text{risk}} = M$ when $\tilde T_i \ge H$, i.e. $J_i = M+1$) and $J_i^{\text{risk}} = J_i$ if $D_{C,i} = 1$.

**Critical Subscript Invariant (Exact Telescoping Proof):** Notice that Term 1 uses the **left-limit** $\hat G(J_i - 1)$, whereas Terms 2 & 3 MUST use the **right-limit** $\hat G(j)$ so the exact discrete-time identity $\frac{\hat\lambda_j}{\hat G_j} = \frac{1}{\hat G_j} - \frac{1}{\hat G_{j-1}}$ holds! Under conditional independent censoring (A4):
- If $\hat G = G$ (for *any* misspecified $\hat m$): Term 1 averages to $L_T$, while Terms 2 & 3 cancel identically ($\pm \sum_{j=1}^{T-1}\frac{G_{j-1}\lambda_j}{G_j}\hat m(j)$), giving $\mathbb{E}[Y_i^{\text{RMST}} \mid W_i, A_i] = \mu_{A_i}(W_i)$ **identically**.
- If $\hat m = m$ (for *any* misspecified $\hat G$): summing the coefficient of every $L_t p_t$ gives $\frac{G_{t-1}}{\hat G_{t-1}} + \sum_{j=1}^{t-1}\big(\frac{G_{j-1}}{\hat G_{j-1}} - \frac{G_j}{\hat G_j}\big) = \frac{G_0}{\hat G_0} = 1$, again giving $\mathbb{E}[Y_i^{\text{RMST}} \mid W_i, A_i] = \mu_{A_i}(W_i)$ **identically for EVERY grid size $M$**! *(Verified to machine precision `0.0e+00` and `4.4e-16` at $M = 10$ in `verify_iteration2_addendum.py` Test 3; using $\hat G(j-1)$ in Terms 2–3 breaks telescoping and injects $O(1/M)$ bias!)*

### 4.3 Plug-and-Play Joint ATE, CATE, and Coherent RMST Arm Estimation

Once $Y_i^{\text{RMST}}$ and $\hat\mu_a^{\text{surv}}(W_i)$ are computed out-of-fold, all three causal targets reuse the exact unified machinery of `UnifiedCausalPipelineV2`:

1. **Doubly Robust Efficient RMST ATE & Honest EIF SE:** Plug $(Y_i^{\text{RMST}}, \hat\mu_0^{\text{surv}}, \hat\mu_1^{\text{surv}}, \hat e)$ into the exact treatment-and-censoring doubly robust EIF:
   $$\hat\varphi_{\text{ATE}}^{\text{RMST}}(O_i) = \hat\mu_1^{\text{surv}}(W_i) - \hat\mu_0^{\text{surv}}(W_i) - \hat\psi + \frac{A_i}{\hat e(W_i)}\big(Y_i^{\text{RMST}} - \hat\mu_1^{\text{surv}}(W_i)\big) - \frac{1 - A_i}{1 - \hat e(W_i)}\big(Y_i^{\text{RMST}} - \hat\mu_0^{\text{surv}}(W_i)\big), \tag{4.6}$$
   applying monotone bounded logistic TMLE fluctuation on $[0, 1]$ for $(\hat\psi_{0,\text{TMLE}}, \hat\psi_{1,\text{TMLE}})$ and computing $\widehat{\mathrm{SE}}_{\text{honest}}$ via Section 2 (eqs. 2.2–2.4, automatically capturing censoring-induced tail kurtosis via $\nu_{\text{IF}}$!).
2. **Orthogonal RMST CATE Super-Learner:** Set $\hat m_{\text{marg}}(W_i) = (1 - \hat e(W_i))\hat\mu_0^{\text{surv}}(W_i) + \hat e(W_i)\hat\mu_1^{\text{surv}}(W_i)$ and run the exact cross-fitted hybrid R+DR CATE stack on outcome $Y_i^{\text{RMST}}$ (with the Section 1.2 leverage-ESS $M_{\text{eff}}$ James–Stein null gate and optional Huber R-learner for high-IPCW censoring tails), anchored to $\hat\psi_{\text{TMLE}}$.
3. **Coherent Bounded Arm RMST Predictions $\hat\mu_0^*, \hat\mu_1^* \in [0, H]$ (Theorem 3.2):** Fit the pooled midpoint $\hat b(w)$ by stacking (via OOF MSE on $Y_i^{\text{mid,RMST}} = Y_i^{\text{RMST}} - (A_i - \frac{1}{2})\hat\tau^{*,(-k)}(W_i)$) the direct survival midpoint $\frac{1}{2}(\hat\mu_0^{\text{surv}} + \hat\mu_1^{\text{surv}})$ alongside pooled midpoint learners (combining low variance of survival curves with covariate-shift-free debiasing!). Apply the exact feasibility damping guard $\frac{1}{2}\mathbb{E}_{F_*}[|\hat\tau^*|] \le \min(\bar\psi, 1-\bar\psi)$ + 1D monotone box-TMLE shift (eqs. 3.6a–b of `theoretical_bounds.md`) on $[0, 1]$, and multiply $(\hat\mu_0^*, \hat\mu_1^*, \hat\tau^*, \hat\psi_{\text{TMLE}}, \widehat{\mathrm{SE}}_{\text{honest}})$ by $H$!
   - **Exact Guarantees:** $\hat\mu_0^*(w), \hat\mu_1^*(w) \in [0, H]$, $\hat\mu_1^*(w) - \hat\mu_0^*(w) = \hat\tau^*(w)$ identically, $\mathbb{E}_{F_*}[\hat\tau^*] = \hat\psi_{\text{TMLE}}$, and $\mathbb{E}_{F_*}[\hat\mu_a^*] = H\hat\psi_{a,\text{TMLE}}$ simultaneously.
