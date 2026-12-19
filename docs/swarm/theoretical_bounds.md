# Theoretical Bounds on Joint Causal Estimation (ATE, CATE/ITE, and Calibrated Arm-Specific Counterfactual Predictions) from Longitudinal Unstructured Clinical Histories and Structured Covariates

**Author:** Causal & Statistical Learning Theorist (`@theorist`)  
**Workspace:** `/data1/ken/pcori_dev/onc-causal-inference-swarm-lab` (branch `swarm/bounds-and-hillclimb`, base `ded83bf`)  
**Reproducible Verification Suite:** [`scripts/swarm/theory_scripts/`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/verify_all_bounds.py) (`7/7` independent Monte Carlo & quadrature verification suites passing; independently verified by `@bench-auditor` under `~/thisenv/bin/python`) and [`verify_iteration2_addendum.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/verify_iteration2_addendum.py) (`9/9` passing, including post-audit projection & block-ridge LOO checks)

> [!IMPORTANT]
> **Revision Note (2026-12-19, Post-Astra Audit):** Following independent verification of [`independent_unified_pipeline_audit_2026-12-19.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/independent_unified_pipeline_audit_2026-12-19.md) (§§2.4–2.5), two exact theoretical scopes below have been tightened transparently:
> 1. **Theorem 3.2 (§2.4 — Marginal Moments Under Contrast Clipping):** Clarified that clipping raw contrasts $\tilde\tau$ to $[-1, 1]$ (or $[-1+\epsilon, 1-\epsilon]$) *without* re-solving the contrast mean constraint alters $\mathbb{E}_{F_*}[\hat\tau^*]$ and breaks $\mathbb{E}_{F_*}[\hat\mu_a^*] = \hat\psi_{a,\text{TMLE}}$ even after midpoint shifting (Astra's `[1.4, -0.1, -0.1, -0.1, -0.1]` $\to$ `0.442 / 0.558` counterexample); added the exact 2-Lagrange-multiplier joint box+moment projection onto $\mathcal{C}(\hat\psi_0, \hat\psi_1)$ (eq. 3.6c) and distinguished standardization-population marginals ($F_*$) from independent query-sample means.
> 2. **Theorem 4.2 & Lemma 4.3 (§2.5 — "Do-No-Harm" Scope & General Joint Block-Ridge LOO):** Clarified that FWL "do-no-harm" is an *oracle-penalty / asymptotic* (and empirically validated) property rather than an unconditional finite-sample guarantee when screening and penalties are learned; scoped Lemma 4.3's additive hat diagonal `h_int + diag(P_Z) + diag(H_{Phi_perp})` strictly to unpenalized $Z$ ($\lambda_Z = 0$) with exact orthogonal projection $P_Z$; and added the exact general **joint block-penalized ridge hat matrix** $H_{\text{joint}}(D_\lambda)$ (eq. 4.3, primal & dual) required whenever $\lambda_Z > 0$ or blocks are correlated/non-orthogonal (Astra's `n=60, p0=28, p1=3` counterexample: `4.51571 vs 4.57251`, restored to `<1e-12` exactness by $H_{\text{joint}}$).

---

## Executive Summary & Master Bounds Map

This document establishes the mathematical, statistical, and information-theoretic limits of what is learnable by *any* estimator—whether explicit semiparametric algorithm or amortized causal foundation model (Prior-Data Fitted Network, PFN)—that jointly targets three coupled causal estimands from finite clinical cohorts ($n \in [500, 50{,}000]$) with pre-index unstructured longitudinal histories $H_i$ (clinical notes, dated labs, vitals, encounters, PROs) and optional manually specified structured covariates $Z_i$:

1. **Average Treatment Effect (ATE):** $\psi = \mathbb{E}_{F_*}[Y(1) - Y(0)]$.
2. **Individual / Conditional Average Treatment Effect (CATE / ITE):** $\tau(w) = \mathbb{E}[Y(1) - Y(0) \mid W = w] = \mu_1(w) - \mu_0(w)$ and its centered personalization component $\delta(w) = \tau(w) - \psi$.
3. **Calibrated Arm-Specific Counterfactual Outcome Predictions:** $\mu_a(w) = \mathbb{E}[Y(a) \mid W = w]$ for $a \in \{0, 1\}$, evaluated under the **marginal counterfactual covariate law** $W \sim F_*$ (not merely factual $W \mid A = a$).

| Theoretical Axis | Governing Exact Formula / Limit | Operational Consequence for OCI & Phase 2 |
|---|---|---|
| **Lossy Representation Confounding Floor** (Thm 1.2) | $B_a(\phi) = \dfrac{\operatorname{Cov}(\mu_a(W), e_a(W) \mid \Phi=\phi)}{\mathbb{E}[e_a(W) \mid \Phi=\phi]}$ | Any lossy encoder omitting confounders incurs an irreducible $O(1)$ bias floor as $n \to \infty$ even with $0.00$pp factual ECE. |
| **IPM / CFRNet Balancing Trap** (Thm 1.3) | $\operatorname{IPM}(P_{\Phi\|1}, P_{\Phi\|0}) \to 0 \implies \Phi \perp\!\!\!\perp A \implies \|B_\tau\| \uparrow$ to full crude confounding | Penalizing representation IPM on non-invertible encoders *discards confounders* and drives bias from $0$pp to $+25.5$pp in our reference DGP while factual ECE stays $0$pp. |
| **Propensity Overlap & Text Collapse** (Thm 1.4) | $\mathbb{E}\!\left[\frac{1}{e(1-e)}\right] = 2 + 2\cosh(\mu_\gamma)e^{s^2/2}$; $\mathbb{E}[e(1-e)] \le \frac{1}{2}\sqrt{\pi(1-\pi)}\,\mathrm{BC}(P_1, P_0)$ | ATE variance explodes *exponentially* in propensity log-odds spread $s$ ($45.5\times$ at $s=3$, ESS $= 2.2\%$); $p$ text instruments collapse overlap exponentially; $p/n > 1/2$ yields empirical separability even in an RCT. |
| **ATE Semiparametric Efficiency** (Thms 2.1–2.2) | $V^*_{\text{ATE}} = \mathbb{E}\!\left[\frac{\sigma_1^2(W)}{e(W)} + \frac{\sigma_0^2(W)}{1-e(W)}\right] + \operatorname{Var}(\tau(W))$; bias $O(\|\hat e-e\|_2\|\hat\mu-\mu\|_2)$ | Cross-fitted AIPW/TMLE attains $\mathrm{SE}^*_{\text{ATE}} \approx 4.6$pp ($n=500$) to $0.72$pp ($n=20$k) for mild-obs binary outcomes; non-orthogonal plug-in/T-learners fail CI coverage. |
| **Binary CATE SNR Ceiling** (Thm 2.4) | $\kappa = \dfrac{n\sigma_\tau^2 \bar{w}_{\text{info}}}{d_{\text{eff}}}$, $R^{2,*}_{\text{CATE}} = \dfrac{\kappa}{1+\kappa}$, $r^* = \sqrt{R^{2,*}}$, $\rho_S^* = \frac{6}{\pi}\arcsin(r^*/2)$ | Binary per-patient contrast variance $\sigma_{\text{eff}}^2 \approx 1.0\text{–}1.5$ vs $\mathrm{SD}(\tau) \approx 0.04\text{–}0.10$ caps achievable $R^2_{\text{CATE}}$ at **$14.6\text{–}27.9\%$** at $n=500$ ($d_{\text{eff}} \in [5,15]$) even for an *oracle* knowing the subspace. |
| **Unknown-Support & Rotation Barrier** (Sec 2.2) | Discovery requires $n\sigma_\tau^2/\bar\sigma_{\text{eff}}^2 \gtrsim 2\log M$; rotated embeddings scale as $D_k \sim d^k/k!$ | Finding a pure $\pm 4$pp pair in $p=500$ cols at $n=2{,}000$ has optimal $R^2 \le 0.37\%$; rotating 32 axes cuts 3-way gain from $\ge 95.4\%$ to $\le 4.4\%$. |
| **Joint 3-Target Coherence** (Thms 3.1–3.2) | $\frac{1}{2}(\Delta_0^2 + \Delta_1^2) = \Delta_b^2 + \frac{1}{4}\Delta_\tau^2$; $Y^{\text{mid}} = Y - (A-\frac{1}{2})\hat\tau^*$ removes covariate shift | Joint optimality IS achievable on $F_*$ by decoupling: (i) TMLE ATE $\hat\psi$, (ii) cross-fitted orthogonal CATE $\hat\delta$, (iii) full-sample residualized midpoint $\hat b$ + exact 2-multiplier joint box+moment projection onto $\mathcal{C}(\hat\psi_0, \hat\psi_1)$ (or post-clip re-centered contrast + box-TMLE). |
| **Multimodal Fusion & Block-Ridge LOO** (Thms 4.1–4.3) | Optimal block ratio $\lambda_H^*/\lambda_Z^* = (p_H S_Z)/(p_Z S_H)$; exact LOO uses $P_Z + H_{\Phi_\perp}$ for $\lambda_Z=0$ or joint $H_{\text{joint}}(D_\lambda)$ for any $\lambda_Z \ge 0$ | Uniform ridge on $[Z, \Phi(H)]$ inflates MSE **$27\text{–}54\times$** on noise text and over-shrinks manual confounders $Z$ by $20\text{–}53\%$; block-penalized ridge matches oracle within $1\text{–}9\%$ empirically (oracle/asymptotic "do-no-harm", not an unconditional finite-sample guarantee when penalties/screening are learned). |
| **Fixed-Pattern Foundation Model Illusion** (Thm 5.1) | ID: super-minimax ($O(k_0/n)$ or $O(1)$); OOD: converges to KL projection $\theta^\dagger \in \operatorname{supp}(\Pi_0)$ with $\Omega(1)$ non-vanishing bias | Narrow synthetic priors create illusion of beating minimax bounds ID ($1.4$pp vs $7.2$pp) while failing catastrophically OOD ($12.2$pp vs $1.6$pp at $n=50$k). Hybrid **pretrained representations + explicit cross-fitted semiparametric engine + DR-SuperLearner** dominates globally. |

---

## 1. Formal Problem Setup & Structural Identifiability Limits

### 1.1 Longitudinal Potential Outcomes Framework and Visible vs. Latent Estimands

Consider an observational or randomized clinical cohort of $n$ i.i.d. patients indexed at treatment decision time $t = 0$ (matching OCI's landmarked longitudinal schema, [`docs/longitudinal_model.md`](file:///data1/ken/pcori_dev/onc-causal-inference/docs/longitudinal_model.md) and [`docs/swarm/recon_summary.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/recon_summary.md)). Each patient $i \in \{1, \dots, n\}$ has observable pre-index data $W_i = (H_i, Z_i)$ where:

- $H_i = \big\{(t_{ij}, m_{ij}, x_{ij}) : t_{ij} \le 0\big\}_{j=1}^{L_i}$ is the **unstructured and semi-structured longitudinal history** recorded on or before the index day ($t_{ij} \le 0$), spanning modalities $m_{ij} \in \{\text{notes}, \text{labs}, \text{vitals}, \text{encounters}, \text{PROs}\}$, together with the observation/cadence process $N_i(t)$ and 3-state EHR documentation status (`observed`, `not_documented`, `documented_unknown` / `extraction_failed`).
- $Z_i \in \mathbb{R}^{p_Z}$ are **optional manually specified baseline structured covariates** (with optional missingness indicators and optional soft role hints for confounders/modifiers).
- $A_i \in \{0, 1\}$ is a binary treatment assignment (`1` vs `0`), with true propensity score $e(w) := \mathbb{P}(A = 1 \mid W = w)$ and arm-specific notation $e_1(w) := e(w)$, $e_0(w) := 1 - e(w)$, $\pi_a := \mathbb{P}(A = a)$.
- $Y_i(0), Y_i(1)$ are potential outcomes under control and treatment, covering all three OCI endpoint families:
  1. **Binary event/response:** $Y(a) \in \{0, 1\}$, $\mu_a(w) \in [0, 1]$, $\sigma_a^2(w) = \mu_a(w)(1 - \mu_a(w))$, contrast $\tau(w) \in [-1, 1]$ (risk difference).
  2. **Continuous clinical endpoint:** $Y(a) \in \mathbb{R}$, $\sigma_a^2(w) = \operatorname{Var}(Y(a) \mid W=w) < \infty$.
  3. **Survival Restricted Mean Survival Time (RMST) through horizon $H > 0$:** $Y(a) = \min(T(a), H)$ (or normalized $\min(T(a), H)/H \in [0, 1]$), subject to right censoring $C(a)$ where we observe $\tilde{T} = \min(T, C)$ and $\Delta = \mathbf{1}\{T \le C\}$.

Let $F_*$ denote the target marginal covariate distribution over $W$ (either the population $P_W$ for PATE or the empirical query cohort $\frac{1}{n_q}\sum_{i=1}^{n_q}\delta_{W_i}$ for SATE/query-panel ATE). The three joint causal targets are:

$$\mu_a(w) := \mathbb{E}[Y(a) \mid W = w] \quad (a \in \{0, 1\}), \qquad \tau(w) := \mu_1(w) - \mu_0(w), \qquad \psi := \mathbb{E}_{W \sim F_*}[\tau(W)].$$

**Standard Identification Assumptions on the Visible Pre-Index Record $W$:**
- **(A1) Consistency / SUTVA:** $Y_i = Y_i(A_i)$ almost surely (well-defined intervention, no interference).
- **(A2) Conditional Exchangeability (No Unmeasured Confounding given $W$):** $(Y(0), Y(1)) \perp\!\!\!\perp A \mid W$.
- **(A3) Positivity (Strong Overlap):** $\exists\, \eta \in (0, 1/2]$ such that $\eta \le e(W) \le 1 - \eta$ almost surely.
- **(A4) Conditional Independent Censoring (RMST only):** $T(a) \perp\!\!\!\perp C(a) \mid W, A=a$ and $G_a(H \mid W) := \mathbb{P}(C(a) > H \mid W, A=a) \ge \eta_C > 0$ almost surely.

**Visible-Record vs. Full-State Estimands.** In real EHRs (and in OCI's `unified_v5` / Stream C generators, where missingness and unrecorded physiology $U$ exist), the full clinical state is $(W, U)$ whereas any deployable estimator observes only $W$. By the tower property, the *visible-record causal target* is $\mu_a^{\text{vis}}(w) = \mathbb{E}[\mu_a^{\text{lat}}(w, U) \mid W=w]$ and $\tau^{\text{vis}}(w) = \mathbb{E}[\tau^{\text{lat}}(w, U) \mid W=w]$. Even under randomization ($A \perp\!\!\!\perp (W, U)$), no algorithm mapping $W \mapsto \hat{\tau}(W)$ can beat the **Bayes projection floor**:

$$\mathbb{E}\big[(\hat{\tau}(W) - \tau^{\text{lat}}(W, U))^2\big] = \underbrace{\mathbb{E}\big[\operatorname{Var}(\tau^{\text{lat}}(W, U) \mid W)\big]}_{\text{Irreducible Chart-Capture Floor}} + \mathbb{E}\big[(\hat{\tau}(W) - \tau^{\text{vis}}(W))^2\big].$$

Under observational confounding, missing $U$ causes a qualitatively worse failure—**non-identifiability**—governed by Theorem 1.1.

#### Theorem 1.1 (Exact Unmeasured Confounding Bias and Observational Non-Identifiability)
Suppose $(Y(0), Y(1)) \perp\!\!\!\perp A \mid (W, U)$, while $U$ is unobserved. Denote $\mu_a(w, u) := \mathbb{E}[Y(a) \mid W=w, U=u]$, $e_a(w, u) := \mathbb{P}(A=a \mid W=w, U=u)$, and $e_a^{\text{vis}}(w) := \mathbb{P}(A=a \mid W=w) = \mathbb{E}[e_a(w, U) \mid W=w]$. Then the exact discrepancy between the observable arm regression and the true visible-record counterfactual mean is:

$$\mathbb{E}[Y \mid A=a, W=w] - \mathbb{E}[Y(a) \mid W=w] = \frac{\operatorname{Cov}\!\big(\mu_a(w, U),\, e_a(w, U) \mid W=w\big)}{e_a^{\text{vis}}(w)}. \tag{1.1}$$

Consequently, the observable contrast $\tau^{\text{obs}}(w) := \mathbb{E}[Y \mid A=1, W=w] - \mathbb{E}[Y \mid A=0, W=w]$ satisfies:

$$\tau^{\text{obs}}(w) - \tau^{\text{vis}}(w) = \frac{\operatorname{Cov}\!\big(\mu_1(w, U),\, e(w, U) \mid W=w\big)}{e^{\text{vis}}(w)} + \frac{\operatorname{Cov}\!\big(\mu_0(w, U),\, e(w, U) \mid W=w\big)}{1 - e^{\text{vis}}(w)}. \tag{1.2}$$

In particular, under a sharp null $\mu_1 \equiv \mu_0 \equiv \mu$, the bias simplifies to $\dfrac{\operatorname{Cov}(\mu(w, U), e(w, U) \mid W=w)}{e^{\text{vis}}(w)(1 - e^{\text{vis}}(w))}$.

*Proof.* By consistency and $(Y(a) \perp\!\!\!\perp A) \mid (W, U)$,
$$\mathbb{E}[Y \mid A=a, W=w] = \frac{\mathbb{E}[\mathbf{1}\{A=a\} Y(a) \mid W=w]}{\mathbb{P}(A=a \mid W=w)} = \frac{\mathbb{E}[\mu_a(w, U) e_a(w, U) \mid W=w]}{\mathbb{E}[e_a(w, U) \mid W=w]}.$$
Subtracting $\mathbb{E}[\mu_a(w, U) \mid W=w] = \frac{\mathbb{E}[\mu_a(w, U) \mid W=w]\mathbb{E}[e_a(w, U) \mid W=w]}{e_a^{\text{vis}}(w)}$ yields (1.1). Since $e_0 = 1 - e$, $\operatorname{Cov}(\mu_0, e_0 \mid W) = -\operatorname{Cov}(\mu_0, e \mid W)$, and subtracting arm $0$ from arm $1$ yields the additive sum in (1.2). $\square$

**Observational Equivalence Corollary.** Because two distinct structural laws $(P_1, P_2)$ with hidden $U$ can generate identical observable distributions $P_1(W, A, Y) = P_2(W, A, Y)$ while inducing opposite-signed CATEs $\tau_1^{\text{vis}}(w) = +c s(w)$ and $\tau_2^{\text{vis}}(w) = -c s(w)$ (see the explicit binary construction in [`reports/pfn_foundations_audit_2026-12-18.md`](file:///data1/ken/pcori_dev/onc-causal-inference/reports/pfn_foundations_audit_2026-12-18.md#L152-L162)), no estimator can distinguish $P_1$ from $P_2$ at any sample size $n \to \infty$, imposing an irreducible minimax RMSE floor $\ge c$ regardless of architecture or pretraining.

---

### 1.2 Representation-Induced Confounding Floor & The IPM / CFRNet Trap

Any pipeline processing unstructured clinical text $H_i$ passes $W_i = (H_i, Z_i)$ through a finite-dimensional representation $\Phi_i = \phi(W_i) \in \mathbb{R}^d$ (frozen language embeddings, neural temporal encoder, bottleneck layer, or LLM concept extraction). Treating $\Phi$ as the conditioning set casts all discarded information $W \setminus \Phi$ into the role of an unmeasured confounder $U$. Applying Theorem 1.1 directly yields the exact **Representation-Induced Confounding Floor**.

#### Theorem 1.2 (Representation-Induced Confounding Floor)
Assume (A1)–(A3) hold on the full record $W$, and let $\Phi = \phi(W)$ be any measurable representation with induced propensity $\tilde{e}_a(\phi) := \mathbb{P}(A=a \mid \Phi = \phi)$ and projected estimands $\mu_{a,\Phi}(\phi) := \mathbb{E}[\mu_a(W) \mid \Phi=\phi]$, $\tau_\Phi(\phi) := \mu_{1,\Phi}(\phi) - \mu_{0,\Phi}(\phi)$. Then the asymptotic bias of any estimator conditioning solely on $\Phi$ is:

$$B_a(\phi) := \mathbb{E}[Y \mid A=a, \Phi=\phi] - \mu_{a,\Phi}(\phi) = \frac{\operatorname{Cov}\!\big(\mu_a(W),\, e_a(W) \mid \Phi=\phi\big)}{\tilde{e}_a(\phi)}, \tag{1.3}$$

$$B_\tau(\phi) := \tau_{\text{obs}}(\phi) - \tau_\Phi(\phi) = \frac{\operatorname{Cov}\!\big(\mu_1(W),\, e(W) \mid \Phi=\phi\big)}{\tilde{e}(\phi)} + \frac{\operatorname{Cov}\!\big(\mu_0(W),\, e(W) \mid \Phi=\phi\big)}{1 - \tilde{e}(\phi)}. \tag{1.4}$$

By Cauchy–Schwarz, the pointwise counterfactual arm bias satisfies the sharp, attainable bound:

$$|B_a(\phi)| \le \frac{\sqrt{\operatorname{Var}(\mu_a(W) \mid \Phi=\phi)\,\operatorname{Var}(e(W) \mid \Phi=\phi)}}{\tilde{e}_a(\phi)}, \tag{1.5}$$

and **representation confounding vanishes ($B_a(\Phi) = 0$ a.s.) if and only if** $\operatorname{Cov}(\mu_a(W), e(W) \mid \Phi) = 0$ a.s.—for which it is sufficient that $\Phi$ preserves *either* the full propensity score $e(W)$ (balancing score) *or* both prognostic scores $(\mu_0(W), \mu_1(W))$.

**Measurement Error Amplification on Extracted Concepts.** When $\Phi$ arises from noisy LLM extraction with independent binary error rate $\epsilon$ on a $k$-way interacting confounder/modifier $Q = \prod_{j=1}^k X_j$, the correlation decays exponentially as $r = (1 - 2\epsilon)^k$, capping explainable CATE variance at $r^2 = (1 - 2\epsilon)^{2k}$ (e.g., $\epsilon = 0.10, k = 3 \implies 26.2\%$) while simultaneously leaking confounding bias $\frac{4\alpha b(1-r^2)}{1 - 4\alpha^2 r^2}$ into ATE even with *perfect* factual arm calibration (cf. [`pfn_estimator_geometry_2026-12-18.md`](file:///data1/ken/pcori_dev/onc-causal-inference-estimator-lab/docs/pfn_estimator_geometry_2026-12-18.md#L58-L78)).

#### Theorem 1.3 (Why IPM / Representation-Balancing Losses Like CFRNet/TARNet Can *Increase* Causal Bias)
Consider representation-balancing architectures (e.g., CFRNet, Shalit et al. 2017) minimizing

$$\mathcal{L}_{\text{CFR}}(\phi, h_0, h_1) = \mathcal{L}_{\text{factual}}(\phi, h_0, h_1) + \alpha \cdot \operatorname{IPM}_{\mathcal{G}}\!\big(P_{\Phi \mid A=1},\, P_{\Phi \mid A=0}\big), \quad \alpha > 0,$$

where $\mathcal{G}$ is a characteristic IPM family (e.g., Wasserstein-1 or RKHS MMD). The classic CFRNet counterfactual generalization bound requires $\phi$ to be **invertible** (bijective on $\operatorname{supp}(W)$, preserving unconfoundedness $(Y(0), Y(1)) \perp\!\!\!\perp A \mid \Phi$). When $\phi$ is a **non-invertible** neural encoder (universal in text/longitudinal pipelines):

1. $\operatorname{IPM}_{\mathcal{G}}(P_{\Phi \mid A=1}, P_{\Phi \mid A=0}) = 0 \iff P_{\Phi \mid A=1} = P_{\Phi \mid A=0} \iff \Phi \perp\!\!\!\perp A \iff \tilde{e}(\Phi) \equiv \pi_1$.
2. Hence driving IPM toward $0$ forces $\phi$ to discard **all features predictive of treatment $A$**, stripping out true confounders $C$ alongside instruments $I$.
3. By the law of total variance, forcing $\tilde{e}(\Phi) \equiv \pi_1$ *maximizes* the residual propensity variance $\operatorname{Var}(e(W) \mid \Phi) = \operatorname{Var}(e(W))$ in (1.5). In the exact limit $\operatorname{IPM} = 0$ achieved by discarding confounders, Theorem 1.2 gives:
   $$B_\tau(\Phi) \to \frac{\operatorname{Cov}(\mu_1(W), e(W))}{\pi_1} + \frac{\operatorname{Cov}(\mu_0(W), e(W))}{1 - \pi_1},$$
   which is the **full unadjusted confounding bias**—strictly *increasing* causal bias as $\alpha$ increases, while factual within-arm calibration error $\mathrm{ECE}_{\text{factual}}$ remains **identically zero**!

*Numerical verification (Section 6, Table 6):* Under a true zero effect ($\tau \equiv 0$) with $C \sim \mathcal{N}(0,1)$, $e(C) = \sigma(1.5 C)$, $\mu_0(C) = \mu_1(C) = \sigma(1.2 C)$, pushing an encoder's confounder retention $R^2_{\text{conf}}$ from $100\%$ down to $0\%$ reduces IPM from $1.060 \to 0.000$ while inflating asymptotic ATE bias from **$0.00$pp $\to +25.53$pp** and arm-1 counterfactual CITL bias from **$0.00$pp $\to +12.77$pp**, with factual ECE staying at **$0.00$pp** throughout!

**Implication:** Never apply IPM/domain-adversarial treatment-invariance penalties to a non-invertible causal encoder. Conversely, Dragonnet-style propensity heads preserve confounders, but naive shared-bottleneck multi-task losses suffer gradient dominance by propensity and baseline outcome (Section 3.1).

---

### 1.3 Positivity Limits and High-Dimensional Text Propensity Collapse

Distinguish two regimes:
- **Structural positivity violation:** $\mathbb{P}(e(W) \in \{0, 1\}) > 0$ (e.g., ECOG 3 receiving $0\%$ treatment in [`claude_explains_positivity.txt`](file:///data1/ken/pcori_dev/claude_explains_positivity.txt), where `pred_ITE` flipped sign and yielded $r = -0.53$). Counterfactuals on $\{w : e(w) = 0\}$ are strictly unidentifiable without parametric extrapolation.
- **Near-positivity / empirical overlap violation:** $e(W) \in (0, 1)$ everywhere, yet extreme propensity tails blow up variance and finite-sample empty strata emerge.

#### Theorem 1.4 (Exact Overlap Variance Explosion and High-Dimensional Text Propensity Collapse)
Let $e(W) = \sigma(\eta(W))$ be the propensity score.

1. **Exact Gaussian Log-Odds Variance Inflation:** If $\eta(W) \sim \mathcal{N}(\mu_\gamma, s^2)$, the IPW/AIPW variance inflation factor has the exact closed form:
   $$\mathrm{VIF} := \mathbb{E}\!\left[\frac{1}{e(W)(1 - e(W))}\right] = \mathbb{E}\!\left[2 + e^{\eta(W)} + e^{-\eta(W)}\right] = 2 + 2\cosh(\mu_\gamma)\,e^{s^2 / 2}, \tag{1.6}$$
   with per-arm Kish Effective Sample Size ratio $\mathrm{ESS}_{\text{ATE}} / n = 4 / \mathrm{VIF} \asymp e^{-s^2 / 2}$ decaying **super-exponentially** in $s$, whereas the R-learner overlap curvature $\bar{v} := \mathbb{E}[e(W)(1 - e(W))]$ decays only algebraically as $O(1/s)$ (Table 1).

2. **Bhattacharyya Instrument Curse (D'Amour et al. 2021):** Let $P_a(w) = P(W=w \mid A=a)$ and $\mathrm{BC}(P_1, P_0) = \int \sqrt{dP_1\,dP_0}$ be the Bhattacharyya coefficient ($D_B = -\log \mathrm{BC} \ge 0$). Since $u \le \frac{1}{2}\sqrt{u}$ on $[0, 1/4]$ and $u \mapsto 1/u$ is convex:
   $$\mathbb{E}[e(W)(1 - e(W))] \le \frac{1}{2}\sqrt{\pi_1\pi_0}\,\mathrm{BC}(P_1, P_0), \qquad \mathbb{E}\!\left[\frac{1}{e(W)(1 - e(W))}\right] \ge \frac{2}{\sqrt{\pi_1\pi_0}}\exp\!\big(D_B(P_1, P_0)\big). \tag{1.7}$$
   If unstructured text $H$ contains $p_{\text{inst}}$ weakly treatment-predictive *instruments* (clinic/provider templates, phrasing habits, drug-specific pre-treatment workup orders) with per-feature Bhattacharyya distance $\ge \delta_B > 0$ conditionally independent given confounders, then $D_B(P_1, P_0) \ge p_{\text{inst}}\delta_B$, driving $\mathbb{E}[e(1-e)] \to 0$ and $\mathrm{VIF} \to \infty$ **exponentially in $p_{\text{inst}}$** with *zero* reduction in confounding bias!

3. **Finite-Sample Empirical Separability Phase Transition (Cover 1965; Candès–Sur 2020):** Even in a **pure RCT** ($e(W) \equiv 1/2$), fitting an unregularized linear/logistic propensity model on $p$-dimensional unstructured text embeddings exhibits exact linear separability with probability approaching $1$ once $p/n > 1/2$ (and strictly lower threshold when true signal is present), inducing empirical propensity collapse $\hat{e}(W_i) \in \{0, 1\}$ and infinite IPW weights!

*Proof of (1.6)–(1.7).* For (1.6), $\frac{1}{\sigma(z)(1-\sigma(z))} = (1+e^{-z})(1+e^z) = 2 + e^z + e^{-z}$, and $\mathbb{E}[e^{\pm \eta}] = e^{\pm \mu_\gamma + s^2/2}$. For (1.7), $e(w)(1-e(w)) = \frac{\pi_1 p_1(w)\,\pi_0 p_0(w)}{p(w)^2}$, so $\mathbb{E}[\sqrt{e(1-e)}] = \int \sqrt{\pi_1\pi_0 p_1 p_0}\,dw = \sqrt{\pi_1\pi_0}\,\mathrm{BC}(P_1, P_0)$; applying $e(1-e) \le \frac{1}{2}\sqrt{e(1-e)}$ gives the first inequality, and Jensen's inequality $\mathbb{E}[1/(e(1-e))] \ge 1/\mathbb{E}[e(1-e)]$ yields the second. $\square$

**Implication for OCI:** High-dimensional clinical text propensity models MUST (i) strip copied-forward treatment plans/orders, (ii) apply strong differential shrinkage on text features relative to structured confounders (Section 4), and (iii) prioritize outcome-relevant / collaborative confounder adjustment (excluding pure text instruments).

---

### 1.4 Longitudinal Hazards: Landmarking, Mediators/Colliders, and Immortal Time Bias

Let $\mathcal{F}_{0^-} = \sigma(\{(t_{ij}, m_{ij}, x_{ij}) : t_{ij} \le 0\}, Z_i)$ be the pre-index information filtration. Violating temporal causality breaks identifiability independently of sample size $n$:

1. **Pre-Index Treatment-Plan Leakage (Quasi-Instruments):** Notes dated $t \le 0$ frequently document the selected regimen ("plan to initiate pembrolizumab next week") or drug-specific pre-testing (echocardiogram prior to anthracycline). Conditioning on near-deterministic proxies of $A$ collapses $e(W) \to \{0, 1\}$ via Theorem 1.4(2), destroying overlap without capturing baseline physiological confounding.
2. **Post-Treatment Mediator Adjustment & Collider Stratification ($t_{ij} > 0$):** Including post-index notes, labs, or encounter counts $M$ (e.g., on-treatment toxicity, restaging scan):
   - *Mediator bias:* Blocks indirect causal paths $A \to M \to Y$, estimating only the controlled direct effect rather than total effect $\tau(W)$.
   - *Collider stratification bias:* If unobserved severity $U$ causes both $M$ and $Y$ ($A \to M \leftarrow U \to Y$), conditioning on $M$ induces non-zero spurious association $\mathbb{E}[Y \mid A=1, M] - \mathbb{E}[Y \mid A=0, M] \ne 0$ even under a sharp null $Y(1) \equiv Y(0)$.
3. **Immortal Time Bias (Time-Zero Misalignment):** If patients are indexed at diagnosis $t_0$ but treatment begins at $T_{\text{start}} > t_0$, treated patients must survive $[t_0, T_{\text{start}})$ to be classified as treated. Misassigning immortal pre-treatment person-time artificially inflates treated RMST by at least $\mathbb{E}[\min(T_{\text{start}} - t_0, H) \mid A=1]$ even for an inert drug. Target-trial emulation (Hernán & Robins 2016) and OCI's hard `day_from_index <= 0` gate are strictly necessary.
4. **Informative Longitudinal Observation Process:** In EHRs, visit cadence and measurement missingness $N_i(t)$ for $t \le 0$ are driven by clinical acuity $U_i$. Retaining pre-index recency, observation counts, lab trajectories (`latest`, `slope`, `nadir`/`volatility`), and 3-state missingness indicators reduces representation confounding (Theorem 1.2); conversely, post-index surveillance frequency is a collider.

---

## 2. Exact Statistical and Information-Theoretic Bounds by Target

### 2.1 Target 1: Average Treatment Effect (ATE), $\psi = \mathbb{E}_{F_*}[\tau(W)]$

#### Theorem 2.1 (Semiparametric Efficiency Bound for ATE — Binary, Continuous, and Censored RMST)
Under (A1)–(A3) in the nonparametric model $\mathcal{M}_{\text{np}}$, the Efficient Influence Function (EIF) for $\psi = \mathbb{E}_P[Y(1) - Y(0)]$ is:

$$\varphi_{\text{ATE}}(O; P) = \mu_1(W) - \mu_0(W) - \psi + \frac{A(Y - \mu_1(W))}{e(W)} - \frac{(1 - A)(Y - \mu_0(W))}{1 - e(W)}. \tag{2.1}$$

Every regular asymptotically linear (RAL) estimator satisfies $\sqrt{n}(\hat{\psi} - \psi) \rightsquigarrow \mathcal{N}(0, V)$ with variance lower-bounded by the semiparametric efficiency bound (Hahn 1998; Robins & Rotnitzky 1995):

$$V^*_{\text{PATE}} = \operatorname{Var}(\varphi_{\text{ATE}}) = \underbrace{\mathbb{E}\!\left[\frac{\sigma_1^2(W)}{e(W)} + \frac{\sigma_0^2(W)}{1 - e(W)}\right]}_{V^*_{\text{SATE}} \text{ (conditional / query-panel floor)}} + \operatorname{Var}(\tau(W)). \tag{2.2}$$

- For **binary outcomes**, $\sigma_a^2(W) = \mu_a(W)(1 - \mu_a(W))$.
- For **right-censored RMST** ($L = \min(T, H)$) under (A4) with event survival $S_a(u \mid w)$, censoring survival $G_a(u \mid w)$, censoring hazard $d\Lambda_{C,a}(u \mid w)$, and conditional residual RMST $m_a(u, w) = \mathbb{E}[L(a) \mid T(a) \ge u, W=w]$, replacing $Y$ in (2.1) with the Robins–Rotnitzky augmented IPCW pseudo-outcome
  $$\psi_{\text{RMST},a}(O) = \frac{\Delta_H L}{G_a(L \mid W)} + \int_0^H \frac{m_a(u, W)}{G_a(u \mid W)}\,dM_{C,a}(u \mid W)$$
  yields the exact conditional arm variance in (2.2):
  $$\sigma_{a,\text{RMST}}^2(w) = \operatorname{Var}(L(a) \mid W=w) + \int_0^H \frac{S_a(u \mid w)\,\operatorname{Var}(L(a) \mid T(a) \ge u, W=w)}{G_a(u \mid w)}\,d\Lambda_{C,a}(u \mid w). \tag{2.3}$$
  *(Exactness of (2.3)—specifically $S_a(u)\operatorname{Var}(L \mid T \ge u)$ rather than $Q(u)^2$—is independently verified against 400k-sample Monte Carlo in `verify_all_bounds.py` Test 2 to $0.15\%$.)*

#### Theorem 2.2 (Neyman Orthogonality, Cross-Fitting, and Finite-Sample Double-Robustness Product Rate)
Let $(\hat{e}^{(-k)}, \hat{\mu}_0^{(-k)}, \hat{\mu}_1^{(-k)})$ be $K$-fold cross-fitted nuisance estimators (Chernozhukov et al. 2018) bounded away from $\{0, 1\}$ by $\eta$. The cross-fitted AIPW (or TMLE) estimator satisfies:

$$\hat{\psi}_{\text{AIPW}} - \psi = \frac{1}{n}\sum_{i=1}^n \varphi_{\text{ATE}}(O_i; P) + R_{1,n} + R_{2,n},$$

where the empirical-process term $R_{1,n} = O_P\!\big(n^{-1/2}(\|\hat{e}-e\|_2 + \|\hat{\mu}-\mu\|_2)\big) = o_P(n^{-1/2})$ (strictly requiring cross-fitting to avoid Donsker overfitting bias in high-dim/neural models), and the exact second-order bias remainder is:

$$R_{2,n} = \mathbb{E}\!\left[(\hat{e}(W) - e(W))\left(\frac{\hat{\mu}_1(W) - \mu_1(W)}{\hat{e}(W)} + \frac{\hat{\mu}_0(W) - \mu_0(W)}{1 - \hat{e}(W)}\right)\right],$$

$$|R_{2,n}| \le \frac{1}{\eta}\|\hat{e} - e\|_{L^2(P)}\big(\|\hat{\mu}_1 - \mu_1\|_{L^2(P)} + \|\hat{\mu}_0 - \mu_0\|_{L^2(P)}\big). \tag{2.4}$$

**Critical Consequences for High-Dimensional / Neural Pipelines:**
1. **Product Rate Requirement:** Achieving $\sqrt{n}$-consistency, efficiency ($V^*_{\text{ATE}}$), and nominal $95\%$ CI coverage requires $\|\hat{e}-e\|_2 \|\hat{\mu}-\mu\|_2 = o_P(n^{-1/2})$ (e.g., both nuisances $o_P(n^{-1/4})$).
2. **Non-Orthogonal Plug-In / T-Learner Failure:** A plug-in T-learner $\frac{1}{n}\sum (\hat\mu_1 - \hat\mu_0)$ incurs **first-order bias** $O(\|\hat\mu - \mu\|_2)$, which dominates $O(n^{-1/2})$ whenever nuisance rates are nonparametric ($n^{-\alpha_\mu}$ with $\alpha_\mu < 1/2$), causing CI coverage to collapse toward $0\%$.
3. **Slow-Rate High-Dim Text Nuisances:** Even *with* cross-fitted AIPW/TMLE, if high-dimensional unstructured representations force slow nuisance rates (e.g., $\alpha_e = \alpha_\mu = 0.18$ due to large $d_{\text{eff}}$), the product bias $n^{-0.36} \gg n^{-0.50}$ still produces finite-sample bias and undercoverage—making multimodal representation compression and block regularization (Section 4) essential even for ATE.
4. **R-Learner ATO vs. Marginal ATE Warning:** A constant R-learner $\hat{\psi}_R = \frac{\sum (A-\hat{e})(Y-\hat{m})}{\sum (A-\hat{e})^2}$ estimates the **overlap-weighted ATE** $\psi_{\text{ATO}} = \frac{\mathbb{E}[e(1-e)\tau(W)]}{\mathbb{E}[e(1-e)]} \ne \psi$ whenever $\tau(W)$ correlates with $e(W)(1-e(W))$. Use AIPW/TMLE—not R-learner—to anchor the marginal ATE $\psi$.

---

### 2.2 Target 2: CATE / ITE Estimation, $\tau(w) = \mu_1(w) - \mu_0(w)$

#### Theorem 2.3 (Minimax Nonparametric CATE Rates: Oracle vs. Plug-In Failures)
Suppose $W \in [0, 1]^d$ with Hölder smoothness $e \in \mathcal{H}(\alpha)$, $\mu_0 \in \mathcal{H}(\beta)$, and $\tau \in \mathcal{H}(\gamma)$ (typically $\gamma > \beta$ in oncology: baseline risk depends on complex comorbidity/staging interactions, whereas treatment effect modification is sparser/smoother).

- **Oracle CATE Rate (known nuisances):** $R^*_{\text{oracle}}(n; d, \gamma) \asymp n^{-\frac{2\gamma}{2\gamma + d}}$ in $L^2(P)$ MSE ($\mathrm{PEHE}^2$).
- **Plug-In T-Learner Failure:** Estimating $\hat\mu_0, \hat\mu_1$ separately inherits the rougher baseline smoothness $\beta$, suffering $\mathbb{E}[\|\hat\tau_T - \tau\|_2^2] \gtrsim n^{-\frac{2\beta}{2\beta + d}} \gg n^{-\frac{2\gamma}{2\gamma + d}}$ whenever $\beta < \gamma$.
- **S-Learner Shrinkage Failure:** Under regularization with $\operatorname{Var}(\tau) \ll \operatorname{Var}(\mu_0)$, a single model $\hat\mu(W, A)$ shrinks treatment interactions aggressively toward $0$ (Künzel et al. 2019).
- **DR-Learner (Kennedy 2023) & R-Learner (Nie & Wager 2021) Oracle-Adaptive Rates:**
  - Cross-fitted DR-learner regresses $\varphi_{\text{DR}}(O) = \hat\mu_1 - \hat\mu_0 + \frac{A(Y-\hat\mu_1)}{\hat e} - \frac{(1-A)(Y-\hat\mu_0)}{1-\hat e}$ on $W$, achieving:
    $$\mathbb{E}\big[\|\hat\tau_{\text{DR}} - \tau\|_2^2\big] \lesssim n^{-\frac{2\gamma}{2\gamma + d}} + \|\hat e - e\|_4^2 \max_{a \in \{0,1\}}\|\hat\mu_a - \mu_a\|_4^2, \tag{2.5}$$
    attaining the oracle rate whenever $\frac{\alpha}{2\alpha+d} + \frac{\beta}{2\beta+d} \ge \frac{\gamma}{2\gamma+d}$.
  - Cross-fitted R-learner minimizes $\frac{1}{n}\sum_i [(Y_i - \hat m^{(-k)}(W_i)) - (A_i - \hat e^{(-k)}(W_i))\tau(W_i)]^2 + \Lambda(\tau)$, attaining the same oracle rate in the overlap-weighted norm $\|g\|_{L^2(e(1-e)P)}^2$ with remainder $O(\|\hat e - e\|_4^4 + \|\hat e - e\|_4^2 \|\hat m - m\|_4^2)$—and **dramatically lower finite-sample variance** than DR-learner under poor overlap because it never divides by $\hat e(1-\hat e)$.
- **Fundamental Nonparametric Minimax Barrier (Kennedy et al. 2024):** When nuisances are too rough ($\frac{\alpha+\beta}{2}$ too small relative to $\gamma$), *no estimator* achieves the oracle rate $n^{-\frac{2\gamma}{2\gamma+d}}$; the minimax rate slows to $n^{-\frac{2\gamma}{2\gamma+d}} + n^{-\frac{2(\alpha+\beta)}{2(\alpha+\beta)+d}}$ via second-order U-statistic/Le Cam lower bounds.

#### Theorem 2.4 (Exact Semiparametric Fisher Information & van Trees Ceilings for Binary and Continuous CATE)
Consider a $d_{\text{eff}}$-dimensional CATE model $\tau(W) = \psi + \theta^\top \tilde\psi(W)$ with arbitrary unknown infinite-dimensional baseline nuisance $\mu_0(W)$, where $\mathbb{E}[\tilde\psi(W)] = 0$, $\operatorname{Cov}(\tilde\psi(W)) = I_{d_{\text{eff}}}$, and $\sigma_\tau^2 := \operatorname{Var}(\tau(W)) = \|\theta\|_2^2$.

1. **Exact Semiparametric Efficient Score & Fisher Information Matrix:** Projecting the score for $\theta$ onto the orthocomplement of the infinite-dimensional tangent space for $\mu_0(W)$ yields the exact precision-weighted propensity $\tilde e(W) = \frac{e/\sigma_1^2}{e/\sigma_1^2 + (1-e)/\sigma_0^2}$ and exact **semiparametric Fisher information matrix** (Chamberlain 1987; Robins 1994):
   $$I_{\text{eff}}(\theta) = \mathbb{E}\!\Big[w_{\text{info}}(W)\,\tilde\psi(W)\tilde\psi(W)^\top\Big], \qquad w_{\text{info}}(w) := \left(\frac{\sigma_1^2(w)}{e(w)} + \frac{\sigma_0^2(w)}{1 - e(w)}\right)^{-1}. \tag{2.6}$$
   Notice the exact per-patient effective contrast noise variance $\sigma_{\text{eff}}^2(w) := w_{\text{info}}(w)^{-1}$:
   - *Continuous homoscedastic ($\sigma_0 = \sigma_1 = \sigma$):* $\sigma_{\text{eff}}^2(w) = \dfrac{\sigma^2}{e(w)(1-e(w))} \ge 4\sigma^2$ (estimating a contrast requires at least **$4\times$** the sample size of a single arm mean!).
   - *Binary outcome ($\sigma_a^2 = \mu_a(1-\mu_a)$):* At $e = 0.5, \mu_0 \approx \mu_1 \approx 0.5$, $\sigma_{\text{eff}}^2 = \frac{0.25}{0.5} + \frac{0.25}{0.5} = 1.0$, meaning **each Bernoulli observation has effective contrast noise SD $\approx 1.00$ ($100$pp)** against realistic oncology CATE spread $\sigma_\tau \in [0.04, 0.15]$ ($4\text{–}15$pp)—a per-patient SNR of just **$0.0016\text{–}0.0225$**! Under moderate-to-strong confounding ($e = 0.10$), $\sigma_{\text{eff}}^2$ jumps to $\approx 2.8$.

2. **Exact van Trees / Bayes-Optimal Ceilings Across All CATE Metrics:** Under an isotropic prior $\theta \sim \mathcal{N}(0, \frac{\sigma_\tau^2}{d_{\text{eff}}} I_{d_{\text{eff}}})$ with average effective precision $\bar w_{\text{info}} := \mathbb{E}[w_{\text{info}}(W)]$ (so $\bar\sigma_{\text{eff}}^2 = \bar w_{\text{info}}^{-1}$), define the **study-level effective SNR per degree of freedom**:
   $$\kappa := \frac{n\,\sigma_\tau^2\,\bar w_{\text{info}}}{d_{\text{eff}}} = \frac{n\,\sigma_\tau^2}{d_{\text{eff}}\,\bar\sigma_{\text{eff}}^2}. \tag{2.7}$$
   By the van Trees (Bayesian Cramér–Rao) inequality (exact under asymptotic normality / Gaussian likelihood, and an unconditional Bayes lower/upper bound for regular models), **no estimator knowing even the exact $d_{\text{eff}}$-dimensional subspace** can surpass:

   $$\begin{aligned}
   \mathrm{PEHE}_{\text{centered}}^* &= \frac{\sigma_\tau}{\sqrt{1 + \kappa}}, \qquad & \mathrm{PEHE}_{\text{total,SATE}}^* &= \sqrt{\frac{V^*_{\text{SATE}}}{n} + \frac{\sigma_\tau^2}{1 + \kappa}}, \\
   R_{\text{CATE}}^{2,*} &= \frac{\kappa}{1 + \kappa}, \qquad & r^*(\hat\tau, \tau) &= \sqrt{\frac{\kappa}{1 + \kappa}}, \\
   \rho_S^*(\hat\tau, \tau) &= \frac{6}{\pi}\arcsin\!\left(\frac{r^*}{2}\right), \qquad & \mathrm{AUTOC}^* &= r^*\,\sigma_\tau\,C_{\text{AUTOC}}, \qquad \mathrm{Qini}^* = r^*\,\sigma_\tau\,C_{\text{Qini}},
   \end{aligned} \tag{2.8}$$
   (where $V^*_{\text{SATE}}/n$ is the query-panel/SATE intercept variance; for PATE over fresh covariate draws, replace $V^*_{\text{SATE}}$ with $V^*_{\text{PATE}} = V^*_{\text{SATE}} + \sigma_\tau^2$), and for jointly Gaussian $(\hat\tau, \tau)$ the exact universal ranking constants (verified to $10^{-10}$ in `compute_ate_cate_bounds.py` and Monte Carlo in Test 3) are:
   $$C_{\text{AUTOC}} = \int_{-\infty}^{\infty} \frac{\phi(z)^2}{\Phi(-z)}\,dz = 0.9031972856, \qquad C_{\text{Qini}} = \int_{-\infty}^{\infty} \phi(z)^2\,dz = \frac{1}{2\sqrt{\pi}} = 0.2820947918. \tag{2.9}$$
   Consequently, **both the achievable fraction of Oracle AUTOC ($\mathrm{AUTOC}/\mathrm{AUTOC}_{\text{oracle}}$) and the achievable fraction of Oracle Qini ($\mathrm{Qini}/\mathrm{Qini}_{\text{oracle}}$) equal exactly $r^* = \sqrt{\kappa / (1 + \kappa)}$!**

*Reconciling Prior OCI Observations ([`claude_explains_maximum_ite_feasible.txt`](file:///data1/ken/pcori_dev/claude_explains_maximum_ite_feasible.txt)):* In that 10-confounder / 20-interaction binary experiment ($\sigma_\tau = 0.237$, $n = 1{,}000$, $\bar\sigma_{\text{eff}}^2 \approx 1.2$), equation (2.8) gives $r^* \approx 0.87$ for an oracle linear subspace ($d_{\text{eff}} \approx 15$); an honest `CausalForestDML` suffers an additional $\sim 2\text{–}4\times$ effective sample loss from honest sample-splitting + axis-aligned tree bias, directly explaining why its empirical correlation plateaued at $r \approx 0.55$ ($n=1$k) and $r \approx 0.68$ ($n=50$k).

#### Unknown-Support Discovery & Embedding Rotation Barriers (Fano / Testing Bounds)
Theorem 2.4 assumes the $d_{\text{eff}}$ active coordinates are *known*. When the estimator must discover a sparse modifier or pure $k$-way interaction among $M$ candidate patterns (e.g., $M = p$ main effects or $M = \binom{p}{2}$ pairs), Fano's inequality and exact finite-sample Neyman–Pearson likelihood-ratio testing (developed for OCI's symmetric pair benchmark in [`pfn_r_learner_theory_2026-12-18.md`](file:///data1/ken/pcori_dev/onc-causal-inference/docs/pfn_r_learner_theory_2026-12-18.md) and extended to rotated continuous spaces via spherical harmonics in Astra's [`pfn_estimator_bounds_2026-12-18.md`](file:///data1/ken/pcori_dev/onc-causal-inference-estimator-lab/docs/pfn_estimator_bounds_2026-12-18.md)) establish two sharp phase transitions:

1. **Axis-Aligned Sparse Discovery Threshold:** Under symmetric binary RCT with contrast $\pm \delta_{\text{eff}}$, per-patient information is $I(\delta_{\text{eff}}) = \frac{1}{2}[(1+\delta_{\text{eff}})\log(1+\delta_{\text{eff}}) + (1-\delta_{\text{eff}})\log(1-\delta_{\text{eff}})] \approx \delta_{\text{eff}}^2/2$, giving the sharp discoverability boundary:
   $$n_{\text{crit}} \approx \frac{\log(2M)}{I(\delta_{\text{eff}})} \approx \frac{2\log(2M)}{\delta_{\text{eff}}^2} \quad \text{(more generally } \frac{n\,\sigma_\tau^2}{\bar\sigma_{\text{eff}}^2} \gtrsim 2\log(2M)\text{)}. \tag{2.10}$$
   Below $n_{\text{crit}}$, **no algorithm** achieves nontrivial CATE $R^2$ (Table 4: for a pure $\pm 4$pp pair in $p = 500$ variables, $M = 124{,}750$, at $n = 2{,}000$ the exact upper bound over *all* algorithms is $R^2 \le 0.37\%$!).
2. **Rotational / Spherical-Harmonic Curse of Unstructured Embeddings:** If the same $k$-way clinical interaction lives along unknown directions inside an unaligned $d$-dimensional dense text embedding (rather than axis-aligned structured/clinical concepts), the effective hypothesis count explodes from $\binom{d}{k}$ to the spherical-harmonic space dimension $D_k = \binom{d+k-1}{k} - \binom{d+k-3}{k-2} \sim d^k / k!$ (Astra's exact result: at $n=20{,}000, d=32, k=3$, binary contrast $\pm 5$pp, unknown rotation slashes optimal CATE $R^2$ from **$\ge 95.44\%$** on aligned axes to **$\le 4.44\%$** globally and **$\le 0.25\%$** for any fixed-kernel linear-in-response estimator). This provides the fundamental theoretical justification for **clinical concept alignment / axis discovery** from pretreatment text (Section 4.2).

---

### 2.3 Target 3: Calibrated Arm-Specific Counterfactual Predictions ($\mu_0(W), \mu_1(W)$)

#### Theorem 2.5 (Counterfactual Proper Scoring Rule Decomposition)
Let $S(q, y)$ be any strictly proper scoring rule with Bregman divergence $D_S$ (Brier score $(q-y)^2 \implies D_S(p\|q) = (p-q)^2$; Binary Log-Loss $\implies D_S(p\|q) = \operatorname{KL}(\operatorname{Bern}(p)\|\operatorname{Bern}(q))$; Continuous MSE $\implies D_S(p\|q) = (p-q)^2$). Evaluated on the **counterfactual arm-$a$ target population** $(W, Y(a))$ with $W \sim F_*$:

$$\mathbb{E}_{F_*}\big[S(\hat\mu_a(W), Y(a))\big] = \underbrace{\mathbb{E}_{F_*}\big[S(\mu_a(W), Y(a))\big]}_{\text{Irreducible Bayes Risk } \mathcal{R}_a^*} + \underbrace{\mathbb{E}_{F_*}\big[D_S(\bar\mu_a(\hat\mu_a(W)) \,\|\, \hat\mu_a(W))\big]}_{\text{Counterfactual Calibration Error } \mathrm{Cal}_a} + \underbrace{\mathbb{E}_{F_*}\big[D_S(\mu_a(W) \,\|\, \bar\mu_a(\hat\mu_a(W)))\big]}_{\text{Grouping / Resolution Deficit } \mathrm{Grp}_a}, \tag{2.11}$$

where $\bar\mu_a(q) := \mathbb{E}_{F_*}[\mu_a(W) \mid \hat\mu_a(W) = q] = \mathbb{E}_{F_*}[Y(a) \mid \hat\mu_a(W) = q]$ is the exact counterfactual calibration curve (Murphy 1973; Bröcker 2009; Kull & Flach 2015). For binary outcomes, the exact irreducible floors are $\mathcal{R}_{a,\text{Brier}}^* = \mathbb{E}_{F_*}[\mu_a(1-\mu_a)] = \bar\mu_a(1-\bar\mu_a) - \operatorname{Var}(\mu_a(W))$ and $\mathcal{R}_{a,\text{LL}}^* = \mathbb{E}_{F_*}[H_b(\mu_a(W))]$ (Table 5). Note that $\mathrm{AUROC}$ ignores $\mathrm{Cal}_a$ completely, whereas a constant predictor $\hat\mu_a \equiv \bar\mu_a$ achieves $\mathrm{Cal}_a = 0$ with maximal $\mathrm{Grp}_a = \operatorname{Var}(\mu_a(W))$. Hence arm evaluation must measure **excess proper score ($\mathcal{R}_a - \mathcal{R}_a^*$), counterfactual CITL, calibration slope, ECE, and AUROC/$R^2$ jointly**.

#### Theorem 2.6 (Counterfactual Covariate Shift Between $P(W \mid A=a)$ and $P(W)$ & DR Calibration Bounds)
In observational data, arm-$a$ observations follow $P_a(W) = P(W \mid A=a)$ with Radon–Nikodym shift density $\frac{dP}{dP_a}(w) = \frac{\pi_a}{e_a(w)}$ relative to target marginal $P(W)$.

1. **Exact Factual-vs-Counterfactual Calibration Gap:** Even if $\hat\mu_a$ is **perfectly calibrated factually** ($\mathbb{E}[Y \mid \hat\mu_a(W)=q, A=a] = q$), applying Theorem 1.1 to the coarse $\sigma$-algebra $\sigma(\hat\mu_a(W))$ proves its exact counterfactual calibration error at prediction level $q$ is:
   $$\mathbb{E}_P[Y(a) \mid \hat\mu_a(W) = q] - q = -\frac{\operatorname{Cov}\!\big(\mu_a(W),\, e_a(W) \mid \hat\mu_a(W) = q\big)}{\mathbb{E}[e_a(W) \mid \hat\mu_a(W) = q]}. \tag{2.12}$$
   Whenever $\hat\mu_a$ is misspecified, regularized, or fit on a lossy encoder, this covariance is nonzero—meaning **zero factual ECE coexists with large counterfactual miscalibration** (Table 6).
2. **Regularization-Induced Counterfactual Shift Bias:** Standard ridge, $L_1$, GBDT, or neural weight decay applied to factual arm-$a$ ERM shrinks predictions toward the **factual arm mean** $\mathbb{E}_{P_a}[\mu_a(W)]$, not the counterfactual marginal mean $\mathbb{E}_P[\mu_a(W)]$, inducing first-order CITL bias $\propto \lambda_{\text{shrink}}(\mathbb{E}_{P_a}[\mu_a] - \mathbb{E}_P[\mu_a])$.
3. **IPW-ERM vs. Doubly Robust / TMLE Counterfactual Calibration Bounds:**
   - Pure IPW-reweighted arm ERM (weights $w_i = 1/\hat e_a(W_i)$) removes asymptotic shift bias but inflates finite-sample excess risk by $\sqrt{\mathbb{E}[1/e_a(W)]} = \sqrt{\pi_a^{-1}(1 + \chi^2(P \| P_a))}$.
   - **Doubly Robust / TMLE Calibration**—either clever-covariate logistic fluctuation $\operatorname{logit}\hat\mu_a^*(w) = \operatorname{logit}\hat\mu_a(w) + \varepsilon_a/\hat e_a(w)$ or isotonic/bin calibration against cross-fitted EIF pseudo-outcomes $\Gamma_{a,i} = \hat\mu_a^{(-k)}(W_i) + \frac{\mathbf{1}\{A_i=a\}}{\hat e_a^{(-k)}(W_i)}(Y_i - \hat\mu_a^{(-k)}(W_i))$—achieves **doubly robust counterfactual calibration error** on every calibration bin $B_m$:
     $$\big|\mathbb{E}_P[Y(a) - \hat\mu_a^*(W) \mid \hat\mu_a^*(W) \in B_m]\big| = O_P(n_m^{-1/2}) + O_P\!\big(\|\hat e_a - e_a\|_{L^2(B_m)}\|\hat\mu_a - \mu_a\|_{L^2(B_m)}\big), \tag{2.13}$$
     while preserving native $[0,1]$ probability bounds and avoiding IPW variance blow-up in the first stage.

---

## 3. Joint Multi-Objective Tradeoffs & Structural Coherence

### 3.1 The Three-Way Finite-Sample Tension

The three causal targets pull any single naive model in conflicting directions:

| Objective | Ideal Feature Set | Ideal Regularization | Target Weighting | Failure Mode of Naive Paradigm |
|---|---|---|---|---|
| **Arm Predictions $\mu_a(W)$** | All prognostic covariates + confounders + modifiers | Light shrinkage on strong prognostic main effects | Marginal $P(W)$ across both arms | **T-learner:** suffers factual-to-counterfactual shift bias under regularization & blows up CATE error by baseline noise $\Delta\mu_1 - \Delta\mu_0$. |
| **ATE $\psi$** | Confounders (strictly *excluding* pure instruments) | Orthogonal cross-fitted balancing ($\|\hat e-e\|_2\|\hat\mu-\mu\|_2 = o_P(n^{-1/2})$) | Unweighted $P(W)$ (AIPW/TMLE) | **Plug-in / R-learner constant:** first-order nuisance bias (plug-in) or wrong target $\psi_{\text{ATO}} \ne \psi$ (R-learner). |
| **CATE $\tau(W)$** | Effect modifiers (often sparse, $\operatorname{Var}(\tau) \ll \operatorname{Var}(\mu_0)$) | Heavy shrinkage on contrast $\delta(W)$; orthogonal residualization of $\mu_0$ | Overlap-weighted $e(1-e)P$ (R-learner) or marginal $P$ (DR-learner) | **S-learner / Dragonnet:** baseline & propensity gradients swamp weak CATE signal (`pred_Y0`–`pred_Y1` $r=0.943$, `ITE r=0.209` in `claude_explains_this_is_hard.txt`). |

**Critique of Heuristic Neural Fixes.** Earlier exploratory notes ([`claude_explains_this_is_hard.txt`](file:///data1/ken/pcori_dev/claude_explains_this_is_hard.txt)) proposed heuristic penalties such as `diversity_loss = -|y1_prob - y0_prob|.mean()` or `direction_loss` to break `Y0`/`Y1` head collapse. **Theorem 2.5 proves these losses are statistically unsound:** they break strict propriety, destroy Bayes calibration, and mathematically force nonzero spurious heterogeneity under any true null $\tau(W) \equiv 0$. Similarly, OCI's active PFN loss $R + 0.5\sqrt{R + 10^{-4}}$ shifts the unrestricted Bayes optimum toward a geometric median, attenuating true posterior means by up to $91\%$ ([`pfn_estimator_theory_2026-12-18.md`](file:///data1/ken/pcori_dev/onc-causal-inference/docs/pfn_estimator_theory_2026-12-18.md#L73-L86)).

### 3.2 Exact Coherence Conditions and Orthogonal Decoupling

We require three structural coherence invariants:
$$\text{(C1) } \hat\mu_1(w) - \hat\mu_0(w) = \hat\tau(w)\;\forall w, \qquad \text{(C2) } \mathbb{E}_{F_*}[\hat\tau(W)] = \hat\psi, \qquad \text{(C3) } \hat\mu_0(w), \hat\mu_1(w) \in [0, 1] \text{ (bounded endpoints)}.$$

#### Theorem 3.1 (Exact Orthogonal Risk Decoupling of Midpoint, ATE, and Centered CATE)
Write $b(w) := \frac{1}{2}(\mu_0(w) + \mu_1(w))$ for the **counterfactual arm midpoint**, $m(w) := (1-e(w))\mu_0(w) + e(w)\mu_1(w)$ for the **marginal outcome**, and $\Delta_a := \hat\mu_a - \mu_a$, $\Delta_b := \hat b - b$, $\Delta_\tau := \hat\tau - \tau = \Delta_1 - \Delta_0$, $\bar\Delta_\tau := \mathbb{E}_{F_*}[\Delta_\tau]$. For **any** coherent predictions $(\hat\mu_0, \hat\mu_1, \hat\tau)$ satisfying (C1), two exact algebraic identities hold pointwise:

$$\frac{1}{2}\big(\Delta_0^2 + \Delta_1^2\big) = \Delta_b^2 + \frac{1}{4}\Delta_\tau^2, \qquad (1 - e)\Delta_0^2 + e\Delta_1^2 = \Delta_m^2 + e(1-e)\Delta_\tau^2 \quad (\text{at known } e). \tag{3.1}$$

Integrating the first identity over $F_*$ shows that **any** positively weighted joint multi-objective squared-error risk decouples *orthogonally* into three independent estimation subproblems:

$$w_{\text{arm}}\cdot\frac{\mathbb{E}[\Delta_0^2] + \mathbb{E}[\Delta_1^2]}{2} + w_{\text{ATE}}\,\bar\Delta_\tau^2 + w_{\text{CATE}}\,\mathbb{E}[(\Delta_\tau - \bar\Delta_\tau)^2] = w_{\text{arm}}\mathbb{E}[\Delta_b^2] + \left(\frac{w_{\text{arm}}}{4} + w_{\text{ATE}}\right)\bar\Delta_\tau^2 + \left(\frac{w_{\text{arm}}}{4} + w_{\text{CATE}}\right)\mathbb{E}[(\Delta_\tau - \bar\Delta_\tau)^2]. \tag{3.2}$$

*Proof.* Immediate from the parallelogram law $\frac{1}{2}((u - v/2)^2 + (u + v/2)^2) = u^2 + v^2/4$ applied to $u = \Delta_b, v = \Delta_\tau$, and orthogonality of mean $\bar\Delta_\tau$ and centered deviation $\Delta_\tau - \bar\Delta_\tau$ in $L^2(F_*)$. $\square$

#### Theorem 3.2 (Joint Asymptotic Optimality via Residualized-Midpoint Reconstruction + Coupled Box-TMLE)
Suppose we decouple estimation into four steps:
1. **Cross-Fitted Efficient ATE & Arm Marginals:** Compute cross-fitted TMLE (or AIPW) estimates $\hat\psi_{0,\text{TMLE}}, \hat\psi_{1,\text{TMLE}}$ and $\hat\psi_{\text{TMLE}} = \hat\psi_{1,\text{TMLE}} - \hat\psi_{0,\text{TMLE}}$, achieving the semiparametric efficiency bound $V^*_{\text{ATE}}$ (Theorem 2.1).
2. **Cross-Fitted Orthogonal CATE Personalization:** Fit a stacked cross-fitted R-learner / DR-learner $\tilde\tau(w)$ (achieving the oracle CATE rate in Theorem 2.3 and optimal SNR shrinkage in Theorem 2.4), and project it onto the ATE constraint (C2) via the **unique $L^2(F_*)$-minimum shift**:
   - Unbounded continuous outcomes: $\hat\tau^*(w) := \hat\psi_{\text{TMLE}} + (\tilde\tau(w) - \mathbb{E}_{F_*}[\tilde\tau(W)])$.
   - Bounded $[0, 1]$ outcomes (where $\hat\tau^*(w) \in [-1, 1]$ is required): solve the **exact 1D monotone re-centering bisection** for $s^* \in \mathbb{R}$ so that
     $$\hat\tau^*(w) := \operatorname{clip}\!\big(\tilde\tau(w) + s^*,\; -1,\; 1\big) \quad \text{satisfies} \quad \mathbb{E}_{F_*}[\hat\tau^*(W)] = \hat\psi_{\text{TMLE}}. \tag{3.3}$$
     *(Crucial Post-Audit Caveat 2026-12-19, Astra §2.4: Clipping raw contrasts to $[-1, 1]$ or $[-0.98, 0.98]$ **without** re-solving $s^*$ changes $\mathbb{E}_{F_*}[\hat\tau^*]$ away from $\hat\psi_{\text{TMLE}}$, and shifting the midpoint $\hat b^*(w; c)$ in Step 4 CANNOT undo a changed mean contrast! For example, on 5 rows with $\hat b \equiv 0.5$, $\hat\psi_0 = 0.4, \hat\psi_1 = 0.6$, and $\tilde\tau = [1.4, -0.1, -0.1, -0.1, -0.1]$, un-recentered `[-0.98, 0.98]` clipping yields mean CATE `0.116` and arm means `0.442 / 0.558` instead of `0.400 / 0.600`!)*
3. **Covariate-Shift-Free Pooled Midpoint Regression:** Define the **effect-residualized midpoint pseudo-outcome** on ALL $n$ context patients:
   $$Y_i^{\text{mid}} := Y_i - \left(A_i - \tfrac{1}{2}\right)\hat\tau^{*,(-k)}(W_i). \tag{3.4}$$
   Because $Y_i = b(W_i) + (A_i - \frac{1}{2})\tau(W_i) + \varepsilon_i$, its exact conditional expectation is:
   $$\mathbb{E}\big[Y_i^{\text{mid}} \mid W_i = w\big] = b(w) + \left(e(w) - \tfrac{1}{2}\right)\!\big(\tau(w) - \hat\tau^*(w)\big). \tag{3.5}$$
   Compare (3.5) with marginal reconstruction $\hat\mu_0 = \hat m - \hat e \hat\tau^*$ (whose error is $(\hat m - m) - e(\hat\tau^* - \tau) - (\hat e - e)\hat\tau^*$): **residualized midpoint regression (3.4) completely eliminates the first-order propensity error $-(\hat e - e)\tau$**, uses all $n$ samples directly from the target marginal distribution $P(W)$ (**zero counterfactual covariate shift, zero $1/e$ variance inflation**!), and allows strong prognostic learners for $\hat b(w)$ without corrupting $\hat\tau^*(w)$!
4. **Coupled Coherent Box-TMLE Calibration — and Exact 2-Lagrange-Multiplier Joint Box + Moment Projection (Clarified 2026-12-19):** Denote the target arm-midpoint mean by $\bar\psi := \frac{1}{2}(\hat\psi_{0,\text{TMLE}} + \hat\psi_{1,\text{TMLE}}) \in [0, 1]$ (with $\hat\psi_{0,\text{TMLE}}, \hat\psi_{1,\text{TMLE}} \in [0, 1]$ for bounded endpoints).
   - **Option A (2-Stage Re-Centered Contrast + Box-TMLE Midpoint):** Requires that Step 2 ALREADY satisfies $\hat\tau^*(w) \in [-1, 1]$ AND $\mathbb{E}_{F_*}[\hat\tau^*(W)] = \hat\psi_{\text{TMLE}}$ exactly (via eq. 3.3, never un-recentered clipping!). Any coherent pair $(\hat\mu_0^*, \hat\mu_1^*) \in [0, 1]^2$ with $\hat\mu_1^* - \hat\mu_0^* = \hat\tau^*$ satisfies $\frac{1}{2}|\hat\tau^*(w)| \le \hat b^*(w) \le 1 - \frac{1}{2}|\hat\tau^*(w)|$; integrating over $F_*$ shows that a monotone shift $c^*$ achieving $\mathbb{E}_{F_*}[\hat b^*(W; c^*)] = \bar\psi$ exists **if and only if**:
     $$\frac{1}{2}\mathbb{E}_{F_*}[|\hat\tau^*(W)|] \le \min(\bar\psi,\, 1 - \bar\psi). \tag{3.6a}$$
     If (3.6a) fails (e.g., rare binary outcomes with noisy sign-changing $\hat\tau^*$), damp centered heterogeneity $\hat\tau^* \leftarrow \hat\psi_{\text{TMLE}} + \gamma^*(\hat\tau^* - \hat\psi_{\text{TMLE}})$ to the unique maximal feasible $\gamma^* \in [0, 1)$ by 1D bisection (preserving both $\hat\tau^* \in [-1, 1]$ by convexity and $\mathbb{E}_{F_*}[\hat\tau^*] = \hat\psi_{\text{TMLE}}$!). Then set $\hat b^*(w; c) = \operatorname{clip}\!\big(\hat b(w) + c,\, \frac{|\hat\tau^*(w)|}{2},\, 1 - \frac{|\hat\tau^*(w)|}{2}\big)$ for bounded outcomes (or $\hat b(w) + c$ for continuous), solve the unique scalar $c^*$ by monotone bisection so $\mathbb{E}_{F_*}[\hat b^*(W; c^*)] = \bar\psi$, and output:
     $$\hat\mu_0^*(w) = \hat b^*(w; c^*) - \frac{1}{2}\hat\tau^*(w), \qquad \hat\mu_1^*(w) = \hat b^*(w; c^*) + \frac{1}{2}\hat\tau^*(w). \tag{3.6b}$$
   - **Option B (Canonical Exact 2-Lagrange-Multiplier Joint Box + Moment Projection onto $\mathcal{C}(\hat\psi_0, \hat\psi_1)$):** When raw contrasts may exceed $[-1, 1]$ or violate (3.6a) and exact simultaneous box + marginal guarantees on $F_*$ are required without a separate damping branch, project unconstrained initial coherent arms $(\tilde\mu_0, \tilde\mu_1) = (\hat b - \frac{1}{2}\tilde\tau,\; \hat b + \frac{1}{2}\tilde\tau)$ directly onto the closed convex feasible set $\mathcal{C}(\hat\psi_0, \hat\psi_1) := \{(\mu_0, \mu_1) \in [0, 1]^n \times [0, 1]^n : \mathbb{E}_{F_*}[\mu_0] = \hat\psi_{0,\text{TMLE}},\; \mathbb{E}_{F_*}[\mu_1] = \hat\psi_{1,\text{TMLE}}\}$ with $\hat\tau^* := \hat\mu_1^* - \hat\mu_0^*$. Under equal-arm $L^2(F_*)$ distance (Theorem 3.1 eq. 3.1, $w_\tau = \frac{1}{4}w_b$), the exact global projection decouples into **two independent 1D monotone Lagrange-multiplier equations** $(\lambda_0^*, \lambda_1^*)$:
     $$\hat\mu_a^*(w) = \operatorname{clip}\!\big(\tilde\mu_a(w) + \lambda_a^*,\; 0,\; 1\big), \qquad \mathbb{E}_{F_*}[\hat\mu_a^*(W)] = \hat\psi_{a,\text{TMLE}} \quad (a \in \{0, 1\}), \qquad \hat\tau^*(w) := \hat\mu_1^*(w) - \hat\mu_0^*(w), \tag{3.6c}$$
     (and generalizes via 2D concave dual maximization over $(\lambda_0, \lambda_1)$ to arbitrary weights $w_b, w_\tau > 0$; see Theorem 4.2 of [`iteration2_theory_addendum.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/iteration2_theory_addendum.md) and Test 8 of `verify_iteration2_addendum.py`!).

**Exact Simultaneous Guarantees on the Standardization Population $F_*$ (of Option A with exact eq. 3.3 OR Option B eq. 3.6c):**
- (C1) $\hat\mu_1^*(w) - \hat\mu_0^*(w) = \hat\tau^*(w)$ identically for every patient $w$.
- (C2) On the designated standardization population $F_*$: $\mathbb{E}_{F_*}[\hat\tau^*(W)] = \hat\psi_{\text{TMLE}}$ **AND** simultaneously $\mathbb{E}_{F_*}[\hat\mu_0^*(W)] = \hat\psi_{0,\text{TMLE}}$, $\mathbb{E}_{F_*}[\hat\mu_1^*(W)] = \hat\psi_{1,\text{TMLE}}$. *(Target-population distinction: on a separate finite query sample $Q$ drawn independently from $P_W$, the empirical query mean $\frac{1}{n_q}\sum_{j\in Q}\hat\tau^*(W_j)$ legitimately differs from context $\hat\psi_{\text{TMLE}}$ by $O_P(n_q^{-1/2}\operatorname{SD}(\tau))$ or covariate shift, and must NOT be conflated with population ATE in one CI!)*
- (C3) $\hat\mu_0^*(w), \hat\mu_1^*(w) \in [0, 1]$ everywhere (with $\hat\tau^*(w) \in [-1, 1]$).
- *Remaining Irreducible Finite-Sample Tradeoffs:* Only three subtle finite-sample couplings remain: (i) **severely imbalanced arm allocation** ($e \ll 1/2$), where $\operatorname{Var}(\hat\mu_0) \ll \operatorname{Var}(\hat\mu_1)$ so optimal unequal arm weights favor anchoring near $m = (1-e)\mu_0 + e\mu_1$ rather than $b = \frac{1}{2}(\mu_0+\mu_1)$; (ii) **log-loss vs. Brier/RD curvature** near extreme risks $\mu_a \in \{0, 1\}$ (where log-loss weights errors by $1/(\mu_a(1-\mu_a))$—mitigated by performing step 3 via logistic/Bernoulli likelihood with offset $\pm \frac{1}{2}\hat\tau^*$ or coupled logit-scale calibration); and (iii) **residual counterfactual calibration slope** on $\hat b(w)$ (resolvable by cross-fitted DR/isotonic calibration of $\hat b$ against $\frac{1}{2}(\Gamma_0 + \Gamma_1)$ prior to step 4).

---

## 4. High-Dimensional Unstructured Longitudinal + Low-Dimensional Manual Features

### 4.1 Why Naive Concatenation $[Z, \Phi(H)]$ with Uniform Regularization Fails

Suppose a patient has $p_Z \sim 5\text{–}30$ curated manual structured covariates $Z \in \mathbb{R}^{p_Z}$ with total signal energy $S_Z = \|\beta_Z\|_2^2$ and $p_H \sim 128\text{–}4{,}096$ longitudinal unstructured features $\Phi = \phi(H) \in \mathbb{R}^{p_H}$ (embeddings, lexical n-grams, temporal summaries) with incremental signal energy $S_H = \|\beta_H\|_2^2$.

#### Theorem 4.1 (Block-Variance Asymmetry & Uniform Regularization Collapse)
Under isotropic Gaussian priors $\beta_Z \sim \mathcal{N}(0, \frac{S_Z}{p_Z} I_{p_Z})$ and $\beta_H \sim \mathcal{N}(0, \frac{S_H}{p_H} I_{p_H})$ with noise variance $\sigma^2$, the Bayes-optimal ridge penalties are $\lambda_Z^* = \frac{p_Z \sigma^2}{S_Z}$ and $\lambda_H^* = \frac{p_H \sigma^2}{S_H}$, whose ratio is:

$$\frac{\lambda_H^*}{\lambda_Z^*} = \frac{p_H / S_H}{p_Z / S_Z}. \tag{4.1}$$

Whenever $p_H \gg p_Z$ and $S_H \lesssim S_Z$ (e.g., $p_Z = 10, S_Z = 1.0, p_H = 1{,}000, S_H = 0.25 \implies \lambda_H^* / \lambda_Z^* = 400$), any **uniform penalty** $\lambda$ on $[Z, \Phi]$ faces an impossible dilemma:
1. Small $\lambda \approx \lambda_Z^*$ lets $p_H$ noisy text dimensions overfit with variance $\approx p_H \sigma^2 / n$ and triggers empirical propensity collapse $\hat e \to \{0, 1\}$ (Theorem 1.4(3)).
2. CV-optimal scalar $\lambda \gg \lambda_Z^*$ shrinks the low-dimensional manual confounders $Z$ by factor $\frac{\lambda}{n + \lambda}$ ($20\text{–}53\%$ shrinkage in Table 7!), directly **re-injecting first-order confounding bias from known manual confounders $Z$** into ATE and CATE!

The exact same failure afflicts **standard GBDT/Random Forests** (random feature subsampling inspects $Z$ in only $p_Z/(p_Z + p_H)$ of candidate splits while greedy splitting suffers $\sqrt{2\log p_H}$ noise-selection bias) and **standard MLPs** (uniform weight decay and isotropic initialization drown $Z$ in $p_H$ noisy text activations).

---

### 4.2 Optimal Multimodal Fusion: Block-Regularized FWL Projection & Exact Joint-Block Ridge LOO-CV

#### Theorem 4.2 (Frisch–Waugh–Lovell Orthogonal Fusion & Oracle/Asymptotic "Do-No-Harm" Property — Clarified 2026-12-19)
Decompose the unstructured block into its projection onto $Z$ and its orthogonal complement $\Phi_{\perp Z} := (I - P_Z)\Phi$, where $P_Z = Z(Z^\top Z + \epsilon I)^{-1} Z^\top$ (fitted strictly inside each cross-fitting fold!), or equivalently fit **joint block-penalized ridge** on $[1, Z, \Phi]$ with separate penalties $(\lambda_Z, \lambda_H)$ (separately for propensity $e$, outcome $m/b$, and CATE $\tau$):

1. **Zero Confounder Dilution:** Regardless of how large $\lambda_H$ grows, $\hat\beta_Z$ experiences zero shrinkage contamination from $p_H$ noisy text dimensions.
2. **Oracle-Penalty & Asymptotic "Do-No-Harm" Property (NOT an Unconditional Finite-Sample Guarantee):** Under the oracle penalty $\lambda_H^* = \infty$ (and asymptotically as $n \to \infty$ with consistent validation), when text contains no incremental signal ($S_H = 0$) the multimodal estimator recovers the exact manual-$Z$-only rate (empirically $0.0047$ vs. $0.0045$ MSE at $n=2{,}000, p_H=512$, compared to **$0.2417$ ($53.7\times$ worse!)** for uniform CV ridge in Table 7). *Post-Audit Clarification (Astra §2.5):* In finite samples, feature screening and penalties $(\hat\lambda_Z, \hat\lambda_H)$ are themselves learned from data, so neither orthogonalization nor LOO-CV provides an unconditional finite-sample guarantee that validation always discards pure-noise blocks (there is always finite-sample selection variance and nonzero probability of choosing a finite $\hat\lambda_H < \infty$). Always verify multimodal pipelines against a manual-only comparator on fresh draws!
3. **Additive Gain Under Incremental Text Signal:** When $H$ contains unrecorded confounders or modifiers ($S_H > 0$), $\Phi_{\perp Z}$ captures their orthogonal incremental signal cleanly without perturbing $Z$ (Table 7: $0.1571$ vs. $0.2677$ Z-only and $0.2373$ uniform ridge).
4. **Nonlinear Cross-Modal Interactions ($Z \times H$):** Linear residualization $\Phi_{\perp Z}$ preserves cross-modal interaction signals $Z_j \cdot \Phi_{\perp Z, k}$! Two crucial caveats: (a) if $Z$ has missing entries predictable from $H$, preserve imputed $Z$ from $H$ *before* orthogonalizing, and (b) fit $P_Z$ strictly inside each cross-fitting fold so held-out residuals remain Neyman-orthogonal.

#### Lemma 4.3 (Exact Joint-Block Hat Matrix Under FWL LOO-CV — Special Case $\lambda_Z = 0$ vs. General Penalized/Correlated Blocks, Clarified 2026-12-19)
1. **Unpenalized-$Z$ FWL Special Case ($\lambda_Z = 0$, Exact):** Suppose $Z$ is **unpenalized** ($\lambda_Z = 0$, with intercept absorbed in $Z$ or centered via $H_{\text{int}} = \frac{1}{n}\mathbf{1}\mathbf{1}^\top$) and one computes $\Phi_{\perp Z} = (I - P_Z)\Phi$ and $r = (I - P_Z)y$ in-sample, then tunes $\lambda_H$ via closed-form ridge LOO-CV on $(\Phi_{\perp Z}, r)$. Because $\operatorname{rank}(\Phi_{\perp Z}) \le n - p_Z$ and $r \in \operatorname{col}(Z)^\perp$, using the naive marginal hat diagonal $h_{\Phi_\perp, ii}(\lambda) = [H_{\Phi_\perp}(\lambda)]_{ii}$ satisfies $1 - h_{\Phi_\perp, ii}(\lambda) \to (P_Z)_{ii} > 0$ as $\lambda \to 0^+$ while $r_i - \hat r_i(\lambda) = O(\lambda) \to 0$ whenever $p_H \ge n - p_Z$—causing **spurious LOO-CV collapse to $0$ at $\lambda \to 0$ and catastrophic overfitting**. Because unpenalized-$Z$ FWL is algebraically identical to the single joint minimization $\min_{\beta_Z, \beta_H} \|y - Z\beta_Z - \Phi\beta_H\|_2^2 + \lambda_H\|\beta_H\|_2^2$, its exact hat diagonal is $h_{\text{tot}, ii}(\lambda_H) = (P_Z)_{ii} + [H_{\Phi_\perp}(\lambda_H)]_{ii}$ (adding $1/n$ if centered intercept is separate), yielding the exact LOO-CV score:
   $$\mathrm{LOO}_{\text{FWL},\,\lambda_Z=0}(\lambda_H) = \frac{1}{n}\sum_{i=1}^n \left(\frac{r_i - [H_{\Phi_\perp}(\lambda_H) r]_i}{1 - (P_Z)_{ii} - [H_{\Phi_\perp}(\lambda_H)]_{ii}}\right)^2. \tag{4.2}$$
   *(Verified to $1.3 \times 10^{-15}$ against brute-force refitting at $\lambda_Z = 0$ in `verify_iteration2_addendum.py` Test 9, and in `verify_all_bounds.py` Test 7: at $n=500, p_H=512$, naive FWL-LOO collapsed MSE to `0.808` / `1.928`, whereas eq. (4.2) restored MSE to `0.0240` / `0.2557`, matching block-oracle `0.0220` / `0.2486`!)*
2. **Failure of Sequential Additive Leverage When $\lambda_Z > 0$ or Blocks Are Non-Orthogonal (Astra §2.5 Counterexample):** As soon as $Z$ is ridge-penalized ($\lambda_Z > 0$) — and especially when FWL orthogonalization is disabled for wide $p_Z$ (e.g., `p_Z > 0.45 n` in `unified_v2.py`) — a two-stage sequential fit $\hat y = [H_{\text{int}} + H_0(\lambda_Z) + H_1(\lambda_H)(I - H_0(\lambda_Z))]y$ is **no longer** equivalent to a single joint quadratic minimization, and summing individual hat diagonals $\frac{1}{n} + \operatorname{diag}(H_0) + \operatorname{diag}(H_1)$ omits both the cross term $-[H_1 H_0]_{ii}$ (when blocks are correlated) and Stage-1 perturbation under row deletion! On Astra's correlated wide-block check (`n=60, p0=28, p1=3, lam0=10, lam1=29.2401773821`), sequential additive-hat LOO gives **`4.51571`** whereas exact brute-force two-stage refit LOO gives **`4.57251`**.
3. **Exact General Formula — Joint Block-Penalized Ridge Hat Matrix (Valid for ALL $\lambda_Z \ge 0$, $\lambda_H > 0$, Any $p_Z, p_H$, and Arbitrary Block Correlations):** Solve the **joint** block-penalized ridge problem $\min_{\beta_0, \beta_Z, \beta_H} \|y - \beta_0 \mathbf{1} - Z\beta_Z - \Phi\beta_H\|_2^2 + \lambda_Z \|\beta_Z\|_2^2 + \lambda_H \|\beta_H\|_2^2$ on centered block matrix $X_c = [Z_c, \Phi_c]$ with diagonal penalty matrix $D_\lambda = \operatorname{diag}(\lambda_Z I_{p_Z}, \lambda_H I_{p_H})$ (or scaled $X_s = X_c D_\lambda^{-1/2}$ and kernel $K_{\text{tot}} = \lambda_Z^{-1} Z_c Z_c^\top + \lambda_H^{-1} \Phi_c \Phi_c^\top$). The exact joint hat matrix is:
   $$H_{\text{joint}}(D_\lambda) = \frac{1}{n}\mathbf{1}\mathbf{1}^\top + X_c\big(X_c^\top X_c + D_\lambda\big)^{-1} X_c^\top \;\; (\text{primal}) \quad = \quad \frac{1}{n}\mathbf{1}\mathbf{1}^\top + K_{\text{tot}}(I + K_{\text{tot}})^{-1} \;\; (\text{dual}), \tag{4.3}$$
   yielding the **exact closed-form LOO-CV MSE** $\frac{1}{n}\sum_{i=1}^n \big(\frac{y_i - [H_{\text{joint}} y]_i}{1 - [H_{\text{joint}}]_{ii}}\big)^2$ (dually, $\frac{1}{n}\sum_{i=1}^n \big(\frac{\alpha_i}{[(I + K_{\text{tot}})^{-1}]_{ii} - 1/n}\big)^2$ with $\alpha = (I + K_{\text{tot}})^{-1} y_c$) with **zero width cutoff** and machine-precision agreement (`<1e-12`, `2.577119` on Astra's `n=60, p0=28, p1=3` data in `verify_iteration2_addendum.py` Test 9!), recovering eq. (4.2) in the $\lambda_Z \to 0^+$ limit!

---

### 4.3 Information-Theoretic Comparison of Longitudinal Unstructured Representations

| Representation Paradigm ($H \mapsto \phi(H)$) | Effective Dim $d_{\text{eff}}$ & Axis Alignment | Strengths | Fundamental Theoretical Failure Mode |
|---|---|---|---|
| **1. Frozen Text Embeddings** (TinyOncBERT / ClinicalBERT / Qwen mean-pooled) | Medium–High ($128\text{–}4096$), **unaligned / rotated** | Zero causal-target overfitting; resolves paraphrase/negation locally | **Rotational curse** ($D_k \sim d^k/k!$ for $k$-way interactions); whole-note mean pooling dilutes single critical sentence by $1/L_{\text{chunks}}$. |
| **2. Lexical n-grams / TF-IDF + Numeric-Context + Longitudinal Trajectories** (`latest`, `slope`, `min/max`, `recency`, `cadence`, 3-state missingness) | High ($10^3\text{–}10^4$), **sparse & axis-aligned** | Preserves exact rare mentions (`"ECOG 2"`, `"Cr 2.4"`), explicit temporal trends & surveillance cadence; beats rotational curse | Synonym fragmentation; negation ambiguity (`"no liver mets"`) unless n-gram/negation-scoped; high $p$ needs strong shrinkage / SVD. |
| **3. End-to-End Task-Adapted Neural Temporal Encoders** (EventTransformer + cross-note attention) | Low–Medium ($32\text{–}128$), task-adapted | Resolves multi-visit negation, paraphrase, and nonlinear temporal dynamics jointly | At $n \in [500, 5\text{k}]$, factual causal gradients are too weak to learn effect-modifier axes; requires $K$-fold retraining for valid cross-fitting. Pretraining on *unlabeled / multi-task auxiliary factual cohorts* (without causal labels) safely aligns clinical axes! |
| **4. Structured / LLM Concept Extraction** (OCI Stage 1–2) | Very Low ($5\text{–}50$), **clinically axis-aligned** | Collapses $d_{\text{eff}}$ dramatically; breaks rotational curse (`ITE r: 0.21 → 0.87` in OCI) | High compute cost; **omitted-confounder bias floor** (Thm 1.2) + **extraction error attenuation** $(1-2\epsilon)^{2k}$ if prompt misses variables or errs. |

**Theoretically Optimal Synthesis for Phase 2:** Construct a **multi-block hierarchical feature architecture** with separate empirical-Bayes / FWL-block penalties:
- **Block 1 (Low penalty, protected):** Manual covariates $Z_i$ + missingness flags (+ explicit structured longitudinal trajectory summaries: lab/vital/PRO `latest`, `mean`, `slope`, `nadir`/`peak`, `recency`, encounter/note cadence).
- **Block 2 (Moderate sparse/L1-L2 penalty, axis-aligned):** Negation-aware clinical lexical/numeric-context features & TF-IDF/BM25 (preserving rare explicit clinical terms & numeric values without rotational mixing).
- **Block 3 (Heavy orthogonalized penalty, FWL-projected against Blocks 1–2):** Compressed dense pretrained note/temporal embeddings (e.g., max+latest+delta pooled sentence/chunk embeddings, PCA/SVD-compressed inside each fold), capturing paraphrased/contextual confounders omitted from Blocks 1–2 while mathematically incapable of diluting $Z_i$ or collapsing propensity overlap!

---

## 5. Foundation Models (Amortized In-Context Causal Inference) vs. Explicit Semiparametric Algorithms

### 5.1 Exact Bayes-Predictive Characterization of Causal PFNs

A causal foundation model (e.g., `SparseTabularCausalPFN`, `MultimodalTabularPFN`, CausalPFN) trained with strictly proper loss over simulated studies $\theta \sim \Pi(\theta)$ converges in the infinite-capacity, infinite-episode limit to the **exact $\Pi$-Bayes posterior predictive functional**:

$$f_\Pi(w; D) := \mathbb{E}_\Pi[\tau(w; \theta) \mid D, w] = \frac{\int \tau(w; \theta)\,p(D \mid \theta)\,d\Pi(\theta)}{\int p(D \mid \theta)\,d\Pi(\theta)}, \tag{5.1}$$

and coherently $\hat\mu_{a,\Pi}(w; D) = \mathbb{E}_\Pi[\mu_a(w; \theta) \mid D, w]$. Evaluated on a deployment distribution $Q$ (which may be a real oncology cohort $\theta^*$ outside $\Pi$), the exact risk decomposition of any fitted PFN $\hat f$ is:

$$\mathbb{E}_Q\big[\|\hat f(D) - \tau\|_2^2\big] = \underbrace{\mathbb{E}_Q\big[\operatorname{Var}_Q(\tau \mid D)\big]}_{\text{Irreducible } Q\text{-Bayes Risk}} + \underbrace{\mathbb{E}_Q\big[\|f_\Pi(D) - f_Q(D)\|_2^2\big]}_{\text{Prior Misspecification Bias}} + \underbrace{\mathbb{E}_Q\big[\|\hat f(D) - f_\Pi(D)\|_2^2\big]}_{\text{Amortization / Loss / Capacity Gap}}. \tag{5.2}$$

### 5.2 Theorem 5.1: The "Fixed-Pattern Prior Illusion" (ID Super-Minimax vs. OOD $O(1)$ Inconsistency)

#### Theorem 5.1 (In-Distribution Super-Minimax Illusion vs. Out-of-Distribution Non-Vanishing Bias)
Let $\Theta$ be a nonparametric class of causal laws (e.g., smooth/sparse SCMs) and let $\Pi_0$ be a synthetic training prior whose support $\operatorname{supp}(\Pi_0) = \Theta_0 \subsetneq \Theta$ concentrates on a restricted family of treatment/outcome/effect patterns (e.g., fixed effect signs, fixed treated-arm placement, fixed functional templates, or narrow covariate roles).

1. **In-Distribution Super-Efficiency Illusion:** For test studies drawn from $\theta \sim \Pi_0$, the $\Pi_0$-Bayes PFN achieves MSE $\mathbb{E}_{\Pi_0}[\|f_{\Pi_0}(D) - \tau_\theta\|_2^2] \le \mathbb{E}_{\Pi_0}[\|\tau_\theta - \bar\tau_{\Pi_0}\|_2^2] \wedge O(k_0 / n)$, strictly **beating the nonparametric minimax lower bound** $n^{-\frac{2\gamma}{2\gamma+d}}$ on $\Theta$—and even achieving zero error at $n = 0$ if $\Pi_0$ collapses to a fixed template $\theta_0$!
2. **Asymptotic Inconsistency & $O(1)$ OOD Bias Floor (Berk 1966; Kleijn & van der Vaart 2006):** Now evaluate the exact same PFN on a real study $\theta^* \in \Theta \setminus \Theta_0$. Under standard identifiability and domination conditions, as context size $n \to \infty$, the $\Pi_0$-posterior concentrates almost surely on the **KL-projection set** $\Theta^\dagger = \arg\min_{\theta \in \Theta_0} D_{\mathrm{KL}}(P_{\theta^*}(W, A, Y) \,\|\, P_\theta(W, A, Y))$. Whenever $\theta^\dagger \in \Theta^\dagger$ is unique and $\tau_{\theta^\dagger} \ne \tau_{\theta^*}$, the PFN incurs a **non-vanishing $O(1)$ asymptotic error floor**:
   $$\lim_{n \to \infty} \mathbb{E}_{\theta^*}\big[\|f_{\Pi_0}(D) - \tau_{\theta^*}\|_2^2\big] = \|\tau_{\theta^\dagger} - \tau_{\theta^*}\|_2^2 = \Omega(1) > 0. \tag{5.3}$$
3. **Finite-Sample Support-Thinness Trap (Schwartz Barrier):** Even if $\theta^* \in \operatorname{supp}(\Pi)$ has positive prior mass $\pi(\mathcal{B}_\varepsilon(\theta^*)) = e^{-M}$ (i.e., asymptotically consistent as $n \to \infty$), posterior contraction onto $\mathcal{B}_\varepsilon(\theta^*)$ requires $n \cdot D_{\mathrm{KL}} \gg M$. Whenever a simulator rarely visits a mechanism class, the PFN behaves identically to an inconsistent biased estimator at all clinically realistic cohort sizes $n \le 50{,}000$!
4. **Contrast with Explicit Semiparametric Estimators:** A cross-fitted semiparametric estimator (AIPW/TMLE + R/DR-learner with minimax-adaptive base learners) makes **no prior commitment to treatment sign, magnitude, or template**, achieving distribution-free consistency $\|\hat\tau_n - \tau_{\theta^*}\|_2 \xrightarrow{P} 0$ for **every** $\theta^* \in \Theta$ with zero $O(1)$ structural bias floor.

**Direct Empirical Confirmation in OCI's Own Audit History ([`docs/swarm/recon_summary.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/recon_summary.md), [`docs/swarm/benchmark_audit_and_protocol.md`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/docs/swarm/benchmark_audit_and_protocol.md)):**
- **Exact fixed-template memorization (`round_01.json`):** `737/877` single-binary training studies (`82.4%` in live audit) drew from one fixed template with gap $\approx -4.5$pp; when the true subgroup gap was flipped ($+4.63 \to -4.63$pp), the trained PFN still predicted the *memorized wrong sign* ($+2.61$pp confounded, $+3.09$pp randomized), and CATE calibration slopes collapsed to `0.58 / 0.30 / 0.45` on independent programs (`reports/round_01_calibration_2026-12-17.md`).
- **Support-thinness trap (`unified_v4`):** Only `8/12,000` training studies contained pure 2-way interactions outside prognostic/propensity supports, causing the PFN's learned pair gates to clamp true $B \times C$ pairs to `0.00177` (`<1%` recovery despite `>99%` information-theoretic detectability!).
- **Subtle structural prior shortcuts:** Universal treated-arm-only placement (`placement=0.0`, making $\operatorname{Var}(Y_1) > \operatorname{Var}(Y_0)$ in $90.5\%$ of continuous pure-modifier studies) and `unified_v5`'s active-only proxy attachment (giving an unsupervised covariate-only shortcut `AUROC = 0.830–0.863` with zero $T, Y$!) illustrate how *unintended* generator regularities silently enter $\Pi_0$ and fail OOD.

---

### 5.3 Where Pretraining Genuinely Helps — And the Optimal Hybrid Architecture

A rigorous mathematical perspective rejects both naive FM hype and dogmatic rejection of pretraining. Pretraining provides **strict, provable value** in exactly two well-defined regimes:

1. **Modality / Clinical Language Representation Prior ($H \mapsto \phi(H)$) — ZERO Causal-Pattern Bias:**
   Pretraining encoders on large unlabeled clinical text corpora or multi-task *factual* clinical histories across separate cohorts solves the **axis-identification / rotational barrier** (Section 2.2) by aligning clinical concepts (staging, ECOG, metastatic burden, negation, lab slopes) *without imposing any prior on the target study's treatment sign or causal mechanism $\tau(W)$*. Fitting an explicit cross-fitted semiparametric causal engine on top of these representations achieves the best of both worlds: low $d_{\text{eff}}$ + distribution-free consistency!
2. **Small-$n$ Regularization Meta-Prior + Provable DR-SuperLearner Safeguarding:**
   At very small sample sizes ($n \lesssim 500$) and low SNR ($\kappa < 1$), a strictly **symmetry-respecting** prior (exact treatment-swap equivariance $\tau(W; 1-A) = -\tau(W; A)$, substantial null mass, exact confounded-null invariance, randomized arm placement $\alpha \in [0, 1]$) can reduce variance. However, **explicit Empirical-Bayes / cross-validated shrinkage** (e.g., James–Stein / ridge-LOO / stacked R-learners) already captures most small-$n$ regularization gains *without OOD bias* (Table 8). Moreover, if a PFN candidate $f_{\text{PFN}}$ is ever blended with explicit semiparametric learners $\{g_1, \dots, g_K\}$ via a **Cross-Validated DR-Loss Super Learner** (van der Laan et al. 2007; Section 4 of `pfn_r_learner_theory_2026-12-18.md`), minimizing out-of-fold $\sum_i (\Gamma_i - \sum_k w_k \hat\tau_k^{(-v)}(W_i))^2$ over the simplex $\Delta^{K}$ satisfies the **finite-sample oracle inequality**:
   $$\mathbb{E}\big[\|\hat\tau_{\text{SL}} - \tau\|_2^2\big] \le (1 + \varepsilon)\min_{k}\mathbb{E}\big[\|\hat\tau_k - \tau\|_2^2\big] + O\!\left(\frac{\log K}{\varepsilon\, n}\right) + O\!\big(\|\hat e - e\|_4^2 \|\hat\mu - \mu\|_4^2\big). \tag{5.4}$$
   As verified numerically in Table 8, the DR-SuperLearner automatically harvests PFN prior gains if a study happens to be in-distribution while shifting $82\text{–}96\%$ weight onto the explicit semiparametric learner whenever the PFN is OOD!

---

## 6. Concrete Numerical Bounds Tables (Reproducibly Verified)

All numbers below are generated deterministically on CPU by our scripts in [`scripts/swarm/theory_scripts/`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/) and independently cross-checked against 400k–500k Monte Carlo simulations in [`verify_all_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/verify_all_bounds.py).

To reproduce all tables and run all 7 verification suites (pure `numpy + scipy`, CPU-only):
```bash
PYTHONPATH=/data1/ken/pcori_dev/onc-causal-inference-swarm-lab PYTHONSAFEPATH=1 \
  CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/thisenv/bin/python scripts/swarm/theory_scripts/verify_all_bounds.py
```

### Table 1: Overlap, Propensity Variance Inflation, and Effective Sample Size
*Source: [`compute_ate_cate_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_ate_cate_bounds.py). Propensity $e(W) = \sigma(\mu_\gamma + s Z)$, $Z \sim \mathcal{N}(0, 1)$. Notice the exponential collapse of ATE ESS vs. algebraic decay of R-learner curvature.*

| Overlap Regime | Mean $e$ | $e$ 5th–95th Pct | Outside $[0.05, 0.95]$ | $\mathrm{VIF} = \mathbb{E}[\frac{1}{e(1-e)}]$ | VIF / RCT | ATE $\mathrm{ESS}/n$ | R-Curv $\frac{\mathbb{E}[e(1-e)]}{0.25}$ |
|---|---:|---|---:|---:|---:|---:|---:|
| RCT ($s=0.0, \pi=0.50$) | 0.500 | [0.500, 0.500] | 0.0% | 4.00 | 1.00× | 100.0% | 100.0% |
| Mild obs ($s=1.0, \pi=0.50$) | 0.500 | [0.162, 0.838] | 0.3% | 5.30 | 1.32× | 75.5% | 82.6% |
| Mod obs ($s=1.5, \pi=0.50$) | 0.500 | [0.078, 0.922] | 5.0% | 8.16 | 2.04× | 49.0% | 70.7% |
| Strong obs ($s=2.0, \pi=0.50$) | 0.500 | [0.036, 0.964] | 14.1% | 16.78 | 4.19× | 23.8% | 60.6% |
| Severe obs ($s=3.0, \pi=0.50$) | 0.500 | [0.007, 0.993] | 32.6% | 182.03 | **45.51×** | **2.2%** | 45.9% |
| Imbalanced ($s=1.0, \pi=0.22$) | 0.221 | [0.041, 0.536] | 7.4% | 9.76 | 2.44× | 41.0% | 59.3% |

### Table 2: Exact Semiparametric Efficiency Bound for ATE ($\mathrm{SE}^*_{\text{PATE}} = \sqrt{V^*_{\text{PATE}}/n}$)
*Source: [`compute_ate_cate_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_ate_cate_bounds.py). Binary: prognostic $\beta = 1.0$ (Bayes AUROC $\approx 0.74$), $\rho_{\text{conf}} = 0.7$, $\mathrm{SD}(\tau) = 8$pp (5pp for rare). RMST: $H=365$d, median survival $365$d (mean $263.3$d, uncensored SD $125.6$d; $35\%$ censoring inflates conditional EIF variance $+17.9\%$ to SD $136.3$d).*

| Endpoint & Overlap Regime | Unit | $V^*_{\text{PATE}}$ | $n=500$ | $n=2{,}000$ | $n=5{,}000$ | $n=20{,}000$ | $n=50{,}000$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Binary ($\bar p_0=0.50$), RCT $s=0$ | pp | 8,208.0 | 4.05 | 2.03 | 1.28 | 0.64 | 0.41 |
| Binary ($\bar p_0=0.50$), Mild obs $s=1$ | pp | 10,375.2 | 4.56 | 2.28 | 1.44 | 0.72 | 0.46 |
| Binary ($\bar p_0=0.50$), Strong obs $s=2$ | pp | 26,726.7 | 7.31 | 3.66 | 2.31 | 1.16 | 0.73 |
| Binary ($\bar p_0=0.50$), Severe obs $s=3$ | pp | 201,546.1 | **20.08** | **10.04** | **6.35** | 3.17 | 2.01 |
| Binary ($\bar p_0=0.15$), Mild obs $s=1$ | pp | 6,100.9 | 3.49 | 1.75 | 1.10 | 0.55 | 0.35 |
| Continuous ($\sigma=1$), RCT $s=0$ | $\sigma$ | 4.0 | 0.09 | 0.04 | 0.03 | 0.01 | 0.01 |
| Continuous ($\sigma=1$), Strong obs $s=2$ | $\sigma$ | 16.8 | 0.18 | 0.09 | 0.06 | 0.03 | 0.02 |
| RMST 365d (0% cens), Mild obs $s=1$ | days | 83,737.8 | 12.94 | 6.47 | 4.09 | 2.05 | 1.29 |
| RMST 365d (35% cens), Mild obs $s=1$ | days | 98,653.4 | 14.05 | 7.02 | 4.44 | 2.22 | 1.40 |

### Table 3: Exact CATE van Trees / Bayes-Optimal Ceilings (Known $d_{\text{eff}}$-Dimensional Subspace)
*Source: [`compute_ate_cate_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_ate_cate_bounds.py). Every entry is an exact ceiling assuming even the active $d_{\text{eff}}$-dim subspace is known; unknown support lowers achievable performance further (Table 4).*

| Regime (Outcome, Overlap, $\mathrm{SD}(\tau)$, $d_{\text{eff}}$) | $n$ | SNR $\kappa$ | Oracle cPEHE | Max $R^2_{\text{CATE}}$ | Max $r$ | Max Spearman $\rho_S$ | Max AUTOC | Max Qini |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=4$pp, $d=5$ | 500 | 0.17 | 0.0370 | **14.6%** | 0.383 | 0.368 | 0.0138 | 0.0043 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=4$pp, $d=5$ | 2,000 | 0.69 | 0.0308 | **40.7%** | 0.638 | 0.620 | 0.0230 | 0.0072 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=4$pp, $d=5$ | 5,000 | 1.71 | 0.0243 | **63.2%** | 0.795 | 0.780 | 0.0287 | 0.0090 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=4$pp, $d=5$ | 20,000 | 6.86 | 0.0143 | **87.3%** | 0.934 | 0.928 | 0.0338 | 0.0105 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=5$ | 500 | 1.16 | 0.0680 | **53.7%** | 0.733 | 0.717 | 0.0662 | 0.0207 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=5$ | 2,000 | 4.65 | 0.0421 | **82.3%** | 0.907 | 0.899 | 0.0819 | 0.0256 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=15$ | 500 | 0.39 | 0.0849 | **27.9%** | 0.528 | 0.511 | 0.0477 | 0.0149 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=15$ | 2,000 | 1.55 | 0.0626 | **60.8%** | 0.780 | 0.765 | 0.0704 | 0.0220 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=15$ | 5,000 | 3.87 | 0.0453 | **79.5%** | 0.891 | 0.882 | 0.0805 | 0.0251 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=15$ | 20,000 | 15.49 | 0.0246 | **93.9%** | 0.969 | 0.966 | 0.0875 | 0.0273 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=50$ | 500 | 0.12 | 0.0947 | **10.4%** | 0.323 | 0.309 | 0.0291 | 0.0091 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=50$ | 2,000 | 0.46 | 0.0826 | **31.7%** | 0.563 | 0.545 | 0.0509 | 0.0159 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=10$pp, $d=50$ | 20,000 | 4.65 | 0.0421 | **82.3%** | 0.907 | 0.899 | 0.0819 | 0.0256 |
| Binary $\bar p_0=.50$, $s=2$, $\mathrm{SD}=10$pp, $d=15$ | 500 | 0.28 | 0.0882 | **22.1%** | 0.470 | 0.453 | 0.0425 | 0.0133 |
| Binary $\bar p_0=.50$, $s=2$, $\mathrm{SD}=10$pp, $d=15$ | 2,000 | 1.14 | 0.0684 | **53.2%** | 0.729 | 0.713 | 0.0659 | 0.0206 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=20$pp, $d=15$ | 500 | 1.76 | 0.1205 | **63.7%** | 0.798 | 0.784 | 0.1442 | 0.0450 |
| Binary $\bar p_0=.50$, $s=1$, $\mathrm{SD}=20$pp, $d=15$ | 5,000 | 17.56 | 0.0464 | **94.6%** | 0.973 | 0.970 | 0.1757 | 0.0549 |
| Cont $\sigma=1$, $s=1$, $\mathrm{SD}=0.10$, $d=15$ | 500 | 0.07 | 0.0967 | **6.4%** | 0.254 | 0.243 | 0.0229 | 0.0072 |
| Cont $\sigma=1$, $s=1$, $\mathrm{SD}=0.10$, $d=15$ | 5,000 | 0.69 | 0.0770 | **40.8%** | 0.639 | 0.621 | 0.0577 | 0.0180 |
| Cont $\sigma=1$, $s=1$, $\mathrm{SD}=0.25$, $d=15$ | 500 | 0.43 | 0.2090 | **30.1%** | 0.549 | 0.531 | 0.1239 | 0.0387 |
| Cont $\sigma=1$, $s=1$, $\mathrm{SD}=0.25$, $d=15$ | 2,000 | 1.72 | 0.1515 | **63.3%** | 0.795 | 0.781 | 0.1796 | 0.0561 |
| Cont $\sigma=1$, $s=1$, $\mathrm{SD}=0.50$, $d=15$ | 2,000 | 6.89 | 0.1780 | **87.3%** | 0.934 | 0.928 | 0.4220 | 0.1318 |

### Table 4: Unknown-Support Detection Ceilings (Binary Symmetric RCT, Exact Finite-Sample Bounds)
*Source: [`compute_ate_cate_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_ate_cate_bounds.py). Brackets the exact Bayes-optimal CATE $R^2$ when searching over $M$ orthonormal signed patterns (single modifier $M=p$ or pure pairwise interaction $M=\binom{p}{2}$).*

| Search Class | Candidates $M$ | Effect $d$ | $n$ | Achievable $R^2$ LB | Optimal $R^2$ UB | Fano Err LB |
|---|---:|---:|---:|---:|---:|---:|
| Single modifier ($p=50$) | 50 | $\pm 8$pp | 500 | 11.60% | 29.52% | 50.2% |
| Single modifier ($p=50$) | 50 | $\pm 8$pp | 2,000 | 67.62% | 89.52% | 0.0% |
| Single modifier ($p=500$) | 500 | $\pm 8$pp | 500 | 1.96% | 9.64% | 66.8% |
| Single modifier ($p=500$) | 500 | $\pm 8$pp | 2,000 | 45.04% | 68.78% | 0.0% |
| Single modifier ($p=2{,}000$) | 2,000 | $\pm 8$pp | 2,000 | 31.82% | 53.93% | 14.4% |
| Single modifier ($p=2{,}000$) | 2,000 | $\pm 8$pp | 5,000 | 90.35% | 98.54% | 0.0% |
| Pure pair ($p=500$) | 124,750 | $\pm 4$pp | 2,000 | **0.01%** | **0.37%** | 81.5% |
| Pure pair ($p=500$) | 124,750 | $\pm 4$pp | 5,000 | 0.66% | 5.08% | 62.2% |
| Pure pair ($p=500$) | 124,750 | $\pm 4$pp | 20,000 | 72.67% | 88.36% | 0.0% |
| Pure pair ($p=500$) | 124,750 | $\pm 8$pp | 2,000 | 6.61% | 18.76% | 42.9% |
| Pure pair ($p=500$) | 124,750 | $\pm 8$pp | 5,000 | 72.77% | 88.43% | 0.0% |
| Pure pair ($p=500$) | 124,750 | $\pm 12$pp | 2,000 | 63.92% | 81.89% | 0.0% |
| Pure pair ($p=2{,}000$) | 1,999,000 | $\pm 8$pp | 2,000 | 1.43% | 7.36% | 53.3% |
| Pure pair ($p=2{,}000$) | 1,999,000 | $\pm 8$pp | 5,000 | 55.49% | 73.72% | 0.0% |

### Table 5: Arm-Specific Irreducible Bayes Risk (Binary Outcomes)
*Source: [`compute_arm_calibration_and_fusion_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_arm_calibration_and_fusion_bounds.py). Exact 80-pt Gauss–Hermite quadrature for $\mu_a(W) = \sigma(a_0 + \beta U)$, $U \sim \mathcal{N}(0,1)$.*

| Prevalence $\bar p$ | Prog $\beta$ | Bayes AUROC | Const Brier | Bayes Brier $\mathcal{R}^*_{\text{Brier}}$ | Max Brier Skill | Const Log-Loss | Bayes Log-Loss $\mathcal{R}^*_{\text{LL}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.5 | 0.636 | 0.0900 | 0.0879 | 2.3% | 0.3251 | 0.3142 |
| 0.10 | 1.0 | 0.749 | 0.0900 | 0.0817 | 9.2% | 0.3251 | 0.2863 |
| 0.10 | 1.5 | 0.829 | 0.0900 | 0.0730 | 18.9% | 0.3251 | 0.2519 |
| 0.10 | 2.0 | 0.881 | 0.0900 | 0.0642 | 28.7% | 0.3251 | 0.2192 |
| 0.25 | 1.0 | 0.742 | 0.1875 | 0.1599 | 14.7% | 0.5623 | 0.4887 |
| 0.25 | 1.5 | 0.816 | 0.1875 | 0.1385 | 26.2% | 0.5623 | 0.4298 |
| 0.50 | 0.5 | 0.634 | 0.2500 | 0.2360 | 5.6% | 0.6931 | 0.6645 |
| 0.50 | 1.0 | 0.738 | 0.2500 | 0.2066 | 17.4% | 0.6931 | 0.5994 |
| 0.50 | 1.5 | 0.811 | 0.2500 | 0.1767 | 29.3% | 0.6931 | 0.5274 |
| 0.50 | 2.0 | 0.860 | 0.2500 | 0.1514 | 39.4% | 0.6931 | 0.4620 |

### Table 6: Representation-Induced Confounding Floor & The CFRNet IPM Trap (True $\tau \equiv 0$)
*Source: [`compute_arm_calibration_and_fusion_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_arm_calibration_and_fusion_bounds.py). Exact quadrature for $C \sim \mathcal{N}(0,1)$, $e(C) = \sigma(1.5 C)$, $\mu_0(C) = \mu_1(C) = \sigma(1.2 C)$. Driving IPM $\to 0$ destroys confounder retention and drives massive causal bias while keeping factual ECE at $0.00$pp.*

| Confounder $R^2$ Retained | $\Phi$ Arm Mean Gap (IPM) | Asymptotic ATE Bias (pp) | Asymptotic CATE RMSE (pp) | Arm-1 CF CITL Bias (pp) | Arm-1 Factual ECE (pp) |
|---:|---:|---:|---:|---:|---:|
| **100%** | 1.060 | **+0.00** | 0.00 | 0.00 | 0.00 |
| 95% | 1.034 | +1.72 | 1.78 | +0.86 | 0.00 |
| 80% | 0.948 | +6.60 | 6.72 | +3.30 | 0.00 |
| 50% | 0.750 | +15.00 | 15.06 | +7.50 | 0.00 |
| 20% | 0.474 | +21.77 | 21.78 | +10.88 | 0.00 |
| **0% (IPM = 0)** | **0.000** | **+25.53** | **25.53** | **+12.77** | **0.00** |

### Table 7: Multimodal Fusion Risk — Uniform Ridge vs. Block-Oracle vs. FWL-Block-CV (Lemma 4.3)
*Source: [`compute_arm_calibration_and_fusion_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_arm_calibration_and_fusion_bounds.py). Manual $p_Z = 10$ ($S_Z = 1.0$) + correlated high-dim text $\Phi \in \mathbb{R}^{p_H}$ ($\rho = 0.4$, $\sigma_\varepsilon = 1.0$).*

| $n$ | $p_H$ | Text Signal $S_H$ | $Z$-Only MSE | Uniform-CV Ridge MSE | Block-Oracle MSE | **FWL-Block-CV MSE** | $Z$ Shrinkage (Unif vs. FWL) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 500 | 128 | 0.00 | 0.0199 | 0.2672 (**13.4×**) | 0.0199 | **0.0233** | 22.7% vs. **2.0%** |
| 500 | 512 | 0.00 | 0.0220 | 0.5969 (**27.1×**) | 0.0220 | **0.0240** | 52.9% vs. **2.0%** |
| 500 | 512 | 0.25 | 0.2882 | 0.6323 | 0.2486 | **0.2557** | 45.9% vs. **2.0%** |
| 2,000 | 512 | 0.00 | 0.0045 | 0.2417 (**53.7×**) | 0.0045 | **0.0047** | 20.3% vs. **0.5%** |
| 2,000 | 512 | 0.25 | 0.2677 | 0.2373 | 0.1545 | **0.1571** | 21.2% vs. **0.5%** |
| 2,000 | 1,024 | 0.25 | 0.2638 | 0.4242 | 0.1979 | **0.1993** | 34.6% vs. **0.5%** |

### Table 8: Fixed-Pattern Foundation Model Illusion vs. Explicit Semiparametric Estimator & DR-SuperLearner
*Source: [`compute_fm_vs_semiparametric_bounds.py`](file:///data1/ken/pcori_dev/onc-causal-inference-swarm-lab/scripts/swarm/theory_scripts/compute_fm_vs_semiparametric_bounds.py). $d_{\text{eff}} = 10$, binary observational $\sigma_{\text{eff}} = 1.15$, true $\|\theta^*\|_2 = 12.0$pp ($0$pp in Null). All entries are CATE PEHE in percentage points (lower is better).*

| Test World | $n$ | Narrow-Prior PFN ($\Pi_0$) | Thin-Supp PFN ($\Pi_{\text{thin}}$) | Broad-Prior PFN ($\Pi_{\text{broad}}$) | Explicit JS R-Learner | Unreg MLE | **DR-SuperLearner ($w_{\text{exp}}$)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: In-Dist** ($\theta^* \sim \Pi_0$) | 500 | **1.47** | 1.48 | 9.70 | 11.14 | 16.26 | **6.42** (32%) |
| **A: In-Dist** ($\theta^* \sim \Pi_0$) | 2,000 | **1.39** | 1.42 | 6.75 | 7.17 | 8.13 | **3.83** (28%) |
| **A: In-Dist** ($\theta^* \sim \Pi_0$) | 20,000 | **0.91** | 1.14 | 2.52 | 2.54 | 2.57 | **1.48** (26%) |
| **B: OOD Flipped Sign** ($-\theta_0$) | 500 | **23.02** | 23.02 | 9.66 | 11.10 | 16.26 | **13.10** (82%) |
| **B: OOD Flipped Sign** ($-\theta_0$) | 5,000 | **16.85** | 16.86 | 4.73 | 4.87 | 5.14 | **5.47** (92%) |
| **B: OOD Flipped Sign** ($-\theta_0$) | 50,000 | **4.61** | 4.67 | 1.61 | **1.62** | 1.63 | **1.76** (88%) |
| **C: OOD Confounded Null** ($\theta^* = 0$) | 500 | **11.51** | 11.52 | 5.73 | **5.82** | 16.26 | **7.76** (63%) |
| **C: OOD Confounded Null** ($\theta^* = 0$) | 5,000 | **8.45** | 8.46 | 4.34 | **1.84** | 5.14 | **3.10** (82%) |
| **C: OOD Confounded Null** ($\theta^* = 0$) | 50,000 | **2.36** | 2.48 | 1.60 | **0.58** | 1.63 | **0.95** (81%) |
| **D: OOD Novel Subspace** ($\perp \Theta_0$) | 500 | **16.63** | 16.54 | 9.66 | 11.12 | 16.26 | **12.56** (66%) |
| **D: OOD Novel Subspace** ($\perp \Theta_0$) | 5,000 | **14.67** | 13.75 | 4.73 | **4.87** | 5.14 | **5.54** (89%) |
| **D: OOD Novel Subspace** ($\perp \Theta_0$) | 50,000 | **12.23** *(floor $12.0$!)* | 6.32 | 1.61 | **1.62** | 1.63 | **1.84** (96%) |

*Takeaway from Table 8:* World A illustrates the **Fixed-Pattern Prior Illusion** (`1.47`pp vs `11.14`pp at $n=500$). The instant deployment violates the narrow prior (Worlds B, C, D), the narrow PFN suffers massive errors—and in World D **never converges below $12.0$pp even at $n = 50{,}000$ or $n \to \infty$** (7.5× worse than the Explicit R-learner's `1.62`pp!). Meanwhile, the Explicit Empirical-Bayes R-learner is consistent across all four worlds, and the Cross-Validated DR-SuperLearner automatically adapts ($26\text{–}32\%$ explicit weight ID; $81\text{–}96\%$ explicit weight OOD).

---

## 7. Actionable Architectural Blueprint for Phase 2 Hill-Climbing

To approach the exact theoretical bounds of Sections 1–6 across all three targets **without cheating, hardcoding DGP patterns, or overfitting to any simulator**, an optimal Phase 2 pipeline MUST implement the following 7 architectural components and pass all 6 mandatory theoretical gates:

### 7.1 Required Pipeline Architecture (`FactualStudy` $\to$ Coherent $(\hat\psi, \hat\tau, \hat\mu_0, \hat\mu_1)$)

1. **Strict Pre-Index Longitudinal & Feature-Interface Hygiene:**
   - Enforce `day_from_index <= 0` strictly across all modalities (`notes`, `labs`, `vitals`, `encounters`, `pros`).
   - Extract rich **explicit temporal summaries** per structured longitudinal stream (`latest`, `mean`, `std`, `min/max`, `asinh` annualized OLS `slope`, `latest - first` delta, `recency`, observation counts/cadence, 3-state EHR missingness flags) so trajectory confounders/modifiers are axis-aligned from step 0.
   - Preserve explicit block metadata separating Block 1 (manual structured $Z$ + longitudinal trajectory summaries), Block 2 (negation-aware clinical lexical/numeric-context features & TF-IDF/SVD fitted strictly inside each cross-fitting fold), and Block 3 (compressed dense note/temporal embeddings, fold-locally projected).

2. **Fold-Local Multimodal Fusion with Differential Shrinkage & Exact Joint Block-Ridge LOO:**
   - **Never** concatenate $[Z, \Phi(H)]$ under uniform regularization (Theorem 4.1).
   - Inside every cross-fitting fold, tune separate block penalties $(\lambda_Z, \lambda_{\text{traj}}, \lambda_{\text{lex}}, \lambda_{\text{emb}})$ using the **exact joint block-penalized ridge hat matrix (Lemma 4.3, eq. 4.3)** (or eq. 4.2 strictly when $\lambda_Z = 0$ with exact FWL projection) or nested outer-fold-isolated CV—strongly favoring the oracle "do-no-harm" property when text is noisy (to be verified empirically against a manual-only baseline on fresh draws!) while capturing orthogonal text confounders/modifiers when present.
   - For tree/GBDT learners on $[Z, \Phi(H)]$, either pass low-dimensional fold-fitted text summaries (out-of-fold nuisance projections + top SVD/lexical components) alongside $Z$ or enforce explicit feature-block column sampling so $p_H$ never starves $Z$.

3. **Decoupled, Strictly $K$-Fold Cross-Fitted Nuisance Ensembles:**
   - Fit **separate** cross-fitted ensembles for propensity $\hat e^{(-k)}(W)$ and outcome nuisances $(\hat m^{(-k)}(W), \hat\mu_0^{(-k)}(W), \hat\mu_1^{(-k)}(W))$—never sharing a constrained bottleneck that forces propensity vs. prognosis competition, and **never** performing feature screening, SVD, TF-IDF fitting, or gating outside the cross-fitting fold (prevents LOO/Donsker leakage).
   - For propensity $\hat e$, apply **calibrated probability calibration** (Platt/isotonic on out-of-fold logits), strong text-block shrinkage (preventing instrument-induced propensity collapse, Theorem 1.4), and principled overlap stabilization (soft clipping / flagging `outside_overlap` outside $[\eta, 1-\eta]$).
   - For RMST, fit cross-fitted conditional event-survival $\hat S_a^{(-k)}(u \mid W)$ and censoring-survival $\hat G_a^{(-k)}(u \mid W)$ models to construct doubly robust Robins–Rotnitzky pseudo-outcomes (eq. 2.3) instead of naive Cox imputation.

4. **Orthogonal Multi-Expert CATE Stage with Explicit Null Anchor & Adaptive Interaction Discovery:**
   - Fit a diverse library of cross-fitted orthogonal CATE experts targeting $\tau(W)$ directly (stripping out baseline prognosis $\mu_0(W)$):
     - **Expert A:** Block-regularized linear/spline **R-learner** (exact FWL-Block-CV shrinkage, optimal for smooth/dense moderate-dim linear/additive CATE).
     - **Expert B:** Sparse / screen-and-shrink **two-way interaction & quantile-stump R-learner** (fold-local honest residualized depth-1/depth-2 stumps + symmetric Bayesian/soft-thresholded pairwise interaction screening, capturing thresholds and pure $B \times C$ pairs without clamping them to $0$ or overfitting nulls).
     - **Expert C:** Nonlinear **GBDT / Honest Forest R-learner & DR-learner** (with heavy regularization & minimum-leaf constraints calibrated to binary SNR, capturing smooth/nonlinear multi-way CATE).
     - **Expert D:** Explicit **constant-effect ($\delta \equiv 0$) anchor** (prevents inventing spurious heterogeneity when SNR $\kappa \ll 1$ or true CATE is homogeneous!).
   - Combine experts via **out-of-fold cross-validated R-loss / DR-loss Super Learner stacking** (convex simplex weights, eq. 5.4). Prefer R-loss stacking when overlap is weak (avoids $1/(\hat e(1-\hat e))$ variance blow-up) and DR-loss validation when overlap is well-behaved.

5. **Semiparametrically Efficient ATE Anchoring + Residualized-Midpoint Coherent Arm Reconstruction + Counterfactual Calibration (Theorem 3.2):**
   - Compute cross-fitted **TMLE** (with AIPW diagnostic check) for $(\hat\psi_{0,\text{TMLE}}, \hat\psi_{1,\text{TMLE}}, \hat\psi_{\text{TMLE}})$ and Wald SE via empirical EIF variance $\frac{1}{n}\widehat{\operatorname{Var}}(\varphi_{\text{ATE}})$ (targeting $100\%$ EIF efficiency and nominal $95\%$ CI coverage).
   - Center the stacked CATE onto the efficient ATE: $\hat\tau^*(w) = \hat\psi_{\text{TMLE}} + (\tilde\tau(w) - \mathbb{E}_{F_*}[\tilde\tau(W)])$.
   - Fit the **covariate-shift-free pooled midpoint** $\hat b(w)$ on ALL $n$ context patients using residualized targets $Y_i^{\text{mid}} = Y_i - (A_i - \frac{1}{2})\hat\tau^{*,(-k)}(W_i)$ (eq. 3.4) with strong prognostic learners (light regularization on prognostic features) + cross-fitted DR counterfactual calibration against $\frac{1}{2}(\Gamma_0 + \Gamma_1)$.
   - Apply **exact 2-Lagrange-multiplier joint box+moment projection (eq. 3.6c)** onto $\mathcal{C}(\hat\psi_0, \hat\psi_1)$ (or Option A eq. 3.6a–b strictly *after* exact 1D re-centering contrast bisection eq. 3.3, never un-recentered contrast clipping!) to output $(\hat\mu_0^*, \hat\mu_1^*, \hat\tau^*, \hat\psi_{\text{TMLE}})$ guaranteeing exact coherence $\hat\mu_1^* - \hat\mu_0^* = \hat\tau^*$, $\hat\mu_a^* \in [0, 1]$, and exact marginal moments $\mathbb{E}_{F_*}[\hat\tau^*] = \hat\psi_{\text{TMLE}}$, $\mathbb{E}_{F_*}[\hat\mu_a^*] = \hat\psi_{a,\text{TMLE}}$ on the designated standardization population $F_*$!

### 7.2 Mandatory Theoretical Verification Gates for Every Phase 2 Hill-Climb Iteration

Every candidate architecture must be scored against **oracle optimality ratios** (not raw unnormalized numbers) and pass 6 non-negotiable falsification gates (coordinated with `@bench-auditor`'s `swarm_bench_v1` protocol):

1. **Confounded Exact-Null Sign-Reversal Gate:** Under $\tau(W) \equiv 0$ with reversed assignment policies ($e(C)$ vs. $1-e(C)$), require $|\text{ATE bias}| \le 2\,\mathrm{SE}^*_{\text{ATE}}$ and near-zero false-heterogeneity SD (`false_het_sd`). *Eliminates hidden confounding leaks and post-hoc head distortions.*
2. **Prognostic-Pair Falsification Gate:** Include strong prognostic pairs $B \times C$ in $\mu_0 = \mu_1$ with $\tau \equiv 0$ and observational assignment; require no spurious modifier detection.
3. **Exact Equivariance & Invariance Gates:** Verify (i) **treatment-label swap equivariance** ($\hat\tau(1-A) = -\hat\tau(A)$, $\hat\mu_0(1-A) = \hat\mu_1(A)$ — can be enforced exactly by symmetrization!), (ii) **continuous affine equivariance**, (iii) **column-permutation & binary-coding invariance**, and (iv) **query-batch independence**.
4. **Flat-vs-Personalized Decomposition Gate:** On recoverable heterogeneous regimes ($\kappa \ge 1$), verify strictly positive personalization MSE gain over the model's own constant-mean prediction $\bar{\hat\tau}$ (catching the `98.6%` flat-retention trap!).
5. **Multimodal "Do-No-Harm" Gate:** Verify that appending $p_H \ge 500$ pure-noise text/embedding columns to manual covariates $Z$ degrades ATE RMSE, CATE PEHE, and arm Brier by $< 10\%$ (catching uniform-regularization collapse!).
6. **Three-Target Oracle Efficiency Scorecard:** Report simultaneously:
   - **ATE:** $\text{ATE RMSE} / \mathrm{SE}^*_{\text{ATE}}$ (target $\to 1.0$), signed bias, and $95\%$ CI empirical coverage ($[92\%, 98\%]$).
   - **CATE:** $\text{cPEHE} / \mathrm{PEHE}^*_{\text{centered}}$, achieved $R^2_{\text{CATE}} / R^{2,*}_{\text{CATE}}$, $\mathrm{AUTOC}/\mathrm{AUTOC}_{\text{oracle}}$, $\mathrm{Qini}/\mathrm{Qini}_{\text{oracle}}$, CATE calibration slope ($\approx 1.0$), and null `false_het_sd`.
   - **Counterfactual Arms ($\mu_0, \mu_1$):** Excess Brier $(\mathcal{R}_{\text{Brier}} - \mathcal{R}^*_{\text{Brier}})$, excess log-loss $(\mathcal{R}_{\text{LL}} - \mathcal{R}^*_{\text{LL}})$, counterfactual per-arm L1 ECE, CITL, logistic calibration slope ($\approx 1.0$), AUROC/$R^2$, and exact coherence violations ($\max|\hat\mu_1 - \hat\mu_0 - \hat\tau| = 0$, $|\overline{\hat\tau} - \hat\psi| = 0$).
