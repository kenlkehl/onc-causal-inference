# Round 8 synthetic study design

25 December 2026 UTC

The experiment asks when a record of care improves causal inference. A count of services, their timing, the linkage between two codes and the completeness of the record can give very different information. We vary these features and include a case where claims add nothing. Clinical details illustrate statistical mechanisms. The coefficients and endpoints are invented and have no intended clinical interpretation outside the experiment.

The [generator](../../../benchmarks/swarm_bench_v1/adversarial_healthcare_r8_dgps.py) specifies twelve distributions. Each has eight independent replicates numbered 0 through 7. Each replicate has 1,024 context patients and 256 independent query patients. Sizes and all reference quantities are fixed by design. No law, draw, patient, assignment or outcome is screened on the basis of realized study statistics.

## What is being estimated

Write $X$ for the entire available baseline including missing entries, incomplete feeds and timing. Treatment $A$ is assigned once at baseline. The potential response $Y^a$ is binary, an unbounded continuous score, or time free of an event up to a fixed horizon. A positive difference means a larger response under assignment to arm 1. The targets for every method are

$$
 e(X)=P(A=1\mid X),\qquad
 \mu_a(X)=E[Y^a\mid X],\qquad
 \tau(X)=\mu_1(X)-\mu_0(X),\qquad
 \theta=E[\tau(X)].
$$

The population average $\theta$ uses the exact distribution of the context population. The query average in each draw is $n_q^{-1}\sum_i\tau(X_i^q)$. Only the renal family changes the recording process across splits. It preserves the distribution of every causal summary, so its target population average is the same in either split.

### Why the observed baseline suffices

Each family specifies a finite vector $S=s(X)$ of observable clinical measurements and summaries. In each split the sampler draws $S$ with probability $p_s$ and expands it to a full chart from $K_{\rm split}(X\mid S)$. These chart distributions put probability one on the specified summary. The generator recomputes every summary from the final factual fields and checks equality *before* generating treatment or outcomes. The tabulation in this document includes all clinically relevant coarsening and missingness.

The sampler then uses independent random numbers for assignment, response and ascertainment conditional on $S$ and, where appropriate, $A$. Equivalently one can use the same response innovations under both assignments, independent of the assignment innovation. Thus $A\perp(Y^0,Y^1)\mid X$, consistency holds and every conditional mean and variance is a function of the recorded baseline. The exact nulls can be coupled to have identical potential responses for each patient. In the metabolic family a latent mixture is integrated analytically. No extra details of a chart disclose residual information about that latent variable. Elsewhere the response rules act directly on recorded information. For example, when a service is unobserved its presence outside the feed is never used as an adjustment variable.

These assumptions specify a simulation of clinical decisions made from available records. They do not imply that real-world missingness or confounding has been addressed by the same summaries. Omitting a part of the recorded history in an estimator leaves the targets unchanged.

## Reference calculations

All expectations below are finite sums $\sum_s p_s f(s)$. The population is computed without generating a sample. Write $v_a=\operatorname{Var}(Y^a\mid X)$. For a binary probability $p_a$, $\mu_a=p_a$ and $v_a=p_a(1-p_a)$. A score with specified mean and SD $s_a$ is generated as $\mu_a+s_a\sqrt{5/7}\,T_7$, with a standard Student variate of seven degrees of freedom. Its conditional variance is $s_a^2$. The survival calculation below gives $v_a$ for the restricted time before censoring. These are the query variance fields.

The fixed outcome scale is the marginal SD under independent fair assignment. With $m_*=\tfrac12 E[\mu_0+\mu_1]$, its square is

$$
 \tfrac12\sum_{a=0}^1 E[v_a+(\mu_a-m_*)^2].
$$

The population SD of the conditional effect is $\sqrt{E[(\tau-\theta)^2]}$. The unadjusted bias reported is the oracle full-response contrast
$E[e\mu_1]/E[e]-E[(1-e)\mu_0]/E[1-e]-\theta$.
For survival it isolates allocation bias, excluding additional bias from using incomplete event times.

### Survival, ascertainment and precision

The event is defined by detection at scheduled assessments $t=(42,126,252)$ days. The restricted horizon is $H=364$. A person with no detected event receives restricted response $H$. In a fixed arm, write $h_j$ for the discrete hazard, $S_{j-1}=\prod_{k<j}(1-h_k)$ and $S_3$ for survival through the third assessment. The response masses at the three assessments are $S_{j-1}h_j$, with remaining mass $S_3$ at $H$. Hence

$$
 \mu_a=\sum_j t_j S_{j-1}h_j+HS_3,\qquad
 v_a=\sum_j t_j^2 S_{j-1}h_j+H^2 S_3-\mu_a^2.
$$

Loss to follow-up takes place at day 84 or 196. Let $u_2,u_3$ be successive conditional probabilities of staying in follow-up. The distribution of the observation limit $C$ on $(84,196,364)$ is
$(1-u_2,\ u_2(1-u_3),\ u_2u_3)$.
Then $G_j=P(C\ge t_j\mid X,A)=(1,u_2,u_2u_3)_j$. The observation limit and event process are conditionally independent. The factual response and its time alias equal $T_{\rm obs}=\min(T,C,H)$, with $T>H$ for no event. Both event aliases are one only for an observed event. Both horizon aliases equal $H$. The reported censor rate counts losses before $H$ without an observed event. Completion at $H$ is administrative truncation.

For ordinary outcomes the efficient arm residual is $D_a=Y-\mu_a$ in arm $a$, with variance $R_a=v_a$. For survival define $M_{j+1}$ as the conditional mean restricted response given survival through assessment $j$, computed backwards from $M_4=H$ by
$M_j=h_jt_j+(1-h_j)M_{j+1}$.
Let $N_j$ mark an observed event at $t_j$ and $B_j=1[T_{\rm obs}\ge t_j]$. For positive $G_j$ the corresponding residual and variance are

$$
 D_a=\sum_j (t_j-M_{j+1})(N_j-h_jB_j)/G_j,\qquad
 R_a=\sum_j S_{j-1}h_j(1-h_j)(t_j-M_{j+1})^2/G_j .
$$

Indeed $\partial\mu_a/\partial h_j=S_{j-1}(t_j-M_{j+1})$ and the at-risk probability is $S_{j-1}G_j$. Multiplying the hazard influence function by this derivative gives each displayed term. The increments are conditionally mean zero and mutually orthogonal. Setting all $G_j=1$ recovers $v_a$.

In the nonparametric observed-data model, precision uses context observations only, with no credit for additional unlabeled covariates or a known design. The influence function is $\tau-\theta+AD_1/e-(1-A)D_0/(1-e)$. The population variance and standard error at context size $n$ are

$$
 V=\operatorname{Var}(\tau)+E[R_1/e+R_0/(1-e)],\qquad {\rm SE}=\sqrt{V/n}.
$$

With $w=e(1-e)$, the assignment overlap diagnostic is $\kappa=4/E[1/w]$, and the reported effective sample size is $n\kappa$. This compares the allocation term to balanced randomization with unit residual variance. It is zero with a missing arm and can be positive despite failure of follow-up. In the two partially identified cases no finite point-estimation efficiency bound exists. Both efficiency fields use positive infinity, and the score signal is undefined ($\mathtt{None}$). The simulator's chosen completion of each law remains available as truth.

### One-direction oracle signal

Take $b=E[w\tau]/E[w]$, $d=\tau-b$, $m=e\mu_1+(1-e)\mu_0$ and $Y^\dagger=\mu_A+D_A$. For uncensored responses $Y^\dagger=Y$. The centered Robinson score in the single oracle direction $d$ is

$$
 U=d(A-e)\{Y^\dagger-m-(A-e)b\}=d(A-e)D_A+d^2(A-e)^2.
$$

Centering removes the weighted constant treatment effect. The two terms are uncorrelated. Conditioning on $X,A$ and then averaging the Bernoulli allocation gives

$$
 L=E[U]=E[wd^2],\qquad
 \operatorname{Var}(U)=E[wd^2\{(1-e)R_1+eR_0\}]
  +E[w\{e^3+(1-e)^3\}d^4]-L^2 .
$$

The reference signal is $z=\sqrt n L/\sqrt{\operatorname{Var}(U)}$ with zero by convention on exact nulls. This uses the variance under the specified alternative, including random assignment and heterogeneity across patients. The direction, nuisance quantities and censoring law are oracle inputs. The number does not guarantee test power or recovery by a learner.

## Clinical distributions

The following sections use the law IDs without their shared `r8_` prefix. Brackets denote indicators, ${\cal B}(m,p)$ a binomial count, and ${\cal T}(a,b)$ a signed clinical reading taking values $-1,0,1$ with probabilities $a,1-a-b,b$. Each conditional draw uses fresh randomness. In the multimodal families $O$ indicates age at least 70. Manual column positions in the code and this document are zero-based.

### Pulmonary recurrence

**winter_window** is a binary null with limited overlap. **winter_policy** has a true treatment gap. Consider a cohort at risk of readmission after respiratory instability. Count recorded exacerbations with ICD-10-CM J44.1 over days $-449$ to 0 as $K$. The number of these on days $-89$ to 0 is $R$. The available dyspnea score $D$ is low for mMRC 0 or 1, high for 2 through 4, and zero on the signed scale when unavailable. Put $B=[D=1]$, $M=[D=0]$, $J=[R\ge2]$.

$$
 \begin{aligned}
 P(O=1)&=.43,& D&\sim{\cal T}(.42-.12O,.36+.12O),\\
 K&\sim{\cal B}(4,.27+.18B+.06O),&
 R\mid K&\sim{\cal B}(K,.48+.10B).
 \end{aligned}
$$

For $J=0$, $e=.78-.18O-.19B-.08M-.065K-.08R$. For $J=1$, $e=.022$ in winter_window and zero in winter_policy. Recency can change eligibility even with the same total and the same codes. For both laws

$$
 p_0=.095+.09O+.12B+.04M+.048K+.085R+.06J.
$$

In winter_window $p_1=p_0$. The chosen completion of winter_policy has $p_1=p_0-.14+.095[D=-1]+.16J-.04O+.025M$.

### Cardiac home services

**home_register** is a survival null with sparse late follow-up. **home_transfer** loses all late follow-up in the treated arm for some patients. The endpoint is time to detection of clinical worsening. $N=-1$ denotes absent or resolved leg edema on the cardiology report, $N=1$ current edema, and $N=0$ no report. $K$ counts services with CPT 99348, 99349 or 99350 on days $-119$ to 0. Write $B=[N=1]$, $M=[N=0]$, $J=[O=1,K\ge2]$.

$$
 P(O=1)=.55,\quad N\sim{\cal T}(.46-.12O,.33+.12O),\quad
 K\sim{\cal B}(3,.31+.22O+.11B),\quad e=.16+.12O+.10K+.21B+.08M.
$$

Control hazards are

$$
 \begin{aligned}
 h_1&=.035+.11O+.04K+.08B+.03M,\\
 h_2&=.09+.08O+.05K+.15B+.05M,\\
 h_3&=.095+.15O+.04K+.10B+.04M.
 \end{aligned}
$$

Treatment leaves these unchanged in home_register. In home_transfer the treated hazards are
$(.86h_1,\ h_2+.05-.07K+.06B,\ h_3+.09-.17O-.07B)$.
For assignment $a$, $u_2=.90-.06O-.09B-.07a-.03K$ and $u_3=.86-.12a+.04[K=0]$. For $aJ=1$ replace $u_2$ with .065 in home_register and zero in home_transfer. In the supported study the smallest final observation probability is .0481. Sparse late observations can make it difficult to distinguish this from a complete loss of support.

### Daily function

**daily_function** is a continuous null. Ability to run errands in the occupational therapy report gives $N=-1$ for independence, $1$ for assistance and 0 for no report. A hemoglobin fall of at least 1 g/dL gives $Z=1$, a rise of at least 1 gives $-1$, and smaller changes or fewer than two readings give zero. The claims feed is incidental. Conditional on the relevant baseline, encounter details have no incremental value for assignment or prognosis.

$$
 \begin{aligned}
 P(O=1)&=.47,\quad N\sim{\cal T}(.43-.12O,.33+.12O),\quad
 Z\sim{\cal T}(.32-.06N,.30+.10N),\\
 e&=.46+.19N+.14Z+.08O-.035NZ,\\
 \mu_a&=42-4O-5N-4.2Z-2.1NZ,\qquad s_a=5.2+.9[N=0]+.5O .
 \end{aligned}
$$

### Order of knee care

**knee_course** and **knee_margin** use the same exercise and joint-injection history with different degrees of effect modification. $B$ indicates BMI at least 30. $V$ is the sign of change in the 0–10 knee pain report from first to last reading, zero with insufficient readings. With both procedures present, $Q=1$ if the most recent CPT 20610 is later than the latest 97110 and $-1$ if the reverse. $Q=0$ with insufficient information or equal latest service days.

$$
 \begin{aligned}
 P(B=1)&=.46,\quad V\sim{\cal T}(.38-.11B,.36+.11B),\quad Q\sim{\cal T}(.39,.39),\\
 e&=.47+.13Q+.08V+.105B-.105QV,\\
 \mu_0&=47-4B-4.5V-5Q-1.8QV,\\
 \tau&=.65+c\{Q(1-.55B)+.48V+.45QV\},\\
 s_a&=4.4+.6B+.9[V=0]+.35Q+.65a[V=1].
 \end{aligned}
$$

Here $c=6.2$ for knee_course and .55 for knee_margin. For both signs of $Q$, one or two injections and one through five exercise visits are sampled with the same frequency laws. Dates are sampled without replacement and the latest date is assigned to the chosen class. Clinical content is generated symmetrically under a change of sign. An unordered bag of codes and the other baseline measurements cannot distinguish the two signs.

### Cumulative metabolic evidence

**sugar_chart** is a binary outcome with an unobserved metabolic state $W$. The recorded evidence includes $K$ office glucose checks (CPT 82962), of which $J$ also record E11.65. A recorded HbA1c of at least 8% gives $G=1$, a lower result gives $-1$, and no result gives 0. $N$ uses the same signed convention for endorsed, denied or unrecorded excessive thirst in an endocrinology report.

Take $P(O=1)=.45$ and $\pi=P(W=1\mid O)=.29+.26O$. Conditional on $W=w$, let

$$
 \begin{aligned}
 K&\sim{\cal B}(4,.29+.35w),\quad J\mid K\sim{\cal B}(K,.19+.47w),\\
 l&=.84-.32w,\quad g=.14+.64w,\quad G\sim{\cal T}(l(1-g),lg),\\
 r&=.57+.25w,\quad n=.23+.47w,\quad N\sim{\cal T}(r(1-n),rn).
 \end{aligned}
$$

Let $L_w=P(K\mid w)P(J\mid K,w)P(G\mid w)P(N\mid w)$. At fixed age the observed mass is $(1-\pi)L_0+\pi L_1$. The posterior
$P=\pi L_1/\{(1-\pi)L_0+\pi L_1\}$
conditions on the full chart because the remaining rendering factor is common to both states. Every retained evidence pattern admits both states. An absent lab result multiplies the prior odds of $W=1$ by $.48/.16=3$. An absent symptom report multiplies them by $.18/.43$. The risk model conditional on $W$ is affine, with $W$ replaced by $P$ upon averaging. Assignment uses the observed evidence alone.

$$
 e=.15+.44P+.12O+.13[K\ge3]-.06[G=0],\qquad
 p_0=.29+.41P+.07O,\qquad p_1=.61-.33P+.03O.
$$

The conditional binary variance uses the marginal Bernoulli probability after integration. It includes the between-state part of the variance. This law has appreciable effect modification with a population mean effect close to zero.

### Encounter frequency and a change of billing network

**clinic_link** is a continuous renal clinic outcome. $M$ is the signed systolic blood pressure reading, positive at or above 140 mmHg, negative below and zero if missing. $K$ counts all indexed encounters. $L$ counts those for which the supplied information became available more than seven days after service. The absence of an availability date means immediate availability. Put $D=(K-4.5)/3$ and $J=[2L>K]$.

$$
 \begin{aligned}
 P(O=1)&=.42,\quad M\sim{\cal T}(.48-.13O,.31+.13O),\\
 K&\sim{\cal B}(10,.26+.23O+.08[M=1]),\quad
 L\mid K\sim{\cal B}(K,.18+.18O),\\
 e&=.49+.17D+.08M-.16J+.045O,\\
 \mu_0&=18+2.3D+2.5M+3.4J+1.2O,\\
 \tau&=.6+4.9D-3.3J+2.4DM,\qquad
 s_a=2.9+.65[M=0]+.35[K\ge7]+.25a .
 \end{aligned}
$$

In the context network the capture probability for each code system is .89 for patients with at least four visits and .16 for others. In queries those probabilities reverse. The same factor multiplies background chart capture probabilities. The register of services and its delivery times are retained independently of the billing details. The separate blood pressure reading uses the same law in both settings. Every needed summary has identical probability across splits, and each ancillary capture pattern with positive probability in queries also has positive probability in context. Therefore the same conditional response function transports. Treating the number of recorded codes, notes or lab values as a proxy for visit intensity can give a different relationship in queries.

### Within-visit pairing

**balance_training** is a survival study of detection of a fall. $F$ encodes reported fear of falling on a 0–10 scale, positive at 6 or above, negative below and zero when missing. For each service subtract the indicator for M62.81 from the indicator for R26.81 and multiply that difference by the indicator for 97112 minus the indicator for 97110. $J$ is the sign of the sum over services. Missing or empty code systems contribute zero.

Each complete pair of therapy encounters has one of each diagnosis and one of each procedure. Pairing unsteadiness with neuromuscular reeducation gives positive concordance. Exchanging procedures gives negative concordance. There may be multiple pairs including a minority in the opposite direction. Zero corresponds to balance or insufficient evidence. Reassigning procedures across visits can preserve all code totals while reversing the signal.

$$
 \begin{aligned}
 P(O=1)&=.61,\quad F\sim{\cal T}(.44-.13O,.32+.13O),\quad J\sim{\cal T}(.39,.39),\\
 e&=.43+.14J+.13F+.11O-.075FJ,\qquad c=(1-2a)(.74J+.26F),\\
 h_1&=.31+.05O+.03F+.235c+.02a,\\
 h_2&=.32+.04O+.04F+.21c-.03a,\\
 h_3&=.20+.07O+.025F-.10c,\\
 u_2&=.86-.11O-.06a+.04F,\qquad u_3=.78+.08J-.03F+.05a .
 \end{aligned}
$$

The contribution of concordance to the hazard changes direction at the last assessment. Positive retention throughout allows identification.

### Tabular controls

**primary_events** has an exact binary null. **primary_score** has a heterogeneous continuous effect. Four of 216 columns are sufficient. Age $B$ in column 9 has mass $(24-|B-63|)/576$ on the integers 40 through 86. Smoking status $S$ is in column 72 and the urgent visit count $K$ in column 119. Column 193 is serum albumin, encoded as $Z=1$ below 3.5 g/dL, $-1$ at or above and zero when missing. Define $t=(B-63)/23$, $u=K/2-1$.

$$
 \begin{aligned}
 P(S=1\mid B)&=.35-.005(B-45),\quad
 K\sim{\cal B}(5,.15+.20S+.003(B-40)),\\
 l&=.88-.08[K=0],\quad p=.14+.20S+.04K,\quad Z\sim{\cal T}(l(1-p),lp),\\
 e&=.44+.09t+.18S+.14u+.09Z-.12S[K\ge3].
 \end{aligned}
$$

In primary_events both arms have probability

$$
 p_a=.15+.085t+.22S+.05K+.14[Z=1]+.055[Z=0]+.10S[K>2].
$$

In primary_score the score law is

$$
 \begin{aligned}
 \mu_0&=38+5.2t+4S+2.8K+4Z+2.8tS,\\
 \tau&=-1.3+4.2S-2.4Z+3.8t+1.9uZ-3.1SZ,\\
 s_0&=4.8+.6K+.7[Z=0],\qquad s_1=s_0(.9+.35S).
 \end{aligned}
$$

## Identification and partial identification

In each fully identified study, $0<e<1$ at every census entry. Where relevant $G_j>0$ for all scheduled assessments in both arms. Thus conditioning on the observed baseline and using the hazard factorization identifies both potential means and their difference. In the two structural studies the following ranges use the observed distribution, the endpoint supports, exchangeability and the stated independent censoring assumption. They impose no cross-stratum extrapolation of the simulator's treatment response.

For **winter_policy**, let $J$ mark two or more recent recorded exacerbations. Its mass is .1855957652. The treated outcome is never observed on $J=1$. Substituting a treated probability of zero or one on that set yields

$$
 \big[E[(1-J)\tau-Jp_0],\quad E[(1-J)\tau+J(1-p_0)]\big]
 =[-.20282527,\,-.01722950].
$$

Thus the direction of the population effect is determined here, even though its magnitude is only partially identified.

For **home_transfer**, let $J$ mark older adults with at least two home services. Its mass is .339212885. Only treated patients on this set lack follow-up after day 84. Their first hazard $h=h_1(A=1,X)$ is identified. Conditional on surviving day 42, the earliest possible subsequent event under the defined schedule is on day 126. A patient without any further event contributes 364. Define $B(t)=42h+(1-h)t$. Then the range is

$$
 \big[E[(1-J)\tau+J\{B(126)-\mu_0\}],\quad
 E[(1-J)\tau+J\{B(364)-\mu_0\}]\big]
 =[-27.20953,\,33.75982]\ \text{days}.
$$

Both sets of endpoints are attainable by changing only the unobserved response law. Mixing the endpoint completions yields every value in each range. No change is needed to the observed baseline, propensity, supported response law, earlier hazard or censor distribution. Using day 84 in place of 126 would give a conservative lower envelope under a looser event-time support assumption.

The query mask marks lack of identification for the conditional effect, independent of a query patient's realized assignment or future event time. In winter_policy it is exactly $e=0$. In home_transfer it marks failure of the treated arm's observation support even if an individual might have an early event. A method may fail to issue a study-level warning, issue one without locating the affected patients, or produce a patient-level diagnostic. These are distinct behaviors. No finite context generally certifies structural absence, since very small positive propensities or retention probabilities can also yield empty observed cells. The supported companions illustrate that ambiguity. The generator's exact masks require knowledge of the design.

## What aggregation can erase

These are properties of the synthetic distributions with unlimited data. They use the same full-baseline targets as the experiment. For any reduced observation $Z$ the smallest attainable population mean squared error for predicting $\tau(X)$ from $Z$ is $E[\operatorname{Var}(\tau(X)\mid Z)]$, by orthogonal projection. This calculation isolates missing information from finite-sample estimation error.

**Order.** In the knee studies remove encounter dates, availability fields and sequence order, retaining the unordered collection of code and setting records and all other modalities. The presence of both procedures reveals $|Q|$ and, given $|Q|=1$, the two signs remain equally probable. Consequently the irreducible mean squared error is

$$
 .78 c^2 E_{B,V}[(1-.55B+.45V)^2]=.6322212 c^2.
$$

The corresponding root mean squared errors are 4.9298 and .4373 score units for knee_course and knee_margin.

**Code linkage.** In balance_training reduce the register to the separate bags of diagnoses and procedures and the count of encounters. Even granting $|J|$ in addition to the other modalities leaves the two nonzero signs equally likely. With that extra information the residual mean squared error is

$$
 .78 E_{O,F}\left[\left\{\frac{\tau(O,F,1)-\tau(O,F,-1)}{2}\right\}^2\right].
$$

Its square root is 100.0101 days. This is a lower bound for the specified reduction without the extra information. A method that retains within-visit pairings need not incur this loss.

**Support labels.** For the structural laws let $p(Z)=P(J=1\mid Z)$. Even an oracle knowing the study design has minimum binary misclassification probability $E[\min\{p(Z),1-p(Z)\}]$. In winter_policy, deleting encounter timing and sequence order as in the knee example leaves $p(Z)=P(R\ge2\mid K,D,O)$. The binomial tail and census give an error of .14830. In home_transfer, hiding the encounter register entirely gives $p(Z)=O\,P(K\ge2\mid O,N)$ and error .21079. With the entire recorded baseline and a known rule both masks are deterministic. Thus inability to locate unsupported patients after coarsening can persist even when a warning about the study is correct.

## Numerical reference

All entries are population calculations, rounded here. The columns give the number of census entries, marginal treatment probability, population effect, conditional effect SD, outcome scale, unadjusted bias, overlap diagnostic, reference standard error and one-direction signal.

| Study | Entries | Treated | ATE | Effect SD | Scale | Bias | κ | SE | z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| winter_window | 90 | 0.4150 | 0.00000 | 0.0000 | 0.4741 | -0.1622 | 0.3218 | 0.05129 | 0.000 |
| home_register | 24 | 0.4683 | 0.00000 | 0.0000 | 130.6434 | -31.7327 | 0.8492 | 11.81136 | 0.000 |
| daily_function | 18 | 0.4933 | 0.00000 | 0.0000 | 8.7342 | -5.5822 | 0.7270 | 0.41102 | 0.000 |
| knee_course | 18 | 0.5248 | 0.89165 | 5.5496 | 7.2189 | -2.2203 | 0.8672 | 0.37816 | 13.161 |
| sugar_chart | 270 | 0.4004 | 0.00082 | 0.3196 | 0.4999 | -0.0019 | 0.6800 | 0.03734 | 8.465 |
| clinic_link | 396 | 0.4489 | -0.43935 | 3.4597 | 5.8505 | 2.7816 | 0.8407 | 0.24475 | 9.260 |
| balance_training | 18 | 0.5021 | -0.50402 | 105.7847 | 138.1962 | -8.9330 | 0.7859 | 10.12431 | 9.720 |
| knee_margin | 18 | 0.5248 | 0.67144 | 0.4923 | 8.1511 | -3.0879 | 0.8672 | 0.33640 | 1.472 |
| winter_policy | 90 | 0.4109 | -0.08701 | 0.0703 | 0.4572 | -0.1781 | 0.0000 | ∞ | — |
| home_transfer | 24 | 0.4683 | 10.57197 | 15.6134 | 129.4283 | -27.3958 | 0.8492 | ∞ | — |
| primary_events | 1692 | 0.3919 | 0.00000 | 0.0000 | 0.4670 | 0.0997 | 0.8423 | 0.02900 | 0.000 |
| primary_score | 1692 | 0.3919 | 1.32925 | 3.9091 | 8.7912 | 3.5318 | 0.8423 | 0.40107 | 8.998 |

## From summaries to factual records

The multimodal charts have 24 manual columns. In column 9 age is uniform over integer years 45–69 or 70–89 conditional on the older indicator. The knee family uses column 14 for BMI in tenths, sampled over 18.5–29.9 or 30.0–43.0 conditional on its category. Unused demographic indicators are drawn separately. In both the narrow and wide panels the nuisance fields occur in groups of six. A shared Gaussian measurement factor plus independent errors drives vital signs, laboratory measurements, counts, screening indicators and scores. Panel missingness also depends on that factor. Active manual fields overwrite the corresponding nuisance entries. No manual names, generator indices or summary labels are included in the factual records.

Clinical statements vary in phrasing. The specialist entries contain the actual finding or its denial, followed by an incidental detail. A missing specialist report contributes no statement. A separate clinical chart supplies one to six irregular opportunities for background notes, labs, vitals and patient reports, including missing notes and incomplete series. Signed categories in the formulas describe actual measurements. The chart includes their original values in clinical units. Changes use observations with strictly separated times, and threshold comparisons on recorded tenths use decimal rounding.

The encounter register is a separate baseline feed. Apart from the renal design, observed feeds receive zero to seven additional routine encounters sampled from office, emergency, laboratory and imaging services. Within an encounter, incidental secondary codes and setting omissions are possible. Unless needed to define a recorded service, each code system can be unobserved or observed with no listed codes. The usual recording probability is .82. Among recorded systems without a required code, the probability of an empty list is .12. The renal network uses its own recording probabilities. If there are no required service records, the whole register can be unavailable with probability .25. An observed empty register and an unavailable one remain distinct factual values even when neither counts toward a summary.

A day is relative to the decision. Day zero denotes information already available earlier that day. All numeric timestamps and note dates denote availability. Each service has a separate date and a nonnegative reporting lag. Ordinary lags are immediate or up to 18 days, capped by time to the decision. The renal register draws lags of 0–7 or 8–32 days for services 35–365 days before baseline. An omitted availability field always asserts immediate availability. Services are sorted by service day with randomized tie order. No sufficient summary relies on tie order, the ordering of codes or row position. The survival context contains only the observed time, event indicator and horizon, with consistent aliases. Query rows contain baseline information only.

The controlled contrasts here are idealizations. In particular, equal code totals in the gait example and balanced order in the knee example deliberately isolate information that aggregation can erase. The appointment and laboratory distributions have finite ranges. Clinical vocabulary and specialty fields can distinguish settings and may correlate with law identity in this finite suite. They carry no explicit answer, treatment, follow-up flag or generator label. The experiment does not estimate how common these mechanisms are in any health system.

## Reproduction

Each law has a fixed stream number. NumPy SeedSequence with PCG64 uses the root entropy and a spawn key consisting of law stream, draw number, split and phase. Context, query and the opaque study identifier have separate namespaces. Population sampling, manual fields, specialty rendering, background rendering, assignment, response and ascertainment have separate streams. The two chart renderers seed local Python random-number generators from 128 independent bits each. A study never reads a file or another study's random state.

The manifest function commits the law specifications, eight draw numbers, stream settings, outcome conventions, manual and chart distributions, capture rules, clinical vocabulary and a digest of each census. The census digest covers the rows, probabilities, propensities, arm means and variances, plus hazards and retention when applicable. It serializes array shapes and numbers at twelve significant digits. These are commitments to the specification. The independent source digests bind the full implementation and the sample fingerprints bind realized records separately.

The [unit tests](../../../tests/test_adversarial_healthcare_r8_dgps.py) use small synthetic fixtures. Independent verification and the source digests are supplied with the private review. No estimator is involved in generating or checking this design.

