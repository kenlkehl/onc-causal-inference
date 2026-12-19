# Why a clinical encoder can determine whether an interaction is learnable

**The same treatment effect can be easy to recover from 32 measurements of distinct characteristics and almost impossible to recover from 32 perfectly informative numbers.** The difference in this example is whether the study also has to learn which directions in those numbers represent clinical characteristics. Nothing is lost in the rotation. The study lacks an external way to identify the directions.

This is a calculation for a deliberately difficult example. It is useful for choosing an architecture. The prevalence of such mechanisms in oncology remains unknown.

## A comparison with a known answer

Suppose 20,000 patients participate in a randomized study. A positive outcome occurs in about half. Three pretreatment traits jointly determine whether the new treatment helps or harms. If a patient is in the group that benefits, the probabilities are 47.5% on usual care and 52.5% on the new treatment. For the other group the probabilities switch. The average effect is zero.

The traits are each a threshold on a continuous score. Switching any one trait reverses the benefit. Looking at just one or two gives no indication of benefit. The 32 scores are independent standard Gaussians. Treatment is assigned by a fair coin. We measure the fraction of squared treatment-effect error removed relative to giving every patient the correct average effect of zero. Perfect predictions score 100%. Guessing zero scores 0%.

| What the estimator receives | What can be proved about prediction |
|---|---:|
| All 32 scores after an unknown random rotation | **At most 4.44%** gain on average, even for the best possible estimator under this distribution |
| Same input, restricted to a fixed linear combination of the patients' treatment–outcome scores, with weights allowed to depend on all covariates | **At most 0.25%** |
| All 32 scores on recognizable axes, with each threshold at zero | A specified search **achieves at least 95.44%**, without knowing the three variables, the sign, magnitude or order |
| Recognizable axes and another 468 independent distractors | The same search **achieves at least 76.27%** |
| All 32 traits readable, but each sign independently wrong 10% of the time | Even with unlimited observations, **at most 26.22%** of the original variation is recoverable |

The first two numbers are ceilings. The next two are floors. We have separated the problems mathematically without needing either ceiling or floor to be exact. The estimator in the first row may know the family of mechanisms, the magnitude, the noise distribution and the distribution of orientations. It lacks the orientation of the new study and any external data informative about it. The last row changes the information in the measurements.

This example has no confounding, missing data, censoring, imbalance, uncertainty about the outcome definition or computational limits. The upper bound averages over new orientations, training samples and new patients. It does not imply every particular rotation is hard for every algorithm. The positive result relies on independent, balanced binary traits, an exhaustive search and simple thresholds. A count of 500 columns alone says little about what is learnable.

## What I would build from that result

1. **Use pretraining to identify the traits themselves.** A clinical concept that can be recognized from thousands of separate pretreatment records need not be rediscovered from a small number of responses to treatment. An encoder can use repeated descriptions across separate notes or predict assigned treatments and observed outcomes across many other studies. Each learned direction can combine many words, measurements and moments in time. No list of clinical traits or study-specific causal variables is required.
2. **Preserve the original embedding too.** A single low-dimensional representation can lose useful details. Fit functions of a few learned projections jointly. For example, the product of three linear scores can involve thousands of monomials in embedding coordinates while depending on just three directions. A model that uses the outcomes to choose directions can exceed the linear ceiling above.
3. **Learn treatment selection as well as prognosis.** Suppose patients with two characteristics together have a better prognosis and are preferentially given treatment. Finding those characteristics as a purported modifier after fitting an inadequate adjustment model can leave a false benefit. The next section shows how this can happen even when the overall mean is right.
4. **Check whether the encoder preserved the information.** Compare direct measurements, rotations, independent measurement errors, and vectors from actual note histories on the same patients. A favorable result on an invertible rotation does not establish that the clinical record contains the missing information.
5. **Separately measure average effects, variation around the average and both arm predictions.** Strong performance on average effects is compatible with learning almost nothing about differences between patients. Good factual calibration alone can coexist with severe bias in both counterfactual means.

## Why nuisance interactions can manufacture or hide an effect

Let $X_1,X_2,X_3$ be independent fair signs. Define $S=X_1X_2$, $B=X_2X_3$ and $U=X_1X_3=SB$. Let treatment probability be $1/2+\alpha S$ and the response probabilities be $1/2+bB+(a-1/2)dU$ for arm $a$. Write $R=2A-1$ and $V=2Y-1$. Then

$$
E[RV\mid X]=(d+4\alpha b)U.
$$

With $\alpha=.30$ and $b=.135$, a search for this association sees an apparent 16.2-point effect of either sign when the true effect is zero. If the true effects are $\pm16.2$ points in the opposing direction, the association disappears altogether. Even perfectly modeling outcome by arm and $U$ will reproduce that mistake. With the full data this example is identifiable.

A practical consequence is to nominate products of strong treatment-selection and prognostic terms for the joint outcome model, including products with no apparent effect in the first scan. Including both $B$ and $RU$ in a regression of $V$ gives the population normal equations

$$
\begin{pmatrix}1&2\alpha\\2\alpha&1\end{pmatrix}
\begin{pmatrix}2b\\d\end{pmatrix}
=\begin{pmatrix}E[BV]\\E[RUV]\end{pmatrix}.
$$

The determinant $1-4\alpha^2$ measures the information lost to poor overlap in this example. The same logic extends to a basis $F(X)$ with Gram matrix $E[FF^\top]$ in the diagonal blocks and $E[RFF^\top]$ off the diagonal. Joint fitting can undo the mixing if the necessary terms are present and the system is well conditioned.

## Why measurement error can defeat perfect factual calibration

Suppose the true modifier is a product $Q$ of $k$ balanced signs, and $W$ is the product of their recorded versions. Independent sign errors of probability $\epsilon$ give $E[Q\mid W]=rW$ with $r=(1-2\epsilon)^k$. If the effect is $dQ$, the best prediction from the recorded traits is $drW$. The fraction of latent variation it can explain is $r^2$.

Now suppose assignment has probability $1/2+\alpha Q$ and the two risks are $1/2+[b+(a-1/2)d]Q$. Bayes' rule gives

$$
E[Q\mid W,A=a]=\frac{rW+2\alpha(2a-1)}{1+2\alpha(2a-1)rW}.
$$

Subtracting two *perfect* factual regressions conditional on $W$ gives

$$
\frac{4\alpha b(1-r^2)}{1-4\alpha^2 r^2}
+\frac{dr(1-4\alpha^2)}{1-4\alpha^2 r^2}W.
$$

At $\alpha=.30$, $b=.135$, $d=.12$, $k=3$, and $\epsilon=.10$, this is a false average benefit of 13.2 points plus or minus 4.34 points. The correct average is zero and the individual predictions given the recorded traits should be plus or minus 6.14 points. Both wrong arms can be perfectly calibrated in the groups that actually received those treatments.

More generally, if $X$ would suffice for adjustment, $Z$ is the information retained, and $e_a(X)$ is the probability of treatment $a$, then under the corresponding measurement and exchangeability assumptions

$$
E[Y\mid A=a,Z]-E[Y^a\mid Z]
=\frac{\operatorname{Cov}(\mu_a(X),e_a(X)\mid Z)}{E[e_a(X)\mid Z]}.
$$

Recording quality affects which causal effects are identifiable. More data cannot generally recover lost adjustment information.

[Mathematical derivation and reproducible calculations](pfn_estimator_bounds_2026-12-18.md)
