# What can 20,000 patients tell us about a continuous trait hidden in 500 features?

December 20, 2026 · A finite-sample calculation for one family of treatment problems

[Try the calculator](pfn_direction_limits.html) to change the sample size, number of unresolved dimensions, measurement quality, effect size and outcome type. The estimates refer to centered treatment effects. An average effect of zero is known in this example.

## The question this answers

A clinician's note may encode a relevant characteristic in many dimensions of a learned representation. Suppose a new study needs to figure out which combination of those dimensions matters. Even if we tell the investigator the rest of the mechanism, how much individual benefit can they recover?

This note develops a ceiling that applies to **any estimator** averaged over an explicit distribution of unknown directions. A bad average also rules out a uniformly better guarantee over all directions. It leaves room for much better results when historical data, sparse features or domain knowledge already point the estimator in the right direction. It is a calculation about simulated information, independent of the neural networks we tested.

## A favorable problem

Let $U$ be a uniformly random unit vector in $p$ dimensions, drawn once per study. For each patient, draw independent standard normal vectors $X,E$, and let

$$
Z=U^\top X,\qquad W=\rho X+\sqrt{1-\rho^2} E .
$$

$Z$ is the relevant patient characteristic. The study has the representation $W$. Even with the true direction supplied, $U^\top W$ has squared correlation $\rho^2$ with $Z$. Only one characteristic is hidden. The marginal distribution of $W$ is identical for every direction, so additional unlabeled patients tell us nothing about $U$ in this example.

Take a known sign $B$ independent of the vectors. It can be the constant one, a measured binary characteristic coded as either sign, or the product of two measured signs. These give one-, two- and three-variable mechanisms. We tell the estimator which other variables matter and how to combine them. The new patient effect is

$$
\tau=B f(Z),
$$

where $f$ is an odd function. Its population mean is zero and its variance is $a^2=E[f(Z)^2]$. Giving everyone the correct mean has zero personalization gain. An estimator that recovers every difference gets 100%. In fractions the gain is one minus the mean squared error of the centered effects divided by $a^2$. The same upper bound applies if we let every prediction method correct its population mean exactly.

In the context, treatment $T$ is randomized between $-1$ and $+1$ with equal probability. A separate outcome is observed for each context patient under the assigned treatment only. Even the baseline level, effect size, noise distribution, relevant sign product and form of the response may be known to the estimator for the upper bound. The only thing withheld is the orientation $U$.

## Three ingredients

Let $s=U^\top W$ and $g(s)=E[f(Z)\mid s]$. The best possible prediction with known direction is $B g(s)$. Define

$$
V=E[g(s)^2],\qquad c=E[s\,g(s)],\qquad
\kappa=E\left[\left(\frac{\partial}{\partial s}\log p(Y\mid s,T,B)\right)^2\right].
$$

$V/a^2$ is the fraction of variation still present in the record even with unlimited training. The linear part of the effect available in $W$ has variance $c^2$. The information per patient about moving the direction along any unit tangent is $\kappa$. The expression uses the likelihood of **the observed data**, including censoring when applicable.

For $n$ context patients we obtain the following ceiling

$$
\boxed{\displaystyle
\text{gain}\ \le\
\frac{V-c^2\,\dfrac{p-1}{p-1+n\kappa}}{a^2}.}
$$

The two costs are separate. The missing part $a^2-V$ persists at infinite sample size. The loss $c^2 (p-1)/(p-1+n\kappa)$ arises from learning the direction. All the nonlinear variation that remains after projecting $g$ on $s$ is given to the estimator for free in this inequality. This makes it conservative. A signal with zero linear moment needs a different bound.

### Derivation

Let $D$ contain the context sample, $m(D)=E[U\mid D]$ and $q=E[\|m(D)\|^2]$. Write $L(U)$ for the likelihood of $D$. Let $S=(I-UU^\top)\nabla_U\log L(U)$, its tangent score. For the regular likelihoods below,

$$
E[S\mid D]=(p-1)m(D).
$$

To verify the identity, put $U=H/\|H\|$ for an auxiliary standard normal vector $H$. Its length is independent of its direction. Apply integration by parts with the Gaussian density to $\|H\|L(H/\|H\|)$. The expectation of $H$ times this scalar is $p E[U L(U)]$ since the mean squared length is $p$. The expectation of its gradient is $E[U L(U)+(I-UU^\top)\nabla L(U)]$. Equating them and dividing by the marginal density of the data gives the result.

Given $U$, the part of $W$ perpendicular to $U$ is independent of $s$, treatment and response. Its expected squared norm is $p-1$. Different patients have independent mean-zero likelihood scores. Hence $E\|S\|^2=n(p-1)\kappa$. Also $E[U^\top m]=q$. By tangency, Cauchy–Schwarz and the nonnegative variance of $U^\top m$,

$$
(p-1)^2q^2
= \{E[m^\top S]\}^2
\le E\|(I-UU^\top)m\|^2\, E\|S\|^2
\le(q-q^2)n(p-1)\kappa .
$$

Thus $q\le n\kappa/(p-1+n\kappa)$. Finally, $BW_1,\ldots,BW_p$ are orthonormal, centered functions of a new record. The projection coefficients of $B g(U^\top W)$ on these functions are $cU$ by Gaussian symmetry. Even the best estimate of those coefficients has expected squared error $c^2(1-q)$. The conditional variance of the latent effect given the record and direction contributes $a^2-V$ separately by orthogonality. Adding these two lower bounds on error proves the inequality. The conclusion also holds when the predictor sees a group of new records together. Conditional on $D$ their covariates contain no further information about $U$, and centering the posterior mean is optimal for centered squared loss.

## Outcome models

* **Continuous.** Let $Y=T B\, a Z/2+\sigma\varepsilon$ for independent standard normal $\varepsilon$. Then $V=c^2=a^2\rho^2$ and $\kappa=a^2\rho^2/(4\sigma^2+a^2(1-\rho^2))$. The example uses $\sigma=1$.
* **Binary.** Given the hidden trait, set the probability of a positive outcome to $\ell(\alpha+2\lambda T B Z)$, with $\ell$ the logistic function. Define $h(s)=E[\ell(\alpha+2\lambda Z)\mid s]$ using $Z\mid s\sim N(\rho s,1-\rho^2)$. Then $g(s)=h(s)-h(-s)$ and $\kappa=E[h'(s)^2/(h(s)(1-h(s)))]$. The intercept controls average incidence. It can be nonzero. The treatment contrast is on the absolute probability scale.
* **Restricted mean time.** In this deliberately simple survival experiment, the event occurs either at 20% of the horizon or beyond the horizon. Let the probability of the later event follow the binary model. Independently, a fraction $1-r$ are censored before either event and the rest are observed to the horizon or their event. The effect in fractions of the horizon has the binary formula multiplied by $0.8$. The information is the binary $\kappa$ multiplied by $r$. This illustration describes loss of information from censoring under an explicit event distribution. It gives no guarantee about a general survival model.

In each discrete case choose $\alpha,\lambda$ to give the requested incidence and true effect standard deviation. Integrate against the normal density to obtain the three ingredients. The [calculation](../scripts/estimator_lab/direction_bound.py) checks the results at two quadrature orders.

## How close can a simple rule get?

Write $R_i$ for complete ascertainment, $r=P(R_i=1)$, $\mu$ for the population mean response, and $Y_i$ for the response (restricted time scaled by the horizon in the survival example). In a binary or continuous study $r=1$. Form

$$
v_i=T_i B_i R_i(Y_i-\mu)/r,\qquad
D_*=\sum_i W_i v_i,\qquad
M=E[\|W_i v_i\|^2].
$$

Use zero for the contribution of a missing observation. Randomization gives $E[W_i v_i\mid U]=cU/2$. For a fresh patient, try $b B W^\top D_*$. Its population error averaged over training samples is

$$
a^2-b n c^2+b^2\{nM+n(n-1)c^2/4\}.
$$

The minimizing scale is $b=2c^2/(4M+(n-1)c^2)$. The resulting gain is $n c^4/(a^2[4M+(n-1)c^2])$. This is an attainable reference in the favorable problem with the population constants given. For continuous responses with unit noise variance, $M=p(1+a^2/4)+c^2/2$. For the two discrete examples with incidence $\pi=E[h(s)]$ and outcome range $\Delta$ of 1 or 0.8,

$$
M=\frac{\Delta^2}{r} E\big[(p-1+s^2)\{\pi^2+(1-2\pi) h(s)\}\big].
$$

The **observed-data rule** uses the complete sample mean and observed fraction for $\mu,r$. Estimate a noise contribution $H=p\sum_i v_i^2$ and choose

$$
\widehat b=\frac{2}{n-1}\frac{(\|D_*\|^2-H)_+}{\max(\|D_*\|^2,H)}.
$$

Set the ratio to zero if both terms vanish. This is a heuristic. The noise approximation ignores the covariance between response magnitude and squared feature length. Even an unbiased noise subtraction would sometimes leave a large positive residual by chance. The rule knows $B$ and that assignment is a fair coin. It learns from assigned outcomes, without access to the direction, the generating parameters or any unassigned outcome.

### Results

The table gives the percentage of treatment-effect variation recovered. Each observed-data estimate averages 2,000 simulated studies. The number after ± is one Monte Carlo standard error in percentage points. Binary incidence is 50%. The RMST example has 70% complete follow-up. The retention column gives $\rho^2$.

| Outcome and true effect SD | Patients | Dimensions | Retention | Ceiling | Given scale | Observed data |
|---|---:|---:|---:|---:|---:|---:|
| Binary, 5 points | 4,096 | 500 | 100% | 2.02 | 2.01 | −7.38 ± 0.45 |
| Binary, 5 points | 20,000 | 500 | 100% | 9.13 | 9.09 | 5.85 ± 0.11 |
| Binary, 5 points | 20,000 | 20 | 100% | 72.51 | 71.43 | 69.66 ± 0.21 |
| Binary, 5 points | 20,000 | 500 | 60% | 3.41 | 3.40 | 0.80 ± 0.09 |
| Binary, 10 points | 20,000 | 500 | 100% | 28.82 | 28.57 | 27.81 ± 0.08 |
| Continuous, 0.30 noise SD | 20,000 | 500 | 100% | 47.42 | 46.81 | 46.51 ± 0.06 |
| RMST, 10% of horizon | 20,000 | 500 | 100% | 30.82 | 30.43 | 29.63 ± 0.07 |

A negative number means the noise introduced by varying predictions outweighed the useful signal. At 20,000 patients and a five-point binary spread, even knowing the best scale leaves little room for an alternative algorithm to improve on the linear benchmark **in this family**. The ceiling permits recovery of half the variation only at 199,101 or more patients with 500 dimensions, or 7,581 with 20 dimensions. These are necessary conditions in the example. They are unsuitable for sizing a clinical trial.

The simulation fixes $U$ to the first coordinate by rotation symmetry. Conditional on the responses and first coordinates, the squared length contributed by the other coordinates has distribution $\sum v_i^2$ times an independent chi-square variable with $p-1$ degrees of freedom. This makes large simulations inexpensive. We use the first coordinate only in generation and scoring. Scoring integrates the fresh patient's error exactly, giving $(2c\widehat b U^\top D_*-\widehat b^2\|D_*\|^2)/a^2$. A [test](../tests/test_direction_bound.py) compares to simulating the entire matrix.

## What pretraining could change

The dimension $p$ measures how many directions remain equally plausible **after** prior learning. A 500-dimensional embedding could already place a useful characteristic in a small known subspace. Blind compression can also throw away the relevant information. Reducing $p$ in the calculator holds measurement quality fixed, which is a substantive assumption.

There is a way to quantify useful supervision in the same example. Suppose $m$ separate historical patients have $W$ paired with an independent noisy measurement $L=Z+\eta$ of this very characteristic, with Gaussian error variance $\sigma_H^2$. Then $L\mid W,U$ has mean $\rho U^\top W$ and variance $1-\rho^2+\sigma_H^2$. The independent scores add. Replace $n\kappa$ in the ceiling by

$$
n\kappa+\frac{m\rho^2}{1-\rho^2+\sigma_H^2}
$$

when the denominator is positive. With perfect retention, 1,000 such records and error variance 3, the five-point binary ceiling at 20,000 patients and 500 dimensions rises from 9.13% to 43.45%. This is a more permissive bound. It does not establish that the higher gain will be achieved. Additional records whose distribution is independent of $U$ add zero information here.

That last example gives historical learning a strong advantage. The training label is already matched to the right direction. In an actual record the relevant measurement might be one out of hundreds, its units or meaning might change, or no other source may measure it. If several directions are unknown in an interaction, even the single-direction ceiling can be generous. Effects with strong prognostic clues, structured coordinates or non-Gaussian inputs have other ways of identifying the direction. The calculation places no universal limit on those settings.

## Reproduction

Use a new output folder. The [driver](../scripts/estimator_lab/direction_examples.py) saves the 150 distributional settings, 2,250 combinations of sample size and dimension, and 24 simulation settings. The calculator uses only the distributional settings.

~~~bash
python -m scripts.estimator_lab.direction_examples lab/reader_work/direction_sizes
python -m scripts.estimator_lab.direction_widget lab/reader_work/direction_sizes/laws.csv docs/pfn_direction_limits.html
python -m pytest -q tests/test_direction_bound.py
~~~
