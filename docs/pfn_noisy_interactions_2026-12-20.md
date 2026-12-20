# How accurate must a reader be to learn a three-way treatment interaction?

Consider a randomized study of 20,000 people with 500 binary characteristics. Exactly three characteristics determine whether treatment adds or subtracts five percentage points of response probability. Flipping any one reverses the effect. A study can contain enough information to learn this rule when the measurements are excellent and almost none when **each relevant characteristic is measured correctly 90% of the time**.

The table gives the fraction of true patient-to-patient variation in benefit recovered on average. We measure improvement in squared error over giving everyone the correct population mean of zero. We are predicting conditional benefits, so this fraction does not describe how often a classifier gets the sign right.

| Correct per trait | Available | Best possible | Broad search |
|---:|---:|---:|---:|
| 100% | 100.0% | 89.93–90.93% | 67.56% |
| 97.5% | 73.51% | 43.56–45.00% | 25.81% |
| 95% | 53.14% | 11.99–12.56% | 5.93% |
| 90% | 26.21% | 0.093–0.096% | −0.13% |
| 85% | 11.76% | 0.00010–0.00011% | −0.25% |

[Change the sample size, accuracy or effect](pfn_reader_evidence.html#reading-errors) in the offline page. The table rounds the endpoints of each interval outwards.

* **Available** tells how much of the original treatment difference remains predictable after measurement error, even if a model knows exactly which three characteristics matter.
* **Best possible** brackets the gain of the optimal predictor for this experiment. It knows the strength, error rate and order of the interaction, and needs to find the three variables and the direction of benefit. The upper limit applies to any algorithm, averaged over the specified distribution of studies.
* **Broad search** evaluates one fixed prediction rule. It tries all single variables, pairs and triples, allows either direction, and considers a range of strengths and a null effect. It has access to the measured signs and a single assigned treatment and outcome per patient. A negative gain means it would have been more accurate to predict no differences.

These are probability calculations. The study gives a clear example of how measurement and discovery interact. It cannot tell us a universal sample size for oncology. A threshold can be quite predictable from continuous information even when a hard classification of that threshold is imperfect. The calculation gives the estimator only the hard measurements. In particular, it leaves out any opportunity to combine multiple partially informative observations, as in [the repeated-clue calculation](pfn_estimator_signal_2026-12-19.md).

## Why a small error matters

Suppose a characteristic is recorded correctly with probability $1-q$ and reversed otherwise. Its correlation with the truth is $1-2q$ under the balanced symmetric model. For a product of $k$ independently read characteristics, the correlation is $\rho=(1-2q)^k$. At 90% accuracy per characteristic the recorded product of three agrees with the true product only 75.6% of the time. The expected treatment effect given the reported information is now ±2.56 points. Its variance is $0.512^2$, about a quarter of the original variance.

There is a second cost. The **weaker** signal is what has to stand out among 20,708,500 candidate triplets. With so many alternatives, a correct rule can look like an accidental pattern. In this example the second loss is much larger than the first. Increasing the sample size addresses the discovery problem. It cannot reconstruct the lost part of the original patient information.

This is an unusually demanding interaction. There are no informative main effects or pairs and every combination is equally plausible. Effects that involve three variables can be much easier if the individual variables also give some indication of treatment response. The [audit of the evaluation mechanisms](pfn_effect_order_2026-12-20.md) has examples of both kinds. Unknown directions in a dense representation are [another obstacle](pfn_estimator_geometry_2026-12-18.md).

The assumed effect size matters just as much. With 500 perfectly measured traits and only 4,096 patients, the best possible gain for the three-way product is **under 0.051%** at ±5 points and **72.36–74.16%** at ±10 points. With the smaller effect and perfect measurement, reducing the number of candidate traits from 500 to 32 raises the achievable range to 13.51–15.02%. That calculation assumes all three traits remain among the 32. A screen that excludes one of them would eliminate the signal altogether in this particular model.

## The experiment

Take $p$ independent fair signs $Z_j$ and observe the signs $X_j$ after independent reversals at rate $q$ across people and traits. A study chooses one subset $J$ of size $k$ uniformly and one direction $\sigma\in\{-1,1\}$ by a fair coin. Write $f_j(x)$ for the product of the signs in subset $j$. Everyone is independently randomized to $A=0$ or $1$ with probability one half. The binary response has probability

$$
P(Y=1\mid Z,A,J,\sigma)=b(Z)+(A-1/2)\delta\sigma f_J(Z).
$$

We first take $b=1/2$. The individual treatment contrast on the true state is $\delta\sigma f_J(Z)$. Let $R=(2A-1)(2Y-1)$. Given the measured signs and the study parameters, $R$ is a sign with mean $\alpha\sigma f_J(X)$, where $\alpha=\rho\delta$. When $b=1/2$ the assigned arm supplies no further information beyond $X,R$.

In fact the conditional law of $R$ just given $X,J,\sigma$ is the same for every baseline $b$ that gives valid risks. The two arms cancel the common baseline. This is why the constructive rule below has the same expected squared error even for varying prognosis. With a different baseline, a method using $A$ and $Y$ separately may have more information. The universal upper bound below is for the stated $b=1/2$ experiment.

## Bounding the best possible prediction

Let $M={p\choose k}$ and $t=\operatorname{atanh}(\alpha)$. For a study of $n$ people, form the scores and likelihood ratios averaged over the two directions,

$$
S_j=\sum_i R_i f_j(X_i),\qquad D(s)=(1-\alpha^2)^{n/2}\cosh(ts).
$$

Each likelihood follows by multiplying the $n$ individual likelihood ratios $1+\alpha \sigma R_i f_j(X_i)$ and averaging over $\sigma$. The posterior probability of subset $j$ is $P_j=D(S_j)/\sum_\ell D(S_\ell)$. Given this subset, the posterior mean of its direction is $\tanh(t S_j)$. The optimal prediction of the contrast for a new person with measurements $X$ is

$$
\alpha\sum_j P_j\tanh(t S_j) f_j(X).
$$

The conditional expectation minimizes squared error. Its mean squared magnitude is the improvement in squared error relative to zero. Distinct sign products are orthogonal on a fresh record, so the fractional gain is

$$
G=\rho^2 E\sum_j P_j^2\tanh^2(t S_j)
=\rho^2 E[P_J\tanh^2(t S_J)].
$$

The last equality conditions on the observed sample and uses its conditional distribution of $J$. This step makes a problem with millions of alternative rules amenable to short sums.

### What competes with the true rule?

Condition on the true subset, its sign and the entire vector $R_i f_J(X_i)$. These last signs are independent of the measured records. For every other subset $\ell$, write the summand in its score as $R_i f_J(X_i)$ times $f_J(X_i)f_\ell(X_i)$. The second factor is fair. For two different wrong subsets those factors also have zero product expectation. Two fair signs with zero product expectation are independent. Consequently, conditional on the true score, the wrong scores have the law of sums of $n$ fair signs and are pairwise independent. **They need not be jointly independent.** For instance, multiplying two different measurement products can give a third.

Set $c=D(S_J)$ and $N=M-1$. Let $W$ have the law of $D(2K-n)$ with $K\sim\operatorname{Binomial}(n,1/2)$. Its mean is one. The true score has this same reference count distribution reweighted by $D(2K-n)$ after averaging over the true direction. Given the true score, the term we need to bound is $E[c/(c+T)]$, where $T=\sum_{i=1}^N W_i$ and the $W_i$ have the stated pairwise independence.

### Upper bound

Put $V_i=W_i/(c+W_i)$, $V=\sum_i V_i$ and $m=E[V_i]$. For $N>0$, Cauchy–Schwarz gives

$$
(EV)^2\le E\!\left[\frac{T}{c+T}\right]\,
E\!\left[V^2+cV^2/T\right].
$$

A second application gives $V^2/T\le \sum_i V_i^2/W_i$. Now $V_i^2(1+c/W_i)=V_i$ and the off-diagonal products have mean $m^2$, so the last expectation is at most $Nm+N(N-1)m^2$. Rearranging gives

$$
E\!\left[\frac{c}{c+T}\right] \le \frac{1-m}{1+(N-1)m}.
$$

### Lower bound

Let $f(x)=c/(c+x)$. Choose any $h\ge 0$ and write the tangent at $h$ as $b_h-a_h x$, with $a_h=c/(c+h)^2$ and $b_h=f(h)+a_h h$. Use the function

$$
g(x)=\begin{cases}a_h x & x\le h\\ b_h-f(x)& x>h.\end{cases}
$$

It is concave, has $g(0)=0$ and is therefore subadditive on nonnegative inputs. By convexity of $f$ and then subadditivity,

$$
f(T)\ge b_h-g(T)\ge b_h-\sum_i g(W_i).
$$

For $N>1$ take the positive solution of $h=N E[\min(W,h)]$. It exists because the right side divided by $h$ decreases continuously from $N$ to zero. This choice cancels the tangent-slope term in expectation. The resulting bound is

$$
E[f(T)]\ge (1-NP(W>h)) f(h)+N E[f(W)\mathbf 1(W>h)].
$$

For $N=0$ the correct subset has probability one. For $N=1$ both bounds are exact using $h=0$. Finally average the bounds over the true score with the factor $\rho^2\tanh^2(t S_J)$. The [calculator](../scripts/estimator_lab/sign_efficiency.py) works with log likelihoods and binomial probabilities. Both bounds concern expected performance over studies. Numerical values use ordinary floating point, without formal interval arithmetic.

## How much can a rule that lacks this information recover?

The [broad search](../oci/representation_lab/sign_search.py) is a deliberately simple constructed estimator for these randomized sign experiments. Its arguments are two matrices of measured signs, the assignments and the observed responses. It returns an estimated treatment contrast for each prediction patient. It has no input for effect strength, interaction order, reading accuracy or the identities of the important variables.

Use a working prior with probability one half on no effect. Divide the other half equally among the possible orders one through three, then uniformly over the subsets of each order. For a given subset consider absolute effects of 0.5, 1, 2, 4, 8, 16 and 32 percentage points with equal weights and both directions equally likely. None of the three test magnitudes matches a value on this grid before measurement error. This is a working distribution of contrasts in the recorded variables.

For each candidate take its posterior coefficient given **only that candidate's alignment score**, then sum the predictions. With prior inclusion probability $r_k$ for this particular subset and $D_a$ defined at signal $a$ as above, the coefficient as a function of its score is

$$
u_k(s)=\frac{r_k E_a[D_a(s)a\tanh(s\operatorname{atanh}(a))]}
{1-r_k+r_k E_a[D_a(s)]}.
$$

The denominator uses the fact that a score has the fair-sign law if a different subset is responsible. Each term has this property separately. The sum does not incorporate the competition among high scores that appears in the full conditional expectation.

A single finite sum gives its **exact expected performance before clipping**, without sampling millions of products. Write $E_\alpha$ for expectation at signed signal $\alpha$ with positive direction and $E_0$ under the fair-sign law. Since the products are orthogonal, the gain at true order $k$ is

$$
\frac{ E_\alpha[2\alpha u_k(S)-u_k(S)^2]
-\sum_{\ell=1}^{\min(3,p)}
  \left({p\choose\ell}-\mathbf 1(\ell=k)\right) E_0[u_\ell(S)^2]}
{\delta^2}.
$$

Here $S=2K-n$ under $K\sim \operatorname{Binomial}(n,(1+\alpha)/2)$ for the first term and $K\sim\operatorname{Binomial}(n,1/2)$ in the others. The first term accounts for the relevant coefficient and the second charges every irrelevant one. Bounding the predictions at ±1 in the prediction routine can only improve squared error for these targets. Both this diagnostic and the ideal calculation focus on **heterogeneity**. The population average effect is exactly zero and these results do not demonstrate good estimation of an unknown average or of the two baseline response functions.

## The same readings with a flag for uncertainty

Suppose the reader sees each true sign perfectly with probability $r=1-2q$. Otherwise it has no information and fills in a fair guess. The errors are independent across measurements and patients. If we discard the flag indicating a guess, the record is **exactly** the hard-reading experiment above. The two versions have identical classification accuracy. Keep the flag and represent the uncertain values as missing. What happens then?

| Accuracy if guesses are included | Fraction of readings flagged | Broad search with guesses | Broad search using flags |
|---:|---:|---:|---:|
| 100% | 0% | 67.56% | 67.56% |
| 97.5% | 5% | 25.81% | 39.72% |
| 95% | 10% | 5.93% | **18.61%** |
| 90% | 20% | −0.13% | **3.66%** |
| 85% | 30% | −0.25% | 0.36% |

At 95% accuracy, the search using flags recovers 18.61% of the original variation. Without the flags, even the ideal method could recover at most 12.56%. At 90%, knowing when to abstain also helps, though 3.66% is still poor.

The flag tells us **which observations to trust**. It can permit an ordinary search to beat the upper limit for any model deprived of the flag. This is an unusually informative flag, perfect whenever it says a value is known. In a real chart, a reader's confidence might be wrong, errors could be correlated across visits, and observations could be missing because of illness. These calculations motivate testing whether uncertainty in a reading carries useful information. They do not establish that using a particular confidence score in a model would help.

### Calculation for flagged readings

Each candidate coefficient uses the subset of context patients with every relevant sign recorded. A candidate of order $j$ has $L_j\sim\operatorname{Binomial}(n,r^j)$ such observations. Conditional on this number the true score follows the fully observed law at strength $\delta$ and a competing score is fair. The score calculation on different subsets can use different people. The estimator does not get the probability $r$. It counts the actual complete observations for the product it is scoring.

For a new patient the model gives a product zero contribution if any constituent is unknown. These product features are still orthogonal because the underlying signs are fair and the flags independent of the state. Their mean squares are now $r^j$. In the expression for the broad search, multiply each order's contribution by $r^j$ and average its binomial terms over $L_j$ using the corresponding number of patients in $u_j$. Use the full strength in the first term. This calculation uses only marginal count distributions, so it does not assume that two subsets have independent counts.

The [flagged calculation](../scripts/estimator_lab/missing_clues.py) sums the two binomial distributions numerically. It discards distant tails using Hoeffding's inequality with a nominal bound of $10^{-26}$ on each discarded probability. Numerical roundoff is larger than this tail tolerance. The [direct search](../oci/representation_lab/sign_search.py) accepts missing values as `NaN` and takes zero as the contribution of an unobserved product. Genuine signs must use −1 and +1.

## Checks and use

[Tests](../tests/test_sign_efficiency.py) enumerate every possible sign record and observed contrast for small examples. They compare posterior expectations with the two bounds and the finite-sum calculation with the full product search. They also cover sign reversal, dependent competitors and the limiting case of a reading no better than chance.

~~~bash
python -m scripts.estimator_lab.sign_efficiency /tmp/trait_accuracy.csv
python -m scripts.estimator_lab.missing_clues /tmp/marked_guesses.csv
pytest -q tests/test_sign_efficiency.py
~~~

Both CSVs use fractions. The first includes the optimal bounds. The state-level gains are in `lower`, `upper` and `fixed`. The state variance still accessible from the record is `retained`. The predicted spread under no effect appears in `null_sd`. In the broad search, `calibration` is the covariance of the true and predicted effects divided by the prediction variance, pooled over the experiment. The calculator assumes independent patients. Correlated signs, nonrandom assignment, selective documentation, soft readings and richer observations change what can be learned.
