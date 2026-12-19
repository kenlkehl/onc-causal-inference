# Recovering treatment information from noisy repeated measurements

Repeated observations from many patients can help identify meaningful directions in a dense vector of unnamed features. A second problem remains. How certain can we be about an individual patient's value along those directions?

The [time-series experiment](pfn_estimator_temporal_2026-12-18.md) uses 20,000 randomized patients and 2,048 new patients. A patient's benefit is the product of three unobserved signs times an unknown magnitude and direction. Each underlying continuous measurement follows a Gaussian autoregression. The 32 measurements arrive together after a random rotation. The study patients have repeated measurements. The **new patients in this test have just one measurement each**. All methods that estimate the directions use observations alone. The interaction search sees one treatment and factual outcome per context patient.

At five points of benefit or harm the soft search recovered about **12%** of the underlying variation with noisy measurements, compared with **2%** for a hard threshold. When every variable had identical persistence, neither search could find useful directions. That last failure is a consequence of the rotational symmetry of this distribution.

## Why even a well-learned direction can fail

If an experiment estimates the direction of a measurement almost perfectly, the value measured along that direction can still be noisy. In a second experiment I added independent Gaussian error with standard deviation 0.30 to each coordinate and visit. I also tried varying the time between visits independently by one to three units. Here is how much squared treatment-effect error the original search removed.

| Visit count | Equally spaced | Irregular | Noisy |
|---:|---:|---:|---:|
| 2 | 22.5% | 6.9% | 0.3% |
| 8 | 63.3% | 47.1% | 2.3% |
| 20 | 77.2% | 67.3% | 3.5% |

To isolate the measurement limit, imagine the true rotation, interaction, sign and effect size are known. Write one latent coordinate as $Z\sim N(0,1)$ and the measurement as $X=Z+\epsilon$ with independent error variance $\sigma^2$. Since the mixing is orthogonal here, unmixing preserves the error law. The best predictor of one sign is

$$
 E[\operatorname{sign}Z\mid X=x]=
 2\Phi\bigl(x/(\sigma\sqrt{1+\sigma^2})\bigr)-1 .
$$

Its second moment equals the expected sign product of two independent draws from the same conditional distribution of $Z$ given $X$. Their marginal correlation is $1/(1+\sigma^2)$. For two standard Gaussian coordinates with correlation $r$, the half-planes defining opposite signs have total angular fraction $\arccos(r)/\pi$. Independence of the three factors gives an exact **upper limit** on the expected gain for a patient with one noisy snapshot.

$$
 \left[\frac{2}{\pi}\arcsin\bigl(1/(1+\sigma^2)\bigr)\right]^3
 \approx 40.44\%\quad(\sigma=0.30).
$$

This is the squared norm of the conditional mean of a unit-amplitude sign product. The lost 59.56% reflects uncertainty about this specific patient's true measurements. The rest can still be lost when estimating the directions, locating one relevant combination among thousands, and estimating its magnitude. The upper limit refers to this Gaussian example and would change if the new patient also had a series of measurements.

### Accounting for uncertainty in a randomized trial

I evaluated a second search after seeing the difficulty with noisy measurements. It receives no noise level. It tries both sharp and smooth versions of each sign and averages evidence across all combinations of one, two and three features. A soft score gives less influence to a patient whose measurement is very near a boundary.

For a binary response $Y$ and independent fair treatment assignment $A$, the observable sign $H=(2A-1)(2Y-1)$ has conditional expectation equal to the risk difference. Even the baseline risk can vary with characteristics. Let $v$ be the values of one proposed product across the study, centered by its empirical mean. Define $D=\sum_i H_i v_i$ and $R=\sum_i v_i^2$. Under a constant treatment effect and independent patients, conditional on their observed features,

$$
 E[\exp(\alpha D-\alpha^2 R/2)]\le 1.
$$

Indeed the conditional means cancel after centering. Each summand in $D$ has range of length $2|v_i|$, so the inequality follows by applying the bounded-variable exponential moment bound to each one. The features must be chosen without access to the trial outcomes or assignments.

Averaging over $\alpha\sim N(0,s^2)$ gives a nonnegative statistic with expectation at most one under that null, an e-value. It has a closed form with a corresponding tilted coefficient mean.

$$
 E_{v,s}=\frac{\exp\left(s^2D^2/[2(1+s^2R)]\right)}{\sqrt{1+s^2R}},
 \qquad \hat\alpha_{v,s}=\frac{s^2D}{1+s^2R}.
$$

The program averages $E_{v,s}$ uniformly over the full set of products, transition widths and coefficient scales. This average retains the expectation bound even when candidates are correlated. Its chance to exceed 100 under the null is at most 1% by Markov's inequality in exact arithmetic. The corresponding estimate sums $E_{v,s}\hat\alpha_{v,s}v_{\rm new}$ with the same prior weights and divides by one plus the average e-value. This adds weight to a constant-effect option. Predictions are continuous even below the evidence threshold. The testing bound does not supply a confidence interval or an accuracy guarantee for the prediction.

The default estimator adds the training mean of $H$ to estimate a possibly nonzero average. For comparison to the original centered challenge I also measured performance with that intercept fixed to zero. I used transition widths 0, 0.18, 0.43 and 1 in observed standard deviation units, and coefficient scales 0.012, 0.032, 0.085 and 0.22. The calculation is analogous to model averaging with a quadratic log score. Its justification above uses the randomized design. Applying the same sign response to a confounded observational study would invalidate it.


## Results for the same study patients

Each cell uses 64 independent populations. For each population, eight separate treatment rules use the same underlying histories. Each of the eight fits sees only its own treatment assignments and responses. The two searches in this table both use the fact that the study-average effect is zero. The comparison is deliberately restricted to isolating the effect of the search.

| Eight visits, benefit of ±5 points | Hard search | Soft search | Change with 95% interval |
|---|---:|---:|---:|
| Widely separated persistence, regular visits | 63.3% | 66.6% | +3.25 [2.0, 4.6] |
| Widely separated persistence, random gaps | 47.1% | 52.8% | +5.7 [4.6, 6.9] |
| Widely separated persistence, noisy measurements | 2.3% | 11.9% | +9.5 [8.4, 10.7] |
| Persistence parameters close together | 7.1% | 16.6% | +9.6 [8.2, 11.1] |
| All persistence parameters equal | −0.6% | −0.3% | +0.3 [−0.1, 0.8] |

Changes are percentage points of error reduction. Intervals are paired bootstrap percentiles over populations. In regular, noiseless measurements with 20 visits the hard search did slightly better, 77.2% versus 75.1%. Giving weight to smooth transitions can reduce performance when the measurement and the true threshold are already very clear.

With noisy measurements and eight visits, estimating the study average too gave a 9.8% gain relative to assigning zero effect to everyone. The corresponding RMSE was 4.75 points versus 5.05 for the fitted average alone. With the average fixed to zero, the gain for the soft search ranged from −0.5% at ±2.5 points through 11.9% at ±5 points to 36.7% at ±10 points. This last figure approaches the 40.44% upper limit for these data. At zero effect, the soft search still produced 0.26 points of variation, compared with 0.35 for the hard search. None of the null trials reached the e-value threshold of 100. The trials share measurements across conditions, so a count of trials should not be interpreted as a count of independent experiments.

These results concern the dedicated randomized experiment. Unknown treatment selection or censoring requires a different analysis. The general estimator uses its own regression and neural combination rules on the learned features.

## Reproduction

~~~bash
mkdir -p lab
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.estimator_lab.trajectory_search 0 --case spread short tied irregular noisy
python -m scripts.estimator_lab.soft_trial 0 --visits 8 2 20
python -m scripts.estimator_lab.measurement_report lab/tables --times lab/temporal_search --soft lab/soft_temporal
~~~

The report checks the original search's full set of 960 matched nonzero-effect population results against the rerun before comparing predictions.
