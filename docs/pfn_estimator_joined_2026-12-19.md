# When two data sources measure the same quantity

A person's notes and serial blood tests may both carry information about a change in health. If we put the two readings side by side, a learner must decide that they measure the same underlying quantity before using them to predict a treatment interaction. This experiment tries learning that combination once, from other patients.

## What a second measurement could buy us

Start with a hypothetical clinical quantity $Z$ of variance one. We have two readings, each equal to the truth plus independent-of-truth noise with variance $\sigma^2$. Imagine $Z$ and the errors are jointly Gaussian, and the noise correlation between the readings is $\rho$. One measurement has precision $s=1/\sigma^2$. For two equally precise measurements the effective precision is $2s/(1+\rho)$, because the average has noise variance $\sigma^2(1+\rho)/2$. For precision $p$ the fraction of signal variance recovered by the conditional mean is $p/(1+p)$.

Suppose a treatment difference depends on the product of three **independent, centered** quantities like this one. Suppose also that the errors affecting one quantity are independent of those affecting the other two. Then the prediction of the product is the product of its three predictions. The variances multiply too. If each factor has recovered fraction $r$, the best fraction for the interaction is $r^3$. This assumes we already know which variables matter and have infinite data to fit their effects.

| Measurements | Fraction recovered for one factor | For the product of three |
|---|---:|---:|
| Single source | 70% | 34% |
| Two sources with error correlation .8 | 72% | 38% |
| Two sources with independent errors | 82% | 56% |
| Exact copies | 70% | 34% |

That is a reason to seek **independent evidence** even after learning a fairly accurate measurement. Repeating a result inside a note can add little if the original measurement is already present in the lab stream. These numbers are mathematical examples. The correlation of clinical errors and the reliability of any particular human measurement in this project have not been established.

## A reason to combine embeddings before looking for interactions

Let $Z$ contain several latent states and let $X=BZ+\eta$ be the concatenated representations from notes and measurements. Assume joint Gaussian variables of mean zero and errors independent of the states. Let $\Sigma_X$ and $\Sigma_Z$ be the covariance matrices and suppose $\Sigma_X$ is invertible. Then

$$
m=E[Z\mid X]=\Sigma_Z B^T\Sigma_X^{-1}X,\qquad
V=\operatorname{Var}(Z\mid X)=\Sigma_Z-\Sigma_Z B^T\Sigma_X^{-1}B\Sigma_Z.
$$

For an interaction of three states, the optimal conditional prediction is

$$
E[Z_iZ_jZ_k\mid X]=m_i m_j m_k+m_i V_{jk}+m_j V_{ik}+m_k V_{ij}.
$$

This follows by expanding around $m$ and using the zero third central moment of a conditional Gaussian. Even if the underlying effect is a pure product, the predictive relationship can include lower-order terms when errors are correlated. Under these hypotheses the optimal prediction of any polynomial of degree up to three remains a polynomial of degree up to three in the conditional means. The result describes the prediction of an existing treatment effect. Unrecorded confounding can still prevent us from estimating such a relationship from observed treatment choices. The [measurement example](pfn_estimator_measurement_2026-12-18.md) shows how.

How could we find useful directions without knowing $B$, the states or the measurements? Consider auxiliary trial scores $R_j$ with $E[R_j\mid Z,X]=b_j^T Z$. Midpoint and contrast scores based on [randomized observed outcomes](pfn_estimator_parallel_2026-12-19.md) are two possible examples. With $U=\Sigma_X^{-1/2}X$,

$$
\operatorname{Cov}(U,R_j)=\Sigma_X^{-1/2} B\Sigma_Z b_j.
$$

Write $D=\Sigma_X^{-1/2} B\Sigma_Z$. Then $D^T U=m$. A collection of auxiliary effects involving a few states each gives sparse combinations of the **same directions** that would estimate the states from both noisy sources. A dictionary fit to response associations can therefore recover useful features without naming them. Unlike the Gaussian conditional formulas, this covariance calculation only requires the linear moment assumptions. It gives a motivation for the learning objective. It does not guarantee unique identification of the columns of $D$. Correlated latent states, narrow task distributions, nonlinear responses and limited data can all interfere.

## Experiment

Use the [larger neural text reader](pfn_estimator_parallel_2026-12-19.md) and the [numeric reader](pfn_estimator_series_2026-12-19.md). Each has a 128-dimensional intermediate representation. Preserve patient identity only for joining the two matrices. Generate 3,072 **additional** randomized studies on the same 84,945 synthetic training patients. Each instance supplies one observed arm and response. The breadth of repeated experiments is an artificial pretraining advantage. A 5% sample supplies the response centering constants.

Fit up to 80 [correlated directions](pfn_estimator_correlated_2026-12-19.md) on the remaining training patients using a penalty of .31. Then use the same 64 local text directions as the larger text model. Compare three sets of features on the six development cancer populations, using the same fitted treatment estimator.

| Input | Shared measurements | Total including local text |
|---|---:|---:|
| Larger text alone | 80 | 144 |
| Both modalities side by side | 80 + 64 | 208 |
| Both, learned jointly from outcomes | 80 | 144 |

In the practical experiment the auxiliary outcomes can be nonlinear and the clinical factors can be dependent. The joint fit sees new auxiliary outcome draws and has a different capacity from the side-by-side version. Any gain could come from those differences as well as the choice of projection. The three measurement designs use the same clinical histories, treatment assignments and observed study outcomes. Scores under each design use no extra trial observations from the development patients.

## Reproduction

Prepare the two readers, cached patient representations and their auxiliary records following the linked experiments. Keep the benchmark conditions in separate folders. These [tests](../tests/test_estimator_joined.py) cover patient matching, the conditional moment formulas and a randomized example with two noisy readings per latent state.

~~~bash
python -u -m scripts.estimator_lab.chart_trials lab/chart_tasks/joined.npz --tasks 3072 --seed 239169107
python -u -m scripts.estimator_lab.joined_read lab/neural/jointMap
python -u -m scripts.estimator_lab.neural_information lab/neural/jointMap_probe {0..5} --models jointMap --groups develop indirect --views learned_basis learned_fusion
python -u -m scripts.estimator_lab.measurement_probe lab/measurement_probe/jointMap {0..5} --readers jointMap/learned_fusion
python -u -m scripts.estimator_lab.neural_panel lab/neural/jointMap/values lab/neural/jointMap/scores {0..5} --groups develop indirect --views learned_fusion --reference
python -u -m scripts.estimator_lab.neural_panel lab/neural/jointMap/values lab/neural/jointMap/scores {0..5} --groups develop indirect --views learned_fusion --reference --report lab/neural/jointMap/six
~~~
