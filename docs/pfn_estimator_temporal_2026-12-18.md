# When repeated observations reveal a treatment interaction

A patient's last snapshot can contain all the relevant information and still be very hard to use. Suppose a large encoder spreads each clinical characteristic over many coordinates. Its measurements are consistent across visits. One way to learn the hidden directions is to look for combinations of inputs that persist for different amounts of time. This requires no name for a characteristic, and no treatment or outcome labels.

## What the experiment showed

I generated a randomized study of 20,000 patients. Depending on three hidden characteristics jointly, treatment either raises the event probability by 5 percentage points or lowers it by 5. Each patient contributes a single observed outcome. Readers have to infer the three characteristics from a dense vector of 32 numbers and the noisy treatment responses. A new patient has **one pretreatment vector**, even when the study patients have longitudinal data.

The table shows the fraction of squared treatment-effect error removed relative to always predicting zero. All readers use the same exhaustive search of the signs of up to three coordinates. The last column is a measurement reference in which the study has access to the 32 individual characteristics but still needs to discover the interaction. No predictor gets to see a patient's true benefit.

| Visits for each study patient | Last mixed vector | Learned from time, distinct persistence | Learned from time, similar persistence | Learned from time, identical persistence | Direct measurements, distinct case |
|---:|---:|---:|---:|---:|---:|
| 2 | −0.5% | 22.5% | −0.5% | −1.0% | 96.8% |
| 8 | −0.2% | **63.3%** | 7.1% | −0.7% | 97.1% |
| 20 | −0.6% | **77.2%** | 27.6% | −0.5% | 96.3% |

For each row the snapshot column is for the distinct-persistence condition. The three conditions share random inputs within each replicate. Sixty-four independent populations per condition each supply eight randomized tasks sharing those population measurements. Each task is fitted on its own. The simulation standard errors for the three distinct-persistence results are approximately 1.2, 1.2 and 0.7 percentage points, calculated over populations. The benefit evaluation uses 2,048 new patients per population. Each nonzero task has a paired comparison with no benefit using the same random numbers.

This experiment tests whether the representation carries usable information. Its trial, simple search and symmetric binary effect have a precise mathematical interpretation. An observational model has additional work to do. In particular, an informative measurement can still leave [residual confounding](pfn_estimator_measurement_2026-12-18.md).

## What makes discovery possible

Let the 32 independent hidden characteristics be stationary standard Gaussian processes. At spacing one, source $j$ evolves as

$$
 S_{t+1,j}=\rho_j S_{t,j}+\sqrt{1-\rho_j^2}\,\varepsilon_{t+1,j},
 \qquad \varepsilon_{t+1,j}\sim N(0,1).
$$

A fixed unknown matrix mixes the characteristics into a vector $X_t=A S_t$. A single observation has covariance $C_0=AA^\top$. If $A$ is a rotation, every choice gives the same distribution. That is what makes the [one-visit example](pfn_estimator_geometry_2026-12-18.md) so difficult. A second observation adds a different matrix

$$
 C_1=E(X_t X_{t+1}^\top)=A\operatorname{diag}(\rho_1,\ldots,\rho_d)A^\top.
$$

For a nonsingular mixing matrix, first whiten $C_0$, then diagonalize the symmetrized, whitened $C_1$. In population, when the $\rho_j$ are all different, this recovers the individual coordinates up to sign and permutation. A search over all signs of coefficients and all subsets does not need to resolve either ambiguity. This approach is related to [AMUSE](https://search.r-project.org/CRAN/refmans/JADE/help/AMUSE.html) and [second-order blind identification](https://pmc.ncbi.nlm.nih.gov/articles/PMC9540980/).

The distinct condition has equally spaced $\rho_j$ from 0.04 through 0.96. The similar condition compresses those values into 0.6588 through 0.8612. Equal persistence at 0.5 is a negative control. In the Gaussian equal-persistence case every combination has the same time dependence. The **whole sequence** is invariant to rotation. Extra visits before the last then give no information about the axes beyond the last measurement and observed response. This is a property of the example. Other information such as a non-Gaussian distribution, additional modalities or language can break the symmetry.

### Why similar rates are difficult

Work in the hidden source coordinates for analysis. Let the empirical covariance and symmetrized lag matrix there be $I+F$ and $D+E$ respectively, with $D=\operatorname{diag}(\rho_j)$. For a Euclidean unit vector $v$ solving $(D+E)v=\lambda(I+F)v$, project the equality $(D-\lambda I)v=(\lambda F-E)v$ onto all coordinates except $j$. Whenever the denominator is positive,

$$
 \sin\angle(v,e_j)\le
 \frac{\|E\|_{\rm op}+|\lambda|\|F\|_{\rm op}}{\min_{k\ne j}|\rho_k-\lambda|}.
$$

Small gaps amplify errors in the sample matrices. Close dates on a copied note or many redundant encoder dimensions need not identify additional clinical factors. The [representation-quality calculation](pfn_estimator_transfer_bound_2026-12-18.md) gives a separate sufficient condition for a dictionary pretrained independently of the trial.

## A measurement check independent of treatment

With 4,096 context patients, eight visits and 32 characteristics, compare estimated directions with their closest one-to-one hidden matches after fitting. Only this diagnostic resolves signs and permutations using the simulated mixing matrix. The third column averages agreement scores over all triples on 4,096 separate patients. Scores are +1 when their product of signs agrees and −1 otherwise.

| Observation condition | Mean absolute direction cosine | Mean triple score |
|---|---:|---:|
| Distinct persistence | 0.979 | 0.683 |
| Gaps of 1 to 3 chosen independently | 0.940 | 0.538 |
| Additional independent noise with SD 0.3 | 0.972 | 0.445 |
| Similar persistence | 0.807 | 0.227 |
| Identical persistence | 0.402 | 0.018 |

A high cosine can coexist with a noisy estimate of the trait itself. Repeated visits help learn the basis, yet a noisy single observation of a new patient remains noisy. Each row averages 32 draws. These numbers cannot be compared directly to the regression scores above.

## Implementation and limits

The [temporal reader](../oci/estimator_lab/temporal.py) sorts each patient's observations, averages vectors with tied times, and equally weights patients who have at least two distinct visits. It estimates $C_0$ from both endpoints of every adjacent pair and $C_1$ from their symmetrized product. It discards directions with almost no variance. A single measurement is enough for a new patient's current state. Optional outputs include the mean and the change from first to last. This is a separate input option from the model that learns the timing of documentation topics directly from raw text.

The reader assumes a common embedding space across visits and patients. It learns average persistence over **observed adjacent visits**. Under independent random gaps $\Delta$, the ideal diagonal entries become $E(\rho_j^\Delta)$. Observation times that depend on health, missing records, nonlinear changes in embedding space and unequal clinical trajectories can all invalidate the simple argument. There is no guarantee that an eigenvector of a clinical note embedding represents a single clinical trait.

## Reproduction

Run from the repository root with an empty local output directory. The [search](../scripts/estimator_lab/trajectory_search.py) uses one score per patient, formed from randomized treatment and the observed event. The [measurement diagnostic](../scripts/estimator_lab/trajectory_panel.py) never passes alignment to that search.

~~~bash
mkdir -p lab
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.estimator_lab.trajectory_panel lab/trajectory_32.csv
python -m scripts.estimator_lab.trajectory_search 0 --case spread short tied irregular noisy
~~~
