# Can an estimator learn useful directions inside a dense clinical encoding?

**Yes, under an important condition.** If a fixed encoder preserves the information through linear mixing, historical outcomes can supply an orientation that applies to new patients. Even an expansion from 64 columns to 500 can give the same features to a downstream treatment model. There is no need to request the names or clinical roles of those features. The required historical data, stability of the representation and remaining measurement error matter.

## Why a rotation creates a problem

A product of three measurements can become a sum of many products after an arbitrary linear map. The data may contain exactly as much information, yet a small patient cohort can no longer tell which combination is relevant. The [sample size comparison](pfn_estimator_population_2026-12-19.md) illustrates this by changing only the coordinate system given to a learner. There are limits to what a study can reveal about an unknown rotation by itself. The [information analysis](pfn_estimator_geometry_2026-12-18.md) gives an example where patient covariates are spherically symmetric.

Here the additional information comes from *other populations*. We exploit the possibility that several different questions about past patients depend on a recurring set of quantities that will also be useful in future studies. No prior question has to ask about the specific treatment that is being evaluated next.

## Evidence supplied to the learner

The [frozen note encoder](../research_models/learned_history/README.md) supplies 64 shared, learned features for each person. The [experiment](../scripts/estimator_lab/recode_records.py) generates four views. All have the same 23,488 historical people in 15 auxiliary cohorts and the same 23,552 people from six development cohorts. The original note encoder and its projection have already used other synthetic questions on these auxiliary people. The target and auxiliary cohorts have different cancers.

| View | Input columns | How the representation was made |
|---|---:|---|
| Original | 64 | The 64 shared text features |
| Expanded | 500 | Stretch the 64 features by factors between .35 and 2.8 and distribute them over 500 dimensions using an unknown orthogonal matrix |
| Extra noise dimensions | 500 | Add 436 independent Gaussian noise coordinates with standard deviation .60 to the original features and rotate the whole vector |
| Nonlinear and noisy | 500 | Spread 64 features across the 500 coordinates, multiply by 2.2, take the hyperbolic tangent and add independent noise with standard deviation .18 |

The transform is fixed across the auxiliary and target populations within a condition. Only the supplied embeddings and the observed auxiliary trial responses enter the [fitting procedure](../scripts/estimator_lab/recode_fit.py). It never receives a mixing matrix or an example with two different encodings of the same person. Separate calls fit the four maps independently. The original encoding is used for comparison.

Each historical person supplies one treatment assignment and one observed response in each of 3,072 distinct synthetic trials with independent fair assignment. We use different trials from those used to train the selected text encoder and its original projection. We set aside 1,175 historical people to estimate an endpoint location per trial, then use the other 22,313 to estimate associations. This is a **strong supervision condition**. Real-world patients usually do not participate in thousands of independent trials. The matching across trials here is artificial, even though only a single factual response is seen within each trial. This experiment cannot establish that applying the approach to ordinary observational records would work.

## Math behind the invariance

Let $X$ be the historical embedding matrix after subtracting a cohort-specific mean. Choose a whitening matrix $W$ on its nonzero directions so $Z=XW$ has $Z^\top Z/n=I$. Let $Y$ have two columns for each historical trial, one for the observed outcome and one for that outcome multiplied by the assignment sign. After subtracting a reference mean, multiplying by $2A-1$ targets half the treatment difference under fair randomization. Subtract within-cohort means and scale the resulting columns. Compute

$$
 M=Y^\top Z/n.
$$

Each row of $M$ describes a trial's linear association with the whitened patient records. Rescale each row to unit norm with a lower bound on the denominator of $2.5\sqrt{\operatorname{rank}(X)/n}$ so very weak rows do not receive full weight. Learn up to 64 unit directions $D$ in whitened space with sparse coefficients $B$ for each question by minimizing

$$
 \tfrac12\|M-BD\|_F^2+.23\|B\|_1.
$$

Here $M$ denotes the rescaled matrix. Several questions can use a common direction, or correlated directions. Previous [dictionary experiments](pfn_estimator_correlated_2026-12-19.md) use the same objective. This problem can have multiple solutions, and a random initialization in feature coordinates can depend on the input rotation.

### Use the same start for the same observations

Suppose the encoder representation is replaced by $X'=XL$, with no loss of rank on the centered training data. Both whitened matrices then span the same subspace of people. Consequently $Z'=ZR$ for some orthogonal $R$ and $M'=MR$. Distances and row norms of $M$ are unchanged.

For a leading singular subspace $M=U\Sigma V^\top+\cdots$, form a fixed random probe matrix $P$ in the **space of prior questions**. Define

$$
 Q=V\,\operatorname{polar}(U^\top P).
$$

The polar factor of a nonsingular square matrix is the nearest orthogonal matrix. Assuming the leading subspace is separated from the remaining singular spectrum, another valid choice of leading singular vectors has $U'=UH$ and $V'=R^\top VH$ for an orthogonal $H$ within tied singular subspaces. The polar factor transforms by $H^\top$, so $Q'=R^\top Q$ and $M'Q'=MQ$. This also removes arbitrary sign changes of the singular vectors.

The [orientation algorithm](../oci/learned_axes/task_orientation.py) uses this identical matrix in both problems to initialize the same rotation. Each subsequent sparse coefficient step depends only on $MD^\top$ and $DD^\top$. Each direction update uses combinations of rows of $M$ and $D$, followed by normalization. By induction $D'=DR$ at every step. A new patient receives the same final coordinates $zD^\top$ provided the patient's centered measurement lies in the source span and the same coding applies. The [unit tests](../tests/test_estimator_orientation.py) include a nonsquare embedding, a constant shift and equal singular values inside the leading subspace.

This argument requires adequate numerical rank, a fixed ordering of historical questions and a nonsingular probe projection. The expansion condition satisfies them. It does not cover new noise dimensions, nonlinearity, a different map in the new hospital or a feature never represented in the auxiliary people. It guarantees insensitivity to the encoding under those conditions. It says nothing about whether the directions are clinically sufficient.

## Check on historical and new cancer populations

The two clean representations retained 64 dimensions. Fitting them separately produced a root mean square discrepancy of $1.23\times10^{-13}$ across the 64 learned coordinates of the 23,552 target people. The largest absolute deviation was $3.72\times10^{-12}$. The projection with irrelevant dimensions retained 62 directions. The nonlinear one retained 63.

The treatment comparison uses a fixed [five-update neural estimator](pfn_estimator_iterations_2026-12-19.md). It has no knowledge of the encoding condition, original measurements, prior trials or simulated mechanisms. Each context size has the same 3,072 query patients and 12 different study designs, crossing outcomes, assignment and effect orders as in the [sample size comparison](pfn_estimator_population_2026-12-19.md). A supplementary independent component analysis applies whitening and 24 symmetric updates to the 64 rotated features using only the new study's context. The estimator always receives the resulting columns directly. There is one common group of patients reused across all these studies.

## Results on the treatment task

**The learned map recovered almost all of the performance lost to recoding. Substantial error remains relative to having the original clinical measurements.** At 20,480 context patients, binary personalization gain was 30.1% with the encoder's shared features, 15.4% after an unknown rotation and 30.3% with the historical map after expansion to 500 dimensions. The whole procedure uses one observed response per participant in each of a very large number of historical trials. [A separate comparison](pfn_estimator_anchor_budget_2026-12-19.md) varies the number of responses revealed to the map.

Here gain is percentage reduction in squared error for **within-study variation** in benefit, compared with a common benefit. Center both estimates and truth separately within each study. Each cell uses 120 cases, including null and constant effects. The 12 designs share patients. Differences of a few points should be treated cautiously.

| Representation | Binary | Continuous | RMST |
|---|---:|---:|---:|
| | **4,096 patients** | | |
| Shared | 18.3 | 28.8 | 27.4 |
| Rotated | 5.2 | 12.5 | 9.3 |
| Independent components on rotation | 5.7 | 14.7 | 10.7 |
| Historical map on expansion | 18.4 | 29.3 | 28.1 |
| Historical map with extra noise dimensions | 19.3 | 28.7 | 27.2 |
| Historical map on noisy nonlinear input | 19.8 | 28.1 | 26.2 |
| Direct clinical measurements | 47.3 | 62.9 | 60.5 |
| | **20,480 patients** | | |
| Shared | 30.1 | 32.1 | 33.9 |
| Rotated | 15.4 | 19.2 | 18.7 |
| Independent components on rotation | 20.0 | 24.8 | 24.1 |
| Historical map on expansion | 30.3 | 32.7 | 34.3 |
| Historical map with extra noise dimensions | 29.8 | 32.3 | 33.8 |
| Historical map on noisy nonlinear input | 29.1 | 31.6 | 33.1 |
| Direct clinical measurements | 64.8 | 67.9 | 68.4 |

The largest absolute difference in a per-case metric stored before taking square roots or ratios was below $3\times 10^{-11}$ between the historical map on the original 64 columns and the map on their 500-dimensional linear expansion. The extra noise and nonlinear tests have **no such guarantee**. They each use a single distortion, shared between the historical and new patients. Transfer across independently changing encoders is a different problem.

### Absolute errors and calibration

Use 20,480 context patients. CATE and ATE are errors in patient benefit and average benefit respectively. Arm error compares both predicted means to the generating means, with equal weight. The last two columns compare predicted and actual conditional means within up to ten groups of similar predictions per arm. All are root mean squared errors. Units are percentage points for binary, reference noise units for continuous and percentage points of the horizon for RMST.

| Endpoint | Representation | CATE | ATE | Arms | Control calibration | Treated calibration |
|---|---|---:|---:|---:|---:|---:|
| Binary | Rotated | 5.54 | 1.60 | 4.60 | 1.16 | 1.18 |
| | Historical map on expansion | 5.02 | 1.42 | 4.13 | 1.06 | 1.09 |
| | Historical map on noisy nonlinear input | 5.07 | 1.46 | 4.18 | 1.05 | 1.11 |
| | Direct | 3.54 | .90 | 2.56 | 1.05 | 1.06 |
| Continuous | Rotated | .243 | .059 | .193 | .042 | .044 |
| | Historical map on expansion | .221 | .051 | .178 | .035 | .039 |
| | Historical map on noisy nonlinear input | .224 | .054 | .180 | .035 | .039 |
| | Direct | .159 | .056 | .103 | .041 | .046 |
| RMST | Rotated | 5.39 | 1.45 | 4.40 | .99 | 1.07 |
| | Historical map on expansion | 4.85 | 1.29 | 3.97 | .84 | .96 |
| | Historical map on noisy nonlinear input | 4.89 | 1.32 | 4.03 | .84 | .96 |
| | Direct | 3.29 | .56 | 2.26 | .78 | .82 |

For the expansion, the within-study calibration slopes of the two predicted means were 1.08 and 1.08 (binary), 1.09 and 1.09 (continuous), and 1.09 and 1.07 (RMST). Patient risk predictions were slightly compressed in these studies. A small calibration error in groups does not guarantee accuracy for individuals.

### The interaction itself is still difficult

Restrict the comparison to three-way mechanisms. In 24 binary cases, gain was −2.6% at 4,096 context patients and +9.2% at 20,480 for the historical map on linearly expanded input. With the direct measurements it was +14.3% and +34.8%. In the large studies the same two representations gave 14.5% and 46.8% on continuous outcomes, and 8.9% and 39.6% on RMST. Independent component analysis on the rotated features recovered 0.4%, 5.7% and 3.6% respectively. Preserving the geometry of a trained representation can help without recovering what the original notes or encoder omitted.

## Reproduction

With the [pooled panel](pfn_estimator_population_2026-12-19.md), auxiliary note states, 3,072 [parallel trial outcomes](pfn_estimator_parallel_2026-12-19.md) and initial learned regression available, run

~~~bash
python -u -m scripts.estimator_lab.recode_records lab/distributed/inputs
python -u -m scripts.estimator_lab.recode_fit lab/distributed/inputs lab/distributed/axes
python -u -m scripts.estimator_lab.recode_test lab/distributed/predictions {0..11}
python -u -m scripts.estimator_lab.recode_test lab/distributed/predictions {0..11} --report lab/distributed/summary
~~~

The `calibration.json` file contains dimensions and digests for the projections and target embeddings. It is a training record for the input transformation. Arm calibration with the clinical endpoints is scored separately.
