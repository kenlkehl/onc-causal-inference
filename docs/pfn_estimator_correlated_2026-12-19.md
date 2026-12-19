# Can learned clinical characteristics be correlated?

An encoder might express a single finding as a combination of many numbers. Patient characteristics that tend to occur together create another difficulty. If we force the learned coordinates to be uncorrelated, we can spread a real measurement across coordinates even when all its information survives.

This experiment starts with a [learned neural reader](pfn_estimator_within_study_2026-12-19.md). The reader sees ordered subwords in dated notes. We reuse the **same** trained reader to compare two ways of orienting its outputs. The study estimator has no clinical feature names or labels in either version. All data here are synthetic development data.

## A diagnostic with privileged information

After the representation is complete, an independent [measurement test](../scripts/estimator_lab/measurement_probe.py) gets the recorded clinical measurements of the 4,096 context patients. It chooses the single most correlated coordinate for each component and fits a slope and intercept. On the 512 other patients it then applies the known combination of those measurements. An alternative uses all coordinates to reconstruct each measurement by ridge regression. We evaluate both against the simulated modifier signal, before applying endpoint-specific risks. Neither test can be used as the estimator. They require labels and knowledge of the mechanism, and the results never become patient features or training inputs.

Suppose $U_1,\ldots,U_k$ are independent centered unit-variance measurements observed through separate, independent noisy channels. Let $m_j=E(U_j\mid X_j)$. The best mean-square predictor of their product is $\prod_j m_j$. Its fraction of variance explained is

$$
E[(\prod_j m_j)^2]=\prod_j E[m_j^2]=\prod_j R_j^2 .
$$

Even 80% recovery of each component leaves about 51% of a three-way product. This identity illustrates the cost of losing information. It need not hold for correlated clinical variables, an imperfect probe or a saturating nonlinear interaction. A second cost arises if a new study has to find all the constituent directions before combining them.

## Learning directions without the clinical labels

[Whiten](../oci/note_learning/directions.py) the patient vectors within auxiliary studies. This makes the geometry of the fitting problem simple. The directions learned in this space are allowed to be correlated. For a trial with fair random assignment, let $Z$ denote the standardized vector, $Y$ the factual response and $A$ the treatment. For each trial, form two empirical association profiles across patients,

$$
E[ZY],\qquad E[Z(2A-1)Y].
$$

They correspond to the midpoint and half the treatment difference on the trial scale, up to standardization. We subtract group means and use disjoint reference patients for centering the outcomes. A constant response difference has no oriented signal. If one underlying measurement affects many independently generated responses, their profiles can repeatedly point in the same direction. The model never sees either counterfactual, the simulator's equation, an indicator of which variables are used, or the clinical measurements.

Across the 1,536 additional trials there are 3,072 profiles. Divide each by the larger of its length and $2.5\sqrt{p/n}$ to limit the influence of nearly empty trials relative to signal-rich ones. Here $p$ is the dimension after whitening and $n$ is the number of auxiliary patients contributing associations. Under a standardized independence null $\sqrt{p/n}$ is a rough noise scale. It is a choice of weight, with no use as a significance cutoff.

Stack the profiles as rows of $M$. Fit a [sparse dictionary](../oci/note_learning/correlated.py)

$$
\min_{B,D}\ \tfrac12\lVert M-BD\rVert_F^2+\lambda\sum_{i,j}|B_{ij}|,\qquad \lVert D_{j,:}\rVert_2=1 .
$$

A row of $D$ is a possible clinical direction. The coefficient matrix $B$ lets one trial draw on several directions. We start from the [orthogonal estimate](pfn_estimator_trial_axes_2026-12-19.md), alternate proximal steps on the coefficients with exact unit-vector updates, and discard directions receiving zero total coefficient. This optimization need not reach a global optimum. Correlated traits, confounding in the notes and limited auxiliary diversity can yield several equivalent explanations. A new patient only needs the fitted projection and the [local language branch](pfn_estimator_additional_2026-12-19.md).

## Does the change help?

We selected a more strongly regularized fit from four exploratory versions on breast and liver histories. It retained 64 of 80 proposed directions using $\lambda=.35$. The orthogonal comparator has 48. At fixed capacity of 48, allowing correlation also improved the single-coordinate measurements in the first two populations. All variants have an additional 64 local directions.

Each entry is $R^2$ of the privileged diagnostic. The three columns describe the kidney function × performance status signal, triage calls × weight change, and a cancer-specific measurement × note count × hemoglobin. The interactions are passed through a smooth saturation function. The repeated structured summary was omitted throughout.

| Histories and probe | Kidney × performance | Timing | Three-way |
|---|---:|---:|---:|
| First two, one coordinate per component, orthogonal | .16 | −.09 | .08 |
| First two, one per component, 48 correlated directions | .56 | .19 | .12 |
| First two, one per component, selected correlated fit | .66 | .39 | .12 |
| First two, all coordinates, selected correlated fit | .72 | .39 | .45 |
| Four additional populations, one per component, selected correlated fit | .51 | .48 | .11 |
| Four additional populations, all coordinates, selected correlated fit | .60 | .50 | .38 |

A gain in the privileged diagnostic does not show treatment-effect recovery. Orienting the representation makes certain interactions easier to search for. A new study can still have weak signal or inadequate overlap, and the three-way result leaves much to improve.

The study-specific branch also loses some measurements during compression. In a [separate diagnostic](../scripts/estimator_lab/input_signal.py), a single learned vocabulary unit in the testicular cancer cohort captured .999 of the variance in the local component of the three-way term. After combining measurement channels the best unit captured .943. After compressing the full vocabulary the best single local coordinate captured only .029. On rectal cancer histories the respective values were 1.000, .972 and .892. These examples use the context labels only to quantify what survived at each stage. The same vocabulary unit need not be selected before and after a transformation.

## Treatment predictions on the first two populations

The treatment learner sees only the clinical representation on each side of the split and factual treatment and responses in the context. For the same ten development studies per endpoint, the table gives the reduction in squared error of centered patient effects and three RMSEs. The panel includes two null studies per endpoint. Binary errors are percentage points. Continuous errors are in reference noise units. RMST errors are percentages of each study horizon.

| Endpoint | Reader | Personalization gain | CATE | Average effect | Arm means |
|---|---|---:|---:|---:|---:|
| Binary | Orthogonal | 22.2% | 6.60 | 2.27 | 12.36 |
| | Correlated | 25.3% | 6.47 | 2.24 | 12.02 |
| | Hybrid reference | 41.1% | 5.74 | 1.97 | 9.24 |
| Continuous | Orthogonal | 23.1% | .24 | .09 | .56 |
| | Correlated | 34.6% | .22 | .08 | .55 |
| | Hybrid reference | 47.8% | .19 | .05 | .37 |
| RMST | Orthogonal | 19.8% | 7.94 | 2.00 | 11.11 |
| | Correlated | 39.1% | 6.93 | 1.78 | 10.64 |
| | Hybrid reference | 43.0% | 6.69 | 1.64 | 8.29 |

With the correlated directions, the kidney × performance, timing and three-way scenarios respectively showed 1%, 9% and −1% gain in binary studies, 19%, 17% and −0.5% for continuous endpoints, and 28%, 41% and 2% for RMST. An informative representation helps even if the clinical features are unnamed. It does not remove the difficulty of discovering weak interactions from factual outcomes. The differences in mechanisms and scales across a few cases do not support a general ranking of endpoints.

## Does the learned reader need the writer's exact phrases?

The [wording stress test](pfn_estimator_local_terms_2026-12-19.md) uses the same histories twice. Both conditions omit the repeated summary of the synthetic facts. The second condition deletes sentences that match the wording requested from the writer about eight disease findings. The deletion uses the generation instructions. Neither reader receives the instructions. Losing a sentence can mean losing the only report of a finding.

We compared the learned reader with the hybrid reference on the same six cancer populations. Each supplied 4,096 context patients and 512 other patients. Five mechanisms per endpoint and population give 30 paired cases per row. The gain is the reduction in squared error of **centered** treatment differences relative to giving everyone a common effect. The next three errors are for individual treatment differences, average treatment differences and the two arm means. The last column gives the root mean square of the average prediction errors within arm and predicted outcome decile. Ties stay together. These calibration errors compare with the known conditional means in the simulation.

| Endpoint | Text | Reader | Gain | CATE | Average | Arm means | Calibration |
|---|---|---|---:|---:|---:|---:|---:|
| Binary | Usual | Learned | 18.3% | 7.47 | 2.33 | 12.98 | 2.60 |
| | | Hybrid | 35.2% | 6.68 | 2.15 | 9.48 | 2.23 |
| | Indirect | Learned | 8.2% | 7.88 | 2.33 | 14.56 | 2.82 |
| | | Hybrid | 11.6% | 7.71 | 2.24 | 13.21 | 2.59 |
| Continuous | Usual | Learned | 28.9% | .26 | .09 | .61 | .10 |
| | | Hybrid | 52.8% | .21 | .07 | .38 | .08 |
| | Indirect | Learned | 16.6% | .28 | .09 | .70 | .12 |
| | | Hybrid | 17.3% | .28 | .08 | .60 | .10 |
| RMST | Usual | Learned | 34.2% | 8.40 | 2.07 | 11.49 | 2.46 |
| | | Hybrid | 43.3% | 7.74 | 1.70 | 8.58 | 2.48 |
| | Indirect | Learned | 23.5% | 9.03 | 2.11 | 12.78 | 2.66 |
| | | Hybrid | 20.7% | 9.13 | 1.88 | 11.66 | 2.61 |

The hybrid does much better with the usual wording. When that wording is removed, the hybrid's advantage in personalization shrinks or disappears. It still estimates absolute arm means and average effects more accurately. The four populations we put aside when choosing the dictionary show the same general pattern. With indirect clues the learned and hybrid gains are 9.9% and 12.2% in binary studies, 18.6% and 18.1% in continuous studies and 23.8% and 21.1% in RMST studies. A small difference between two methods on four populations is weak evidence for their relative ranking.

**Three-way interactions remain difficult.** Under the usual wording, the learned reader's gains on the three-way term were −1.0%, 0.0% and 3.5% for binary, continuous and RMST. The corresponding results for the two-way kidney function and performance status term were 25%, 41% and 46%. This is a difference between specific mechanisms. They differ in signal strength, measurement quality and frequency as well as interaction order.

The results support pursuing a learned representation while retaining the hybrid as a useful comparator. The two readers differ in many ways. This comparison cannot isolate the contribution of any individual rule, nor can it establish performance on notes written outside this simulator. It used the BF16 development feature cache. The [separate portable check](pfn_estimator_learned_inference_2026-12-19.md) describes the FP32 implementation.

## Reproduction

Prepare the [within-study reader](pfn_estimator_within_study_2026-12-19.md), its [frozen note states](pfn_estimator_dated_2026-12-19.md) and [additional measurements](pfn_estimator_additional_2026-12-19.md). Use fresh directories for each experiment.

~~~bash
base=lab/neural/relative
python -m scripts.estimator_lab.trial_summary "$base/best.pt" lab/events/relative "$base/summary.npz"
python -m scripts.estimator_lab.correlated_traits "$base/summary.npz" "$base/values" \
    lab/neural/dirTight {0..5} --count 80 --penalty .35
python -m scripts.estimator_lab.measurement_probe lab/probe {0..5} \
    --readers dirTight/learned_fusion p2additive/learned_fusion
python -m scripts.estimator_lab.input_signal lab/first_terms {0..5}
base=lab/neural/dirTight
python -m scripts.estimator_lab.neural_panel "$base/values" "$base/scores" {0..5} \
    --groups develop indirect --views learned_fusion --reference
python -m scripts.estimator_lab.neural_panel "$base/values" "$base/scores" {0..5} \
    --groups develop indirect --views learned_fusion --reference --report "$base/results"
~~~

The other dictionary fits use 48, 64 or 96 proposed directions and the default penalty of .19. Only 91 directions were active for the last fit.
