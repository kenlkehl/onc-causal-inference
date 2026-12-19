# Can a study learn a distributed treatment contrast?

Some [poor binary predictions](pfn_estimator_information_2026-12-19.md) came from patient vectors that retained a lot of relevant information. The next question is whether a method can learn which direction matters with only one observed outcome per person.

## A finite-sample calculation

For one new study, write $A$ for the observed treatment, $Y$ for the observed response, $X$ for the pretreatment vector, $e(X)=P(A=1\mid X)$ and $m(X)=E(Y\mid X)$. Under consistency, conditional exchangeability and positivity the treatment contrast $\tau$ equals a conditional difference in observed means. The conditional response has the exact representation

$$
E[Y\mid X,A]=m(X)+(A-e(X))\tau(X).
$$

A residual regression consequently uses $r_i=A_i-\hat e_i$ and $u_i=Y_i-\hat m_i$, estimated using other patients. Both nuisance fits were made on the training portions of three stratified folds. In idealized randomized data with equal allocation, $E[r^2]=1/4$. Suppose the residual noise has variance $\sigma^2$, independent of the inputs. Assume a locally linear effect with prior expected variance $a^2\sigma^2$ across patients. For $p$ orthogonal standardized coordinates, an exactly balanced design $D^\top D=(n/4)I$, and a known scale, the posterior shrinkage in each direction is

$$
\frac{n a^2}{n a^2+4p}.
$$

For example, an effect SD of 0.135 and noise SD of 0.43 give $a$ about 0.31. At 1,500 patients and 252 interchangeable coordinates that multiplier is about 0.13. If the same information were concentrated in ten known directions it would be about 0.79. These are illustrative information calculations under the specified Gaussian model. They are **not** power estimates for the actual experiments. Learning which ten directions to use costs information. A chart encoder can help by making plausible directions easier to distinguish without consulting study outcomes.

## Learning from the observed data

Allow $\tau(X)=\alpha+X^\top\beta$. Project out the constant effect. With $w_i=r_i^2$ the resulting design and response are

$$D_i=r_i(X_i-\bar X_w)^\top,\qquad s=u-r\frac{r^\top u}{r^\top r}.$$

For a single proposed covariance shape, transform and scale $X$ so the average squared row norm over the context is one, before taking the weighted mean. Use a Gaussian working model with a flat prior on $\alpha$, $d\sigma^2/\sigma^2$ on the residual variance and $\beta\mid\sigma^2 \sim N(0,v\sigma^2 I)$, where $v=a^2$. Let $\lambda_j$ be the eigenvalues of $D^\top D$ and $b_j$ the projections of $D^\top s$ onto those eigenvectors. Integrating $\beta$ gives covariance $\sigma^2(I+v DD^\top)$ on the subspace perpendicular to $r$. The matrix determinant lemma and the inverse identity for a low-rank update give

$$
H=\sum_j\frac{v b_j^2}{1+v\lambda_j},\qquad
\log B_v=-\tfrac12\sum_j\log(1+v\lambda_j)
-\tfrac{n-1}{2}\log\left(1-\frac{H}{s^\top s}\right).
$$

$B_v$ compares a varying effect to a constant in this working model. The determinant term charges for searching over many directions. The posterior mean slope in direction $j$ is $v b_j/(1+v\lambda_j)$. Average over $a$ in $\{.05,.1,.2,.35,.6,1\}$ with equal prior mass, using the evidence to update their weights. The implementation absorbs the normalization of the design into $v$. [Tests](../tests/test_estimator_contrast_kernel.py) check the formula against direct integration in the patient coordinate system, including a design with more columns than patients.

## Candidate functions

The [study fit](../scripts/estimator_lab/contrast_kernel.py) uses the same context scaling, missing-value indicators and clipping as the information calculation. It considers four choices.

* **Dense** allows a coefficient in every direction. Replicating a group of correlated features gives their shared direction more prior variance.
* **Soft whitening** scales directions by $1/\sqrt{\lambda+0.1}$ using eigenvalues of the context feature covariance. It limits the influence of redundant directions while controlling amplification of low-variance directions.
* **One axis** averages over models supported by just one coordinate. Every available axis gets equal prior probability.
* **Source averaging** gives equal prior mass to using all coordinates and using one input channel. Divide the second half equally among the channels. The dense mixture averages the first two shapes. The larger mixture then splits its mass equally between this dense mixture and one-axis fits. A channel might be all the coordinates of one history encoder. There are no clinical variable names or roles.

An orthogonal change of basis of the processed features preserves predictions of the first two choices in exact arithmetic. Recomputing the input scaling and clipping after a rotation can change predictions. The axis prior deliberately gives up rotation invariance. It can do better if a strong signal has a concise representation. All these predictors can also miss an interaction that has no linear projection in the observed coordinates.

## Combining estimates and checking for harm

Use the same frozen two-arm prediction as the starting point in every condition. Center both the new and original contrast on their respective averages over the context. Blend the new centered contrast into the original with weight $0.2 B/(1+0.2B)$ and keep the original average level. Split the change symmetrically between the arms and clip to the outcome bounds. This is a heuristic. The alternative to the linear fit in the working likelihood is a constant contrast, whereas the existing estimator can itself personalize the treatment contrast.

The additional comparisons use $\sqrt{B}$ to temper the evidence, try the new variation on its own, or split the contrast correction $\delta$ between arms as $-\hat e\delta$ and $(1-\hat e)\delta$. The last version preserves the predicted factual mean under the estimated assignment probabilities before clipping. None of the choices guarantees improvement in arm calibration, average treatment effect or prediction for a different mix of patients.

The evidence calculation is exact in the stated Gaussian working model. Cross-fitted residuals are dependent and binary variance and censoring need not obey that model. With estimated nuisance functions the conditional expectation of $r(u-r\tau)$ is $(\hat e-e)[(\hat m-m)-(\hat e-e)\tau]$ when the validation row is independent of nuisance fitting. Both errors can matter under residual confounding. This is a development experiment. The six history examples already contributed to the diagnosis that motivated it.

## Results of the working evidence approach

Using the evidence for any heterogeneity to replace an existing predictor can make individual predictions worse. The three binary history studies improved in aggregate, while both pooled endpoints and the continuous histories suffered. This approach should not replace the existing predictor by default.

| Data | Fit | Patient effect RMSE | Average effect RMSE | Arm RMSE | Arm calibration | Personalization |
|---|---|---:|---:|---:|---:|---:|
| 27 binary | Frozen | 8.09 | 3.68 | 7.07 | 3.58 | 40.8% |
| 27 binary | Source mixture | 8.21 | 3.63 | 7.10 | 3.59 | 38.0% |
| 27 binary | Tempered mixture | 8.07 | 3.64 | 7.06 | 3.59 | 40.9% |
| 3 binary with histories | Frozen | 14.40 | 6.23 | 9.05 | 5.08 | 9.7% |
| 3 binary with histories | Source mixture | 13.37 | 6.00 | 8.65 | 5.03 | 23.5% |
| 3 binary with histories | Tempered mixture | 13.63 | 6.08 | 8.75 | 5.05 | 20.4% |
| 10 continuous | Frozen | .148 | .040 | .177 | .049 | 88.7% |
| 10 continuous | Source mixture | .256 | .041 | .206 | .055 | 64.4% |
| 10 continuous | Tempered mixture | .256 | .041 | .206 | .055 | 64.4% |
| 3 continuous with histories | Frozen | .131 | .043 | .251 | .049 | 93.6% |
| 3 continuous with histories | Source mixture | .337 | .044 | .295 | .065 | 53.2% |
| 3 continuous with histories | Tempered mixture | .336 | .044 | .295 | .065 | 53.2% |

The three history studies per endpoint are subsets and include one study with structured data. Units are percentage points for binary outcomes and context outcome standard deviations for continuous. Arm error and calibration pool both treatment arms. Personalization is the reduction in mean squared treatment effect error around the within-study mean, compared with assigning a constant.

In the binary trajectory study, the mixture increased personalization from 2.7% to 22.7%. An unwhitened dense fit blending a single channel of all measurements reached 26.7%. In the binary negation study the mixture moved it only from 5.6% to 6.6%. There was little improvement in mean effect bias in either. None of these choices came close to the information measured by the diagnostic.

The continuous outcomes expose the problem with the decision rule. On the three continuous history cases, the log evidence of the mixture versus a constant was large and positive. That drives the weight towards one. These are precisely the studies for which the existing nonlinear model was already very successful. Greater evidence for variation does not on its own favor a linear predictor over a nonlinear one. The next comparison uses [held-out factual outcomes](pfn_estimator_factual_choice_2026-12-19.md) to estimate their *relative* performance.
## Reproduction

Generate the [factual input arrays](pfn_estimator_information_2026-12-19.md) first.

~~~bash
model=research_models/study_effects
frozen=$(sha256sum "$model/model.json" | cut -d' ' -f1)
python -m scripts.estimator_lab.kernel_study 0 --bundle "$model" --frozen "$frozen"
python -m scripts.estimator_lab.kernel_study --bundle "$model" --frozen "$frozen"
~~~

The evaluator checks that the initial predictions reproduce the original errors. All predictions for each study are fixed before its conditional outcomes are read for scoring.
