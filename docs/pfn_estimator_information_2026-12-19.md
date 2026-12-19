# Did the encoder preserve enough information about who benefits?

There are three different questions.

* Can two parts of a history identify their owner?
* Does the representation retain information about the patient's expected benefit?
* Can an estimator learn to use it from a finite set of patients with a single observed outcome each?

The [neural reader](pfn_estimator_neural_reader_2026-12-19.md) addresses the first question during training. The [treatment comparison](pfn_estimator_confirmation_2026-12-18.md) answers the third. The second question calls for a diagnostic that can be run after predictions have been made. It can use simulation truth as a score. A real study with a single observed outcome per patient normally cannot supply this score directly.

## A scoring rule for the middle question

Let $X$ denote the encoder output for one new patient. Let $Y$ be the true conditional treatment difference for that patient. We can repeat the calculation for each arm's true conditional outcome. Fix a positive definite matrix $Q$ based on the **context** covariates and keep it fixed for the new patients. In the experiment we center and scale the features using the context, include missingness indicators and clip values at five standard deviations. Drop columns with no context variation. Use

$$Q=(\widehat\Sigma_{\rm context}+0.1 I)^{-1}.$$

This is a regularized inner product that gives less weight to repeating the same information in multiple coordinates. Define the following population moments under the distribution of new patients.

$$
c=\operatorname{Cov}(X,Y),\quad \Sigma=\operatorname{Cov}(X,X),\quad V=\operatorname{Var}(Y).
$$

Consider a hypothetical linear readout given the *population* moment $c$, with coefficient $Qc$. Relative to the constant population mean of $Y$, its mean squared error reduction is

$$
G=2c^\top Qc - c^\top Q\Sigma Qc.
$$

This follows by expanding the squared error of $Y-EY-(X-EX)^\top Qc$. A positive $G/V$ shows how much information one particular population linear readout could use. A different linear or nonlinear readout may do better. This quantity can be negative. It need not give a reliable estimate of the maximum information accessible from a representation.

## Avoiding the appearance of signal from searching many coordinates

Suppose $X$ and $Y$ are entirely unrelated. A sample covariance vector still has positive squared length on average. In hundreds of dimensions this can be a substantial false signal. An evaluation with the same patients appearing twice in a squared sample covariance can therefore be misleading.

For two independent new patients define

$$
U_{ij}=\frac12(X_i-X_j)(Y_i-Y_j),\qquad
V_{ij}=\frac12(X_i-X_j)(X_i-X_j)^\top.
$$

Their expectations are $c$ and $\Sigma$. In a sample of $m\ge 6$ independent patients, take the average over ordered tuples of **distinct patients**.

$$
\widehat A=\operatorname{average}_{i,j,k,l} U_{ij}^\top Q U_{kl},\qquad
\widehat B=\operatorname{average}_{i,j,k,l,r,s} U_{ij}^\top Q V_{rs} Q U_{kl}.
$$

Independence of each pair from the others gives $E[\widehat A]=c^\top Qc$ and $E[\widehat B]=c^\top Q\Sigma Qc$, conditional on the context. Thus $2\widehat A-\widehat B$ is unbiased for the **absolute** gain under those assumptions. Dividing it by the sample variance gives a descriptive fraction. The ratio is not unbiased and can exceed one or be negative. It can be especially unstable near zero variance. If the simulator defines patient means using a shared random statistic computed on the same query patients, independence no longer follows automatically. For such studies interpret the calculation descriptively.

The [implementation](../scripts/estimator_lab/score_information.py) uses a matrix of similarities $K_{ij}=X_i^\top QX_j$ and a vector of target values. It never constructs or exports a clinical predictor from the true treatment differences. No assessment labels enter the reader, treatment estimator or prediction corrections.

## Computation

The direct definition takes sixth-order work. The same calculation can use cubic work and quadratic working memory. For a symmetric matrix $K$ and a target outer product $L=YY^\top$, zero the diagonals of both matrices. For $m$ patients, expand the four-index expression above to get

$$
\widehat A = \frac{1}{m(m-3)}
\left[\sum_{ij}K_{ij} L_{ij}
+\frac{K_{++}L_{++}}{(m-1)(m-2)}
-\frac{2}{m-2}\sum_i K_{i+} L_{i+}\right].
$$

Fixing the last two patients $r,s$ in the six-index expression reduces the remaining computation to this same four-index calculation with the scalar feature $t_i=K_{ir}-K_{is}$, omitting those two patients. Average over $r\ne s$ and divide by two. All required sums over $i$ reduce to sums of $Y_i^a t_i^b$ for $a,b\in\{0,1,2\}$. For example the squared terms use $K^\top\operatorname{diag}(Y^a)K$. Subtract the contributions of $r$ and $s$ before the four-index calculation. [Tests](../tests/test_estimator_information_score.py) compare both quantities against direct enumeration of distinct tuples.


## Can a small gain be explained by the representation?

The [separate public development set](pfn_estimator_other_suite_2026-12-19.md) includes six studies with dated text. Each has 1,500 context and 600 new patients. Fit the treatment estimator first, then run the diagnostic on precisely the same representations after prediction. The table shows the estimated percentage reduction in centered effect error. The notes and series columns use just that part of the representation in the diagnostic. All inputs also include eight structured variables in the multimodal studies. The last column uses the frozen model's predictions from all available inputs.

| Study | Notes | Measurements | All inputs | Actual prediction |
|---|---:|---:|---:|---:|
| Binary, trajectory | 72.6 | 71.6 | 82.2 | 2.7 |
| Binary, negation | 72.5 | 6.3 | 70.6 | 5.6 |
| Binary, multimodal | 18.7 | ≈0 | 41.2 | 20.8 |
| Continuous, trajectory | 68.6 | 71.7 | 80.0 | 84.9 |
| Continuous, negation | 80.9 | 7.5 | 77.6 | 97.8 |
| Continuous, multimodal | 22.5 | 2.6 | 54.1 | 94.4 |

In the first two binary studies, much of the variation in patient benefit is already encoded. Discovering the right combination of coordinates from the factual outcomes of 1,500 patients is a different task. Outcome noise, confounding, overlap, prior shrinkage, or a mismatch in the fitted function can all matter. Further text engineering alone has a weak rationale in these particular examples. This diagnosis may differ for natural histories without repeated synthetic clues.

The last three rows illustrate why the diagnostic is **not a performance ceiling**. Even with the population moment supplied, the chosen readout is linear and regularized. The fitted model can combine nonlinear and sparse functions and can outperform it. More features can also hurt that fixed readout by spreading the coefficient over related directions. Every row is one simulated study.

### Stability checks

As a sensitivity analysis we changed the penalty, kept all original outputs and permuted the 600 new patients' true effects 20 times. The middle of the table below shows the default estimate again, accompanied by an approximate standard error from deleting each of ten equal random blocks of patients and recomputing the ratio. These standard errors reflect only the query sample, conditional on the encoder and context. They cannot measure variation over treatments, fitted studies, clinical settings or data generation processes.

| Study | Penalty .02 | Default .10 | Delete-block SE | Penalty .50 | Shuffled mean |
|---|---:|---:|---:|---:|---:|
| Binary, trajectory | 80.3 | 82.2 | 6.0 | 84.0 | −0.7 |
| Binary, negation | 65.1 | 70.6 | 3.8 | 70.6 | 0.2 |
| Binary, multimodal | 39.0 | 41.2 | 4.5 | 40.5 | −0.1 |
| Continuous, trajectory | 71.4 | 80.0 | 6.8 | 82.9 | −1.0 |
| Continuous, negation | 68.4 | 77.6 | 3.7 | 76.8 | −0.6 |
| Continuous, multimodal | 50.1 | 54.1 | 7.6 | 53.1 | 0.7 |

The large discrepancies on the first two rows survive the penalty changes. Permutation reduces the estimates to approximately zero. These results motivate trying a model for [distributed effect estimation](pfn_estimator_kernel_2026-12-19.md).

## Reproduction

Run the [public profile](pfn_estimator_other_suite_2026-12-19.md) first. Keep the raw matrices local. The script checks that the observations for each study agree with the saved data digest. Set the CPU thread count to suit your hardware.

~~~bash
model=research_models/study_effects
frozen=$(sha256sum "$model/model.json" | cut -d' ' -f1)
for part in 0 1
do
    python -m scripts.estimator_lab.public_inputs "$part" --bundle "$model" --frozen "$frozen"
done
python -m scripts.estimator_lab.public_information --frozen "$frozen"
python -m scripts.estimator_lab.information_sensitivity --frozen "$frozen"
~~~

The per-endpoint tables are `lab/other/results/information.csv` and `lab/other/results/sensitivity.csv`. The public study names and target variables appear only in evaluation code.
