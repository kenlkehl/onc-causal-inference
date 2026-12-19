# How much evidence is there for different benefits?

December 18, 2026 · Development analysis

A comparison of 69 controls with 1,211 treated patients contains far less information about treatment interactions than a balanced cohort of the same size. In one 500-column binary development population, a model predicted almost 11 percentage points of variation in benefit even when treatment had no effect. A second model with extra imbalanced studies in training made the same mistake. This motivated a correction focused on differences **between patients**. Both versions remain in the experiment.

## A reference calculation

Write $A$ for treatment, $e(X)$ for the probability of receiving it, $m(X)$ for the mean observed outcome and $\tau(X)$ for the contrast of conditional arm means. Consider a fixed, variance-one candidate direction $h(X)$. Under a working model with independent errors of constant variance $\sigma^2$, the information about its slope in the residual equation

$$
Y-m(X)=(A-e(X))\{\alpha+\gamma h(X)\}+\varepsilon
$$

is the sum of $(A_i-e_i)^2(h_i-\bar h_w)^2/\sigma^2$ after projecting out the intercept, with $\bar h_w$ the corresponding weighted average. Under random treatment probability $p$ and for a large sample this is roughly $np(1-p)/\sigma^2$. With the counts above, $np(1-p)$ is 65.3. It would be 320 with equal arms.

If a fixed set of $P$ standardized scores under the null has marginal Gaussian tails, a union bound gives
$\Pr(\max_j |Z_j|>u)\le 2P\exp(-u^2/2)$. Even with correlated scores, the leading scale of a conservative search threshold grows as $\sqrt{2\log P}$. Conditioning on covariates and treatments suffices for the fixed-design argument if the noise is conditionally sub-Gaussian with the stated scale.

Two important complications separate the implemented rule from this calculation. The model **learns** its predictors from the responses, and it considers very many products of the original measurements. Prediction spread also reflects earlier regularization. The following scale is an inductive bias that must earn its place empirically. It gives no individual hypothesis test, false-discovery guarantee or confidence interval.

## The optional adjustment

Estimate an information proxy by starting with $n\hat p(1-\hat p)$ and reducing it for predictability of treatment. Divide by the variance of the response residual in units of overall response variance. The implementation bounds the treatment multiplier to 0.08 through 1, and normalized residual variance to 0.1 through 1.4. For a candidate $j$, multiply the square root of this ratio by the SD of predicted effects over context anchors, in overall response SD units. Call the result $z_j$.

With $P$ input columns define $b=\sqrt{2\log(1+P)}$. Keep the following fraction of a candidate's weight in the channel for variation around the average.

$$
q_j = \frac{z_j^4}{z_j^4+(\lambda b)^4}.
$$

Zero strength disables the adjustment. In a second version use $1-(1-q_j)(1-q_R)$ where $R$ is the residual learner. Pronounced variation from that learner is another reason to preserve a signal. This uses its scale, without checking agreement on which patient benefits.

The remaining mass goes to the common coefficient model. This keeps the effect of baseline risk on absolute benefit when the common coefficient is on a log-odds scale. The three other weight vectors stay fixed when this is applied separately after training. The average in a new set of people may still move because context and query covariates differ and because bounded means are clipped. The estimated average always equals the mean of the reported individual contrasts.

## What changed on the development data

On the incomplete-record binary panel, 192 cases share 24 underlying populations. A positive gain means individualized prediction reduced squared error relative to assigning everyone the model's own study mean. Errors are in risk percentage points. These are interim fits with 2,048 general studies and 512 additional studies with a small treatment arm.

| Approach | CATE RMSE | Average effect RMSE | Gain | Arm RMSE |
|---|---:|---:|---:|---:|
| Unrestricted | 5.36 | 3.06 | −12.0% | 8.03 |
| Include shrinkage while fitting all weights | 5.24 | 3.26 | 2.2% | 8.00 |
| Separate adjustment, strength 1 | 5.14 | 3.09 | 2.1% | 7.99 |
| Separate adjustment, strength 1 with residual support | 5.14 | 3.09 | 2.1% | 7.99 |

The large change in gain is driven by a single imbalanced population, repeated under different outcomes. In its null comparison, the SD of individual predictions fell from 10.9 to 1.0 points with the separate adjustment. Low false variation alone would also be achieved by predicting one effect for everybody.

A second diagnostic deliberately hides an interaction from a marginal screen. With two independent signs $F,H$, true benefit is $-0.162FH$. Another sign $G$ enters both assignment through $FG$ and prognosis through $GH$. The model has to disentangle the effects. Across 24 populations with 2,048 or 5,000 context patients and 32 or 500 measurements, the unrestricted mixture recovered 90% of the variance. Separate shrinkage recovered 86%, or 89% with residual support. The residual learner alone recovered 98% here and had larger error in the average. This is a high-signal example.

The continuous and survival comparisons in the randomized validation samples did not favor applying the same rule indiscriminately. The reference calculation is most helpful as a warning about how easily an apparently large individual benefit can arise with little information. Assessment of the selected model uses separate mechanisms and populations.
