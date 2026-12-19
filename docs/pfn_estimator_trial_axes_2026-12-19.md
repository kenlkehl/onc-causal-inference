# Recovering sparse directions from many observed trials

The [sequence encoder](pfn_estimator_sequence_2026-12-19.md) represents a patient by 128 numbers. A clinical characteristic can be distributed over all 128. If three such characteristics jointly modify treatment response, a search restricted to products of three individual coordinates can miss the interaction. This can happen even when all the necessary information survived in the representation.

## A reason to train across trials

Imagine the reader output $x$ is a full-rank linear mixture of unrelated shared factors $z$ with identity covariance. With no extra noise, centering and whitening $x$ gives $h=Qz$ for an orthogonal matrix $Q$. For Gaussian factors, every orthogonal choice gives the same distribution of $h$. No amount of additional unlabeled data resolves that ambiguity.

Now consider independent randomized trials on an auxiliary population. Suppose in trial $j$ a working outcome $W_j$ has linear projection on the factors with coefficients $b_j$. The equation only defines a projection. It allows the response itself to be nonlinear. The observable covariance is

$$
c_j=E[hW_j]=Q b_j.
$$

If each trial has effects concentrated on different factors, we can learn about the rotation from many such vectors. As an illustrative special case, let the coordinates of $b_j$ be independent and centered, with common variance $v$ and positive excess fourth cumulant $\kappa=E[b^4]-3v^2$. Then for any orthogonal candidate $R$, with $U=R^\top Q$ and dimension $p$,

$$
E\sum_{k=1}^p[(R^\top c_j)_k]^4
=3pv^2+\kappa\sum_{k,l}U_{kl}^4
\leq 3pv^2+\kappa p.
$$

Each row of $U$ has squared entries summing to one. Equality requires every row to have just one nonzero entry. So this idealized criterion recovers $Q$ up to signs and permutation. It does not require labels for individual factors. The remaining ambiguity is harmless for a later study that can estimate its own coefficients.

There are clear failure cases. If all the trials have only pure interactions of mean-zero independent factors, the linear projections can all vanish. The signals may also be dense or correlated, measurement can differ between studies, a reader may entirely discard a factor, or a rare clinical term may only exist in the new population. The fourth-moment argument demonstrates one way supervision can help. It does not guarantee recovery under those conditions.

## Experiment

1. Freeze the complete-history reader after [training on observed endpoints](pfn_estimator_trial_reader_2026-12-19.md), or after [training on within-arm differences](pfn_estimator_within_study_2026-12-19.md).
2. Simulate a second set of 1,536 randomized tasks on the **same auxiliary people** as the first 384. Each task generates new functions and one factual response per patient. The projections receive only assigned treatment, realized outcome and frozen history vector. The endpoint generator and the auxiliary clinical table stay separate from the learning code. The second set of tasks shares the first distribution of mechanisms. This step increases supervision, with no increase in independent patient count.
3. Reserve the same independent 5% of auxiliary patients for endpoint centering. Fit the rotation on the remaining 95%, including the patients previously used to choose the language checkpoint. This consumes those patients for development. Use $Y$ and $(2A-1)Y$ as the two working responses for a trial with an equal treatment probability. After removing cohort means these are empirical signals for the midpoint and half the difference. Normalize each column to unit empirical variance. Cohort labels group moments and never reach the patient encoder.
4. Whiten the centered patient vectors. Restrict to the strongest 48 directions of the matrix of cross-covariances with working responses. Estimate a sparse rotation by a [two-component zero-mean normal mixture](../oci/estimator_lab/orient.py) on these estimated associations. The narrow and wide components allow many small coefficients and a few large ones. This is a practical approximation to a sparse task prior. The fitted axes apply unchanged in a new study.
5. Compare with unrotated outputs in the same 48-dimensional space. In the combined reader, append 64 [local directions](pfn_estimator_joint_reader_2026-12-19.md) from the dated histories of the new study's context patients. Local directions use the raw text and ignore dates. The shared representation uses dates as well. No new patient's assigned treatment, response or clinical labels enter the representation.

The number 48 is a capacity choice. It may remove important but infrequent signals. A rotation preserves the linear span, so an unconstrained linear readout has no inherent population advantage after the rotation. A useful difference should appear in how concentrated each trait is on one coordinate, and ultimately in the treatment predictions with real sample sizes. We compare properties on the two development cancers first. We use the same predictor and same patients, assignments and observed responses for each representation.

## Reproduction

Use the files from the [trial reader](pfn_estimator_trial_reader_2026-12-19.md) and [local vocabulary](pfn_estimator_context_reader_2026-12-19.md). To compare the two checkpoints use the same additional observations.

~~~bash
python -m scripts.estimator_lab.chart_trials lab/chart_tasks/other.npz --tasks 1536 --seed 9133625
for tag in conditioned relative; do
    base=lab/neural/$tag
    out=lab/neural/axes$tag
    python -m scripts.estimator_lab.trial_axes fit "$base/best.pt" "$out/basis.npz" --bf16
    python -m scripts.estimator_lab.trial_axes apply "$out/basis.npz" "$base/values" \
        "$out/values" 0 1 --local lab/neural/combined/values
    python -m scripts.estimator_lab.neural_information "${out}_probe" 0 1 \
        --models "axes$tag" --views learned_basis learned_unrotated learned_fusion learned_aligned
done
~~~

[Code for estimating directions](../oci/note_learning/directions.py) · [Tests including Gaussian mixtures](../tests/test_estimator_trial_axes.py) · [Study commands](../scripts/estimator_lab/trial_axes.py)
