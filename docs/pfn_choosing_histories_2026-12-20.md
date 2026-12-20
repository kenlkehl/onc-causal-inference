# Can earlier randomized studies teach a model when to use trajectories?

December 20, 2026 · Supplementary analysis in simulated oncology cohorts

The [expanded history](pfn_sequence_recovery_2026-12-20.md) improved patient treatment effects more consistently than mean effects or calibration. This raises a question about transfer. Could we learn from previous trials how to recognize a study where adding more history is worth the cost?

We compare two sets of estimates in the [22-cohort transfer study](pfn_transporting_curves_2026-12-20.md). The first uses learned word and number features. The second adds **four coordinates per repeated measurement** describing its level, direction, curvature and volatility. For text alone we infer the measurements from dated notes. For text and measurements the base also uses a series reader, and the four extra coordinates use the underlying dated readings. The experiment here uses the original curves in both comparisons. The larger eight-coordinate reader prompted the question but is outside this test.

## What goes to the model

For each new study the model sees pretreatment histories. For context patients it also sees treatment, outcome and, where relevant, the event indicator. It fits the original two estimators and calculates three numbers. These summarize how much extra information the trajectories offer, conditional on the base features, about treatment, outcome and their interaction. Each number uses the [partial association calculation](pfn_transporting_curves_2026-12-20.md) on that group of statistics alone. They are indicators for a prediction rule, with no causal interpretation on their own. Even an accurate treatment predictor can omit a confounder.

Each of ten rules produces a pair of arm predictions. Six of them use a single weight for the extra history. This can be zero, one, the evidence across all three scores, or the evidence on any one of the three. Four more rules separately weight the midpoint of the two predictions and their difference.

* Use trajectories only for the midpoint.
* Use them only for the difference.
* Use evidence about outcomes for the midpoint and evidence about heterogeneity for the difference.
* Use the preceding rule but raise both weights to at least the evidence about treatment assignment.

After recombining the midpoint and difference, enforce the bounds on risks or restricted survival times. The **learned estimator** takes a convex combination of the ten pairs. This preserves feasible predictions for each treatment. The final patient contrast and its average always come from the same two predicted arms. The presence of other patients in the query cannot change a weight.

## Learning from just the assigned outcome

In a historical trial, each pilot participant receives treatment 0 or 1 by an independent fair coin. Keep these people separate from the context that fitted the two original estimators. For each pilot patient define $h_j$ as the average of the two estimators' predictions for treatment $j$, and let $v_j$ be a competing prediction minus $h_j$. With treatment $A$ and observed outcome $Y$, form

$$
r_j=2\,\mathbf{1}(A=j)(Y-h_j).
$$

Conditionally on the pretreatment history and the fixed forecasts, the expectation of this residual is $\mu_j-h_j$, with $\mu_j$ the unknown conditional mean under $j$. It follows by expansion that the increase in squared error for the arm is estimated without bias by $v_j^2-2v_j r_j$. Use $v_1-v_0$ and $r_1-r_0$ for the treatment effect. Use the **means** of those two quantities before taking products to compare the average effect in the pilot population. For each arm also use means within groups formed by deciles of $h_j$ and weight the groups by their size. These fixed groups allow estimation of changes in squared error of group means. The final evaluation independently sorts each candidate's own forecasts to check calibration.

Sum four terms with equal weights. They measure differences in average arm loss, patient effect loss, average effect loss and grouped arm loss. Each uses the working outcome standard deviation from the context as the unit. For a bounded response the minimum unit is 5% of the possible range. With censoring the context uses arm-specific Kaplan–Meier pseudo-outcomes for this scale and the evidence calculations. Historical randomized pilot outcomes use fully observed restricted times. The unbiasedness statement applies to fixed candidate predictions and complete randomized pilot outcomes. Minimizing a noisy estimate can still overfit.

Write $w$ for the ten nonnegative weights summing to one. Since $v$ is linear in $w$, the summed loss has the form $w^TQw-2b^Tw$, with $Q$ positive semidefinite. Training uses only the pairs of predictions, a scale and each pilot patient's assignment and observed outcome. [The fitting command](../scripts/estimator_lab/fit_reader_choice.py) checks an exact list of allowed fields and works without the original histories, generators or scoring data.

## Comparisons fixed before the new analysis

1. **Primary** — compare the learned estimator against an equal blend, for new patients in the destination cohort, in studies combining static and temporal information. Train on the mean loss of five other cancers. Add a penalty of $0.01\,\operatorname{tr}(Q)\lVert w-w_0\rVert^2/10$, where $w_0$ puts half on each original estimator.
2. **Simpler fit** — learn just one common weight on the two original estimates without the penalty.
3. **Worst training population** — minimize the largest of the five populations' estimated excess losses plus the same penalty. The equal blend is feasible and has zero excess loss by construction. This protects against a poor *estimated training average* in any of those five populations. It offers no guarantee on a new population.
4. Include both original estimators, the equal blend and the heuristic based on all association scores together. Also report the original static and trajectory-only settings and all three settings weighted equally.

The [solver](../oci/representation_lab/reader_weights.py) checks the two ten-rule solutions against a lower bound. At the reported weights, replace each quadratic by its tangent plane. Minimize the largest plane over the simplex with linear programming. Convexity ensures the resulting value is a lower bound. Require a gap below two millionths of the mean diagonal of the pooled $Q$.

## Independent people and new mechanisms

For each of six fits, exclude an entire cancer from training the combination weights. Across the other five cancers, use **only** the static and trajectory-only trials. Exclude every mixed case from all fits. No mechanism names or simulator parameters enter the weights. In each historical study generate one randomized outcome for each of 192 separate source-cohort patients. They are the internal comparison sample of the transfer study. A patient can contribute to many historical questions. Use the same pilot assignments and responses for both input configurations and the two versions of the context assignment rule.

The [simulation](../scripts/estimator_lab/learn_reader_choice.py) uses the binary event probability, a Gaussian continuous noise model, or a distribution of restricted survival times with the correct conditional mean. Prediction in the held-out cancer requires no randomized pilot there. Evaluate once using the first randomization. Repeat training independently with eleven more draws of all pilot assignments and outcomes to describe sensitivity to that particular draw. Each fit learns from one draw. No draws are selected based on results.

This holds out people, cancers and a set of response equations. The note generators and several ingredients of the equations are shared, and the base learners have already been tested on development tasks. The algebra justifies a way to learn from randomized evidence. It does not turn observational contrasts into identified causal effects or establish that new records will be measured comparably.

## Reproduction

Use the same research checkout and [transfer data](pfn_transporting_curves_2026-12-20.md). Save the design and evidence first. Complete the original arm forecasts before building the randomized pilot arrays.

~~~bash
d=lab/reader_work/reader_choice
run=(python -m scripts.estimator_lab.learn_reader_choice "$d")
key=$("${run[@]}" lock)
"${run[@]}" prepare --frozen "$key"
"${run[@]}" pilots --frozen "$key"
python -m scripts.estimator_lab.fit_reader_choice "$d/randomized" --frozen "$key"
"${run[@]}" report --frozen "$key"
~~~

The [algebra tests](../tests/test_reader_weights.py) enumerate every assignment in a small example. The [study tests](../tests/test_reader_choice.py) replace held-out data and check that the weights remain identical.
