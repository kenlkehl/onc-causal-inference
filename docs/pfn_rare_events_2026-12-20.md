# Does the model keep learning when events are scarce?

December 20, 2026 · Development study of binary outcomes

Consider a synthetic study of 20,480 patients where no events occurred. For 32 new patients, the [research hybrid](pfn_estimator_training_2026-12-18.md) predicted a mean event risk of about 4.13 per 10,000 under either treatment. At that risk one would expect **about 8.4 events** in a population the size of the study. This happened with six independent Gaussian covariates, every fourth patient assigned to treatment and the random seed in the [reproduction code](../scripts/estimator_lab/event_experiment.py).

A zero count still permits a small nonzero risk. The difficulty is that several component regressions [bound their logit intercepts](../oci/estimator_lab/joint.py) at ±7. With constant responses and zero slopes this produces a risk of 9.11 per 10,000 even as the sample keeps growing. Other components predict smaller risks. Their learned combination inherits some of this insensitivity to sample size. The bound on an intercept does not impose a corresponding floor on every patient in a study with varying responses.

## Which information could change the level?

Call the fitted risks in the two arms $p_0(x), p_1(x)$. For each of the $n$ patients with a known assignment $a_i$ and response $y_i$, form $p_i=p_{a_i}(x_i)$. We observe $k=\sum_i y_i$ events. Use $r=(k+1/2)/(n+1)$ as a working target for the fitted factual mean. This is the posterior mean under Jeffreys' prior for a common Bernoulli probability. It treats both binary codings symmetrically and adds a diminishing correction to the crude rate. It assumes exchangeability for the purpose of setting the target. With confounding or heterogeneous probabilities it need not estimate either treatment-specific mean.

The [experiment](../oci/representation_lab/incidence.py) compares the unchanged hybrid with the following adjustments, and also with the two constant references obtained by smoothing the pooled rate or both arm rates separately.

* **Boundary only.** If all observations are identical, give both arms risk $r$ for everyone and estimate a zero effect. Retain the estimator unchanged otherwise. This explicitly forgoes personalization when there is no outcome variation.
* **Shared log odds.** Add the same offset $b$ to both arm logits for all patients. Choose it so that $\sum_i \operatorname{expit}(\operatorname{logit}(p_i)+b)=nr$. This preserves each patient's odds ratio for interior predictions. Apply an inset $\max(\epsilon,0.5/(n+1)^2)$ at the probability boundaries before taking logits, with $\epsilon$ the double precision machine epsilon.
* **Shared probability.** Add the same amount to both risks and clip to the unit interval, matching the same total. Patients whose predictions remain inside the interval retain their risk differences. The change in risk difference can be substantial near a boundary.
* **Tolerance band.** Use the shared log odds adjustment only when the absolute discrepancy between the observed-arm fitted mean and $r$ exceeds $2\sqrt{r(1-r)/(n+2)}$. This is a sensitivity check based on a working posterior standard deviation. The model was fitted on the same observations, so this is not a hypothesis test.
* **Separate log odds.** Apply an offset in each arm using its own sample size and event count. This can alter relative as well as absolute effects. A concern is high variance when few people were treated or events in one arm are rare.

The shared offsets solve two different constrained optimization problems. Among probabilities $q_i$ with the specified sum, the nearest to the original empirical predictions by squared distance have $q_i=\operatorname{clip}(p_i+b,0,1)$. Minimizing $\sum_i D_{\mathrm{KL}}(\mathrm{Bern}(q_i)\Vert\mathrm{Bern}(p_i))$ instead gives the log odds shift. In each case differentiating with respect to $q_i$ and introducing one multiplier for the sum constraint gives the common shift. For real-valued predictions the second derivative of the squared objective is positive and constant. For the divergence it is $1/(q_i(1-q_i))$, also positive on the interior. Only assigned-arm observations identify the offset. Applying the same rule to the other arm and to new patients is a transport assumption.

## Test fixed before fitting

The [generator](../scripts/estimator_lab/event_population.py) draws 18 independent populations with three prognostic relationships and balanced directions for treatment response. It varies smooth effects, thresholds and nonmonotone risk. Eighteen observed features include binary and continuous measurements and distractors. A separate sample of 32,768 people defines the baseline intercept. For a target rate $r_0$, the control probability is $0.35 r_0+0.65\operatorname{expit}(f(x)+b)$ where the second component is centered at $r_0$. This construction allows an exact additive change of either sign.

Every population contributes the same 80 conditions.

* The target control rate is 1.5, 10, 100, 1,000 or 3,500 per 10,000.
* There is either no effect, a common odds ratio, a constant risk difference of ±28% of the target rate, or a sign-changing log odds effect involving a three-way interaction.
* Treatment is randomized or depends on fully observed predictors of prognosis. Assignment probabilities in the latter setting lie between .08 and .92.
* The study uses 1,024 or 16,384 observations, nested with the same underlying uniforms. All methods and study sizes predict for the same 2,048 other people in the population. The shared covariates, uniforms and multiple settings make the rows statistically dependent.

Score all methods using each new patient's true conditional probabilities under both treatments, available only to the scorer. Compare root mean squared errors in the two arms, the patient risk difference and its population mean. Compare arm calibration in groups of similar predicted risks, keeping ties together. Report all errors **per 10,000 people** for each combination of study size and target rate. Pool mean squares equally across the four laws, the two treatment policies and the populations within each comparison. Keep the rare and common rates separate. In particular, the prespecified check on the intercept problem is arm error and calibration at the lowest two rates at 16,384 observations. Check both treatment errors and the higher rates for harm. The analysis by realized event count is descriptive and conditions on the outcome.

Resample whole populations in 4,000 paired bootstrap draws within the six prognosis-by-direction groups. Report changes in root mean squared error and the central 95% of these resampled changes. With just three populations per group and many quantities these ranges describe sensitivity to the simulated populations. They carry no simultaneous guarantees or implications for clinical deployment.

## Reproduce

Use the model distributed in `research_models/learned_history_large`. The setting below runs each population in order. It is safe to divide the population indices among separate processes after recording the hash.

~~~bash
out=lab/reader_work/event_rates
run=(python -m scripts.estimator_lab.event_experiment "$out")
key=$("${run[@]}")
"${run[@]}" --frozen "$key" --indices {0..17}
"${run[@]}" --frozen "$key" --report
~~~

The device solver is limited to the experimental process. The deterministic zero-event demonstration uses the original CPU solver. [Tests of the adjustments](../tests/test_event_margins.py) check the two coding symmetries and independence from the query batch. [Study tests](../tests/test_event_studies.py) check the truth boundary, matched samples, exact effect scales and paired comparisons.
