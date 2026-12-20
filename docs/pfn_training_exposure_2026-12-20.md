# How much treatment supervision does a text reader need?

December 20, 2026 · Exploratory study with an observation limit per patient

The [large notes reader](pfn_estimator_parallel_2026-12-19.md) was trained with unusually rich historical data. Each simulated study has one treatment and one observed outcome per patient. The same historical patients can enter thousands of studies with different clinical questions. This can teach the reader which features will be worth preserving. It also makes the training signal much richer than one would have on a real chart.

This experiment trains the sequence model from scratch with **one, eight or 64 historical study observations per patient**. It tests the whole learning process for this module. A [separate experiment](pfn_trial_exposure_2026-12-19.md) changed only the orientation of an already trained representation.

## Fair comparisons

* Draw two disjoint sets of 64 different historical randomized trials from the original pool of 384. Each set has a different network initialization and assignment of people to trials. All three budgets in a set share the same questions, initial weights, historical patients, minibatch order and optimization schedule. Each higher budget includes every observation available at the lower budgets.
* Use 72,203 patients for training and 8,494 distinct patients for choosing an epoch. Within each of the 21 historical cancer populations and each split, distribute people randomly across questions before reading the responses. At each budget the question counts differ by at most one within a population and split. Patients have the same budget in the epoch selection set. No validation patient contributes to gradients or response scaling.
* Save a separate file for each budget and set of questions. Every selected trial contributes an identifier, the assigned treatment and a single factual response. Only those observations and pretreatment notes enter the [training procedure](../scripts/estimator_lab/training_exposure.py). The text model receives no variable identities, trial coefficients, propensity functions or unobserved outcomes.
* Freeze the token vocabulary. Use the same [convolutional reader](../oci/note_learning/full_text.py) of subword sequences and note dates throughout. It learns a 128-dimensional representation from all the text. Two linear heads per question predict the midpoint and half the difference between the arm outcomes. Also evaluate the original random weights of the matched network.

## How a response teaches the reader

Write $a\in\{0,1\}$ for treatment, $m$ for a proposed midpoint and $h$ for a proposed half-difference. Fit by squared error on the one observation, with prediction $m + (2a-1)h$. On a fair coin assignment, with conditional mean responses $\mu_0,\mu_1$, expected loss equals

$$
\left(m-\frac{\mu_1+\mu_0}{2}\right)^2+
\left(h-\frac{\mu_1-\mu_0}{2}\right)^2+
\frac{\sigma_0^2+\sigma_1^2}{2}.
$$

The last term contains the conditional response variances. The equality applies to fixed forecasts and fresh randomized observations on a fixed scale. In a finite training sample we estimate the scale by the standard deviation among assigned training responses to that question. For each training person subtract the **other** patients' mean in the same population, question and arm, then divide by the scale. Omit a response if its cell has no other patient. This focuses learning on variation among patients. It removes a constant treatment difference within that group as well as the baseline level. Only this historical text objective is centered. The downstream estimator still has to learn the levels in each new study.

Choose the best of 14 epochs on the held-out historical observations. In a cell with $n>1$ held-out people, center both predictions and responses on that cell. Compute the change in residual squared error from predicting a constant, multiplying by $n/(n-1)$. For independent people this estimates the change in within-cell error for a fixed predictor. Pool over eligible observations. The [tests](../tests/test_training_exposure.py) compare it to all pairs and check which observations receive gradients.

## New study questions

The clinical inputs for the common baseline are the [numeric reader trained on linked pretreatment measurements](pfn_cross_record_learning_2026-12-19.md) and [local phrase features](pfn_unlabeled_words_2026-12-19.md). These use no treatment labels. Add the 128 arm prediction coordinates of the new text model or, secondarily, its 128 internal coordinates. The frozen treatment estimator itself has been trained on simulated studies. The budget restricts the history reader alone.

Use identical treatment assignments, responses and query patients in the six development populations, with 4,096 study patients and 512 prediction patients per population. Compare the two sets of questions separately. The main contrast is the 64-observation versus one-observation error of predicted patient effects with the historical prediction coordinates. Check whether more exposure also helps with the average effect, each treatment arm, calibration and between-patient variation. Report performance with no additional reader, with random weights, at eight questions and with the hidden representation. Keep the timing, laboratory, cancer finding, three-factor and null examples distinct.

The richer reader uses different data, training objectives and a separate projection. A difference from that reader cannot be attributed solely to question count. The randomized historical studies are simulations, even at a budget of one. The development cancer populations, documentation conventions and outcome designs have been used in several experiments. No patients from the sealed evaluation enter this analysis.

## Reproduction

Use the historical trial bank, pre-index tokens and paired numerical and phrase features described in the linked studies. Run from the research worktree after staging these inputs. The training command expects a fresh directory for each fit.

~~~bash
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
w=lab/reader_work
d="$w/training_exposure"
run=(python -m scripts.estimator_lab.training_exposure)
"${run[@]}" prepare "$d"
for b in 0 1; do
    for k in 1 8 64; do
        "${run[@]}" fit "$d" --k "$k" --block "$b"
        "${run[@]}" apply "$d" --k "$k" --block "$b"
    done
done
run=(python -m scripts.estimator_lab.reader_panel "$d/studies")
inputs=(--paths "$w/paired_numbers/values/develop" "$w/foreground/develop"
        "$d"/b{0,1}_k{0,1,8,64})
base=view_linked_pfn+view_unlabeled_phrase
forms=(--views "$base" "$base"+view_b{0,1}_k{0,1,8,64}_{scores,hidden})
"${run[@]}" {0..5} "${inputs[@]}" "${forms[@]}"
"${run[@]}" {0..5} "${forms[@]}" --report "$d/summary"
~~~
