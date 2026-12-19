# Which parts of a pretreatment history make it possible to estimate differences in benefit?

December 19, 2026 · Research worktree · Prospective experiments

We want an estimator that predicts the conditional outcome under each treatment, the difference for a patient (CATE), and the average difference for the patients being scored (ATE). A reader that reconstructs numbers beautifully can still miss the one interaction that matters. Judge the full pipeline on all three outcomes and separately assess what information survived encoding.

## What stays fixed

Use only the synthetic Stream C **training** partition. Keep the [previously chosen study estimator](pfn_estimator_training_2026-12-18.md) and its weights fixed for reader comparisons. The auxiliary reader population contains 84,945 people in 21 cohorts, none from the twelve development and evaluation cancer families. All reader fits use observed pretreatment inputs. When training with historical trials, there is a single observed treatment and response per patient per trial, with many distinct simulations on the same people. Such dense supervision is an experimental advantage. Context patients in a new study supply one treatment and one outcome. The reader sees neither. The treatment algorithm never receives the simulation law, oracle response probabilities, patient counterfactuals, modifier identities, or a list of relevant measurements. A variable extracted from records is a permissible predictor. A variable from the simulator is restricted to scoring, diagnostics and explicitly labeled table comparators.

Complete the [six previously reserved populations](pfn_estimator_confirmation_2026-12-18.md), the [22-cohort transfer experiment](pfn_estimator_transport_2026-12-19.md) and the [writer comparison](pfn_estimator_writers_2026-12-19.md) without changing their experimental conditions. The [new-patient study](pfn_estimator_new_patients_2026-12-19.md) and six development cancers have informed model selection. Further experiments on them are exploratory. Keep the sealed benchmark untouched.

## Components to separate

1. **Quantity and meaning.** Use the original frozen six-layer, 384-dimensional TinyOncBERT on the same cleaned pre-index notes as the neural reader. Rebuild embeddings after summary removal. A number is represented by its exact scalar and a 384-dimensional state at a masked position, encoding the surrounding words. Test the PFN's 128 context-fitted numeric clusters with a minimum cosine similarity of .70. No user-specified clinical dictionary is allowed. Measure the frequency of absent and conflicting measurements. A mixture of units, ranges and measurements of different things can invalidate a cluster. Retaining the number alone cannot fix that.
2. **Which reading matters.** The PFN gives one scalar per cluster to its tabular solver. It separately lets a neural attention model combine the context and a periodic encoding of signed log magnitude. Test learning which mentions to combine over time from independent auxiliary patients. Include a control that removes exact values while retaining the surrounding text. Keep reporting the possible effects of the PFN's 2,048-chunk cap and the use of dates without source note-type metadata.
3. **Learning across data sources.** Compare the larger, trial-supervised neural text reader, dated measurements, their concatenation and a learned joint projection. Separately evaluate training by matching the two sources with no outcomes. Different sources repeat some observations and disagree on others. A shared representation may denoise a common measurement or lose a valuable one recorded in only one source.
4. **Discoverability.** A trait distributed across many coordinates may survive encoding but be difficult to discover with one cohort. Compare measurements recoverable by a single coordinate versus a regularized regression over the coordinates. Use only the scoring process to fit these diagnostic probes. Consider axes estimated from covariance patterns across independent randomized responses, and tests of whether preserving distinct local features helps under changes in language. These methods should work without a fixed list of named concepts or the trial's true interaction pattern.

For feature discovery use the same six exploratory cohorts, 4,096 context and 512 query patients per cohort. Start with matched views of identical patients. Keep all patients and their labels fixed across representations. Masking literal numbers after context encoding can isolate the value contribution of an explicit numeric channel. It cannot remove all numeric information available to a separate text encoder. An additional block of measurements also gives the estimator more chances to fit spurious effects. Include a fixed-dimensional comparison when selecting a model.

## Why study accuracy can conceal the failure

For each trial let \(e_i=\hat\tau_i-\tau_i\). Then

\[
\operatorname{MSE}(\hat\tau)=\bar e^2+\frac1n\sum_i(e_i-\bar e)^2.
\]

The first term is squared error in the query ATE. The second measures error in heterogeneity. Normalizing the second term by the within-trial variance of the true effects and subtracting from one gives the relative gain over predicting one effect. Pool squared errors and variances before dividing. Include zero and constant-effect trials in the error totals and report the spread of predictions separately on these trials. Large effects carry more weight in the ratio. Also report by mechanism order. For arm predictions compare the predicted conditional means to the simulator's conditional means and check calibration separately within arm.

If \(X\) is the available history and \(U\) is the simulator's more complete patient state, then even a perfectly trained predictor using that history has irreducible squared error \(E[\operatorname{Var}\{\tau(U)\mid X\}]\) against this target, assuming independent patients within a fixed population and given the law. The excess risk is squared distance from \(E[\tau(U)\mid X]\). Learning useful features, fitting an interaction from noisy observations and identifying effects despite confounding are distinct problems. A reconstruction probe is neither a causal result nor a bound on what every possible learner could do.

## Decision rule

Keep a candidate for additional testing only with evidence of a benefit for at least one clinical prediction objective and an accounting of losses on the others. For a replacement recommendation require a replicated CATE improvement, no substantial degradation of ATE or per-arm prediction, acceptable behavior under null effects and robustness to dropping individual cancer groups. Report failures and exploratory choices. Changes that work only on the synthetic generator's requested phrases or its structured summary are unsuitable for a production recommendation. A final evaluation on fresh individuals and new mechanism draws should have a dated protocol and fixed input and model identifiers before it is scored. This is a research study. It cannot establish utility for a real treatment decision.
