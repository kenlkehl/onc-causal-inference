# What the dates and the complete note contribute

A patient history contains many observations, taken for different reasons at different times. Averaging their vectors can discard changes between visits or miss a finding mentioned only once. These development experiments compare ways to learn from every note. There is no list of note types or clinical fields.

## Learned measurement and timing

A [hierarchical convolutional reader](pfn_estimator_sequence_2026-12-19.md) reads all the tokens in a note. We save the neural state just before the patient-level aggregation. The [time model](../oci/note_learning/events.py) then receives pairs of note vectors and days relative to the index. A small network jointly learns continuous clocks in log time before the index, a value and an attention weight for each of 96 channels. Each channel computes total log weight, means and variances of its learned value and time, and their covariance. A patient network learns to combine these quantities. It can represent level, change, dispersion and recording intensity.

We train with the same [observed outcomes and within-arm comparisons](pfn_estimator_within_study_2026-12-19.md) as the original reader. A comparison with dates set to zero retains note content and multiplicity. Dates inside prose and any date dependence already learned in the frozen note model can still matter. We trained only the patient aggregation in this comparison. An [additional 1,536 randomized tasks](pfn_estimator_trial_axes_2026-12-19.md) orient the final representation. The temporal and date-ablated models selected epochs 18 and 25, respectively.

### Results on breast and liver development histories

- With the supplied dates, held-patient probes recovered a mean $R^2$ of .622 for shared measurements using the 48 oriented directions. Without those dates, recovery was .588. The original [within-arm model](pfn_estimator_trial_axes_2026-12-19.md) reached .592. Disease-specific recovery stayed near zero in the shared directions.
- After adding the same [study-local measurements](pfn_estimator_additional_2026-12-19.md) the estimated shares of treatment-effect variation accessible to a population linear readout were 32.1%, 35.0% and 34.8% for binary, continuous and RMST. The comparison without dates gave 33.1%, 36.4% and 36.0%. Explicit date modeling helped some clinical measurements without giving a reliable advantage on these particular signals.
- These are information diagnostics. They evaluate frozen representations using labeled measurements or known effects. They do not tell us how accurately an estimator can predict treatment effects given factual responses.

## A distribution of observations per patient

The [alternative representation](../oci/note_learning/distribution.py) learns up to 96 principal directions and 16 prototypes solely from the context patients' note embeddings. It aggregates residuals relative to the closest prototype with normalization by the square root of its count. It also represents time-weighted residuals, log count, mean time and variance of time per prototype. A patient with several kinds of observations can therefore have a distinct vector for each. The study-level directions are fitted without responses. No query patient contributes to the learned prototypes or axes.

With the same frozen convolutional states, averaging before fitting patient directions retained an estimated 6.1%, 6.0% and 9.2% of the effect variation on the first two development cohorts. Using time-weighted and unweighted residuals retained 10.2%, 10.9% and 12.6%. Appending 64 compact directions from all of these summaries to the existing 48 shared and 64 local directions gave 36.2%, 39.8% and 39.3%. That representation also has more dimensions.

A separate comparison uses a local frozen Qwen3-Embedding-0.6B checkpoint on entire notes. It separately accumulates the normalized last-token and average-token states. Exact duplicate token sequences are evaluated once and expanded back to all original occurrences with their dates. In particular, a note written twice is still represented twice in the history. The model uses full text without sentence extraction, clinical prompts or a fixed set of words. The input cache checks token alignment. The model checks that padded batches match unpadded examples. All vectors are from synthetic notes.

## Reproduction

First prepare the relative sequence reader, its randomized responses, the raw note caches and the two starting representations called `axesrelative` and `p2additive`. Use fresh output directories. Here `QWEN` is the local directory containing checkpoint 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3. No download is performed.

~~~bash
seq=lab/neural/relative/best.pt
events=lab/events/relative
python -m scripts.estimator_lab.event_cache "$seq" "$events" --groups auxiliary
python -m scripts.estimator_lab.event_cache "$seq" "$events" --groups develop indirect --indices 0 1
python -m scripts.estimator_lab.event_train "$seq" "$events" lab/neural/temporal
python -m scripts.estimator_lab.event_train "$seq" "$events" lab/neural/atemporal --no-dates
for tag in temporal atemporal; do
    python -m scripts.estimator_lab.event_read "lab/neural/$tag" "$events" \
        "lab/neural/$tag/values" 0 1 --local lab/neural/p2additive/values
    python -m scripts.estimator_lab.neural_information "lab/neural/${tag}_probe" 0 1 \
        --models "$tag" --views learned_events learned_basis learned_fusion
done
python -m scripts.estimator_lab.note_distribution "$events" lab/neural/cluster/values 0 1 --events
python -m scripts.estimator_lab.note_language_inputs "$QWEN" 0 1
python -m scripts.estimator_lab.note_language_model "$QWEN" 0 1
python -m scripts.estimator_lab.note_distribution lab/note_lm lab/neural/qwenNotes/values 0 1
for tag in cluster qwenNotes; do
    python -m scripts.estimator_lab.neural_information "lab/neural/${tag}_first" 0 1 \
        --models "$tag" --views learned_average learned_residual learned_time learned_fusion learned_extended
done
~~~
