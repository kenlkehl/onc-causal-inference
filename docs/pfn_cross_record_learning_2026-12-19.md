# What can one learn from a record without treatment outcomes?

A patient’s laboratory results, dated codes, symptoms and prose often cover the same events in different ways. Their coincidences could teach a reader to distinguish clinically meaningful information in medical notes. This experiment uses anonymous channel identifiers as supervision on historical data. The learned reader can later work with text alone.

## Two levels of supervision

**Individual measurements.** A chart can contain dozens of numbers. Picking the last number mentioned can easily mix a laboratory result and a dose. The [pairing model](../oci/representation_lab/pairing.py) looks for a recorded observation of the same value on the same day for that patient. Multiple matching channels form a set of possible labels. A neural classifier learns to assign high total probability to this set. A separate class represents mentions with no match. The classifier only sees the contextual state at a masked position in the original PFN text encoder. It never sees the unmasked value, the lab identifier or the calendar date as a predictor.

At inference, accept a channel if its probability is at least 80%. Attach the number and date from the text. Keep the most confident occurrence on each day, then estimate the level and a regularized slope with more weight on recent readings. Also try the existing numerical trajectory reader on the inferred events. Use a separate comparison against the structured records to measure exact agreement. This measures whether two representations of an event in the simulator match. It does not establish that the interpretation would be correct in a medical record from another source.

**Patient histories.** Individual dates and amounts may be unreliable. The [other model](../oci/representation_lab/cross_records.py) takes the complete sequence of dated notes and predicts summaries of the other record. For each channel that occurs in enough historical patients, create tasks for frequency, recency, level, slope, dispersion, time span and latest value. Standardize on training patients only. Regress each task on a calendar of note dates and use the residual as the target. That removes the part captured by a simple date-only model. It cannot remove every association with the observation schedule. A column selection step keeps 128 tasks with diverse variation. It uses residual variance without seeing treatment or outcomes.

A convolutional model reads the complete subword sequences, pooling over notes with learned attention and time. Its training loss compares differences between patients in the same cohort. It starts from random weights. The 64 predictions with the lowest historical validation loss form one representation. The hidden vector is a second. An optional training variant includes the [two-panel trial signals](pfn_estimator_parallel_2026-12-19.md) as additional targets. These use randomized historical responses. All subsequent study estimators still need factual treatment and outcome observations.

The individual measurement classifier uses a quarter of the records in the first nine auxiliary cohorts. The second model uses the full auxiliary training set. Architecture, training size and computation differ. The comparison asks what each can recover, and how well it complements the main reader. It cannot attribute all differences in performance to a single design choice.

## Reproduction

Use the prepared auxiliary notes, temporal records, and frozen masked states from the [representation study](pfn_representation_study_2026-12-19.md). The following commands are relative to the experiment directory with the research worktree on the Python path.

~~~bash
python -m scripts.estimator_lab.match_fit "$CACHE" lab/reader_work/matched
python -m scripts.estimator_lab.match_read "$CACHE" lab/reader_work/matched {0..5} --audit
python -m scripts.estimator_lab.cross_fit targets lab/reader_work/reconstruct.npz
python -m scripts.estimator_lab.cross_fit train lab/reader_work/no_trials
python -m scripts.estimator_lab.cross_read lab/reader_work/no_trials
~~~

## How much of the task can be done without auxiliary trials?

One version pairs the inferred levels and slopes from the [numeric tagger](../scripts/estimator_lab/match_read.py) with a set of 64 [local phrase features](pfn_unlabeled_words_2026-12-19.md). A second adds the convolutional model trained to predict summaries of historical observations, with directions chosen by associations with historical words. Neither uses treatment or response labels in fitting the representation. The treatment estimator still learns from observed studies. Other arms add components whose training *did* involve auxiliary studies. In particular, the standard local features in the reference use a [weighting function](../oci/note_learning/utility.py) learned on trial responses.

These are 90 development settings using the same 27,648 people. Gain is the reduction in squared error for patient differences after centering on the study mean, relative to a constant effect. The three error columns are RMSE for CATE, ATE and the two arms pooled. Binary errors are percentage points, continuous errors are in noise units and restricted-time errors are percentages of the horizon.

| Outcome | Features learned from text | CATE | ATE | Arms | Gain |
|---|---|---:|---:|---:|---:|
| Binary | Local phrases and inferred numbers | 8.11 | 2.75 | 12.48 | 5.6% |
| | Add the paired convolutional model | 8.02 | 2.62 | 12.44 | 6.8% |
| | Standard local features and inferred numbers | 7.93 | 2.73 | 12.12 | 10.0% |
| | Shared trial features and local phrases | 7.27 | 2.01 | 10.69 | 20.9% |
| | Shared trial features and standard local features | 7.00 | 2.00 | 10.22 | 27.0% |
| Continuous | Local phrases and inferred numbers | .300 | .102 | .560 | 8.1% |
| | Add the paired convolutional model | .296 | .096 | .557 | 8.9% |
| | Standard local features and inferred numbers | .292 | .101 | .550 | 12.9% |
| | Shared trial features and local phrases | .238 | .064 | .482 | 39.4% |
| | Shared trial features and standard local features | .228 | .063 | .464 | 44.6% |
| RMST | Local phrases and inferred numbers | 10.00 | 2.73 | 11.40 | 8.1% |
| | Add the paired convolutional model | 9.57 | 2.46 | 11.21 | 15.2% |
| | Standard local features and inferred numbers | 9.75 | 2.71 | 11.15 | 13.0% |
| | Shared trial features and local phrases | 7.97 | 1.65 | 9.44 | 39.7% |
| | Shared trial features and standard local features | 7.56 | 1.64 | 9.09 | 46.0% |

The inexpensive record matching learned useful measurements. In a separate supervised diagnostic its combination with local phrases gave mean held-patient R² of .97 for creatinine and .81 for weight change, versus .81 and .67 for the trial-trained reference. Yet for performance status and triage calls it gave .52 and .58, versus .95 and .92. These other characteristics matter when two measurements interact. The diagnostic that uses one output coordinate per parent of the performance-by-laboratory interaction reached .099 versus .674. Strong extraction of individual numeric facts did not ensure accurate treatment effects.

Replacing the standard local features while keeping the trial-trained shared features also raised the two grouped calibration errors for binary outcomes, from 2.30 and 2.15 to 2.48 and 2.20 percentage points. The standard and unsupervised local methods differ in their operations as well as their supervision. The comparisons identify a useful combination of components. They cannot attribute the entire difference to auxiliary trial labels alone. A [separate experiment](pfn_measurement_supervision_2026-12-19.md) changes the supervision of the PFN number reader itself.

~~~bash
w=lab/reader_work
views=(view_unlabeled_phrase+view_readings+view_changes
       view_cold_lexical+view_unlabeled_phrase+view_readings+view_changes
       view_local+view_readings+view_changes view_shared+view_unlabeled_phrase)
reader=(python -m scripts.estimator_lab.reader_panel "$w/dev" {0..5})
"${reader[@]}" --paths "$w"/{recorded,foreground,matched/values,aligned/lexical/values}/develop \
    --views "${views[@]}"
"${reader[@]}" --views learned_fusion "${views[@]}" --report "$w/unlabeled_extract/summary"
~~~
