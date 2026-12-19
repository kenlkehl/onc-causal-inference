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
