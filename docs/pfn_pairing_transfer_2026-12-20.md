# Does the PFN need historical outcome tasks to learn numbers?

December 20, 2026 · Exploratory comparison on 22 synthetic cohorts

Imagine that historical charts have narrative notes and a linked stream of laboratory results and measurements, with no treatment study labels. The [paired reader](pfn_cross_record_learning_2026-12-19.md) learns to read the notes by predicting summaries of that second stream. A different version uses simulated historical studies. We want to know whether keeping the amounts in the notes still helps when the estimator can already see the sequence of measurements inferred from text, and whether one can replace the outcome-based **numeric reader** with a reader learned from paired records.

## Design

All treatment estimators get the same 144 general text features and the four smooth curve summaries for each of the 27 channels identified in these notes. Those summaries come from linking numbers to their surrounding words with a classifier trained on pre-index historical records. There are three ways of reading numbers alongside these features.

* Predict the 128 paired tasks with a PFN trained with numeric amounts.
* Predict the same tasks with the numeric input zeroed in training and application. The rest of each phrase remains visible.
* Use the 80 directions of the PFN trained and projected with auxiliary randomized treatment questions. This is the original expanded text reader in the [transfer study](pfn_transporting_curves_2026-12-20.md).

Only the first two have equal width, supervision and budget. The treatment model and general text reader have prior training involving factual outcomes. We are testing supervision of the additional numeric features. In all three configurations the new study needs only dated notes before treatment and the observed treatment and outcome for the context patients.

**Primary contrast.** Compare keeping amounts with masking amounts on arm prediction in external patients, by endpoint and type of simulated mechanism. Use exactly the 1,116 table, trajectory and mixed conditions of the transfer study and the 432 [time-window conditions](pfn_temporal_transfer_2026-12-20.md), including the earlier follow-up checks. Check CATE and ATE error, grouped calibration and recovered treatment-effect variation. Retain case-level matching and report the number of cancer groups with improvement. Evaluate the trade with the historical-outcome reader on the same problems.

A separate secondary comparison uses the original historical-outcome reader and varies the way the additional dated measurements are summarized. The uncorrected frequency features gave modest gains in the time-window study, especially with measured numbers. We will check whether they transfer to the three other mechanism families using exactly the earlier input matrices for both notes and the combined record. The earlier time-window results were used to pick this alternative.

These are exploratory comparisons on reused populations, with 1,306–3,307 patients in each study context. The many simulated conditions provide a wide test of mechanisms. They share people and have six cancer families. They cannot establish the performance of the readers on clinical records.

## Reproduction

Use the artifacts from the paired historical training, the transfer experiment and the independent time-window experiment. Input checks include the note encoder, patient identifiers and fit history. The score calculation verifies outcomes and replays the original curve method for the first design of each panel, with a tolerance of $10^{-7}$. Each comparison uses the same factual observations and query permutation.

~~~bash
w=lab/reader_work
out="$w/numeric_transfer"
python -m scripts.estimator_lab.paired_transfer_inputs "$cache" "$out"
task=(python -m scripts.estimator_lab.paired_transfer "$out")
key=$("${task[@]}")
"${task[@]}" --frozen "$key" --indices {0..5}
"${task[@]}" --frozen "$key" --report
~~~
