# Can a note reader learn numbers from paired medical records alone?

December 19, 2026 · Exploratory experiment

The [first numerical experiment](pfn_numeric_transfer_2026-12-19.md) taught a reader using observed treatment and response patterns in historical studies. An institution might have extensive notes and structured records but few treatment studies. This comparison asks whether predicting other parts of the same record is enough to teach a useful reader. We exclude historical treatment and response labels from the **entire representation stage**, including choosing axes. The downstream estimator still needs patients with treatments and observed outcomes.

## What is held fixed

Use the same 21,396 people as the comparison with clinical task supervision. Keep 18,160 for training, 2,155 for choosing the reader and projections and 1,081 outside both. Use the same frozen TinyOncBERT, contextual vectors at number locations, date encoding, temporal model, patient order, random seed, checkpoint selection rule and output dimension. Compare a model receiving the numerical values with one in which only the value channel is zeroed. Both can see words, dates, locations of mentions and any numbers preserved in the ordinary text channel. Outperforming the latter would isolate the incremental contribution of the explicit value channel.

## What the reader learns

For 90 anonymous measurement channels, form seven summaries per channel. Include 35 summaries of the note calendar. This supplies 665 objectives for the [patient encoder](../scripts/estimator_lab/pretreatment_numbers.py). The label construction uses dated observations before treatment. The rich synthetic corpus provides both the chart text and its accompanying event stream. Their agreement could be stronger than it would be with independent real-world systems.

In each historical cohort, center tasks using the training people. Regress each measurement target on the standardized calendar summaries using the training people alone, with a ridge penalty of 0.005 on the average squared-error scale. Keep the residual as the measurement objective. Keep the calendar tasks directly as separate objectives. This encourages extraction of something beyond the dates of documentation. Use the [paired record projection](pfn_paired_coordinates_2026-12-19.md) on the same historical records to produce 80 coordinates.

A prediction on new patients takes dates and notes. It never looks up the structured measurement summaries for those people. Both new readers choose axes and checkpoints using the pre-index objectives alone.

## Prespecified comparisons within this development panel

* Pair each reader with the same 64-dimensional phrase representation learned without trial labels. Compare with the existing paired projection and with the original numerically explicit reader in this same pairing.
* Replace the phrase representation with the 64-dimensional history reader trained on historical studies. This measures complementarity with a known signal. The resulting pair uses historical trial labels on the history side.
* Append the new explicit reader to the 144-dimensional history reader. Check whether this adds anything compared with appending the same-size reader trained on historical treatment and response patterns. Both appended representations have 224 columns.

Use the existing six development populations, outcome-specific error in patient and study effects plus both arm predictions. Examine recovery of individual clinical variables separately. These histories have informed development. The comparisons can motivate a fresh test.

~~~bash
out=lab/reader_work/pretreatment
cache=/dev/shm/oci-reader-lab-1219-numeric
reader=(python -m scripts.estimator_lab.pretreatment_numbers)
"${reader[@]}" prepare "$out/measurements.npz"
for name in pfn masked; do
    args=("$cache" "$out/$name" --labels "$out/measurements.npz" --mapped --stride 4)
    "${reader[@]}" train "${args[@]}" "$name"
    "${reader[@]}" export "${args[@]}"
done
~~~

Use the [reader panel](../scripts/estimator_lab/reader_panel.py) with the recorded, foreground, pretreatment and width-15 directories. The view names are `view_record_pfn`, `view_record_masked`, `view_unlabeled_phrase`, `view_local`, `view_large` and `view_pfn`. Here width-15 refers to the directory `width15`, with a projection penalty of 0.15 and 80 outputs.
