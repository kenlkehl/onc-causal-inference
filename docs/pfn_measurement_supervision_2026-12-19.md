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

## Treatment prediction results

**The measurement objective taught the reader to recover some laboratory values. The objective involving observed treatment and response taught it a more useful set of patient characteristics.** Supplying exact amounts to the measurement-trained reader reduced arm error in both arms for all six populations and all three outcomes. Its additional ability to predict differences in treatment benefit was small.

The following comparison holds the local phrase features fixed and uses no historical trial labels to learn those features. The PFN rows use the same 21,396 historical people. The treatment-supervised reader also benefits from the historical procedure that created its teaching signals. The two comparisons therefore address the availability of exact values and the effect of changing the entire supervision and projection procedure.

| Outcome | PFN teaching signals | Exact amounts | CATE | ATE | Arms | Grouped calibration | Variation recovered |
|---|---|---|---:|---:|---:|---:|---:|
| Binary | Pre-index measurements | No | 8.06 | 2.54 | 16.54 | 3.32 | 4.9% |
| | Pre-index measurements | Yes | 8.03 | 2.46 | 15.30 | 3.09 | 5.1% |
| | Factual trial responses | Yes | 7.38 | 2.12 | 11.81 | 2.62 | 18.8% |
| Continuous | Pre-index measurements | No | .302 | .102 | .795 | .135 | 6.6% |
| | Pre-index measurements | Yes | .300 | .097 | .716 | .128 | 6.9% |
| | Factual trial responses | Yes | .248 | .067 | .536 | .097 | 33.8% |
| Restricted time | Pre-index measurements | No | 10.08 | 2.71 | 14.86 | 3.33 | 6.5% |
| | Pre-index measurements | Yes | 9.98 | 2.48 | 13.77 | 3.35 | 7.3% |
| | Factual trial responses | Yes | 8.22 | 1.80 | 10.48 | 2.77 | 36.2% |

Each row uses 30 development studies. Units are percentage points of binary risk, noise standard deviations or percentage points of the restricted time horizon. All four errors are root mean squares. The two arm columns pool treatments. For the same local phrases, trial supervision reduced CATE error, ATE error and each arm's error versus measurement supervision with exact amounts in every population for all three outcomes. Supplying the trial-trained local representation alongside the measurement-trained PFN improved recovery of variation to 9.3%, 12.1% and 12.5%, respectively.

There is evidence that this difference comes in part from *what* the encoder measures. In order of the three teaching conditions above, mean diagnostic R² for hemoglobin was .54, .89 and .88. For weight change it was .19, .29 and .76, and for performance status .53, .53 and .91. These are regression diagnostics given the variable identities. The treatment estimator has to discover relevant information without those identities.

Adding the measurement-trained PFN to the existing 144 text coordinates changed CATE errors from 7.00 to 7.05, .228 to .229 and 7.56 to 7.63. With the trial-trained PFN the same comparisons ended at 6.78, .223 and 7.32. This gives little reason to append the measurement-trained branch to the current reader. It leaves open whether a more diverse pretreatment objective could cover the same clinical information.

## Does the benefit of historical outcomes come from the reader or the projection?

The two training strategies above change both the neural reader and how its 128 internal features become 80 measurements. To distinguish these contributions, freeze both neural networks. Fit the measurement projection to the trial-trained reader and fit the trial projection to the measurement-trained reader. Both use the original historical patient splits. Check that the original readers and their native projections reproduce the features before scoring either new combination. No outcome from any of the six development studies can inform these maps.

Compare all four combinations at width 144 with fixed local phrases. Add a comparison in which each combination augments the existing 144 text measurements. If changing the axes alone closes the gap, historical treatment studies would be useful mainly for orienting a frozen network. If changing the neural representation remains necessary after swapping axes, training the representation itself on relevant prediction tasks deserves priority. The study is exploratory and compares two entire projection procedures, including their regularization and objective functions.

~~~bash
w=lab/reader_work
python -m scripts.estimator_lab.swap_projection "$cache" "$w/cross_plan"
views=(view_trial_measurement+view_unlabeled_phrase view_measurement_trial+view_unlabeled_phrase
       view_large+view_trial_measurement view_large+view_measurement_trial)
python -m scripts.estimator_lab.reader_panel "$w/cross_plan/dev" {0..5} \
   --paths "$w"/{recorded/develop,foreground/develop,cross_plan/values/develop} --views "${views[@]}"
python -m scripts.estimator_lab.reader_panel "$w/cross_plan/dev" {0..5} \
   --views "${views[@]}" --report "$w/cross_plan/summary"
~~~

### Result of swapping the projections

Both stages mattered. In this table the first objective trains the reader and the second chooses directions within it. “Trials” uses factual responses in historical randomized tasks. “Measurements” uses only pretreatment series. The same 64 local phrase measurements accompany every version.

| Reader | Projection | CATE error, binary / continuous / restricted time | ATE error | Pooled arm error | Variation recovered |
|---|---|---|---|---|---|
| Measurements | Measurements | 8.03 / .300 / 9.98 | 2.46 / .097 / 2.48 | 15.30 / .716 / 13.77 | 5.1% / 6.9% / 7.3% |
| Measurements | Trials | 7.97 / .290 / 9.55 | 2.38 / .088 / 2.11 | 14.88 / .707 / 13.36 | 6.1% / 11.6% / 13.9% |
| Trials | Measurements | 7.97 / .291 / 9.60 | 2.36 / .083 / 2.09 | 12.59 / .561 / 11.28 | 6.0% / 10.2% / 12.8% |
| Trials | Trials | 7.38 / .248 / 8.22 | 2.12 / .067 / 1.80 | 11.81 / .536 / 10.48 | 18.8% / 33.8% / 36.2% |

A diagnostic with labels for weight change could reconstruct that quantity equally well from the two trial-trained representations (R² .770 and .762). Averaging the diagnostic R² over all general clinical measurements also gave almost the same results (.661 and .662). Yet changing just the projection cut recovery of binary treatment-effect variation from 18.8% to 6.0%. Having information in a representation and being able to discover its relevance from observed study responses are different requirements.

Moving in the other direction, the trial projection learned from the measurement-trained reader recovered little additional information about weight change (.285 to .288) or performance status (.533 to .540). It could improve use of the information available. Across all six populations on all three endpoints the combination trained and projected using trials had lower CATE and pooled arm error than either swap. The corresponding counts for ATE were five, six and six against each. Calibration was less consistent.

When appended to the existing 144 text features, the trial-trained reader projected on pretreatment measurements gave CATE errors of 7.00, .225 and 7.52. The converse gave 7.06, .227 and 7.67. The complete trial procedure gave 6.78, .223 and 7.32. The transfer question remains important here. The historical response simulations share sources of clinical information with these development tasks. A [separate comparison](pfn_unseen_trajectories_2026-12-19.md) draws outcomes directly from raw time series.
